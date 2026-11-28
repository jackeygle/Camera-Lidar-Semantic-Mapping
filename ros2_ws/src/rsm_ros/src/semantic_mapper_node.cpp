// ROS 2 node around rsm::SemanticMapper (rellis_semantic_mapping/src/semantic_mapper.h, which documents the
// algorithm and its options).
//
// Subscribes
//   points       sensor_msgs/PointCloud2  lidar scan, fields x y z, in the lidar frame. Keep the sensor's organised
//                                         order and no-return points if sky_free is used: the beam direction table is
//                                         indexed by point order. Optional per-point fields `label` (RELLIS class id,
//                                         any unsigned integer type) and `conf` (uint8, 255 = certain) from a lidar
//                                         segmentation node are fused as lidar labels (lidar_* parameters).
//   labels       sensor_msgs/Image        mono8 class-id image (RELLIS ids), e.g. from a segmentation node
//   camera_info  sensor_msgs/CameraInfo   intrinsics + plumb_bob distortion
//   done         std_msgs/UInt32          number of scans the source published; once that many scans have been
//                                         handled (they may still be queued) save outputs (and exit if exit_on_done)
// TF: map_frame <- points frame at the scan stamp (vehicle pose, e.g. from GNSS/INS or lidar odometry);
//     camera frame <- lidar frame (static extrinsic).
// Publishes
//   semantic_voxels  sensor_msgs/PointCloud2 (x y z rgb label) of every labelled occupied voxel, every publish_every
//                    scans, in map_frame.
//   traversability   nav_msgs/OccupancyGrid around the vehicle (costmap_half_size), every costmap_every scans:
//                    0..90 traversal cost, 100 lethal, -1 unknown (src/traversability.h; people and vehicles removed).
//   traversability_cells  sensor_msgs/PointCloud2 (x y z rgb) of the same grid draped on the mapped ground, for RViz:
//                    green to orange by cost, red lethal, blue water (its Map display does not work with software GL).
// On done (or shutdown) writes <output_prefix>.ohm, <output_prefix>_semantic.bin and, with the cost map enabled,
// <output_prefix>_costmap.bin (build_costmap format) around the last pose, when output_prefix is set.
//
// Scan/label pairing (camera and lidar are not triggered together, and segmentation adds latency): scans wait in a
// queue. A scan is processed with the label image nearest in time within label_stamp_tolerance once an image at or
// after the scan stamp has arrived (no nearer one can follow), or without labels after max_label_wait seconds. With
// motion_compensation, a label image whose stamp differs from the scan's is projected from the lidar pose at the
// image stamp (TF lookup).

#include "semantic_mapper.h"
#include "traversability.h"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/u_int32.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/time.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <optional>

namespace
{
// RELLIS-3D colours (RGB) per compact class index, matching scripts/analyse_geometry.py.
constexpr uint8_t kColours[rsm::kNumClasses][3] = {
  { 108, 64, 20 }, { 0, 102, 0 },    { 0, 255, 0 },     { 0, 153, 153 }, { 0, 128, 255 },   { 255, 255, 0 },
  { 255, 0, 127 }, { 64, 64, 64 },   { 255, 0, 0 },     { 102, 0, 0 },   { 204, 153, 255 }, { 102, 0, 204 },
  { 255, 153, 204 }, { 170, 170, 170 }, { 41, 121, 255 }, { 134, 255, 239 }, { 99, 66, 34 }, { 110, 22, 138 }
};

/// Unsigned integer field of every point (empty if the cloud has no such field).
std::vector<uint32_t> readUIntField(const sensor_msgs::msg::PointCloud2 &m, const std::string &name)
{
  std::vector<uint32_t> out;
  for (const auto &f : m.fields)
  {
    if (f.name != name)
    {
      continue;
    }
    const size_t n = size_t(m.width) * m.height;
    out.resize(n);
    for (size_t i = 0; i < n; ++i)
    {
      const uint8_t *p = &m.data[i * m.point_step + f.offset];
      switch (f.datatype)
      {
      case sensor_msgs::msg::PointField::UINT8: out[i] = p[0]; break;
      case sensor_msgs::msg::PointField::UINT16: out[i] = uint32_t(p[0]) | uint32_t(p[1]) << 8; break;
      case sensor_msgs::msg::PointField::UINT32:
      case sensor_msgs::msg::PointField::INT32: std::memcpy(&out[i], p, 4); break;
      case sensor_msgs::msg::PointField::FLOAT32:
      {
        float v;
        std::memcpy(&v, p, 4);
        out[i] = uint32_t(std::max(0.0f, v));
        break;
      }
      default: out.clear(); return out;
      }
    }
  }
  return out;
}

rsm::Pose toPose(const geometry_msgs::msg::Transform &t)
{
  const tf2::Matrix3x3 m(tf2::Quaternion(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w));
  rsm::Pose p;
  for (int r = 0; r < 3; ++r)
  {
    for (int c = 0; c < 3; ++c)
    {
      p.rot[c][r] = m[r][c];
    }
  }
  p.trans = { t.translation.x, t.translation.y, t.translation.z };
  return p;
}
}  // namespace

class SemanticMapperNode : public rclcpp::Node
{
public:
  SemanticMapperNode()
    : Node("semantic_mapper")
    , tf_buffer_(get_clock(), tf2::durationFromSec(600.0))  // mapping may lag the sensor; keep old poses
    , tf_listener_(tf_buffer_)
  {
    rsm::MapperConfig &c = cfg_;
    c.res = declare_parameter("res", c.res);
    c.min_range = declare_parameter("min_range", c.min_range);
    c.max_range = declare_parameter("max_range", c.max_range);
    c.label_range = declare_parameter("label_range", c.label_range);
    c.target = declare_parameter("target", c.target);
    c.occlusion = declare_parameter("occlusion", c.occlusion);
    c.pixel_stride = int(declare_parameter("pixel_stride", int64_t(c.pixel_stride)));
    c.fusion = declare_parameter("fusion", std::string("count")) == "last" ? rsm::Fusion::kLast : rsm::Fusion::kCount;
    c.zb_cell = int(declare_parameter("zb_cell", int64_t(c.zb_cell)));
    c.zb_tol_abs = declare_parameter("zb_tol_abs", c.zb_tol_abs);
    c.zb_tol_rel = declare_parameter("zb_tol_rel", c.zb_tol_rel);
    c.rc_margin = declare_parameter("rc_margin", c.rc_margin);
    c.rc_margin_rel = declare_parameter("rc_margin_rel", c.rc_margin_rel);
    c.sky_free = int(declare_parameter("sky_free", int64_t(c.sky_free)));
    c.gpu = declare_parameter("gpu", false);
    c.local_radius = declare_parameter("local_radius", c.local_radius);
    c.cull_every = int(declare_parameter("cull_every", int64_t(c.cull_every)));
    c.lidar_weight = declare_parameter("lidar_weight", c.lidar_weight);
    c.lidar_mode = declare_parameter("lidar_mode", c.lidar_mode);
    c.lidar_use_conf = declare_parameter("lidar_use_conf", c.lidar_use_conf);
    c.edge_px = int(declare_parameter("edge_px", int64_t(c.edge_px)));
    c.edge_weight = declare_parameter("edge_weight", c.edge_weight);
    c.range_decay = declare_parameter("range_decay", c.range_decay);
    c.weighted_votes = declare_parameter("weighted_votes", c.weighted_votes);
    c.lidar_store = declare_parameter("lidar_store", c.lidar_store);
    c.min_camera = int(declare_parameter("min_camera", int64_t(c.min_camera)));
    c.water_dark = declare_parameter("water_dark", c.water_dark);
    c.water_rmin = declare_parameter("water_rmin", c.water_rmin);
    c.water_rmax = declare_parameter("water_rmax", c.water_rmax);
    c.dynamic_hold = int(declare_parameter("dynamic_hold", int64_t(c.dynamic_hold)));
    c.dynamic_misses = int(declare_parameter("dynamic_misses", int64_t(c.dynamic_misses)));
    c.occupancy_model = declare_parameter("occupancy_model", c.occupancy_model);
    c.ndt_sensor_noise = declare_parameter("ndt_sensor_noise", c.ndt_sensor_noise);
    use_point_labels_ = declare_parameter("use_point_labels", true);
    rsm::TravConfig &t = trav_;
    costmap_every_ = int(declare_parameter("costmap_every", int64_t(0)));
    t.half_size = declare_parameter("costmap_half_size", 20.0);
    t.vehicle_height = declare_parameter("vehicle_height", t.vehicle_height);
    t.ground_clearance = declare_parameter("ground_clearance", t.ground_clearance);
    t.max_slope_deg = declare_parameter("max_slope_deg", t.max_slope_deg);
    t.max_step = declare_parameter("max_step", t.max_step);
    t.max_bush = declare_parameter("max_bush", t.max_bush);
    t.max_grass = declare_parameter("max_grass", t.max_grass);
    t.remove_dynamic = declare_parameter("remove_dynamic", t.remove_dynamic);
    t.min_camera = c.min_camera;
    t.water_share = declare_parameter("water_share", t.water_share);
    t.water_grow = declare_parameter("water_grow", t.water_grow);
    t.min_water_cells = int(declare_parameter("min_water_cells", int64_t(t.min_water_cells)));
    t.dynamic_hold = c.dynamic_hold;
    c.validate();
    beam_dirs_path_ = declare_parameter("beam_dirs_path", std::string());
    map_frame_ = declare_parameter("map_frame", std::string("map"));
    output_prefix_ = declare_parameter("output_prefix", std::string());
    publish_every_ = int(declare_parameter("publish_every", int64_t(20)));
    stamp_tolerance_ = declare_parameter("label_stamp_tolerance", 0.05);
    max_label_wait_ = declare_parameter("max_label_wait", 0.5);
    motion_compensation_ = declare_parameter("motion_compensation", true);
    exit_on_done_ = declare_parameter("exit_on_done", false);

    // Deep reliable queues: mapping may be slower than the sensor rate and a replay must not lose scans.
    const auto qos = rclcpp::QoS(rclcpp::KeepLast(5000)).reliable();
    points_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "points", qos, [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {
        pending_.push_back({ m, std::chrono::steady_clock::now() });
        processPending();
      });
    labels_sub_ = create_subscription<sensor_msgs::msg::Image>(
      "labels", qos, [this](sensor_msgs::msg::Image::ConstSharedPtr m) {
        onLabels(*m);
        processPending();
      });
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      "camera_info", rclcpp::QoS(10).reliable().transient_local(),
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr m) { camera_info_ = m; });
    done_sub_ = create_subscription<std_msgs::msg::UInt32>(
      "done", rclcpp::QoS(10).reliable(), [this](std_msgs::msg::UInt32::ConstSharedPtr m) {
        expected_scans_ = m->data;
        finishIfComplete();
      });
    voxels_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("semantic_voxels", rclcpp::QoS(1).transient_local());
    costmap_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("traversability", rclcpp::QoS(1).transient_local());
    cells_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("traversability_cells", rclcpp::QoS(1).transient_local());
    timer_ = create_wall_timer(std::chrono::milliseconds(50), [this]() { processPending(); });
    RCLCPP_INFO(get_logger(), "target %s, occlusion %s, res %.2f, sky_free %d, %s %s, local_radius %.0f m",
                c.target.c_str(), c.occlusion.c_str(), c.res, c.sky_free, c.gpu ? "GPU" : "CPU",
                c.occupancy_model.c_str(), c.local_radius);
  }

  ~SemanticMapperNode() override
  {
    if (!saved_)
    {
      save();
    }
  }

private:
  struct PendingScan
  {
    sensor_msgs::msg::PointCloud2::ConstSharedPtr msg;
    std::chrono::steady_clock::time_point arrival;
  };

  /// Build the mapper once intrinsics and the static camera extrinsic are known.
  bool ensureMapper(const std::string &lidar_frame, const rclcpp::Time &stamp)
  {
    if (mapper_)
    {
      return true;
    }
    if (!camera_info_)
    {
      return false;
    }
    geometry_msgs::msg::TransformStamped cam_lidar;
    try
    {
      cam_lidar = tf_buffer_.lookupTransform(camera_info_->header.frame_id, lidar_frame, stamp,
                                             rclcpp::Duration::from_seconds(0.5));
    }
    catch (const tf2::TransformException &e)
    {
      RCLCPP_WARN(get_logger(), "camera extrinsic not available yet: %s", e.what());
      return false;
    }
    rsm::Camera cam;
    const auto &k = camera_info_->k;
    cam.fx = k[0];
    cam.fy = k[4];
    cam.cx = k[2];
    cam.cy = k[5];
    const auto &d = camera_info_->d;
    double *dist[5] = { &cam.k1, &cam.k2, &cam.p1, &cam.p2, &cam.k3 };
    for (size_t i = 0; i < 5 && i < d.size(); ++i)
    {
      *dist[i] = d[i];
    }
    cam.width = int(camera_info_->width);
    cam.height = int(camera_info_->height);
    const rsm::Pose t = toPose(cam_lidar.transform);
    cam.rot_cam_lidar = t.rot;
    cam.trans_cam_lidar = t.trans;
    mapper_ = std::make_unique<rsm::SemanticMapper>(
      cfg_, cam, cfg_.sky_free ? rsm::readBeamDirs(beam_dirs_path_) : std::vector<glm::vec3>());
    RCLCPP_INFO(get_logger(), "mapper ready (camera %dx%d, fx %.1f)", cam.width, cam.height, cam.fx);
    return true;
  }

  void onLabels(const sensor_msgs::msg::Image &m)
  {
    if (m.encoding != "mono8")
    {
      RCLCPP_WARN_ONCE(get_logger(), "labels must be mono8, got %s", m.encoding.c_str());
      return;
    }
    rsm::LabelImage img;
    img.width = int(m.width);
    img.height = int(m.height);
    img.data.resize(size_t(img.width) * img.height);
    for (int v = 0; v < img.height; ++v)
    {
      std::memcpy(&img.data[size_t(v) * img.width], &m.data[size_t(v) * m.step], img.width);
    }
    labels_[rclcpp::Time(m.header.stamp).nanoseconds()] = std::move(img);
  }

  /// Process queued scans whose label pairing is settled (see the file comment).
  void processPending()
  {
    const int64_t tol = int64_t(stamp_tolerance_ * 1e9);
    while (!pending_.empty())
    {
      const PendingScan &p = pending_.front();
      const int64_t t = rclcpp::Time(p.msg->header.stamp).nanoseconds();
      const bool newer_label = !labels_.empty() && labels_.rbegin()->first >= t;
      const bool timed_out =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - p.arrival).count() > max_label_wait_;
      if (!newer_label && !timed_out)
      {
        return;  // a matching image may still arrive
      }
      labels_.erase(labels_.begin(), labels_.lower_bound(t - tol));  // too old for this or any later scan
      // nearest label image within tolerance
      auto best = labels_.end();
      for (auto it = labels_.lower_bound(t - tol); it != labels_.end() && it->first <= t + tol; ++it)
      {
        if (best == labels_.end() || std::llabs(it->first - t) < std::llabs(best->first - t))
        {
          best = it;
        }
      }
      processScan(*p.msg, best == labels_.end() ? nullptr : &best->second,
                  best == labels_.end() ? t : best->first);
      if (best != labels_.end())
      {
        labels_.erase(labels_.begin(), std::next(best));  // each image labels one scan; older ones are stale
      }
      pending_.pop_front();
      finishIfComplete();
    }
  }

  void processScan(const sensor_msgs::msg::PointCloud2 &m, const rsm::LabelImage *labels, int64_t label_stamp)
  {
    const rclcpp::Time stamp(m.header.stamp);
    if (!ensureMapper(m.header.frame_id, stamp))
    {
      ++skipped_;
      return;
    }
    geometry_msgs::msg::TransformStamped pose_msg;
    rsm::Pose pose_img;
    bool compensate = false;
    try
    {
      pose_msg =
        tf_buffer_.lookupTransform(map_frame_, m.header.frame_id, stamp, rclcpp::Duration::from_seconds(0.5));
      if (labels && motion_compensation_ && label_stamp != stamp.nanoseconds())
      {
        pose_img = toPose(tf_buffer_
                            .lookupTransform(map_frame_, m.header.frame_id, rclcpp::Time(label_stamp, RCL_ROS_TIME),
                                             rclcpp::Duration::from_seconds(0.5))
                            .transform);
        compensate = true;
      }
    }
    catch (const tf2::TransformException &e)
    {
      RCLCPP_WARN(get_logger(), "no pose for scan: %s", e.what());
      ++skipped_;
      return;
    }

    std::vector<rsm::Point> scan(size_t(m.width) * m.height);
    sensor_msgs::PointCloud2ConstIterator<float> x(m, "x"), y(m, "y"), z(m, "z");
    const bool has_intensity = std::any_of(m.fields.begin(), m.fields.end(), [](const auto &f) {
      return f.name == "intensity" && f.datatype == sensor_msgs::msg::PointField::FLOAT32;
    });
    std::optional<sensor_msgs::PointCloud2ConstIterator<float>> in;
    if (has_intensity)
    {
      in.emplace(m, "intensity");
    }
    for (size_t i = 0; i < scan.size(); ++i, ++x, ++y, ++z)
    {
      // NaN marks no-return points in some drivers; the mapper expects (0, 0, 0)
      const bool finite = std::isfinite(*x) && std::isfinite(*y) && std::isfinite(*z);
      scan[i].xyz = finite ? glm::vec3(*x, *y, *z) : glm::vec3(0.0f);
      scan[i].intensity = in ? *(*in) : 0.0f;
      if (in)
      {
        ++(*in);
      }
    }

    rsm::PointLabels point_labels;
    if (use_point_labels_)
    {
      const std::vector<uint32_t> ids = readUIntField(m, "label"), conf = readUIntField(m, "conf");
      point_labels.rellis_id.assign(ids.begin(), ids.end());
      point_labels.conf.assign(conf.begin(), conf.end());
    }
    const rsm::Pose pose = toPose(pose_msg.transform);
    last_pose_ = pose.trans;
    mapper_->addScan(pose, scan, labels, nullptr, compensate ? &pose_img : nullptr,
                     point_labels.rellis_id.empty() ? nullptr : &point_labels);
    if (publish_every_ > 0 && mapper_->stats().scans % publish_every_ == 0)
    {
      publishVoxels(m.header.stamp);
    }
    if (costmap_every_ > 0 && mapper_->stats().scans % costmap_every_ == 0)
    {
      publishCostmap(m.header.stamp);
    }
  }

  rsm::CostGrid computeCostmap()
  {
    mapper_->sync();
    trav_.now_scan = uint32_t(mapper_->stats().scans);
    return rsm::computeCostGrid(mapper_->map(), mapper_->semanticLayer(), last_pose_, trav_);
  }

  void publishCostmap(const builtin_interfaces::msg::Time &stamp)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const rsm::CostGrid g = computeCostmap();
    nav_msgs::msg::OccupancyGrid msg;
    msg.header.frame_id = map_frame_;
    msg.header.stamp = stamp;
    msg.info.resolution = float(g.res);
    msg.info.width = uint32_t(g.nx);
    msg.info.height = uint32_t(g.ny);
    msg.info.origin.position.x = g.key_x0 * g.res;
    msg.info.origin.position.y = g.key_y0 * g.res;
    msg.info.origin.orientation.w = 1.0;
    msg.data.resize(g.cost.size());
    for (size_t i = 0; i < g.cost.size(); ++i)
    {
      const float c = g.cost[i];
      msg.data[i] = c == rsm::CostGrid::kUnknown ? -1 : c == rsm::CostGrid::kLethal ? 100 : int8_t(std::lround(90 * c));
    }
    costmap_pub_->publish(msg);
    publishCells(g, stamp);
    costmap_sec_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ++costmaps_;
  }

  /// After `done`: finish once every announced scan was handled (mapped or skipped).
  void finishIfComplete()
  {
    const size_t handled = (mapper_ ? mapper_->stats().scans : 0) + skipped_;
    if (expected_scans_ < 0 || saved_ || handled < size_t(expected_scans_))
    {
      return;
    }
    onDone();
  }

  void publishVoxels(const builtin_interfaces::msg::Time &stamp)
  {
    std::vector<rsm::SemanticRecord> recs;
    mapper_->forEachSemanticVoxel([&recs](const rsm::SemanticRecord &r) {
      if (r.p_occ >= 0.5f)
      {
        recs.push_back(r);
      }
    });
    sensor_msgs::msg::PointCloud2 msg;
    msg.header.frame_id = map_frame_;
    msg.header.stamp = stamp;
    sensor_msgs::PointCloud2Modifier mod(msg);
    mod.setPointCloud2Fields(5, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1,
                             sensor_msgs::msg::PointField::FLOAT32, "z", 1, sensor_msgs::msg::PointField::FLOAT32,
                             "rgb", 1, sensor_msgs::msg::PointField::FLOAT32, "label", 1,
                             sensor_msgs::msg::PointField::UINT8);
    mod.resize(recs.size());
    sensor_msgs::PointCloud2Iterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
    sensor_msgs::PointCloud2Iterator<uint8_t> rgb(msg, "rgb"), label(msg, "label");
    for (const rsm::SemanticRecord &r : recs)
    {
      const int cls = int(std::max_element(std::begin(r.sem.count), std::end(r.sem.count)) - std::begin(r.sem.count));
      *x = r.x;
      *y = r.y;
      *z = r.z;
      rgb[0] = kColours[cls][2];  // PCL packs rgb as BGRA bytes
      rgb[1] = kColours[cls][1];
      rgb[2] = kColours[cls][0];
      rgb[3] = 255;
      *label = uint8_t(rsm::kClassIds[cls]);
      ++x, ++y, ++z, ++rgb, ++label;
    }
    voxels_pub_->publish(msg);
  }

  void publishCells(const rsm::CostGrid &g, const builtin_interfaces::msg::Time &stamp)
  {
    size_t n = 0;
    for (size_t i = 0; i < g.cost.size(); ++i)
    {
      n += g.cost[i] != rsm::CostGrid::kUnknown && std::isfinite(g.ground_z[i]);
    }
    sensor_msgs::msg::PointCloud2 msg;
    msg.header.frame_id = map_frame_;
    msg.header.stamp = stamp;
    sensor_msgs::PointCloud2Modifier mod(msg);
    mod.setPointCloud2Fields(4, "x", 1, sensor_msgs::msg::PointField::FLOAT32, "y", 1,
                             sensor_msgs::msg::PointField::FLOAT32, "z", 1, sensor_msgs::msg::PointField::FLOAT32,
                             "rgb", 1, sensor_msgs::msg::PointField::FLOAT32);
    mod.resize(n);
    sensor_msgs::PointCloud2Iterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z");
    sensor_msgs::PointCloud2Iterator<uint8_t> rgb(msg, "rgb");
    for (int j = 0; j < g.ny; ++j)
    {
      for (int i = 0; i < g.nx; ++i)
      {
        const size_t c = g.idx(i, j);
        if (g.cost[c] == rsm::CostGrid::kUnknown || !std::isfinite(g.ground_z[c]))
        {
          continue;
        }
        *x = float((g.key_x0 + i + 0.5) * g.res);
        *y = float((g.key_y0 + j + 0.5) * g.res);
        *z = g.ground_z[c] + 0.1f;
        const bool lethal = g.cost[c] == rsm::CostGrid::kLethal;
        const float t = lethal ? 0.0f : g.cost[c];
        const uint8_t r = lethal ? 220 : uint8_t(40 + 215 * t), gr = lethal ? 30 : uint8_t(190 - 70 * t);
        rgb[0] = g.water[c] ? 255 : 40;  // BGRA bytes
        rgb[1] = g.water[c] ? 110 : gr;
        rgb[2] = g.water[c] ? 30 : r;
        rgb[3] = 255;
        ++x, ++y, ++z, ++rgb;
      }
    }
    cells_pub_->publish(msg);
  }

  void save()
  {
    saved_ = true;
    if (!mapper_)
    {
      return;
    }
    const rsm::MapperStats &s = mapper_->stats();
    RCLCPP_INFO(get_logger(),
                "scans %zu (skipped %zu), labelled %zu, candidates %zu, occluded %zu, votes %zu, regions culled %zu; "
                "per scan: occupancy %.1f ms, moving objects %.1f ms, per labelled scan: sync %.1f ms, semantic %.1f ms",
                s.scans, skipped_, s.labelled_frames, s.candidates, s.occluded, s.votes, s.regions_culled,
                1e3 * s.sec_occupancy / std::max<size_t>(s.scans, 1), 1e3 * s.sec_dynamic / std::max<size_t>(s.scans, 1),
                1e3 * s.sec_sync / std::max<size_t>(s.labelled_frames, 1),
                1e3 * s.sec_semantic / std::max<size_t>(s.labelled_frames, 1));
    if (output_prefix_.empty())
    {
      return;
    }
    const size_t n = mapper_->exportSemantic(output_prefix_ + "_semantic.bin");
    const int err = mapper_->save(output_prefix_ + ".ohm");
    RCLCPP_INFO(get_logger(), "saved %s.ohm (err %d) and %zu semantic voxels", output_prefix_.c_str(), err, n);
    if (costmap_every_ > 0)
    {
      const rsm::CostGrid g = computeCostmap();
      FILE *f = std::fopen((output_prefix_ + "_costmap.bin").c_str(), "wb");
      const int32_t hdr[4] = { g.nx, g.ny, g.key_x0, g.key_y0 };
      std::fwrite(hdr, sizeof(hdr), 1, f);
      std::fwrite(&g.res, sizeof(double), 1, f);
      for (const std::vector<float> *v : { &g.cost, &g.ground_z, &g.obstacle_h, &g.clearance })
      {
        std::fwrite(v->data(), sizeof(float), v->size(), f);
      }
      std::fclose(f);
      RCLCPP_INFO(get_logger(), "cost maps published %zu, %.0f ms each; final one around (%.2f, %.2f, %.2f) saved",
                  costmaps_, 1e3 * costmap_sec_ / std::max<size_t>(costmaps_, 1), last_pose_.x, last_pose_.y,
                  last_pose_.z);
    }
  }

  void onDone()
  {
    if (mapper_)
    {
      publishVoxels(now());
    }
    save();
    if (exit_on_done_)
    {
      rclcpp::shutdown();
    }
  }

  rsm::MapperConfig cfg_;
  std::string beam_dirs_path_, map_frame_, output_prefix_;
  int publish_every_ = 20;
  double stamp_tolerance_ = 0.05, max_label_wait_ = 0.5;
  bool motion_compensation_ = true, exit_on_done_ = false, saved_ = false;
  size_t skipped_ = 0;
  int64_t expected_scans_ = -1;
  bool use_point_labels_ = true;
  rsm::TravConfig trav_;
  int costmap_every_ = 0;
  size_t costmaps_ = 0;
  double costmap_sec_ = 0.0;
  glm::dvec3 last_pose_{ 0.0 };

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr camera_info_;
  std::map<int64_t, rsm::LabelImage> labels_;
  std::deque<PendingScan> pending_;
  std::unique_ptr<rsm::SemanticMapper> mapper_;

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr points_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr labels_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<std_msgs::msg::UInt32>::SharedPtr done_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr voxels_pub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cells_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<SemanticMapperNode>();
  rclcpp::spin(node);
  node.reset();
  rclcpp::shutdown();
  return 0;
}
