// SemanticMapper: occupancy + semantic voxel mapping of one lidar scan (+ optional label image) at a time.
// Shared by the command line tool (build_semantic_map.cpp) and the ROS 2 node (ros2_ws/src/rsm_ros).
//
// Per scan: integrate all rays into the occupancy layer. With --sky-free, upward no-return beams add free space.
// If a label image is given, transfer its classes to voxels (target), collect one vote per voxel for the frame (the
// majority of the frame's observations of that voxel) and add the votes to the semantic layer.
//
// target points: label the scan's lidar points (within label_range). Visibility (occlusion):
//   none     accept every projected point (naive projection)
//   zbuffer  per-frame depth test: reject a point that lies behind the nearest lidar point projected into the same
//            image neighbourhood (cell of zb_cell px, 3x3 cells) by more than zb_tol_abs + zb_tol_rel * depth
//   raycast  ray tracing in the accumulated map: walk the voxels from the camera centre to the point, stopping
//            rc_margin + rc_margin_rel * distance before it (grazing rays skim the ground surface for a length
//            growing with distance), and reject the point if any voxel walked is occupied
// target pixels: cast a ray through every pixel_stride-th pixel into the accumulated map (up to label_range camera
// depth) and label occupied voxels. Visibility (occlusion):
//   none           label every occupied voxel on the ray (frustum painting, ignores occlusion)
//   raycast        label only the first occupied voxel (visible surface)
//   raycast-depth  depth-constrained ray tracing: first occupied voxel, searched only up to the scan's lidar depth at
//                  that pixel (z-buffer) + tolerance; pixels without nearby lidar depth are skipped
// fusion: count = per-class counts (Bayes filter, semantic_layer.h), last = most recent label only.
// sky_free 1: no-return beams more than 2 deg above the sensor horizon are integrated as free space up to max_range,
// skipping voxels that are currently occupied (porous canopy lets beams through; without the skip they erode real
// canopy voxels). sky_free 2 keeps the eroding behaviour for comparison. Downward no-returns are ignored: they are
// usually absorbing surfaces (water), not empty space.
// gpu (build with RSM_WITH_GPU, linking ohm::ohmcuda): occupancy rays are integrated by ohm's GpuMap; voxels are
// synced back to the CPU before anything reads occupancy (labelling, export). The semantic layer stays on the CPU.
// Motion compensation: when the label image was taken at a different time than the scan, pass the lidar pose at the
// image time; points are then projected from where the camera actually was.
// local_radius > 0: every cull_every scans, map regions farther than local_radius from the vehicle are dropped
// (bounded memory on long drives; their semantics are dropped too).
// Lidar point labels (e.g. SalsaNext): each point within label_range votes its class with weight lidar_weight
// (times its network confidence with lidar_use_conf). lidar_mode all: every point; outside: only points outside the
// image of a frame that has a label image; outside_fov: only points outside the camera's field of view in every frame,
// so the camera alone labels what it can see. Scans with lidar labels update the semantic layer even without an image.
// Observation weights (all off by default): camera pixels within edge_px of a label boundary get edge_weight; with
// range_decay > 0 every observation is scaled by exp(-range / range_decay). Per frame and voxel the class with the
// largest summed weight wins. weighted_votes: the voxel then gains 1..4 counts in proportion to the winner's weight
// share of the frame's observations instead of always 1.
// lidar_store joint: camera and lidar-label observations of a frame compete in one per-voxel vote (the weights above
// decide). separate: camera and lidar labels vote separately into their own count arrays and readers apply camera
// priority (semantic_layer.h fusedCounts with min_camera): the lidar label only shows where the camera has no say.
// Water cue (water_dark > 0): every return at water_rmin..water_rmax m counts into its voxel, and as dark when its
// intensity is below water_dark (traversability.h grows camera water regions over dark ground with it).
// Moving objects (dynamic_hold > 0): a voxel whose fused label becomes person or vehicle is remembered with the scan
// number of that vote. Once no moving-class vote has reached it for dynamic_hold scans it gets dynamic_misses
// free-space updates per scan until it is free; its labels are kept (the accumulated person votes are the best
// evidence that the voxel was a moving object). Every moving-class vote also stamps the voxel (SemanticVoxel::
// moving_scan), so readers can tell a person seen just now from an old one (traversability.h dynamic_hold): voxels
// that stay occupied after clearing (re-hit by grass, mislabelled returns) are then still ignored. A person walking ahead thus
// leaves no trail of occupied voxels, while a person still standing there (labelled again every scan) stays an
// obstacle; ordinary free-space rays alone clear such trails only slowly (grazing angles, sparse beams).
// occupancy_model ndt: lidar returns update occupancy through ohm's NDT-OM (Saarinen et al.): each voxel keeps
// the mean and covariance of its samples, and a ray passing through it lowers its occupancy in proportion to how
// likely the ray actually crossed that sample distribution. Grazing rays then erode thin or sparse obstacles (logs,
// barriers, rubble) far less than with the fixed miss of plain occupancy. On the CPU, sky rays and moving-object
// clearing rays still use plain occupancy updates (the CPU NDT ray mapper supports neither sample exclusion nor
// occupied-voxel skipping); on the GPU (GpuNdtMap) all rays go through NDT, which honours those flags.
#pragma once

#include "camera.h"
#include "rellis_io.h"
#include "semantic_layer.h"

#include <ohm/CalculateSegmentKeys.h>
#include <ohm/KeyHash.h>
#include <ohm/KeyList.h>
#include <ohm/MapProbability.h>
#include <ohm/MapSerialise.h>
#include <ohm/OccupancyMap.h>
#include <ohm/RayFilter.h>
#include <ohm/RayFlag.h>
#include <ohm/NdtMap.h>
#include <ohm/NdtMode.h>
#include <ohm/RayMapperNdt.h>
#include <ohm/RayMapperOccupancy.h>
#include <ohm/VoxelData.h>
#ifdef RSM_WITH_GPU
#include <ohmgpu/GpuMap.h>
#include <ohmgpu/GpuNdtMap.h>
#endif

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace rsm
{
struct MapperConfig
{
  double res = 0.2, min_range = 2.0, max_range = 40.0, label_range = 30.0;
  std::string target = "points";
  std::string occlusion = "none";
  int pixel_stride = 8;
  Fusion fusion = Fusion::kCount;
  int zb_cell = 8;
  double zb_tol_abs = 0.5, zb_tol_rel = 0.05;
  double rc_margin = 0.6, rc_margin_rel = 0.0;
  int sky_free = 0;  // 0 off, 1 free space without touching occupied voxels, 2 free space eroding occupied voxels
  bool gpu = false;  // occupancy on the GPU (needs RSM_WITH_GPU)
  double local_radius = 0.0;  // 0 keeps the whole map
  int cull_every = 25;
  double lidar_weight = 1.0;
  std::string lidar_mode = "all";  // all | outside | outside_fov
  bool lidar_use_conf = false;
  int edge_px = 0;  // 0 = no edge down-weighting
  double edge_weight = 0.3;
  double range_decay = 0.0;  // 0 = off
  bool weighted_votes = false;
  std::string lidar_store = "joint";  // joint | separate
  int min_camera = 1;                 // camera votes needed to override the lidar label (separate storage)
  double water_dark = 0.0;            // 0 = no water return statistics
  double water_rmin = 4.0, water_rmax = 12.0;
  int dynamic_hold = 0;  // scans; 0 = moving objects are not cleared
  int dynamic_misses = 20;
  std::string occupancy_model = "occupancy";  // occupancy | ndt
  double ndt_sensor_noise = 0.05;             // range noise of the lidar [m], ndt only  // 20 x miss (0.2) clears a saturated voxel (3.5) in one scan

  /// Throws on an unsupported target/occlusion combination.
  void validate() const
  {
    const bool ok_points =
      target == "points" && (occlusion == "none" || occlusion == "zbuffer" || occlusion == "raycast");
    const bool ok_pixels =
      target == "pixels" && (occlusion == "none" || occlusion == "raycast" || occlusion == "raycast-depth");
    if (!ok_points && !ok_pixels)
    {
      throw std::runtime_error("bad target/occlusion combination " + target + "/" + occlusion);
    }
    if (lidar_mode != "all" && lidar_mode != "outside" && lidar_mode != "outside_fov")
    {
      throw std::runtime_error("bad lidar_mode " + lidar_mode);
    }
    if (occupancy_model != "occupancy" && occupancy_model != "ndt")
    {
      throw std::runtime_error("bad occupancy_model " + occupancy_model);
    }
    if (lidar_store != "joint" && lidar_store != "separate")
    {
      throw std::runtime_error("bad lidar_store " + lidar_store);
    }
  }
};

/// Per-frame z-buffer on a coarse pixel grid: min camera depth of all projected points per cell.
class DepthGrid
{
public:
  DepthGrid(int width, int height, int cell)
    : cell_(cell)
    , gw_((width + cell - 1) / cell)
    , gh_((height + cell - 1) / cell)
    , z_(size_t(gw_) * gh_, std::numeric_limits<double>::infinity())
  {}

  void add(double u, double v, double depth)
  {
    double &z = z_[size_t(int(v) / cell_) * gw_ + int(u) / cell_];
    z = std::min(z, depth);
  }

  /// Min depth over the 3x3 cells around (u, v).
  double nearest(double u, double v) const
  {
    const int gx = int(u) / cell_, gy = int(v) / cell_;
    double best = std::numeric_limits<double>::infinity();
    for (int y = std::max(0, gy - 1); y <= std::min(gh_ - 1, gy + 1); ++y)
    {
      for (int x = std::max(0, gx - 1); x <= std::min(gw_ - 1, gx + 1); ++x)
      {
        best = std::min(best, z_[size_t(y) * gw_ + x]);
      }
    }
    return best;
  }

private:
  int cell_, gw_, gh_;
  std::vector<double> z_;
};

/// One labelled candidate point and the visibility decision (points target only), for offline analysis.
struct Decision
{
  uint32_t point;
  int rellis_id;
  bool occluded;
};

/// Per-point labels of one scan from a lidar segmentation network (indexed like the scan).
struct PointLabels
{
  std::vector<uint16_t> rellis_id;
  std::vector<uint8_t> conf;  ///< 0..255, may be empty
};

struct MapperStats
{
  size_t lidar_frames = 0;
  size_t scans = 0, labelled_frames = 0, candidates = 0, occluded = 0, votes = 0, sky_rays = 0;
  double sec_occupancy = 0, sec_sync = 0, sec_semantic = 0, sec_dynamic = 0;  ///< wall time per stage
  size_t regions_culled = 0;
  size_t dynamic_cleared = 0;  ///< stale dynamic voxels freed
};

/// Record layout of <prefix>_semantic.bin (scripts/evaluate_semantic.py REC).
struct SemanticRecord
{
  float x, y, z, p_occ;
  SemanticExport sem;
};
static_assert(sizeof(SemanticRecord) == 40, "SemanticRecord layout");

class SemanticMapper
{
public:
  /// @param beam_dirs fixed direction per scan index (readBeamDirs), required when cfg.sky_free != 0.
  SemanticMapper(const MapperConfig &cfg, const Camera &cam, std::vector<glm::vec3> beam_dirs = {})
    : cfg_(cfg)
    , cam_(cam)
    , beam_dirs_(std::move(beam_dirs))
    , map_(cfg.res)
  {
    cfg_.validate();
    if (cfg_.sky_free && beam_dirs_.empty())
    {
      throw std::runtime_error("sky_free needs beam directions");
    }
    const double max_range = cfg_.max_range;
    map_.setRayFilter([max_range](glm::dvec3 *start, glm::dvec3 *end, unsigned *flags) {
      return ohm::clipRayFilter(start, end, flags, max_range);
    });
    if (cfg_.occupancy_model == "ndt" && !cfg_.gpu)
    {
      ndt_ = std::make_unique<ohm::NdtMap>(&map_, true, ohm::NdtMode::kOccupancy);  // adds mean + covariance layers
      ndt_->setSensorNoise(float(cfg_.ndt_sensor_noise));
    }
    sem_layer_ = addSemanticLayer(map_);
    if (ndt_)
    {
      mapper_ = std::make_unique<ohm::RayMapperNdt>(ndt_.get());
      aux_mapper_ = std::make_unique<ohm::RayMapperOccupancy>(&map_);
    }
    else if (cfg_.gpu)
    {
#ifdef RSM_WITH_GPU
      std::unique_ptr<ohm::GpuMap> gpu;
      if (cfg_.occupancy_model == "ndt")
      {
        auto ndt = std::make_unique<ohm::GpuNdtMap>(&map_, true, 2 * 64 * 2048, 0u, ohm::NdtMode::kOccupancy);
        ndt->ndtMap().setSensorNoise(float(cfg_.ndt_sensor_noise));
        gpu = std::move(ndt);
      }
      else
      {
        gpu = std::make_unique<ohm::GpuMap>(&map_, true, 2 * 64 * 2048);
      }
      gpu->setRayFilter([max_range](glm::dvec3 *start, glm::dvec3 *end, unsigned *flags) {
        return ohm::clipRayFilter(start, end, flags, max_range);
      });
      if (!gpu->gpuOk())
      {
        throw std::runtime_error("GPU map initialisation failed");
      }
      gpu_ = gpu.get();
      mapper_ = std::move(gpu);
#else
      throw std::runtime_error("gpu requested but built without RSM_WITH_GPU");
#endif
    }
    else
    {
      mapper_ = std::make_unique<ohm::RayMapperOccupancy>(&map_);
    }
    // NDT maps add their mean and covariance layers to the layout: look the semantic layer up again
    sem_layer_ = int(map_.layout().layer(semanticLayerName())->layerIndex());
  }

  ~SemanticMapper()
  {
    mapper_.reset();  // GpuMap must flush into map_ before map_ is destroyed
    aux_mapper_.reset();
    ndt_.reset();
  }

  const MapperConfig &config() const { return cfg_; }
  const MapperStats &stats() const { return stats_; }
  const ohm::OccupancyMap &map() const { return map_; }
  int semanticLayer() const { return sem_layer_; }

  /// Integrate one scan (sensor frame points, indexed as in the Ouster bin) taken at pose. If labels is non-null the
  /// semantic layer is updated too. on_decision (optional) receives every visibility decision of the points target.
  /// lidar_pose_at_image (optional): lidar pose when the label image was taken, for motion compensation.
  /// point_labels (optional): per-point classes from a lidar segmentation network.
  void addScan(const Pose &pose, const std::vector<Point> &scan, const LabelImage *labels,
               const std::function<void(const Decision &)> &on_decision = nullptr,
               const Pose *lidar_pose_at_image = nullptr, const PointLabels *point_labels = nullptr)
  {
    using clock = std::chrono::steady_clock;
    ++stats_.scans;
    const auto t0 = clock::now();
    integrateOccupancy(pose, scan);
    const auto t1 = clock::now();
    stats_.sec_occupancy += std::chrono::duration<double>(t1 - t0).count();
    if (labels || point_labels)
    {
      sync();  // labelling reads occupancy on the CPU
      const auto t2 = clock::now();
      labelFrame(pose, lidar_pose_at_image, scan, labels, point_labels, on_decision);
      stats_.sec_sync += std::chrono::duration<double>(t2 - t1).count();
      stats_.sec_semantic += std::chrono::duration<double>(clock::now() - t2).count();
    }
    if (cfg_.dynamic_hold > 0)
    {
      const auto t3 = clock::now();
      clearStaleDynamic();
      stats_.sec_dynamic += std::chrono::duration<double>(clock::now() - t3).count();
    }
    if (cfg_.local_radius > 0 && stats_.scans % cfg_.cull_every == 0)
    {
      sync();
      stats_.regions_culled += map_.removeDistanceRegions(pose.trans, float(cfg_.local_radius));
    }
  }

  /// Bring GPU-resident occupancy back to the CPU map (no-op on the CPU backend). Labelling, the cost map and the
  /// checks read only the occupancy layer; all_layers also copies the NDT mean / covariance / hit-miss layers (save).
  void sync(bool all_layers = false) const
  {
#ifdef RSM_WITH_GPU
    if (gpu_)
    {
      if (all_layers)
      {
        gpu_->syncVoxels();
      }
      else
      {
        gpu_->syncVoxels(std::vector<int>{ map_.layout().occupancyLayer() });
      }
    }
#endif
  }

  /// Write every voxel carrying at least one label as a SemanticRecord. Returns the number written.
  size_t exportSemantic(const std::string &path) const
  {
    FILE *out = std::fopen(path.c_str(), "wb");
    if (!out)
    {
      throw std::runtime_error("cannot write " + path);
    }
    size_t n = 0;
    forEachSemanticVoxel([&](const SemanticRecord &r) {
      std::fwrite(&r, sizeof(r), 1, out);
      ++n;
    });
    std::fclose(out);
    return n;
  }

  /// Visit every voxel carrying at least one label (counts fused with camera priority, fusedCounts).
  void forEachSemanticVoxel(const std::function<void(const SemanticRecord &)> &fn) const
  {
    sync();
    ohm::Voxel<const float> occ(&map_, map_.layout().occupancyLayer());
    ohm::Voxel<const SemanticVoxel> sem(&map_, sem_layer_);
    for (auto iter = map_.begin(); iter != map_.end(); ++iter)
    {
      sem.setKey(*iter);
      SemanticVoxel sv;
      sem.read(&sv);
      const uint8_t *counts = fusedCounts(sv, cfg_.min_camera);
      if (std::none_of(counts, counts + kNumClasses, [](uint8_t c) { return c > 0; }))
      {
        continue;
      }
      SemanticRecord r{};
      std::copy(counts, counts + kNumClasses, r.sem.count);
      r.sem.ret_window = sv.ret_window;
      r.sem.ret_dark = sv.ret_dark;
      occ.setKey(*iter);
      float value;
      occ.read(&value);
      const glm::dvec3 c = map_.voxelCentreGlobal(*iter);
      r.x = float(c.x);
      r.y = float(c.y);
      r.z = float(c.z);
      r.p_occ = std::isinf(value) ? 0.5f : ohm::valueToProbability(value);
      fn(r);
    }
  }

  /// True when the voxel's fused label is a moving class (person, vehicle).
  bool isDynamic(const SemanticVoxel &s) const
  {
    static const int person = compactClass(17), vehicle = compactClass(8);
    const uint8_t *c = fusedCounts(s, cfg_.min_camera);
    const int best = int(std::max_element(c, c + kNumClasses) - c);
    return c[best] > 0 && (best == person || best == vehicle);
  }

  /// Occupancy and fused label of the voxel containing world point p: -1 unobserved, 0 free, 1 occupied; cls = RELLIS
  /// id or -1. For offline checks.
  int probe(const glm::dvec3 &p, int *cls, int *moving_age = nullptr, bool do_sync = true) const
  {
    if (do_sync)
    {
      sync();
    }
    const ohm::Key key = map_.voxelKey(p);
    ohm::Voxel<const float> occ(&map_, map_.layout().occupancyLayer());
    ohm::Voxel<const SemanticVoxel> sem(&map_, sem_layer_);
    occ.setKey(key);
    sem.setKey(key);
    *cls = -1;
    if (!occ.isValid())
    {
      return -1;
    }
    float v;
    occ.read(&v);
    if (sem.isValid())
    {
      SemanticVoxel s;
      sem.read(&s);
      const uint8_t *c = fusedCounts(s, cfg_.min_camera);
      const int best = int(std::max_element(c, c + kNumClasses) - c);
      *cls = c[best] > 0 ? kClassIds[best] : -1;
      if (moving_age)
      {
        *moving_age = movingAge(s, uint32_t(stats_.scans));
      }
    }
    return std::isinf(v) ? -1 : v >= map_.occupancyThresholdValue() ? 1 : 0;
  }

  int save(const std::string &path) const
  {
    sync(true);
    return ohm::save(path, map_);
  }

private:
  /// Summed observation weight per class, plus the number of observations in the last slot.
  using FrameVotes = std::unordered_map<ohm::Key, std::array<float, kNumClasses + 1>, ohm::KeyHash>;

  struct Candidate
  {
    glm::dvec3 p_lidar;
    double u, v, depth;
    int cls;       // compact class index
    uint32_t idx;  // index into the scan
    double weight;
  };

  /// True when the label changes within edge_px pixels of (u, v) along the image axes.
  bool nearLabelEdge(const LabelImage &img, int u, int v) const
  {
    const int e = cfg_.edge_px;
    const uint8_t c = img.at(u, v);
    const int du[4] = { -e, e, 0, 0 }, dv[4] = { 0, 0, -e, e };
    for (int k = 0; k < 4; ++k)
    {
      const int uu = std::clamp(u + du[k], 0, img.width - 1), vv = std::clamp(v + dv[k], 0, img.height - 1);
      if (img.at(uu, vv) != c)
      {
        return true;
      }
    }
    return false;
  }

  double rangeWeight(double range) const { return cfg_.range_decay > 0 ? std::exp(-range / cfg_.range_decay) : 1.0; }

  void integrateOccupancy(const Pose &pose, const std::vector<Point> &scan)
  {
    const double min_r2 = cfg_.min_range * cfg_.min_range;
    rays_.clear();
    for (const Point &p : scan)
    {
      const glm::dvec3 local(p.xyz);
      if (glm::dot(local, local) >= min_r2)
      {
        rays_.push_back(pose.trans);
        rays_.push_back(pose.apply(local));
      }
    }
    mapper_->integrateRays(rays_.data(), rays_.size());

    if (cfg_.water_dark > 0)
    {
      const double r0 = cfg_.water_rmin * cfg_.water_rmin, r1 = cfg_.water_rmax * cfg_.water_rmax;
      ohm::Voxel<SemanticVoxel> sem(&map_, sem_layer_);
      for (const Point &p : scan)
      {
        const glm::dvec3 local(p.xyz);
        const double r2 = glm::dot(local, local);
        if (r2 < r0 || r2 > r1)
        {
          continue;
        }
        sem.setKey(map_.voxelKey(pose.apply(local)));
        if (!sem.isValid())
        {
          continue;
        }
        SemanticVoxel s;
        sem.read(&s);
        addReturn(s, p.intensity < cfg_.water_dark);
        sem.write(s);
      }
    }

    if (cfg_.sky_free)
    {
      const double sky_min_z = std::sin(2.0 * M_PI / 180.0);
      rays_.clear();
      for (size_t j = 0; j < scan.size() && j < beam_dirs_.size(); ++j)
      {
        const glm::dvec3 d(beam_dirs_[j]);
        const glm::dvec3 p(scan[j].xyz);
        if (glm::dot(p, p) < 0.25 && d.z > sky_min_z)
        {
          rays_.push_back(pose.trans);
          rays_.push_back(pose.apply(cfg_.max_range * d));
        }
      }
      // Free space along the beam only; the end point is not a surface.
      const unsigned flags = ohm::kRfExcludeSample | (cfg_.sky_free == 1 ? ohm::kRfExcludeOccupied : 0u);
      plainMapper()->integrateRays(rays_.data(), rays_.size(), nullptr, nullptr, flags);
      stats_.sky_rays += rays_.size() / 2;
    }
  }

  bool isOccupied(ohm::Voxel<const float> &occ, const ohm::Key &key) const
  {
    occ.setKey(key);
    if (!occ.isValid())
    {
      return false;
    }
    float value;
    occ.read(&value);
    return !std::isinf(value) && value >= map_.occupancyThresholdValue();
  }

  /// True when an occupied voxel lies on the camera->point segment, excluding margin before the point.
  bool occludedInMap(ohm::Voxel<const float> &occ, const glm::dvec3 &cam, const glm::dvec3 &pt)
  {
    const glm::dvec3 d = pt - cam;
    const double len = glm::length(d);
    const double margin = cfg_.rc_margin + cfg_.rc_margin_rel * len;
    if (len <= margin + 0.5)
    {
      return false;
    }
    const glm::dvec3 dir = d / len;
    keys_.clear();
    ohm::calculateSegmentKeys(keys_, map_, cam + 0.5 * dir, pt - margin * dir, true);
    for (const ohm::Key &k : keys_)
    {
      if (isOccupied(occ, k))
      {
        return true;
      }
    }
    return false;
  }

  void labelFrame(const Pose &pose, const Pose *pose_at_image, const std::vector<Point> &scan,
                  const LabelImage *img_ptr, const PointLabels *point_labels,
                  const std::function<void(const Decision &)> &on_decision)
  {
    if (img_ptr)
    {
      ++stats_.labelled_frames;
    }
    if (point_labels)
    {
      ++stats_.lidar_frames;
    }
    static const LabelImage kNoImage;
    const LabelImage &img = img_ptr ? *img_ptr : kNoImage;
    // Lidar pose when the image was taken, and scan frame -> lidar frame at image time.
    const Pose &pose_img = pose_at_image ? *pose_at_image : pose;
    Pose to_img;
    if (pose_at_image)
    {
      const glm::dmat3 inv = glm::transpose(pose_img.rot);
      to_img.rot = inv * pose.rot;
      to_img.trans = inv * (pose.trans - pose_img.trans);
    }
    const double min_r2 = cfg_.min_range * cfg_.min_range, label_r2 = cfg_.label_range * cfg_.label_range;
    DepthGrid zbuf(cam_.width, cam_.height, cfg_.zb_cell);
    cands_.clear();
    in_image_.assign(scan.size(), 0);
    for (uint32_t j = 0; j < scan.size(); ++j)
    {
      const glm::dvec3 local(scan[j].xyz);
      const double r2 = glm::dot(local, local);
      if (r2 < min_r2)
      {
        continue;
      }
      double u, v, depth;
      if (!cam_.project(pose_at_image ? to_img.apply(local) : local, &u, &v, &depth))
      {
        continue;
      }
      zbuf.add(u, v, depth);  // every surface point occludes, whatever its label
      in_image_[j] = 1;
      if (!img_ptr || r2 > label_r2 || cfg_.target != "points")
      {
        continue;
      }
      const int cls = compactClass(img.at(int(u), int(v)));
      if (cls >= 0)
      {
        double w = rangeWeight(std::sqrt(r2));
        if (cfg_.edge_px > 0 && nearLabelEdge(img, int(u), int(v)))
        {
          w *= cfg_.edge_weight;
        }
        cands_.push_back({ local, u, v, depth, cls, j, w });
      }
    }

    const glm::dvec3 cam_world = pose_img.apply(cam_.centreInLidar());
    ohm::Voxel<const float> occ(&map_, map_.layout().occupancyLayer());
    votes_.clear();
    lidar_votes_.clear();
    const auto vote_into = [](FrameVotes &votes, const ohm::Key &key, int cls, double w) {
      auto it = votes.find(key);
      if (it == votes.end())
      {
        it = votes.emplace(key, std::array<float, kNumClasses + 1>{}).first;
      }
      it->second[cls] += float(w);
      it->second[kNumClasses] += 1.0f;
    };
    const auto vote = [&](const ohm::Key &key, int cls, double w) { vote_into(votes_, key, cls, w); };
    FrameVotes &lidar_votes = cfg_.lidar_store == "separate" ? lidar_votes_ : votes_;

    if (img_ptr && cfg_.target == "pixels")
    {
      const glm::dmat3 rot_world_cam = pose_img.rot * glm::transpose(cam_.rot_cam_lidar);
      for (int v = cfg_.pixel_stride / 2; v < img.height; v += cfg_.pixel_stride)
      {
        for (int u = cfg_.pixel_stride / 2; u < img.width; u += cfg_.pixel_stride)
        {
          const int cls = compactClass(img.at(u, v));
          if (cls < 0)
          {
            continue;
          }
          ++stats_.candidates;
          const double w_pix = (cfg_.edge_px > 0 && nearLabelEdge(img, u, v)) ? cfg_.edge_weight : 1.0;
          double max_depth = cfg_.label_range;
          if (cfg_.occlusion == "raycast-depth")
          {
            const double z_lidar = zbuf.nearest(u, v);
            if (!std::isfinite(z_lidar))
            {
              ++stats_.occluded;  // no lidar depth to constrain the ray
              continue;
            }
            max_depth = std::min(max_depth, z_lidar + cfg_.zb_tol_abs + cfg_.zb_tol_rel * z_lidar);
          }
          const glm::dvec3 ray_world = rot_world_cam * cam_.pixelRay(u, v);  // camera depth 1
          keys_.clear();
          ohm::calculateSegmentKeys(keys_, map_, cam_world + (0.5 / glm::length(ray_world)) * ray_world,
                                    cam_world + max_depth * ray_world, true);
          bool hit = false;
          for (const ohm::Key &k : keys_)
          {
            if (isOccupied(occ, k))
            {
              vote(k, cls,
                   cfg_.range_decay > 0 ? w_pix * rangeWeight(glm::length(map_.voxelCentreGlobal(k) - cam_world))
                                        : w_pix);
              hit = true;
              if (cfg_.occlusion != "none")
              {
                break;  // first visible surface only
              }
            }
          }
          if (!hit)
          {
            ++stats_.occluded;  // counts rays that labelled nothing
          }
        }
      }
    }

    for (const Candidate &c : cands_)
    {
      ++stats_.candidates;
      const glm::dvec3 pw = pose.apply(c.p_lidar);
      bool occluded = false;
      if (cfg_.occlusion == "zbuffer")
      {
        occluded = c.depth > zbuf.nearest(c.u, c.v) + cfg_.zb_tol_abs + cfg_.zb_tol_rel * c.depth;
      }
      else if (cfg_.occlusion == "raycast")
      {
        occluded = occludedInMap(occ, cam_world, pw);
      }
      if (on_decision)
      {
        on_decision({ c.idx, kClassIds[c.cls], occluded });
      }
      if (occluded)
      {
        ++stats_.occluded;
        continue;
      }
      vote(map_.voxelKey(pw), c.cls, c.weight);
    }
    occ.reset();

    if (point_labels)
    {
      const PointLabels &pl = *point_labels;
      for (uint32_t j = 0; j < scan.size() && j < pl.rellis_id.size(); ++j)
      {
        const glm::dvec3 local(scan[j].xyz);
        const double r2 = glm::dot(local, local);
        const bool camera_covers = in_image_[j] && ((cfg_.lidar_mode == "outside" && img_ptr) ||
                                                    cfg_.lidar_mode == "outside_fov");
        if (r2 < min_r2 || r2 > label_r2 || camera_covers)
        {
          continue;
        }
        const int cls = compactClass(pl.rellis_id[j]);
        if (cls < 0)
        {
          continue;
        }
        double w = cfg_.lidar_weight * rangeWeight(std::sqrt(r2));
        if (cfg_.lidar_use_conf && j < pl.conf.size())
        {
          w *= pl.conf[j] / 255.0;
        }
        vote_into(lidar_votes, map_.voxelKey(pose.apply(local)), cls, w);
      }
    }

    ohm::Voxel<SemanticVoxel> sem(&map_, sem_layer_);
    const auto commit = [&](const FrameVotes &votes, bool lidar_array) {
      for (const auto &kv : votes)
      {
        sem.setKey(kv.first);
        if (!sem.isValid())
        {
          continue;
        }
        const auto best = std::max_element(kv.second.begin(), kv.second.begin() + kNumClasses);
        const int cls = int(best - kv.second.begin());
        if (*best <= 0.0f)
        {
          continue;
        }
        int amount = 1;
        if (cfg_.weighted_votes)
        {
          // winner's weight per observation of this voxel in this frame, in (0, 1] for weights <= 1
          const double share = *best / std::max(1.0f, kv.second[kNumClasses]);
          amount = std::clamp(int(std::lround(4.0 * share)), 1, 4);
        }
        SemanticVoxel s;
        sem.read(&s);
        addObservation(lidar_array ? s.lidar : s.count, cls, cfg_.fusion, amount);
        static const int person = compactClass(17), vehicle = compactClass(8);
        if (cls == person || cls == vehicle)
        {
          s.moving_scan = uint16_t(stats_.scans) ? uint16_t(stats_.scans) : uint16_t(1);
        }
        sem.write(s);
        ++stats_.votes;
        if (cfg_.dynamic_hold > 0 && isDynamic(s))
        {
          // only a moving-class vote refreshes the stamp; other votes (e.g. ground returns where a person stood, or a
          // person's return the network missed) start tracking an untracked voxel but do not keep it alive
          if (cls == person || cls == vehicle)
          {
            dynamic_[kv.first] = stats_.scans;
          }
          else
          {
            dynamic_.emplace(kv.first, stats_.scans);
          }
        }
      }
    };
    commit(votes_, false);
    commit(lidar_votes_, true);
  }

  /// Free-space updates for dynamic voxels not labelled dynamic for dynamic_hold scans (see the header comment).
  void clearStaleDynamic()
  {
    if (dynamic_.empty())
    {
      return;
    }
    // Only stale voxels need the occupancy test: skip the GPU -> CPU copy on scans without any.
    bool any_stale = false;
    for (const auto &kv : dynamic_)
    {
      if (stats_.scans - kv.second > size_t(cfg_.dynamic_hold))
      {
        any_stale = true;
        break;
      }
    }
    if (!any_stale)
    {
      return;
    }
    sync();
    ohm::Voxel<const float> occ(&map_, map_.layout().occupancyLayer());
    ohm::Voxel<const SemanticVoxel> sem(&map_, sem_layer_);
    rays_.clear();
    const double eps = 0.05 * map_.resolution();
    for (auto it = dynamic_.begin(); it != dynamic_.end();)
    {
      if (stats_.scans - it->second <= size_t(cfg_.dynamic_hold))
      {
        ++it;
        continue;
      }
      sem.setKey(it->first);
      SemanticVoxel s;
      sem.read(&s);
      if (!isDynamic(s))
      {
        it = dynamic_.erase(it);  // relabelled meanwhile
        continue;
      }
      if (isOccupied(occ, it->first))
      {
        // a ray that starts and ends inside the voxel, end point free: one miss on this voxel only
        const glm::dvec3 centre = map_.voxelCentreGlobal(it->first);
        for (int m = 0; m < cfg_.dynamic_misses; ++m)
        {
          rays_.push_back(centre - glm::dvec3(0, 0, eps));
          rays_.push_back(centre);
        }
        ++it;
        continue;
      }
      ++stats_.dynamic_cleared;
      it = dynamic_.erase(it);
    }
    occ.reset();
    sem.reset();
    if (!rays_.empty())
    {
      plainMapper()->integrateRays(rays_.data(), rays_.size(), nullptr, nullptr, ohm::kRfEndPointAsFree);
    }
  }

  MapperConfig cfg_;
  Camera cam_;
  std::vector<glm::vec3> beam_dirs_;
  ohm::OccupancyMap map_;
  int sem_layer_ = -1;
  std::unique_ptr<ohm::NdtMap> ndt_;           // declared after map_: destroyed before it
  std::unique_ptr<ohm::RayMapper> mapper_;
  std::unique_ptr<ohm::RayMapper> aux_mapper_;  // plain occupancy rays (sky, clearing) when mapper_ is NDT

  /// Mapper for rays that need plain occupancy semantics (ray flags the NDT mapper ignores).
  ohm::RayMapper *plainMapper() { return aux_mapper_ ? aux_mapper_.get() : mapper_.get(); }
#ifdef RSM_WITH_GPU
  ohm::GpuMap *gpu_ = nullptr;
#endif
  MapperStats stats_;
  std::vector<glm::dvec3> rays_;
  std::vector<Candidate> cands_;
  std::vector<uint8_t> in_image_;
  ohm::KeyList keys_;
  FrameVotes votes_, lidar_votes_;
  std::unordered_map<ohm::Key, size_t, ohm::KeyHash> dynamic_;  ///< dynamic voxel -> scan of its last dynamic vote
};
}  // namespace rsm
