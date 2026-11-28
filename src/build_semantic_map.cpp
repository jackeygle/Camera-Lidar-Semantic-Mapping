// Steps 2-4 offline: run SemanticMapper (semantic_mapper.h, which documents the algorithm options) over a RELLIS-3D
// sequence read from disk.
//
// Usage: build_semantic_map <seq_dir> <out_prefix> [options]   (see parseArgs)
// Writes <out_prefix>.ohm, <out_prefix>_semantic.bin (SemanticRecord for every voxel with at least one label) and
// <out_prefix>_stats.txt. With --dump-decisions 1, also <out_prefix>_decisions.bin: one DecisionRecord per labelled
// candidate point of the points target (frame, point index, image class, occluded flag).
// With --check-dynamic 1, after every scan the GT person / vehicle points of that scan (2-20 m) are looked up in the
// map: is their voxel occupied (an obstacle when moving classes are kept), and is it labelled person / vehicle (it
// would vanish from a costmap that drops moving classes)? And is that label stale (no moving vote within
// max(dynamic_hold, 10) scans: it would vanish from a costmap that drops only stale moving voxels)? Counts go to
// <out_prefix>_stats.txt.

#include "semantic_mapper.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>

namespace
{
struct Options
{
  std::string seq_dir, out_prefix;
  std::string label_dir = "pylon_camera_node_label_id";
  std::string lidar_label_dir;  // e.g. os1_cloud_node_salsanext (NNNNNN.label + NNNNNN.conf); empty = none
  int first = 0, last = -1, stride = 1;
  bool dump_decisions = false;
  bool use_camera = true;  // --camera 0: lidar labels only
  bool check_dynamic = false;
  rsm::MapperConfig cfg;
};

struct DecisionRecord
{
  uint32_t frame;
  uint32_t point;     ///< index into the scan
  uint8_t rellis_id;  ///< class read from the label image
  uint8_t occluded;
  uint8_t pad[2];
};

Options parseArgs(int argc, char **argv)
{
  if (argc < 3)
  {
    std::cerr << "usage: " << argv[0] << " <seq_dir> <out_prefix> [--labels DIR] [--res R] [--min-range M]"
              << " [--max-range M] [--label-range M] [--first I] [--last I] [--stride N]"
              << " [--occlusion none|zbuffer|raycast|raycast-depth] [--fusion count|last] [--zb-cell PX]"
              << " [--zb-tol-abs M] [--zb-tol-rel F] [--rc-margin M] [--rc-margin-rel F] [--dump-decisions 1]"
              << " [--target points|pixels] [--pixel-stride PX] [--sky-free 0|1|2] [--gpu 1]"
              << " [--lidar-labels DIR] [--lidar-weight W] [--lidar-mode all|outside] [--lidar-conf 1]"
              << " [--edge-px PX] [--edge-weight W] [--range-decay M] [--weighted-votes 1] [--camera 0]"
              << " [--lidar-store joint|separate] [--min-camera N] [--water-dark I] [--water-rmin M] [--water-rmax M]"
              << " [--dynamic-hold SCANS] [--dynamic-misses N] [--check-dynamic 1] [--occupancy-model occupancy|ndt]"
              << " [--ndt-noise M]\n";
    std::exit(1);
  }
  Options o;
  rsm::MapperConfig &c = o.cfg;
  o.seq_dir = argv[1];
  o.out_prefix = argv[2];
  for (int a = 3; a + 1 < argc; a += 2)
  {
    const std::string k = argv[a], v = argv[a + 1];
    if (k == "--labels") o.label_dir = v;
    else if (k == "--camera") o.use_camera = v != "0";
    else if (k == "--lidar-labels") o.lidar_label_dir = v;
    else if (k == "--lidar-weight") c.lidar_weight = std::stod(v);
    else if (k == "--lidar-mode") c.lidar_mode = v;
    else if (k == "--lidar-conf") c.lidar_use_conf = v != "0";
    else if (k == "--edge-px") c.edge_px = std::stoi(v);
    else if (k == "--edge-weight") c.edge_weight = std::stod(v);
    else if (k == "--range-decay") c.range_decay = std::stod(v);
    else if (k == "--weighted-votes") c.weighted_votes = v != "0";
    else if (k == "--lidar-store") c.lidar_store = v;
    else if (k == "--min-camera") c.min_camera = std::stoi(v);
    else if (k == "--water-dark") c.water_dark = std::stod(v);
    else if (k == "--water-rmin") c.water_rmin = std::stod(v);
    else if (k == "--water-rmax") c.water_rmax = std::stod(v);
    else if (k == "--dynamic-hold") c.dynamic_hold = std::stoi(v);
    else if (k == "--occupancy-model") c.occupancy_model = v;
    else if (k == "--ndt-noise") c.ndt_sensor_noise = std::stod(v);
    else if (k == "--dynamic-misses") c.dynamic_misses = std::stoi(v);
    else if (k == "--check-dynamic") o.check_dynamic = v != "0";
    else if (k == "--first") o.first = std::stoi(v);
    else if (k == "--last") o.last = std::stoi(v);
    else if (k == "--stride") o.stride = std::stoi(v);
    else if (k == "--dump-decisions") o.dump_decisions = v != "0";
    else if (k == "--res") c.res = std::stod(v);
    else if (k == "--min-range") c.min_range = std::stod(v);
    else if (k == "--max-range") c.max_range = std::stod(v);
    else if (k == "--label-range") c.label_range = std::stod(v);
    else if (k == "--occlusion") c.occlusion = v;
    else if (k == "--target") c.target = v;
    else if (k == "--pixel-stride") c.pixel_stride = std::stoi(v);
    else if (k == "--fusion") c.fusion = v == "last" ? rsm::Fusion::kLast : rsm::Fusion::kCount;
    else if (k == "--zb-cell") c.zb_cell = std::stoi(v);
    else if (k == "--zb-tol-abs") c.zb_tol_abs = std::stod(v);
    else if (k == "--zb-tol-rel") c.zb_tol_rel = std::stod(v);
    else if (k == "--rc-margin") c.rc_margin = std::stod(v);
    else if (k == "--rc-margin-rel") c.rc_margin_rel = std::stod(v);
    else if (k == "--sky-free") c.sky_free = std::stoi(v);
    else if (k == "--gpu") c.gpu = v != "0";
    else
    {
      std::cerr << "unknown option " << k << "\n";
      std::exit(1);
    }
  }
  return o;
}
}  // namespace

int main(int argc, char **argv)
{
  const Options o = parseArgs(argc, argv);
  const std::vector<rsm::Pose> poses = rsm::readPoses(o.seq_dir + "/poses.txt");
  const rsm::Camera cam = rsm::readCamera(o.seq_dir + "/rsm_calib.txt");
  const std::map<int, std::string> label_files =
    o.use_camera ? rsm::listFrameFiles(o.seq_dir + "/" + o.label_dir) : std::map<int, std::string>();
  const int last = (o.last < 0 || o.last >= int(poses.size())) ? int(poses.size()) - 1 : o.last;
  const rsm::MapperConfig &c = o.cfg;
  std::cout << "seq " << o.seq_dir << ": frames " << o.first << ".." << last << ", " << label_files.size()
            << " label images in " << o.label_dir << ", target " << c.target << ", occlusion " << c.occlusion
            << ", fusion " << (c.fusion == rsm::Fusion::kLast ? "last" : "count") << ", sky_free " << c.sky_free
            << ", res " << c.res << (c.gpu ? ", GPU occupancy" : ", CPU occupancy") << "\n";

  rsm::SemanticMapper mapper(
    c, cam, c.sky_free ? rsm::readBeamDirs(o.seq_dir + "/../ouster_beam_dirs.bin") : std::vector<glm::vec3>());
  FILE *decisions = o.dump_decisions ? std::fopen((o.out_prefix + "_decisions.bin").c_str(), "wb") : nullptr;
  const auto t0 = std::chrono::steady_clock::now();
  size_t dyn_points = 0, dyn_occupied = 0, dyn_occupied_labelled = 0, dyn_occupied_stale = 0;
  double check_sec = 0;

  for (int i = o.first; i <= last; ++i)
  {
    const auto lf = label_files.find(i);
    const bool labelled = lf != label_files.end();
    if (!labelled && (i - o.first) % o.stride != 0)
    {
      continue;  // stride thins the occupancy-only frames; labelled frames are always used
    }
    const std::vector<rsm::Point> scan =
      rsm::readScan(o.seq_dir + "/os1_cloud_node_kitti_bin/" + rsm::frameName(i, ".bin"));
    rsm::LabelImage img;
    if (labelled)
    {
      img = rsm::readLabelPng(lf->second);
    }
    rsm::PointLabels point_labels;
    bool has_point_labels = false;
    if (!o.lidar_label_dir.empty())
    {
      // frames without a label file (e.g. a held-out subset) just get no lidar labels
      const std::string base = o.seq_dir + "/" + o.lidar_label_dir + "/" + rsm::frameName(i, "");
      if (std::filesystem::exists(base + ".label"))
      {
        point_labels.rellis_id = rsm::readPointLabels(base + ".label");
        point_labels.conf = rsm::readBytes(base + ".conf");
        has_point_labels = true;
      }
    }
    std::function<void(const rsm::Decision &)> on_decision;
    if (decisions)
    {
      on_decision = [decisions, i](const rsm::Decision &d) {
        const DecisionRecord r{ uint32_t(i), d.point, uint8_t(d.rellis_id), uint8_t(d.occluded), { 0, 0 } };
        std::fwrite(&r, sizeof(r), 1, decisions);
      };
    }
    mapper.addScan(poses[i], scan, labelled ? &img : nullptr, on_decision, nullptr,
                   has_point_labels ? &point_labels : nullptr);
    const std::string gt_path =
      o.seq_dir + "/os1_cloud_node_semantickitti_label_id/" + rsm::frameName(i, ".label");
    if (o.check_dynamic && std::filesystem::exists(gt_path))
    {
      const auto c0 = std::chrono::steady_clock::now();
      const std::vector<uint16_t> gt = rsm::readPointLabels(gt_path);
      mapper.sync();  // once per scan: probe() would otherwise copy the GPU map back for every point
      for (size_t j = 0; j < scan.size() && j < gt.size(); ++j)
      {
        const glm::dvec3 local(scan[j].xyz);
        const double r2 = glm::dot(local, local);
        if ((gt[j] != 17 && gt[j] != 8) || r2 < 4.0 || r2 > 400.0)
        {
          continue;
        }
        int cls, age;
        const int st = mapper.probe(poses[i].apply(local), &cls, &age, false);
        ++dyn_points;
        dyn_occupied += st == 1;
        dyn_occupied_labelled += st == 1 && (cls == 17 || cls == 8);
        dyn_occupied_stale += st == 1 && (cls == 17 || cls == 8) && age > std::max(c.dynamic_hold, 10);
      }
      check_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
    }

    if (i % 200 == 0)
    {
      const rsm::MapperStats &s = mapper.stats();
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::cout << "frame " << i << "  labelled " << s.labelled_frames << "  candidates " << s.candidates
                << "  occluded " << s.occluded << "  " << sec << " s" << std::endl;
    }
  }
  mapper.sync();  // include outstanding GPU work in the timing
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - check_sec;
  if (decisions)
  {
    std::fclose(decisions);
  }

  const size_t n_sem_voxels = mapper.exportSemantic(o.out_prefix + "_semantic.bin");
  const rsm::MapperStats &s = mapper.stats();
  std::ofstream stats(o.out_prefix + "_stats.txt");
  stats << "sky_rays " << s.sky_rays << "\nlidar_frames " << s.lidar_frames << "\nlabelled_frames " << s.labelled_frames << "\ncandidates " << s.candidates
        << "\noccluded " << s.occluded << "\nwritten " << s.votes << "\nsemantic_voxels " << n_sem_voxels
        << "\nseconds " << sec << "\nsec_occupancy " << s.sec_occupancy << "\nsec_sync " << s.sec_sync
        << "\nsec_semantic " << s.sec_semantic << "\nsec_dynamic " << s.sec_dynamic << "\nscans " << s.scans << "\ndynamic_cleared " << s.dynamic_cleared
        << "\n";
  if (o.check_dynamic)
  {
    stats << "dyn_gt_points " << dyn_points << "\ndyn_occupied " << dyn_occupied << "\ndyn_occupied_labelled "
          << dyn_occupied_labelled << "\ndyn_occupied_stale " << dyn_occupied_stale << "\n";
    std::cout << "GT person/vehicle points (2-20 m) " << dyn_points << ": occupied "
              << (dyn_points ? double(dyn_occupied) / dyn_points : 0.0) << ", occupied and labelled moving "
              << (dyn_points ? double(dyn_occupied_labelled) / dyn_points : 0.0) << "\n";
  }
  std::cout << "done in " << sec << " s: labelled frames " << s.labelled_frames << ", candidates " << s.candidates
            << ", occluded/unlabelled " << s.occluded << " (" << (s.candidates ? 100.0 * s.occluded / s.candidates : 0.0)
            << "%), voxel votes " << s.votes << ", semantic voxels " << n_sem_voxels << "\n"
            << "time per scan " << 1000.0 * sec / std::max<size_t>(s.scans, 1) << " ms (occupancy "
            << 1000.0 * s.sec_occupancy / std::max<size_t>(s.scans, 1) << " ms/scan, sync "
            << 1000.0 * s.sec_sync / std::max<size_t>(s.labelled_frames, 1) << " ms/labelled, semantic "
            << 1000.0 * s.sec_semantic / std::max<size_t>(s.labelled_frames, 1) << " ms/labelled, dynamic "
            << 1000.0 * s.sec_dynamic / std::max<size_t>(s.scans, 1) << " ms/scan)\n";

  if (const int err = mapper.save(o.out_prefix + ".ohm"))
  {
    std::cerr << "save failed: " << err << "\n";
    return 2;
  }
  return 0;
}
