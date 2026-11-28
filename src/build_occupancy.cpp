// Step 1: integrate RELLIS-3D Ouster scans into an ohm probabilistic occupancy map.
//
// Each valid lidar point becomes a ray from the sensor origin (pose translation) to the point in the world frame.
// ohm decreases occupancy along the ray (free space) and increases it at the end voxel (hit).
//
// Usage: build_occupancy <seq_dir> <out_prefix> [--res 0.2] [--stride 1] [--first 0] [--last -1]
//                        [--min-range 2.0] [--max-range 40.0]
// Writes <out_prefix>.ohm and <out_prefix>_trajectory.txt (frame x y z of each integrated scan).

#include "rellis_io.h"

#include <ohm/MapSerialise.h>
#include <ohm/OccupancyMap.h>
#include <ohm/RayFilter.h>
#include <ohm/RayMapperOccupancy.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    std::cerr << "usage: " << argv[0] << " <seq_dir> <out_prefix> [--res R] [--stride N] [--first I] [--last I]"
              << " [--min-range M] [--max-range M]\n";
    return 1;
  }
  const std::string seq_dir = argv[1];
  const std::string out_prefix = argv[2];
  double res = 0.2;
  int stride = 1, first = 0, last = -1;
  double min_range = 2.0;  // drops no-return (0,0,0) points and returns from the vehicle itself
  double max_range = 40.0;
  for (int a = 3; a + 1 < argc; a += 2)
  {
    const std::string k = argv[a];
    const char *v = argv[a + 1];
    if (k == "--res")
      res = std::atof(v);
    else if (k == "--stride")
      stride = std::atoi(v);
    else if (k == "--first")
      first = std::atoi(v);
    else if (k == "--last")
      last = std::atoi(v);
    else if (k == "--min-range")
      min_range = std::atof(v);
    else if (k == "--max-range")
      max_range = std::atof(v);
    else
    {
      std::cerr << "unknown option " << k << "\n";
      return 1;
    }
  }

  const std::vector<rsm::Pose> poses = rsm::readPoses(seq_dir + "/poses.txt");
  if (last < 0 || last >= int(poses.size()))
  {
    last = int(poses.size()) - 1;
  }
  std::cout << "seq " << seq_dir << ": " << poses.size() << " poses, frames " << first << ".." << last << " stride "
            << stride << ", res " << res << " m, range [" << min_range << ", " << max_range << "] m\n";

  ohm::OccupancyMap map(res);
  // Rays longer than max_range are clipped: the clipped end is marked free rather than occupied.
  map.setRayFilter([max_range](glm::dvec3 *start, glm::dvec3 *end, unsigned *flags) {
    return ohm::clipRayFilter(start, end, flags, max_range);
  });
  ohm::RayMapperOccupancy mapper(&map);

  std::ofstream traj(out_prefix + "_trajectory.txt");
  std::vector<glm::dvec3> rays;
  size_t total_rays = 0;
  const auto t0 = std::chrono::steady_clock::now();
  const double min_r2 = min_range * min_range;

  for (int i = first; i <= last; i += stride)
  {
    const rsm::Pose &pose = poses[i];
    const std::vector<rsm::Point> scan = rsm::readScan(seq_dir + "/os1_cloud_node_kitti_bin/" + rsm::frameName(i, ".bin"));
    rays.clear();
    rays.reserve(2 * scan.size());
    for (const rsm::Point &p : scan)
    {
      const glm::dvec3 local(p.xyz);
      if (glm::dot(local, local) < min_r2)
      {
        continue;
      }
      rays.push_back(pose.trans);
      rays.push_back(pose.apply(local));
    }
    mapper.integrateRays(rays.data(), rays.size());
    total_rays += rays.size() / 2;
    traj << i << " " << pose.trans.x << " " << pose.trans.y << " " << pose.trans.z << "\n";

    if ((i - first) / stride % 50 == 0)
    {
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::cout << "frame " << i << "  rays " << total_rays << "  " << sec << " s" << std::endl;
    }
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "integrated " << total_rays << " rays in " << sec << " s (" << total_rays / sec / 1e6
            << " M rays/s), regions " << map.regionCount() << "\n";

  const int err = ohm::save(out_prefix + ".ohm", map);
  if (err)
  {
    std::cerr << "save failed: " << err << "\n";
    return 2;
  }
  std::cout << "saved " << out_prefix << ".ohm\n";
  return 0;
}
