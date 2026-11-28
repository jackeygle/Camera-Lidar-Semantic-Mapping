// Dump every observed voxel of an ohm map as float32 records (x, y, z, occupancy probability) for Python plotting.
// Unobserved voxels are skipped, so "unknown" = absent from the file.
//
// Usage: export_voxels <map.ohm> <out.bin> [--occupied-only]

#include <ohm/MapLayout.h>
#include <ohm/MapProbability.h>
#include <ohm/MapSerialise.h>
#include <ohm/OccupancyMap.h>
#include <ohm/VoxelData.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    std::cerr << "usage: " << argv[0] << " <map.ohm> <out.bin> [--occupied-only]\n";
    return 1;
  }
  const bool occupied_only = argc > 3 && std::strcmp(argv[3], "--occupied-only") == 0;

  ohm::OccupancyMap map;
  if (const int err = ohm::load(argv[1], map))
  {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }

  FILE *out = std::fopen(argv[2], "wb");
  if (!out)
  {
    std::cerr << "cannot open " << argv[2] << "\n";
    return 2;
  }

  ohm::Voxel<const float> occupancy(&map, map.layout().occupancyLayer());
  size_t n_occ = 0, n_free = 0;
  for (auto iter = map.begin(); iter != map.end(); ++iter)
  {
    occupancy.setKey(*iter);
    float value;
    occupancy.read(&value);
    if (std::isinf(value))  // unobservedOccupancyValue()
    {
      continue;
    }
    const bool occ = value >= map.occupancyThresholdValue();
    occ ? ++n_occ : ++n_free;
    if (occupied_only && !occ)
    {
      continue;
    }
    const glm::dvec3 c = map.voxelCentreGlobal(*iter);
    const float rec[4] = { float(c.x), float(c.y), float(c.z), ohm::valueToProbability(value) };
    std::fwrite(rec, sizeof(rec), 1, out);
  }
  std::fclose(out);
  std::cout << "resolution " << map.resolution() << " m, occupied " << n_occ << ", free " << n_free << "\n";
  return 0;
}
