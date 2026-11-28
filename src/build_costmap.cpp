// Traversability cost grid (traversability.h) from a saved semantic map, for offline checks against
// scripts/traversability.py and for timing.
//
// Usage: build_costmap <map.ohm> <out.bin> --centre X Y Z [--half-size M] [--zmin Z --zmax Z]
//                      [--vehicle-height M] [--keep-dynamic 1] [--min-camera N] [--water-share F] [--water-grow M]
//                      [--max-grass M] [--min-water-cells N] [--dynamic-hold SCANS --now-scan N (N = "scans" of the map's _stats.txt)]
// out.bin: int32 nx, ny, key_x0, key_y0; float64 res; then float32 arrays (ny x nx, row-major) cost, ground_z,
// obstacle_h, clearance, water (0 none, 1 camera, 2 grown by the lidar cue).

#include "semantic_layer.h"
#include "traversability.h"

#include <ohm/MapLayout.h>
#include <ohm/MapSerialise.h>

#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>

int main(int argc, char **argv)
{
  if (argc < 3)
  {
    std::cerr << "usage: " << argv[0] << " <map.ohm> <out.bin> --centre X Y Z [--half-size M] [--zmin Z --zmax Z]"
              << " [--vehicle-height M] [--keep-dynamic 1]\n";
    return 1;
  }
  rsm::TravConfig cfg;
  glm::dvec3 centre(0.0);
  double zmin = std::numeric_limits<double>::quiet_NaN(), zmax = zmin;
  for (int a = 3; a < argc; ++a)
  {
    const std::string k = argv[a];
    if (k == "--centre" && a + 3 < argc)
    {
      centre = { std::stod(argv[a + 1]), std::stod(argv[a + 2]), std::stod(argv[a + 3]) };
      a += 3;
    }
    else if (k == "--half-size" && a + 1 < argc) cfg.half_size = std::stod(argv[++a]);
    else if (k == "--zmin" && a + 1 < argc) zmin = std::stod(argv[++a]);
    else if (k == "--zmax" && a + 1 < argc) zmax = std::stod(argv[++a]);
    else if (k == "--vehicle-height" && a + 1 < argc) cfg.vehicle_height = std::stod(argv[++a]);
    else if (k == "--keep-dynamic" && a + 1 < argc) cfg.remove_dynamic = std::string(argv[++a]) == "0";
    else if (k == "--min-camera" && a + 1 < argc) cfg.min_camera = std::stoi(argv[++a]);
    else if (k == "--max-grass" && a + 1 < argc) cfg.max_grass = std::stod(argv[++a]);
    else if (k == "--min-water-cells" && a + 1 < argc) cfg.min_water_cells = std::stoi(argv[++a]);
    else if (k == "--dynamic-hold" && a + 1 < argc) cfg.dynamic_hold = std::stoi(argv[++a]);
    else if (k == "--now-scan" && a + 1 < argc) cfg.now_scan = uint32_t(std::stoul(argv[++a]));
    else if (k == "--water-share" && a + 1 < argc) cfg.water_share = std::stod(argv[++a]);
    else if (k == "--water-grow" && a + 1 < argc) cfg.water_grow = std::stod(argv[++a]);
    else
    {
      std::cerr << "bad option " << k << "\n";
      return 1;
    }
  }
  if (!std::isnan(zmin) && !std::isnan(zmax))
  {
    cfg.z_below = centre.z - zmin;
    cfg.z_above = zmax - centre.z;
  }

  ohm::OccupancyMap map;
  if (const int err = ohm::load(argv[1], map))
  {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  const ohm::MapLayer *layer = map.layout().layer(rsm::semanticLayerName());
  const int sem_layer = layer ? int(layer->layerIndex()) : -1;
  const auto t0 = std::chrono::steady_clock::now();
  const rsm::CostGrid g = rsm::computeCostGrid(map, sem_layer, centre, cfg);
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  FILE *f = std::fopen(argv[2], "wb");
  const int32_t hdr[4] = { g.nx, g.ny, g.key_x0, g.key_y0 };
  std::fwrite(hdr, sizeof(hdr), 1, f);
  std::fwrite(&g.res, sizeof(double), 1, f);
  for (const std::vector<float> *v : { &g.cost, &g.ground_z, &g.obstacle_h, &g.clearance })
  {
    std::fwrite(v->data(), sizeof(float), v->size(), f);
  }
  const std::vector<float> water(g.water.begin(), g.water.end());
  std::fwrite(water.data(), sizeof(float), water.size(), f);
  std::fclose(f);
  size_t lethal = 0, known = 0, water_cam = 0, water_grown = 0;
  for (size_t i = 0; i < g.cost.size(); ++i)
  {
    known += g.cost[i] != rsm::CostGrid::kUnknown;
    lethal += g.cost[i] == rsm::CostGrid::kLethal;
    water_cam += g.water[i] == 1;
    water_grown += g.water[i] == 2;
  }
  std::cout << "grid " << g.nx << " x " << g.ny << " (semantic layer " << (sem_layer >= 0 ? "yes" : "no")
            << "), known " << known << ", lethal " << lethal << ", water " << water_cam << " camera + " << water_grown
            << " grown, " << sec << " s\n";
  return 0;
}
