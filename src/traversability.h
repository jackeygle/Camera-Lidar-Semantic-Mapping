// Traversability cost grid around a point, computed from the occupancy + semantic layers of a SemanticMapper map.
// C++ port of scripts/analyse_geometry.py (ground, obstacles, overhead clearance) and scripts/traversability.py
// (cost rules) for use on the vehicle; restricted to a local window so it can run every second.
//
// Per column (map resolution) of the window:
//   ground     lowest occupied voxel; kept when within max_ground_step of the 10th percentile of the column minima
//              within ref_window (rejects canopy over unseen ground and multipath below it); other columns are filled
//              with the mean of kept columns within fill_radius
//   overhead   occupied voxel above ground + ground_band with >= min_gap of observed free voxels directly below it
//   obstacle   occupied voxels in (ground + ground_band, min(ground + obstacle_top, lowest overhead)); height = top
//   classes    majority semantic class of the ground band and of the obstacle voxels (voxel class = arg-max of the
//              fused counts, camera priority with min_camera, semantic_layer.h)
//   water      camera water: ground or obstacle class water / puddle. Lidar growth: a column within water_grow
//              (Manhattan distance in cells) of camera water whose ground band has >= water_min_returns returns in the
//              intensity window and a dark share >= water_share becomes water too (class water if water is in reach,
//              else puddle). The camera finds puddles but misses their extent; dark lidar returns alone are not
//              specific (wet or shaded ground), near a camera puddle they are. min_water_cells > 0: water regions
//              (cells within Manhattan distance 5, i.e. gaps up to 0.8 m at 0.2 m cells) with fewer cells are dropped:
//              on held-out RELLIS frames false regions were mostly a few cells, real puddles larger (scripts/water_size.py).
// Moving classes (person, vehicle) are treated as free space first: people walking ahead of the vehicle leave
// trails of occupied voxels that free-space rays clear only slowly. With dynamic_hold > 0 only stale ones are: a
// moving-labelled voxel whose last person / vehicle vote is at most dynamic_hold scans before now_scan stays an
// obstacle (a person in front of the vehicle now); remove_dynamic = false keeps all of them.
// Cost: LETHAL for water, overhead clearance < vehicle_height, slope > max_slope (over 1 m) or step > max_step (over
// 0.4 m) on the median-filtered ground, or something taller than ground_clearance that is a tree / pole / fence / log /
// barrier / rubble / building / object / unlabelled, or a bush taller than max_bush. Otherwise a cost in [0, 1]:
// dirt/asphalt/concrete 0, grass 0.1 (0.3 if taller than ground_clearance), bush 0.5, mud 0.6, puddle 0.7, other 0.2.
// max_grass > 0: "grass" taller than max_grass is lethal like a tall bush (ground-type labels high above the ground
// are mostly mislabelled vegetation or obstacles: scripts/consistency_check.py).
#pragma once

#include "semantic_layer.h"

#include <ohm/OccupancyMap.h>
#include <ohm/VoxelData.h>

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace rsm
{
struct TravConfig
{
  double half_size = 30.0;              ///< window half width around the centre [m]
  double z_below = 8.0, z_above = 12.0;  ///< vertical search window around the centre height [m]
  double max_ground_step = 1.0, ref_window = 6.0, fill_radius = 3.0;
  double ground_band = 0.3, obstacle_top = 3.0, min_gap = 0.6;
  double vehicle_height = 1.5, ground_clearance = 0.3, max_slope_deg = 20.0, max_step = 0.3, max_bush = 1.0;
  double ground_smooth = 1.0;
  bool remove_dynamic = true;
  int dynamic_hold = 0;   // > 0: remove only moving voxels not voted moving within this many scans before now_scan
  uint32_t now_scan = 0;  // mapper scan count at the time of the cost map (SemanticMapper::stats().scans)
  int min_camera = 1;
  double max_grass = 0.0;  // 0 = off
  double water_share = 0.3, water_grow = 1.0;
  int water_min_returns = 3;
  int min_water_cells = 0;  // 0 = keep every water region
};

struct CostGrid
{
  static constexpr float kUnknown = -1.0f, kLethal = 2.0f;
  int nx = 0, ny = 0;
  int key_x0 = 0, key_y0 = 0;  ///< global voxel index of cell (0, 0): cell centre x = (key_x0 + i + 0.5) * res
  double res = 0.2;
  std::vector<float> cost;       ///< kUnknown, kLethal or [0, 1]
  std::vector<float> ground_z;   ///< NaN where unknown
  std::vector<float> obstacle_h;  ///< 0 where none
  std::vector<float> clearance;  ///< NaN where no overhead structure
  std::vector<uint8_t> water;    ///< 0 none, 1 camera water, 2 grown by the lidar intensity cue

  size_t idx(int i, int j) const { return size_t(j) * nx + i; }
};

namespace detail
{
enum : int8_t
{
  kUnobserved = 0,
  kFree = 1,
  kOcc = 2
};

inline int classOf(const char *name)
{
  for (int i = 0; i < kNumClasses; ++i)
  {
    static const char *names[kNumClasses] = { "dirt", "grass", "tree",     "pole",   "water", "vehicle",
                                              "object", "asphalt", "building", "log",    "person", "fence",
                                              "bush", "concrete", "barrier",  "puddle", "mud",    "rubble" };
    if (std::string(names[i]) == name)
    {
      return i;
    }
  }
  return -1;
}
}  // namespace detail

/// Cost grid of the window centred on `centre` (world frame).
inline CostGrid computeCostGrid(const ohm::OccupancyMap &map, int sem_layer, const glm::dvec3 &centre,
                                const TravConfig &c)
{
  using namespace detail;
  const double res = map.resolution();
  CostGrid g;
  g.res = res;
  const int half = int(std::ceil(c.half_size / res));
  g.key_x0 = int(std::floor(centre.x / res)) - half;
  g.key_y0 = int(std::floor(centre.y / res)) - half;
  const int kz0 = int(std::floor((centre.z - c.z_below) / res));
  g.nx = g.ny = 2 * half + 1;
  const int nz = int(std::ceil((c.z_below + c.z_above) / res)) + 1;
  const int nx = g.nx, ny = g.ny;
  const size_t ncol = size_t(nx) * ny;
  auto vidx = [&](int i, int j, int k) { return (size_t(j) * nx + i) * nz + k; };

  // --- voxel states and classes ---
  std::vector<int8_t> state(ncol * nz, kUnobserved), sem(ncol * nz, -1);
  std::vector<uint8_t> ret_win(ncol * nz, 0), ret_dark(ncol * nz, 0);
  ohm::Voxel<const float> occ(&map, map.layout().occupancyLayer());
  ohm::Voxel<const SemanticVoxel> semv(&map, sem_layer);
  const float threshold = map.occupancyThresholdValue();
  const int c_person = classOf("person"), c_vehicle = classOf("vehicle");
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      ohm::Key key = map.voxelKey(glm::dvec3((g.key_x0 + i + 0.5) * res, (g.key_y0 + j + 0.5) * res,
                                             (kz0 + 0.5) * res));
      for (int k = 0; k < nz; ++k)
      {
        if (k > 0)
        {
          map.stepKey(key, 2, 1);  // next voxel up: cheaper than a fresh key from a position
        }
        occ.setKey(key);
        if (!occ.isValid())
        {
          continue;
        }
        float v;
        occ.read(&v);
        if (std::isinf(v))
        {
          continue;
        }
        int8_t s = v >= threshold ? kOcc : kFree;
        int8_t cls = -1;
        int age = 65535;
        if (sem_layer >= 0)
        {
          semv.setKey(key);
          if (semv.isValid())
          {
            SemanticVoxel sv;
            semv.read(&sv);
            // returns count wherever they fell: weak water returns often leave their voxel free
            ret_win[vidx(i, j, k)] = sv.ret_window;
            ret_dark[vidx(i, j, k)] = sv.ret_dark;
            age = movingAge(sv, c.now_scan);
            const uint8_t *counts = fusedCounts(sv, c.min_camera);
            const uint8_t *best = std::max_element(counts, counts + kNumClasses);
            if (s == kOcc && *best > 0)
            {
              cls = int8_t(best - counts);
            }
          }
        }
        if (s == kOcc)
        {
          const bool recent = c.dynamic_hold > 0 && age <= c.dynamic_hold;
          if (c.remove_dynamic && (cls == c_person || cls == c_vehicle) && !recent)
          {
            s = kFree;
            cls = -1;
          }
        }
        state[vidx(i, j, k)] = s;
        sem[vidx(i, j, k)] = cls;
      }
    }
  }
  occ.reset();
  semv.reset();

  // --- ground: lowest occupied voxel, outlier rejection against a local 10th percentile, hole filling ---
  std::vector<int> g_raw(ncol, -1);
  for (size_t col = 0; col < ncol; ++col)
  {
    for (int k = 0; k < nz; ++k)
    {
      if (state[col * nz + k] == kOcc)
      {
        g_raw[col] = k;
        break;
      }
    }
  }
  // integral histograms of g_raw over z (empty columns count as +inf, as in the Python percentile filter)
  const int w = int(std::lround(c.ref_window / res)) | 1, wr = w / 2;
  std::vector<int> integral(size_t(nz) * (nx + 1) * (ny + 1), 0);
  auto I = [&](int b, int i, int j) -> int & { return integral[(size_t(b) * (ny + 1) + j) * (nx + 1) + i]; };
  for (int b = 0; b < nz; ++b)
  {
    for (int j = 0; j < ny; ++j)
    {
      for (int i = 0; i < nx; ++i)
      {
        I(b, i + 1, j + 1) = (g_raw[g.idx(i, j)] == b) + I(b, i, j + 1) + I(b, i + 1, j) - I(b, i, j);
      }
    }
  }
  const int step_cells = int(c.max_ground_step / res);
  std::vector<uint8_t> observed(ncol, 0);
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      const int gr = g_raw[g.idx(i, j)];
      if (gr < 0)
      {
        continue;
      }
      const int i0 = std::max(0, i - wr), i1 = std::min(nx, i + wr + 1);
      const int j0 = std::max(0, j - wr), j1 = std::min(ny, j + wr + 1);
      // 10th percentile of the window (scipy percentile_filter rank), window truncated at the grid border
      const int rank = int(double(i1 - i0) * (j1 - j0) * 0.10);
      int cum = 0, ref = -1;
      for (int b = 0; b < nz; ++b)
      {
        cum += I(b, i1, j1) - I(b, i0, j1) - I(b, i1, j0) + I(b, i0, j0);
        if (cum > rank)
        {
          ref = b;
          break;
        }
      }
      observed[g.idx(i, j)] = ref >= 0 && std::abs(gr - ref) <= step_cells;
    }
  }
  const int fr = int(std::lround(c.fill_radius / res));
  std::vector<int> gi(ncol, -1);
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      if (observed[g.idx(i, j)])
      {
        gi[g.idx(i, j)] = g_raw[g.idx(i, j)];
        continue;
      }
      double sum = 0;
      int n = 0;
      for (int dj = -fr; dj <= fr; ++dj)
      {
        for (int di = -fr; di <= fr; ++di)
        {
          const int ii = i + di, jj = j + dj;
          if (di * di + dj * dj > fr * fr || ii < 0 || jj < 0 || ii >= nx || jj >= ny || !observed[g.idx(ii, jj)])
          {
            continue;
          }
          sum += g_raw[g.idx(ii, jj)];
          ++n;
        }
      }
      if (n > 0)
      {
        gi[g.idx(i, j)] = int(std::lround(sum / n));
      }
    }
  }

  // --- per column structure and classes ---
  const int band = int(std::ceil(c.ground_band / res)), top = int(std::floor(c.obstacle_top / res));
  const int gap = int(std::ceil(c.min_gap / res));
  g.cost.assign(ncol, CostGrid::kUnknown);
  g.ground_z.assign(ncol, std::numeric_limits<float>::quiet_NaN());
  g.obstacle_h.assign(ncol, 0.0f);
  g.clearance.assign(ncol, std::numeric_limits<float>::quiet_NaN());
  std::vector<int8_t> ground_cls(ncol, -1), obst_cls(ncol, -1);
  std::vector<uint8_t> overhead_low(ncol, 0);
  std::vector<int> band_win(ncol, 0), band_dark(ncol, 0);
  for (size_t col = 0; col < ncol; ++col)
  {
    const int gz = gi[col];
    if (gz < 0)
    {
      continue;
    }
    g.ground_z[col] = float((kz0 + gz + 0.5) * res);
    const int8_t *st = &state[col * nz];
    const int8_t *sc = &sem[col * nz];
    int overhead = -1, last_nonfree = -1;
    for (int k = 0; k < nz; ++k)
    {
      const int run_below = k - 1 - last_nonfree;  // free voxels directly below k
      if (st[k] == kOcc && k - gz > band && run_below >= gap)
      {
        overhead = k;
        break;
      }
      if (st[k] != kFree)
      {
        last_nonfree = k;
      }
    }
    const int limit = overhead >= 0 ? overhead : gz + top + 1;
    int obst_top = -1;
    std::array<int, kNumClasses> gcount{}, ocount{};
    for (int k = std::max(0, gz - 1); k < nz && k < limit; ++k)
    {
      if (st[k] != kOcc)
      {
        continue;
      }
      const int rel = k - gz;
      if (rel <= band)
      {
        if (sc[k] >= 0)
        {
          ++gcount[sc[k]];
        }
      }
      else if (rel <= top)
      {
        obst_top = k;
        if (sc[k] >= 0)
        {
          ++ocount[sc[k]];
        }
      }
    }
    for (int k = std::max(0, gz - band); k <= gz + band && k < nz; ++k)
    {
      band_win[col] += ret_win[col * nz + k];
      band_dark[col] += ret_dark[col * nz + k];
    }
    auto majority = [](const std::array<int, kNumClasses> &cnt) {
      const auto it = std::max_element(cnt.begin(), cnt.end());
      return int8_t(*it > 0 ? it - cnt.begin() : -1);
    };
    ground_cls[col] = majority(gcount);
    obst_cls[col] = majority(ocount);
    if (obst_top >= 0)
    {
      g.obstacle_h[col] = float((obst_top - gz) * res);
    }
    if (overhead >= 0)
    {
      g.clearance[col] = float((overhead - gz) * res);
      overhead_low[col] = g.clearance[col] < c.vehicle_height;
    }
  }

  // --- water: camera water grown over dark lidar ground ---
  const int c_dirt = classOf("dirt"), c_asphalt = classOf("asphalt"), c_concrete = classOf("concrete");
  const int c_grass = classOf("grass"), c_mud = classOf("mud"), c_puddle = classOf("puddle"), c_bush = classOf("bush");
  const int c_water = classOf("water");
  g.water.assign(ncol, 0);
  for (size_t col = 0; col < ncol; ++col)
  {
    const int gc = ground_cls[col], oc = obst_cls[col];
    g.water[col] = (gc == c_water || gc == c_puddle || oc == c_water || oc == c_puddle) ? 1 : 0;
  }
  const int reach = int(std::lround(c.water_grow / res));
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      const size_t col = g.idx(i, j);
      if (g.water[col] || gi[col] < 0 || band_win[col] < c.water_min_returns ||
          band_dark[col] < c.water_share * band_win[col])
      {
        continue;
      }
      int found = -1;
      for (int dj = -reach; dj <= reach && found != c_water; ++dj)
      {
        for (int di = -reach + std::abs(dj); di <= reach - std::abs(dj); ++di)
        {
          const int ii = i + di, jj = j + dj;
          if (ii < 0 || jj < 0 || ii >= nx || jj >= ny || g.water[g.idx(ii, jj)] != 1)
          {
            continue;
          }
          const size_t n = g.idx(ii, jj);
          found = (ground_cls[n] == c_water || obst_cls[n] == c_water) ? c_water : c_puddle;
          if (found == c_water)
          {
            break;
          }
        }
      }
      if (found >= 0)
      {
        g.water[col] = 2;
        ground_cls[col] = int8_t(found);  // grown cells are not themselves seeds (water == 2)
      }
    }
  }

  if (c.min_water_cells > 0)
  {
    std::vector<uint8_t> seen(ncol, 0);
    std::vector<size_t> region;
    for (size_t start = 0; start < ncol; ++start)
    {
      if (!g.water[start] || seen[start])
      {
        continue;
      }
      region.assign(1, start);
      seen[start] = 1;
      for (size_t r = 0; r < region.size(); ++r)
      {
        const int i = int(region[r] % size_t(nx)), j = int(region[r] / size_t(nx));
        for (int dj = -5; dj <= 5; ++dj)
        {
          for (int di = -5 + std::abs(dj); di <= 5 - std::abs(dj); ++di)
          {
            const int ii = i + di, jj = j + dj;
            if (ii < 0 || jj < 0 || ii >= nx || jj >= ny)
            {
              continue;
            }
            const size_t n = g.idx(ii, jj);
            if (g.water[n] && !seen[n])
            {
              seen[n] = 1;
              region.push_back(n);
            }
          }
        }
      }
      if (int(region.size()) < c.min_water_cells)
      {
        for (size_t col : region)
        {
          g.water[col] = 0;
          if (ground_cls[col] == c_water || ground_cls[col] == c_puddle)
          {
            ground_cls[col] = -1;
          }
          if (obst_cls[col] == c_water || obst_cls[col] == c_puddle)
          {
            obst_cls[col] = -1;
          }
        }
      }
    }
  }

  // --- costs ---
  const int lethal_names[] = { classOf("tree"), classOf("pole"), classOf("fence"), classOf("log"), c_person,
                               c_vehicle, classOf("barrier"), classOf("rubble"), classOf("building"),
                               classOf("object"), c_water };
  auto is_lethal_class = [&](int cls) { return std::find(std::begin(lethal_names), std::end(lethal_names), cls) !=
                                               std::end(lethal_names); };
  // median-filtered ground for slope / step
  const int sw = std::max(1, int(std::lround(c.ground_smooth / res))) | 1, swr = sw / 2;
  std::vector<float> zs(ncol, std::numeric_limits<float>::quiet_NaN());
  std::vector<float> win;
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      if (std::isnan(g.ground_z[g.idx(i, j)]))
      {
        continue;
      }
      win.clear();
      for (int dj = -swr; dj <= swr; ++dj)
      {
        for (int di = -swr; di <= swr; ++di)
        {
          const int ii = std::clamp(i + di, 0, nx - 1), jj = std::clamp(j + dj, 0, ny - 1);  // "nearest" border
          const float z = g.ground_z[g.idx(ii, jj)];
          if (!std::isnan(z))
          {
            win.push_back(z);
          }
        }
      }
      std::sort(win.begin(), win.end());
      const size_t n = win.size();
      zs[g.idx(i, j)] = n % 2 ? win[n / 2] : 0.5f * (win[n / 2 - 1] + win[n / 2]);
    }
  }
  const int ks = std::max(1, int(std::lround(1.0 / res))), s2 = std::max(1, int(std::lround(0.4 / res)));
  const double max_grad = std::tan(c.max_slope_deg * M_PI / 180.0);
  std::vector<uint8_t> terrain_lethal(ncol, 0);
  auto mark = [&](int i, int j, int di, int dj, int d, double limit, bool gradient) {
    const int ii = i + di * d, jj = j + dj * d;
    if (ii >= nx || jj >= ny)
    {
      return;
    }
    const float a = zs[g.idx(i, j)], b = zs[g.idx(ii, jj)];
    if (std::isnan(a) || std::isnan(b))
    {
      return;
    }
    const double v = gradient ? std::abs(b - a) / (d * res) : std::abs(b - a);
    if (v > limit)
    {
      terrain_lethal[g.idx(i, j)] = 1;  // as the Python version: marks the lower-index cell of the pair
    }
  };
  for (int j = 0; j < ny; ++j)
  {
    for (int i = 0; i < nx; ++i)
    {
      mark(i, j, 1, 0, ks, max_grad, true);
      mark(i, j, 0, 1, ks, max_grad, true);
      mark(i, j, 1, 0, s2, c.max_step, false);
      mark(i, j, 0, 1, s2, c.max_step, false);
    }
  }
  for (size_t col = 0; col < ncol; ++col)
  {
    if (std::isnan(g.ground_z[col]))
    {
      continue;
    }
    const int gc = ground_cls[col], oc = obst_cls[col];
    const float h = g.obstacle_h[col];
    const bool tall = h > c.ground_clearance;
    float cost = 0.2f;
    if (gc == c_dirt || gc == c_asphalt || gc == c_concrete)
      cost = 0.0f;
    else if (gc == c_grass)
      cost = 0.1f;
    else if (gc == c_mud)
      cost = 0.6f;
    else if (gc == c_puddle)
      cost = 0.7f;
    if (oc == c_grass && tall)
      cost = 0.3f;
    if (oc == c_bush && h <= c.max_bush)
      cost = 0.5f;
    bool lethal = (tall && (is_lethal_class(oc) || oc < 0)) || (oc == c_bush && h > c.max_bush) ||
                  (c.max_grass > 0 && oc == c_grass && h > c.max_grass);
    lethal = lethal || gc == c_water || oc == c_water || terrain_lethal[col] || overhead_low[col];
    g.cost[col] = lethal ? CostGrid::kLethal : cost;
  }
  return g;
}
}  // namespace rsm
