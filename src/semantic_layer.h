// Custom ohm voxel layer "semantic": per-voxel observation counts for each RELLIS-3D class.
//
// Camera and lidar-label votes are kept in separate count arrays when the mapper stores them separately
// (lidar_store separate); with joint storage every vote goes into `count` and `lidar` stays zero. fusedCounts() gives
// the counts a reader should use: the camera's when it has at least min_camera votes, otherwise the lidar's (camera
// priority). The voxel also counts the lidar returns that fell into it within the water intensity range window and how
// many of those were dark (water cue, traversability.h), and the scan of its last person / vehicle vote (moving
// objects: readers treat a moving-labelled voxel as an obstacle only while that vote is recent).
//
// Multi-frame fusion is a categorical Bayes filter with a symmetric observation model
// P(z = c | true c) = p, P(z = c' | c) = (1 - p) / (C - 1); its log posterior is linear in the per-class counts, so
// storing counts is sufficient and the MAP label is the arg-max count. Counts are uint8; when one would overflow all
// counts of the voxel are halved, which keeps their ratios and mildly favours recent observations.
#pragma once

#include <ohm/DataType.h>
#include <ohm/MapLayer.h>
#include <ohm/MapLayout.h>
#include <ohm/OccupancyMap.h>
#include <ohm/VoxelData.h>
#include <ohm/VoxelLayout.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace rsm
{
/// RELLIS-3D class ids kept in the map (void = 0 and sky = 7 have no 3D surface and are dropped).
constexpr std::array<int, 18> kClassIds = { 1, 3, 4, 5, 6, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34 };
constexpr int kNumClasses = int(kClassIds.size());
constexpr int kSemanticBytes = 48;  // 2 x 18 counts + 2 return counts + 10 reserved, keeps 8-byte alignment

/// RELLIS id -> compact index into SemanticVoxel::count, or -1 if not mapped.
inline int compactClass(int rellis_id)
{
  for (int i = 0; i < kNumClasses; ++i)
  {
    if (kClassIds[i] == rellis_id)
    {
      return i;
    }
  }
  return -1;
}

struct SemanticVoxel
{
  uint8_t count[kNumClasses];  ///< camera votes (all votes with joint storage)
  uint8_t lidar[kNumClasses];  ///< lidar-label votes (separate storage only)
  uint8_t ret_window;          ///< lidar returns in the water intensity range window
  uint8_t ret_dark;            ///< ... of which below the dark intensity threshold
  uint16_t moving_scan;        ///< scan number (mod 65536, never 0) of the last person / vehicle vote; 0 = none
  uint8_t reserved[kSemanticBytes - 2 * kNumClasses - 4];
};
static_assert(sizeof(SemanticVoxel) == kSemanticBytes, "SemanticVoxel layout");

/// Exported per-voxel semantics (24 bytes, the record layout of <prefix>_semantic.bin): fused counts and return counts.
struct SemanticExport
{
  uint8_t count[kNumClasses];
  uint8_t ret_window, ret_dark;
  uint8_t reserved[4];
};
static_assert(sizeof(SemanticExport) == 24, "SemanticExport layout");

/// Counts a reader should use: camera votes when they total at least max(1, min_camera), else the lidar votes when
/// there are any, else the (few) camera votes.
inline const uint8_t *fusedCounts(const SemanticVoxel &v, int min_camera = 1)
{
  int cam = 0, lid = 0;
  for (int i = 0; i < kNumClasses; ++i)
  {
    cam += v.count[i];
    lid += v.lidar[i];
  }
  return (cam >= std::max(1, min_camera) || lid == 0) ? v.count : v.lidar;
}

/// Scans since the voxel's last moving-class vote (uint16 arithmetic, valid up to 65535 scans); 65535 if none.
inline int movingAge(const SemanticVoxel &v, uint32_t now_scan)
{
  return v.moving_scan == 0 ? 65535 : int(uint16_t(uint16_t(now_scan) - v.moving_scan));
}

/// One return in the water window; dark = below the intensity threshold.
inline void addReturn(SemanticVoxel &v, bool dark)
{
  if (v.ret_window == 255)
  {
    v.ret_window = uint8_t(v.ret_window / 2);
    v.ret_dark = uint8_t(v.ret_dark / 2);
  }
  ++v.ret_window;
  v.ret_dark = uint8_t(v.ret_dark + dark);
}

inline const char *semanticLayerName()
{
  return "semantic";
}

/// Add the semantic layer to @p map if missing. Returns its layer index.
inline int addSemanticLayer(ohm::OccupancyMap &map)
{
  if (const ohm::MapLayer *existing = map.layout().layer(semanticLayerName()))
  {
    return int(existing->layerIndex());
  }
  ohm::MapLayout layout = map.layout();
  ohm::MapLayer *layer = layout.addLayer(semanticLayerName());
  ohm::VoxelLayout voxel = layer->voxelLayout();
  for (int i = 0; i < kSemanticBytes; ++i)
  {
    const std::string name = i < kNumClasses ? "c" + std::to_string(kClassIds[i]) : "r" + std::to_string(i);
    voxel.addMember(name.c_str(), ohm::DataType::kUInt8, 0);
  }
  if (layer->voxelByteSize() != sizeof(SemanticVoxel))
  {
    throw std::runtime_error("semantic layer size mismatch: " + std::to_string(layer->voxelByteSize()));
  }
  map.updateLayout(layout);
  return int(map.layout().layer(semanticLayerName())->layerIndex());
}

enum class Fusion
{
  kCount,  ///< accumulate counts over frames (Bayes filter above)
  kLast    ///< keep only the most recent observation (single-frame baseline)
};

/// Add `amount` (>= 1) observations of cls to one count array (SemanticVoxel::count or ::lidar).
inline void addObservation(uint8_t (&count)[kNumClasses], int cls, Fusion fusion, int amount = 1)
{
  if (fusion == Fusion::kLast)
  {
    for (uint8_t &c : count)
    {
      c = 0;
    }
    count[cls] = 1;
    return;
  }
  while (count[cls] + amount > 255)
  {
    for (uint8_t &c : count)
    {
      c = uint8_t(c / 2);
    }
  }
  count[cls] = uint8_t(count[cls] + amount);
}
}  // namespace rsm
