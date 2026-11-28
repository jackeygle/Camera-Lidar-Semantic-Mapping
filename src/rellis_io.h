// Readers for the RELLIS-3D KITTI-style layout (data/rellis/<seq>/...).
#pragma once

#include <glm/glm.hpp>

#include <png.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rsm
{
struct Point
{
  glm::vec3 xyz;
  float intensity;
};

/// Rigid transform: p_world = rot * p_sensor + trans.
struct Pose
{
  glm::dmat3 rot{ 1.0 };
  glm::dvec3 trans{ 0.0 };

  glm::dvec3 apply(const glm::dvec3 &p) const { return rot * p + trans; }
};

/// poses.txt: one row-major 3x4 matrix per line. calib.txt Tr is identity in RELLIS-3D, so these are
/// Ouster-sensor poses directly.
inline std::vector<Pose> readPoses(const std::string &path)
{
  std::ifstream in(path);
  if (!in)
  {
    throw std::runtime_error("cannot open " + path);
  }
  std::vector<Pose> poses;
  std::string line;
  while (std::getline(in, line))
  {
    std::istringstream ss(line);
    double m[12];
    for (double &v : m)
    {
      ss >> v;
    }
    if (!ss)
    {
      continue;
    }
    Pose p;
    for (int r = 0; r < 3; ++r)
    {
      for (int c = 0; c < 3; ++c)
      {
        p.rot[c][r] = m[r * 4 + c];  // glm is column-major: rot[col][row]
      }
      p.trans[r] = m[r * 4 + 3];
    }
    poses.push_back(p);
  }
  return poses;
}

/// os1_cloud_node_kitti_bin/NNNNNN.bin: float32 x,y,z,intensity, 64x2048 points; no-return points are all zero.
inline std::vector<Point> readScan(const std::string &path)
{
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f)
  {
    throw std::runtime_error("cannot open " + path);
  }
  std::fseek(f, 0, SEEK_END);
  const long bytes = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<Point> pts(bytes / sizeof(Point));
  const size_t got = std::fread(pts.data(), sizeof(Point), pts.size(), f);
  std::fclose(f);
  pts.resize(got);
  return pts;
}

inline std::string frameName(int i, const char *ext)
{
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%06d%s", i, ext);
  return buf;
}

/// data/rellis/ouster_beam_dirs.bin (scripts/make_beam_table.py): fixed unit direction of each scan index, used to
/// recover the direction of no-return points, which the bins store as (0, 0, 0).
inline std::vector<glm::vec3> readBeamDirs(const std::string &path)
{
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f)
  {
    throw std::runtime_error("cannot open " + path + " (run scripts/make_beam_table.py)");
  }
  std::vector<glm::vec3> dirs(64 * 2048);
  const size_t got = std::fread(dirs.data(), sizeof(glm::vec3), dirs.size(), f);
  std::fclose(f);
  if (got != dirs.size())
  {
    throw std::runtime_error("short read " + path);
  }
  return dirs;
}

/// os1_cloud_node_semantickitti_label_id/NNNNNN.label: uint32 per point, class id in the low 16 bits.
inline std::vector<uint16_t> readPointLabels(const std::string &path)
{
  FILE *f = std::fopen(path.c_str(), "rb");
  if (!f)
  {
    throw std::runtime_error("cannot open " + path);
  }
  std::vector<uint32_t> raw;
  uint32_t buf[4096];
  size_t n;
  while ((n = std::fread(buf, sizeof(uint32_t), 4096, f)) > 0)
  {
    raw.insert(raw.end(), buf, buf + n);
  }
  std::fclose(f);
  std::vector<uint16_t> out(raw.size());
  for (size_t i = 0; i < raw.size(); ++i)
  {
    out[i] = uint16_t(raw[i] & 0xFFFFu);
  }
  return out;
}

/// Whole file as bytes (empty if missing).
inline std::vector<uint8_t> readBytes(const std::string &path)
{
  std::ifstream in(path, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// Map frame index -> file for image folders named "frameNNNNNN-<stamp>.<ext>" (pylon_camera_node*).
inline std::map<int, std::string> listFrameFiles(const std::string &dir)
{
  std::map<int, std::string> out;
  if (!std::filesystem::exists(dir))
  {
    return out;
  }
  for (const auto &e : std::filesystem::directory_iterator(dir))
  {
    const std::string name = e.path().filename().string();
    if (name.rfind("frame", 0) == 0 && name.size() > 11)
    {
      out[std::stoi(name.substr(5, 6))] = e.path().string();
    }
  }
  return out;
}

/// 8-bit single channel label image (class id per pixel).
struct LabelImage
{
  int width = 0, height = 0;
  std::vector<uint8_t> data;

  uint8_t at(int u, int v) const { return data[size_t(v) * width + u]; }
};

inline LabelImage readLabelPng(const std::string &path)
{
  png_image img;
  std::memset(&img, 0, sizeof(img));
  img.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_file(&img, path.c_str()))
  {
    throw std::runtime_error("cannot read png " + path + ": " + img.message);
  }
  img.format = PNG_FORMAT_GRAY;
  LabelImage out;
  out.width = int(img.width);
  out.height = int(img.height);
  out.data.resize(PNG_IMAGE_SIZE(img));
  if (!png_image_finish_read(&img, nullptr, out.data.data(), 0, nullptr))
  {
    throw std::runtime_error("cannot decode png " + path + ": " + img.message);
  }
  return out;
}
}  // namespace rsm
