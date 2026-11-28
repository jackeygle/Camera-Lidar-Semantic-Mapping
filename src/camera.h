// Pinhole + plumb_bob camera with lidar extrinsics, read from <seq>/rsm_calib.txt (scripts/write_calib.py).
#pragma once

#include <glm/glm.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace rsm
{
struct Camera
{
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
  glm::dmat3 rot_cam_lidar{ 1.0 };  ///< p_cam = rot_cam_lidar * p_lidar + trans_cam_lidar
  glm::dvec3 trans_cam_lidar{ 0.0 };
  int width = 1920, height = 1200;

  /// Camera optical centre expressed in the lidar frame.
  glm::dvec3 centreInLidar() const { return -glm::transpose(rot_cam_lidar) * trans_cam_lidar; }

  /// Project a lidar-frame point. Returns false when behind the camera or outside the image.
  bool project(const glm::dvec3 &p_lidar, double *u, double *v, double *depth) const
  {
    const glm::dvec3 pc = rot_cam_lidar * p_lidar + trans_cam_lidar;
    if (pc.z < 0.5)
    {
      return false;
    }
    const double x = pc.x / pc.z, y = pc.y / pc.z;
    if (std::abs(x) >= 1.0 || std::abs(y) >= 1.0)  // keep the distortion polynomial in its valid range
    {
      return false;
    }
    const double r2 = x * x + y * y;
    const double radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    const double xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
    const double yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    *u = fx * xd + cx;
    *v = fy * yd + cy;
    *depth = pc.z;
    return *u >= 0 && *u < width && *v >= 0 && *v < height;
  }

  /// Viewing ray of pixel (u, v) in the camera frame, normalised so that its z component is 1 (a point at camera
  /// depth d is d * ray). Distortion is inverted by fixed-point iteration.
  glm::dvec3 pixelRay(double u, double v) const
  {
    const double xd = (u - cx) / fx, yd = (v - cy) / fy;
    double x = xd, y = yd;
    for (int it = 0; it < 20; ++it)
    {
      const double r2 = x * x + y * y;
      const double radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
      const double dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
      const double dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
      x = (xd - dx) / radial;
      y = (yd - dy) / radial;
    }
    return { x, y, 1.0 };
  }

  /// Camera-frame direction expressed in the lidar frame.
  glm::dvec3 cameraToLidarDir(const glm::dvec3 &d_cam) const { return glm::transpose(rot_cam_lidar) * d_cam; }
};

inline Camera readCamera(const std::string &path)
{
  std::ifstream in(path);
  if (!in)
  {
    throw std::runtime_error("cannot open " + path + " (run scripts/write_calib.py)");
  }
  Camera c;
  in >> c.fx >> c.fy >> c.cx >> c.cy >> c.k1 >> c.k2 >> c.p1 >> c.p2 >> c.k3;
  double T[16];
  for (double &t : T)
  {
    in >> t;
  }
  if (!in)
  {
    throw std::runtime_error("malformed " + path);
  }
  for (int r = 0; r < 3; ++r)
  {
    for (int col = 0; col < 3; ++col)
    {
      c.rot_cam_lidar[col][r] = T[r * 4 + col];
    }
    c.trans_cam_lidar[r] = T[r * 4 + 3];
  }
  return c;
}
}  // namespace rsm
