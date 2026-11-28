#!/usr/bin/env python3
"""Show a finished map in RViz without re-running the mapper.

Reads <prefix>_semantic.bin (occupied voxels, coloured by fused class), optionally a build_costmap grid and the
sequence's poses.txt, and publishes latched /semantic_voxels (PointCloud2), /traversability_cells (PointCloud2, the
grid draped on the ground: green to orange by cost, red lethal, blue water; RViz's Map display fails on software
OpenGL) and /trajectory (Path), plus a static frame map -> map_centre at the middle of the voxels for the RViz camera.
Classes in drop_classes (RELLIS ids; default person, vehicle) are left out: at the end of a drive they are old trails.

  ros2 run rsm_ros map_viewer.py --ros-args -p prefix:=/path/run -p costmap:=/path/run_costmap_recent.bin \
      -p poses:=/path/poses.txt
"""
import array

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster

CLASS_IDS = np.array([1, 3, 4, 5, 6, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34])
COLOURS = np.array([[108, 64, 20], [0, 102, 0], [0, 255, 0], [0, 153, 153], [0, 128, 255], [255, 255, 0],
                    [255, 0, 127], [64, 64, 64], [255, 0, 0], [102, 0, 0], [204, 153, 255], [102, 0, 204],
                    [255, 153, 204], [170, 170, 170], [41, 121, 255], [134, 255, 239], [99, 66, 34], [110, 22, 138]],
                   np.uint8)  # as semantic_mapper_node.cpp kColours
REC = np.dtype([("xyz", "<f4", 3), ("p_occ", "<f4"), ("count", "u1", 18), ("reserved", "u1", 6)])
VOXEL = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "u1", 4), ("label", "u1")])


class MapViewer(Node):
    def __init__(self):
        super().__init__("map_viewer")
        prefix = self.declare_parameter("prefix", "").value
        costmap = self.declare_parameter("costmap", "").value
        poses = self.declare_parameter("poses", "").value
        self.frame = self.declare_parameter("map_frame", "map").value
        drop = self.declare_parameter("drop_classes", [17, 8]).value
        stride = self.declare_parameter("stride", 1).value
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.voxels_pub = self.create_publisher(PointCloud2, "semantic_voxels", latched)
        self.cost_pub = self.create_publisher(PointCloud2, "traversability_cells", latched)
        self.path_pub = self.create_publisher(Path, "trajectory", latched)
        self.tf_pub = StaticTransformBroadcaster(self)
        stamp = self.get_clock().now().to_msg()

        r = np.fromfile(prefix + "_semantic.bin", dtype=REC)
        cls = r["count"].argmax(1)
        keep = (r["p_occ"] >= 0.5) & ~np.isin(CLASS_IDS[cls], drop)
        r, cls = r[keep][::stride], cls[keep][::stride]
        v = np.zeros(len(r), VOXEL)
        v["x"], v["y"], v["z"] = r["xyz"].T
        v["rgb"][:, 0], v["rgb"][:, 1], v["rgb"][:, 2] = COLOURS[cls, 2], COLOURS[cls, 1], COLOURS[cls, 0]  # BGRA bytes
        v["rgb"][:, 3] = 255
        v["label"] = CLASS_IDS[cls]
        msg = PointCloud2()
        msg.header.frame_id, msg.header.stamp = self.frame, stamp
        msg.height, msg.width = 1, len(v)
        msg.fields = [PointField(name=n, offset=o, datatype=t, count=1)
                      for n, o, t in [("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32),
                                      ("z", 8, PointField.FLOAT32), ("rgb", 12, PointField.FLOAT32),
                                      ("label", 16, PointField.UINT8)]]
        msg.point_step, msg.row_step, msg.is_dense = VOXEL.itemsize, VOXEL.itemsize * len(v), True
        msg.data = array.array("B", v.tobytes())
        self.voxels_pub.publish(msg)

        centre = np.median(r["xyz"], axis=0).astype(float)
        t = TransformStamped()
        t.header.frame_id, t.header.stamp, t.child_frame_id = self.frame, stamp, "map_centre"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = centre
        t.transform.rotation.w = 1.0
        self.tf_pub.sendTransform(t)

        if costmap:
            with open(costmap, "rb") as f:
                nx, ny, kx0, ky0 = np.frombuffer(f.read(16), np.int32)
                res = float(np.frombuffer(f.read(8), np.float64)[0])
                a = np.frombuffer(f.read(), np.float32).reshape(-1, ny, nx)
            cost, ground = a[0], a[1]
            water = a[4] if len(a) > 4 else np.zeros_like(cost)
            jj, ii = np.nonzero((cost != -1) & np.isfinite(ground))
            c, w = cost[jj, ii], water[jj, ii] > 0
            t = np.where(c == 2, 0.0, c)
            b = np.where(w, 255, 40).astype(np.uint8)
            g = np.where(w, 110, np.where(c == 2, 30, 190 - 70 * t)).astype(np.uint8)
            r_ = np.where(w, 30, np.where(c == 2, 220, 40 + 215 * t)).astype(np.uint8)
            cells = np.zeros(len(c), VOXEL)
            cells["x"], cells["y"] = (kx0 + ii + 0.5) * res, (ky0 + jj + 0.5) * res
            cells["z"] = ground[jj, ii] + 0.1
            cells["rgb"][:, 0], cells["rgb"][:, 1], cells["rgb"][:, 2], cells["rgb"][:, 3] = b, g, r_, 255
            m = PointCloud2()
            m.header, m.height, m.width, m.fields = msg.header, 1, len(cells), msg.fields
            m.point_step, m.row_step, m.is_dense = VOXEL.itemsize, VOXEL.itemsize * len(cells), True
            m.data = array.array("B", cells.tobytes())
            self.cost_pub.publish(m)

        if poses:
            p = Path()
            p.header.frame_id, p.header.stamp = self.frame, stamp
            for row in np.loadtxt(poses)[::5]:
                s = PoseStamped()
                s.header = p.header
                s.pose.position.x, s.pose.position.y, s.pose.position.z = float(row[3]), float(row[7]), float(row[11])
                s.pose.orientation.w = 1.0
                p.poses.append(s)
            self.path_pub.publish(p)
        self.get_logger().info(f"published {len(v)} voxels around ({centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f})")


def main():
    rclpy.init()
    node = MapViewer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass  # Ctrl-C or the RViz window closed
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
