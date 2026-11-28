#!/usr/bin/env python3
"""PointCloud2 basics: read, filter, transform, publish.

Subscribes `points` (fields x y z [intensity], any frame), keeps points at min_range..max_range and below max_height (in
the sensor frame), transforms them with TF into target_frame at the scan stamp, publishes `points_filtered` (x y z
intensity). Scans without a pose yet are dropped with a warning.
"""
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

OUT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])


def rotation(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class CloudFilter(Node):
    def __init__(self):
        super().__init__("cloud_filter")
        self.target = self.declare_parameter("target_frame", "map").value
        self.rmin = self.declare_parameter("min_range", 2.0).value
        self.rmax = self.declare_parameter("max_range", 30.0).value
        self.zmax = self.declare_parameter("max_height", 3.0).value
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(PointCloud2, "points_filtered", qos)
        self.create_subscription(PointCloud2, "points", self.on_points, qos)

    def on_points(self, m):
        offsets = {f.name: f.offset for f in m.fields}
        n = m.width * m.height
        fmt = {"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [offsets[k] for k in "xyz"],
               "itemsize": m.point_step}
        if "intensity" in offsets:
            fmt["names"].append("intensity"), fmt["formats"].append("<f4"), fmt["offsets"].append(offsets["intensity"])
        raw = np.frombuffer(bytes(m.data), dtype=np.dtype(fmt), count=n)
        xyz = np.stack([raw["x"], raw["y"], raw["z"]], 1)
        r = np.linalg.norm(xyz, axis=1)
        keep = (r >= self.rmin) & (r <= self.rmax) & (xyz[:, 2] <= self.zmax)  # NaN compares False: no-returns go too
        try:
            t = self.tf_buffer.lookup_transform(self.target, m.header.frame_id, Time.from_msg(m.header.stamp),
                                                Duration(seconds=0.2)).transform
        except TransformException as e:
            self.get_logger().warning(f"no pose for scan: {e}")
            return
        p = t.translation
        world = xyz[keep] @ rotation(t.rotation).T + np.array([p.x, p.y, p.z])
        out = np.zeros(len(world), OUT)
        out["x"], out["y"], out["z"] = world.T
        if "intensity" in offsets:
            out["intensity"] = raw["intensity"][keep]
        c = PointCloud2()
        c.header.stamp, c.header.frame_id = m.header.stamp, self.target
        c.height, c.width = 1, len(out)
        c.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, k in enumerate(OUT.names)]
        c.point_step, c.row_step, c.is_dense = OUT.itemsize, OUT.itemsize * len(out), True
        c.data = out.tobytes()
        self.pub.publish(c)


def main():
    rclpy.init()
    rclpy.spin(CloudFilter())


if __name__ == "__main__":
    main()
