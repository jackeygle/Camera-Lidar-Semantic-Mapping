#!/usr/bin/env python3
"""Replay a RELLIS-3D sequence (KITTI-style files) as ROS 2 sensor data for semantic_mapper_node.

Per frame i (stamp = start + i * period): TF map_frame -> lidar_frame from poses.txt, the label image (if the frame
has one) on `labels`, then the organised Ouster scan on `points` (x y z intensity, no-return points kept as zeros).
Before the first frame: static TF lidar_frame -> camera_frame and `camera_info` (latched), both from
<seq_dir>/rsm_calib.txt (scripts/write_calib.py). After the last frame: std_msgs/UInt32 on `done` with the number of
scans published, so a slower consumer knows when its queue is drained.

Parameters: seq_dir, first, last (-1 = all), rate (frames per second of wall time), label_dir, map_frame,
lidar_frame, camera_frame. point_label_dir (e.g. os1_cloud_node_salsanext): add per-point `label` (uint16) and
`conf` (uint8) fields from NNNNNN.label / NNNNNN.conf, like lidar_segmentation_node's output. For testing the mapper's scan/label pairing: label_latency (s, publish each label image this
much later than its scan, like a segmentation network) and label_stamp_jitter (s, uniform noise on label stamps).
pose_output: tf (default) or odom: publish nav_msgs/Odometry on `odom` instead of the map -> lidar TF, like a GNSS/INS
filter or SLAM system (pose_to_tf.py turns it back into TF).
image_dir (e.g. pylon_camera_node): also publish the camera image of each frame on `image` (bgr8) for segmentation_node;
label_dir "" then replays no label images.
viz_image_dir (e.g. pylon_camera_node): for RViz, publish the frame's camera image on `viz/camera` and the image with its
label image blended in, in the map's class colours, on `viz/labels` (both 640 px wide; frames with labels only), and
the matching intrinsics on `viz/camera_info`, so RViz's Camera display can overlay the 3D map on the image.
"""
import array
import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import UInt32
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


# RELLIS id -> BGR, as semantic_mapper_node.cpp kColours; sky light blue, others black
VIZ_COLOURS = np.zeros((256, 3), np.uint8)
for _id, _rgb in zip([1, 3, 4, 5, 6, 8, 9, 10, 12, 15, 17, 18, 19, 23, 27, 31, 33, 34, 7],
                     [(108, 64, 20), (0, 102, 0), (0, 255, 0), (0, 153, 153), (0, 128, 255), (255, 255, 0),
                      (255, 0, 127), (64, 64, 64), (255, 0, 0), (102, 0, 0), (204, 153, 255), (102, 0, 204),
                      (255, 153, 204), (170, 170, 170), (41, 121, 255), (134, 255, 239), (99, 66, 34), (110, 22, 138),
                      (170, 220, 255)]):
    VIZ_COLOURS[_id] = _rgb[::-1]


def quat_from_matrix(m):
    """Unit quaternion (x, y, z, w) of a 3x3 rotation matrix."""
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
    q[i] = 0.25 * s
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    return tuple(q)


def transform_msg(parent, child, stamp, T):
    msg = TransformStamped()
    msg.header.frame_id = parent
    msg.header.stamp = stamp
    msg.child_frame_id = child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = map(float, T[:3, 3])
    (msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z,
     msg.transform.rotation.w) = map(float, quat_from_matrix(T[:3, :3]))
    return msg


class RellisPlayer(Node):
    def __init__(self):
        super().__init__("rellis_player")
        self.seq_dir = self.declare_parameter("seq_dir", "").value
        self.first = self.declare_parameter("first", 0).value
        self.last = self.declare_parameter("last", -1).value
        self.rate = self.declare_parameter("rate", 2.0).value
        self.label_dir = self.declare_parameter("label_dir", "pylon_camera_node_label_id").value
        self.map_frame = self.declare_parameter("map_frame", "map").value
        self.lidar_frame = self.declare_parameter("lidar_frame", "os1_cloud_node").value
        self.camera_frame = self.declare_parameter("camera_frame", "pylon_camera_node").value
        self.point_label_dir = self.declare_parameter("point_label_dir", "").value
        self.label_latency = self.declare_parameter("label_latency", 0.0).value
        self.label_jitter = self.declare_parameter("label_stamp_jitter", 0.0).value
        self.pose_output = self.declare_parameter("pose_output", "tf").value
        self.image_dir = self.declare_parameter("image_dir", "").value
        self.viz_image_dir = self.declare_parameter("viz_image_dir", "").value
        self.rng = np.random.default_rng(0)

        deep = QoSProfile(depth=5000, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.points_pub = self.create_publisher(PointCloud2, "points", deep)
        self.labels_pub = self.create_publisher(Image, "labels", deep)
        self.image_pub = self.create_publisher(Image, "image", deep)
        self.viz_camera_pub = self.create_publisher(Image, "viz/camera", QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.viz_labels_pub = self.create_publisher(Image, "viz/labels", QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.viz_info_pub = self.create_publisher(CameraInfo, "viz/camera_info", QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.info_pub = self.create_publisher(CameraInfo, "camera_info", latched)
        self.done_pub = self.create_publisher(UInt32, "done", QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.tf_pub = TransformBroadcaster(self)
        self.odom_pub = self.create_publisher(Odometry, "odom", deep)
        self.static_tf_pub = StaticTransformBroadcaster(self)

        m = np.loadtxt(os.path.join(self.seq_dir, "poses.txt"))
        self.poses = np.tile(np.eye(4), (len(m), 1, 1))
        self.poses[:, :3, :] = m.reshape(-1, 3, 4)
        self.labels = self.frame_files(self.label_dir)
        self.images = self.frame_files(self.image_dir)
        self.viz_images = self.frame_files(self.viz_image_dir)
        with open(os.path.join(self.seq_dir, "rsm_calib.txt")) as f:
            rows = [list(map(float, ln.split())) for ln in f if ln.strip()]
        self.K, self.D, self.T_cam_lidar = rows[0], rows[1], np.array(rows[2:6])

    def frame_files(self, name):
        """frame index -> path of the frameNNNNNN-* files of a sequence subfolder ({} for an empty name)."""
        if not name:
            return {}
        d = os.path.join(self.seq_dir, name)
        return {int(f[5:11]): os.path.join(d, f) for f in os.listdir(d) if f.startswith("frame")}

    def publish_static(self, stamp):
        # camera pose in the lidar frame, so that lookupTransform(camera, lidar) == T_cam_lidar
        self.static_tf_pub.sendTransform(transform_msg(self.lidar_frame, self.camera_frame, stamp,
                                                       np.linalg.inv(self.T_cam_lidar)))
        info = CameraInfo()
        info.header.frame_id = self.camera_frame
        info.header.stamp = stamp
        info.width, info.height = 1920, 1200
        fx, fy, cx, cy = self.K
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.d = list(self.D)
        info.distortion_model = "plumb_bob"
        self.info_pub.publish(info)

    def cloud_msg(self, i, stamp):
        raw = np.fromfile(os.path.join(self.seq_dir, "os1_cloud_node_kitti_bin", f"{i:06d}.bin"), dtype=np.float32)
        msg = PointCloud2()
        msg.header.frame_id = self.lidar_frame
        msg.header.stamp = stamp
        msg.height, msg.width = 1, raw.size // 4
        msg.fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1)
                      for k, n in enumerate(["x", "y", "z", "intensity"])]
        msg.is_bigendian = False
        msg.point_step, msg.row_step = 16, 16 * msg.width
        msg.is_dense = False
        msg.data = array.array("B", raw.tobytes())
        if self.point_label_dir:
            base = os.path.join(self.seq_dir, self.point_label_dir, f"{i:06d}")
            ids = np.fromfile(base + ".label", dtype=np.uint32).astype(np.uint16)
            conf = np.fromfile(base + ".conf", dtype=np.uint8)
            extra = np.zeros((msg.width, 4), np.uint8)
            extra[:, 0:2] = ids.view(np.uint8).reshape(-1, 2)
            extra[:, 2] = conf
            msg.fields += [PointField(name="label", offset=16, datatype=PointField.UINT16, count=1),
                           PointField(name="conf", offset=18, datatype=PointField.UINT8, count=1)]
            msg.point_step, msg.row_step = 20, 20 * msg.width
            msg.data = array.array("B", np.concatenate([raw.view(np.uint8).reshape(-1, 16), extra], 1).tobytes())
        return msg

    def bgr_msg(self, img, stamp):
        msg = Image()
        msg.header.frame_id = self.camera_frame
        msg.header.stamp = stamp
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "bgr8"
        msg.step = 3 * img.shape[1]
        msg.data = array.array("B", img.tobytes())
        return msg

    def publish_viz(self, i, stamp):
        img = cv2.imread(self.viz_images[i])
        lab = cv2.imread(self.labels[i], cv2.IMREAD_UNCHANGED)
        size = (640, img.shape[0] * 640 // img.shape[1])
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        colours = VIZ_COLOURS[cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)]
        s = size[0] / img.shape[1]
        fx, fy, cx, cy = [s * v for v in self.K]
        info = CameraInfo()
        info.header.frame_id, info.header.stamp = self.camera_frame, stamp
        info.width, info.height = size
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.d = [0.0] * 5
        info.distortion_model = "plumb_bob"
        self.viz_info_pub.publish(info)
        self.viz_camera_pub.publish(self.bgr_msg(small, stamp))
        self.viz_labels_pub.publish(self.bgr_msg(cv2.addWeighted(small, 0.35, colours, 0.65, 0), stamp))

    def image_msg(self, i, stamp):
        img = cv2.imread(self.images[i])
        msg = Image()
        msg.header.frame_id = self.camera_frame
        msg.header.stamp = stamp
        msg.height, msg.width = img.shape[:2]
        msg.encoding = "bgr8"
        msg.step = 3 * img.shape[1]
        msg.data = array.array("B", img.tobytes())
        return msg

    def label_msg(self, i, stamp):
        img = cv2.imread(self.labels[i], cv2.IMREAD_UNCHANGED)
        msg = Image()
        msg.header.frame_id = self.camera_frame
        msg.header.stamp = stamp
        msg.height, msg.width = img.shape
        msg.encoding = "mono8"
        msg.step = img.shape[1]
        msg.data = array.array("B", img.tobytes())
        return msg

    def publish_pose(self, stamp, T):
        t = transform_msg(self.map_frame, self.lidar_frame, stamp, T)
        if self.pose_output == "tf":
            self.tf_pub.sendTransform(t)
            return
        o = Odometry()
        o.header, o.child_frame_id = t.header, t.child_frame_id
        p, q = o.pose.pose.position, o.pose.pose.orientation
        p.x, p.y, p.z = t.transform.translation.x, t.transform.translation.y, t.transform.translation.z
        q.x, q.y, q.z, q.w = t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w
        self.odom_pub.publish(o)

    def run(self):
        last = len(self.poses) - 1 if self.last < 0 else min(self.last, len(self.poses) - 1)
        start = self.get_clock().now()
        self.publish_static(start.to_msg())
        time.sleep(2.0)  # let the mapper discover publishers and latch camera_info / static TF
        period = 1.0 / self.rate
        delayed = []  # (wall time to publish, label msg)
        for n, i in enumerate(range(self.first, last + 1)):
            t_wall = time.time()
            stamp = (start + rclpy.duration.Duration(seconds=0.1 * n)).to_msg()
            self.publish_pose(stamp, self.poses[i])
            if i in self.labels:
                jitter = self.rng.uniform(-self.label_jitter, self.label_jitter) if self.label_jitter > 0 else 0.0
                label_stamp = (start + rclpy.duration.Duration(seconds=0.1 * n + jitter)).to_msg()
                delayed.append((t_wall + self.label_latency, self.label_msg(i, label_stamp)))
            if self.label_latency <= 0:
                for _, msg in delayed:
                    self.labels_pub.publish(msg)  # label before its scan, as before
                delayed = []
            if i in self.images:
                self.image_pub.publish(self.image_msg(i, stamp))
            if i in self.viz_images and i in self.labels:
                self.publish_viz(i, stamp)
            self.points_pub.publish(self.cloud_msg(i, stamp))
            while delayed and delayed[0][0] <= time.time():
                self.labels_pub.publish(delayed.pop(0)[1])
            if n % 50 == 0:
                self.get_logger().info(f"frame {i} / {last}")
            time.sleep(max(0.0, period - (time.time() - t_wall)))
        for due, msg in delayed:
            time.sleep(max(0.0, due - time.time()))
            self.labels_pub.publish(msg)
        n_published = last + 1 - self.first
        time.sleep(1.0)
        for _ in range(3):
            self.done_pub.publish(UInt32(data=n_published))
            time.sleep(0.5)
        self.get_logger().info("done")


def main():
    rclpy.init()
    node = RellisPlayer()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
