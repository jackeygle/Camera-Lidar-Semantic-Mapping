#!/usr/bin/env python3
"""Online lidar semantic segmentation for semantic_mapper_node.

Subscribes `points` (organised Ouster scan, fields x y z intensity) and publishes `labelled_points`: the same cloud
with two extra fields, `label` (uint16, RELLIS class id) and `conf` (uint8, 255 * softmax probability), same header.
semantic_mapper_node reads them as lidar labels when it subscribes to this topic instead of the raw scan.

Inference is the offline code of scripts/segment_scans.py (RELLIS-trained SalsaNext, range-image projection, KNN
post-processing), imported from `rsm_scripts_dir`. Needs PyTorch (+ CUDA) in the ROS Python environment.
Parameters: rsm_scripts_dir (<repo>/scripts), device (cuda).
"""
import array
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField


class LidarSegmentationNode(Node):
    def __init__(self):
        super().__init__("lidar_segmentation")
        sys.path.insert(0, self.declare_parameter("rsm_scripts_dir", "").value)
        import segment_scans as S  # noqa: E402
        import torch
        import yaml

        self.S, self.torch = S, torch
        self.dev = torch.device(self.declare_parameter("device", "cuda").value)
        arch = yaml.safe_load(open(f"{S.MODEL_DIR}/arch_cfg.yaml"))
        self.sensor = arch["dataset"]["sensor"]
        salsa = S.load_module("salsanext_model", f"{S.SALSA}/modules/SalsaNext.py")
        knn_mod = S.load_module("salsanext_knn", f"{S.SALSA}/postproc/KNN.py")
        model = salsa.SalsaNext(len(S.OUT2ID))
        state = torch.load(f"{S.MODEL_DIR}/SalsaNext_valid_best", map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        model.load_state_dict({k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()})
        self.model = model.to(self.dev).eval()
        self.knn = knn_mod.KNN(arch["post"]["KNN"]["params"], len(S.OUT2ID)).to(self.dev)
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(PointCloud2, "labelled_points", qos)
        self.sub = self.create_subscription(PointCloud2, "points", self.on_points, qos)
        self.times = []
        self.get_logger().info(f"SalsaNext ready on {self.dev}")

    def field(self, msg, name):
        f = next(f for f in msg.fields if f.name == name)
        raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
        return raw[:, f.offset:f.offset + 4].copy().view(np.float32)[:, 0]

    def on_points(self, msg):
        torch, S = self.torch, self.S
        t0 = time.time()
        pts = np.stack([self.field(msg, c) for c in "xyz"], 1)
        pts = np.nan_to_num(pts)  # NaN no-returns -> zeros, as in the training data
        names = [f.name for f in msg.fields]
        rem = self.field(msg, "intensity") if "intensity" in names else np.zeros(len(pts), np.float32)
        proj, px, py, proj_range, depth = S.project(pts, rem, self.sensor)
        with torch.no_grad():
            prob = torch.softmax(self.model(torch.from_numpy(proj)[None].to(self.dev)), dim=1)[0]
            conf_img, arg_img = prob.max(0)
            px_t, py_t = torch.from_numpy(px).to(self.dev), torch.from_numpy(py).to(self.dev)
            labels = self.knn(torch.from_numpy(proj_range).to(self.dev), torch.from_numpy(depth).to(self.dev),
                              arg_img, px_t, py_t)
            conf = conf_img[py_t, px_t]
        ids = S.OUT2ID[labels.cpu().numpy().astype(np.int64)].astype(np.uint16)
        c8 = np.round(255 * conf.cpu().numpy()).astype(np.uint8)

        out = PointCloud2()
        out.header, out.height, out.width = msg.header, msg.height, msg.width
        step = msg.point_step
        out.fields = list(msg.fields) + [PointField(name="label", offset=step, datatype=PointField.UINT16, count=1),
                                         PointField(name="conf", offset=step + 2, datatype=PointField.UINT8, count=1)]
        out.is_bigendian, out.is_dense = msg.is_bigendian, msg.is_dense
        out.point_step = step + 4
        out.row_step = out.point_step * msg.width
        extra = np.zeros((len(ids), 4), np.uint8)
        extra[:, 0:2] = ids.view(np.uint8).reshape(-1, 2)
        extra[:, 2] = c8
        raw = np.frombuffer(msg.data, np.uint8).reshape(-1, step)
        out.data = array.array("B", np.concatenate([raw, extra], 1).tobytes())  # bytes are checked one by one
        self.pub.publish(out)
        self.times.append(time.time() - t0)
        if len(self.times) == 50:
            self.get_logger().info(f"lidar segmentation {1e3 * np.mean(self.times):.0f} ms/scan")
            self.times = []


def main():
    rclpy.init()
    node = LidarSegmentationNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass  # normal end: launch shuts the nodes down when the mapper has finished
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
