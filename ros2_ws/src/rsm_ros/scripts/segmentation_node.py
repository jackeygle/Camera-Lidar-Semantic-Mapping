#!/usr/bin/env python3
"""Online 2D semantic segmentation for semantic_mapper_node.

Subscribes `image` (sensor_msgs/Image, bgr8/rgb8) and publishes `labels` (mono8 RELLIS class ids) with the SAME header
(stamp and frame), so the mapper pairs it with the scan nearest in time. Frames arriving while the network is busy are
dropped (keep-last-1 queue): the mapper copes with unlabelled scans, a growing backlog would only add latency.

The network is a 9-class SegFormer student (scripts/train_seg.py, RELLIS + RUGD): resize to short_side, predict,
upsample the scores to the image size. Unified classes are published as one representative RELLIS id each, as
scripts/segment_images_9cls.py does offline. Weights load from local files, no download. Needs PyTorch + transformers
(containers/ros_humble_seg.sif).

Parameters: config_dir (data/models/student_b1, a SegFormer config.json), weights (runs/S_b1_kd/final.pt), device
(cuda), half (fp16), short_side (720), queue (input queue depth: 1 for live data, larger to replay without dropping).
"""
import array
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

TO_RELLIS = np.array([1, 3, 33, 6, 19, 4, 9, 17, 7], np.uint8)  # unified class 1..9 -> RELLIS id
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_model(config_dir, weights, device):
    import torch
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    model = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(config_dir))
    state = torch.load(weights, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    model.load_state_dict({k[len("net."):]: v for k, v in state.items()})
    return model.to(device).eval()


class SegmentationNode(Node):
    def __init__(self):
        super().__init__("segmentation")
        import torch

        self.torch = torch
        config_dir = self.declare_parameter("config_dir", "").value
        weights = self.declare_parameter("weights", "").value
        self.device = torch.device(self.declare_parameter("device", "cuda").value)
        self.half = self.declare_parameter("half", True).value
        self.short_side = self.declare_parameter("short_side", 720).value
        queue = self.declare_parameter("queue", 1).value
        self.model = load_model(config_dir, weights, self.device)
        self.pub = self.create_publisher(Image, "labels", QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.sub = self.create_subscription(Image, "image", self.on_image,
                                            QoSProfile(depth=queue, reliability=ReliabilityPolicy.RELIABLE))
        self.times = []
        self.get_logger().info(f"segmentation ready on {self.device} (fp16 {self.half}, short side {self.short_side})")

    def on_image(self, msg):
        torch, F = self.torch, self.torch.nn.functional
        t0 = time.time()
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        rgb = img[:, :, ::-1] if msg.encoding == "bgr8" else img
        s = self.short_side / min(msg.height, msg.width)
        small = cv2.resize(rgb, (int(round(msg.width * s)), int(round(msg.height * s))), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(((small.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1).copy())[None]
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            out = self.model(pixel_values=x.to(self.device)).logits
        out = F.interpolate(out.float(), size=(msg.height, msg.width), mode="bilinear", align_corners=False)
        pred = TO_RELLIS[out.argmax(1)[0].cpu().numpy()]
        lab = Image()
        lab.header = msg.header
        lab.height, lab.width = pred.shape
        lab.encoding = "mono8"
        lab.step = lab.width
        lab.data = array.array("B", pred.tobytes())  # plain bytes are type-checked one by one (300 ms)
        self.pub.publish(lab)
        self.times.append(time.time() - t0)
        if len(self.times) == 50:
            self.get_logger().info(f"segmentation {1e3 * np.mean(self.times):.0f} ms/image")
            self.times = []


def main():
    rclpy.init()
    node = SegmentationNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass  # normal end: launch shuts the nodes down when the mapper has finished
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
