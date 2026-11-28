#!/usr/bin/env python3
"""Smallest sensor-style publisher: a fake range sensor on `range` at `rate` Hz (ROS 2 basics: node, topic, message,
header stamp). Pair with hello_listener.py."""
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range


class Talker(Node):
    def __init__(self):
        super().__init__("hello_talker")
        self.pub = self.create_publisher(Range, "range", 10)
        self.n = 0
        self.create_timer(1.0 / self.declare_parameter("rate", 10.0).value, self.tick)

    def tick(self):
        m = Range()
        m.header.stamp = self.get_clock().now().to_msg()  # when the measurement was taken: everything syncs on this
        m.header.frame_id = "range_sensor"
        m.radiation_type, m.min_range, m.max_range = Range.ULTRASOUND, 0.1, 10.0
        m.range = float(5.0 + 3.0 * math.sin(0.1 * self.n))
        self.pub.publish(m)
        self.n += 1


def main():
    rclpy.init()
    rclpy.spin(Talker())


if __name__ == "__main__":
    main()
