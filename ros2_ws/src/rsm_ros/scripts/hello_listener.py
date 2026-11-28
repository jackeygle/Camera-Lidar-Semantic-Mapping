#!/usr/bin/env python3
"""Smallest sensor-style subscriber: reads `range` (hello_talker.py) and logs message count, running mean and transport
delay (receive time - header stamp) every 10 messages."""
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Range


class Listener(Node):
    def __init__(self):
        super().__init__("hello_listener")
        self.n, self.total = 0, 0.0
        self.create_subscription(Range, "range", self.on_range, 10)

    def on_range(self, m):
        self.n += 1
        self.total += m.range
        if self.n % 10 == 0:
            delay = (self.get_clock().now() - Time.from_msg(m.header.stamp)).nanoseconds * 1e-6
            self.get_logger().info(f"{self.n} messages, mean {self.total / self.n:.2f} m, delay {delay:.1f} ms")


def main():
    rclpy.init()
    rclpy.spin(Listener())


if __name__ == "__main__":
    main()
