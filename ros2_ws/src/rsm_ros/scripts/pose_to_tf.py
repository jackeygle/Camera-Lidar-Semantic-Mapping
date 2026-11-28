#!/usr/bin/env python3
"""Pose source -> TF: the mapper takes the vehicle pose from TF, so any estimator that publishes a pose topic plugs in here.

Subscribes `odom` (nav_msgs/Odometry, from a GNSS/IMU filter such as robot_localization, wheel odometry or SLAM) and
broadcasts header.frame_id -> child_frame_id at the message stamp. Parameters override the frames:
parent_frame, child_frame (e.g. the estimator's base_link when a static TF base_link -> lidar exists).
"""
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from tf2_ros import TransformBroadcaster


class PoseToTf(Node):
    def __init__(self):
        super().__init__("pose_to_tf")
        self.parent = self.declare_parameter("parent_frame", "").value
        self.child = self.declare_parameter("child_frame", "").value
        self.tf_pub = TransformBroadcaster(self)
        self.create_subscription(Odometry, "odom", self.on_odom,
                                 QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))

    def on_odom(self, m):
        t = TransformStamped()
        t.header.stamp = m.header.stamp
        t.header.frame_id = self.parent or m.header.frame_id
        t.child_frame_id = self.child or m.child_frame_id
        p = m.pose.pose.position
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
        t.transform.rotation = m.pose.pose.orientation
        self.tf_pub.sendTransform(t)


def main():
    rclpy.init()
    rclpy.spin(PoseToTf())


if __name__ == "__main__":
    main()
