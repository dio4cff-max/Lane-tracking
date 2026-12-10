#!/usr/bin/env python3
"""TF for the Nav2 baseline: odom->base_link from /odom, map->odom from /ground_truth (a perfect
localization, as the paper's 'good localization' baseline), static base_link->lidar_link."""
import math, sys
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

def yaw(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
def tf(stamp, parent, child, x, y, th, z=0.0):
    t = TransformStamped(); t.header.stamp = stamp; t.header.frame_id = parent; t.child_frame_id = child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
    t.transform.rotation.z, t.transform.rotation.w = math.sin(th / 2), math.cos(th / 2)
    return t

class Bridge(Node):
    def __init__(self, lx, lz):
        super().__init__("tf_bridge", parameter_overrides=[rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.br = TransformBroadcaster(self); self.sb = StaticTransformBroadcaster(self)
        self.sb.sendTransform(tf(self.get_clock().now().to_msg(), "base_link", "lidar_link", lx, 0.0, 0.0, lz))
        self.odom = None
        self.create_subscription(Odometry, "/odom", self.on_odom, 20)
        self.create_subscription(Odometry, "/ground_truth", self.on_gt, 20)
    def on_odom(self, m):
        p = m.pose.pose; self.odom = (p.position.x, p.position.y, yaw(p.orientation))
        self.br.sendTransform(tf(m.header.stamp, "odom", "base_link", *self.odom))
    def on_gt(self, m):
        if self.odom is None: return
        p = m.pose.pose; gx, gy, gth = p.position.x, p.position.y, yaw(p.orientation)
        ox, oy, oth = self.odom
        th = gth - oth                     # map->odom = gt * odom^-1
        c, s = math.cos(th), math.sin(th)
        self.br.sendTransform(tf(m.header.stamp, "map", "odom", gx - (c * ox - s * oy), gy - (s * ox + c * oy), th))

rclpy.init(); n = Bridge(float(sys.argv[1]), float(sys.argv[2])); rclpy.spin(n)
