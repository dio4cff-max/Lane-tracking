#!/usr/bin/env python3
"""Log /odom and /hdm/state to CSV while the robot runs; stop when it has
stood still for a while after moving, or after --seconds.

    monitor.py --csv run.csv --seconds 150
"""
import argparse
import csv
import json
import math
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String


class Monitor(Node):
    def __init__(self, path):
        super().__init__("hdm_monitor")
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "x", "y", "yaw", "v", "wz", "mode", "passing", "braking", "tau", "obstacle", "drop", "width", "conf", "proc_ms", "openings", "gx", "gy", "gyaw", "paint_l", "paint_r", "paint_half", "paint_src", "near_x", "near_y", "far_x", "far_y"])
        self.state = {}
        self.gt = None
        self.t0 = time.time()
        self.last = None
        self.moved = False
        self.still_since = None
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(String, "/hdm/state", self.on_state, 10)
        self.create_subscription(Odometry, "/ground_truth", self.on_gt, 10)
        self.create_timer(0.1, self.tick)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.last = (p.x, p.y, yaw, m.twist.twist.linear.x, m.twist.twist.angular.z)

    def on_gt(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.gt = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def on_state(self, m):
        try:
            self.state = json.loads(m.data)
        except ValueError:
            pass

    def tick(self):
        if self.last is None:
            return
        x, y, yaw, v, wz = self.last
        s = self.state
        t = time.time() - self.t0
        self.w.writerow([f"{t:.2f}", f"{x:.3f}", f"{y:.3f}", f"{yaw:.4f}", f"{v:.3f}", f"{wz:.3f}", s.get("mode", ""), int(bool(s.get("passing"))),
                         int(bool(s.get("braking"))), s.get("tau"), s.get("obstacle_dist"), s.get("drop_dist"), s.get("width"),
                         s.get("confidence"), s.get("proc_ms"), s.get("openings_confirmed"),
                         *(f"{g:.3f}" for g in (self.gt or ())), *([""] * (3 - len(self.gt or ()))),
                         *(("" if g is None else f"{g:.2f}") for g in (s.get("paint_lane") or [None] * 4)),
                         *(("" if g is None else f"{g:.2f}") for g in ((s.get("near") or [None, None]) + (s.get("far") or [None, None])))])
        if abs(v) > 0.2:
            self.moved = True
        if self.moved and abs(v) < 0.02 and abs(wz) < 0.02:   # turning in place is not "stopped"
            self.still_since = self.still_since or t
        else:
            self.still_since = None
        if int(t) % 5 == 0 and abs(t - round(t)) < 0.06:
            self.get_logger().info(f"t={t:5.1f} x={x:6.2f} y={y:5.2f} yaw={math.degrees(yaw):6.1f} v={v:4.2f} mode={s.get('mode')} pass={s.get('passing')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--seconds", type=float, default=150)
    ap.add_argument("--still", type=float, default=6.0, help="stop after standing still this long")
    a = ap.parse_args()
    rclpy.init()
    n = Monitor(a.csv)
    start = time.time()
    try:
        while rclpy.ok() and time.time() - start < a.seconds:
            rclpy.spin_once(n, timeout_sec=0.05)
            if n.still_since is not None and (time.time() - n.t0) - n.still_since > a.still:
                n.get_logger().info("robot has stopped - ending run")
                break
    finally:
        n.f.close()
        if n.last:
            x, y, yaw, v, _ = n.last
            print(f"FINAL x={x:.3f} y={y:.3f} yaw_deg={math.degrees(yaw):.1f}")
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
