#!/usr/bin/env python3
"""Record LiDAR clouds (thinned) + ground-truth pose + node state for a 3D replay.

    record_cloud.py OUT.npz [--rate 1.0] [--max-points 6000] [--seconds 3000]

Saves at `rate` clouds per second: points in the sensor frame (x, y, z), the robot's
world pose from /ground_truth, and the node mode at that moment.
"""
import argparse
import json
import math
import os
import signal
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import String


class Rec(Node):
    def __init__(self, a):
        super().__init__("hdm_cloud_recorder")
        self.a = a
        self.gt = None
        self.state = {}
        self.last = 0.0
        self.t0 = time.time()
        self.frames = []
        self.create_subscription(Odometry, "/ground_truth", self.on_gt, 10)
        self.create_subscription(String, "/hdm/state", self.on_state, 10)
        self.create_subscription(PointCloud2, "/lidar/points", self.on_cloud, qos_profile_sensor_data)

    def on_gt(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.gt = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), m.twist.twist.linear.x)

    def on_state(self, m):
        try:
            self.state = json.loads(m.data)
        except ValueError:
            pass

    def on_cloud(self, m):
        t = time.time() - self.t0
        if self.gt is None or t - self.last < 1.0 / self.a.rate:
            return
        self.last = t
        a = pc2.read_points_numpy(m, field_names=("x", "y", "z"), skip_nans=True).astype(np.float32)
        a = a[np.isfinite(a).all(1)]
        a = a[np.hypot(a[:, 0], a[:, 1]) < 25.0]
        if len(a) > self.a.max_points:
            a = a[np.random.default_rng(len(self.frames)).choice(len(a), self.a.max_points, replace=False)]
        self.frames.append((t, self.gt, self.state.get("mode", ""), bool(self.state.get("passing")), a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--max-points", type=int, default=6000)
    ap.add_argument("--seconds", type=float, default=3000)
    a = ap.parse_args()
    rclpy.init()
    n = Rec(a)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    start = time.time()
    last_save = start
    try:
        while rclpy.ok() and not stop and time.time() - start < a.seconds:
            rclpy.spin_once(n, timeout_sec=0.1)
            if time.time() - last_save > 60 and n.frames:
                save(a.out, n.frames)
                last_save = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        if n.frames:
            save(a.out, n.frames)
        n.destroy_node()
        rclpy.try_shutdown()


def save(path, frames):
    # write to a temporary file and rename: a kill during the write never corrupts the
    # previous complete file
    tmp = path[:-4] + ".partial.npz"
    np.savez_compressed(
        tmp,
        t=np.array([f[0] for f in frames]),
        pose=np.array([f[1] for f in frames], dtype=np.float32),
        mode=np.array([f[2] for f in frames]),
        passing=np.array([f[3] for f in frames]),
        n=np.array([len(f[4]) for f in frames]),
        pts=np.concatenate([f[4] for f in frames]),
    )
    os.replace(tmp, path)
    print(f"saved {len(frames)} clouds to {path}", flush=True)


if __name__ == "__main__":
    main()
