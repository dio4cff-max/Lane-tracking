#!/usr/bin/env python3
"""Synthetic check of calibrate_mount.py: a robot drives a walkway with pillars, the LiDAR is
mounted with a known error; the calibration must recover it.   python3 test_calibrate_mount.py"""
import math
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TRUE = dict(x=0.25, y=0.30, z=0.47, roll=math.radians(-0.8), pitch=math.radians(1.5), yaw=math.radians(3.0))


def rot(m):
    sr, cr = math.sin(m["roll"]), math.cos(m["roll"])
    sp, cp = math.sin(m["pitch"]), math.cos(m["pitch"])
    sy, cy = math.sin(m["yaw"]), math.cos(m["yaw"])
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def world(rng):
    """Surface samples of an L-shaped covered walkway: walls, pillars every 4 m, benches."""
    pts = []
    def wall(x0, y0, x1, y1, z1=2.5, n=4000):
        t = rng.random(n)
        pts.append(np.c_[x0 + t * (x1 - x0), y0 + t * (y1 - y0), rng.random(n) * z1])
    wall(-5, -3, 40, -3); wall(-5, 3, 34, 3); wall(34, 3, 34, 40); wall(40, -3, 40, 40)
    for k in range(10):   # pillars
        for (cx, cy) in [(-2 + 4 * k, 2.4), (-2 + 4 * k, -2.4), (36.5, 6 + 4 * k), (37.5 + 1.5, 6 + 4 * k)]:
            a = rng.random(300) * 2 * math.pi
            pts.append(np.c_[cx + 0.15 * np.cos(a), cy + 0.15 * np.sin(a), rng.random(300) * 2.5])
    return np.vstack(pts)


def trajectory():
    """x, y, yaw at 10 Hz: straight, left turn, straight, a right/left wiggle, straight."""
    p, out = np.array([0.0, 0.0, 0.0]), []
    for v, w, secs in [(0.4, 0, 20), (0.35, 0.35, 4.5), (0.4, 0, 15), (0.3, -0.4, 3), (0.3, 0.4, 6), (0.3, -0.4, 3), (0.4, 0, 10),
                       (0.2, 0.5, 3), (0.2, -0.5, 6), (0.2, 0.5, 3)]:
        for _ in range(int(secs * 10)):
            out.append(p.copy())
            p = p + 0.1 * np.array([v * math.cos(p[2]), v * math.sin(p[2]), w])
    return out


def main():
    rng = np.random.default_rng(1)
    W = world(rng)
    R = rot(TRUE)
    mount = np.array([TRUE["x"], TRUE["y"], TRUE["z"]])
    path = os.path.join(tempfile.mkdtemp(), "synthetic_scans.bin")
    with open(path, "wb") as f:
        for k, (x, y, yaw) in enumerate(trajectory()):
            # floor ring samples + visible structure (no occlusion), into the sensor frame
            c, s = math.cos(yaw), math.sin(yaw)
            a = rng.random(3000) * 2 * math.pi
            r = 1.0 + rng.random(3000) * 6
            floor = np.c_[x + r * np.cos(a), y + r * np.sin(a), np.zeros(3000)]
            near = W[np.hypot(W[:, 0] - x, W[:, 1] - y) < 15]
            near = near[rng.random(len(near)) < 0.5]
            P = np.vstack([floor, near])
            base = np.c_[c * (P[:, 0] - x) + s * (P[:, 1] - y), -s * (P[:, 0] - x) + c * (P[:, 1] - y), P[:, 2]]
            sensor = (base - mount) @ R          # base = R sensor + mount
            sensor += rng.normal(0, 0.01, sensor.shape)
            f.write(struct.pack("<dffffI", 0.1 * k, x * 1.01, y * 1.01, yaw, 0.0, len(sensor)))   # 1 % odometry scale error
            f.write(sensor.astype("<f4").tobytes())
    out = subprocess.run([sys.executable, os.path.join(HERE, "calibrate_mount.py"), path, "--yaml", path + ".yaml"],
                         capture_output=True, text=True)
    print(out.stdout, out.stderr)
    import yaml
    got = yaml.safe_load(open(path + ".yaml"))["mount"]
    tol = dict(x=0.05, y=0.03, z=0.01, roll=math.radians(0.3), pitch=math.radians(0.3), yaw=math.radians(0.5))
    bad = [k for k in tol if abs(got[k] - TRUE[k]) > tol[k]]
    for k in tol:
        print(f"  {k:5s} true {TRUE[k]:+.4f} got {got[k]:+.4f}")
    if bad:
        sys.exit(f"FAIL: {bad}")
    print("ok")


if __name__ == "__main__":
    main()
