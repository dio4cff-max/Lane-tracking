#!/usr/bin/env python3
"""Play a clip into the robot's ROS camera pipeline, as if it were the CSI camera.

    replay_clip.py CLIP OUT_DIR [--fps 5] [--width 960 --height 540]

Publishes the frames on /csi/image (bgr8, stamped with the wall clock, in real time) and an
odometry that never moves on /odom (a pushed cart has none), so camera_lane_node ->
lane_monitor_node run exactly as on the robot (replay_clips.sh starts them). Logs every
/lane_status message with the stamp of its image and the time it arrived:
OUT_DIR/status.csv (frame stamp, arrival, latency ms, state) and prints frames sent / statuses
received / latency. Local only: the clips show people.
"""
import argparse
import csv
import json
import os
import subprocess
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w, h = a.width, a.height

    rclpy.init()
    node = rclpy.create_node("replay_clip")
    pub = node.create_publisher(Image, "/csi/image", qos_profile_sensor_data)
    odom_pub = node.create_publisher(Odometry, "/odom", 10)
    log = open(os.path.join(a.out, "status.csv"), "w", newline="")
    wr = csv.writer(log)
    wr.writerow(["stamp", "arrival", "latency_ms", "state"])
    got = []

    def on_status(m):
        now = time.time()
        v = json.loads(m.data)
        if "t" not in v:  # {"state": "no_camera"}
            wr.writerow(["", f"{now:.3f}", "", v.get("state", "")])
            return
        got.append((now - v["t"]) * 1000.0)
        wr.writerow([f"{v['t']:.3f}", f"{now:.3f}", f"{got[-1]:.1f}", v["state"]])

    node.create_subscription(String, "/lane_status", on_status, 50)

    def odom():
        o = Odometry()
        o.header.stamp = node.get_clock().now().to_msg()
        o.header.frame_id = "odom"
        o.pose.pose.orientation.w = 1.0
        odom_pub.publish(o)

    # let the nodes connect (odometry first: lane_monitor_node skips frames until it has a pose)
    t_end = time.time() + 3.0
    while time.time() < t_end:
        odom()
        rclpy.spin_once(node, timeout_sec=0.05)

    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", a.clip, "-vf", f"fps={a.fps},scale={w}:{h}",
                           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n, t0, period = 0, time.time(), 1.0 / a.fps
    while True:
        buf = ff.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        # real time: frame n goes out at t0 + n / fps
        while time.time() < t0 + n * period:
            rclpy.spin_once(node, timeout_sec=0.005)
        img = Image()
        sec = time.time()
        img.header.stamp.sec, img.header.stamp.nanosec = int(sec), int((sec % 1.0) * 1e9)
        img.header.frame_id = "csi"
        img.height, img.width, img.encoding, img.step = h, w, "bgr8", 3 * w
        img.data = buf
        pub.publish(img)
        odom()
        n += 1
    t_end = time.time() + 2.0
    while time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)
    log.close()
    lat = sorted(got)
    pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))] if lat else float("nan")
    print(f"{os.path.basename(a.clip)}: frames sent {n}, statuses {len(lat)} ({100 * len(lat) / max(n, 1):.1f}%), "
          f"latency median {pct(0.5):.0f} ms, p95 {pct(0.95):.0f} ms, max {pct(1.0) if lat else float('nan'):.0f} ms")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
