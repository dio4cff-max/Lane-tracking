#!/usr/bin/env python3
"""Checks before a real-robot run (robot standing still on flat floor, sensors and base running).

    preflight.py params.yaml [--points /lidar/points] [--odom /odom] [--image /csi/image] [--secs 5]

Exit code 0 = no FAIL. Checks:
  * LiDAR cloud: rate >= 8 Hz, x/y/z FLOAT32, enough finite points, stamp age (clock sync)
  * floor height and tilt in the cloud match params mount.* (z within 3 cm, tilt within 1 deg):
    a wrong mount is the failure the paper found fatal (Gazebo: 0 of 3 runs reached the goal)
  * odometry: rate >= 20 Hz, standing still (|v| < 0.02 m/s), stamp age
  * nothing but the safety gate publishes the base command topic (/cmd_vel); hdm_node is not
    running yet (it must publish to /hdm/cmd_vel, never straight to the base)
  * camera (with --image): rate >= 5 Hz, encoding rgb8/bgr8
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_mount import fit_floor  # noqa: E402


def main():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, PointCloud2
    from sensor_msgs_py import point_cloud2 as pc2

    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("--points", default="/lidar/points")
    ap.add_argument("--odom", default="/odom")
    ap.add_argument("--image", default="")
    ap.add_argument("--base-cmd", default="/cmd_vel")
    ap.add_argument("--secs", type=float, default=5.0)
    a = ap.parse_args()
    m = yaml.safe_load(open(a.params))["mount"]
    rclpy.init()
    n = Node("hdm_preflight")
    got = {"cloud": [], "odom": [], "image": []}
    last = {}
    now = lambda: n.get_clock().now().nanoseconds * 1e-9  # noqa: E731
    stamp = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9  # noqa: E731

    def on_cloud(msg):
        got["cloud"].append((time.monotonic(), now() - stamp(msg.header)))
        last["cloud"] = msg

    def on_odom(msg):
        got["odom"].append((time.monotonic(), now() - stamp(msg.header)))
        last["odom"] = msg

    def on_image(msg):
        got["image"].append((time.monotonic(), now() - stamp(msg.header)))
        last["image"] = msg

    n.create_subscription(PointCloud2, a.points, on_cloud, qos_profile_sensor_data)
    n.create_subscription(Odometry, a.odom, on_odom, 20)
    if a.image:
        n.create_subscription(Image, a.image, on_image, qos_profile_sensor_data)
    t_end = time.monotonic() + a.secs
    while time.monotonic() < t_end:
        rclpy.spin_once(n, timeout_sec=0.05)
    res = []

    def check(name, cond, detail, warn=False):
        res.append(("PASS" if cond else ("WARN" if warn else "FAIL"), name, detail))

    def rate(k):
        v = got[k]
        return (len(v) - 1) / (v[-1][0] - v[0][0]) if len(v) > 2 else 0.0

    def age(k):
        return float(np.median([x[1] for x in got[k]])) if got[k] else math.nan

    # ---- LiDAR
    check("lidar rate", rate("cloud") >= 8.0, f"{a.points}: {rate('cloud'):.1f} Hz")
    if "cloud" in last:
        c = last["cloud"]
        f = {x.name: x.datatype for x in c.fields}
        check("lidar fields", all(f.get(k) == 7 for k in "xyz"), f"fields {f}")
        p = pc2.read_points_numpy(c, field_names=("x", "y", "z"), skip_nans=True).astype(np.float64)
        p = p[np.isfinite(p).all(1)]
        check("lidar points", len(p) > 1000, f"{len(p)} finite points, frame '{c.header.frame_id}'")
        check("lidar stamp", abs(age("cloud")) < 0.3, f"median age {age('cloud') * 1000:.0f} ms (clock sync / stamp source)", warn=True)
        fl = fit_floor(p, np.random.default_rng(0), m["z"])
        if fl is None:
            check("floor seen", False, f"no floor plane near z = -{m['z']} m in the sensor frame: wrong mount.z, or not on open floor")
        else:
            nrm, d = fl
            pitch = math.atan2(-nrm[0], math.hypot(nrm[1], nrm[2]))
            roll = math.atan2(nrm[1], nrm[2])
            check("mount height", abs(-d - m["z"]) < 0.03, f"floor {-d:.3f} m below the sensor, params mount.z {m['z']:.3f}")
            check("mount tilt", abs(pitch - m["pitch"]) < math.radians(1) and abs(roll - m["roll"]) < math.radians(1),
                  f"pitch {math.degrees(pitch):+.2f} (params {math.degrees(m['pitch']):+.2f}) roll {math.degrees(roll):+.2f} "
                  f"(params {math.degrees(m['roll']):+.2f}) deg")
    else:
        check("lidar data", False, f"no message on {a.points}")
    # ---- odometry
    check("odom rate", rate("odom") >= 20.0, f"{a.odom}: {rate('odom'):.1f} Hz")
    if "odom" in last:
        tw = last["odom"].twist.twist
        check("odom standing", abs(tw.linear.x) < 0.02 and abs(tw.angular.z) < 0.02, f"v {tw.linear.x:+.3f} w {tw.angular.z:+.3f} (robot must stand)")
        check("odom stamp", abs(age("odom")) < 0.2, f"median age {age('odom') * 1000:.0f} ms", warn=True)
    # ---- camera
    if a.image:
        check("camera rate", rate("image") >= 5.0, f"{a.image}: {rate('image'):.1f} Hz")
        if "image" in last:
            im = last["image"]
            check("camera encoding", im.encoding in ("rgb8", "bgr8"), f"{im.encoding} {im.width}x{im.height}")
    # ---- who commands the base
    pubs = [i.node_name for i in n.get_publishers_info_by_topic(a.base_cmd)]
    check("base command", all(x == "safety_gate" for x in pubs), f"{a.base_cmd} publishers: {pubs or 'none yet'} (only safety_gate allowed)")
    hdm = [i.node_name for i in n.get_publishers_info_by_topic("/hdm/cmd_vel")]
    check("hdm not running", not hdm, f"/hdm/cmd_vel publishers: {hdm or 'none'}", warn=True)
    width = max(len(r[1]) for r in res)
    for s, name, detail in res:
        print(f"[{s}] {name:<{width}}  {detail}")
    fails = sum(r[0] == "FAIL" for r in res)
    print(f"preflight: {fails} FAIL, {sum(r[0] == 'WARN' for r in res)} WARN")
    n.destroy_node()
    rclpy.shutdown()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
