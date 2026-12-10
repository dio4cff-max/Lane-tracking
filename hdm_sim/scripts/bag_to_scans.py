#!/usr/bin/env python3
"""Dump a ros2 bag's /lidar/points with the /odom pose and speed at each scan, for offline replay
(hdm_core example `replay_scans`).

    bag_to_scans.py BAG OUT.bin [--from T0] [--to T1] [--points /lidar/points] [--odom /odom]
    (T: seconds since the first scan)

OUT.bin: per scan  f64 t, f32 x, y, yaw, v, u32 n, then n × (f32 x, y, z) in the sensor frame.
"""
import argparse, bisect, math, struct
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2

ap = argparse.ArgumentParser()
ap.add_argument("bag"); ap.add_argument("out")
ap.add_argument("--points", default="/lidar/points"); ap.add_argument("--odom", default="/odom")
ap.add_argument("--from", dest="t0", type=float, default=0.0); ap.add_argument("--to", dest="t1", type=float, default=1e9)
a = ap.parse_args()
r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id=""), rosbag2_py.ConverterOptions("", ""))
odom, scans = [], []
st = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
while r.has_next():
    topic, data, _ = r.read_next()
    if topic == a.odom:
        m = deserialize_message(data, Odometry); q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        odom.append((st(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yaw, m.twist.twist.linear.x))
    elif topic == a.points:
        m = deserialize_message(data, PointCloud2)
        p = pc2.read_points_numpy(m, field_names=("x", "y", "z"), skip_nans=True).astype(np.float32)
        scans.append((st(m.header), p))
odom.sort(); ts = [o[0] for o in odom]
first = scans[0][0]; n = 0
with open(a.out, "wb") as f:
    for t, p in scans:
        if not (a.t0 <= t - first <= a.t1):
            continue
        i = max(0, bisect.bisect_right(ts, t) - 1); o = odom[i]
        f.write(struct.pack("<dffffI", t, o[1], o[2], o[3], o[4], len(p))); f.write(p.tobytes()); n += 1
print(f"{n} scans, {len(odom)} odom; first scan stamp {first:.2f}")
