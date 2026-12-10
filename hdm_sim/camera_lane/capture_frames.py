#!/usr/bin/env python3
"""Grab CSI camera frames from Gazebo at chosen robot poses (for designing the lane pipeline).

    capture_frames.py WORLD_SDF OUT_DIR x,y,yaw_deg [x,y,yaw_deg ...]
Starts a headless Gazebo, bridges /csi/image, moves the robot to each pose and saves a PNG."""
import os, subprocess, sys, time, math
import numpy as np, cv2, rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

world, out = sys.argv[1], sys.argv[2]
poses = [tuple(float(v) for v in p.split(",")) for p in sys.argv[3:]]
os.makedirs(out, exist_ok=True)
DOM = os.environ.get("CAP_DOMAIN", "45")
env = dict(os.environ, GZ_PARTITION=f"cap_{os.getpid()}", ROS_DOMAIN_ID=DOM, ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
gz = subprocess.Popen(["gz", "sim", "-s", "-r", world], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
br = subprocess.Popen(["/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge", "/csi/image@sensor_msgs/msg/Image[gz.msgs.Image"],
                      env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
os.environ.update(ROS_DOMAIN_ID=DOM, ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
rclpy.init(); n = Node("cap"); last = {}
n.create_subscription(Image, "/csi/image", lambda m: last.__setitem__("m", (time.time(), m)), 5)
def spin(sec):
    t = time.time()
    while time.time() - t < sec: rclpy.spin_once(n, timeout_sec=0.05)
try:
    spin(8)
    for k, (x, y, yaw) in enumerate(poses):
        q = math.radians(yaw) / 2
        req = f'name: "amr", position: {{x: {x}, y: {y}, z: 0.02}}, orientation: {{z: {math.sin(q)}, w: {math.cos(q)}}}'
        subprocess.run(["gz", "service", "-s", "/world/hospital_walkway/set_pose", "--reqtype", "gz.msgs.Pose", "--reptype",
                        "gz.msgs.Boolean", "--timeout", "3000", "--req", req], env=env, stdout=subprocess.DEVNULL)
        t0 = time.time(); spin(2.5)
        if "m" not in last or last["m"][0] < t0 + 1.0:
            print("no frame for pose", k); continue
        m = last["m"][1]
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        cv2.imwrite(os.path.join(out, f"frame_{k:02d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("saved", k, (x, y, yaw))
finally:
    n.destroy_node(); rclpy.shutdown(); br.terminate(); gz.terminate(); br.wait(); gz.wait()
