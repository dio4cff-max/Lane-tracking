#!/usr/bin/env python3
"""Save the Gazebo CSI camera frames next to a run that uses the Rust camera node (for replaying
what the camera saw with hdm_core's camera_frames example or camera_lane.py --offline).

    save_frames.py OUT_DIR [EVERY=5]     (run_sim.sh starts it when CAMLANE_FRAMES=OUT_DIR is set)

Every EVERY-th frame is written losslessly as PNG, named by simulation time and the true pose:
t<sec>_x<m>_y<m>_yaw<deg>.png (the true pose is for evaluation only).
"""
import math, os, sys
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry


class Saver(Node):
    def __init__(self, out, every):
        super().__init__("csi_frame_saver")
        self.out, self.every, self.n = out, every, 0
        self.gt = (float("nan"),) * 3
        os.makedirs(out, exist_ok=True)
        self.create_subscription(Image, "/csi/image", self.on_image, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/ground_truth", self.on_gt, 10)

    def on_gt(self, o):
        q = o.pose.pose.orientation
        self.gt = (o.pose.pose.position.x, o.pose.pose.position.y,
                   math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def on_image(self, m):
        self.n += 1
        if self.n % self.every:
            return
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        st = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        gx, gy, gyaw = self.gt
        cv2.imwrite(os.path.join(self.out, f"t{st:08.2f}_x{gx:.2f}_y{gy:.2f}_yaw{math.degrees(gyaw):.0f}.png"),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    rclpy.init()
    rclpy.spin(Saver(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5))
