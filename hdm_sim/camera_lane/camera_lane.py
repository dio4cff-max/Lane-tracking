#!/usr/bin/env python3
"""Camera-only lane perception for one wide CSI camera on a Raspberry Pi 5 (CPU only).

Turns each RGB frame into the same kind of points the 3D LiDAR gave, so the unchanged hdm_core
(virtual lane, two-point steering, tau braking, risk field, route) can drive on it. The work is
in lanecam.py: segmentation (walkway / off-walkway ground / objects / sky), inverse perspective
mapping on a flat walkway, and points (ground, walkway edge as a virtual curb, object columns with
their measured height). Points are expressed in the node's sensor frame (the configured LiDAR mount).

  camera_lane.py                                        # ROS 2 node: /csi/image -> /csi/points
  camera_lane.py --offline frames/*.png --out overlay/   # draw the classes and points on frames
  options: --config config/gazebo_csi.yaml  --mode gazebo|adaptive
"""
import argparse, math, os, time
import numpy as np
import cv2
import lanecam as LC

HERE = os.path.dirname(os.path.abspath(__file__))


def make_segmenter(cam, mode):
    if mode == "adaptive":
        model = LC.AdaptiveModel()
        return lambda bgr: LC.segment_adaptive(cam, bgr, model)
    return lambda bgr: LC.segment_gazebo(cam, bgr)


def overlay(cam, small, walk, off, P):
    vis = small.copy()
    vis[walk] = (0.6 * vis[walk] + 0.4 * np.array([255, 160, 60])).astype(np.uint8)
    vis[off] = (0.6 * vis[off] + 0.4 * np.array([60, 200, 60])).astype(np.uint8)
    X, Y, Z = P[:, 0] + cam.frame_x, P[:, 1], P[:, 2] + cam.frame_z
    u, v = cam.project(X, Y, Z)
    for ui, vi, zi in zip(u, v, Z):
        col = (0, 0, 255) if abs(zi - cam.curb_z) < 1e-3 else (255, 0, 255) if zi > 0.05 else None
        if col and np.isfinite(ui) and 0 <= ui < cam.W and 0 <= vi < cam.H:
            vis[int(vi), int(ui)] = col
    big = cv2.resize(vis, (cam.W * 2, cam.H * 2), interpolation=cv2.INTER_NEAREST)
    bev = np.full((200, 200, 3), 255, np.uint8)
    for x, y, z in zip(X, Y, Z):
        uu, vv = int(100 - y * 25), int(199 - x * 25)
        if 0 <= uu < 200 and 0 <= vv < 200:
            bev[vv, uu] = (180, 180, 180) if z < 0.05 else (0, 0, 255) if z < 0.2 else (255, 0, 255)
    big[0:200, cam.W * 2 - 200:cam.W * 2] = bev
    return big


def offline(cam, seg, files, out):
    os.makedirs(out, exist_ok=True)
    t = []
    for f in files:
        bgr = cv2.imread(f)
        t0 = time.perf_counter()
        small, walk, off, sky, _ = seg(bgr)
        P = LC.points(cam, walk, off, sky)
        t.append(1000 * (time.perf_counter() - t0))
        cv2.imwrite(os.path.join(out, os.path.basename(f)), overlay(cam, small, walk, off, P))
        print(f"{os.path.basename(f)}: {len(P)} points, {t[-1]:.1f} ms")
    if t:
        print(f"mean {np.mean(t):.1f} ms per frame on this PC")


def node(cam, seg):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, PointCloud2
    from sensor_msgs_py import point_cloud2

    class Lane(Node):
        def __init__(self):
            super().__init__("camera_lane")
            self.pub = self.create_publisher(PointCloud2, "/csi/points", qos_profile_sensor_data)
            self.create_subscription(Image, "/csi/image", self.on_image, qos_profile_sensor_data)
            self.ms = []
            # CAMLANE_SAVE=dir: keep every 5th frame (0.5 s), named by simulation time and true pose
            self.save = os.environ.get("CAMLANE_SAVE")
            self.gt = (float("nan"),) * 3
            if self.save:
                os.makedirs(self.save, exist_ok=True)
                from nav_msgs.msg import Odometry

                def on_gt(o):
                    q = o.pose.pose.orientation
                    self.gt = (o.pose.pose.position.x, o.pose.pose.position.y,
                               math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
                self.create_subscription(Odometry, "/ground_truth", on_gt, 10)   # evaluation only

        def on_image(self, m):
            t0 = time.perf_counter()
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            _, walk, off, sky, _ = seg(bgr)
            P = LC.points(cam, walk, off, sky).astype(np.float32)
            m.header.frame_id = "lidar_link"
            self.pub.publish(point_cloud2.create_cloud_xyz32(m.header, P))
            self.ms.append(1000 * (time.perf_counter() - t0))
            if self.save and len(self.ms) % 5 == 0:
                st = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
                gx, gy, gyaw = self.gt
                cv2.imwrite(os.path.join(self.save, f"t{st:08.2f}_x{gx:.2f}_y{gy:.2f}_yaw{math.degrees(gyaw):.0f}.jpg"), bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            if len(self.ms) % 100 == 0:
                self.get_logger().info(f"{len(self.ms)} frames, {np.mean(self.ms[-100:]):.1f} ms per frame, {len(P)} points")

    rclpy.init()
    rclpy.spin(Lane())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", nargs="*")
    ap.add_argument("--out", default="overlay")
    ap.add_argument("--config", default=os.path.join(HERE, "config", "gazebo_csi.yaml"))
    ap.add_argument("--mode", default="gazebo", choices=["gazebo", "adaptive"])
    a = ap.parse_args()
    cam = LC.Camera.load(a.config)
    seg = make_segmenter(cam, a.mode)
    if a.offline:
        offline(cam, seg, sorted(a.offline), a.out)
    else:
        node(cam, seg)
