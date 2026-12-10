#!/usr/bin/env python3
"""Render recorded LiDAR clouds (record_cloud.py) as a 3D chase-view video.

    render_lidar3d.py clouds.npz OUT.mp4 [--robot cart] [--fps 12] [--every 1]

Points are coloured by height above the floor, the way the node splits them:
floor (grey), low obstacles such as curbs (orange), tall obstacles such as pillars and
people (blue → purple by height). The robot body is drawn at its true size.
"""
import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robots  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans Thai", "Loma", "DejaVu Sans"]
MODE_TH = {"follow": "ขับตามเลน", "turning": "กำลังเลี้ยว", "u_turn": "กลับรถ (U-turn)", "done": "ถึงจุดหมาย",
           "no_reference": "ไม่เห็นขอบทาง — หยุดรอ"}


def colours(h):
    c = np.empty((len(h), 4))
    floor = h < 0.06
    low = (h >= 0.06) & (h < 0.35)
    tall = h >= 0.35
    c[floor] = (0.55, 0.57, 0.60, 0.55)
    c[low] = (1.0, 0.55, 0.1, 1.0)
    t = np.clip((h[tall] - 0.35) / 2.0, 0, 1)
    c[tall] = np.column_stack([0.25 + 0.45 * t, 0.35 - 0.2 * t, 0.85 + 0.1 * t, np.ones_like(t)])
    return c


def box(x, y, yaw, L, W, z0, z1):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(x + c * a - s * b, y + s * a + c * b) for a, b in [(L / 2, W / 2), (-L / 2, W / 2), (-L / 2, -W / 2), (L / 2, -W / 2)]]
    bot = [(p[0], p[1], z0) for p in pts]
    top = [(p[0], p[1], z1) for p in pts]
    faces = [top, bot] + [[bot[i], bot[(i + 1) % 4], top[(i + 1) % 4], top[i]] for i in range(4)]
    return faces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--robot", default="medium")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--start", type=float, default=0.0, help="skip the first seconds")
    a = ap.parse_args()
    d = np.load(a.npz)
    r = robots.PRESETS[a.robot]
    mx, mz = r["lidar"]["x"], r["lidar"]["z"]
    L, W = r["length"], r["width"]
    z0, z1 = r["body_z"]
    off = np.concatenate([[0], np.cumsum(d["n"])])
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    ax = fig.add_axes([0, 0, 1, 0.93], projection="3d")
    title = fig.text(0.02, 0.955, "", fontsize=14)
    fig.text(0.70, 0.955, "เทา = พื้น   ส้ม = ขอบทาง/ของเตี้ย   ม่วง = เสา/คน", fontsize=11)
    w = FFMpegWriter(fps=a.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "21"])
    trail = []
    with w.saving(fig, a.out, dpi=100):
        for i in range(0, len(d["t"]), a.every):
            if d["t"][i] < a.start:
                continue
            x, y, yaw, _ = d["pose"][i]
            j = max(i - a.every, 0)
            dtt = d["t"][i] - d["t"][j]
            v = math.hypot(x - d["pose"][j][0], y - d["pose"][j][1]) / dtt if dtt > 0 else 0.0
            trail.append((x, y))
            p = d["pts"][off[i]:off[i + 1]]
            sx, sy = p[:, 0] + mx, p[:, 1]
            c, s = math.cos(yaw), math.sin(yaw)
            wx, wy, h = x + c * sx - s * sy, y + s * sx + c * sy, p[:, 2] + mz
            ax.cla()
            ax.scatter(wx, wy, h, c=colours(h), s=np.where(h < 0.06, 2.0, 5.0), depthshade=False, linewidths=0)
            ax.add_collection3d(Poly3DCollection(box(x, y, yaw, L, W, z0, z1), facecolor=(1.0, 0.55, 0.05, 0.9), edgecolor="k", lw=0.4))
            tr = np.array(trail[-120:])
            ax.plot(tr[:, 0], tr[:, 1], np.full(len(tr), 0.02), color="#1d63a8", lw=1.5)
            R = 9.0
            cx, cy = x + 4.0 * c, y + 4.0 * s   # look a little ahead of the robot
            ax.set_xlim(cx - R, cx + R)
            ax.set_ylim(cy - R, cy + R)
            ax.set_zlim(0, 3.2)
            ax.set_box_aspect((1, 1, 3.2 / (2 * R)), zoom=1.9)
            ax.view_init(elev=24, azim=math.degrees(yaw) + 180)
            ax.set_axis_off()
            mode = str(d["mode"][i])
            extra = " + แซงคน/สิ่งกีดขวาง" if d["passing"][i] else ""
            title.set_text(f"3D LiDAR · หุ่น {a.robot} · t={d['t'][i]:5.0f} s · v={v:.2f} m/s · {MODE_TH.get(mode, mode)}{extra}")
            w.grab_frame()
    print("wrote", a.out)


if __name__ == "__main__":
    main()
