#!/usr/bin/env python3
"""Plot a run on the hospital site map, and optionally render a 2D replay video.

    plot_site_run.py run.csv OUT.png [--odom] [--video OUT.mp4] [--speedup 8]

run.csv: t,x,y,yaw,v,...,mode,passing,... (monitor.py from Gazebo, or site_sim).
--odom: x/y/yaw are odometry (start = 0,0,0); convert with the world's start pose.
"""
import argparse
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hospital_site as H  # noqa: E402
from draw_site_map import C, walkway  # noqa: E402
from hospital_world import PEOPLE, START  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans Thai", "Loma", "DejaVu Sans"]
ROBOT_L, ROBOT_W = 0.8, 0.6


def load(path, odom):
    rows = list(csv.DictReader(open(path)))
    if sum(1 for r in rows if r.get("gx")) > 0.9 * len(rows):
        rows = [r for r in rows if r.get("gx")]   # ground truth logged: drop rows before it arrived
    t = np.array([float(r["t"]) for r in rows])
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    yaw = np.array([float(r["yaw"]) for r in rows])
    v = np.array([float(r["v"]) for r in rows])
    mode = [r.get("mode", "") for r in rows]
    passing = np.array([r.get("passing", "0") in ("1", "True", "true") for r in rows])
    if odom:
        sx, sy, syaw = START
        c, s = math.cos(syaw), math.sin(syaw)
        x, y, yaw = sx + c * x - s * y, sy + s * x + c * y, yaw + syaw
    out = dict(t=t - t[0], x=x, y=y, yaw=yaw, v=v, mode=mode, passing=passing, odom=None)
    # Gazebo ground truth (world frame) when logged: plot the true path, keep odometry for drift.
    if rows and rows[0].get("gx") not in (None, "") and all(r.get("gx") for r in rows):
        out["odom"] = (x, y)
        out["x"] = np.array([float(r["gx"]) for r in rows])
        out["y"] = np.array([float(r["gy"]) for r in rows])
        out["yaw"] = np.array([float(r["gyaw"]) for r in rows])
    return out


def base(ax, labels=True):
    ax.set_facecolor("#eef0ec")
    for _, x0, x1, y0, y1 in H.ROADS_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        ax.add_patch(Rectangle((a, c0), b - a, d - c0, fc=C["road"], ec="none", zorder=1))
    for name, x0, x1, y0, y1, _ in H.BUILDINGS_PX:
        a, b, c0, d = H.rect_m(x0, x1, y0, y1)
        ax.add_patch(Rectangle((a, c0), b - a, d - c0, fc=C["bldg"], ec=C["bldg_edge"], lw=0.8, zorder=2))
    for c in H.branch_centerlines().values():
        walkway(ax, c, z=3)
    rc = H.route_centerline()
    walkway(ax, rc, z=4)
    lane = H.offset(rc, H.ROBOT_LANE_OFFSET)
    ax.plot(*lane.T, color=C["route"], lw=0.8, ls=(0, (3, 3)), alpha=0.7, zorder=5)
    for i, (px, py, _) in enumerate(PEOPLE, 1):
        ax.add_patch(Circle((px, py), 0.25, fc="#e0413a", ec="black", lw=0.5, zorder=8))
        if labels:
            ax.text(px + 1.2, py + 1.2, f"P{i}", fontsize=9, color="#a12a24", weight="bold", zorder=9)
    return lane


def robot_poly(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(ROBOT_L / 2, ROBOT_W / 2), (-ROBOT_L / 2, ROBOT_W / 2), (-ROBOT_L / 2, -ROBOT_W / 2), (ROBOT_L / 2, -ROBOT_W / 2), (ROBOT_L / 2 + 0.15, 0)]
    pts = [pts[0], pts[4], pts[3], pts[2], pts[1]]
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in pts]


def lateral_error(r, lane):
    """Distance from each robot position to the lane line for its direction of travel (m):
    outbound the left lane of the route, on the way back the other side (keep left again)."""
    c = H.route_centerline()
    back = H.offset(c, -H.ROBOT_LANE_OFFSET)
    tang = np.gradient(c, axis=0)
    d = np.empty(len(r["x"]))
    for i, (x, y, yaw) in enumerate(zip(r["x"], r["y"], r["yaw"])):
        k = np.argmin(np.hypot(c[:, 0] - x, c[:, 1] - y))
        same = tang[k, 0] * math.cos(yaw) + tang[k, 1] * math.sin(yaw) >= 0
        ln = lane if same else back
        A, E = ln[:-1], np.diff(ln, axis=0)   # point to segment, not to the nearest vertex
        t = np.clip(((x - A[:, 0]) * E[:, 0] + (y - A[:, 1]) * E[:, 1]) / np.maximum((E ** 2).sum(1), 1e-12), 0, 1)
        d[i] = np.min(np.hypot(A[:, 0] + t * E[:, 0] - x, A[:, 1] + t * E[:, 1] - y))
    return d


def plot(r, out, title):
    fig = plt.figure(figsize=(19, 13.5), dpi=110)
    gs = fig.add_gridspec(2, 5, height_ratios=[2.5, 1], hspace=0.18, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    lane = base(ax)
    pts = np.column_stack([r["x"], r["y"]])
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(seg, cmap="viridis", norm=plt.Normalize(0, 1.0), lw=2.4, zorder=7)
    lc.set_array(r["v"][:-1])
    ax.add_collection(lc)
    cb = fig.colorbar(lc, ax=ax, fraction=0.015, pad=0.01)
    cb.set_label("ความเร็ว (m/s)")
    ax.plot(r["x"][0], r["y"][0], "s", ms=10, color="#2b7848", zorder=9)
    ax.plot(r["x"][-1], r["y"][-1], "*", ms=16, color="#2b7848", zorder=9)
    for k, p in enumerate(H.to_m(H.ROUTE_PX)[1:-1], 1):
        ax.text(p[0] - 4, p[1] + 3, str(k), fontsize=10, weight="bold", color="#7a5a00", zorder=9)
    ax.set_xlim(-38, 212)
    ax.set_ylim(-80, 74)
    ax.set_aspect("equal")
    ax.grid(color="#d8dcdc", lw=0.5)
    if r["odom"] is not None:
        ax.plot(*r["odom"], color="#c2470f", lw=1.0, ls="--", zorder=6, label="odometry (ที่หุ่นคิดว่าอยู่)")
        drift = np.hypot(r["odom"][0] - r["x"], r["odom"][1] - r["y"])
        ax.legend(loc="lower left", fontsize=9, title=f"odometry drift สุดท้าย {drift[-1]:.2f} m, สูงสุด {drift.max():.2f} m")
    err = lateral_error(r, lane)
    ax.set_title(title + f"  ·  เวลา {r['t'][-1]:.0f} s  ·  ห่างจากเส้นกลางเลนซ้าย: median {np.median(err):.2f} m, "
                 f"95% {np.percentile(err, 95):.2f} m", fontsize=12)

    zooms = [("เลี้ยวที่ 1", H.to_m(H.ROUTE_PX)[1]), ("P1 ยืนในเลนรถเรา", PEOPLE[0][:2]), ("P2 บนทางเท้า", PEOPLE[1][:2]),
             ("P3 เลนสวน (หลังเลี้ยวที่ 5)", PEOPLE[2][:2]), ("ปลายทาง", H.to_m(H.ROUTE_PX)[-1])]
    for i, (name, (cx, cy)) in enumerate(zooms):
        z = fig.add_subplot(gs[1, i])
        base(z, labels=False)
        z.plot(r["x"], r["y"], color="#1d63a8", lw=1.6, zorder=7)
        idx = np.argmin(np.hypot(r["x"] - cx, r["y"] - cy))
        z.add_patch(Polygon(robot_poly(r["x"][idx], r["y"][idx], r["yaw"][idx]), fc="#ff8c1a", ec="black", lw=0.6, zorder=9))
        z.set_xlim(cx - 9, cx + 9)
        z.set_ylim(cy - 9, cy + 9)
        z.set_aspect("equal")
        z.set_xticks([])
        z.set_yticks([])
        z.set_title(f"{name}\nv ที่จุดใกล้สุด {r['v'][idx]:.2f} m/s", fontsize=9)
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


def video(r, out, speedup=8.0, fps=20):
    from matplotlib.animation import FFMpegWriter
    fig = plt.figure(figsize=(16, 9), dpi=80)
    a1 = fig.add_axes([0.01, 0.06, 0.55, 0.88])
    a2 = fig.add_axes([0.58, 0.06, 0.41, 0.88])
    for a in (a1, a2):
        base(a, labels=(a is a1))
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
    a1.set_xlim(-38, 212)
    a1.set_ylim(-80, 74)
    trail1, = a1.plot([], [], color="#1d63a8", lw=1.8, zorder=7)
    dot, = a1.plot([], [], "o", ms=7, mfc="#ff8c1a", mec="black", zorder=9)
    trail2, = a2.plot([], [], color="#1d63a8", lw=1.4, zorder=7)
    body = Polygon(robot_poly(0, 0, 0), fc="#ff8c1a", ec="black", lw=0.8, zorder=9)
    a2.add_patch(body)
    info = fig.text(0.58, 0.955, "", fontsize=13, family="monospace")
    fig.text(0.01, 0.955, f"HDM node · ทางเดินมีหลังคา รพ. (จำลอง 2D จาก log) · เร็ว x{speedup:g}", fontsize=13)
    w = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "22"])
    times = np.arange(0, r["t"][-1], speedup / fps)
    with w.saving(fig, out, dpi=80):
        for tt in times:
            i = min(np.searchsorted(r["t"], tt), len(r["t"]) - 1)
            x, y, yaw = r["x"][i], r["y"][i], r["yaw"][i]
            trail1.set_data(r["x"][: i + 1], r["y"][: i + 1])
            dot.set_data([x], [y])
            trail2.set_data(r["x"][: i + 1], r["y"][: i + 1])
            body.set_xy(robot_poly(x, y, yaw))
            a2.set_xlim(x - 12, x + 12)
            a2.set_ylim(y - 12, y + 12)
            mode = r["mode"][i] + (" + passing" if r["passing"][i] else "")
            info.set_text(f"t={r['t'][i]:6.1f} s  v={r['v'][i]:4.2f} m/s  {mode}")
            w.grab_frame()
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("png")
    ap.add_argument("--odom", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--speedup", type=float, default=8.0)
    ap.add_argument("--robot", default="medium", help="robot preset (footprint drawn in the plots)")
    ap.add_argument("--title", default="ผลวิ่งเส้นทางอาคารพยาธิวิทยา → อาคารความเป็นเลิศทางการแพทย์")
    a = ap.parse_args()
    import robots
    ROBOT_L, ROBOT_W = robots.PRESETS[a.robot]["length"], robots.PRESETS[a.robot]["width"]
    run = load(a.csv, a.odom)
    plot(run, a.png, a.title)
    if a.video:
        video(run, a.video, a.speedup)
