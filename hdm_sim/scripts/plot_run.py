#!/usr/bin/env python3
"""Top-down plot of a run over the campus map: path coloured by speed, events marked.

    plot_run.py run.csv trajectory.png
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campus  # noqa: E402


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main(src, dst):
    rows = list(csv.DictReader(open(src)))
    if not rows:
        sys.exit("empty run")
    xs = [float(r["x"]) for r in rows]
    ys = [float(r["y"]) for r in rows]
    vs = [float(r["v"]) for r in rows]

    fig, ax = plt.subplots(figsize=(16, 7.5), dpi=110)
    ax.set_facecolor("#9e9e99")
    for _, x0, x1, y0, y1 in campus.GRASS:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#6b9e5c", zorder=1))
    for name, x0, x1, y0, y1, h, rgba in campus.BOXES:
        r, g, b, _ = (float(c) for c in rgba.split())
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=(r, g, b), edgecolor="#555", lw=0.6, zorder=2))
        if name in ("parked_cart", "wheelchair"):
            ax.annotate(name.replace("_", " "), ((x0 + x1) / 2, y1 + 0.15), ha="center", fontsize=8, zorder=6)
    for name, x, y, rad, h, rgba in campus.CYLINDERS:
        r, g, b, _ = (float(c) for c in rgba.split())
        ax.add_patch(Circle((x, y), rad, color=(r, g, b), zorder=3))
        ax.annotate("person", (x + 0.35, y), fontsize=8, zorder=6)

    ax.plot([-3, 24.0], [campus.KEEP_LEFT_REF_Y] * 2, ls="--", color="#f2c12e", lw=1.2, zorder=3, label="centre of left half (straight walkway)")
    sc = ax.scatter(xs, ys, c=vs, cmap="viridis", s=6, vmin=0, vmax=1.0, zorder=5)
    cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("speed (m/s)")

    def mark(col, color, label):
        pts = [(float(r["x"]), float(r["y"])) for r in rows if r.get(col) == "1"]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=18, facecolors="none", edgecolors=color, lw=0.8, zorder=6, label=label)

    mark("passing", "#e0457b", "passing lane")
    mark("braking", "#ff7f0e", "tau braking")
    ax.plot(xs[0], ys[0], "o", color="white", mec="black", zorder=7)
    ax.annotate("start", (xs[0], ys[0] - 0.6), ha="center", fontsize=9, zorder=7)
    ax.plot(xs[-1], ys[-1], "s", color="black", zorder=7)
    ax.annotate(f"end ({xs[-1]:.2f}, {ys[-1]:.2f})", (xs[-1] + 0.4, ys[-1]), fontsize=9, zorder=7)

    straight = [y for x, y in zip(xs, ys) if 18 <= x <= 22.5 and y < 1.8]
    title = f"hdm_node in Gazebo: route {campus.ROUTE}, keep left"
    if straight:
        title += f"  |  widened section mean y = {sum(straight) / len(straight):.2f} m"
    ax.set_title(title)
    ax.set_xlim(-3, 30)
    ax.set_ylim(-5, 13)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(dst)
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
