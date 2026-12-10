#!/usr/bin/env python3
"""Where did the robot drive relative to the walkway centre (= the yellow line when painted)?

    eval_centre_side.py RUN_DIR [RUN_DIR ...]      (each needs run.csv and world.json; ground truth)

Signed lateral offset from the route centre line (+ = left of it, the kept side), on straight parts
only (more than 6 m from a bend). Prints median / spread, the time spent right of the centre line
(crossed into the oncoming half) and whether the goal was reached; writes RUN_DIR/centre_side.png.
"""
import csv, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def centre(world):
    cl = np.array(world["centerline"], float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(cl, axis=0).T))]
    s = np.arange(0, d[-1], 0.1)
    P = np.c_[np.interp(s, d, cl[:, 0]), np.interp(s, d, cl[:, 1])]
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    head = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
    # bend = heading changes by more than 20 deg within +-6 m
    k = 60
    bend = np.array([abs(head[min(i + k, len(head) - 1)] - head[max(i - k, 0)]) > np.radians(20) for i in range(len(head))])
    return s, P, T, bend


def main():
    fig, ax = plt.subplots(figsize=(11, 4))
    for run in sys.argv[1:]:
        w = json.load(open(f"{run}/world.json"))
        rows = [r for r in csv.DictReader(open(f"{run}/run.csv")) if r.get("gx") not in (None, "")]
        G = np.array([[float(r["t"]), float(r["gx"]), float(r["gy"])] for r in rows])
        s, P, T, bend = centre(w)
        # route progress is monotone: search near the last match so the return leg is not confused
        i0, off, along, straight = 0, [], [], []
        for _, x, y in G:
            lo, hi = max(0, i0 - 50), min(len(P), i0 + 300)
            j = lo + int(np.argmin(np.hypot(P[lo:hi, 0] - x, P[lo:hi, 1] - y)))
            i0 = j
            dx, dy = x - P[j, 0], y - P[j, 1]
            off.append(T[j, 0] * dy - T[j, 1] * dx)
            along.append(s[j])
            straight.append(not bend[j])
        off, along, straight = np.array(off), np.array(along), np.array(straight)
        moving = np.r_[True, np.hypot(np.diff(G[:, 1]), np.diff(G[:, 2])) > 1e-3]
        m = straight & moving
        o = off[m]
        goal = w["goal"]
        reached = bool(np.any(np.hypot(G[:, 1] - goal[0], G[:, 2] - goal[1]) < 3.0))
        name = run.rstrip("/").split("/")[-1]
        print(f"{name}: reached goal {reached}, route covered {along.max():.0f} of {s[-1]:.0f} m; straight parts: "
              f"offset median {o.mean() if len(o) == 0 else np.median(o):+.2f} m, p5..p95 {np.percentile(o, 5):+.2f}..{np.percentile(o, 95):+.2f} m, "
              f"std {o.std():.2f} m, right of the centre line {100 * np.mean(o < 0):.1f}% of the time, "
              f"more than 2 m left (by the curb) {100 * np.mean(o > 2.0):.1f}%")
        ax.plot(along[moving], off[moving], ".", ms=1.5, label=name)
    ax.axhline(0, color="#d4a017", lw=3, label="centre (yellow line)")
    ax.axhline(2.5, color="0.5", lw=2, label="left curb")
    ax.axhline(0.75, color="0.3", ls="--", lw=1, label="edge-rule lane 0.75 m")
    ax.axhline(1.25, color="tab:green", ls="--", lw=1, label="edge+line midpoint 1.25 m")
    ax.set_xlabel("distance along the route (m)")
    ax.set_ylabel("left of centre (m)")
    ax.set_ylim(-1.5, 3.0)
    ax.legend(fontsize=7, loc="lower right", ncol=3)
    fig.tight_layout()
    out = f"{sys.argv[1]}/centre_side.png"
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
