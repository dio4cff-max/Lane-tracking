#!/usr/bin/env python3
"""Score a Gazebo run (hdm_node or the Nav2 baseline) with the same yardstick, from ground truth:
reached the goal, time, distance from the lane line (left cart lane), closest approach to people.

    eval_run.py RUN_DIR [RUN_DIR ...]      (each needs run.csv and world.json)
"""
import csv, json, math, sys
import numpy as np

def lane_of(world):
    cl = np.array(world["centerline"], float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(cl, axis=0).T))]
    s = np.arange(0, d[-1], 0.1)
    P = np.c_[np.interp(s, d, cl[:, 0]), np.interp(s, d, cl[:, 1])]
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    return P + world["lane_offset"] * np.c_[-T[:, 1], T[:, 0]]

def seg_dist(L, x, y):
    """Distance from (x, y) to the polyline L (point to segment, not to the nearest vertex)."""
    A, B = L[:-1], L[1:]
    E = B - A
    t = np.clip(((x - A[:, 0]) * E[:, 0] + (y - A[:, 1]) * E[:, 1]) / np.maximum((E ** 2).sum(1), 1e-12), 0, 1)
    return float(np.min(np.hypot(A[:, 0] + t * E[:, 0] - x, A[:, 1] + t * E[:, 1] - y)))

for run in sys.argv[1:]:
    w = json.load(open(f"{run}/world.json"))
    if "centerline" not in w:   # older runs: same site, take the route geometry from a current world.json
        ref = json.load(open(__file__.rsplit("/", 2)[0] + "/runs/roundtrip_camera_095621/world.json"))
        w = ref
    rows = [r for r in csv.DictReader(open(f"{run}/run.csv")) if r.get("gx") not in (None, "")]
    if not rows:
        print(f"{run}: no ground truth"); continue
    G = np.array([[float(r["t"]), float(r["gx"]), float(r["gy"])] for r in rows])
    L = lane_of(w)
    # lateral distance to the lane polyline itself (point to segment)
    lat = np.array([seg_dist(L, x, y) for _, x, y in G[::5]])
    people = [(b["cx"], b["cy"]) for b in w["boxes"] if b["k"] == "person"]
    near_p = min((math.hypot(x - px, y - py) - 0.25 for _, x, y in G for px, py in people), default=float("inf"))
    goal = w["goal"]
    dg = np.hypot(G[:, 1] - goal[0], G[:, 2] - goal[1])
    reached = bool(np.any(dg < 3.0))
    t_goal = float(G[np.argmax(dg < 3.0), 0]) if reached else float("nan")
    moved = float(np.sum(np.hypot(np.diff(G[:, 1]), np.diff(G[:, 2]))))
    print(f"{run.rstrip('/').split('/')[-1]}: reached {reached}, time {t_goal:.0f} s, driven {moved:.0f} m, "
          f"lane distance median {100*np.median(lat):.1f} cm / p95 {100*np.percentile(lat,95):.1f} cm, "
          f"closest to a person (centre to box edge) {near_p:.2f} m")
