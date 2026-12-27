#!/usr/bin/env python3
"""Run every robot preset on the hospital route in the fast Rust simulator and compare.

    compare_robots.py OUT_DIR [preset ...]

For each preset: params YAML (hospital.yaml + robot), site_sim run (CSV), trajectory plot,
and one summary row: finished?, time, lateral error from the lane centre, smallest
footprint clearance to curbs/pillars/people, speed when passing each person.
"""
import csv
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import hospital_site as H  # noqa: E402
import robots  # noqa: E402
from hospital_world import PEOPLE  # noqa: E402


def footprint(x, y, yaw, L, W, n=7):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(a, b) for a in np.linspace(-L / 2, L / 2, n) for b in (-W / 2, W / 2)]
    pts += [(a, b) for a in (-L / 2, L / 2) for b in np.linspace(-W / 2, W / 2, 5)]
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in pts]


def box_dist(px, py, b):
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    lx, ly = c * (px - b["cx"]) + s * (py - b["cy"]), -s * (px - b["cx"]) + c * (py - b["cy"])
    return math.hypot(max(abs(lx) - b["sx"] / 2, 0), max(abs(ly) - b["sy"] / 2, 0))


def evaluate(csv_path, boxes, L, W):
    rows = list(csv.DictReader(open(csv_path)))
    t = np.array([float(r["t"]) for r in rows])
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    yaw = np.array([float(r["yaw"]) for r in rows])
    v = np.array([float(r["v"]) for r in rows])
    centres = np.array([[b["cx"], b["cy"]] for b in boxes])
    clear = []
    for i in range(0, len(x), 3):
        near = [boxes[j] for j in np.nonzero(np.hypot(centres[:, 0] - x[i], centres[:, 1] - y[i]) < 25)[0]]
        clear.append(min((box_dist(px, py, b) for b in near for px, py in footprint(x[i], y[i], yaw[i], L, W)), default=99))
    lane = H.offset(H.route_centerline(), H.ROBOT_LANE_OFFSET)
    A, E = lane[:-1], np.diff(lane, axis=0)   # point to segment, not to the nearest vertex
    EE = np.maximum((E ** 2).sum(1), 1e-12)
    err = []
    for a, b in zip(x, y):
        k = np.clip(((a - A[:, 0]) * E[:, 0] + (b - A[:, 1]) * E[:, 1]) / EE, 0, 1)
        err.append(np.min(np.hypot(A[:, 0] + k * E[:, 0] - a, A[:, 1] + k * E[:, 1] - b)))
    err = np.array(err)
    goal = H.to_m(H.ROUTE_PX)[-1]
    finished = abs(x[-1] - goal[0]) < 2.0 and y[-1] > goal[1] - 3.0
    people = []
    for px, py, _ in PEOPLE:
        i = int(np.argmin(np.hypot(x - px, y - py)))
        people.append((v[i], math.hypot(x[i] - px, y[i] - py)))
    return dict(finished=finished, time=t[-1], err_med=float(np.median(err)), err95=float(np.percentile(err, 95)),
                clear=float(min(clear)), people=people)


def main(out, names):
    os.makedirs(out, exist_ok=True)
    js = os.path.join(out, "world.json")
    subprocess.run([sys.executable, os.path.join(HERE, "hospital_world.py"), "--out", os.path.join(out, "world.sdf"), "--json", js],
                   check=True, stdout=subprocess.DEVNULL)
    boxes = json.load(open(js))["boxes"]
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "hdm_core", "--example", "site_sim"], cwd=WS, check=True)
    exe = os.path.join(WS, "target", "release", "examples", "site_sim")
    lines = ["| หุ่น | ขนาด (ยาว×กว้าง) | LiDAR | ถึงปลายทาง | เวลา (s) | ห่างเส้นกลางเลน median / 95% (m) | ช่องว่างตัวรถน้อยสุด (m) | P1 v / ระยะ | P2 v / ระยะ | P3 v / ระยะ |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = robots.PRESETS[n]
        yml = os.path.join(out, f"params_{n}.yaml")
        subprocess.run([sys.executable, os.path.join(HERE, "robots.py"), "params", n, os.path.join(WS, "hdm_node", "config", "hospital.yaml"), yml], check=True)
        cs = os.path.join(out, f"run_{n}.csv")
        env = dict(os.environ, LIDAR=robots.lidar_spec(n))
        res = subprocess.run([exe, js, yml, cs], env=env, capture_output=True, text=True)
        final = [ln for ln in res.stdout.splitlines() if ln.startswith("FINAL")]
        print(n, final[0] if final else res.stderr[-400:])
        subprocess.run([sys.executable, os.path.join(HERE, "plot_site_run.py"), cs, os.path.join(out, f"trajectory_{n}.png"),
                        "--robot", n, "--title", f"Rust sim · หุ่น {n} ({r['length']}×{r['width']} m)"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        e = evaluate(cs, boxes, r["length"], r["width"])
        li = r["lidar"]
        ppl = " | ".join(f"{pv:.2f} / {pd:.1f}" for pv, pd in e["people"])
        lines.append(f"| {n} | {r['length']}×{r['width']} | {li['beams']}ch z={li['z']} | {'ใช่' if e['finished'] else '**ไม่**'} | "
                     f"{e['time']:.0f} | {e['err_med']:.2f} / {e['err95']:.2f} | {e['clear']:.2f} | {ppl} |")
    table = "\n".join(lines)
    open(os.path.join(out, "summary.md"), "w").write(table + "\n")
    print(table)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or list(robots.PRESETS))
