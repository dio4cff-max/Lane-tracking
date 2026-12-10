#!/usr/bin/env python3
"""Occupancy map for the Nav2 baseline from the site boxes (world.json written by hospital_world.py).

Curbs, pillars and buildings are occupied; standing people are left out (a map is built without
them). Free elsewhere. Also writes the lane waypoints (left cart lane, every --step m).

    make_map.py world.json out_dir [--res 0.1] [--step 4]
"""
import argparse, json, math, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("world"); ap.add_argument("out")
ap.add_argument("--res", type=float, default=0.1); ap.add_argument("--step", type=float, default=4.0)
a = ap.parse_args()
j = json.load(open(a.world))
cl = np.array(j["centerline"], float)
x0, y0 = cl.min(0) - 6.0
x1, y1 = cl.max(0) + 6.0
W, H = int(math.ceil((x1 - x0) / a.res)), int(math.ceil((y1 - y0) / a.res))
occ = np.zeros((H, W), bool)
xs = x0 + (np.arange(W) + 0.5) * a.res
ys = y0 + (np.arange(H) + 0.5) * a.res
for b in j["boxes"]:
    if b["k"] == "person":
        continue
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    r = 0.5 * math.hypot(b["sx"], b["sy"])
    ix = np.where((xs > b["cx"] - r - a.res) & (xs < b["cx"] + r + a.res))[0]
    iy = np.where((ys > b["cy"] - r - a.res) & (ys < b["cy"] + r + a.res))[0]
    if len(ix) == 0 or len(iy) == 0:
        continue
    X, Y = np.meshgrid(xs[ix], ys[iy])
    u = c * (X - b["cx"]) + s * (Y - b["cy"])
    v = -s * (X - b["cx"]) + c * (Y - b["cy"])
    inside = (np.abs(u) <= b["sx"] / 2 + a.res / 2) & (np.abs(v) <= b["sy"] / 2 + a.res / 2)
    occ[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1] |= inside
img = np.where(occ, 0, 254).astype(np.uint8)[::-1]   # PGM rows top-down, map y up
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, "map.pgm"), "wb") as f:
    f.write(f"P5\n{W} {H}\n255\n".encode()); f.write(img.tobytes())
with open(os.path.join(a.out, "map.yaml"), "w") as f:
    f.write(f"image: map.pgm\nmode: trinary\nresolution: {a.res}\norigin: [{x0:.3f}, {y0:.3f}, 0.0]\n"
            "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
# lane waypoints: centre line shifted left by lane_offset (the robot's lane)
d = np.r_[0, np.cumsum(np.hypot(*np.diff(cl, axis=0).T))]
s_new = np.arange(0, d[-1], 0.25)
P = np.c_[np.interp(s_new, d, cl[:, 0]), np.interp(s_new, d, cl[:, 1])]
T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
N = np.c_[-T[:, 1], T[:, 0]]
L = P + j["lane_offset"] * N
k = max(1, int(round(a.step / 0.25)))
idx = list(range(k, len(L), k))
if idx[-1] != len(L) - 1:
    idx.append(len(L) - 1)
wp = [[float(L[i, 0]), float(L[i, 1]), float(math.atan2(T[i, 1], T[i, 0]))] for i in idx]
json.dump({"waypoints": wp, "lane": L[::4].round(3).tolist(), "goal": j["goal"]}, open(os.path.join(a.out, "route.json"), "w"))
print(f"map {W}x{H} at {a.res} m, {occ.sum()} occupied cells; {len(wp)} waypoints over {d[-1]:.0f} m")
