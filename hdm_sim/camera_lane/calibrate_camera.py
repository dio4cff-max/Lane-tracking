#!/usr/bin/env python3
"""Lens calibration from a short clip of the printed checkerboard (make_checkerboard.py), filmed with
the same camera settings as the walkway clips (same lens, resolution, stabilisation off).

    calibrate_camera.py BOARD.mov --out config/iphone15_calib.yaml [--pattern 9x6 --square 0.025]

Move the board around the whole image (corners and edges too) and tilt it; 15-30 s is enough.
Writes fx, fy, cx, cy, distortion (k1 k2 p1 p2 k3) and the image size, plus the reprojection error;
set `calibration: iphone15_calib.yaml` in the camera config to use it."""
import argparse, math, os, sys
import numpy as np, cv2, yaml

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("--out", required=True)
ap.add_argument("--pattern", default="9x6"); ap.add_argument("--square", type=float, default=0.025)
ap.add_argument("--max-views", type=int, default=40)
a = ap.parse_args()
nx, ny = map(int, a.pattern.lower().split("x"))
obj = np.zeros((nx * ny, 3), np.float32); obj[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * a.square
cap = cv2.VideoCapture(a.clip)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10000
step = max(1, n // (4 * a.max_views))
objs, imgs, size, k, last = [], [], None, 0, None
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
while True:
    ok, f = cap.read()
    if not ok: break
    k += 1
    if k % step: continue
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); size = g.shape[::-1]
    found, c = cv2.findChessboardCorners(g, (nx, ny), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found: continue
    c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)
    if last is not None and np.median(np.linalg.norm(c - last, axis=2)) < 0.02 * size[0]:
        continue                                  # too similar to the previous view
    objs.append(obj); imgs.append(c); last = c
    if len(objs) >= a.max_views: break
print(f"board found in {len(objs)} views")
if len(objs) < 8:
    sys.exit("need at least 8 different views of the board")
rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None)
hfov = 2 * math.degrees(math.atan(size[0] / 2 / K[0, 0]))
res = dict(image_width=int(size[0]), image_height=int(size[1]), fx=float(K[0, 0]), fy=float(K[1, 1]),
           cx=float(K[0, 2]), cy=float(K[1, 2]), dist=[float(v) for v in dist.ravel()[:5]],
           rms_px=float(rms), hfov_deg=round(hfov, 2), views=len(objs))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
yaml.safe_dump(res, open(a.out, "w"), sort_keys=False)
print(f"reprojection error {rms:.2f} px (good: < 1 px); horizontal field of view {hfov:.1f} deg; wrote {a.out}")
