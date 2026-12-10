#!/usr/bin/env python3
"""Draw what the lane monitor saw on chosen clip frames (output of monitor_clips.sh with DUMP_POINTS=1).

    render_monitor_frames.py CLIP.MOV RUN/IMG_xxxx.csv OUT_DIR T1 [T2 ...]     (times in s)

Per frame: paint points (orange), walkway-edge points (red), tracked paint lines (yellow), tracked
edge lines (cyan), the robot body (white, +-half width, 0.3 m default) and the status line.
Privacy: everything above the floor in range is blurred (the clips show people); keep local.
"""
import csv, math, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lanecam as LC  # noqa: E402


def main():
    clip, csv_path, out = sys.argv[1:4]
    times = [float(t) for t in sys.argv[4:]]
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(csv_path)))
    fps = 1.0 / (float(rows[1]["t"]) - float(rows[0]["t"]))
    pts = {}
    if os.path.exists(csv_path + ".pts"):
        want = {int(round(t * fps)) for t in times}
        with open(csv_path + ".pts") as f:
            for line in f:
                k, kind, x, y = line.split()
                k = int(k)
                if k in want:
                    pts.setdefault(k, []).append((int(kind), float(x), float(y)))
    cap = cv2.VideoCapture(clip)
    W, H = 960, 540
    half = float(os.environ.get("HALF_WIDTH", 0.3))
    for t in times:
        k = int(round(t * fps))
        r = rows[min(k, len(rows) - 1)]
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, fr = cap.read()
        if not ok:
            continue
        img = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
        cam = LC.Camera.load(os.path.join(HERE, "config", "iphone15_ultrawide.yaml"), pitch_deg=float(r["pitch_deg"]))
        s = W / cam.W
        keep = cv2.resize(cam.BELOW.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        img = np.where(keep[..., None], img, cv2.GaussianBlur(img, (0, 0), 9))

        def P(x, y):
            u, v = cam.project(np.asarray(x), np.asarray(y), np.zeros_like(np.asarray(x, float)))
            return u * s, v * s

        for kind, x, y in pts.get(k, []):
            u, v = P([x], [y])
            if np.isfinite(u[0]):
                cv2.circle(img, (int(u[0]), int(v[0])), 2, (0, 140, 255) if kind == 1 else (0, 0, 255), -1)
        xs = np.linspace(0.6, 6.0, 40)
        for key, col in (("pl", (0, 230, 255)), ("pr", (0, 230, 255)), ("el", (255, 255, 0)), ("er", (255, 255, 0))):
            a, b = float(r[key + "_a"]), float(r[key + "_b"])
            if math.isfinite(a):
                u, v = P(xs, a + b * xs)
                q = np.c_[u, v][np.isfinite(u)].astype(np.int32)
                cv2.polylines(img, [q], False, col, 2)
        for y in (half, -half):
            u, v = P(np.linspace(0.6, 2.0, 10), np.full(10, y))
            q = np.c_[u, v][np.isfinite(u)].astype(np.int32)
            cv2.polylines(img, [q], False, (255, 255, 255), 1)
        txt = (f"t {t:.1f}s {r['state']} off {float(r['offset']):+.2f} w {float(r['width']):.2f} "
               f"mL {float(r['margin_l']):+.2f} mR {float(r['margin_r']):+.2f} {r['left']}|{r['right']} pitch {float(r['pitch_deg']):.1f}")
        cv2.rectangle(img, (0, H - 26), (W, H), (0, 0, 0), -1)
        cv2.putText(img, txt, (6, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out, f"{os.path.basename(csv_path)[:-4]}_{t:06.1f}.jpg"), img)


if __name__ == "__main__":
    main()
