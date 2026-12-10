#!/usr/bin/env python3
"""Overlay video of what the lane monitor saw on a whole clip (output of monitor_clips.sh with DUMP_POINTS=1).

    render_monitor_video.py CLIP.MOV RUN/IMG_xxxx.csv OUT.mp4 [--rate R] [--fps-out F]

By default frames are read with ffmpeg at the CSV's rate (5 fps, 960x540: the same frames the monitor
saw), so frame k is CSV row k. With --rate 30 the video is read at 30 fps for smooth motion and each frame
shows the latest monitor output at or before it (row floor(t * 5)): the overlay updates every 0.2 s, as on
the robot, and lags the image by up to 0.2 s. Drawing is the same as render_monitor_frames.py: paint points (orange), walkway-edge
points (red), tracked paint lines (yellow), tracked edge lines (cyan), robot body (white), plus a state
badge and a state timeline along the bottom (green in_lane, amber near_boundary, red out_of_lane /
wrong_lane, grey no_lane; white marks = TRUE_EPISODES from summarize_monitor_clips.py).
Privacy: everything above the floor is blurred (the clips show people); keep the output local.
"""
import argparse, csv, math, os, subprocess, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lanecam as LC  # noqa: E402

COL = {"in_lane": (80, 190, 60), "near_boundary": (0, 170, 255), "out_of_lane": (40, 40, 230),
       "wrong_lane": (180, 40, 200), "no_lane": (130, 130, 130)}


def true_spells(clip):
    try:
        from summarize_monitor_clips import TRUE_EPISODES
        return TRUE_EPISODES.get(clip, [])
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip"); ap.add_argument("csv"); ap.add_argument("out")
    ap.add_argument("--rate", type=float, default=0, help="read the clip at this rate (default: the CSV rate)")
    ap.add_argument("--fps-out", type=float, default=0, help="output rate (default: the read rate, real time)")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    fps = 1.0 / (float(rows[1]["t"]) - float(rows[0]["t"]))
    W, H = 960, 540
    pts = {}
    if os.path.exists(a.csv + ".pts"):
        with open(a.csv + ".pts") as f:
            for line in f:
                k, kind, x, y = line.split()
                pts.setdefault(int(k), []).append((int(kind), float(x), float(y)))
    clip = os.path.basename(a.csv)[:-4]
    spells = true_spells(clip)
    half = float(os.environ.get("HALF_WIDTH", 0.3))
    T = float(rows[-1]["t"]) or 1.0
    # state timeline, drawn once
    TL = 10
    tl = np.zeros((TL, W, 3), np.uint8)
    for i, r in enumerate(rows):
        x0, x1 = int(i / len(rows) * W), int((i + 1) / len(rows) * W) + 1
        tl[:, x0:x1] = COL.get(r["state"], (0, 0, 0))
    for t0, t1 in spells:
        tl[:3, int(t0 / T * W):int(t1 / T * W) + 1] = (255, 255, 255)

    cams = {}

    def camera(pitch):
        key = round(pitch, 1)
        if key not in cams:
            cam = LC.Camera.load(os.path.join(HERE, "config", "iphone15_ultrawide.yaml"), pitch_deg=key)
            keep = cv2.resize(cam.BELOW.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            cams[key] = (cam, keep)
        return cams[key]

    rate = a.rate or fps
    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", a.clip, "-vf", f"fps={rate:g},scale={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{W}x{H + TL + 26}", "-r", f"{a.fps_out or rate:g}", "-i", "-",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    j = 0
    nrows = len(rows)
    while True:
        k = int(j * fps / rate + 1e-6)
        if k >= nrows:
            break
        buf = dec.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        r = rows[k]
        cam, keep = camera(float(r["pitch_deg"]))
        s = W / cam.W
        img = np.where(keep[..., None], img, cv2.GaussianBlur(img, (0, 0), 9))

        def P(x, y):
            u, v = cam.project(np.asarray(x), np.asarray(y), np.zeros_like(np.asarray(x, float)))
            return u * s, v * s

        pk = pts.get(k, [])
        if pk:
            arr = np.array([(x, y) for _, x, y in pk]); kinds = np.array([kd for kd, _, _ in pk])
            u, v = P(arr[:, 0], arr[:, 1])
            for uu, vv, kd in zip(u, v, kinds):
                if np.isfinite(uu):
                    cv2.circle(img, (int(uu), int(vv)), 2, (0, 140, 255) if kd == 1 else (0, 0, 255), -1)
        xs = np.linspace(0.6, 6.0, 40)
        for key, col in (("pl", (0, 230, 255)), ("pr", (0, 230, 255)), ("el", (255, 255, 0)), ("er", (255, 255, 0))):
            aa, bb = float(r[key + "_a"]), float(r[key + "_b"])
            if math.isfinite(aa):
                u, v = P(xs, aa + bb * xs)
                q = np.c_[u, v][np.isfinite(u)].astype(np.int32)
                cv2.polylines(img, [q], False, col, 2)
        for y in (half, -half):
            u, v = P(np.linspace(0.6, 2.0, 10), np.full(10, y))
            q = np.c_[u, v][np.isfinite(u)].astype(np.int32)
            cv2.polylines(img, [q], False, (255, 255, 255), 1)
        # state badge
        st = r["state"]
        cv2.rectangle(img, (8, 8), (8 + 14 * len(st) + 16, 44), COL.get(st, (0, 0, 0)), -1)
        cv2.putText(img, st, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        t = j / rate
        if any(t0 <= t <= t1 for t0, t1 in spells):
            cv2.putText(img, "cart truly on a line", (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        bar = np.zeros((26, W, 3), np.uint8)
        txt = (f"{clip}  t {t:5.1f}s  off {float(r['offset']):+.2f}  w {float(r['width']):.2f}  "
               f"mL {float(r['margin_l']):+.2f}  mR {float(r['margin_r']):+.2f}  {r['left']}|{r['right']}  pitch {float(r['pitch_deg']):.1f}")
        cv2.putText(bar, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        line = tl.copy()
        cx = int(t / (nrows / fps) * W)
        line[:, max(cx - 1, 0):cx + 2] = (255, 255, 255)
        enc.stdin.write(np.vstack([img, line, bar]).tobytes())
        j += 1
    dec.stdout.close(); dec.kill(); dec.wait()
    enc.stdin.close(); enc.wait()
    print(f"wrote {a.out} ({j} frames at {a.fps_out or rate:g} fps)")


if __name__ == "__main__":
    main()
