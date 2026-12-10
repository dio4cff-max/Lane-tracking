#!/usr/bin/env python3
"""Run the camera lane perception on a recorded clip (e.g. an iPhone pushed along the hospital
walkway on a cart) and show what the robot would see and do.

    process_video.py CLIP.mov --config config/iphone15_ultrawide.yaml --out runs/clip1
    options: --start S --end S   --hz 10 (frames per second processed)   --mode adaptive|gazebo|cnn [--seg-model M.bin]
             --no-blur (keep everything above the floor sharp; by default it is blurred for privacy)

Writes, in --out:
  overlay.mp4  the clip with the walkway (blue), off-walkway ground (green), walkway-edge and object
               points, both edge lines, the lane line the robot would follow (yellow), the near/far
               steering points, range marks every metre, a bird's-eye inset and a status line;
  lane.csv     per processed frame: time, lane found, offset of the lane line from the robot (+ = lane
               to the left), heading of the lane, walkway width, edge lines, time per frame;
  lane.png     offset and width over time.
Open loop: the robot does not steer the clip, so "offset" is where the robot would move to, and on a
clip pushed along the lane it should stay near zero.

Privacy: the clip is processed on this computer only. Everything above the floor region is blurred
in overlay.mp4 (faces of people at walking distance are above it); the original is not modified.
"""
import argparse, csv, math, os, subprocess, sys, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lanecam as LC  # noqa: E402

YELLOW, RED, MAG, WHITE, CYAN, ORANGE = (0, 220, 255), (0, 0, 255), (255, 0, 255), (255, 255, 255), (255, 255, 0), (0, 128, 255)


def ground_poly(cam, line, x0=0.6, x1=10.0):
    xs = np.linspace(x0, x1, 40)
    u, v = cam.project(xs, line[0] + line[1] * xs, np.zeros_like(xs))
    return np.array([(a, b) for a, b in zip(u, v) if np.isfinite(a)])


def draw(cam, frame, small, walk, off, P, ref, est, ms, t, blur, scale, paint=None):
    H0, W0 = frame.shape[:2]
    img = cv2.resize(frame, (int(W0 * scale), int(H0 * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    k = w / cam.W
    m_walk = cv2.resize(walk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    m_off = cv2.resize(off.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if blur:
        # blur all of the image except the floor seen within range (privacy: faces, name tags)
        keep = cv2.resize(cam.BELOW.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        blurred = cv2.GaussianBlur(img, (0, 0), 9)
        img = np.where(keep[..., None], img, blurred)
    img[m_walk] = (0.65 * img[m_walk] + 0.35 * np.array([255, 150, 50])).astype(np.uint8)
    img[m_off] = (0.65 * img[m_off] + 0.35 * np.array([60, 200, 60])).astype(np.uint8)
    if paint is not None and paint.any():
        m_p = cv2.resize(paint.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        img[m_p] = ORANGE
    X, Y, Z = P[:, 0] + cam.frame_x, P[:, 1], P[:, 2] + cam.frame_z
    u, v = cam.project(X, Y, Z)
    for ui, vi, zi in zip(u, v, Z):
        if np.isfinite(ui) and 0 <= ui < cam.W and 0 <= vi < cam.H and zi > 0.05:
            cv2.circle(img, (int(ui * k), int(vi * k)), 2, RED if abs(zi - cam.curb_z) < 1e-3 else MAG, -1)
    # range marks on the floor straight ahead
    for r in range(1, 11):
        uu, vv = cam.project([cam.cam_x + r], [0.0], [0.0])
        if np.isfinite(uu[0]) and 0 <= vv[0] < cam.H:
            p = (int(uu[0] * k), int(vv[0] * k))
            cv2.line(img, (p[0] - 6, p[1]), (p[0] + 6, p[1]), WHITE, 1)
            cv2.putText(img, f"{r}m", (p[0] + 8, p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)
    for side in ("left", "right"):
        ln = est.left if side == "left" else est.right
        if ln is not None:
            pts = ground_poly(cam, ln)
            if len(pts) > 1:
                cv2.polylines(img, [(pts * k).astype(np.int32)], False, CYAN, 2, cv2.LINE_AA)
    for ln in est.paint:          # tracked painted lines: nearest left / right of the robot
        if ln is None:
            continue
        pts = ground_poly(cam, ln)
        if len(pts) > 1:
            cv2.polylines(img, [(pts * k).astype(np.int32)], False, ORANGE, 2, cv2.LINE_AA)
    status, col = "no lane", (0, 0, 255)
    if ref.get("valid"):
        lane = np.array([ref["offset"], math.tan(ref["heading"])])
        pts = ground_poly(cam, lane)
        if len(pts) > 1:
            cv2.polylines(img, [(pts * k).astype(np.int32)], False, YELLOW, 3, cv2.LINE_AA)
        for x, yy in ((est.near, ref["near"]), (est.far, ref["far"])):
            uu, vv = cam.project([x], [yy], [0.0])
            if np.isfinite(uu[0]):
                cv2.circle(img, (int(uu[0] * k), int(vv[0] * k)), 7, YELLOW, 2, cv2.LINE_AA)
        off_cm = 100 * ref["offset"]
        status = ("in lane" if abs(off_cm) < 30 else ("lane is LEFT" if off_cm > 0 else "lane is RIGHT")) + f" [{ref.get('source')}]"
        col = (0, 200, 0) if abs(off_cm) < 30 else (0, 165, 255)
        # steering cue: bearing of the far point (two-point model's anticipation)
        ang = math.atan2(ref["far"], est.far)
        c0 = (w // 2, h - 30)
        cv2.arrowedLine(img, c0, (int(c0[0] - 60 * math.sin(ang)), int(c0[1] - 60 * math.cos(ang))), YELLOW, 3, tipLength=0.3)
    # bird's-eye inset: 10 m ahead, +-5 m
    S = 220
    bev = np.full((S, S, 3), 245, np.uint8)
    m2px = S / 10.0
    to = lambda x, y: (int(S / 2 - y * m2px), int(S - 1 - x * m2px))
    for x, y, z in zip(X, Y, Z):
        p = to(x, y)
        if 0 <= p[0] < S and 0 <= p[1] < S:
            bev[p[1], p[0]] = (190, 190, 190) if z < 0.05 else ((0, 0, 255) if z < 0.2 else (200, 0, 200))
    for ln, c in ((est.left, CYAN), (est.right, CYAN), (est.paint[0], ORANGE), (est.paint[1], ORANGE)):
        if ln is not None:
            cv2.line(bev, to(0, ln[0]), to(10, ln[0] + 10 * ln[1]), c, 1)
    if ref.get("valid"):
        cv2.line(bev, to(0, ref["offset"]), to(10, ref["offset"] + 10 * math.tan(ref["heading"])), YELLOW, 2)
    cv2.rectangle(bev, to(0.4, 0.3), to(-0.4, -0.3), (40, 40, 40), -1)
    img[10:10 + S, w - S - 10:w - 10] = bev
    cv2.rectangle(img, (w - S - 10, 10), (w - 10, 10 + S), (60, 60, 60), 1)
    # status line
    txt = f"t {t:6.1f}s  {status}"
    if ref.get("valid"):
        txt += f"  offset {100 * ref['offset']:+.0f} cm  heading {math.degrees(ref['heading']):+.1f} deg"
        if ref.get("width"):
            txt += f"  width {ref['width']:.2f} m"
    txt += f"  {ms:.1f} ms/frame"
    cv2.rectangle(img, (0, h - 22), (w, h), (0, 0, 0), -1)
    cv2.putText(img, txt, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col if ref.get("valid") else (0, 0, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--config", default=os.path.join(HERE, "config", "iphone15_ultrawide.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--mode", default="adaptive", choices=["adaptive", "gazebo", "cnn"])
    ap.add_argument("--seg-model", help="seg_model.bin for --mode cnn (default: the config's seg_model)")
    ap.add_argument("--cnn-paint", default="cnn", choices=["rule", "cnn", "both"], help="yellow line source in --mode cnn")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--out-width", type=int, default=960)
    ap.add_argument("--no-blur", action="store_true")
    ap.add_argument("--height", type=float, help="lens above the floor (m), overrides the config")
    ap.add_argument("--pitch", type=float, help="downward tilt (deg), overrides the config (start value with auto pitch)")
    ap.add_argument("--no-auto-pitch", action="store_true", help="keep the pitch fixed even if the config has auto_pitch")
    ap.add_argument("--paint-max-x", type=float, default=None, help="use painted-line points only this far ahead (m)")
    ap.add_argument("--dir-skew", type=float, help="new paint lines within this slope of the tracked ones (0 = off; default 0.15)")
    ap.add_argument("--hfov", type=float, help="horizontal field of view (deg), overrides the config")
    a = ap.parse_args()
    out = a.out or os.path.splitext(a.clip)[0] + "_lane"
    os.makedirs(out, exist_ok=True)
    cap = cv2.VideoCapture(a.clip)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    over = {k: v for k, v in (("height", a.height), ("pitch_deg", a.pitch), ("hfov_deg", a.hfov)) if v is not None}
    import yaml
    if not yaml.safe_load(open(a.config)).get("calibration"):
        over.update(image_width=W0, image_height=H0)   # field-of-view model: take the clip's own size
    cam = LC.Camera.load(a.config, **over)
    if (cam.W0, cam.H0) != (W0, H0):
        if abs(W0 / H0 - cam.W0 / cam.H0) > 0.01:
            sys.exit(f"clip is {W0}x{H0} but the config expects {cam.W0}x{cam.H0} (rotated? other aspect?)")
        print(f"note: clip {W0}x{H0}, config {cam.W0}x{cam.H0}: same aspect, intrinsics scale with the size")
    model = LC.AdaptiveModel()
    if a.mode == "cnn":
        sm = a.seg_model or cam.cfg.get("seg_model")
        if not sm:
            sys.exit("--mode cnn needs --seg-model or seg_model in the config")
        net = LC.load_cnn(sm)
        seg = lambda bgr: LC.segment_cnn(cam, bgr, net, a.cnn_paint)
    elif a.mode == "adaptive":
        seg = lambda bgr: LC.segment_adaptive(cam, bgr, model)
    else:
        seg = lambda bgr: LC.segment_gazebo(cam, bgr)
    est = LC.LaneEstimator()
    if a.paint_max_x:
        est.paint_max_x = a.paint_max_x
    if a.dir_skew is not None:
        est.max_dir_skew = a.dir_skew
    auto = bool(cam.cfg.get("auto_pitch")) and not a.no_auto_pitch
    ptr = LC.PitchTracker() if auto else None
    if ptr:
        ptr.start(cam)
    step = max(1, int(round(fps / a.hz)))
    scale = a.out_width / W0
    ow, oh = a.out_width, int(round(H0 * scale)) // 2 * 2
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}",
                           "-r", f"{fps / step:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           os.path.join(out, "overlay.mp4")], stdin=subprocess.PIPE)
    rows, ms_all = [], []
    cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        t = a.start + (i - 1) / fps          # from the frame count (the stream position is unreliable at the end)
        if t > a.end:
            break
        if (i - 1) % step:
            continue
        t0 = time.perf_counter()
        small, walk, off, sky, paint = seg(frame)
        P = LC.points(cam, walk, off, sky)
        Pb = P + [cam.frame_x, 0.0, cam.frame_z]
        line_xy = np.c_[cam.GX[paint], cam.GY[paint]] if paint.any() else None
        ref = est.update(Pb, line_xy)
        ms = 1000 * (time.perf_counter() - t0)
        ms_all.append(ms)
        img = draw(cam, frame, small, walk, off, P, ref, est, ms, t, not a.no_blur, scale, paint)
        ff.stdin.write(np.ascontiguousarray(img[:oh, :ow]).tobytes())
        rows.append(dict(t=round(t, 3), valid=int(bool(ref.get("valid"))), offset_m=ref.get("offset"),
                         heading_deg=math.degrees(ref["heading"]) if ref.get("valid") else None, width_m=ref.get("width"),
                         left_y=None if est.left is None else est.left[0], right_y=None if est.right is None else est.right[0],
                         paint_l_y=None if est.paint[0] is None else est.paint[0][0],
                         paint_r_y=None if est.paint[1] is None else est.paint[1][0],
                         left_b=None if est.left is None else est.left[1], right_b=None if est.right is None else est.right[1],
                         paint_l_b=None if est.paint[0] is None else est.paint[0][1],
                         paint_r_b=None if est.paint[1] is None else est.paint[1][1], source=ref.get("source"),
                         walk_frac=round(float(walk.mean()), 3), pitch_deg=round(math.degrees(cam.pitch), 2), ms=round(ms, 2)))
        if ptr:   # after this frame is done: a new geometry applies from the next frame on
            ptr.update(cam, walk, paint)
    ff.stdin.close(); ff.wait()
    with open(os.path.join(out, "lane.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["t"])
        wr.writeheader(); wr.writerows(rows)
    if rows:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        t = np.array([r["t"] for r in rows]); val = np.array([r["valid"] for r in rows], bool)
        off = np.array([np.nan if r["offset_m"] is None else r["offset_m"] for r in rows], float)
        wid = np.array([np.nan if r["width_m"] is None else r["width_m"] for r in rows], float)
        fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        ax[0].plot(t, 100 * off, lw=1); ax[0].axhline(0, c="k", lw=0.5); ax[0].axhspan(-30, 30, color="g", alpha=0.08)
        ax[0].set_ylabel("lane offset (cm)\n+ = lane to the left"); ax[0].grid(alpha=.3)
        ax[1].plot(t, wid, lw=1, c="tab:orange"); ax[1].set_ylabel("walkway width (m)"); ax[1].set_xlabel("time in clip (s)"); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, "lane.png"), dpi=110)
        from collections import Counter
        src = Counter(r["source"] for r in rows)
        pit = np.array([r["pitch_deg"] for r in rows])
        print(f"camera pitch: {'automatic' if auto else 'fixed'}, median {np.median(pit):.1f} deg "
              f"(p5..p95 {np.percentile(pit, 5):.1f}..{np.percentile(pit, 95):.1f}), height {cam.cam_z:.2f} m")
        print("lane source share: " + ", ".join(f"{k} {100 * v / len(rows):.0f}%" for k, v in src.most_common()))
        print(f"{len(rows)} frames processed at {fps / step:.1f} Hz; lane found in {100 * val.mean():.0f}%; "
              f"|offset| median {100 * np.nanmedian(np.abs(off[val])) if val.any() else float('nan'):.0f} cm; "
              f"{np.mean(ms_all):.1f} ms per frame on this PC (median {np.median(ms_all):.1f})")
    print("wrote", out)


if __name__ == "__main__":
    main()
