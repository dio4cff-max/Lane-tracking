#!/usr/bin/env python3
"""Pick frames from the hospital clips and pre-label them with the current (colour-rule) model.

    make_dataset.py --clips DIR --out ../../../data/seg_dataset [--every 3.5]

Writes OUT/images/<clip>_<t>.png (640x360), OUT/prelabels/<same>.png (class ids: 0 other,
1 walkway, 2 yellow line) and OUT/index.json (clip, time, split). Split is by 30 s blocks of each
clip (every 4th block is test), so neighbouring frames never land on both sides.
The dataset holds people's images: it stays on this machine.
"""
import argparse, json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lanecam as LC  # noqa: E402

CLIPS = os.environ.get("CLIPS_DIR", os.path.join(HERE, "../../../data/site_video"))   # not published
NAMES = ["IMG_0596", "IMG_0602", "IMG_0606", "IMG_0607"]
W, H = 640, 360


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "../../../data/seg_dataset"))
    ap.add_argument("--clips", default=CLIPS, help="folder with the IMG_*.MOV clips (or set CLIPS_DIR)")
    ap.add_argument("--every", type=float, default=3.5, help="seconds between picked frames")
    ap.add_argument("--config", default=os.path.join(HERE, "../config/iphone15_ultrawide.yaml"))
    a = ap.parse_args()
    for d in ("images", "prelabels", "labels"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    index = []
    rng = np.random.default_rng(7)
    for name in NAMES:
        cap = cv2.VideoCapture(os.path.join(a.clips, name + ".MOV"))
        if not cap.isOpened():
            sys.exit(f"cannot open {name}.MOV in {a.clips} (use --clips)")
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cam = LC.Camera.load(a.config, image_width=W0, image_height=H0)
        model, tr = LC.AdaptiveModel(), LC.PitchTracker()
        tr.start(cam)
        step = max(1, round(fps / 10))
        dur = n / fps
        picks = [t + rng.uniform(-0.5, 0.5) for t in np.arange(2.0, dur - 1.0, a.every)]
        if name == "IMG_0602":
            picks = [t for t in picks if t < 13.0]          # the clip ends looking at the roof
        pi = 0
        for k in range(n):
            ok, fr = cap.read()
            if not ok:
                break
            if k % step:
                continue
            t = k / fps
            small, walk, off, sky, paint = LC.segment_adaptive(cam, fr, model)
            tr.update(cam, walk, paint)
            if pi < len(picks) and t >= picks[pi]:
                pi += 1
                lab = np.zeros(walk.shape, np.uint8)
                lab[walk] = 1
                lab[paint] = 2
                stem = f"{name}_{t:06.1f}"
                cv2.imwrite(os.path.join(a.out, "images", stem + ".png"), cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA))
                cv2.imwrite(os.path.join(a.out, "prelabels", stem + ".png"), cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST))
                split = "test" if int(t // 30) % 4 == 3 else "train"
                index.append(dict(stem=stem, clip=name, t=round(t, 2), split=split, pitch=round(float(np.degrees(cam.pitch)), 1)))
        print(name, sum(1 for e in index if e["clip"] == name), "frames")
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    print(len(index), "frames;", sum(e["split"] == "test" for e in index), "test")


if __name__ == "__main__":
    main()
