#!/usr/bin/env python3
"""Better pre-labels for the frames you have not corrected yet (less to fix in the labelling tool).

    make_prelabels_v2.py MODEL.bin       (writes data/seg_dataset/prelabels_v2/<stem>.png)

From the CNN (trained on your corrected frames + the old labels) instead of the colour rules, then:
everything above the horizon is "other" (geometry from the frame's camera pitch in index.json), and the
yellow line comes from the colour / shape rule (thin, full resolution; the CNN's own yellow class is
blobby and becomes walkway), kept only where it lies on a straight line on the floor (RANSAC, as
the lane rule; sun specks dropped). Frames you already corrected are skipped; prelabels/ (the old model, the
baseline evaluate.py compares against) is never touched.
"""
import json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from infer_np import NpSeg, upsample
import lanecam as LC

DATA = os.path.abspath(os.path.join(HERE, "../../../data/seg_dataset"))
CFG = os.path.join(os.path.dirname(HERE), "config", "iphone15_ultrawide.yaml")


def main():
    net = NpSeg(sys.argv[1])
    out = os.path.join(DATA, "prelabels_v2")
    os.makedirs(out, exist_ok=True)
    n = 0
    for e in json.load(open(os.path.join(DATA, "index.json"))):
        if os.path.exists(os.path.join(DATA, "labels", e["stem"] + ".png")):
            continue
        img = cv2.imread(os.path.join(DATA, "images", e["stem"] + ".png"))
        H, W = img.shape[:2]
        cam = LC.Camera.load(CFG, image_width=W, image_height=H, pitch_deg=e["pitch"])
        small = cv2.resize(img, (cam.W, cam.H), interpolation=cv2.INTER_AREA)
        lo = upsample(net.logits(small), H, W)
        cls = lo.argmax(0).astype(np.uint8)
        cls[cls == 2] = 1
        below = cv2.resize(cam.BELOW.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        cls[~below] = 0
        paint = LC.paint_mask(cam, cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
        # only paint on a straight lane line on the floor (sun specks and stray yellow dropped)
        if paint.any():
            xy = np.c_[cam.GX[paint], cam.GY[paint]]
            lines = LC.LaneEstimator()._fit_lines(xy, np.random.default_rng(0))
            on = np.zeros(len(xy), bool)
            for a_, b_ in lines:
                on |= np.abs(xy[:, 1] - (a_ + b_ * xy[:, 0])) < 0.12
            keep = np.zeros_like(paint)
            keep[paint] = on
            paint = keep
        paint = cv2.resize(paint.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        cls[paint & below] = 2
        cv2.imwrite(os.path.join(out, e["stem"] + ".png"), cls)
        n += 1
    print(f"wrote {n} pre-labels to {out}")


if __name__ == "__main__":
    main()
