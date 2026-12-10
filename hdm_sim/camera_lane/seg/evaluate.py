#!/usr/bin/env python3
"""Old colour rules vs the walkway CNN on the held-out test frames, against your corrected labels.

    evaluate.py MODEL.bin [MODEL2.bin ...] [--out runs/seg_eval] [--labels corrected|pre]

Old model = the pre-label of each frame (the adaptive colour rules run through the clip, as the robot
would). New = the CNN (numpy inference, same arithmetic as hdm_core::seg_cnn) on the frame alone.
Scored on the 320 x 180 processing grid, only frames of the test split (30 s blocks never trained on).

Per class IoU (walkway incl. paint, yellow line), pixel accuracy, and the lighting split the CNN was
made for: walkway pixels in shade vs in sun (shade = lightness below 0.6 x the frame's median walkway
lightness), how many of each are found as walkway (recall), and how much non-walkway is called
walkway (false walkway rate). Writes OUT/report.txt, OUT/report.json and OUT/frames/*.jpg
(image | truth | old | CNN; everything the truth calls "other" is blurred: people stay unreadable).
--labels pre scores against the pre-labels: only a pipeline test (the old model scores 100 %).
"""
import argparse, json, os, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from infer_np import NpSeg

DATA = os.path.abspath(os.path.join(HERE, "../../../data/seg_dataset"))
W, H = 320, 180
COL = np.array([[60, 60, 200], [200, 120, 40], [0, 170, 255]], np.uint8)   # BGR: other red, walkway blue, line orange


def scores(pred, gt, shade):
    walk_p, walk_g = pred >= 1, gt >= 1
    line_p, line_g = pred == 2, gt == 2
    s = dict(
        inter_walk=int((walk_p & walk_g).sum()), union_walk=int((walk_p | walk_g).sum()),
        inter_line=int((line_p & line_g).sum()), union_line=int((line_p | line_g).sum()),
        correct=int((pred == gt).sum()), n=int(gt.size),
        shade_n=int((walk_g & shade).sum()), shade_hit=int((walk_g & shade & walk_p).sum()),
        sun_n=int((walk_g & ~shade).sum()), sun_hit=int((walk_g & ~shade & walk_p).sum()),
        other_n=int((~walk_g).sum()), other_as_walk=int((~walk_g & walk_p).sum()),
    )
    return s


def summary(tot):
    r = lambda a, b: 100.0 * a / b if b else float("nan")
    return dict(iou_walkway=r(tot["inter_walk"], tot["union_walk"]), iou_line=r(tot["inter_line"], tot["union_line"]),
                pixel_acc=r(tot["correct"], tot["n"]), walk_recall_shade=r(tot["shade_hit"], tot["shade_n"]),
                walk_recall_sun=r(tot["sun_hit"], tot["sun_n"]), false_walkway=r(tot["other_as_walk"], tot["other_n"]))


def colour(cls, img):
    return cv2.addWeighted(img, 0.45, COL[cls], 0.55, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default=os.path.join(HERE, "../../runs/seg_eval"))
    ap.add_argument("--labels", default="corrected", choices=["corrected", "pre"])
    a = ap.parse_args()
    idx = [e for e in json.load(open(os.path.join(DATA, "index.json"))) if e["split"] == "test"]
    nets = [(os.path.basename(os.path.dirname(os.path.abspath(m))) or m, NpSeg(m)) for m in a.models]
    names = ["old (colour rules)"] + [n for n, _ in nets]
    tot = {k: None for k in names}
    per_frame = []
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    used = 0
    for e in idx:
        gl = os.path.join(DATA, "labels" if a.labels == "corrected" else "prelabels", e["stem"] + ".png")
        if not os.path.exists(gl):
            continue
        used += 1
        img = cv2.resize(cv2.imread(os.path.join(DATA, "images", e["stem"] + ".png")), (W, H), interpolation=cv2.INTER_AREA)
        gt = cv2.resize(cv2.imread(gl, cv2.IMREAD_UNCHANGED), (W, H), interpolation=cv2.INTER_NEAREST)
        old = cv2.resize(cv2.imread(os.path.join(DATA, "prelabels", e["stem"] + ".png"), cv2.IMREAD_UNCHANGED), (W, H),
                         interpolation=cv2.INTER_NEAREST)
        L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        wl = L[gt >= 1]
        shade = L < 0.6 * (np.median(wl) if wl.size else 255)
        preds = [old] + [n.classes(img) for _, n in nets]
        row = dict(stem=e["stem"], shade_px=int((shade & (gt >= 1)).sum()))
        for name, p in zip(names, preds):
            s = scores(p, gt, shade)
            tot[name] = s if tot[name] is None else {k: tot[name][k] + s[k] for k in s}
            row[name] = summary(s)
        per_frame.append(row)
        # picture: blur what the truth calls "other" (people, buildings), then image | truth | old | CNN...
        blur = cv2.GaussianBlur(img, (0, 0), 6)
        safe = np.where((gt == 0)[..., None], blur, img)
        tiles = [safe, colour(gt, safe)] + [colour(p, safe) for p in preds]
        for t, lab in zip(tiles, ["image", "truth"] + names):
            cv2.putText(t, lab[:28], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, "frames", e["stem"] + ".jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not used:
        sys.exit(f"no {a.labels} labels for test frames yet: correct them in the labelling tool first")
    res = {k: summary(v) for k, v in tot.items()}
    lines = [f"test frames scored: {used} of {len(idx)} ({a.labels} labels){'  -- PIPELINE TEST ONLY' if a.labels == 'pre' else ''}",
             f"{'model':28s} {'IoU walk':>9s} {'IoU line':>9s} {'pix acc':>8s} {'shade rec':>10s} {'sun rec':>8s} {'false walk':>11s}"]
    for k, v in res.items():
        lines.append(f"{k[:28]:28s} {v['iou_walkway']:9.1f} {v['iou_line']:9.1f} {v['pixel_acc']:8.1f} {v['walk_recall_shade']:10.1f} "
                     f"{v['walk_recall_sun']:8.1f} {v['false_walkway']:11.1f}")
    lines.append("percent; shade rec / sun rec = walkway pixels in shade / sun found as walkway; false walk = non-walkway called walkway")
    open(os.path.join(a.out, "report.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(dict(summary=res, frames=per_frame, labels=a.labels), open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
