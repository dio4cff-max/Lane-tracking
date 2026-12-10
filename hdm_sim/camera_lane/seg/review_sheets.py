#!/usr/bin/env python3
"""Contact sheets of pre-labels for review: each tile = image with the pre-label blended on top
(walkway blue, yellow line yellow, other red) and the part above the floor blurred (people).
Output stays local (hdm_sim/runs/review_sheets/ by default).

    review_sheets.py [--pre prelabels_v2] [--clip IMG_0606] [--split train] [--todo] [--per 12] [--out DIR]
      --todo   only frames without a hand label yet
"""
import argparse, json, os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "../../../data/seg_dataset")
COL = np.array([[220, 40, 40], [40, 120, 255], [255, 220, 0]], np.float32)


def tile(stem, pre, w=480):
    img = Image.open(f"{D}/images/{stem}.png").convert("RGB")
    lab = np.array(Image.open(f"{pre}/{stem}.png"))
    # blur the top 40 % (above the floor) so people are not recognisable
    h = img.height
    top = img.crop((0, 0, img.width, int(0.4 * h))).filter(ImageFilter.GaussianBlur(8))
    img.paste(top, (0, 0))
    a = np.array(img, np.float32)
    a = 0.55 * a + 0.45 * COL[np.clip(lab, 0, 2)]
    t = Image.fromarray(a.astype(np.uint8)).resize((w, int(w * h / img.width)))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", default="prelabels_v2")
    ap.add_argument("--clip")
    ap.add_argument("--split")
    ap.add_argument("--todo", action="store_true")
    ap.add_argument("--per", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(HERE, "../../runs/review_sheets"))
    a = ap.parse_args()
    pre = a.pre if os.path.isabs(a.pre) else f"{D}/{a.pre}"
    idx = json.load(open(f"{D}/index.json"))
    sel = [e for e in idx
           if (not a.clip or e["clip"] == a.clip) and (not a.split or e["split"] == a.split)
           and (not a.todo or not os.path.exists(f"{D}/labels/{e['stem']}.png"))
           and os.path.exists(f"{pre}/{e['stem']}.png")]
    os.makedirs(a.out, exist_ok=True)
    cols = 3
    for k in range(0, len(sel), a.per):
        part = sel[k:k + a.per]
        tiles = [tile(e["stem"], pre) for e in part]
        tw, th = tiles[0].size
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, rows * (th + 18)), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (e, t) in enumerate(zip(part, tiles)):
            x, y = (i % cols) * tw, (i // cols) * (th + 18)
            sheet.paste(t, (x, y + 18))
            dr.text((x + 4, y + 3), f"{e['stem']}  {e['split']}", fill="black")
        p = f"{a.out}/sheet_{k // a.per:02d}.jpg"
        sheet.save(p, quality=85)
        print(p, len(part))


if __name__ == "__main__":
    main()
