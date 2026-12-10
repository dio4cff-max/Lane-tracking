#!/usr/bin/env python3
"""Fetch a small subset of SANPO-Real (Google Research, CC BY 4.0,
https://google-research-datasets.github.io/sanpo_dataset/) for walkway pre-training.

Only the chest camera's left lens, only human-annotated frames, and only frames whose lower centre
(where a robot would drive) is mostly walkable ground. Each frame is shrunk to 640x360 at once
and the mask is mapped to our classes (0 other, 1 walkway, 255 = not labelled: SANPO has no
painted-line class, so its walkway pixels may also be line paint, see train.py --ext).

    fetch_sanpo.py [--sessions 80] [--per 8] [--seed 0] [--out data/external/sanpo]

Writes OUT/images/<session>_<frame>.png, OUT/labels/<same>.png, OUT/index.json. Public bucket
over plain HTTPS (no gcloud needed).
"""
import argparse, io, json, os, random, urllib.parse, urllib.request
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
API = "https://storage.googleapis.com/storage/v1/b/gresearch/o?"
GET = "https://storage.googleapis.com/gresearch/"
ROOT = "sanpo_dataset/v0/sanpo-real/"
# SANPO labelmap.json ids → ours
WALK = {3: "sidewalk", 5: "crosswalk", 6: "paved trail", 17: "other walkable surface"}
UNLAB = {0}
W, H = 640, 360


def get(path, timeout=60):
    with urllib.request.urlopen(GET + urllib.parse.quote(path), timeout=timeout) as r:
        return r.read()


def sessions():
    out, tok = [], None
    while True:
        q = {"prefix": ROOT, "delimiter": "/", "maxResults": 1000}
        if tok:
            q["pageToken"] = tok
        d = json.load(urllib.request.urlopen(API + urllib.parse.urlencode(q), timeout=30))
        out += [p for p in d.get("prefixes", []) if not p.endswith("splits/")]
        tok = d.get("nextPageToken")
        if not tok:
            return out


def to_ours(sem):
    lab = np.zeros(sem.shape, np.uint8)
    lab[np.isin(sem, list(WALK))] = 1
    lab[np.isin(sem, list(UNLAB))] = 255
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=80)
    ap.add_argument("--per", type=int, default=8, help="frames per session at most")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "../../../data/external/sanpo"))
    a = ap.parse_args()
    os.makedirs(f"{a.out}/images", exist_ok=True)
    os.makedirs(f"{a.out}/labels", exist_ok=True)
    idx_path = f"{a.out}/index.json"
    index = json.load(open(idx_path)) if os.path.exists(idx_path) else []
    done = {e["stem"] for e in index}
    ss = sessions()
    random.Random(a.seed).shuffle(ss)
    got_bytes, tried = 0, 0
    for s in ss:
        if tried >= a.sessions:
            break
        sid = s[len(ROOT):-1]
        cam = s + "camera_chest/left/"
        try:
            types = json.loads(get(cam + "frame_segmentation_annotation_type.json"))
            desc = json.loads(get(s + "description.json"))
        except Exception:
            continue   # no chest annotation in this session
        tried += 1
        meta = desc.get("session_video_metadata", {})
        human = sorted(int(k) for k, v in types.items() if v == "HUMAN_ANNOTATED")
        if not human:
            continue
        step = max(1, len(human) // a.per)
        n = 0
        for f in human[::step][: a.per]:
            stem = f"{sid}_{f:06d}"
            if stem in done:
                continue
            try:
                mb = get(cam + f"segmentation_masks/{f:06d}.png")
            except Exception:
                continue
            sem = np.array(Image.open(io.BytesIO(mb)))[..., 0]
            h, w = sem.shape
            box = sem[int(0.75 * h):, int(0.3 * w):int(0.7 * w)]   # where a robot would be driving
            if np.isin(box, list(WALK)).mean() < 0.6:
                continue
            try:
                fb = get(cam + f"video_frames/{f:06d}.png", timeout=120)
            except Exception:
                continue
            got_bytes += len(fb) + len(mb)
            img = Image.open(io.BytesIO(fb)).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
            lab = Image.fromarray(to_ours(sem)).resize((W, H), Image.Resampling.NEAREST)
            img.save(f"{a.out}/images/{stem}.png")
            lab.save(f"{a.out}/labels/{stem}.png")
            index.append({"stem": stem, "session": sid, "frame": f,
                          "weather": meta.get("weather_conditions"), "env": meta.get("environment_types")})
            done.add(stem)
            n += 1
        print(f"{tried:3d} {sid}: +{n} frames ({len(index)} total, {got_bytes / 1e9:.2f} GB fetched)", flush=True)
        json.dump(index, open(idx_path, "w"), indent=0)
    print(f"done: {len(index)} frames, {got_bytes / 1e9:.2f} GB fetched this run")


if __name__ == "__main__":
    main()
