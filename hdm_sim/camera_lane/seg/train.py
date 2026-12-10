#!/usr/bin/env python3
"""Train the walkway CNN (run with hdm_ws/.venv_cnn/bin/python).

    train.py [--labels corrected|pre|mixed] [--epochs 150] [--out runs/seg_cnn_1]
             [--ext data/external/sanpo [--ext-weight 0.5] [--ext-n 0]] [--init OTHER/model.pt]

corrected: only frames you fixed in the labelling tool; pre: the old model's labels (pipeline test);
mixed: your labels where they exist, else the old model's. Test frames (index.json split) are never
trained on. Heavy lighting augmentation: synthetic shadows (soft blobs, tree-like dapples), sun
patches, exposure / white balance / saturation; plus tilt, roll, shift and scale (camera mounting).
Writes OUT/model.pt, OUT/seg_model.bin (for Rust), OUT/train_log.txt.

--ext: extra frames from a public dataset (fetch_sanpo.py), labels 0 other / 1 walkway / 255 not
labelled. They have no painted-line class, so a walkway pixel there only says "walkway or line"
(loss -log(p1 + p2)) and never teaches that paint is not line; 255 is ignored. Their loss is
scaled by --ext-weight. --init starts from another model's weights (pre-train, then fine-tune).
"""
import argparse, json, math, os, time
import numpy as np, cv2, torch
import torch.nn.functional as F
from model import SegNet, export, to_input, IN_W, IN_H

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "../../../data/seg_dataset"))


def load_items(split, labels):
    idx = json.load(open(os.path.join(DATA, "index.json")))
    out = []
    for e in idx:
        if e["split"] != split:
            continue
        cor = os.path.join(DATA, "labels", e["stem"] + ".png")
        pre = os.path.join(DATA, "prelabels", e["stem"] + ".png")
        if labels == "corrected" and not os.path.exists(cor):
            continue
        lab = cor if (labels != "pre" and os.path.exists(cor)) else pre
        out.append((os.path.join(DATA, "images", e["stem"] + ".png"), lab))
    return out


# ---------------------------------------------------------------------------------------------- augmentation
def noise_mask(rng, h, w, cells):
    g = rng.random((cells[0], cells[1])).astype(np.float32)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)


def shadow_mask(rng, h, w):
    """Soft-edged blobs (building / roof shadow) or dapples (trees), values 0..1."""
    if rng.random() < 0.5:
        m = noise_mask(rng, h, w, (rng.integers(2, 5), rng.integers(2, 6)))
    else:
        m = 0.6 * noise_mask(rng, h, w, (rng.integers(6, 14), rng.integers(10, 24))) + 0.4 * noise_mask(rng, h, w, (3, 4))
    m = (m > np.quantile(m, rng.uniform(0.3, 0.75))).astype(np.float32)
    k = int(rng.integers(1, 6)) * 2 + 1
    return cv2.GaussianBlur(m, (k, k), 0)


def augment(img, lab, rng):
    h, w = lab.shape
    x = img.astype(np.float32) / 255.0
    # geometry: flip, roll, vertical shift (pitch), scale
    if rng.random() < 0.5:
        x, lab = x[:, ::-1], lab[:, ::-1]
    ang = rng.normal(0, 2.5)
    sc = rng.uniform(0.92, 1.15)
    ty = rng.uniform(-0.07, 0.07) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    M[1, 2] += ty
    x = cv2.warpAffine(np.ascontiguousarray(x), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lab = cv2.warpAffine(np.ascontiguousarray(lab), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    # light: shadows and sun patches (labels do not change: shade is still walkway)
    if rng.random() < 0.7:
        m = shadow_mask(rng, h, w)[..., None]
        f = rng.uniform(0.3, 0.7)
        tint = np.array([1.0 + rng.uniform(0, 0.15), 1.0, 1.0 - rng.uniform(0, 0.12)], np.float32)   # BGR: shade is bluish
        x = x * (1 - m) + x * f * tint * m
    if rng.random() < 0.3:
        m = shadow_mask(rng, h, w)[..., None]
        x = x * (1 + m * rng.uniform(0.2, 0.6))
    # exposure, contrast, gamma, white balance, saturation
    x = x * rng.uniform(0.6, 1.4)
    x = (x - 0.5) * rng.uniform(0.75, 1.25) + 0.5
    x = np.clip(x, 0, 1) ** rng.uniform(0.75, 1.35)
    x = x * rng.uniform(0.88, 1.12, 3).astype(np.float32)
    gray = x.mean(2, keepdims=True)
    x = gray + (x - gray) * rng.uniform(0.6, 1.3)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (3, 3), 0)
    x = x + rng.normal(0, rng.uniform(0, 0.02), x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8), lab


def load_ext(d, n):
    idx = json.load(open(os.path.join(d, "index.json")))
    if n:
        idx = idx[:n]
    return [(os.path.join(d, "images", e["stem"] + ".png"), os.path.join(d, "labels", e["stem"] + ".png")) for e in idx]


def seg_loss(lo, y, ext, wts, ext_weight):
    """Cross-entropy on our frames; partial-label loss on external frames (see --ext)."""
    lp = F.log_softmax(lo, 1)
    yc = y.clamp(max=2)
    ours = F.nll_loss(lp, yc, weight=wts, reduction="none")
    walk_or_line = torch.logsumexp(lp[:, 1:3], 1)
    other = lp[:, 0]
    ext_l = torch.where(y == 1, -walk_or_line, -other)
    e = ext[:, None, None]
    per = torch.where(e, ext_weight * ext_l, ours)
    valid = (y != 255).float()
    # our frames: the class weights' normaliser, as F.cross_entropy(weight=...) does
    den = torch.where(e, torch.ones_like(per), wts[yc]) * valid
    return (per * valid).sum() / den.sum().clamp(min=1.0)


class DS(torch.utils.data.Dataset):
    def __init__(self, items, train, ext=0):
        self.items, self.train = items, train
        self.ext = [k >= len(items) - ext for k in range(len(items))]
        self.cache = [(cv2.imread(i), cv2.imread(l, cv2.IMREAD_UNCHANGED)) for i, l in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        img, lab = self.cache[k]
        if self.train:
            rng = np.random.default_rng((k, int(time.time_ns() % 2**32), os.getpid()))
            img, lab = augment(img, lab, rng)
        small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
        y = cv2.resize(lab, (IN_W, IN_H), interpolation=cv2.INTER_NEAREST)
        return to_input(small)[0], torch.from_numpy(y.astype(np.int64)), self.ext[k]


def predict(net, img640):
    """640 x 360 BGR -> class map at 320 x 180 (the processing grid)."""
    small = cv2.resize(img640, (320, 180), interpolation=cv2.INTER_AREA)
    with torch.no_grad():
        lo = net(to_input(small))
        lo = F.interpolate(lo, size=(180, 320), mode="bilinear", align_corners=False)
    return lo[0].argmax(0).numpy().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="corrected", choices=["corrected", "pre", "mixed"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--repeat-corrected", type=int, default=1, help="use each hand-corrected frame this many times per epoch")
    ap.add_argument("--out", default=os.path.join(HERE, "../../runs/seg_cnn_1"))
    ap.add_argument("--ext", help="external dataset dir (fetch_sanpo.py output)")
    ap.add_argument("--ext-n", type=int, default=0, help="use at most this many external frames (0 = all)")
    ap.add_argument("--ext-weight", type=float, default=0.5)
    ap.add_argument("--init", help="start from these weights (model.pt)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    tr = load_items("train", a.labels)
    ncor = sum("/labels/" in l for _, l in tr)
    tr = tr + [it for it in tr if "/labels/" in it[1]] * (a.repeat_corrected - 1)
    ext = load_ext(a.ext, a.ext_n) if a.ext else []
    print(f"{len(tr) + len(ext)} training items ({a.labels} labels, {ncor} hand-corrected frames x{a.repeat_corrected}, "
          f"{len(ext)} external x{a.ext_weight})")
    tr = tr + ext
    dl = torch.utils.data.DataLoader(DS(tr, True, len(ext)), batch_size=a.batch, shuffle=True, num_workers=4, drop_last=False,
                                     persistent_workers=True)
    net = SegNet()
    if a.init:
        net.load_state_dict(torch.load(a.init))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    wts = torch.tensor([1.0, 1.0, 4.0])
    log = open(os.path.join(a.out, "train_log.txt"), "w")
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        tot = 0.0
        for x, y, ex in dl:
            lo = F.interpolate(net(x), size=(IN_H, IN_W), mode="bilinear", align_corners=False)
            loss = seg_loss(lo, y, ex, wts, a.ext_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
        line = f"epoch {ep + 1}/{a.epochs} loss {tot / len(tr):.4f} ({time.time() - t0:.0f} s)"
        log.write(line + "\n"); log.flush()
        if (ep + 1) % 10 == 0 or ep == 0:
            print(line, flush=True)
    net.eval()
    torch.save(net.state_dict(), os.path.join(a.out, "model.pt"))
    export(net, os.path.join(a.out, "seg_model.bin"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
