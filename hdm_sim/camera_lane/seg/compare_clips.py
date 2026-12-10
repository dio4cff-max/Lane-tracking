#!/usr/bin/env python3
"""Compare lane output of several runs of process_video.py on the same clips (no ground truth needed).

    compare_clips.py RUN_DIR [RUN_DIR ...]     (each holds <clip>/lane.csv)

The cart was pushed by hand in the lane, so the true lane offset changes slowly. Per run and clip:
lane found (%), jumps (> 30 cm change of the offset between consecutive valid frames 0.1 s apart),
and wobble (median absolute deviation of the offset from its 1 s running median, cm). Lower jumps and
wobble with the same or higher lane-found share = steadier lane estimate. Not an accuracy measure.
"""
import csv, os, sys
import numpy as np


def stats(path):
    rows = list(csv.DictReader(open(path)))
    v = np.array([r["valid"] == "1" for r in rows])
    off = np.array([float(r["offset_m"]) if r["valid"] == "1" and r["offset_m"] else np.nan for r in rows])
    d = np.abs(np.diff(off))
    jumps = int(np.nansum(d > 0.30))
    med = np.array([np.nanmedian(off[max(0, i - 5):i + 6]) if v[i] else np.nan for i in range(len(off))])
    wob = 100 * np.nanmedian(np.abs(off - med))
    return dict(n=len(rows), found=100 * v.mean(), jumps=jumps, jumps_per_min=jumps / (len(rows) / 600), wobble_cm=wob)


def main():
    runs = sys.argv[1:]
    clips = sorted({c for r in runs for c in os.listdir(r) if os.path.exists(os.path.join(r, c, "lane.csv"))})
    print(f"{'clip':10s} {'run':28s} {'found %':>8s} {'jumps':>6s} {'jumps/min':>10s} {'wobble cm':>10s}")
    for c in clips:
        for r in runs:
            f = os.path.join(r, c, "lane.csv")
            if os.path.exists(f):
                s = stats(f)
                print(f"{c:10s} {os.path.basename(os.path.normpath(r))[:28]:28s} {s['found']:8.1f} {s['jumps']:6d} {s['jumps_per_min']:10.2f} {s['wobble_cm']:10.1f}")


if __name__ == "__main__":
    main()
