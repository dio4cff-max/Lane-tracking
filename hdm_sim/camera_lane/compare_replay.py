#!/usr/bin/env python3
"""Does the ROS pipeline (replay_clips.sh) judge the clips like the offline run (monitor_clips.sh)?

    compare_replay.py REPLAY_DIR OFFLINE_DIR

Rows are aligned by a per-frame fingerprint (n_paint, n_edge: same image -> same CNN output)
with difflib, so a frame the ROS side dropped does not shift the rest; frames whose fingerprints
cannot be aligned are left out (count printed). Prints per clip: frames, same state %, same raw state %, offset difference.
"""
import csv, difflib, os, sys
import numpy as np

R, O = sys.argv[1], sys.argv[2]
tot = same = 0
for c in sorted(os.listdir(R)):
    p = os.path.join(R, c, "lane.csv")
    q = os.path.join(O, c + ".csv")
    if not (os.path.exists(p) and os.path.exists(q)):
        continue
    a, b = list(csv.DictReader(open(p))), list(csv.DictReader(open(q)))
    fa = [(r["n_paint"], r["n_edge"]) for r in a]
    fb = [(r["n_paint"], r["n_edge"]) for r in b]
    pairs = [(m.a + k, m.b + k) for m in difflib.SequenceMatcher(None, fa, fb, autojunk=False).get_matching_blocks()
             for k in range(m.size)]
    n = len(pairs)
    st = sum(a[i]["state"] == b[j]["state"] for i, j in pairs)
    raw = sum(a[i]["raw"] == b[j]["raw"] for i, j in pairs)
    d = [abs(float(a[i]["offset"]) - float(b[j]["offset"])) for i, j in pairs
         if a[i]["offset"] not in ("", "NaN", "nan") and b[j]["offset"] not in ("", "NaN", "nan")]
    d = [x for x in d if np.isfinite(x)]
    print(f"{c}: ROS {len(a)} rows, offline {len(b)}, aligned {n} | same state {100 * st / max(n, 1):.1f}% raw {100 * raw / max(n, 1):.1f}% "
          f"| |offset diff| median {np.median(d) * 100 if d else float('nan'):.1f} cm p95 {np.percentile(d, 95) * 100 if d else float('nan'):.1f} cm")
    tot += n
    same += st
print(f"all: same state {100 * same / max(tot, 1):.1f}% of {tot} frames")
