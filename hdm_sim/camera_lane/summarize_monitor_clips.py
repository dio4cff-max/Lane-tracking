#!/usr/bin/env python3
"""Summary of monitor_clips.sh output: state shares, margins, alarm episodes (out_of_lane / wrong_lane
held >= 1 s). The cart was pushed inside its lane on every clip (user, 2026-12-07), so alarms are
false unless the video shows otherwise.

    summarize_monitor_clips.py DIR [DIR2]     (DIR2: compare)
"""
import csv, os, sys
from collections import Counter
import numpy as np

STATES = ["in_lane", "near_boundary", "out_of_lane", "wrong_lane", "no_lane"]


def load(d, c):
    p = os.path.join(d, c + ".csv")
    return list(csv.DictReader(open(p))) if os.path.exists(p) else None


def episodes(r, bad=("out_of_lane", "wrong_lane"), min_s=1.0):
    ep, cur = [], None
    for x in r:
        t, b = float(x["t"]), x["state"] in bad
        if b and cur is None:
            cur = [t, t, x["state"]]
        elif b:
            cur[1] = t
        elif cur is not None:
            ep.append(cur); cur = None
    if cur:
        ep.append(cur)
    return [e for e in ep if e[1] - e[0] >= min_s]


def summary(d):
    out = {}
    for c in ("IMG_0596", "IMG_0602", "IMG_0606", "IMG_0607"):
        r = load(d, c)
        if not r:
            continue
        n = len(r)
        cnt = Counter(x["state"] for x in r)
        judged = [x for x in r if x["state"] != "no_lane"]
        off = np.array([abs(float(x["offset"])) for x in judged if x["offset"] not in ("NaN", "nan")])
        wid = np.array([float(x["width"]) for x in judged if x["width"] not in ("NaN", "nan")])
        kinds = Counter(f'{x["left"]}|{x["right"]}' for x in judged)
        alarm = 100 * (cnt["out_of_lane"] + cnt["wrong_lane"]) / n
        out[c] = dict(n=n, share={s: 100 * cnt[s] / n for s in STATES}, alarm=alarm,
                      off=np.median(off) if len(off) else np.nan, wid=np.median(wid) if len(wid) else np.nan,
                      wid_p=(np.percentile(wid, 5), np.percentile(wid, 95)) if len(wid) else (np.nan, np.nan),
                      kinds=kinds.most_common(4), ep=episodes(r), ms=np.median([float(x["ms"]) for x in r]))
    return out


# episodes the triage (2026-12-08, two independent looks at rendered frames) judged real: the
# cart's camera was over / straddling a real painted line
TRUE_EPISODES = {"IMG_0596": [(75.0, 82.0), (88.0, 94.0), (122.0, 132.0)], "IMG_0602": [(0.0, 5.0)]}


def false_alarm(d):
    n = fa = 0
    for c in ("IMG_0596", "IMG_0602", "IMG_0606", "IMG_0607"):
        r = load(d, c)
        if not r:
            continue
        for x in r:
            t = float(x["t"])
            if any(a <= t <= b for a, b in TRUE_EPISODES.get(c, [])):
                continue
            n += 1
            fa += x["state"] in ("out_of_lane", "wrong_lane")
    return fa, n


def show(name, s):
    print(f"== {name}")
    tot_n = sum(v["n"] for v in s.values())
    tot_alarm = sum(v["alarm"] * v["n"] for v in s.values()) / max(tot_n, 1)
    for c, v in s.items():
        sh = " ".join(f"{k[:6]} {v['share'][k]:4.1f}" for k in STATES)
        print(f"{c}: {v['n']} fr | {sh} | alarm {v['alarm']:.1f}% | |off| med {100 * v['off']:.0f} cm | width med {v['wid']:.2f} "
              f"(p5-95 {v['wid_p'][0]:.2f}-{v['wid_p'][1]:.2f}) | {v['ms']:.0f} ms")
        print(f"    bounds {v['kinds']}")
        print(f"    alarm episodes >= 1 s: {len(v['ep'])}: " + ", ".join(f"{a:.1f}-{b:.1f}s {s[:3]}" for a, b, s in v["ep"][:12]))
    fa, n = false_alarm(name)
    print(f"   all clips: alarm {tot_alarm:.2f}% of {tot_n} frames; FALSE alarms (outside the true episodes) {fa}/{n} = {100 * fa / max(n, 1):.2f}%")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        show(d, summary(d))
