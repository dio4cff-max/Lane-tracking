#!/usr/bin/env python3
"""Statistics over repeated Gazebo runs (batch_runs.sh): one line per run, then mean ± SD and a
95 % confidence interval (Student t) per metric, for each batch directory given.

    summarize_batch.py runs/batch/NAME [runs/batch/OTHER ...] [--md OUT.md] [--tex OUT.tex]

--tex writes LaTeX table rows (one column per batch, mean ± SD) for the paper.

Metrics (camera_lane/eval_lane_monitor.py, straight parts, until the goal):
  reached   robot got to the goal (share of runs)
  covered   route metres driven
  out%      frames the robot was truly out of / in the wrong lane
  false%    monitor alarms while the robot was truly in its lane
  flag%     truly out/wrong frames the monitor flagged
  caught    true off-lane episodes >= 0.5 s flagged (summed over runs)
  delay     longest alarm delay in a run (s)
  err95     95th percentile of the lane offset error (cm)
  ebrake    emergency stops (tau = 0) in run.csv
"""
import csv
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_lane"))
from eval_lane_monitor import evaluate  # noqa: E402


def ebrakes(run):
    """Emergency stops: rows going from no-brake to brake with tau = 0."""
    n, prev = 0, False
    p = os.path.join(run, "run.csv")
    if not os.path.exists(p):
        return float("nan")
    for r in csv.DictReader(open(p)):
        e = r["braking"] == "1" and r["tau"] not in ("",) and float(r["tau"]) == 0.0
        n += e and not prev
        prev = e
    return n


def ci(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.2f} (n=1)"
    m, sd = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * sd / math.sqrt(len(v))
    # all metrics are >= 0: the interval is cut at 0
    return f"{m:.2f} ± {sd:.2f} (95% CI {max(0.0, m - h):.2f}–{m + h:.2f}, n={len(v)})"


def wilson(k, n):
    """Share k/n with its 95 % Wilson interval (fine for 0/n and n/n)."""
    if n == 0:
        return "—"
    z = 1.959964
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {p:.2f} (95% CI {max(0.0, c - h):.2f}–{min(1.0, c + h):.2f})"


def batch(d):
    runs = sorted((x for x in os.listdir(d) if x.startswith("seed_") and os.path.isdir(os.path.join(d, x))),
                  key=lambda x: int(x.split("_")[1]))
    rows = []
    for r in runs:
        p = os.path.join(d, r)
        if not os.path.exists(os.path.join(p, "lane.csv")):
            continue
        try:
            s = evaluate(p, quiet=True, plot=False)
        except Exception as e:  # a run that died early
            print(f"  {r}: cannot score ({e})")
            continue
        s["ebrake"] = ebrakes(p)
        rows.append(s)
    return rows


def main():
    args = sys.argv[1:]
    md = tex = None
    if "--md" in args:
        i = args.index("--md")
        md = args[i + 1]
        del args[i:i + 2]
    if "--tex" in args:
        i = args.index("--tex")
        tex = args[i + 1]
        del args[i:i + 2]
    raw = []
    out = []
    for d in args:
        rows = batch(d)
        name = os.path.basename(d.rstrip("/"))
        print(f"== {name}: {len(rows)} runs")
        for s in rows:
            print(f"  {s['name']:>8s}: {'goal' if s.get('reached') else 'STOP':4s} {s.get('covered', float('nan')):5.0f} m"
                  f" | out {s.get('out_pct', float('nan')):5.1f}% | false {s.get('false_pct', float('nan')):4.1f}%"
                  f" | flag {s.get('flag_pct', float('nan')):5.1f}% | caught {s.get('caught', 0)}/{s.get('episodes', 0)}"
                  f" | err95 {100 * s.get('err_p95', float('nan')):4.1f} cm | ebrake {s['ebrake']}")
        if not rows:
            continue
        g = lambda k: [s.get(k, float("nan")) for s in rows]
        summ = {
            "reached goal": wilson(sum(1 for s in rows if s.get("reached")), len(rows)),
            "covered (m)": ci(g("covered")),
            "out of lane (%)": ci(g("out_pct")),
            "false alarm (%)": ci(g("false_pct")),
            "flagged (%)": ci(g("flag_pct")),
            "episodes caught": f"{sum(s.get('caught', 0) for s in rows)}/{sum(s.get('episodes', 0) for s in rows)}",
            "max delay (s)": ci(g("delay_max")),
            "offset err p95 (cm)": ci([100 * x for x in g("err_p95")]),
            "emergency stops": ci(g("ebrake")),
        }
        for k, v in summ.items():
            print(f"    {k:>20s}: {v}")
        out.append((name, len(rows), summ))
        raw.append((name, rows))
    if md and out:
        keys = list(out[0][2])
        with open(md, "w") as f:
            f.write("| metric | " + " | ".join(f"{n} (n={k})" for n, k, _ in out) + " |\n")
            f.write("|---|" + "---|" * len(out) + "\n")
            for k in keys:
                f.write(f"| {k} | " + " | ".join(s[k] for _, _, s in out) + " |\n")
        print(f"wrote {md}")
    if tex and raw:
        def msd(rows, k, f=1.0, d=1):
            v = np.array([f * s.get(k, float("nan")) for s in rows], float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                return "--"
            return f"{v.mean():.{d}f}" if len(v) == 1 else f"{v.mean():.{d}f}$\\pm${v.std(ddof=1):.{d}f}"
        lines = [
            ("Reached goal", lambda r: f"{sum(1 for s in r if s.get('reached'))}/{len(r)}"),
            ("Truly out of lane (\\%)", lambda r: msd(r, "out_pct")),
            ("False alarms (\\%)", lambda r: msd(r, "false_pct", d=2)),
            ("Out-of-lane frames flagged (\\%)", lambda r: msd(r, "flag_pct")),
            ("Episodes caught", lambda r: f"{sum(s.get('caught', 0) for s in r)}/{sum(s.get('episodes', 0) for s in r)}"),
            ("Longest alarm delay (s)", lambda r: msd(r, "delay_max", d=2)),
            ("Offset error p95 (cm)", lambda r: msd(r, "err_p95", f=100.0)),
        ]
        with open(tex, "w") as f:
            f.write("% generated by hdm_sim/summarize_batch.py --tex; columns: " + ", ".join(n for n, _ in raw) + "\n")
            for lab, fn in lines:
                f.write(lab + " & " + " & ".join(fn(r) for _, r in raw) + " \\\\\n")
        print(f"wrote {tex}")


if __name__ == "__main__":
    main()
