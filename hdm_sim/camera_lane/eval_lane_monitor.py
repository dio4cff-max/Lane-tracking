#!/usr/bin/env python3
"""How well does the camera lane monitor judge the lane? (hybrid runs: run_sim.sh --sensor hybrid --yellow)

    eval_lane_monitor.py RUN_DIR [RUN_DIR ...]     (each needs lane.csv and world.json)

Ground truth from the Gazebo pose and the world's centre line: the kept lane is world.json
"kept" (offsets left of the centre line; without it: the yellow centre line .. the left edge;
`--hospital-lanes`: solid yellow .. yellow dashes). Per frame:
offset from the lane centre, free margins of the robot body to the yellow line / edge, and a true
state: out_of_lane when the body crosses the yellow line or the edge, wrong_lane when the robot's
centre is right of the yellow line (oncoming half) and the body is clear of it, near_boundary
below the warning margin, else in_lane. Only straight parts (more than 6 m from a bend) are scored:
the monitor fits straight lines; scoring stops at the goal. Prints availability, offset error, the state confusion matrix,
false alarms (monitor out/wrong while truly in lane) and detection of true out/wrong frames;
writes RUN_DIR/lane_monitor.png.
"""
import csv, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_centre_side import centre  # noqa: E402

STATES = ["in_lane", "near_boundary", "out_of_lane", "wrong_lane", "no_lane"]


def truth(off, kept, hw, warn):
    """True state from the offset left of the walkway centre line (m); `kept` = (right, left)
    boundary of the robot's lane, same frame (world.json "kept"; old runs: yellow line .. edge)."""
    lo, hi = kept
    ml, mr = hi - off - hw, off - lo - hw
    if off + hw < lo or off - hw > hi:
        return "wrong_lane", ml, mr
    m = min(ml, mr)
    if m < 0:
        return "out_of_lane", ml, mr
    return ("near_boundary" if m < warn else "in_lane"), ml, mr


def evaluate(run, quiet=False, plot=True):
    """Score one run; prints unless `quiet`; returns the key numbers (summarize_batch.py)."""
    say = (lambda *a, **k: None) if quiet else print
    w = json.load(open(f"{run}/world.json"))
    walk_w = float(w.get("walk_w", 5.0))
    kept = tuple(w.get("kept", [0.0, walk_w / 2]))
    mid = 0.5 * (kept[0] + kept[1])
    cfg = {}
    if os.path.exists(f"{run}/lane_monitor.yaml"):
        import yaml
        cfg = yaml.safe_load(open(f"{run}/lane_monitor.yaml")) or {}
    hw, warn = float(cfg.get("half_width", 0.3)), float(cfg.get("warn_margin", 0.15))
    rows = [r for r in csv.DictReader(open(f"{run}/lane.csv")) if r["gx"] not in ("", "NaN", "nan")]
    s, P, T, bend = centre(w)
    i0, rec = 0, []
    for r in rows:
        x, y = float(r["gx"]), float(r["gy"])
        lo, hi = max(0, i0 - 50), min(len(P), i0 + 300)
        j = lo + int(np.argmin(np.hypot(P[lo:hi, 0] - x, P[lo:hi, 1] - y)))
        i0 = j
        off = T[j, 0] * (y - P[j, 1]) - T[j, 1] * (x - P[j, 0])
        st, ml, mr = truth(off, kept, hw, warn)
        rec.append(dict(t=float(r["t"]), s=s[j], straight=not bend[j], off=off, true=st, gml=ml, gmr=mr,
                        mon=r["state"], offset=float(r["offset"]), ml=float(r["margin_l"]), mr=float(r["margin_r"])))
    name = run.rstrip("/").split("/")[-1]
    st_out = dict(name=name)
    # stop scoring once at the goal (the robot then stands facing the walkway's end)
    goal = w["goal"]
    at = [k for k, r in enumerate(rows) if np.hypot(float(r["gx"]) - goal[0], float(r["gy"]) - goal[1]) < 3.0]
    if at:
        rec = rec[:at[0]]
    R = [q for q in rec if q["straight"]]
    if not R:
        say(f"{name}: no straight-part frames")
        return st_out
    have = [q for q in R if q["mon"] != "no_lane"]
    st_out.update(covered=max(q["s"] for q in rec), reached=bool(at), frames=len(R),
                  out_pct=100 * sum(q["true"] in ("out_of_lane", "wrong_lane") for q in R) / len(R),
                  judged_pct=100 * len(have) / len(R))
    err = np.array([q["offset"] - (q["off"] - mid) for q in have if q["true"] != "wrong_lane" and np.isfinite(q["offset"])])
    say(f"{name}: {len(R)} frames on straight parts (route covered {max(q['s'] for q in rec):.0f} m), "
          f"lane judged in {100 * len(have) / len(R):.1f}%")
    st_out["err_p95"] = float(np.percentile(np.abs(err), 95)) if len(err) else float("nan")
    if len(err):
        say(f"  offset error vs truth: median {np.median(err):+.3f} m, |err| median {np.median(np.abs(err)):.3f}, p95 {np.percentile(np.abs(err), 95):.3f} m")
    say("  confusion (rows = truth, cols = monitor): " + " ".join(f"{c[:8]:>8s}" for c in STATES))
    for t in STATES[:4]:
        row = [sum(1 for q in R if q["true"] == t and q["mon"] == m) for m in STATES]
        if sum(row):
            say(f"    {t:>13s}: " + " ".join(f"{v:8d}" for v in row))
    bad = {"out_of_lane", "wrong_lane"}
    ok_in = [q for q in have if q["true"] in ("in_lane", "near_boundary")]
    fa = sum(1 for q in ok_in if q["mon"] in bad)
    st_out["false_pct"] = 100 * fa / len(ok_in) if ok_in else float("nan")
    say(f"  false alarms (monitor out/wrong while truly in lane): {fa}/{len(ok_in)}"
          + (f" = {100 * fa / len(ok_in):.1f}%" if ok_in else ""))
    pos = [q for q in R if q["true"] in bad]
    if pos:
        hit = sum(1 for q in pos if q["mon"] in bad)
        st_out["flag_pct"] = 100 * hit / len(pos)
        exact = sum(1 for q in pos if q["mon"] == q["true"])
        say(f"  true out/wrong frames flagged: {hit}/{len(pos)} = {100 * hit / len(pos):.1f}% (same state {100 * exact / len(pos):.1f}%)")
    # episodes: runs of truly out/wrong frames (straight parts), >= 0.5 s; caught if the monitor
    # alarms inside the episode or within 1 s after it; delay = first alarm - episode start
    BAD, eps, cur = ("out_of_lane", "wrong_lane"), [], None
    for q in rec:
        if q["straight"] and q["true"] in BAD:
            cur = cur or [q["t"], q["t"]]
            cur[1] = q["t"]
        elif cur:
            eps.append(cur); cur = None
    if cur:
        eps.append(cur)
    eps = [e for e in eps if e[1] - e[0] >= 0.5]
    if eps:
        delays = []
        for a, b in eps:
            al = [q["t"] for q in rec if a <= q["t"] <= b + 1.0 and q["mon"] in BAD]
            if al:
                delays.append(al[0] - a)
        st_out.update(episodes=len(eps), caught=len(delays), delay_max=max(delays) if delays else float("nan"))
        dtxt = f", delay median {np.median(delays):.2f} s, max {max(delays):.2f} s" if delays else ""
        say(f"  true episodes >= 0.5 s caught: {len(delays)}/{len(eps)}{dtxt}")
    if not plot:
        return st_out
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    tt = np.array([q["t"] for q in rec])
    ax[0].plot(tt, [q["off"] - mid for q in rec], "k-", lw=1, label="truth")
    ax[0].plot(tt, [q["offset"] for q in rec], ".", ms=2, label="monitor")
    ax[0].set_ylabel("offset from lane centre (m)")
    ax[0].legend(loc="upper right")
    col = {"in_lane": 0, "near_boundary": 1, "out_of_lane": 2, "wrong_lane": 3, "no_lane": 4}
    ax[1].plot(tt, [col[q["true"]] - 0.08 for q in rec], "k|", ms=4, label="truth")
    ax[1].plot(tt, [col.get(q["mon"], 4) + 0.08 for q in rec], "|", ms=4, label="monitor")
    ax[1].set_yticks(range(5), STATES)
    ax[1].set_xlabel("time (s)")
    for a in ax:
        for q0, q1 in zip(rec[:-1], rec[1:]):
            if not q0["straight"]:
                a.axvspan(q0["t"], q1["t"], color="0.92", lw=0)
    ax[1].legend(loc="upper right")
    fig.suptitle(f"{name}: camera lane monitor vs ground truth (grey = bends, not scored)")
    fig.tight_layout()
    fig.savefig(f"{run}/lane_monitor.png", dpi=110)
    return st_out


def main():
    for run in sys.argv[1:]:
        evaluate(run)


if __name__ == "__main__":
    main()
