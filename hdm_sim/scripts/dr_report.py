#!/usr/bin/env python3
"""Summarize domain-randomized runs (site_dr) for one or more robots.

    dr_report.py OUT_PREFIX name=DIR [name=DIR ...]

Writes OUT_PREFIX.md (tables) and OUT_PREFIX.png (success with 95% CI, factor
sensitivity, where failures happened on the map).
"""
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_site_run import base  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans Thai", "Loma", "DejaVu Sans"]

FACTORS = [
    ("curb_h", "ความสูงขอบทาง (m)"), ("pillar_drop", "สัดส่วนเสาที่หายไป"), ("n_walkers_in_cart_lanes", "คนในเลนรถ (คน)"),
    ("lidar_noise", "LiDAR noise (m)"), ("dropout", "LiDAR dropout"), ("pitch_deg", "LiDAR เอียง pitch (°)"),
    ("odo_yaw_scale", "odometry yaw scale error"), ("latency", "latency คำสั่ง (s)"), ("lag_tau", "มอเตอร์ตอบสนองช้า τ (s)"),
]
REASONS = {"ok": "สำเร็จ", "hit_person": "ชนคน", "hit_static": "ชนขอบทาง/เสา/อาคาร", "off_route": "หลุดเส้นทาง/เลี้ยวผิด",
           "stuck": "หยุดค้าง (ไม่ถึงปลายทาง)", "timeout": "หมดเวลา"}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def load(d):
    rows = list(csv.DictReader(open(os.path.join(d, "runs.csv"))))
    for r in rows:
        for k, v in r.items():
            if k != "reason":
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def main(prefix, specs):
    sets = [(s.split("=", 1)[0], s.split("=", 1)[1]) for s in specs]
    data = {n: load(d) for n, d in sets}
    md = ["## ผล domain randomization", "",
          "| หุ่น | จำนวนรอบ | สำเร็จ | 95% CI | ชนคน | ชนขอบ/เสา | หลุดเส้นทาง | หยุดค้าง | ช่องว่างกับคน p5 (m) | ช่องว่างกับขอบ p5 (m) | ห่างเลน median (m) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, rows in data.items():
        k = sum(r["ok"] == 1 for r in rows)
        p, lo, hi = wilson(k, len(rows))
        cnt = lambda reason: sum(r["reason"] == reason for r in rows)  # noqa: E731
        cp = np.percentile([r["clear_person"] for r in rows if math.isfinite(r["clear_person"])] or [np.nan], 5)
        cs = np.percentile([r["clear_static"] for r in rows], 5)
        lm = np.median([r["lane_med"] for r in rows])
        md.append(f"| {n} | {len(rows)} | {k} ({100 * p:.0f}%) | {100 * lo:.0f}–{100 * hi:.0f}% | {cnt('hit_person')} | {cnt('hit_static')} | "
                  f"{cnt('off_route')} | {cnt('stuck') + cnt('timeout')} | {cp:.2f} | {cs:.2f} | {lm:.2f} |")
    md += ["", "### รอบที่ล้มเหลว", ""]
    for n, rows in data.items():
        for r in rows:
            if r["ok"] != 1:
                md.append(f"- {n} run {int(r['run'])}: **{REASONS.get(r['reason'], r['reason'])}** ที่ step {int(r['step'])}, t={r['time']:.0f} s "
                          f"(curb {r['curb_h']:.2f} m, คนในเลนรถ {int(r['n_walkers_in_cart_lanes'])}, dropout {r['dropout']:.2f}, "
                          f"pitch {r['pitch_deg']:+.1f}°, yaw-scale {r['odo_yaw_scale']:+.3f}, latency {r['latency']:.2f} s)")
    open(prefix + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    fig = plt.figure(figsize=(19, 15), dpi=100)
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.6], hspace=0.45, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0:2])
    names = list(data)
    for i, n in enumerate(names):
        rows = data[n]
        p, lo, hi = wilson(sum(r["ok"] == 1 for r in rows), len(rows))
        ax.bar(i, 100 * p, color="#2b7848", alpha=0.85)
        ax.errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="black", capsize=6)
        ax.text(i, 3, f"n={len(rows)}", ha="center", color="white", fontsize=9)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 105)
    ax.set_ylabel("สำเร็จ (%) ± 95% CI")
    ax.set_title("อัตราสำเร็จทั้งเส้นทาง")
    allrows = [r for rows in data.values() for r in rows]
    for j, (key, label) in enumerate(FACTORS):
        a = fig.add_subplot(gs[(j + 2) // 6, (j + 2) % 6])
        x = np.array([r[key] for r in allrows])
        ok = np.array([r["ok"] for r in allrows])
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 5)))
        if len(edges) < 2:
            continue
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum():
                p, lo, hi = wilson(ok[m].sum(), m.sum())
                xc = (edges[b] + edges[b + 1]) / 2
                a.errorbar(xc, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="o", color="#1d63a8", capsize=3)
        a.set_ylim(0, 105)
        a.set_title(label, fontsize=9)
        a.tick_params(labelsize=7)
    am = fig.add_subplot(gs[2, :])
    base(am, labels=True)
    colors = {"hit_person": "#d62728", "hit_static": "#ff7f0e", "off_route": "#9467bd", "stuck": "#8c564b", "timeout": "#7f7f7f"}
    for n, d in sets:
        for r in data[n]:
            if r["ok"] == 1:
                continue
            f = os.path.join(d, f"traj_{int(r['run']):04d}.csv")
            if not os.path.exists(f):
                continue
            t = list(csv.DictReader(open(f)))
            xs, ys = [float(q["x"]) for q in t], [float(q["y"]) for q in t]
            c = colors.get(r["reason"], "black")
            am.plot(xs, ys, color=c, lw=1.0, alpha=0.7, zorder=7)
            am.plot(xs[-1], ys[-1], "x", ms=10, mew=2.5, color=c, zorder=9)
            am.text(xs[-1] + 1, ys[-1] + 1, f"{n}#{int(r['run'])}", fontsize=7, zorder=9)
    for k, c in colors.items():
        am.plot([], [], color=c, lw=2, label=REASONS[k])
    am.legend(loc="lower left", fontsize=9)
    am.set_xlim(-38, 212)
    am.set_ylim(-80, 74)
    am.set_aspect("equal")
    am.set_title("จุดที่ล้มเหลว (✕ = ตำแหน่งสุดท้าย)")
    fig.suptitle("Domain randomization บนเส้นทาง รพ. (Rust ray-cast sim) — แต่ละรอบสุ่มโลก, LiDAR, odometry, มอเตอร์, คนเดิน", fontsize=14)
    fig.savefig(prefix + ".png", bbox_inches="tight")
    print("wrote", prefix + ".png", prefix + ".md")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
