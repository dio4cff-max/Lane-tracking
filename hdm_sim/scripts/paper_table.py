#!/usr/bin/env python3
"""Comparison of configurations run on the same randomized worlds (same seeds).

    paper_table.py OUT_PREFIX REF=DIR name=DIR [name=DIR ...]

The first configuration is the reference (the full method). Every other one is compared
with it run-by-run (same seed = same world, sensor, odometry and people), with McNemar's
exact test on the discordant pairs. Writes OUT_PREFIX.md, OUT_PREFIX.tex and OUT_PREFIX.png.
"""
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans Thai", "Loma", "DejaVu Sans"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(d):
    rows = {r["run"]: r for r in csv.DictReader(open(os.path.join(d, "runs.csv")))}
    return rows


def stats(rows):
    R = list(rows.values())
    n = len(R)
    k = sum(r["ok"] == "1" for r in R)
    lo, hi = wilson(k, n)
    ok = [r for r in R if r["ok"] == "1"]
    cp = [float(r["clear_person"]) for r in R if r["clear_person"] not in ("inf", "")]
    return dict(n=n, k=k, p=k / n, lo=lo, hi=hi,
                hit=sum(r["reason"] in ("hit_person", "hit_static") for r in R),
                stuck=sum(r["reason"] in ("stuck", "timeout") for r in R),
                off=sum(r["reason"] == "off_route" for r in R),
                lane=np.median([float(r["lane_med"]) for r in ok]) if ok else float("nan"),
                time=np.median([float(r["time"]) for r in ok]) if ok else float("nan"),
                cp5=np.percentile(cp, 5) if cp else float("nan"))


def mcnemar(ref, other):
    runs = sorted(set(ref) & set(other), key=int)
    b = sum(ref[r]["ok"] == "1" and other[r]["ok"] != "1" for r in runs)   # ref ok, other fails
    c = sum(ref[r]["ok"] != "1" and other[r]["ok"] == "1" for r in runs)
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def main(prefix, specs):
    cfg = [(s.split("=", 1)[0], s.split("=", 1)[1]) for s in specs]
    data = [(n, load(d)) for n, d in cfg]
    ref_name, ref = data[0]
    rows_md = ["| การตั้งค่า | สำเร็จ | 95% CI | ชน | หยุดค้าง | หลุดเส้นทาง | ห่างเลน median (m) | ใกล้คน p5 (m) | เวลา median (s) | เทียบกับ " + ref_name + " (McNemar) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
    rows_tex = []
    S = []
    for name, rows in data:
        s = stats(rows)
        S.append((name, s))
        if name == ref_name:
            cmp_ = "—"
            cmp_tex = "--"
        else:
            b, c, p = mcnemar(ref, rows)
            star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            cmp_ = f"{ref_name} ดีกว่า {b} รอบ, แย่กว่า {c} รอบ, p={p:.3f}{star}"
            cmp_tex = f"{b}/{c}, $p$={p:.3f}"
        rows_md.append(f"| {name} | {s['k']}/{s['n']} ({100 * s['p']:.0f}%) | {100 * s['lo']:.0f}–{100 * s['hi']:.0f}% | {s['hit']} | {s['stuck']} | {s['off']} | "
                       f"{s['lane']:.2f} | {s['cp5']:.2f} | {s['time']:.0f} | {cmp_} |")
        rows_tex.append(f"{name} & {s['k']}/{s['n']} ({100 * s['p']:.0f}\\%) & {100 * s['lo']:.0f}--{100 * s['hi']:.0f}\\% & {s['hit']} & {s['stuck']} & {s['off']} & "
                        f"{s['lane']:.2f} & {s['cp5']:.2f} & {cmp_tex} \\\\")
    md = "\n".join(rows_md)
    open(prefix + ".md", "w").write(md + "\n\n* p < 0.05, ** p < 0.01 (McNemar exact, จับคู่ตาม seed)\n")
    tex = ("\\begin{tabular}{lrrrrrrrr}\n\\hline\nConfiguration & Success & 95\\% CI & Coll. & Stuck & Off-route & Lane err. & Ped. clr. p5 & vs. full (b/c, $p$) \\\\\n\\hline\n"
           + "\n".join(rows_tex) + "\n\\hline\n\\end{tabular}\n")
    open(prefix + ".tex", "w").write(tex)
    print(md)

    fig, ax = plt.subplots(figsize=(10, 0.6 * len(S) + 1.5), dpi=120)
    names = [n for n, _ in S][::-1]
    ss = [s for _, s in S][::-1]
    y = np.arange(len(ss))
    cols = ["#2b7848" if n == ref_name else ("#8c8f94" if n.startswith("baseline") else "#d08a3a") for n in names]
    ax.barh(y, [100 * s["p"] for s in ss], color=cols)
    ax.errorbar([100 * s["p"] for s in ss], y, xerr=[[100 * (s["p"] - s["lo"]) for s in ss], [100 * (s["hi"] - s["p"]) for s in ss]],
                fmt="none", ecolor="black", capsize=4)
    for yi, s in zip(y, ss):
        ax.text(2, yi, f"{s['k']}/{s['n']}", va="center", color="white", fontsize=9, weight="bold")
    ax.set_yticks(y, names)
    ax.set_xlim(0, 100)
    ax.set_xlabel("สำเร็จทั้งเส้นทาง (%) ± 95% CI")
    ax.set_title("โลกสุ่มชุดเดียวกัน 60 รอบ · เขียว = วิธีเต็ม · ส้ม = ปิดทีละส่วน · เทา = baseline")
    fig.savefig(prefix + ".png", bbox_inches="tight")
    print("wrote", prefix + ".md", prefix + ".tex", prefix + ".png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
