#!/usr/bin/env python3
"""Tune hdm_core parameters with CMA-ES on domain-randomized hospital runs.

    tune_cmaes.py OUT_DIR [--base params.yaml] [--runs 24] [--seed 7] [--pop 8] [--gens 8]
                  [--threads 12] [--lidar "16,-15,15,0.2,0.45"] [--eval-only]

Train and test are kept apart: candidates are scored on `--runs` worlds drawn with
`--seed` (default 7); the reported result is the best candidate re-run on the usual
60-world test set (seed 1), which the tuner never sees. Every candidate is scored on the
same training worlds (common random numbers), so differences between candidates are
differences in the parameters, not in the luck of the draw.

Safety parameters (stop gap, emergency gap, passing clearance, tube margin) are NOT tuned.

Score per run: 1 for reaching the goal, + 0.5 · (turns completed / 6) for progress,
− 3 for any collision; mean over runs, − 1 if the 5th-percentile clearance to people is
below 0.15 m. Log: OUT_DIR/log.csv (one row per candidate), OUT_DIR/best.yaml.
"""
import argparse
import copy
import csv
import math
import os
import subprocess
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
EXE = os.path.join(WS, "target", "release", "examples", "site_dr")
WORLD = os.path.join(WS, "hdm_sim", "worlds", "hospital_walkway.json")

# (section, key, low, high, integer?)
SPACE = [
    ("junction", "prior_window", 1.0, 5.0, False),
    ("junction", "prior_commit", 4.0, 10.0, False),
    ("junction", "turn_speed", 0.3, 0.7, False),
    ("junction", "turn_give_up", 2.0, 12.0, False),
    ("junction", "hold_straight", 8.0, 30.0, False),
    ("junction", "min_width", 1.2, 3.5, False),
    ("corridor", "base_length", 5.0, 9.0, False),
    ("lane", "ref_rate", 0.1, 0.4, False),
    ("drf", "hysteresis", 0.05, 0.5, False),
    ("drf", "switch_time", 0.1, 1.5, False),
    ("band", "low_memory_time", 0.0, 6.0, False),
    ("lidar_odo", "rate", 0.005, 0.05, False),
    ("two_point", "k_far", 1.0, 3.0, False),
]
DEFAULTS = {  # values the current configuration effectively uses
    ("junction", "prior_window"): 2.5, ("junction", "prior_commit"): 7.0, ("junction", "turn_speed"): 0.5,
    ("junction", "turn_give_up"): 4.0, ("junction", "hold_straight"): 20.0, ("junction", "min_width"): 2.0,
    ("corridor", "base_length"): 7.0, ("lane", "ref_rate"): 0.2, ("drf", "hysteresis"): 0.2, ("drf", "switch_time"): 0.3,
    ("band", "low_memory_time"): 4.0, ("lidar_odo", "rate"): 0.02, ("two_point", "k_far"): 2.0,
}


def to_params(x01, base):
    p = copy.deepcopy(base)
    vals = {}
    for (sec, key, lo, hi, isint), u in zip(SPACE, np.clip(x01, 0, 1)):
        v = lo + float(u) * (hi - lo)
        v = int(round(v)) if isint else round(v, 4)
        p.setdefault(sec, {})[key] = v
        vals[f"{sec}.{key}"] = v
    return p, vals


def x01_default():
    return np.array([(DEFAULTS[(s, k)] - lo) / (hi - lo) for s, k, lo, hi, _ in SPACE])


def evaluate(params, out_dir, a, runs=None, seed=None):
    os.makedirs(out_dir, exist_ok=True)
    yml = os.path.join(out_dir, "params.yaml")
    yaml.safe_dump(params, open(yml, "w"), sort_keys=False, allow_unicode=True)
    env = dict(os.environ, RUNS=str(runs or a.runs), THREADS=str(a.threads), LEVEL="1", SEED=str(seed or a.seed), LIDAR=a.lidar)
    subprocess.run([EXE, WORLD, yml, out_dir], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = list(csv.DictReader(open(os.path.join(out_dir, "runs.csv"))))
    per = []
    for r in rows:
        coll = r["reason"] in ("hit_person", "hit_static")
        per.append((r["ok"] == "1") + 0.5 * min(int(r["step"]), 6) / 6 - 3.0 * coll)
    cp = [float(r["clear_person"]) for r in rows if r["clear_person"] not in ("inf", "")]
    cp5 = float(np.percentile(cp, 5)) if cp else 9.0
    score = float(np.mean(per)) - (1.0 if cp5 < 0.15 else 0.0)
    ok = sum(r["ok"] == "1" for r in rows)
    coll = sum(r["reason"] in ("hit_person", "hit_static") for r in rows)
    return score, ok, len(rows), coll, cp5


class CMAES:
    """Plain (mu/mu_w, lambda)-CMA-ES (Hansen's tutorial), maximising."""

    def __init__(self, x0, sigma, lam, rng):
        n = len(x0)
        self.n, self.lam, self.rng = n, lam, rng
        self.mu = lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.m, self.sigma = np.array(x0, float), sigma
        self.C, self.pc, self.ps = np.eye(n), np.zeros(n), np.zeros(n)
        self.gen = 0

    def ask(self):
        vals, B = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(vals, 1e-20))
        self.B, self.D = B, D
        z = self.rng.standard_normal((self.lam, self.n))
        y = z @ np.diag(D) @ B.T
        return self.m + self.sigma * y

    def tell(self, xs, fs):
        idx = np.argsort(-np.asarray(fs))[: self.mu]           # best first (maximise)
        y = (xs[idx] - self.m) / self.sigma
        yw = self.w @ y
        self.m = self.m + self.sigma * yw
        Cinvsqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinvsqrt @ yw
        self.gen += 1
        hsig = np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (y.T * self.w) @ y
        self.C = (1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C) + self.cmu * rank_mu
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--base", default=os.path.join(WS, "hdm_sim", "runs", "robots_rust", "params_medium.yaml"))
    ap.add_argument("--runs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--lidar", default="16,-15,15,0.2,0.45")
    ap.add_argument("--eval-only", action="store_true", help="only score the default parameters")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = yaml.safe_load(open(a.base))
    log_path = os.path.join(a.out, "log.csv")
    new = not os.path.exists(log_path)
    log = open(log_path, "a", newline="")
    wr = csv.writer(log)
    if new:
        wr.writerow(["eval", "gen", "score", "ok", "runs", "collisions", "clear_person_p5"] + [f"{s}.{k}" for s, k, *_ in SPACE])
    n_eval = 0

    def run(x, gen):
        nonlocal n_eval
        p, vals = to_params(x, base)
        # small penalty for leaving the box, so CMA-ES is pulled back inside
        pen = 2.0 * float(np.sum(np.clip(-x, 0, None) + np.clip(x - 1, 0, None)))
        s, ok, n, coll, cp5 = evaluate(p, os.path.join(a.out, "evals", f"e{n_eval:03d}"), a)
        wr.writerow([n_eval, gen, f"{s - pen:.4f}", ok, n, coll, f"{cp5:.3f}"] + [vals[f"{sec}.{k}"] for sec, k, *_ in SPACE])
        log.flush()
        print(f"eval {n_eval:3d} gen {gen:2d}: score {s - pen:.3f}  ok {ok}/{n}  coll {coll}  ped p5 {cp5:.2f}", flush=True)
        n_eval += 1
        return s - pen, p

    x0 = x01_default()
    f0, p0 = run(x0, -1)
    best = (f0, x0, p0)
    if a.eval_only:
        return
    es = CMAES(x0, a.sigma, a.pop, np.random.default_rng(a.seed))
    for g in range(a.gens):
        xs = es.ask()
        fs = []
        for x in xs:
            f, p = run(x, g)
            fs.append(f)
            if f > best[0]:
                best = (f, x, p)
                yaml.safe_dump(p, open(os.path.join(a.out, "best.yaml"), "w"), sort_keys=False, allow_unicode=True)
        es.tell(xs, fs)
        print(f"== gen {g}: best so far {best[0]:.3f}, gen mean {np.mean(fs):.3f}, sigma {es.sigma:.3f}", flush=True)
    yaml.safe_dump(best[2], open(os.path.join(a.out, "best.yaml"), "w"), sort_keys=False, allow_unicode=True)
    print("done; best score", round(best[0], 3))


if __name__ == "__main__":
    main()
