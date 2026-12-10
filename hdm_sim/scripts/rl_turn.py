#!/usr/bin/env python3
"""Learn the turn decision (wait / turn at the seen opening / turn at the map position ±)
with behaviour cloning, then PPO, using the Rust domain-randomized simulator (site_dr).
Only numpy is needed.

    rl_turn.py bc   OUT_DIR [--runs 24 --seed 11]          # imitate the hand-written rule
    rl_turn.py ppo  OUT_DIR [--iters 30 --runs 24]         # improve from OUT_DIR/policy.json
    rl_turn.py eval OUT_DIR [--runs 60 --seed 1]           # greedy policy on the test worlds

Reward (one per decision, Monte-Carlo, from how its turn ended):
  +1   the turn was completed and the run did not fail on the next leg
  −0.5 the run failed on the leg right after this turn (exit of the turn)
  −1   the run failed before completing this turn
Training worlds use seeds 1000+iteration, never the test seed (1).
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
EXE = os.environ.get("SITE_DR", os.path.join(WS, "target_rl", "release", "examples", "site_dr"))
WORLD = os.path.join(WS, "hdm_sim", "worlds", "hospital_walkway.json")
PARAMS = os.path.join(WS, "hdm_sim", "runs", "robots_rust", "params_medium.yaml")
NF, NA, H = 17, 5, 32
ARGS = None


# ---------------- simulator ----------------
def collect(out_dir, policy, mode, runs, seed, threads, lidar, params=None):
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ, RUNS=str(runs), THREADS=str(threads), LEVEL="1", SEED=str(seed), LIDAR=lidar,
               POLICY=policy, POLICY_MODE=mode)
    subprocess.run([EXE, WORLD, params or ARGS.params, out_dir], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    runs_csv = {r["run"]: r for r in csv.DictReader(open(os.path.join(out_dir, "runs.csv")))}
    dec = list(csv.DictReader(open(os.path.join(out_dir, "decisions.csv")))) if os.path.exists(os.path.join(out_dir, "decisions.csv")) else []
    X = np.array([[float(d[f"f{i}"]) for i in range(NF)] for d in dec], dtype=np.float64).reshape(-1, NF)
    M = np.array([[d[f"m{i}"] == "1" for i in range(NA)] for d in dec], dtype=bool).reshape(-1, NA)
    A = np.array([int(d["action"]) for d in dec], dtype=int)
    RULE = np.array([int(d["rule"]) for d in dec], dtype=int)
    LP = np.array([float(d["logp"]) for d in dec])
    R = np.array([reward(runs_csv[d["run"]], int(d["step"])) for d in dec])
    ok = sum(r["ok"] == "1" for r in runs_csv.values())
    return dict(X=X, M=M, A=A, RULE=RULE, LP=LP, R=R, ok=ok, n=len(runs_csv),
                coll=sum(r["reason"] in ("hit_person", "hit_static") for r in runs_csv.values()))


def reward(run, j):
    if run["ok"] == "1":
        return 1.0
    sf = int(run["step"])          # route step reached when the run failed
    if j < sf - 1:
        return 1.0
    if j == sf - 1:
        return -0.5
    return -1.0


# ---------------- networks (numpy) ----------------
class MLP:
    def __init__(self, nin, nh, nout, rng, scale=1.0):
        self.W1 = rng.normal(0, 1 / np.sqrt(nin), (nh, nin))
        self.b1 = np.zeros(nh)
        self.W2 = rng.normal(0, scale / np.sqrt(nh), (nout, nh))
        self.b2 = np.zeros(nout)
        self.params = ["W1", "b1", "W2", "b2"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, X):
        h = np.tanh(X @ self.W1.T + self.b1)
        return h, h @ self.W2.T + self.b2

    def backward(self, X, h, dz):
        g = {"W2": dz.T @ h, "b2": dz.sum(0)}
        dh = (dz @ self.W2) * (1 - h * h)
        g["W1"] = dh.T @ X
        g["b1"] = dh.sum(0)
        return g

    def adam(self, g, lr, b1=0.9, b2=0.999, eps=1e-8, clip=1.0):
        self.t += 1
        norm = np.sqrt(sum(np.sum(g[k] ** 2) for k in self.params))
        s = min(1.0, clip / (norm + 1e-12))
        for k in self.params:
            gk = g[k] * s
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + eps))

    def to_json(self, path):
        json.dump(dict(w1=self.W1.tolist(), b1=self.b1.tolist(), w2=self.W2.tolist(), b2=self.b2.tolist()), open(path, "w"))

    @staticmethod
    def from_json(path, rng):
        j = json.load(open(path))
        net = MLP(NF, len(j["b1"]), NA, rng)
        net.W1, net.b1, net.W2, net.b2 = (np.array(j[k], dtype=np.float64) for k in ("w1", "b1", "w2", "b2"))
        net.m = {k: np.zeros_like(getattr(net, k)) for k in net.params}
        net.v = {k: np.zeros_like(getattr(net, k)) for k in net.params}
        return net


def masked_softmax(z, M):
    z = np.where(M, z, -1e9)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z) * M
    return e / e.sum(1, keepdims=True)


# ---------------- behaviour cloning ----------------
def bc(a):
    d = collect(os.path.join(a.out, "bc_data"), "rule", "greedy", a.runs, a.seed, a.threads, a.lidar)
    print(f"rule: {d['ok']}/{d['n']} ok, {len(d['A'])} decisions, actions {np.bincount(d['RULE'], minlength=NA)}")
    rng = np.random.default_rng(0)
    pi = MLP(NF, H, NA, rng, scale=0.1)
    X, M, Y = d["X"], d["M"], d["RULE"]
    # No class weights: "turn" happens once per corner, "wait" at every step before it;
    # the natural imbalance is what puts the decision boundary at the rule's threshold.
    cw = np.ones(NA)
    for ep in range(300):
        idx = rng.permutation(len(Y))
        for b in range(0, len(Y), 512):
            i = idx[b:b + 512]
            h, z = pi.forward(X[i])
            p = masked_softmax(z, M[i])
            dz = p.copy()
            dz[np.arange(len(i)), Y[i]] -= 1
            dz *= cw[Y[i]][:, None] / len(i)
            pi.adam(pi.backward(X[i], h, dz), 3e-3)
        if ep % 50 == 0 or ep == 299:
            _, z = pi.forward(X)
            pr = masked_softmax(z, M)
            acc = np.mean(pr.argmax(1) == Y)
            commit = Y != 0
            print(f"  epoch {ep}: accuracy {acc:.3f}, p(turn) where the rule turns {pr[commit][:, 1:].sum(1).mean():.2f}, "
                  f"where it waits {pr[~commit][:, 1:].sum(1).mean():.3f}")
    pi.to_json(os.path.join(a.out, "policy.json"))
    pi.to_json(os.path.join(a.out, "policy_bc.json"))
    print("wrote", os.path.join(a.out, "policy.json"))


# ---------------- PPO ----------------
def ppo(a):
    rng = np.random.default_rng(1)
    pi = MLP.from_json(os.path.join(a.out, "policy.json"), rng)
    vf = MLP(NF, H, 1, rng, scale=0.1)
    hist = open(os.path.join(a.out, "ppo_log.csv"), "a")
    for it in range(a.start, a.start + a.iters):
        pol = os.path.join(a.out, "policy.json")
        d = collect(os.path.join(a.out, "ppo", f"it{it:03d}"), pol, "sample", a.runs, 1000 + it, a.threads, a.lidar)
        X, M, A, LP, R = d["X"], d["M"], d["A"], d["LP"], d["R"]
        if len(A) == 0:
            print("no decisions?"); continue
        # value function fit, then advantages
        for _ in range(200):
            i = rng.choice(len(A), min(1024, len(A)), replace=False)
            h, v = vf.forward(X[i])
            vf.adam(vf.backward(X[i], h, (v[:, 0] - R[i])[:, None] / len(i)), 3e-3)
        V = vf.forward(X)[1][:, 0]
        adv = R - V
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for ep in range(a.epochs):
            idx = rng.permutation(len(A))
            for b in range(0, len(A), 512):
                i = idx[b:b + 512]
                h, z = pi.forward(X[i])
                p = masked_softmax(z, M[i])
                lp = np.log(np.maximum(p[np.arange(len(i)), A[i]], 1e-12))
                ratio = np.exp(lp - LP[i])
                Ai = adv[i]
                unclipped = (Ai >= 0) & (ratio <= 1 + a.clip) | (Ai < 0) & (ratio >= 1 - a.clip)
                # d(-surrogate)/d logp
                g_lp = -(Ai * ratio * unclipped)
                onehot = np.zeros_like(p)
                onehot[np.arange(len(i)), A[i]] = 1
                dz = g_lp[:, None] * (onehot - p)
                # entropy bonus (maximise H): dH/dz = -p (log p + H)
                logp = np.log(np.maximum(p, 1e-12)) * M[i]
                Hn = -(p * logp).sum(1, keepdims=True)
                dz += a.ent * p * (logp + Hn)
                pi.adam(pi.backward(X[i], h, dz / len(i)), a.lr)
        pi.to_json(pol)
        pi.to_json(os.path.join(a.out, f"policy_it{it:03d}.json"))
        acts = np.bincount(A, minlength=NA)
        line = f"{it},{d['ok']},{d['n']},{d['coll']},{R.mean():.3f}," + ",".join(map(str, acts))
        hist.write(line + "\n"); hist.flush()
        print(f"iter {it}: train ok {d['ok']}/{d['n']} coll {d['coll']} mean R {R.mean():.3f} actions {acts}", flush=True)


def evaluate(a):
    pol = a.policy or os.path.join(a.out, "policy.json")
    d = collect(os.path.join(a.out, f"eval_seed{a.seed}"), pol, "greedy", a.runs, a.seed, a.threads, a.lidar)
    print(f"greedy policy on seed {a.seed}: {d['ok']}/{d['n']} ok, collisions {d['coll']}, actions {np.bincount(d['A'], minlength=NA)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bc", "ppo", "eval"])
    ap.add_argument("out")
    ap.add_argument("--runs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--lidar", default="16,-15,15,0.2,0.45")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--policy")
    ap.add_argument("--params", default=PARAMS, help="hdm_core parameters (e.g. the CMA-ES best.yaml)")
    a = ap.parse_args()
    ARGS = a
    os.makedirs(a.out, exist_ok=True)
    {"bc": bc, "ppo": ppo, "eval": evaluate}[a.cmd](a)
