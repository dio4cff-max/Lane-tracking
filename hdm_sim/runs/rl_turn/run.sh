#!/usr/bin/env bash
# Waits for CMA-ES, then: behaviour cloning -> PPO -> greedy evaluation on the test worlds.
cd "$(dirname "$0")/../../.." || exit 1
until grep -q "ALL DONE" hdm_sim/runs/cmaes/progress.log 2>/dev/null; do sleep 60; done
P=hdm_sim/runs/cmaes/best.yaml
[ -f "$P" ] || P=hdm_sim/runs/robots_rust/params_medium.yaml
echo "params: $P  start $(date +%T)"
python3 hdm_sim/scripts/rl_turn.py bc  hdm_sim/runs/rl_turn --params "$P" --runs 24 --seed 11 --threads 12
python3 hdm_sim/scripts/rl_turn.py eval hdm_sim/runs/rl_turn --params "$P" --runs 60 --seed 1 --threads 12 --policy hdm_sim/runs/rl_turn/policy_bc.json
python3 hdm_sim/scripts/rl_turn.py ppo hdm_sim/runs/rl_turn --params "$P" --iters 25 --runs 24 --threads 12
python3 hdm_sim/scripts/rl_turn.py eval hdm_sim/runs/rl_turn --params "$P" --runs 60 --seed 1 --threads 12
echo "ALL DONE $(date +%T)"
