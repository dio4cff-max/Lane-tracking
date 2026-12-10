#!/usr/bin/env bash
# Clean PPO restart (the 2026-11-28 run stopped after iteration 2 when the session ended).
# Starts again from the behaviour-cloning policy so the result equals one uninterrupted run.
# Waits for the HIL batch first, so the realtime board run keeps the CPU.
cd "$(dirname "$0")/../../.." || exit 1
R=hdm_sim/runs/rl_turn
until grep -q "ALL DONE" hdm_esp32/hil_runs/run_site_fix.log 2>/dev/null; do sleep 30; done
mkdir -p $R/_interrupted_2026-11-28
for f in policy.json policy_it000.json policy_it001.json policy_it002.json ppo ppo_log.csv progress.log; do
  [ -e "$R/$f" ] && mv "$R/$f" "$R/_interrupted_2026-11-28/"
done
cp $R/policy_bc.json $R/policy.json
P=hdm_sim/runs/cmaes/best.yaml
echo "params: $P  PPO start $(date +%T)"
python3 hdm_sim/scripts/rl_turn.py ppo $R --params "$P" --iters 25 --runs 24 --threads 12
python3 hdm_sim/scripts/rl_turn.py eval $R --params "$P" --runs 60 --seed 1 --threads 12
echo "ALL DONE $(date +%T)"
