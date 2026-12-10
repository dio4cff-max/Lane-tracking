#!/usr/bin/env bash
# Re-run CMA-ES tuning and the learned turn decision (BC -> PPO -> eval) with the deterministic
# hdm_core (ordered maps, 2026-11-28). Same commands and seeds as cmaes/run.sh and rl_turn/run.sh.
# Old outputs are moved to _nondet_2026-11-28/ (kept, not deleted).
set -u
cd "$(dirname "$0")/../.." || exit 1
R=hdm_sim/runs
OLD=$R/_nondet_2026-11-28
mkdir -p "$OLD/cmaes" "$OLD/rl_turn"
# CMA-ES training outputs (test_best from the first deterministic rerun used the old best.yaml)
for f in best.yaml evals log.csv progress.log; do [ -e "$R/cmaes/$f" ] && mv "$R/cmaes/$f" "$OLD/cmaes/$f"; done
[ -e "$R/cmaes/test_best" ] && mv "$R/cmaes/test_best" "$OLD/cmaes/test_best_oldparams_deterministic"
# RL outputs, keep run.sh
for f in "$R"/rl_turn/*; do [ "$(basename "$f")" = run.sh ] || mv "$f" "$OLD/rl_turn/"; done
echo "=== CMA-ES start $(date +%T)"
bash $R/cmaes/run.sh > $R/cmaes/progress.log 2>&1
tail -3 $R/cmaes/progress.log
echo "=== RL start $(date +%T)"
bash $R/rl_turn/run.sh > $R/rl_turn/progress.log 2>&1
tail -3 $R/rl_turn/progress.log
echo "ALL DONE $(date +%T)"
