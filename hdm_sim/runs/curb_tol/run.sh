#!/usr/bin/env bash
# Low-curb test: the full method with a lower ground tolerance, same 60 test worlds (seed 1)
# and LiDAR as dr4_medium. Waits for the CMA-ES/RL rerun so the runs do not compete for CPU.
cd "$(dirname "$0")/../../.." || exit 1
R=hdm_sim/runs
until grep -q "ALL DONE" $R/rerun_cmaes_rl.log 2>/dev/null; do sleep 60; done
for t in 03 02; do
  mkdir -p $R/curb_tol/tol_$t
  echo "=== tol_$t start $(date +%T)"
  RUNS=60 THREADS=12 LEVEL=1 SEED=1 LIDAR="$(python3 hdm_sim/scripts/robots.py lidar medium)" \
    target/release/examples/site_dr hdm_sim/worlds/hospital_walkway.json $R/curb_tol/tol_$t.yaml $R/curb_tol/tol_$t \
    2>$R/curb_tol/tol_$t/log.txt | tail -1
done
echo "ALL DONE $(date +%T)"
