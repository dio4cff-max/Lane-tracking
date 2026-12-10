#!/usr/bin/env bash
# CMA-ES tuning (train seed 7, 24 worlds) then the held-out test (seed 1, 60 worlds).
cd "$(dirname "$0")/../../.." || exit 1
python3 hdm_sim/scripts/tune_cmaes.py hdm_sim/runs/cmaes --pop 8 --gens 8 --runs 24 --seed 7 --threads 12
RUNS=60 THREADS=12 LEVEL=1 SEED=1 LIDAR="16,-15,15,0.2,0.45" target/release/examples/site_dr \
  hdm_sim/worlds/hospital_walkway.json hdm_sim/runs/cmaes/best.yaml hdm_sim/runs/cmaes/test_best 2>/dev/null | tail -1
echo "ALL DONE"
