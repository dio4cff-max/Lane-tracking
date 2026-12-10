#!/usr/bin/env bash
# Extra randomized-simulator runs for the simulated review (2026-12-10): driver-model ablations
# (pure pursuit / threshold braking / rule overtaking) and people who do not yield. Seed 1, same 60 worlds.
cd "$(dirname "$0")/../../../.." || exit 1
B=target/release/examples/site_dr; W=hdm_sim/worlds/hospital_walkway.json; R=hdm_sim/runs; D=$R/dr6/review
P=$R/robots_rust/params_medium.yaml
run() { local out=$1 par=$2; shift 2; mkdir -p $D/$out
  env LEVEL=1 SEED=1 RUNS=60 THREADS=${THREADS:-4} LIDAR=16,-15,15,0.2,0.45 "$@" nice -n 10 $B $W $par $D/$out 2> $D/$out/log.txt > /dev/null
  echo "$out: $(awk -F, 'NR>1{n++; ok+=$2} END{print ok"/"n}' $D/$out/runs.csv) $(date +%T)"; }
run pp $D/pp.yaml & run thr $D/thr.yaml & wait
run rule $D/rule.yaml & run no_yield $P NO_YIELD=1 & run full_check $P & wait
echo "ALL DONE $(date +%T)"
