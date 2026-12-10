#!/usr/bin/env bash
# Main paper table again with the current code (after the drop-off pitch-slack fix, 2026-12-08):
# same worlds (seed 1, level 1, 60 worlds), same parameter files as dr4_medium / ablation / cmaes / rl_turn.
cd "$(dirname "$0")/../../.." || exit 1
B=target/release/examples/site_dr; W=hdm_sim/worlds/hospital_walkway.json; R=hdm_sim/runs
P=$R/robots_rust/params_medium.yaml; O=$R/dr5
common=(LEVEL=1 SEED=1 RUNS=60 THREADS=${THREADS:-4} LIDAR=16,-15,15,0.2,0.45)
run() {  # out params [ENV=...]
  local out=$1 par=$2; shift 2
  [[ -f $O/$out/runs.csv && $(wc -l < $O/$out/runs.csv) -gt 60 ]] && { echo "$out: done before"; return; }
  mkdir -p $O/$out
  env "${common[@]}" "$@" nice -n 10 $B $W $par $O/$out 2> $O/$out/log.txt > /dev/null
  echo "$out: $(awk -F, 'NR>1{n++; ok+=$2} END{print ok"/"n}' $O/$out/runs.csv) $(date +%T)"
}
for a in no_lidar_odo no_low_memory no_mount_offset no_turn_giveup no_map_distance; do run ablation/$a $R/ablation/$a.yaml; done
run ablation/baseline_loc $P BASELINE=loc
run ablation/baseline_odom $P BASELINE=odom
run cmaes/test_best $R/cmaes/best.yaml
run rl_turn/eval_seed1 $R/cmaes/best.yaml POLICY=$R/rl_turn/policy.json POLICY_MODE=greedy
echo ALL DONE
