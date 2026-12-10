#!/usr/bin/env bash
# The paper's secondary experiments again with the current code (same settings as curb_tol, confirm_seed2,
# rl_turn eval_seed2, sensor_variants, sensor_compare, dr4_cart, laneview). Run after run.sh.
cd "$(dirname "$0")/../../.." || exit 1
B=target/release/examples/site_dr; W=hdm_sim/worlds/hospital_walkway.json; R=hdm_sim/runs
P=$R/robots_rust/params_medium.yaml; O=$R/dr5; L=16,-15,15,0.2,0.45
common=(LEVEL=1 SEED=1 RUNS=60 THREADS=${THREADS:-4} LIDAR=$L)
run() {
  local out=$1 par=$2; shift 2
  [[ -f $O/$out/runs.csv && $(wc -l < $O/$out/runs.csv) -gt 60 ]] && { echo "$out: done before"; return; }
  mkdir -p $O/$out
  env "${common[@]}" "$@" nice -n 10 $B $W $par $O/$out 2> $O/$out/log.txt > /dev/null
  echo "$out: $(awk -F, 'NR>1{n++; ok+=$2} END{print ok"/"n}' $O/$out/runs.csv) $(date +%T)"
}
run curb_tol/tol_03 $R/curb_tol/tol_03.yaml
run curb_tol/tol_02 $R/curb_tol/tol_02.yaml
run confirm_seed2/default $P SEED=2
run confirm_seed2/tol_02 $R/curb_tol/tol_02.yaml SEED=2
run confirm_seed2/tuned $R/cmaes/best.yaml SEED=2
run rl_turn/eval_seed2 $R/cmaes/best.yaml SEED=2 POLICY=$R/rl_turn/policy.json POLICY_MODE=greedy
run sensor_variants/nopillar $P NO_PILLARS=1
run sensor_variants/mid360 $P LIDAR=24,-7,52,0.2,0.45
run sensor_variants/l2_sym $P LIDAR=18,-48,48,0.2,0.45 AZ=1.0
run sensor_variants/l2_up $P LIDAR=18,-7,89,0.2,0.45 AZ=1.0
run sensor_compare/camera $P SENSOR=camera
run sensor_compare/fusion $P SENSOR=fusion
run sensor_compare/fusion_tol_02 $R/curb_tol/tol_02.yaml SENSOR=fusion
run dr4_cart $R/robots_rust/params_cart.yaml LIDAR=32,-25,15,0.3,1.1
run laneview $P LANEVIEW=1
echo ALL DONE
