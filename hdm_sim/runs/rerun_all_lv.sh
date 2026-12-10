#!/usr/bin/env bash
# Every other paper experiment again with the levelling fix (2026-12-09), after runs/level_fix.sh.
# Same commands, seeds, worlds and parameter files as before; new output folders (old ones kept):
#   Gazebo:  batch/mount_*_lv (mis-mount, seeds 101-103), batch/hdm_lidar_lv (vs Nav2; Nav2 itself
#            does not use hdm_core and is not rerun), roundtrip_cart_lv, oneway_medium_lv
#   Rust:    dr6/ = dr5/run.sh + dr5/run2.sh + full + mount_rust/* (make_figs.py RUNSET=dr6)
# CMA-ES and the RL turn policy are not retrained (same best.yaml / policy.json as dr5).
cd "$(dirname "$0")/.." || exit 1
set +u; source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=42
while pgrep -f "[l]evel_fix.sh" > /dev/null; do sleep 60; done
echo "=== Gazebo start $(date +%T)"
LIDAR_DY=0.3 LIDAR_DYAW=3 LANE_CORRECT=0 ./batch_runs.sh mount_mon_lv 3 101 -- --world hospital --sensor hybrid --lanes hospital
LIDAR_DY=0.3 LIDAR_DYAW=3 ./batch_runs.sh mount_corr_lv 3 101 -- --world hospital --sensor hybrid --lanes hospital
LIDAR_DY=0.3 LIDAR_DYAW=0 LANE_CORRECT=0 ./batch_runs.sh mount_dy_mon_lv 3 101 -- --world hospital --sensor hybrid --lanes hospital
LIDAR_DY=0 LIDAR_DYAW=3 LANE_CORRECT=0 ./batch_runs.sh mount_yaw_mon_lv 3 101 -- --world hospital --sensor hybrid --lanes hospital
LIDAR_CALIBRATED=1 LIDAR_DY=0.3 LIDAR_DYAW=3 LANE_CORRECT=0 ./batch_runs.sh mount_cal_mon_lv 3 101 -- --world hospital --sensor hybrid --lanes hospital
./batch_runs.sh hdm_lidar_lv 5 1 -- --world hospital
python3 nav2/eval_run.py runs/nav2_rep/seed_? runs/batch/hdm_lidar_lv/seed_? > runs/batch/hdm_lidar_lv/vs_nav2.txt 2>&1
for spec in "roundtrip_cart_lv --robot cart --roundtrip" "oneway_medium_lv"; do
  set -- $spec; o=runs/$1; shift
  [[ -f $o/run.csv ]] || { rm -rf "$o"; timeout 2400 ./run_sim.sh --world hospital "$@" --out "$o" > "$o.out" 2>&1; }
  for i in $(seq 1 60); do pgrep -f "[g]z sim -s" > /dev/null || break; sleep 2; done
  echo "$o: $(grep FINAL "$o.out" || echo 'no FINAL line') $(date +%T)"
done
echo "=== Rust start $(date +%T)"
cd .. && cargo build --release --offline -q -p hdm_core --example site_dr || exit 1
B=target/release/examples/site_dr; W=hdm_sim/worlds/hospital_walkway.json; R=hdm_sim/runs
P=$R/robots_rust/params_medium.yaml; O=$R/dr6; L=16,-15,15,0.2,0.45
run() {  # out params [ENV=...]
  local out=$1 par=$2; shift 2
  [[ -f $O/$out/runs.csv && $(wc -l < $O/$out/runs.csv) -gt 60 ]] && { echo "$out: done before"; return; }
  mkdir -p $O/$out
  env LEVEL=1 SEED=1 RUNS=60 THREADS=${THREADS:-10} LIDAR=$L "$@" nice -n 10 $B $W $par $O/$out 2> $O/$out/log.txt > /dev/null
  echo "$out: $(awk -F, 'NR>1{n++; ok+=$2} END{print ok"/"n}' $O/$out/runs.csv) $(date +%T)"
}
run full $P
for a in no_lidar_odo no_low_memory no_mount_offset no_turn_giveup no_map_distance; do run ablation/$a $R/ablation/$a.yaml; done
run ablation/baseline_loc $P BASELINE=loc
run ablation/baseline_odom $P BASELINE=odom
run cmaes/test_best $R/cmaes/best.yaml
run rl_turn/eval_seed1 $R/cmaes/best.yaml POLICY=$R/rl_turn/policy.json POLICY_MODE=greedy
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
M=$R/mount_rust
run mount_rust/dy10 $P MOUNT_DY=0.1 MOUNT_DYAW=0
run mount_rust/yaw1 $P MOUNT_DY=0 MOUNT_DYAW=1
run mount_rust/dy30 $P MOUNT_DY=0.3 MOUNT_DYAW=0
run mount_rust/yaw3 $P MOUNT_DY=0 MOUNT_DYAW=3
run mount_rust/dy30_yaw3 $P MOUNT_DY=0.3 MOUNT_DYAW=3
run mount_rust/dy30_yaw3_cal $M/params_medium_cal.yaml MOUNT_DY=0.3 MOUNT_DYAW=3
run mount_rust/dy30_cal $M/params_medium_cal_dy.yaml MOUNT_DY=0.3 MOUNT_DYAW=0
run mount_rust/yaw3_cal $M/params_medium_cal_yaw.yaml MOUNT_DY=0 MOUNT_DYAW=3
echo "ALL DONE $(date +%T)"
