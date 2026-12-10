#!/usr/bin/env bash
# calibrated offset only / calibrated yaw only: which one still costs success?
cd "$(dirname "$0")/../../.." || exit 1
B=target_mount/release/examples/site_dr; M=hdm_sim/runs/mount_rust
r() { local o=$M/$1; mkdir -p $o
  env LEVEL=1 SEED=1 RUNS=60 THREADS=${THREADS:-3} LIDAR=16,-15,15,0.2,0.45 MOUNT_DY=$2 MOUNT_DYAW=$3 nice -n 15 $B hdm_sim/worlds/hospital_walkway.json $M/$4 $o 2> $o/log.txt > /dev/null
  echo "$1: $(awk -F, 'NR>1{n++; ok+=$2} END{print ok"/"n}' $o/runs.csv) $(date +%T)"; }
r dy30_cal 0.3 0 params_medium_cal_dy.yaml
r yaw3_cal 0 3 params_medium_cal_yaw.yaml
