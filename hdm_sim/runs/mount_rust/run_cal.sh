#!/usr/bin/env bash
# dy 0.3 m + yaw 3 deg, but the node's mount.y / mount.yaw are set to the true values (calibrated).
cd "$(dirname "$0")/../../.." || exit 1
B=target_mount/release/examples/site_dr; O=hdm_sim/runs/mount_rust/dy30_yaw3_cal; mkdir -p $O
env LEVEL=1 SEED=1 RUNS=60 THREADS=${THREADS:-2} LIDAR=16,-15,15,0.2,0.45 MOUNT_DY=0.3 MOUNT_DYAW=3 nice -n 15 $B hdm_sim/worlds/hospital_walkway.json hdm_sim/runs/mount_rust/params_medium_cal.yaml $O 2> $O/log.txt > /dev/null
echo "dy30_yaw3_cal: $(awk -F, 'NR>1{n++; ok+=$2} END{print ok"/"n}' $O/runs.csv) $(date +%T)"
