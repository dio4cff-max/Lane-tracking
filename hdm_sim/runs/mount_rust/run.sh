#!/usr/bin/env bash
# LiDAR installed off-centre / turned on its bracket, unknown to the node (site_dr MOUNT_DY / MOUNT_DYAW).
# Same 60 worlds and params as dr5/full (params_medium); separate binary (target_mount) so dr5 reruns keep theirs.
cd "$(dirname "$0")/../../.." || exit 1
B=target_mount/release/examples/site_dr; W=hdm_sim/worlds/hospital_walkway.json; R=hdm_sim/runs
P=$R/robots_rust/params_medium.yaml; O=$R/mount_rust
run() {  # out DY DYAW
  local out=$1
  [[ -f $O/$out/runs.csv && $(wc -l < $O/$out/runs.csv) -gt 60 ]] && { echo "$out: done before"; return; }
  mkdir -p $O/$out
  env LEVEL=1 SEED=1 RUNS=60 THREADS=${THREADS:-3} LIDAR=16,-15,15,0.2,0.45 MOUNT_DY=$2 MOUNT_DYAW=$3 nice -n 15 $B $W $P $O/$out 2> $O/$out/log.txt > /dev/null
  echo "$out: $(awk -F, 'NR>1{n++; ok+=$2} END{print ok"/"n}' $O/$out/runs.csv) $(date +%T)"
}
run dy10 0.1 0
run yaw1 0 1
run dy30 0.3 0
run yaw3 0 3
run dy30_yaw3 0.3 3
echo ALL DONE
