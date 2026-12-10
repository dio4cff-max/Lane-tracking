#!/usr/bin/env bash
# Record everything a real-robot run needs for offline replay and evaluation (mcap, one folder).
#   record.sh OUT_DIR [extra topics...]     env: POINTS=/lidar/points ODOM=/odom IMAGE= (camera, large)
# Replay later: hdm_sim/scripts/bag_to_scans.py OUT_DIR scans.bin --points $POINTS --odom $ODOM
#               -> calibrate_mount.py / hdm_core example replay_scans
set -u
OUT="${1:?OUT_DIR}"; shift
T=("${POINTS:-/lidar/points}" "${ODOM:-/odom}" /cmd_vel /hdm/cmd_vel /hdm/state /safety/state /safety/enable /safety/estop
   /lane_status /csi/points /tf /tf_static /imu /imu/data /joy /amcl_pose)
[[ -n ${IMAGE:-} ]] && T+=("$IMAGE")
exec ros2 bag record -s mcap -o "$OUT" --include-hidden-topics "${T[@]}" "$@"
