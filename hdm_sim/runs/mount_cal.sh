#!/usr/bin/env bash
# Same mis-mounted LiDAR (0.3 m left, 3 deg) but the node is told the true mount: does calibration alone fix it?
cd "$(dirname "$0")/.." || exit 1
source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=47
LIDAR_CALIBRATED=1 LIDAR_DY=0.3 LIDAR_DYAW=3 LANE_CORRECT=0 ./batch_runs.sh mount_cal_mon 3 101 -- --world hospital --sensor hybrid --lanes hospital
