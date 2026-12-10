#!/usr/bin/env bash
# Correction runs again with the lane-monitor fix (far walkway edge no longer bounds the lane when the
# dashed line is lost). Same seeds as hosp_corr / drift_corr.
cd "$(dirname "$0")/.." || exit 1
source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=42 HDM_DEBUG=1
LANE_ALPHA=0.25 ./batch_runs.sh drift_corr_v2 5 1 -- --world hospital --sensor hybrid --lanes hospital
./batch_runs.sh hosp_corr_v2 5 1 -- --world hospital --sensor hybrid --lanes hospital
