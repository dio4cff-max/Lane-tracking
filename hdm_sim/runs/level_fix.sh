#!/usr/bin/env bash
# All four paper batches again after the levelling fix (Leveler starts from the lower quartile of the
# ground cells and gates raised cells tightly: curbs beside the robot no longer lift the ground
# plane -> no phantom drop-off at a turn exit). Same seeds and options as hosp_mon / drift_mon /
# hosp_corr_v2 / drift_corr_v2.
cd "$(dirname "$0")/.." || exit 1
set +u; source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=42 HDM_DEBUG=1
./batch_runs.sh hosp_corr_lv 5 1 -- --world hospital --sensor hybrid --lanes hospital
LANE_ALPHA=0.25 ./batch_runs.sh drift_corr_lv 5 1 -- --world hospital --sensor hybrid --lanes hospital
LANE_CORRECT=0 ./batch_runs.sh hosp_mon_lv 5 1 -- --world hospital --sensor hybrid --lanes hospital
LANE_CORRECT=0 LANE_ALPHA=0.25 ./batch_runs.sh drift_mon_lv 5 1 -- --world hospital --sensor hybrid --lanes hospital
echo "ALL DONE $(date +%T)"
