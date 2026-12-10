#!/usr/bin/env bash
# Rerun the 3 correction runs that stopped short (dr batch 9 Dec) with HDM_DEBUG=1 to see why:
# drift_corr seed 1 (ebrake on open floor), drift_corr seed 5 (stuck behind a person), hosp_corr seed 3 (ebrake at a turn exit).
cd "$(dirname "$0")/.." || exit 1
source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=42 HDM_DEBUG=1
LANE_ALPHA=0.25 ./batch_runs.sh corr_debug_drift 1 1 -- --world hospital --sensor hybrid --lanes hospital
LANE_ALPHA=0.25 ./batch_runs.sh corr_debug_drift 1 5 -- --world hospital --sensor hybrid --lanes hospital
./batch_runs.sh corr_debug_hosp 1 3 -- --world hospital --sensor hybrid --lanes hospital
