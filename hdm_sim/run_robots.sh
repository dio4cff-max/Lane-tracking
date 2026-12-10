#!/usr/bin/env bash
# Run several robot presets on the hospital route in Gazebo, one after another.
#
#   ./run_robots.sh cart tug compact        # each -> runs/hospital_<robot>/ (video, plot, run.csv)
#
# Runs are sequential on purpose: they share ROS topics (/odom, /cmd_vel, /lidar).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -eq 0 ]] && set -- cart tug compact
for r in "$@"; do
  echo "=== $r: start $(date +%T)"
  "$HERE/run_sim.sh" --world hospital --robot "$r" --record --out "$HERE/runs/hospital_$r" > "$HERE/runs/hospital_$r.log" 2>&1
  echo "=== $r: exit $? $(date +%T) $(grep FINAL "$HERE/runs/hospital_$r.log")"
done
