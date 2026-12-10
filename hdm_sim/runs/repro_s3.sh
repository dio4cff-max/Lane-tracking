#!/usr/bin/env bash
# Reproduce hosp_corr seed 3 stop at the 2nd turn exit (phantom drop-off at 0 m): short runs with
# ground debug and a bag of LiDAR + odom, for offline replay.
cd "$(dirname "$0")/.." || exit 1
set +u; source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=42 HDM_DEBUG=1 HDM_DEBUG_GROUND=1
for a in ${ATTEMPTS:-1 2 3 4}; do
  out=runs/repro_s3/a$a; rm -rf "$out"; mkdir -p runs/repro_s3
  SEED=3 timeout 230 ./run_sim.sh --world hospital --sensor hybrid --lanes hospital --out "$out" > runs/repro_s3/a$a.out 2>&1 &
  RUN=$!
  sleep 25
  timeout 195 ros2 bag record -o runs/repro_s3/bag_a$a /lidar/points /odom /cmd_vel /ground_truth /lane_status > runs/repro_s3/bag_a$a.log 2>&1
  wait $RUN
  for i in $(seq 1 60); do pgrep -f "[g]z sim -s" > /dev/null || break; sleep 2; done
  pkill -f "[g]z sim -s" 2>/dev/null; sleep 3
  stop=$(awk -F, 'NR>1 && $1>60 && $5+0<0.01 && $9==1 {print $1; exit}' "$out/run.csv" 2>/dev/null)
  echo "attempt $a: last t=$(tail -1 "$out/run.csv" | cut -d, -f1) braked-stop at t=${stop:-none}; blind lines $(grep -c 'ground blind' "$out/node.log")"
done
