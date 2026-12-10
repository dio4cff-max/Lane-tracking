#!/usr/bin/env bash
# Nav2 baseline in Gazebo on the hospital route (one way, medium robot), for comparison with
# hdm_node on the same world (run_sim.sh --world hospital). Map from the site boxes (people left
# out), perfect localization from ground truth, lane waypoints every 4 m, NavFn + Regulated Pure
# Pursuit, costmaps and collision monitor on the 3D LiDAR cloud.
#   ./run_nav2.sh [--gui] [--out DIR] [--seconds 1500] [--seed K]   (K > 0: people and start as hospital_world.py --seed)
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; SIM="$(dirname "$HERE")"
GUI=0; MAX_S=1500; SEED=0; OUT="$SIM/runs/nav2_$(date +%Y%m%d_%H%M%S)"
while [[ $# -gt 0 ]]; do case "$1" in --gui) GUI=1;; --out) OUT="$2"; shift;; --seconds) MAX_S="$2"; shift;; --seed) SEED="$2"; shift;; *) echo "unknown $1"; exit 1;; esac; shift; done
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=43 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST GZ_PARTITION="nav2_$$"
mkdir -p "$OUT"
python3 "$SIM/scripts/hospital_world.py" --out "$OUT/world.sdf" --json "$OUT/world.json" --robot medium --seed "$SEED" > /dev/null || exit 1
python3 "$HERE/make_map.py" "$OUT/world.json" "$OUT" || exit 1
python3 "$HERE/make_params.py" "$OUT/nav2_params.yaml" > /dev/null || exit 1
pids=(); LP=""
cleanup() {   # everything this script started, including the Nav2 nodes in the launch's process group
  [[ -n $LP ]] && kill -- -"$LP" 2>/dev/null
  kill "${pids[@]}" 2>/dev/null; sleep 2
  [[ -n $LP ]] && kill -9 -- -"$LP" 2>/dev/null
  kill -9 "${pids[@]}" 2>/dev/null; wait 2>/dev/null
}
trap cleanup EXIT INT TERM
if [[ $GUI == 1 ]]; then gz sim -r "$OUT/world.sdf" --gui-config "$SIM/gui/lidar_view.config" > "$OUT/gz.log" 2>&1 &
else gz sim -s -r "$OUT/world.sdf" > "$OUT/gz.log" 2>&1 & fi
pids+=($!)
/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge \
  "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock" \
  "/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked" \
  "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry" \
  "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist" \
  "/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry" > "$OUT/bridge.log" 2>&1 &
pids+=($!)
python3 "$HERE/tf_bridge.py" 0.2 0.45 > "$OUT/tf.log" 2>&1 & pids+=($!)
sleep ${GUI_DELAY:-8}
setsid ros2 launch "$HERE/nav2_baseline.launch.py" params:="$OUT/nav2_params.yaml" map:="$OUT/map.yaml" > "$OUT/nav2.log" 2>&1 & LP=$!
python3 "$HERE/send_route.py" "$OUT/route.json" "$MAX_S" > "$OUT/route.log" 2>&1 & RP=$!; pids+=($RP)
python3 "$SIM/scripts/monitor.py" --csv "$OUT/run.csv" --seconds "$MAX_S" --still 30 > "$OUT/monitor.log" 2>&1 & MP=$!; pids+=($MP)
wait $RP
sleep 3; kill $MP 2>/dev/null
cat "$OUT/route.log" | tail -2
echo "output: $OUT"
