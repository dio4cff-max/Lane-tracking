#!/usr/bin/env bash
# hdm_node on the real robot, behind the safety gate, everything logged and recorded.
#   real_robot/run_real.sh NAME            (robot base driver and LiDAR driver already running)
# Then, in a second terminal the operator watches:  python3 real_robot/safety_console.py
#
# env (defaults in brackets):
#   MODE        shadow | drive [shadow]: shadow = hdm_node runs, the gate never moves the robot
#               (push / teleoperate it and compare hdm's commands with what you did)
#   ROBOT_YAML  measured robot [real_robot/robot.yaml]      MOUNT_YAML  calibrate_mount.py output [real_robot/mount.yaml]
#   SITE        hdm_node site file [hdm_node/config/hospital.yaml]   ROUTE  route string (lab test: a short one)
#   ALPHA       lane position [0.4]    LANE_CORRECT  1 = camera shifts the reference [0]
#   POINTS [/lidar/points]  ODOM [/odom]  BASE_CMD [/cmd_vel]  IMAGE (camera topic; empty = no camera)
#   CAMERA_CONFIG  camera_lane config of THIS camera (intrinsics, mount)   SEG_MODEL  CNN weights (optional)
#   MAX_SPEED [0.3]  MAX_YAW_RATE [0.5]  MIN_TURN_RADIUS [0; Ackermann e.g. 1.2]   RECORD [1]  SKIP_PREFLIGHT [0]
# -> real_robot/runs/YYYYmmdd_HHMMSS_NAME/{params.yaml,preflight.txt,node.log,gate.log,...,bag/}
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; WS="$HERE/.."
NAME="${1:?NAME}"
OUT="$HERE/runs/$(date +%Y%m%d_%H%M%S)_$NAME"; mkdir -p "$OUT"
set +u; source /opt/ros/jazzy/setup.bash; set -u
MODE="${MODE:-shadow}"; POINTS="${POINTS:-/lidar/points}"; ODOM="${ODOM:-/odom}"; BASE_CMD="${BASE_CMD:-/cmd_vel}"
IMAGE="${IMAGE:-}"
[[ $MODE == shadow || $MODE == drive ]] || { echo "MODE must be shadow or drive"; exit 1; }

# 1. parameters
MP=(--robot "${ROBOT_YAML:-$HERE/robot.yaml}" --mount "${MOUNT_YAML:-$HERE/mount.yaml}" --site "${SITE:-$WS/hdm_node/config/hospital.yaml}" --alpha "${ALPHA:-0.4}")
[[ -n ${ROUTE:-} ]] && MP+=(--route "$ROUTE")
[[ ${LANE_CORRECT:-0} == 1 ]] && MP+=(--lane-correction)
python3 "$HERE/make_params.py" "$OUT/params.yaml" "${MP[@]}" || exit 1
(cd "$WS" && cargo build --release -q --offline -p hdm_node) || exit 1

PIDS=()
cleanup() {
  echo "stopping..."
  kill "${PIDS[@]}" 2>/dev/null; sleep 1
  timeout 3 ros2 topic pub --once "$BASE_CMD" geometry_msgs/msg/Twist "{}" > /dev/null 2>&1   # last word: stop
  echo "logs: $OUT"
}
trap cleanup EXIT INT TERM

# 2. safety gate first (it publishes zero until everything is up), then preflight
python3 "$HERE/safety_gate.py" --mode "$MODE" --out-topic "$BASE_CMD" --points-topic "$POINTS" --odom-topic "$ODOM" \
  --max-speed "${MAX_SPEED:-0.3}" --max-yaw-rate "${MAX_YAW_RATE:-0.5}" --min-turn-radius "${MIN_TURN_RADIUS:-0}" > "$OUT/gate.log" 2>&1 &
PIDS+=($!)
sleep 2
if [[ ${SKIP_PREFLIGHT:-0} != 1 ]]; then
  python3 "$HERE/preflight.py" "$OUT/params.yaml" --points "$POINTS" --odom "$ODOM" --base-cmd "$BASE_CMD" ${IMAGE:+--image "$IMAGE"} | tee "$OUT/preflight.txt"
  [[ ${PIPESTATUS[0]} == 0 ]] || { echo "preflight FAILED: fix it (or SKIP_PREFLIGHT=1 if you know why)"; exit 1; }
fi

# 3. recorder, camera, hdm_node
[[ ${RECORD:-1} == 1 ]] && { POINTS="$POINTS" ODOM="$ODOM" IMAGE="$IMAGE" "$HERE/record.sh" "$OUT/bag" > "$OUT/record.log" 2>&1 & PIDS+=($!); }
if [[ -n $IMAGE ]]; then
  [[ -n ${CAMERA_CONFIG:-} ]] || echo "WARNING: no CAMERA_CONFIG: using the Gazebo camera's intrinsics/mount (lane geometry will be wrong)"
  CAMCFG="${CAMERA_CONFIG:-$WS/hdm_sim/camera_lane/config/gazebo_csi.yaml}"
  "$WS/target/release/camera_lane_node" --ros-args -p camera_config:="$CAMCFG" -p image_topic:="$IMAGE" -p mode:=adaptive \
    ${SEG_MODEL:+-p seg_model:="$SEG_MODEL"} > "$OUT/camera_lane.log" 2>&1 &
  PIDS+=($!)
  python3 -c "import sys, yaml; r = yaml.safe_load(open(sys.argv[1]))['robot']; yaml.safe_dump(dict(half_width=round(r['width'] / 2, 3), expect_left='solid', expect_right='dashed'), open(sys.argv[2], 'w'))" "$OUT/params.yaml" "$OUT/lane_monitor.yaml"
  "$WS/target/release/lane_monitor_node" --ros-args -p config:="$OUT/lane_monitor.yaml" -p points_topic:=/csi/points -p odom_topic:="$ODOM" \
    -p frame_x:="$(python3 -c "import yaml; print(float(yaml.safe_load(open('$CAMCFG'))['frame_x']))")" -p csv:="$OUT/lane.csv" > "$OUT/lane_monitor.log" 2>&1 &
  PIDS+=($!)
fi
RCUTILS_LOGGING_BUFFERED_STREAM=0 "$WS/target/release/hdm_node" --ros-args -p config_file:="$OUT/params.yaml" \
  -p points_topic:="$POINTS" -p odom_topic:="$ODOM" -p cmd_topic:=/hdm/cmd_vel > "$OUT/node.log" 2>&1 &
PIDS+=($!)
echo "running ($MODE) -> $OUT"
echo "operator: python3 $HERE/safety_console.py   (space = run/hold, e = e-stop, q = quit)   Ctrl+C here ends the run"
wait -n "${PIDS[@]}"
echo "a process ended (see $OUT/*.log)"
