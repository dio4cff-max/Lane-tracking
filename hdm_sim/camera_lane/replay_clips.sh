#!/usr/bin/env bash
# The hospital clips through the robot's ROS nodes (camera_lane_node -> lane_monitor_node), frames
# played in real time by replay_clip.py as if from the CSI camera, then compared frame by frame
# with the offline run of the same code (monitor_clips.sh) and timed.
#   ./replay_clips.sh OUT_DIR OFFLINE_DIR [MODEL.bin] [MONITOR.yaml]
# Local only: the clips show people.
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; WS="$HERE/../.."
OUT="$1"; OFF="$2"; MODEL="${3:-$HERE/../runs/seg_cnn_full/seg_model.bin}"; MON="${4:-$HERE/config/lane_monitor_hospital.yaml}"
CLIPS="${CLIPS_DIR:-$WS/../Data hospital -20261207T035022Z-1-001/Data hospital Day}"
CAM="$HERE/config/iphone15_ultrawide.yaml"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-57}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
(cd "$WS" && cargo build -q --release --offline -p hdm_node)
FX=$(python3 -c "import yaml; print(float(yaml.safe_load(open('$CAM'))['frame_x']))")
mkdir -p "$OUT"
for c in ${CLIP_LIST:-IMG_0596 IMG_0602 IMG_0606 IMG_0607}; do
  f="$CLIPS/$c.MOV"; [[ -f $f ]] || continue
  d="$OUT/$c"; mkdir -p "$d"
  "$WS/target/release/camera_lane_node" --ros-args -p camera_config:="$CAM" -p mode:=cnn -p seg_model:="$MODEL" > "$d/camera_lane.log" 2>&1 &
  p1=$!
  "$WS/target/release/lane_monitor_node" --ros-args -p config:="$MON" -p points_topic:=/csi/points -p odom_topic:=/odom \
    -p frame_x:="$FX" -p csv:="$d/lane.csv" > "$d/lane_monitor.log" 2>&1 &
  p2=$!
  python3 "$HERE/replay_clip.py" "$f" "$d" | tee "$d/summary.txt"
  kill -INT $p1 $p2 2>/dev/null || true
  sleep 1; kill -KILL $p1 $p2 2>/dev/null || true
  wait $p1 $p2 2>/dev/null || true
done
python3 "$HERE/compare_replay.py" "$OUT" "$OFF"
