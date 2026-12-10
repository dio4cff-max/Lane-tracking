#!/usr/bin/env bash
# Run hdm_node in Gazebo on the hospital-campus world.
#
#   ./run_sim.sh --gui                    # watch it live in the Gazebo window
#   ./run_sim.sh --record                 # headless, save overhead frames → video.mp4 + trajectory.png
#   ./run_sim.sh --gui --route left@1     # other route
#   ./run_sim.sh --world hospital --record  # hospital covered walkway (real scale), chase camera
#   ./run_sim.sh --world hospital --robot cart   # other robot size (scripts/robots.py list)
#   ./run_sim.sh --world hospital --roundtrip --gui   # there and back (U-turn at the far end), 3D LiDAR view
#   ./run_sim.sh --world hospital --gui --camera      # also a front RGB-D camera, its image and depth shown
#   ./run_sim.sh --world hospital --gui --sensor csi  # camera-only: wide CSI camera -> camera_lane.py -> hdm_node
#                                                     #   (no painted lines on the floor; the LiDAR is not used)
#   ./run_sim.sh --world hospital --gui --sensor csi --yellow   # + yellow painted centre line (camera adaptive mode)
#   ./run_sim.sh --world hospital --gui --sensor hybrid --yellow # hybrid: 3D LiDAR drives (as default), the CSI camera
#                                                     #   only checks the lane: lane_monitor_node -> /lane_status, lane.csv
#   (LANE_EXPECT=any to not check which lane; LANE_CONFIG=file.yaml for other monitor parameters;
#    LANE_ALPHA=0.47 / 0.65 drives on / beyond the yellow line to test the monitor;
#    the camera steers the robot back into its lane (lane_correction), LANE_CORRECT=0 = monitor only)
#   ./run_sim.sh --world hospital --sensor hybrid --lanes hospital  # hospital lane lines (pedestrian 1 m | solid
#                                                     #   yellow | going 2 m | yellow dashes | return 2 m), robot in the going lane
#
# Output goes to hdm_sim/runs/<timestamp>/ (run.csv, trajectory.png, logs, video).
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(dirname "$HERE")"
GUI=0
RECORD=0
ROUTE=""
WORLD_NAME="campus"
ROBOT="medium"
ROUNDTRIP=0
CAMERA=0
YELLOW=0
LANES=centre
SENSOR=lidar
MAX_S=""
STILL=6
OUT="$HERE/runs/$(date +%Y%m%d_%H%M%S)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gui) GUI=1 ;;
    --record) RECORD=1 ;;
    --route) ROUTE="$2"; shift ;;
    --world) WORLD_NAME="$2"; shift ;;
    --robot) ROBOT="$2"; shift ;;
    --roundtrip) ROUNDTRIP=1 ;;
    --camera) CAMERA=1 ;;
    --yellow) YELLOW=1 ;;
    --lanes) LANES="$2"; YELLOW=1; shift ;;
    --sensor) SENSOR="$2"; shift ;;
    --seconds) MAX_S="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done

source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_PARTITION="hdm_$$"
mkdir -p "$OUT"
WORLD="$OUT/world.sdf"
REC_ARGS=(--robot "$ROBOT")
GUI_CONFIG="$HERE/gui/lidar_view.config"
[[ $RECORD == 1 ]] && REC_ARGS+=(--record "$OUT/frames")
case "$WORLD_NAME" in
  campus)
    python3 "$HERE/scripts/make_world.py" --out "$WORLD" "${REC_ARGS[@]}" || exit 1
    CONFIG="$OUT/params.yaml"; CAM_TOPIC=/overhead
    python3 "$HERE/scripts/robots.py" params "$ROBOT" "$WS/hdm_node/config/hdm.yaml" "$CONFIG" || exit 1
    ROUTE="${ROUTE:-left@2}"; MAX_S="${MAX_S:-150}" ;;
  hospital)
    [[ $CAMERA == 1 ]] && REC_ARGS+=(--camera) && GUI_CONFIG="$HERE/gui/camera_view.config"
    [[ $SENSOR == csi || $SENSOR == hybrid ]] && REC_ARGS+=(--csi --no-lines) && GUI_CONFIG="$HERE/gui/csi_view.config"
    if [[ $LANES == hospital ]]; then REC_ARGS+=(--hospital-lanes); elif [[ $YELLOW == 1 ]]; then REC_ARGS+=(--yellow-line); fi
    [[ -n ${SEED:-} ]] && REC_ARGS+=(--seed "$SEED")   # repeated runs: people and start randomized
    python3 "$HERE/scripts/hospital_world.py" --out "$WORLD" --json "$OUT/world.json" "${REC_ARGS[@]}" || exit 1
    CONFIG="$OUT/params.yaml"; CAM_TOPIC=/chase
    python3 "$HERE/scripts/robots.py" params "$ROBOT" "$WS/hdm_node/config/hospital.yaml" "$CONFIG" || exit 1
    MAX_S="${MAX_S:-1200}"; STILL=12      # route comes from hospital.yaml unless --route is given
    # hospital lanes: the going lane's centre is 2 m from the left edge (alpha 0.4 of 5 m)
    [[ $LANES == hospital && -z ${LANE_ALPHA:-} ]] && LANE_ALPHA=0.4
    if [[ -n ${LANE_ALPHA:-} ]]; then   # test: drive elsewhere across the walkway (0.35 = left cart lane)
      python3 -c "import sys, yaml; p = yaml.safe_load(open(sys.argv[1])); p['lane']['alpha'] = float(sys.argv[2]); p['lane']['c_max'] = 4.0; yaml.safe_dump(p, open(sys.argv[1], 'w'), sort_keys=False)" "$CONFIG" "$LANE_ALPHA" || exit 1
    fi
    if [[ $SENSOR == hybrid && ${LANE_CORRECT:-1} == 1 ]]; then   # camera steers back into the lane
      python3 -c "import sys, yaml; p = yaml.safe_load(open(sys.argv[1])); p['lane_correction'] = dict(enabled=True); yaml.safe_dump(p, open(sys.argv[1], 'w'), sort_keys=False)" "$CONFIG" || exit 1
    fi
    if [[ $SENSOR == csi ]]; then
      # camera points carry no LiDAR rings: the drop-off check keeps only "ground steps down"
      python3 -c "import sys, yaml; p = yaml.safe_load(open(sys.argv[1])); p['ground']['beam_angles_deg'] = []; yaml.safe_dump(p, open(sys.argv[1], 'w'), sort_keys=False)" "$CONFIG" || exit 1
    fi
    if [[ $ROUNDTRIP == 1 && -z $ROUTE ]]; then
      ROUTE="$(python3 -c "import sys; sys.path.insert(0, '$HERE/scripts'); import hospital_site as H; print(H.round_trip_string())")"
      MAX_S="${MAX_S_RT:-2600}"
    fi ;;
  *) echo "unknown world $WORLD_NAME (campus | hospital)"; exit 1 ;;
esac

(cd "$WS" && cargo build --release -q -p hdm_node) || exit 1

pids=()
cleanup() {
  kill "${pids[@]}" 2>/dev/null
  pkill -f "gz sim.*$WORLD" 2>/dev/null
  # gz sim sometimes ignores SIGTERM; escalate instead of waiting forever
  for _ in $(seq 20); do
    alive=0
    for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [[ $alive == 0 ]] && break
    sleep 0.5
  done
  kill -9 "${pids[@]}" 2>/dev/null
  pkill -9 -f "gz sim.*$WORLD" 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT INT TERM

if [[ $GUI == 1 ]]; then
  QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}" gz sim -r ${GZ_VERBOSE:+-v $GZ_VERBOSE} "$WORLD" --gui-config "$GUI_CONFIG" > "$OUT/gz.log" 2>&1 &
else
  gz sim -s -r "$WORLD" > "$OUT/gz.log" 2>&1 &
fi
pids+=($!)

BRIDGE=(
  "/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked"
  "/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry"
  "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist"
  "/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry"
)
# Gazebo renders a camera only when something subscribes; the bridge is that subscriber.
[[ $RECORD == 1 ]] && BRIDGE+=("$CAM_TOPIC@sensor_msgs/msg/Image[gz.msgs.Image")
[[ $SENSOR == csi || $SENSOR == hybrid ]] && BRIDGE+=("/csi/image@sensor_msgs/msg/Image[gz.msgs.Image")
/opt/ros/jazzy/lib/ros_gz_bridge/parameter_bridge "${BRIDGE[@]}" > "$OUT/bridge.log" 2>&1 &
pids+=($!)

if [[ $GUI == 1 ]]; then
  echo "Waiting ${GUI_DELAY:-10} s for the Gazebo window before the robot starts..."
  sleep "${GUI_DELAY:-10}"
  # camera follows the robot from behind and above
  gz service -s /gui/follow/offset --reqtype gz.msgs.Vector3d --reptype gz.msgs.Boolean --timeout 3000 --req 'x: -7, y: 0, z: 5' > /dev/null 2>&1
  gz service -s /gui/follow --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean --timeout 3000 --req 'data: "amr"' > /dev/null 2>&1
fi
POINTS=/lidar/points
if [[ $SENSOR == csi || $SENSOR == hybrid ]]; then
  [[ $SENSOR == csi ]] && POINTS=/csi/points
  if [[ -n ${CAMLANE_PY:-} || -n ${CAMLANE_SAVE:-} ]]; then   # Python version (debug, saves frames)
    CAMLANE_SAVE="${CAMLANE_SAVE:-}" python3 "$HERE/camera_lane/camera_lane.py" > "$OUT/camera_lane.log" 2>&1 &
  else                                                         # Rust node (what runs on the Pi 5)
    (cd "$WS" && cargo build --release -q -p hdm_node) || exit 1
    "$WS/target/release/camera_lane_node" --ros-args -p camera_config:="$HERE/camera_lane/config/gazebo_csi.yaml" \
      -p mode:="${CAMLANE_MODE:-$([[ $YELLOW == 1 ]] && echo adaptive || echo gazebo)}" > "$OUT/camera_lane.log" 2>&1 &
  fi
  pids+=($!)
  if [[ $SENSOR == hybrid ]]; then
    # camera lane monitor: judges the lane, does not steer (the LiDAR drives)
    LANE_CONFIG="${LANE_CONFIG:-$OUT/lane_monitor.yaml}"
    if [[ ! -f $LANE_CONFIG ]]; then
      # Gazebo walkway: the kept lane has the walkway edge on its left and the yellow line on its right
      python3 -c "import sys, yaml; r = yaml.safe_load(open(sys.argv[1]))['robot']; e = sys.argv[3]
kinds = dict(kept=('edge', 'paint'), hospital=('solid', 'dashed'), any=('any', 'any'))[e]
yaml.safe_dump(dict(half_width=round(r['width'] / 2, 3), expect_left=kinds[0], expect_right=kinds[1]), open(sys.argv[2], 'w'))" \
        "$CONFIG" "$LANE_CONFIG" "${LANE_EXPECT:-$([[ $LANES == hospital ]] && echo hospital || echo kept)}" || exit 1
    fi
    "$WS/target/release/lane_monitor_node" --ros-args -p config:="$LANE_CONFIG" -p points_topic:=/csi/points -p odom_topic:=/odom \
      -p frame_x:="$(python3 -c "import yaml; print(float(yaml.safe_load(open('$HERE/camera_lane/config/gazebo_csi.yaml'))['frame_x']))")" \
      -p csv:="$OUT/lane.csv" -p gt_topic:=/ground_truth > "$OUT/lane_monitor.log" 2>&1 &
    pids+=($!)
  fi
  if [[ -n ${CAMLANE_FRAMES:-} ]]; then   # also save the camera frames (every 5th, PNG) for replay
    python3 "$HERE/camera_lane/save_frames.py" "$CAMLANE_FRAMES" > "$OUT/save_frames.log" 2>&1 &
    pids+=($!)
  fi
fi
NODE_ARGS=(-p config_file:="$CONFIG" -p points_topic:="$POINTS" -p odom_topic:=/odom -p cmd_topic:=/cmd_vel)
[[ -n $ROUTE ]] && NODE_ARGS+=(-p route:="$ROUTE")
RCUTILS_LOGGING_BUFFERED_STREAM=0 "$WS/target/release/hdm_node" --ros-args "${NODE_ARGS[@]}" > "$OUT/node.log" 2>&1 &
pids+=($!)

echo "Running (output: $OUT). Ctrl+C to stop."
REC_PID=""
if [[ $RECORD == 1 && $WORLD_NAME == hospital ]]; then
  # 3D LiDAR clouds (1 per second) for render_lidar3d.py
  python3 "$HERE/scripts/record_cloud.py" "$OUT/clouds.npz" --rate 1.0 --seconds 100000 > "$OUT/recorder.log" 2>&1 &
  REC_PID=$!
fi
python3 "$HERE/scripts/monitor.py" --csv "$OUT/run.csv" --seconds "$MAX_S" --still "$STILL"
if [[ -n $REC_PID ]]; then
  kill -INT "$REC_PID"; wait "$REC_PID" 2>/dev/null
  python3 "$HERE/scripts/render_lidar3d.py" "$OUT/clouds.npz" "$OUT/lidar3d.mp4" --robot "$ROBOT" --fps 12 2>/dev/null
fi
if [[ $WORLD_NAME == hospital ]]; then
  python3 "$HERE/scripts/plot_site_run.py" "$OUT/run.csv" "$OUT/trajectory.png" --odom --robot "$ROBOT" --title "Gazebo · หุ่น $ROBOT" \
    --video "$OUT/replay_2d.mp4" 2>/dev/null
else
  python3 "$HERE/scripts/plot_run.py" "$OUT/run.csv" "$OUT/trajectory.png"
fi
if [[ $GUI == 1 ]]; then
  echo "Run finished. Close the Gazebo window (or Ctrl+C) to exit."
  wait "${pids[0]}" 2>/dev/null
fi

if [[ $RECORD == 1 ]] && ls "$OUT"/frames/*.png >/dev/null 2>&1; then
  # Gazebo names frames overhead_1, overhead_10, ... : order them by number.
  python3 - "$OUT" <<'PY'
import os, re, sys
out = sys.argv[1]; src = os.path.join(out, "frames"); seq = os.path.join(out, "seq")
os.makedirs(seq, exist_ok=True)
files = sorted(os.listdir(src), key=lambda f: int(re.findall(r"(\d+)\.png$", f)[0]))
for i, f in enumerate(files):
    dst = os.path.join(seq, f"{i:05d}.png")
    if not os.path.exists(dst):
        os.symlink(os.path.join(src, f), dst)
PY
  if [[ $WORLD_NAME == hospital ]]; then
    # chase camera saves 3 frames per sim second; 24 fps = 8x speed
    ffmpeg -loglevel error -y -framerate 24 -i "$OUT/seq/%05d.png" \
      -c:v libx264 -crf 22 -pix_fmt yuv420p "$OUT/video.mp4" && echo "wrote $OUT/video.mp4 (8x speed)"
  else
    ffmpeg -loglevel error -y -framerate 12 -i "$OUT/seq/%05d.png" \
      -vf "scale=1280:-2" -c:v libx264 -crf 20 -pix_fmt yuv420p "$OUT/video.mp4" && echo "wrote $OUT/video.mp4 (3x speed)"
    ffmpeg -loglevel error -y -framerate 12 -i "$OUT/seq/%05d.png" \
      -vf "fps=8,scale=960:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse" "$OUT/video.gif" && echo "wrote $OUT/video.gif"
  fi
fi
