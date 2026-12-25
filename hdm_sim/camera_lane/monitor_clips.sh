#!/usr/bin/env bash
# Lane monitor (Rust: hdm_core camera + lane_monitor, as on the robot) on the hospital clips.
#   ./monitor_clips.sh OUT_DIR [MODEL.bin] [MONITOR.yaml]    -> OUT_DIR/<clip>.csv
# Clips: data/site_video, or set CLIPS_DIR (local only: they show people).
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; WS="$HERE/../.."
OUT="$1"; MODEL="${2:-$HERE/../runs/seg_cnn_full/seg_model.bin}"; MON="${3:-}"
CLIPS="${CLIPS_DIR:-$WS/data/site_video}"
mkdir -p "$OUT"
(cd "$WS" && cargo build -q --release --offline -p hdm_core --example lane_monitor_clip)
for c in IMG_0596 IMG_0602 IMG_0606 IMG_0607; do
  f="$CLIPS/$c.MOV"; [[ -f $f ]] || continue
  ffmpeg -loglevel error -i "$f" -vf fps=5,scale=960:540 -f rawvideo -pix_fmt bgr24 - \
    | nice "$WS/target/release/examples/lane_monitor_clip" "$HERE/config/iphone15_ultrawide.yaml" "cnn=$MODEL" 960 540 5 "$OUT/$c.csv" $MON
done
