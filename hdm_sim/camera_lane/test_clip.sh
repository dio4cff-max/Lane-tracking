#!/usr/bin/env bash
# Test a recorded clip in one command.
#   ./test_clip.sh CLIP.MOV [--height 0.80] [--pitch 15] [--hfov 104] [--start S --end S]
#   ./test_clip.sh --all            # every clip in hdm_ws/data/site_video not processed yet
# Uses config/iphone15_ultrawide.yaml (with iphone15_calib.yaml if you made one). Results go to
# hdm_ws/hdm_sim/runs/clips/<clip name>/ : overlay.mp4, lane.csv, lane.png, report.txt.
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="$HERE/../../data/site_video"; OUTROOT="$HERE/../runs/clips"
CFG="${CAMCFG:-$HERE/config/iphone15_ultrawide.yaml}"
run_one() {
  local clip="$1"; shift
  local name; name="$(basename "${clip%.*}")"
  local out="$OUTROOT/$name"; mkdir -p "$out"
  echo "=== $name"
  python3 "$HERE/process_video.py" "$clip" --config "$CFG" --out "$out" "$@" | tee "$out/report.txt"
  echo "    -> $out/overlay.mp4  (and lane.png, lane.csv)"
}
if [[ "$1" == "--all" ]]; then
  shift
  shopt -s nullglob nocaseglob
  for c in "$DATA"/*.mov "$DATA"/*.mp4; do
    [[ -f "$OUTROOT/$(basename "${c%.*}")/overlay.mp4" ]] && continue
    run_one "$c" "$@"
  done
else
  [[ -z "$1" ]] && { sed -n 2,7p "$0"; exit 1; }
  run_one "$@"
fi
