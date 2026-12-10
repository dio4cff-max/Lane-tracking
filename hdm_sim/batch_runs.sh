#!/usr/bin/env bash
# Repeated Gazebo runs of one scenario with different seeds (people moved, start jittered:
# hospital_world.py --seed), for statistics in the paper.
#   ./batch_runs.sh NAME N [FIRST_SEED] -- [run_sim.sh options]      e.g.
#   LANE_ALPHA=0.47 ./batch_runs.sh online 5 -- --world hospital --sensor hybrid --yellow
# -> runs/batch/NAME/seed_K (one run_sim.sh output each), then summarize_batch.py runs/batch/NAME
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NAME="$1"; N="$2"; shift 2; FIRST=1
if [[ -n ${1:-} && ${1:-} != -- ]]; then FIRST="$1"; shift; fi
[[ ${1:-} == -- ]] && shift
D="$HERE/runs/batch/$NAME"; mkdir -p "$D"
for ((k = FIRST; k < FIRST + N; k++)); do
  out="$D/seed_$k"
  [[ -f $out/lane.csv && -f $out/run.csv ]] && { echo "seed $k: done before"; continue; }
  rm -rf "$out"
  SEED=$k timeout "${RUN_TIMEOUT:-1800}" "$HERE/run_sim.sh" "$@" --out "$out" > "$D/seed_$k.out" 2>&1
  # wait for this Gazebo to be gone before the next one ([g]: not this script's own command line)
  for i in $(seq 1 60); do pgrep -f "[g]z sim -s" > /dev/null || break; sleep 2; done
  echo "seed $k: $(grep FINAL "$D/seed_$k.out" || echo 'no FINAL line')"
done
python3 "$HERE/summarize_batch.py" "$D"
