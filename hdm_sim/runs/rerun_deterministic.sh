#!/usr/bin/env bash
# Re-run every run set the paper's numbers come from, after hdm_core switched to ordered
# maps (2026-11-28): with std's HashMap two runs of the same seed could differ. The old
# folders are moved to _nondet_2026-11-28/ (kept, not deleted). Same commands, seeds and
# settings as the original runs. The development-history sets (dr_medium_L1, dr2_*, dr3_*)
# are older code versions and are not re-run.
set -u
cd "$(dirname "$0")/../.." || exit 1
R=hdm_sim/runs
OLD=$R/_nondet_2026-11-28
W=hdm_sim/worlds/hospital_walkway.json
L16="16,-15,15,0.2,0.45"
BIN=target/release/examples/site_dr
T=${THREADS:-12}
mkdir -p "$OLD/ablation" "$OLD/cmaes"

keep() { # move an old result folder out of the way
  [ -e "$R/$1" ] && [ ! -e "$OLD/$1" ] && mv "$R/$1" "$OLD/$1"
  mkdir -p "$R/$1"
}
run() { # name, env..., params
  local name=$1; shift
  keep "$name"
  echo "=== $name start $(date +%T)"
  env "$@" RUNS=60 THREADS=$T LEVEL=1 SEED=1 "$BIN" "$W" "$PARAMS" "$R/$name" 2>"$R/$name/log.txt" | tail -1
}

for r in medium cart; do
  PARAMS=$R/robots_rust/params_$r.yaml run dr4_$r LIDAR="$(python3 hdm_sim/scripts/robots.py lidar $r)"
done
for b in loc odom; do
  PARAMS=$R/robots_rust/params_medium.yaml run ablation/baseline_$b BASELINE=$b LIDAR="$L16"
done
for a in no_lidar_odo no_low_memory no_mount_offset no_map_distance no_turn_giveup; do
  PARAMS=$R/ablation/$a.yaml run ablation/$a LIDAR="$L16"
done
PARAMS=$R/cmaes/best.yaml run cmaes/test_best LIDAR="$L16"
PARAMS=$R/robots_rust/params_medium.yaml run laneview LANEVIEW=1 LIDAR="$L16"
echo "ALL DONE $(date +%T)"
