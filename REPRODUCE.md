# Reproducing the paper's randomized-simulator results

Requires Rust (stable) and, for the Gazebo runs, ROS 2 Jazzy + Gazebo Harmonic.

```bash
cargo build --release -p hdm_core --example site_dr
B=target/release/examples/site_dr
W=hdm_sim/worlds/hospital_walkway.json
P=hdm_sim/runs/robots_rust/params_medium.yaml
# full method, 60 randomized worlds of seed 1 (Table II, first row)
LEVEL=1 SEED=1 RUNS=60 LIDAR=16,-15,15,0.2,0.45 $B $W $P out/full
```

- Every configuration of Table II: `hdm_sim/runs/rerun_all_lv.sh` (Rust part) and
  `hdm_sim/runs/dr6/review/run_review.sh` (driver-model ablations, non-yielding people).
- Options: `BASELINE=loc|odom`, `SEED=2`, `NO_YIELD=1`, `NO_PILLARS=1`, `SENSOR=camera|fusion`,
  `MOUNT_DY`, `MOUNT_DYAW`; parameter files under `hdm_sim/runs/` (ablation, curb_tol, cmaes, ...).
- Per-world results used in the paper: `hdm_sim/runs/dr6/**/runs.csv` and, for the tuned
  comparisons, `hdm_sim/runs/cr_tune/test/*/runs.csv`.

## Tuned comparisons (pure pursuit)

`hdm_sim/runs/cr_tune/tune.py [output folder]` tunes pure pursuit on 24 worlds of seed 7, as the
steering rule in our node (15 settings) and in the `BASELINE=loc` follower (20 settings), then runs
the chosen settings once on the test worlds. It takes about 2.5 hours on a Ryzen 5 5600H (11 threads).
Every tuning run, the choice (`best.json`) and the test runs are in the same folder.

```bash
# tuned map follower, test seed 1 (58/60)
BASELINE=loc BL_LOOK=1.0 BL_WAIT=3 BL_LEN=5 BL_MARGIN=0.05 BL_STOP=0.8 \
  LEVEL=1 SEED=1 RUNS=60 LIDAR=16,-15,15,0.2,0.45 $B $W $P out/bl_tuned
# tuned pure pursuit in our node, test seed 1 (40/60)
LEVEL=1 SEED=1 RUNS=60 LIDAR=16,-15,15,0.2,0.45 $B $W hdm_sim/runs/cr_tune/pp_best.yaml out/pp_tuned
# statistics against the full method (success, exact McNemar, paired intervals)
python3 hdm_sim/runs/cr_tune/baseline_stats.py
python3 hdm_sim/runs/cr_tune/newcombe_check.py dr6/curb_tol/tol_02 dr6/confirm_seed2/tol_02
```

With the defaults (`BL_*` unset, no `pp_look`/`pp_gain`) both comparisons are the untuned ones.
The `lane_med` and `lane_p95` columns in `dr6/` were measured to the nearest 0.25 m sample of the lane
line; the code now measures to the line itself, so new runs give smaller values there.

Deployment default: `hdm_node/config/hospital.yaml` sets `ground.tol: 0.02` (better on low curbs).
The paper's tables used the code default 0.05; the parameter files under `hdm_sim/runs/` do not set it.

Not included: the site videos, video frames and the CNN training set (recorded at a hospital that
asked not to be named), and the trained CNN weights.
