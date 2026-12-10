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
- Per-world results used in the paper: `hdm_sim/runs/dr6/**/runs.csv`.

Deployment default: `hdm_node/config/hospital.yaml` sets `ground.tol: 0.02` (better on low curbs).
The paper's tables used the code default 0.05; the parameter files under `hdm_sim/runs/` do not set it.

Not included: the site videos, video frames and the CNN training set (recorded at a hospital that
asked not to be named), and the trained CNN weights.
