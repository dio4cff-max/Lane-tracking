# hdm — Human-like Driving Model node (ROS 2 + Rust + 3D LiDAR)

A ROS 2 node that drives an AMR in one lane of the covered walkways between hospital buildings, without a metric map. The 3D LiDAR drives; a camera watches the painted lane and can push the robot back when it drifts. This is the code for the paper "LiDAR Drives, a Camera Watches the Lane: Map-Light Lane Keeping for Hospital Delivery Robots on Covered Walkways" (ICAIIC 2027). To rerun its simulations, see [REPRODUCE.md](REPRODUCE.md); for the camera, see [hdm_sim/camera_lane](hdm_sim/camera_lane/README.md).

The LiDAR node does not use the floor paint. It drives the way a person drives on an unmarked road:

1. **Look only at what matters for driving.** An attention corridor ahead whose length grows with speed (L = v·T + d₀), plus a height band measured from the *local* ground, so ramps work.
2. **Read the path edges itself.** It finds the left and right edges (building wall, curb), measures the width w, and drives at **the centre of the kept half**: `y_ref = kept edge − clamp(α·w, c_min, c_max)` with α = 0.25 by default (`hdm.yaml`) and α = 0.35 on the paper's hospital walkway (`hospital.yaml`). Paths that are wider on one side are handled automatically.
3. **Decide like a driver.**
   - Steering: two-point model (Salvucci & Gray 2004).
   - Braking: tau, time-to-contact (Lee 1976).
   - Slowing and passing: Driver's Risk Field (Kolekar et al. 2020).
4. **Re-check every scan.** It predicts the edge from odometry and compares it with what it measures. A missing edge or a mismatch lowers confidence, and the robot slows down.

Safety features built in:
- **Drop-off check** for curbs and stairs going down.
- **Rain/dust filtering.**
- A **watchdog** that stops the robot if scans stop arriving.

## Simulation videos (Gazebo)

- [media/1_sim_lidar_pointcloud.mp4](media/1_sim_lidar_pointcloud.mp4): the 3D LiDAR point clouds the node receives (cart robot, round trip). Grey = floor, orange = curbs and low obstacles, blue/purple = pillars, roof and people.
- [media/2_sim_camera_lane_monitor.mp4](media/2_sim_camera_lane_monitor.mp4): the forward camera through the lane monitor (CNN paint in orange, tracked lines in yellow, walkway edges in red/cyan, robot width in white, lane state top left).
- [media/3_sim_camera_and_lidar.mp4](media/3_sim_camera_and_lidar.mp4): camera and LiDAR recorded at the same time, side by side (medium robot).

- [media/4_sim_out_of_lane_clips.mp4](media/4_sim_out_of_lane_clips.mp4): the moments in two Gazebo runs when the lane monitor reported near boundary, out of lane or wrong lane (mostly in turns).
- [media/5_failed_worlds.png](media/5_failed_worlds.png): the 17 failed worlds of the full method in the randomized simulator (6 off route, 11 stuck), each zoomed on where it failed.
- [media/6_collisions_non_yielding.png](media/6_collisions_non_yielding.png): the 11 collisions with people who never stop or step aside.
- [media/7_sim_collision_camera_and_lidar.mp4](media/7_sim_collision_camera_and_lidar.mp4): a person who never stops or steps aside walks into the robot (medium robot, straight after turn 3). Camera and LiDAR side by side; the robot slows from 0.75 to 0.40 m/s and starts to steer around, but contact still happens.
- [media/8_sim_passing_person_camera_and_lidar.mp4](media/8_sim_passing_person_camera_and_lidar.mp4): the robot passes a person standing in its lane (medium robot, straight after turn 3). It slows to 0.38 m/s, moves about 1 m into the next lane, passes and returns, with no contact. The camera monitor reports near boundary and out of lane while it is beside the person, as it should.
- [media/9_sim_oncoming_lane_person_camera_and_lidar.mp4](media/9_sim_oncoming_lane_person_camera_and_lidar.mp4): the robot meets a person standing in the oncoming lane (medium robot, straight after turn 5). The person is outside the robot's lane, so it keeps its lane and speed (about 0.79 m/s) and passes about 1 m from the person's centre.
- [media/10_sim_camera_correction_off_vs_on.mp4](media/10_sim_camera_correction_off_vs_on.mp4): the camera correcting the robot. The LiDAR lane centre is set 0.75 m too far left (the paper's drift test). Left: correction off, the robot stays over the solid line. Right: correction on, the camera's `/lane_status` makes the driver shift its lane centre by b = -0.74 m and the robot returns to its lane. The panel shows what is sent: camera state and lane centre s, bias b, and `/cmd_vel` (v, wz). The values every 0.2 s are in [10_values_correction_on.csv](media/10_values_correction_on.csv) and [10_values_correction_off.csv](media/10_values_correction_off.csv).
- [media/11_drift_batch_correction_off_vs_on.png](media/11_drift_batch_correction_off_vs_on.png): the same test over the paper's 5 seeds per condition; time out of lane on straight legs 84.4% without correction, 8.7% with it.

All of these are simulated. Videos from the real site are not published.

## Layout

```
hdm_ws/
├── hdm_core/            # ROS-free library: all the logic (testable without a robot)
│   ├── src/
│   │   ├── pipeline.rs  # Hdm: begin_scan → ingest → process_scan (10 Hz), control_tick (50 Hz)
│   │   ├── level.rs     # remove chassis pitch/roll using ground behind the robot
│   │   ├── ground.rs    # local ground on a polar grid + drop-off check
│   │   ├── denoise.rs   # voxel outlier removal (rain)
│   │   ├── free_space.rs# r(θ)
│   │   ├── edges.rs     # left/right edges: RANSAC + odometry prediction + hold
│   │   ├── reference.rs # centre-of-kept-half rule
│   │   ├── junction.rs  # openings between buildings + route "left@2;right@1"
│   │   ├── two_point.rs # steering
│   │   ├── tau.rs       # braking
│   │   ├── drf.rs       # risk field: speed + passing decision
│   │   ├── recheck.rs   # predicted vs measured edge → confidence
│   │   ├── config.rs    # every parameter, with defaults
│   │   └── sim.rs       # ray-cast LiDAR world + 7 test scenes
│   ├── tests/scenarios.rs   # closed-loop acceptance tests
│   └── examples/            # sim (summary), debug_scene, bench
├── hdm_sim/             # Gazebo Harmonic test: hospital campus world + robot with 16-beam 3D LiDAR
│   ├── run_sim.sh       # world + ros_gz_bridge + hdm_node + logger (+ overhead video)
│   ├── worlds/hospital.sdf
│   └── scripts/         # campus.py (geometry), make_world.py, monitor.py, plot_run.py
└── hdm_node/            # ROS 2 wrapper (r2r)
    ├── src/main.rs
    ├── examples/ros_sim.rs  # fake LiDAR + odometry over real ROS 2 topics
    ├── config/hdm.yaml      # all parameters with defaults
    └── package.xml          # for colcon-ros-cargo (optional)
```

## Build

```bash
source /opt/ros/jazzy/setup.bash
cd hdm_ws
cargo build --release
```

`.cargo/config.toml` already sets the variables r2r needs: limited message packages, libclang path, and a path to `stdbool.h`. If bindgen still cannot find `stdbool.h`, install `libclang-dev`.

Testing the logic alone needs no ROS:

```bash
cargo test -p hdm_core --release
```

## Run

```bash
source /opt/ros/jazzy/setup.bash
./target/release/hdm_node --ros-args \
  -p config_file:=$PWD/hdm_node/config/hdm.yaml \
  -p route:="left@2" \
  -p points_topic:=/points -p odom_topic:=/odom -p cmd_topic:=/cmd_vel
```

| Topic | Type | Notes |
|---|---|---|
| `/points` (sub) | sensor_msgs/PointCloud2 | needs FLOAT32 x, y, z fields; organized or unorganized |
| `/odom` (sub) | nav_msgs/Odometry | pose + linear.x |
| `/cmd_vel` (pub) | geometry_msgs/Twist | published at `control_hz` (default 50 Hz) |
| `/hdm/state` (pub) | std_msgs/String | JSON: mode, edges, width, risk, tau, drop, confidence, proc_ms … |
| `/hdm/markers` (pub) | visualization_msgs/MarkerArray | edges (blue), reference (yellow), near/far points, status text |

**Try it without a robot** (two terminals, ROS sourced in both):

```bash
./target/release/hdm_node --ros-args -p route:=left@2
./target/release/examples/ros_sim junction_left2 50
```

Settings to change first in `config/hdm.yaml`:
- `mount`: the LiDAR position on the robot. `z` is its height above the ground.
- `ground.beam_angles_deg`: the beam angles of the LiDAR model you use.
- `robot`: size and speed limits.
- `lane.side`: `left` or `right`.
- `lane.alpha`, `lane.clearance`, `lane.c_max`: how far to keep from the edge.

Misspelled keys are rejected with an error instead of being silently ignored.

## Gazebo test (hdm_sim)

The world is a hospital campus. The robot drives along a 4 m walkway with a building on the left and a curb on the right, and passes these in order:
1. A cart parked against the right curb.
2. A doorway niche on the left, which must not count as an opening.
3. A wheelchair standing in the left lane.
4. Opening 1, a side lane.
5. A section where the walkway widens on the right.
6. Opening 2, where the route `left@2` turns in.
7. A person standing in the middle of the side lane.

The robot carries a 16-beam LiDAR (`gpu_lidar`) on a diff-drive base.

```bash
cd hdm_ws/hdm_sim
./run_sim.sh --gui                 # opens the Gazebo window and runs the whole route live
./run_sim.sh --record              # headless; saves frames from an overhead camera → video.mp4
./run_sim.sh --gui --route left@1  # try another route
./run_sim.sh --world hospital --roundtrip --gui --robot cart   # there and back on the hospital route
./run_sim.sh --world hospital --gui --camera   # adds a front RGB-D camera (image + depth panes); still drives on the LiDAR
```

Do not run heavy batches while Gazebo is open: the node stops when no scan arrives for 0.5 s,
and a busy CPU makes the robot stop and go.

**Camera in the randomized simulator.** `site_dr` takes `SENSOR=lidar|camera|fusion`
(`hdm_core/examples/common/camera.rs`: a parametric forward stereo camera with walkway-edge
segmentation; its parameters are assumptions). Results on the 60 test worlds:
`hdm_sim/runs/sensor_compare/report.md`.

Each run writes `runs/<time>/` containing `run.csv`, `trajectory.png` (map with the path coloured by speed), the logs, and `video.mp4` if you recorded.

Results of the full route in Gazebo, one run, headless, about 60 s:

| | |
|---|---|
| Keep left before opening 2 | lateral RMSE 0.012 m against y = 0.80 |
| Passing the wheelchair | clearance 0.57 m, then returns to the left lane |
| Doorway niche, opening 1, opening 2 | niche ignored, both openings counted, turns into opening 2 |
| Person in the side lane | tau braking, stops 0.54 m short (target 0.5 m) |
| Max deceleration | 0.80 m/s² (no emergency stop) |
| Processing time | 0.93 ms per scan on average, 1.9 ms max |

To watch the LiDAR in the Gazebo window: ⋮ (top right) → **Visualize Lidar** → choose the topic `/lidar`.
To follow the robot: right-click the orange robot → **Follow**.

## Current results (simulation)

`cargo test -p hdm_core --release` passes 58 unit tests and 8 closed-loop scenes; seven of them (4 m path, keep left, 1 m/s):

| Scene | Result |
|---|---|
| straight | lateral RMSE 0.003 m at the centre of the left half (y = 0.80) |
| widening (right side opens to 5.4 m) | moves to y = 0.45 ahead of the widening and back afterwards, RMSE < 0.08 m |
| parked cart at the right edge | edge not pulled in, max deviation < 0.06 m |
| person blocking a 2 m path | stops 0.51 m before the person, max decel 0.93 m/s² |
| wheelchair in the left lane | passes on the right with 0.42 m clearance, returns left |
| curb drop of 0.15 m | stops with the front 0.32 m before the edge |
| route `left@2` | ignores a doorway niche, turns into the 2nd opening, stops 0.56 m before a person inside it |

Speed: about 2 ms per scan for about 23k points (Ryzen 5 5600H, one thread). This has not been measured on a Pi 5 or Jetson Nano.

The simulated robot follows commands exactly; there is no slip, latency or sensor tilt. Every number above is from simulation only.

## Known limits / next steps

- **IMU not used yet.** Pitch on ramps is handled only by the local ground estimate. GNSS is not used.
- **"Person" detection is a height heuristic** (cluster 1.2–2.1 m tall); replace it with a real classifier (O2).
- **Turning at an opening is a fixed-radius manoeuvre**, not a planned path.
- **Gains are not tuned on a real robot:** two-point gains, tau, DRF. Tune them with SafeOpt, or learn them from human drivers with IRL (R1).
- **Not a certified safety system.** The robot still needs a hardware e-stop and safety-rated sensors to run near patients.

## Licence

Apache-2.0, see [LICENSE](LICENSE).
