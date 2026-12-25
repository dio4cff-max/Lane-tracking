//! Domain-randomized batch runs on the hospital site (closed loop, Rust ray-cast LiDAR).
//!
//! ```text
//! RUNS=100 SEED=1 THREADS=6 LIDAR="16,-15,15,0.2,0.45" LEVEL=1.0 \
//!   cargo run --release -p hdm_core --example site_dr -- world.json params.yaml OUT_DIR
//! ```
//! Each run draws a new world, sensor, odometry and drive (see [`Dr::draw`]); the node
//! itself always gets the *nominal* parameters, as on a real robot whose true values
//! are not known exactly. `LEVEL` scales every randomization range (0 = nominal, 1 = default
//! ranges, 2 = twice as wide). Writes `OUT_DIR/runs.csv` (one row per run) and
//! `OUT_DIR/traj_NNNN.csv` for every failed run.
//!
//! `NODE` picks what runs the pipeline:
//! - `pc` (default): `Hdm` on the PC, fed the simulated points directly.
//! - `rays`: `Hdm` on the PC, fed what a spinning sensor sends: a 1 mm range per beam and
//!   azimuth step, decoded with the calibration table. The mount tilt is then a tilt of
//!   the rays, dropped points are missing ranges and spurious points become ranges on
//!   the nearest ray. The reference for `hil`.
//! - `hil`: the same data goes over UART to the ESP32-S3 HIL firmware, which returns the
//!   commands (`HIL_PORT`, `HIL_MODE=lockstep|realtime`, `HIL_CORES=1|2`; `THREADS=1`).
//!   Lockstep also runs the PC copy on the same bytes and counts differences. Writes
//!   `OUT_DIR/hil_NNNN.txt` per run.
//!
//! `AZ` sets the azimuth step in degrees (default 0.4; the board takes 1.0 or coarser).
//!
//! `SENSOR` picks what the node sees (NODE=pc only): `lidar` (default, unchanged), `camera`
//! (a forward stereo camera with walkway segmentation, `common/camera.rs`, instead of the
//! LiDAR) or `fusion` (LiDAR plus the camera's walkway edge). The camera has its own random
//! numbers, so the worlds and the LiDAR data are the same in all three. Writes `camera.csv`.
//!
//! `MOUNT_DY` (m, left) and `MOUNT_DYAW` (deg, counter-clockwise) move/turn the simulated LiDAR
//! away from where the node's params say it is (a mis-installed sensor). Fixed for all worlds,
//! no random draw, so 0/0 (default) gives the same runs as before. NODE=pc only.
#[path = "common/camera.rs"]
mod camera;
#[path = "common/mono_camera.rs"]
mod mono_camera;
#[path = "common/hil_link.rs"]
mod hil_link;

use hdm_core::sim::{Lidar, Wall, World};
use hdm_core::types::wrap_angle;
use hdm_core::{Hdm, Params, Point3, Pose2};
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(serde::Deserialize, Clone)]
struct BoxJ { cx: f32, cy: f32, yaw: f32, sx: f32, sy: f32, z0: f32, z1: f32, k: String }
#[derive(serde::Deserialize)]
struct Site { start: (f32, f32, f32), boxes: Vec<BoxJ>, centerline: Vec<(f32, f32)>, goal: (f32, f32), lane_offset: f32 }

// ---------- random numbers ----------
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn u(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
    fn range(&mut self, a: f32, b: f32) -> f32 { a + (b - a) * self.u() }
    /// Symmetric: uniform in [-h, h].
    fn sym(&mut self, h: f32) -> f32 { self.range(-h, h) }
    fn normal(&mut self) -> f32 {
        let (u1, u2) = (self.u().max(1e-7), self.u());
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn chance(&mut self, p: f32) -> bool { self.u() < p }
}

// ---------- walkway geometry ----------
struct Path { pts: Vec<(f32, f32)>, s: Vec<f32>, n: Vec<(f32, f32)> }
impl Path {
    fn new(pts: Vec<(f32, f32)>) -> Path {
        let mut s = vec![0.0];
        for w in pts.windows(2) {
            s.push(s.last().unwrap() + (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1));
        }
        let n = (0..pts.len()).map(|i| {
            let (a, b) = (pts[i.saturating_sub(1)], pts[(i + 1).min(pts.len() - 1)]);
            let l = (b.0 - a.0).hypot(b.1 - a.1).max(1e-6);
            (-(b.1 - a.1) / l, (b.0 - a.0) / l)
        }).collect();
        Path { pts, s, n }
    }
    fn len(&self) -> f32 { *self.s.last().unwrap() }
    /// Point at arc length `s`, offset `d` to the left of the walking direction.
    fn at(&self, s: f32, d: f32) -> (f32, f32) {
        let s = s.clamp(0.0, self.len());
        let i = self.s.partition_point(|&v| v < s).clamp(1, self.pts.len() - 1);
        let t = (s - self.s[i - 1]) / (self.s[i] - self.s[i - 1]).max(1e-6);
        let (a, b) = (self.pts[i - 1], self.pts[i]);
        let n = self.n[i];
        (a.0 + t * (b.0 - a.0) + d * n.0, a.1 + t * (b.1 - a.1) + d * n.1)
    }
}

impl Path {
    /// Nearest point on the centre line: (arc length, signed offset to the left, heading).
    fn project(&self, x: f32, y: f32) -> (f32, f32, f32) {
        let mut best = (f32::INFINITY, 0.0, 0.0, 0.0);
        for i in 1..self.pts.len() {
            let (a, b) = (self.pts[i - 1], self.pts[i]);
            let (ex, ey) = (b.0 - a.0, b.1 - a.1);
            let l2 = (ex * ex + ey * ey).max(1e-9);
            let t = (((x - a.0) * ex + (y - a.1) * ey) / l2).clamp(0.0, 1.0);
            let (px, py) = (a.0 + t * ex, a.1 + t * ey);
            let d2 = (x - px).powi(2) + (y - py).powi(2);
            if d2 < best.0 {
                let side = (ex * (y - a.1) - ey * (x - a.0)).signum();
                best = (d2, self.s[i - 1] + t * l2.sqrt(), side * d2.sqrt(), ey.atan2(ex));
            }
        }
        (best.1, best.2, best.3)
    }
    fn yaw(&self, s: f32) -> f32 {
        let (a, b) = (self.at(s - 0.5, 0.0), self.at(s + 0.5, 0.0));
        (b.1 - a.1).atan2(b.0 - a.0)
    }
}

fn wrap(a: f32) -> f32 {
    (a + std::f32::consts::PI).rem_euclid(2.0 * std::f32::consts::PI) - std::f32::consts::PI
}

/// One lane-view sample: the robot's picture of its lane next to the truth.
/// t, s_true, d_true, head_true, straight, follow, valid, state, offset, width, heading,
/// gap_edge, gap_div, tlc (edge or divider, NaN if none), conf, passing
type LaneRow = [f32; 16];

// ---------- one randomized draw ----------
#[derive(Clone, Debug)]
struct Walker { s: f32, d: f32, speed: f32, waiting: bool, waited: f32, patience: f32, yielding: bool }

#[derive(Clone, Debug)]
struct Dr {
    curb_h: f32,
    pillar_drop: f32,
    person_jitter: f32,
    walkers: Vec<Walker>,
    lidar_noise: f32,
    dropout: f32,
    spurious: f32,
    mount_dz: f32,
    pitch_deg: f32,
    roll_deg: f32,
    odo_scale: f32,
    odo_yaw_scale: f32,
    odo_noise: f32,
    latency: f32,
    lag_tau: f32,
    speed_scale: f32,
    prior_err: f32,
}

impl Dr {
    fn draw(r: &mut Rng, lv: f32, path_len: f32) -> Dr {
        let n_walk = (r.u() * (6.0 * lv.min(1.5) + 1.0)) as usize;
        let walkers = (0..n_walk).map(|_| {
            let lane = r.u();
            // where people walk: mostly the pedestrian lanes, sometimes the cart lanes (as on site)
            let d = if lane < 0.5 { 2.0 * if r.chance(0.5) { 1.0 } else { -1.0 } }
                else if lane < 0.85 { 0.75 * if r.chance(0.5) { 1.0 } else { -1.0 } }
                else { r.sym(2.2) };
            let speed = if r.chance(0.3) { 0.0 } else { r.range(0.5, 1.3) * if r.chance(0.5) { 1.0 } else { -1.0 } };
            Walker { s: r.range(15.0, path_len - 10.0), d: d + r.sym(0.25), speed, waiting: false, waited: 0.0, patience: r.range(2.0, 8.0), yielding: false }
        }).collect();
        Dr {
            curb_h: (0.12 + r.sym(0.06 * lv)).max(0.03),
            pillar_drop: r.range(0.0, 0.3 * lv).min(0.9),
            person_jitter: 0.3 * lv,
            walkers,
            lidar_noise: 0.01 + r.range(0.0, 0.03 * lv),
            dropout: r.range(0.0, 0.15 * lv).min(0.6),
            spurious: r.range(0.0, 0.002 * lv),
            mount_dz: r.sym(0.03 * lv),
            pitch_deg: r.sym(1.5 * lv),
            roll_deg: r.sym(1.0 * lv),
            odo_scale: r.sym(0.02 * lv),
            odo_yaw_scale: r.sym(0.03 * lv),
            odo_noise: 0.005 * lv,
            latency: r.range(0.0, 0.15 * lv),
            lag_tau: 0.05 + r.range(0.0, 0.25 * lv),
            speed_scale: r.sym(0.05 * lv),
            prior_err: 1.0 * lv,
        }
    }
}

fn perturb_route(route: &str, r: &mut Rng, err: f32) -> String {
    route.split(';').map(|t| match t.split_once(':') {
        Some((a, d)) => format!("{a}:{:.1}", d.parse::<f32>().unwrap() + r.sym(err)),
        None => t.to_string(),
    }).collect::<Vec<_>>().join(";")
}

fn box_walls(b: &BoxJ, z1: f32) -> [Wall; 4] {
    let (s, c) = b.yaw.sin_cos();
    let corner = |u: f32, v: f32| (b.cx + c * u - s * v, b.cy + s * u + c * v);
    let p = [corner(-b.sx / 2.0, -b.sy / 2.0), corner(b.sx / 2.0, -b.sy / 2.0), corner(b.sx / 2.0, b.sy / 2.0), corner(-b.sx / 2.0, b.sy / 2.0)];
    std::array::from_fn(|k| Wall { x1: p[k].0, y1: p[k].1, x2: p[(k + 1) % 4].0, y2: p[(k + 1) % 4].1, z0: b.z0, z1 })
}

/// Distance from a point to a box (0 inside).
fn box_dist(px: f32, py: f32, b: &BoxJ) -> f32 {
    let (s, c) = b.yaw.sin_cos();
    let (lx, ly) = (c * (px - b.cx) + s * (py - b.cy), -s * (px - b.cx) + c * (py - b.cy));
    ((lx.abs() - b.sx / 2.0).max(0.0)).hypot((ly.abs() - b.sy / 2.0).max(0.0))
}

fn footprint(p: &Pose2, l: f32, w: f32) -> Vec<(f32, f32)> {
    let mut v = Vec::new();
    for i in 0..=6 {
        let a = -l / 2.0 + l * i as f32 / 6.0;
        v.push(p.to_world(a, w / 2.0));
        v.push(p.to_world(a, -w / 2.0));
    }
    for i in 1..4 {
        let b = -w / 2.0 + w * i as f32 / 4.0;
        v.push(p.to_world(l / 2.0, b));
        v.push(p.to_world(-l / 2.0, b));
    }
    v
}

/// Learned turn policy weights (POLICY=file.json) and how to use them.
#[derive(serde::Deserialize, Clone)]
struct PolicyJson { w1: Vec<Vec<f32>>, b1: Vec<f32>, w2: Vec<Vec<f32>>, b2: Vec<f32> }

#[derive(Clone)]
enum PolicySpec {
    /// Hand-written rule, decisions recorded (for imitation learning).
    RecordRule,
    /// MLP: greedy (evaluation) or sampled (training).
    Mlp(PolicyJson, bool),
}

struct Outcome {
    ok: bool,
    reason: &'static str,
    time: f32,
    clear_static: f32,
    clear_person: f32,
    /// robot speed when the clearance to a person was smallest
    v_at_cp: f32,
    lane_med: f32,
    lane_p95: f32,
    step: usize,
    drift: f32,
    drift_corr: f32,
    k: f32,
    min_speed_frac: f32,
    traj: Vec<(f32, f32, f32, f32, f32, f32, String, usize)>,
    lane_rows: Vec<LaneRow>,
    decisions: Vec<hdm_core::turn_policy::Decision>,
    /// NODE=hil: summary text and the per-scan log.
    hil: Option<(String, String)>,
    /// SENSOR=camera|fusion: camera parameters and blind fraction, as CSV fields.
    cam: Option<String>,
}

/// The board for `NODE=hil` (one run at a time).
static BOARD: Mutex<Option<hil_link::Board>> = Mutex::new(None);

/// Lockstep: board against the PC copy fed the same bytes.
#[derive(Default)]
struct Compare {
    scans: u32,
    scans_exact: u32,
    discrete: u32,
    ticks: u32,
    ticks_exact: u32,
    d_off: f32,
    d_v: f32,
    d_w: f32,
    first: Option<String>,
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn run_one(site: &Site, path: &Path, lane: &[(f32, f32)], base: &Params, lidar0: &Lidar, dr: &Dr, rng: &mut Rng, policy: &Option<PolicySpec>) -> Outcome {
    let (rl, rw) = (base.robot.length, base.robot.width);
    // world: curb height, missing pillars, jittered standing people
    let mut statics: Vec<BoxJ> = Vec::new();
    let mut persons: Vec<(f32, f32)> = Vec::new();
    for b in &site.boxes {
        match b.k.as_str() {
            "curb" => statics.push(BoxJ { z1: dr.curb_h, ..b.clone() }),
            // NO_PILLARS: the same draw (the random number is still taken), then every pillar removed
            "pillar" => { if !rng.chance(dr.pillar_drop) && std::env::var("NO_PILLARS").is_err() { statics.push(b.clone()); } }
            "person" => persons.push((b.cx + rng.sym(dr.person_jitter), b.cy + rng.sym(dr.person_jitter))),
            _ => statics.push(b.clone()),
        }
    }
    let mut world = World::default();
    for b in &statics {
        world.walls.extend(box_walls(b, b.z1));
    }
    let n_static = world.walls.len();
    let centres: Vec<(f32, f32, f32)> = statics.iter().map(|b| (b.cx, b.cy, 0.5 * b.sx.hypot(b.sy))).collect();
    let mut walkers = dr.walkers.clone();
    // sensor as built (true) vs as the node believes (nominal params)
    let lidar = Lidar { noise: dr.lidar_noise, mount_z: lidar0.mount_z + dr.mount_dz, ..lidar0.clone() };
    let (sp, cp) = dr.pitch_deg.to_radians().sin_cos();
    let (sr, cr) = dr.roll_deg.to_radians().sin_cos();
    // MOUNT_DY (m, to the left) / MOUNT_DYAW (deg, counter-clockwise): the LiDAR installed off-centre or
    // turned on its bracket, which the node does not know (its mount.y is 0). Fixed values, no random
    // draw, so every world is unchanged. PC node only (the ray path for NODE=rays|hil ignores them).
    let mount_dy: f32 = std::env::var("MOUNT_DY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let mount_dyaw: f32 = std::env::var("MOUNT_DYAW").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0).to_radians();
    // robot pose -> the pose to cast from, so that the sensor sits at (mount_x, mount_dy) turned by mount_dyaw
    let sensor_pose = |p: Pose2| -> Pose2 {
        if mount_dy == 0.0 && mount_dyaw == 0.0 {
            return p;
        }
        let (sx, sy) = p.to_world(lidar.mount_x, mount_dy);
        let yaw = p.yaw + mount_dyaw;
        Pose2 { x: sx - lidar.mount_x * yaw.cos(), y: sy - lidar.mount_x * yaw.sin(), yaw }
    };
    // SENSOR=camera|fusion: a forward stereo camera with walkway segmentation (common/camera.rs),
    // on the LiDAR mount. Its own random numbers, so the world and LiDAR data stay the same.
    let sensor = std::env::var("SENSOR").unwrap_or_else(|_| "lidar".into());
    let mut cam = (sensor == "camera" || sensor == "fusion").then(|| {
        let lv: f32 = std::env::var("LEVEL").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
        let mut cr = camera::CRng(rng.0 ^ 0xC0FF_EE00_CA3E_7A11);
        let cdr = camera::CamDr::draw(&mut cr, lv);
        let curbs: Vec<Wall> = statics.iter().filter(|b| b.k == "curb").flat_map(|b| box_walls(b, b.z1)).collect();
        camera::Camera::new(cdr, cr.0 ^ 0x5EED, lidar.mount_x, lidar.mount_z, curbs)
    });
    // SENSOR=mono: one wide CSI camera (Raspberry Pi 5, CPU only) + a forward ToF ranger
    // (common/mono_camera.rs). MONO_H / MONO_PITCH / MONO_X: camera height (m), pitch down (deg),
    // position ahead of the base (m).
    let mut mono = (sensor == "mono").then(|| {
        let ev = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let lv = ev("LEVEL", 1.0);
        let mut cr = mono_camera::CRng(rng.0 ^ 0x0A0B_0C0D_CA3E_7A11);
        let mdr = mono_camera::MonoDr::draw(&mut cr, lv, dr.pitch_deg);
        let curbs: Vec<Wall> = statics.iter().filter(|b| b.k == "curb").flat_map(|b| box_walls(b, b.z1)).collect();
        mono_camera::MonoCamera::new(mdr, cr.0 ^ 0x5EED, ev("MONO_X", 0.3), ev("MONO_H", 0.8), ev("MONO_PITCH", 15.0), lidar.mount_x, lidar.mount_z, curbs)
    });
    let mut params = base.clone();
    if mono.is_some() {
        // no LiDAR rings: the drop-off check keeps only "ground steps down"
        params.ground.beam_angles_deg.clear();
    }
    params.route = perturb_route(&base.route, rng, dr.prior_err);
    let node = std::env::var("NODE").unwrap_or_else(|_| "pc".into());
    let rays = node != "pc";
    assert!(!rays || (mount_dy == 0.0 && mount_dyaw == 0.0), "MOUNT_DY / MOUNT_DYAW only with NODE=pc");
    let mut board = if node == "hil" { BOARD.lock().unwrap().take() } else { None };
    let calib = hdm_core::hil::Calib::from_lidar(lidar0);
    if rays {
        // the board gets the parameters as JSON; the PC copy uses the very same parsed values
        let js = serde_json::to_vec(&params).unwrap();
        params = serde_json::from_slice(&js).unwrap();
        if let Some(b) = board.as_mut() {
            b.begin_run(&js, lidar0, &calib);
        }
    }
    let mut cmp = Compare::default();
    let mut blocks: Vec<Vec<u16>> = vec![vec![0u16; lidar0.beams_deg.len()]; lidar0.n_az()];
    let mut hdm = Hdm::new(params).unwrap();
    let dlog: hdm_core::turn_policy::DecisionLog = Default::default();
    match policy {
        Some(PolicySpec::RecordRule) => hdm.set_turn_policy(Some(Box::new(hdm_core::turn_policy::RuleRecorder { log: dlog.clone() }))),
        Some(PolicySpec::Mlp(j, greedy)) => {
            let pol = hdm_core::turn_policy::MlpPolicy::new(j.w1.clone(), j.b1.clone(), j.w2.clone(), j.b2.clone(), *greedy, rng.next(), dlog.clone()).unwrap();
            hdm.set_turn_policy(Some(Box::new(pol)));
        }
        None => {}
    }
    let dbg = std::env::var("DEBUG").is_ok();
    let w_eps: f32 = std::env::var("W_EPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let w_seed: u64 = std::env::var("W_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(1);

    let dt = 0.02f32;
    let start = Pose2::new(site.start.0, site.start.1, site.start.2);
    let (mut pose, mut odo) = (start, start);
    let (mut v, mut w) = (0.0f32, 0.0f32);
    let delay = (dr.latency / dt).round() as usize;
    let mut q: VecDeque<(f32, f32)> = VecDeque::from(vec![(0.0, 0.0); delay + 1]);
    let mut pts: Vec<Point3> = Vec::with_capacity(40_000);
    let mut seed = (rng.next() as u32) | 1;
    let (mut cs, mut cpn) = (f32::INFINITY, f32::INFINITY);
    let mut v_at_cp = f32::NAN;
    let mut lane_err = Vec::new();
    let lane_log = std::env::var("LANEVIEW").is_ok();
    let mut lane_rows: Vec<LaneRow> = Vec::new();
    let mut traj = Vec::new();
    let mut step = 0usize;
    let mut still = 0.0f32;
    let mut reason = "timeout";
    let mut cmd_max_v = 0.0f32;
    let mut slow = 0usize;
    let mut moving_n = 0usize;
    let t_max = 1100.0;
    let mut t = 0.0f32;
    // Baselines (BASELINE=odom | loc): the lane comes from the map and is followed with pure
    // pursuit; `odom` uses wheel odometry as the position, `loc` a well-localised pose (as a
    // map + AMCL stack would), σ 5 cm / 0.5°. Both stop for obstacles in a straight tube
    // seen by the same LiDAR (flat-floor height test) and, after 3 s blocked, move to the
    // other cart lane for 10 m (a stand-in for re-planning around the obstacle).
    let baseline = std::env::var("BASELINE").ok();
    // Baseline tuning (defaults = the submitted baseline): look-ahead, seconds blocked before
    // passing, passing length, half-tube margin, stop distance, speed; BL_TOGGLE=1 also allows
    // changing back when the other lane is blocked during a pass.
    let blv = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let (bl_look, bl_wait, bl_len) = (blv("BL_LOOK", 1.5), blv("BL_WAIT", 3.0), blv("BL_LEN", 10.0));
    let (bl_margin, bl_stop, bl_v) = (blv("BL_MARGIN", 0.15), blv("BL_STOP", 0.8), blv("BL_V", 0.8));
    let bl_toggle = blv("BL_TOGGLE", 0.0) > 0.5;
    let (mut s_est, mut detour_until, mut blocked_t) = (0.0f32, -1.0f32, 0.0f32);
    let mut bl_pts: Vec<(f32, f32)> = Vec::new();
    let mut loc_err = (0.0f32, 0.0f32, 0.0f32);
    let lane_off = site.lane_offset;
    let no_yield = std::env::var("NO_YIELD").is_ok();
    while t < t_max {
        let k = (t / dt).round() as usize;
        if let Some(b) = board.as_mut().filter(|b| b.realtime) {
            b.pace(k);
        }
        // walking people: move along the walkway; stop when the robot is close, and after
        // a few seconds of waiting step aside to the pedestrian lane on their side (people
        // do not stand in front of a waiting robot for ever)
        for wk in walkers.iter_mut() {
            // NO_YIELD=1: walking people neither stop for nor step aside from the robot
            if no_yield && wk.speed != 0.0 {
                wk.s += wk.speed * dt;
                continue;
            }
            let p = path.at(wk.s, wk.d);
            let dist = (p.0 - pose.x).hypot(p.1 - pose.y);
            if wk.yielding {
                let target = if wk.d >= 0.0 { 2.0 } else { -2.0 };
                let nd = wk.d + (target - wk.d).clamp(-0.6 * dt, 0.6 * dt);
                // step aside, but never into the robot
                let np = path.at(wk.s, nd);
                if (np.0 - pose.x).hypot(np.1 - pose.y) > 0.5 * rl.hypot(rw) + 0.5 || (np.0 - pose.x).hypot(np.1 - pose.y) > dist {
                    wk.d = nd;
                }
                if dist > 6.0 {
                    wk.yielding = false;
                    wk.waited = 0.0;
                }
                continue;
            }
            wk.waiting = dist < 2.5 + 0.5 * rl;
            if wk.waiting {
                wk.waited += dt;
                if wk.waited > wk.patience {
                    wk.yielding = true;
                }
            } else {
                wk.waited = 0.0;
                wk.s += wk.speed * dt;
            }
        }
        if k % 5 == 0 {
            world.walls.truncate(n_static);
            let mut people: Vec<(f32, f32)> = persons.clone();
            people.extend(walkers.iter().map(|wk| path.at(wk.s, wk.d)));
            for &(x, y) in &people {
                if (x - pose.x).hypot(y - pose.y) < lidar.max_range + 1.0 {
                    world.boxed(x, y, 0.5, 0.5, 1.7);
                }
            }
            let v_meas = v * (1.0 + dr.odo_scale);
            let mut tilted: Vec<(f32, f32, f32)> = Vec::new();
            if rays {
                // as a spinning sensor sends it; tilt acts on the rays, see NODE above
                let mut n_ret = 0usize;
                for b in blocks.iter_mut() {
                    b.fill(0);
                }
                lidar.scan_rays_tilted(&world, pose, &mut seed, dr.pitch_deg.to_radians(), dr.roll_deg.to_radians(), |b, k, t| {
                    n_ret += 1;
                    if !rng.chance(dr.dropout) {
                        blocks[k][b] = hdm_core::hil::quantize(t);
                    }
                });
                for _ in 0..((n_ret as f32 * dr.spurious) as usize) {
                    let (x, y, z) = (rng.range(0.3, 8.0), rng.sym(3.0), rng.range(-lidar.mount_z, 1.5));
                    let r = (x * x + y * y + z * z).sqrt();
                    let el = (z / r).asin().to_degrees();
                    let b = (0..lidar.beams_deg.len()).min_by(|&i, &j| (lidar.beams_deg[i] - el).abs().total_cmp(&(lidar.beams_deg[j] - el).abs())).unwrap();
                    let az = y.atan2(x).to_degrees();
                    let k = (((az + lidar.az_half_span_deg) / lidar.az_res_deg).floor().max(0.0) as usize).min(lidar.n_az() - 1);
                    blocks[k][b] = hdm_core::hil::quantize(r);
                }
            } else {
            lidar.scan(&world, sensor_pose(pose), &mut pts, &mut seed);
            hdm.begin_scan(v_meas);
            let n_pts = pts.len();
            tilted.reserve(n_pts);
            for p in &pts {
                if rng.chance(dr.dropout) {
                    continue;
                }
                // sensor mounted with a small unknown tilt: rotate into the tilted frame
                let (x1, z1) = (cp * p.x - sp * p.z, sp * p.x + cp * p.z);
                let (y2, z2) = (cr * p.y + sr * z1, -sr * p.y + cr * z1);
                tilted.push((x1, y2, z2));
            }
            for _ in 0..((n_pts as f32 * dr.spurious) as usize) {
                tilted.push((rng.range(0.3, 8.0), rng.sym(3.0), rng.range(-lidar.mount_z, 1.5)));
            }
            if let Some(m) = mono.as_mut() {
                tilted.clear(); // the LiDAR was still simulated, so every other random draw is unchanged
                m.frame(&world, pose, |x, y, z| tilted.push((x, y, z)));
            }
            if let Some(c) = cam.as_mut() {
                if sensor == "camera" {
                    tilted.clear(); // the LiDAR was still simulated, so every other random draw is unchanged
                }
                c.frame(&world, pose, sensor == "camera", |x, y, z| {
                    let (x1, z1) = (cp * x - sp * z, sp * x + cp * z);
                    tilted.push((x1, cr * y + sr * z1, -sr * y + cr * z1));
                });
            }
            }
            let o = if baseline.is_some() {
                // obstacles: base-frame points 0.15–2 m above a flat floor, in a straight tube
                let (mx, mz) = (base.mount.x, base.mount.z);
                bl_pts = tilted
                    .iter()
                    .map(|q| (q.0 + mx, q.1, q.2 + mz))
                    .filter(|q| q.2 > 0.15 && q.2 < 2.0 && q.0 > 0.5 * rl && q.0 < 0.5 * rl + 3.5 && q.1.abs() < 3.0)
                    .map(|q| (q.0, q.1))
                    .collect();
                step = if (pose.x - site.goal.0).hypot(pose.y - site.goal.1) < 3.0 { 6 } else { 0 };
                hdm_core::ScanOutput::default()
            } else if !rays {
                for q in &tilted {
                    hdm.ingest(q.0, q.1, q.2);
                }
                let o = hdm.process_scan(odo, v_meas, t as f64);
                step = o.route_step;
                o.clone()
            } else {
                let mut o = hdm_core::ScanOutput::default();
                if board.as_ref().is_none_or(|b| !b.realtime) {
                    // PC copy (NODE=rays, or the lockstep reference)
                    hdm.begin_scan(v_meas);
                    hil_link::ingest_all(&mut hdm, &calib, &blocks);
                    o = hdm.process_scan(odo, v_meas, t as f64).clone();
                }
                if let Some(b) = board.as_mut() {
                    let d = b.scan(&blocks, odo, v_meas, t as f64);
                    if !b.realtime {
                        cmp.scans += 1;
                        let same = d.n_in as usize == o.n_in && d.n_kept as usize == o.n_kept && d.lane_state == o.lane.state as u8
                            && d.mode == o.mode as u8 && d.route_step as usize == o.route_step;
                        cmp.discrete += !same as u32;
                        cmp.scans_exact += (same && d.offset.to_bits() == o.lane.offset.to_bits()) as u32;
                        cmp.d_off = cmp.d_off.max((d.offset - o.lane.offset).abs());
                        if !same && cmp.first.is_none() {
                            cmp.first = Some(format!("t={t:.1}: board n_kept {} state {} mode {} step {}, PC {} {} {} {}", d.n_kept, d.lane_state, d.mode, d.route_step, o.n_kept, o.lane.state as u8, o.mode as u8, o.route_step));
                        }
                    }
                    // the robot acts on what the board says
                    o.mode = hdm_core::hil::mode_from_u8(d.mode);
                    o.route_step = d.route_step as usize;
                }
                step = o.route_step;
                o
            };
            if dbg && k % 25 == 0 {
                eprintln!("t={t:6.1} x={:7.2} y={:7.2} v={v:.2} mode={:?} L={:?} R={:?} w={:?} d={:?} tau={:?} conf={:.2} drop={:?} level={:?} pass={}",
                    pose.x, pose.y, o.mode, o.left.map(|l| l.a), o.right.map(|l| l.a), o.width, o.obstacle_dist, o.tau, o.confidence, o.drop_dist, o.level, o.passing);
            }
            // safety and lane metrics on the true pose
            let fp = footprint(&pose, rl, rw);
            for (i, b) in statics.iter().enumerate() {
                let (cx, cy, r) = centres[i];
                if (cx - pose.x).hypot(cy - pose.y) > r + rl + 1.5 {
                    continue;
                }
                for f in &fp {
                    cs = cs.min(box_dist(f.0, f.1, b));
                }
            }
            for &(x, y) in &people {
                if (x - pose.x).hypot(y - pose.y) < 3.0 {
                    for f in &fp {
                        let c = (f.0 - x).hypot(f.1 - y) - 0.25;
                        if c < cpn {
                            cpn = c;
                            v_at_cp = v;
                        }
                    }
                }
            }
            // distance to the lane line itself (point to segment), not to its nearest 0.25 m sample
            let e = lane.windows(2).map(|w| {
                let ((ax, ay), (bx, by)) = (w[0], w[1]);
                let (ex, ey) = (bx - ax, by - ay);
                let t = (((pose.x - ax) * ex + (pose.y - ay) * ey) / (ex * ex + ey * ey).max(1e-9)).clamp(0.0, 1.0);
                (ax + t * ex - pose.x).hypot(ay + t * ey - pose.y)
            }).fold(f32::INFINITY, f32::min);
            lane_err.push(e);
            if lane_log {
                let (s_t, d_t, yaw_t) = path.project(pose.x, pose.y);
                let straight = wrap(path.yaw(s_t - 6.0) - path.yaw(s_t + 6.0)).abs() < 0.09;
                let lv = &o.lane;
                let st = lv.state as u8 as f32;
                lane_rows.push([
                    t, s_t, d_t, wrap(pose.yaw - yaw_t), straight as u8 as f32, (o.mode == hdm_core::Mode::Follow) as u8 as f32,
                    lv.valid as u8 as f32, st, lv.offset, lv.width, lv.heading, lv.gap_edge, lv.gap_div,
                    lv.tlc_edge.or(lv.tlc_div).unwrap_or(f32::NAN), lv.conf, o.passing as u8 as f32,
                ]);
            }
            if k % 25 == 0 {
                traj.push((t, pose.x, pose.y, pose.yaw, v, odo.dist(&pose), format!("{:?}", o.mode), step));
            }
            // a person walking into a standing robot is not the robot's collision
            if cpn < 0.0 && v.abs() > 0.05 { reason = "hit_person"; break; }
            if cs < 0.0 { reason = "hit_static"; break; }
            if e > 4.0 { reason = "off_route"; break; }
        }
        let mut cmd = if let Some(kind) = baseline.as_deref() {
            // position estimate
            let est = if kind == "loc" {
                if k % 5 == 0 {
                    loc_err = (0.05 * rng.normal(), 0.05 * rng.normal(), 0.5f32.to_radians() * rng.normal());
                }
                Pose2::new(pose.x + loc_err.0, pose.y + loc_err.1, wrap_angle(pose.yaw + loc_err.2))
            } else {
                odo
            };
            let off = if s_est < detour_until { -lane_off } else { lane_off };
            // progress along the centre line (search a little around the last value)
            let mut best = (f32::INFINITY, s_est);
            let mut sc = (s_est - 1.0).max(0.0);
            while sc <= s_est + 3.0 {
                let q = path.at(sc, off);
                let d2 = (q.0 - est.x).powi(2) + (q.1 - est.y).powi(2);
                if d2 < best.0 {
                    best = (d2, sc);
                }
                sc += 0.1;
            }
            s_est = best.1;
            let goal_s = path.len() - 2.5;
            if s_est >= goal_s {
                hdm_core::Cmd { v: 0.0, w: 0.0 }
            } else {
                let look = bl_look;
                let tgt = path.at(s_est + look, off);
                let (lx, ly) = est.to_local(tgt.0, tgt.1);
                let l2 = (lx * lx + ly * ly).max(0.25);
                let kappa = 2.0 * ly / l2;
                // nearest obstacle along the arc the robot is about to drive
                let bl_d = bl_pts
                    .iter()
                    .filter(|q| (q.1 - 0.5 * kappa * q.0 * q.0).abs() < 0.5 * rw + bl_margin)
                    .map(|q| q.0 - 0.5 * rl)
                    .fold(f32::INFINITY, f32::min);
                let mut vc = bl_v.min((0.5 / kappa.abs().max(1e-3)).sqrt());
                if bl_d.is_finite() {
                    vc = vc.min((2.0 * 0.6 * (bl_d - bl_stop).max(0.0)).sqrt());
                }
                let blocked = vc < 0.05 && bl_d < 2.0;
                blocked_t = if blocked { blocked_t + dt } else { 0.0 };
                if blocked_t > bl_wait && s_est >= detour_until {
                    detour_until = s_est + bl_len;
                    blocked_t = 0.0;
                } else if bl_toggle && blocked_t > bl_wait {
                    detour_until = -1.0;
                    blocked_t = 0.0;
                }
                if vc < 0.05 {
                    // blocked: turn in place towards the target point (recovery, as Nav2 does)
                    hdm_core::Cmd { v: 0.0, w: (0.8 * ly.atan2(lx)).clamp(-0.4, 0.4) }
                } else {
                    hdm_core::Cmd { v: vc, w: (vc.max(0.1) * kappa).clamp(-1.0, 1.0) }
                }
            }
        } else if let Some(b) = board.as_mut() {
            let (tick, cv, cw) = b.tick(k as u32, odo);
            if !b.realtime {
                let c = hdm.control_tick(odo, dt);
                cmp.ticks += 1;
                let same = tick == k as u32 && cv.to_bits() == c.v.to_bits() && cw.to_bits() == c.w.to_bits();
                cmp.ticks_exact += same as u32;
                cmp.d_v = cmp.d_v.max((cv - c.v).abs());
                cmp.d_w = cmp.d_w.max((cw - c.w).abs());
            }
            hdm_core::Cmd { v: cv, w: cw }
        } else {
            hdm.control_tick(odo, dt)
        };
        if w_eps != 0.0 {
            // W_EPS: flip the yaw-rate command by ±W_EPS (sign from a hash of the tick), to test
            // how sensitive a run is to last-bit differences such as PC vs. microcontroller maths
            let h = ((k as u64) ^ w_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            cmd.w += if h >> 63 == 1 { w_eps } else { -w_eps };
        }
        cmd_max_v = cmd_max_v.max(cmd.v);
        // drive: latency, first-order lag, speed scale
        q.push_back((cmd.v, cmd.w));
        let (cv, cw) = q.pop_front().unwrap();
        let a = dt / (dr.lag_tau + dt);
        v += a * (cv * (1.0 + dr.speed_scale) - v);
        w += a * (cw - w);
        let (ds, dth) = (v * dt, w * dt);
        pose.x += ds * pose.yaw.cos();
        pose.y += ds * pose.yaw.sin();
        pose.yaw = wrap_angle(pose.yaw + dth);
        // odometry: scale errors + random walk
        let ods = ds * (1.0 + dr.odo_scale) + dr.odo_noise * ds.abs().sqrt() * 0.1 * rng.normal();
        let odth = dth * (1.0 + dr.odo_yaw_scale) + dr.odo_noise * ds.abs() * rng.normal();
        odo.x += ods * odo.yaw.cos();
        odo.y += ods * odo.yaw.sin();
        odo.yaw = wrap_angle(odo.yaw + odth);
        if pose.dist(&start) > 5.0 {
            moving_n += 1;
            if v.abs() < 0.15 { slow += 1; }
        }
        still = if v.abs() < 0.01 && pose.dist(&start) > 5.0 { still + dt } else { 0.0 };
        if still > 15.0 {
            reason = "stopped";
            break;
        }
        t += dt;
    }
    let at_goal = (pose.x - site.goal.0).hypot(pose.y - site.goal.1) < 3.0 && step >= 6;
    if reason == "stopped" && at_goal {
        reason = "ok";
    } else if reason == "stopped" {
        reason = "stuck";
    }
    let mut hil = None;
    let (mut corr, mut k_learnt) = (hdm.corrected_pose(), hdm.out_k());
    if let Some(mut b) = board {
        let (bp, bk) = b.end_run();
        let mut txt = b.summary();
        let scans_csv = std::mem::take(&mut b.st.csv);
        if !b.realtime {
            txt += &format!(
                "\nboard vs PC copy fed the same bytes: {}/{} scans and {}/{} ticks bit-identical, {} scans with a different count, state, mode or route step; \
                 largest difference offset {:.1e} m, v {:.1e} m/s, w {:.1e} rad/s; first discrete difference: {}\n\
                 end state board: corrected pose ({:.3}, {:.3}) k {:.4}; PC copy ({:.3}, {:.3}) k {:.4}",
                cmp.scans_exact, cmp.scans, cmp.ticks_exact, cmp.ticks, cmp.discrete, cmp.d_off, cmp.d_v, cmp.d_w,
                cmp.first.as_deref().unwrap_or("none"), bp.x, bp.y, bk, corr.x, corr.y, k_learnt
            );
        }
        (corr, k_learnt) = (bp, bk);
        hil = Some((txt, scans_csv));
        *BOARD.lock().unwrap() = Some(b);
    }
    let decisions: Vec<hdm_core::turn_policy::Decision> = { let mut g = dlog.lock().unwrap(); std::mem::take(&mut *g) };
    lane_err.sort_by(f32::total_cmp);
    let pct = |p: f32| lane_err.get(((lane_err.len() as f32 - 1.0) * p) as usize).copied().unwrap_or(f32::NAN);
    Outcome {
        ok: reason == "ok",
        reason,
        time: t,
        clear_static: cs,
        clear_person: cpn,
        v_at_cp,
        lane_med: pct(0.5),
        lane_p95: pct(0.95),
        step,
        drift: odo.dist(&pose),
        drift_corr: corr.dist(&pose),
        k: k_learnt,
        min_speed_frac: slow as f32 / moving_n.max(1) as f32,
        decisions,
        traj,
        lane_rows,
        hil,
        cam: mono.map(|m| {
            let d = &m.dr;
            format!("{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.3},{:.2},{:.3}", d.pitch_noise_deg, d.static_pitch_deg, d.miss_ground, d.miss_obj, d.seg_miss, d.seg_sigma_px, d.shadow_p, d.glare_per_min,
                m.blind_frames as f32 / m.frames.max(1) as f32)
        }).or(cam.map(|c| {
            let d = &c.dr;
            format!("{:.4},{:.3},{:.3},{:.3},{:.4},{:.3},{:.2},{:.3}", d.k_depth, d.inv_obj, d.inv_ground, d.seg_miss, d.seg_sigma_r, d.shadow_p, d.glare_per_min,
                c.blind_frames as f32 / c.frames.max(1) as f32)
        })),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let site: Site = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let base: Params = serde_yaml::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap();
    let out = std::path::PathBuf::from(&a[3]);
    std::fs::create_dir_all(&out).unwrap();
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
    let runs: usize = env("RUNS", "50").parse().unwrap();
    let seed0: u64 = env("SEED", "1").parse().unwrap();
    let threads: usize = env("THREADS", "6").parse().unwrap();
    let level: f32 = env("LEVEL", "1.0").parse().unwrap();
    let mut lidar = Lidar { mount_x: base.mount.x, mount_z: base.mount.z, ..Lidar::default() };
    if let Ok(spec) = std::env::var("LIDAR") {
        let v: Vec<f32> = spec.split(',').map(|t| t.trim().parse().unwrap()).collect();
        let n = v[0] as usize;
        lidar.beams_deg = (0..n).map(|i| v[1] + (v[2] - v[1]) * i as f32 / (n - 1) as f32).collect();
        lidar.mount_x = v[3];
        lidar.mount_z = v[4];
    }
    if let Ok(a) = std::env::var("AZ") {
        lidar.az_res_deg = a.parse().unwrap();
    }
    if env("SENSOR", "lidar") != "lidar" {
        assert!(matches!(env("SENSOR", "").as_str(), "camera" | "fusion" | "mono"), "SENSOR is lidar | camera | fusion | mono");
        assert!(env("NODE", "pc") == "pc" && std::env::var("BASELINE").is_err(), "SENSOR=camera|fusion only with NODE=pc and no BASELINE");
    }
    if env("NODE", "pc") == "hil" {
        assert_eq!(threads, 1, "NODE=hil needs THREADS=1");
        assert!(std::env::var("LANEVIEW").is_err() && std::env::var("BASELINE").is_err() && std::env::var("POLICY").is_err(), "not with NODE=hil");
        let realtime = env("HIL_MODE", "lockstep") == "realtime";
        let cores: u8 = env("HIL_CORES", "2").parse().unwrap();
        let port = env("HIL_PORT", "/dev/ttyACM0");
        *BOARD.lock().unwrap() = Some(hil_link::Board::connect(&port, env("HIL_BAUD", "3000000").parse().unwrap(), cores, realtime, 0.02, 5));
    }
    let policy: Option<PolicySpec> = match std::env::var("POLICY").ok().as_deref() {
        None | Some("") => None,
        Some("rule") => Some(PolicySpec::RecordRule),
        Some(file) => {
            let j: PolicyJson = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
            let greedy = env("POLICY_MODE", "greedy") == "greedy";
            Some(PolicySpec::Mlp(j, greedy))
        }
    };
    let path = Path::new(site.centerline.clone());
    let lane: Vec<(f32, f32)> = (0..(path.len() / 0.25) as usize).map(|i| path.at(i as f32 * 0.25, site.lane_offset)).collect();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let mut i = next.fetch_add(1, Ordering::SeqCst);
                if let Ok(only) = std::env::var("ONLY") {
                    if i > 0 { break; }
                    i = only.parse().unwrap();
                } else if i >= runs {
                    break;
                }
                let mut r = Rng(seed0.wrapping_mul(1_000_003).wrapping_add(i as u64 * 7919));
                let dr = Dr::draw(&mut r, level, path.len());
                let o = run_one(&site, &path, &lane, &base, &lidar, &dr, &mut r, &policy);
                eprintln!("run {i:4}: {:10} t={:6.1} step={} clear_static={:.2} clear_person={:.2} drift raw={:.2} corr={:.2} k={:.4} (true {:.4})", o.reason, o.time, o.step, o.clear_static, o.clear_person, o.drift, o.drift_corr, o.k, 1.0 / (1.0 + dr.odo_scale));
                if !o.lane_rows.is_empty() {
                    let mut f = std::fs::File::create(out.join(format!("lane_{i:04}.csv"))).unwrap();
                    writeln!(f, "t,s_true,d_true,head_true,straight,follow,valid,state,offset,width,heading,gap_edge,gap_div,tlc,conf,passing").unwrap();
                    for r in &o.lane_rows {
                        let v: Vec<String> = r.iter().map(|x| format!("{x:.3}")).collect();
                        writeln!(f, "{}", v.join(",")).unwrap();
                    }
                }
                if let Some((h, csv)) = &o.hil {
                    eprintln!("{h}");
                    std::fs::write(out.join(format!("hil_{i:04}.txt")), format!("{} t={:.1} step={}\n{h}\n", o.reason, o.time, o.step)).unwrap();
                    std::fs::write(out.join(format!("hil_scans_{i:04}.csv")), csv).unwrap();
                }
                if !o.ok {
                    let mut f = std::fs::File::create(out.join(format!("traj_{i:04}.csv"))).unwrap();
                    writeln!(f, "t,x,y,yaw,v,drift,mode,step").unwrap();
                    for t in &o.traj {
                        writeln!(f, "{:.1},{:.3},{:.3},{:.4},{:.3},{:.3},{},{}", t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7).unwrap();
                    }
                }
                rows.lock().unwrap().push((i, dr, o));
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let mut f = std::fs::File::create(out.join("runs.csv")).unwrap();
    writeln!(f, "run,ok,reason,time,step,clear_static,clear_person,lane_med,lane_p95,odo_drift,odo_drift_corr,k_learnt,slow_frac,\
curb_h,pillar_drop,n_walkers,n_walkers_in_cart_lanes,lidar_noise,dropout,spurious,mount_dz,pitch_deg,roll_deg,\
odo_scale,odo_yaw_scale,latency,lag_tau,speed_scale,prior_err,v_at_cp").unwrap();
    let mut ok = 0;
    for (i, d, o) in &rows {
        ok += o.ok as usize;
        let in_cart = d.walkers.iter().filter(|w| w.d.abs() < 1.5).count();
        writeln!(f, "{i},{},{},{:.1},{},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.4},{:.3},{:.3},{:.3},{},{},{:.4},{:.3},{:.4},{:.3},{:.2},{:.2},{:.4},{:.4},{:.3},{:.3},{:.3},{:.2},{:.3}",
            o.ok as u8, o.reason, o.time, o.step, o.clear_static, o.clear_person, o.lane_med, o.lane_p95, o.drift, o.drift_corr, o.k, o.min_speed_frac,
            d.curb_h, d.pillar_drop, d.walkers.len(), in_cart, d.lidar_noise, d.dropout, d.spurious, d.mount_dz, d.pitch_deg, d.roll_deg,
            d.odo_scale, d.odo_yaw_scale, d.latency, d.lag_tau, d.speed_scale, d.prior_err, o.v_at_cp).unwrap();
    }
    if rows.iter().any(|r| r.2.cam.is_some()) {
        let mut f = std::fs::File::create(out.join("camera.csv")).unwrap();
        if env("SENSOR", "") == "mono" {
            writeln!(f, "run,ok,reason,pitch_noise_deg,static_pitch_deg,miss_ground,miss_obj,seg_miss,seg_sigma_px,shadow_p,glare_per_min,blind_frac").unwrap();
        } else {
            writeln!(f, "run,ok,reason,k_depth,inv_obj,inv_ground,seg_miss,seg_sigma_r,shadow_p,glare_per_min,blind_frac").unwrap();
        }
        for (i, _, o) in &rows {
            writeln!(f, "{i},{},{},{}", o.ok as u8, o.reason, o.cam.as_deref().unwrap_or("")).unwrap();
        }
    }
    if rows.iter().any(|r| !r.2.decisions.is_empty()) {
        let mut f = std::fs::File::create(out.join("decisions.csv")).unwrap();
        let fh: Vec<String> = (0..hdm_core::turn_policy::N_FEAT).map(|i| format!("f{i}")).collect();
        let mh: Vec<String> = (0..hdm_core::turn_policy::N_ACT).map(|i| format!("m{i}")).collect();
        writeln!(f, "run,step,{},{},rule,action,logp", fh.join(","), mh.join(",")).unwrap();
        for (i, _, o) in &rows {
            for d in &o.decisions {
                let fs: Vec<String> = d.1.iter().map(|v| format!("{v:.4}")).collect();
                let ms: Vec<String> = d.2.iter().map(|v| (*v as u8).to_string()).collect();
                writeln!(f, "{i},{},{},{},{},{},{:.5}", d.0, fs.join(","), ms.join(","), d.3, d.4, d.5).unwrap();
            }
        }
    }
    println!("SUCCESS {ok}/{runs} ({:.0}%) level={level}", 100.0 * ok as f32 / runs as f32);
}
