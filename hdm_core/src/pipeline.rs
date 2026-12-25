//! The node logic, independent of ROS.
//!
//! * `begin_scan` → `ingest` (per point) → `process_scan`: once per LiDAR scan (~10 Hz).
//! * `control_tick`: every control period (20–50 Hz); re-uses the near/far
//!   reference points stored in the odometry frame, so steering stays smooth
//!   between scans.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::Params;
use crate::denoise::VoxelDenoiser;
use crate::drf::RiskField;
use crate::edges::EdgeTracker;
use crate::free_space::FreeSpace;
use crate::ground::GroundGrid;
use crate::junction::{self, parse_route, JunctionTracker, RouteStep};
use crate::level::Leveler;
use crate::recheck::Recheck;
use crate::reference::lane_ref;
use crate::tau::{tau_decel, TauBrake};
use crate::turn::{self, Straight, TurnPlan};
use crate::two_point::TwoPoint;
use crate::types::*;
use serde::Serialize;
use core::f32::consts::FRAC_PI_2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Follow,
    Turning,
    /// No usable edges: stop and wait.
    NoReference,
    /// Turning around in place (after a dwell) at the far end of the route.
    UTurn,
    /// Route finished: standing still.
    Done,
}

/// Everything worth logging or visualising after a scan.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ScanOutput {
    pub mode: Mode,
    pub corridor_len: f32,
    pub n_in: usize,
    pub n_kept: usize,
    pub n_obs: usize,
    pub left: Option<Line>,
    pub right: Option<Line>,
    pub left_held: bool,
    pub right_held: bool,
    pub width: Option<f32>,
    pub narrow: bool,
    pub passing: bool,
    pub risk_keep: f32,
    pub risk_pass: f32,
    pub obstacle_dist: Option<f32>,
    pub tau: Option<f32>,
    pub braking: bool,
    pub drop_dist: Option<f32>,
    /// Ground plane removed by levelling (z = a·x + b·y + c), if fitted.
    pub level: Option<(f32, f32, f32)>,
    /// Odometry scale learnt from LiDAR (1 = wheels are right).
    pub odo_scale: f32,
    pub coverage: f32,
    pub residual: f32,
    pub confidence: f32,
    /// Reference points in the robot frame at scan time.
    pub near: Option<(f32, f32)>,
    pub far: Option<(f32, f32)>,
    pub route_step: usize,
    pub openings_confirmed: u32,
    /// Opening candidates this scan on the route side: (centre x, gap width, edge y, cross width), robot frame.
    pub candidates: Vec<(f32, f32, f32, f32)>,
    pub v_target: f32,
    /// Painted-lane rule this scan: left line a, right line a, learnt half width (NaN = none),
    /// source (0 edge rule, 1 painted lines, 2 held from the remembered edge side).
    pub paint_lane: [f32; 4],
    /// The lane as the robot sees it, and whether it is in it.
    pub lane: crate::lane_view::LaneView,
    pub proc_ms: f32,
    /// Time per stage (ms): denoise, level, ground, height band, LiDAR odometry,
    /// low-obstacle memory, edges, the rest (risk, reference, route, tau, re-check, lane view).
    pub stage_ms: [f32; 8],
}

/// Most low-obstacle points remembered (oldest dropped first). Smaller without `std`.
const LOW_MEM_MAX: usize = if cfg!(feature = "std") { 20_000 } else { 1_500 };
/// Points kept per scan without `std` (buffer and obstacle list each).
pub const MCU_MAX_POINTS: usize = 8 * 1024;

/// The heavy, perception-only part of a scan: point buffer, denoise, levelling, ground,
/// height band and low-obstacle memory. It touches nothing the control loop uses, so on a
/// dual-core microcontroller it can run on the other core ([`Hdm::take_front`]) while
/// [`Hdm::control_tick`] keeps running. [`Hdm::process_scan`] runs the same steps in the
/// same order on one thread.
pub struct Front {
    buf: Vec<Point3>,
    obs: Vec<(f32, f32, f32)>,
    /// Low obstacles (curbs, steps) seen earlier, odometry frame: (x, y, h, time).
    low_mem: Vec<(f32, f32, f32, f64)>,
    den: VoxelDenoiser,
    level: Leveler,
    ground: GroundGrid,
    free: FreeSpace,
    /// Obstacles from the height band alone (before remembered low points are added).
    n_band: usize,
    level_out: Option<(f32, f32, f32)>,
    stage_ms: [f32; 8],
}

/// What [`Hdm::scan_begin`] hands to [`Hdm::scan_finish`].
#[derive(Clone, Copy)]
pub struct ScanCtx {
    pose: Pose2,
    dt: f32,
    travelled: f32,
    t0: crate::clock::Stamp,
}

impl ScanCtx {
    /// The pose after the LiDAR odometry correction, to pass to [`Front::perceive`].
    pub fn pose(&self) -> Pose2 {
        self.pose
    }
}

const FRONT_AWAY: &str = "Hdm front is lent out (take_front without put_front)";

impl Front {
    /// Stages ①: denoise, level, ground, height band, low-obstacle memory. `pose` is the
    /// corrected pose from [`Hdm::scan_begin`].
    pub fn perceive(&mut self, p: &Params, pose: Pose2, t: f64) {
        let mut stage_ms = [0.0f32; 8];
        let mut lap = crate::clock::Stamp::now();
        let mut mark = |i: usize| {
            stage_ms[i] = lap.ms();
            lap = crate::clock::Stamp::now();
        };
        // ① denoise, local ground, height band
        if p.denoise.enabled {
            self.den.filter(&mut self.buf, p.denoise.voxel, p.denoise.min_points);
        }
        mark(0);
        let level = if p.level.enabled && self.level.fit(&self.buf, &p.level) {
            self.level.apply(&mut self.buf);
            Some((self.level.a, self.level.b, self.level.c))
        } else {
            None
        };
        match level {
            Some((a, _, c)) => self.ground.set_attitude(&p.ground, p.mount.x, p.mount.z - c, a),
            None => self.ground.set_attitude(&p.ground, p.mount.x, p.mount.z, 0.0),
        }
        self.ground.set_pitch_sd(if level.is_some() { self.level.a_sd } else { 0.0 });
        mark(1);
        self.ground.clear();
        // range and bearing of every point, once (reused by the height band below)
        let polar = &mut self.den.scratch;
        polar.clear();
        for q in &self.buf {
            let (r, a) = GroundGrid::polar(q.x, q.y);
            polar.push(((r.to_bits() as u64) << 32) | a.to_bits() as u64);
            self.ground.add_polar(r, a, q.z);
        }
        self.ground.solve(&p.ground);
        mark(2);
        self.obs.clear();
        self.free.clear();
        let hmax = p.robot.height + p.band.margin_above_robot;
        for (q, &ra) in self.buf.iter().zip(self.den.scratch.iter()) {
            let (r, a) = (f32::from_bits((ra >> 32) as u32), f32::from_bits(ra as u32));
            let h = q.z - self.ground.height_at_polar(r, a);
            if h >= p.band.min_above_ground && h <= hmax {
                if !cfg!(feature = "std") && self.obs.len() == self.obs.capacity() {
                    break; // microcontroller: fixed buffer is full
                }
                self.obs.push((q.x, q.y, h));
                self.free.add_polar(r, a);
                self.ground.note_obstacle_polar(r, a);
            }
        }
        mark(3);
        self.n_band = self.obs.len();
        mark(4); // LiDAR odometry runs in Hdm::scan_finish, on these same obstacles
        // Object permanence for low obstacles: a curb leaves the beams' view when it
        // gets close (blind zone of the lowest ring), but it is still there. Remember
        // low points in the odometry frame for a few seconds and put them back once
        // they are inside the blind zone. Tall things (people) stay visible and move,
        // so they are never remembered.
        let mp = &p.band;
        if mp.low_memory_time > 0.0 {
            let n_now = self.obs.len();
            self.low_mem.retain(|m| t - m.3 <= mp.low_memory_time as f64);
            let (sn, cs) = pose.yaw.sin_cos(); // = pose.to_local, without sin/cos per point
            for m in &self.low_mem {
                let (dx, dy) = (m.0 - pose.x, m.1 - pose.y);
                let (x, y) = (cs * dx + sn * dy, -sn * dx + cs * dy);
                if x > -0.5 * p.robot.length && x * x + y * y < mp.low_memory_radius * mp.low_memory_radius {
                    if !cfg!(feature = "std") && self.obs.len() == self.obs.capacity() {
                        break;
                    }
                    self.obs.push((x, y, m.2));
                }
            }
            // Store this scan's low obstacles, one point per 20 cm cell, only where the cell
            // holds several returns (a real curb), never single noisy ground points.
            let mut cells: crate::prelude::HashMap<(i32, i32), (f32, f32, f32, u16)> = crate::prelude::HashMap::new();
            for &(x, y, h) in &self.obs[..n_now] {
                if h <= mp.low_max_height && x > 0.0 && x < mp.low_memory_radius + 2.0 {
                    let c = cells.entry(((x * 5.0).floor() as i32, (y * 5.0).floor() as i32)).or_insert((0.0, 0.0, 0.0, 0));
                    c.0 += x;
                    c.1 += y;
                    c.2 = c.2.max(h);
                    c.3 += 1;
                }
            }
            let fresh: Vec<(f32, f32, f32, f64)> = cells
                .into_iter()
                .filter(|(_, c)| c.3 >= mp.low_min_support)
                .map(|(_, (sx, sy, h, n))| {
                    let (wx, wy) = pose.to_world(sx / n as f32, sy / n as f32);
                    (wx, wy, h, t)
                })
                .collect();
            // keep the newest LOW_MEM_MAX; drop the oldest before adding, so the buffer
            // never grows past its size (same contents as adding first, then trimming)
            let over = (self.low_mem.len() + fresh.len()).saturating_sub(LOW_MEM_MAX).min(self.low_mem.len());
            self.low_mem.drain(..over);
            self.low_mem.extend(fresh);
            if self.low_mem.len() > LOW_MEM_MAX {
                let cut = self.low_mem.len() - LOW_MEM_MAX;
                self.low_mem.drain(..cut);
            }
        }
        mark(5);
        self.level_out = level;
        self.stage_ms = stage_ms;
    }
}

pub struct Hdm {
    /// Optional learned turn decision (see `turn_policy`); None = the hand-written rule.
    turn_policy: Option<Box<dyn crate::turn_policy::TurnPolicy>>,
    pub p: Params,
    rot: [[f32; 3]; 3],
    corridor_len: f32,
    z_max: f32,
    n_in: usize,
    /// Perception buffers. `None` only while lent out with [`Hdm::take_front`].
    front: Option<Front>,
    /// Wheel odometry corrected with LiDAR along-track matching.
    lodo: crate::lidar_odo::LidarOdo,
    edges: EdgeTracker,
    junction: JunctionTracker,
    two_point: TwoPoint,
    tau: TauBrake,
    drf: RiskField,
    recheck: Recheck,
    route: Vec<RouteStep>,
    step: usize,
    mode: Mode,
    turn_target: f32,
    uturn_target: f32,
    /// Time spent in the current U-turn (dwell first) / waiting blocked near a U-turn or stop.
    dwell_t: f32,
    wait_t: f32,
    /// Nothing inside the circle the body sweeps when turning in place.
    sweep_clear: bool,
    straight: Option<Straight>,
    plan: Option<TurnPlan>,
    /// Start of the current route leg: (x, y, heading, offset). Leg distance is the
    /// projection of the pose on the heading plus the offset (lane line vs. centre line).
    leg: Option<(f32, f32, f32, f32)>,
    seg_travel: f32,
    /// While passing: the obstacle being passed (odometry frame). Do not return to the
    /// kept lane before the robot's rear is past it.
    pass_obj: Option<(f32, f32)>,
    passing: bool,
    switch_t: f32,
    change_t: f32,
    w_hold: Option<(f32, Pose2)>,
    /// Painted centre line (camera); empty without paint points.
    centre: crate::centre_line::CentreLine,
    /// Scans in a row whose edge heading disagreed with the remembered straight heading.
    straight_rej: u32,
    /// Walkway-boundary points of this scan (camera "virtual curb", robot frame), as sorted
    /// 0.15 m cell keys: they bound the walkway, so they are never something to overtake.
    bound: Vec<u32>,
    ref_line: Option<(Line, Pose2)>,
    /// Lateral shift of the reference from the camera lane monitor (m, + = left; see
    /// `lane_monitor::LaneCorrector`), and the unshifted reference at the base (robot frame).
    lane_bias: f32,
    ref_raw0: f32,
    near_w: Option<(f32, f32)>,
    far_w: Option<(f32, f32)>,
    last_scan: Option<(f64, Pose2)>,
    since_scan: f32,
    v_target: f32,
    braking: bool,
    obstacle: Option<(f32, Pose2)>,
    drop_prev: Option<(f32, Pose2)>,
    v: f32,
    w: f32,
    out: ScanOutput,
}

impl Hdm {
    pub fn new(p: Params) -> Result<Self, String> {
        Self::with_capacity(p, MCU_MAX_POINTS)
    }

    /// Like [`Hdm::new`]; without `std`, `max_points` sizes the fixed point buffers
    /// (more points per scan are dropped). Ignored with `std`.
    pub fn with_capacity(p: Params, max_points: usize) -> Result<Self, String> {
        let route = parse_route(&p.route)?;
        let m = &p.mount;
        let (sr, cr) = m.roll.sin_cos();
        let (sp, cp) = m.pitch.sin_cos();
        let (sy, cy) = m.yaw.sin_cos();
        let rot = [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ];
        Ok(Self {
            rot,
            corridor_len: p.corridor.base_length,
            z_max: p.robot.height + p.band.margin_above_robot + 0.5,
            n_in: 0,
            // Room for a dense scan up front. Without `std` (microcontroller) these are hard
            // limits: a full buffer drops further points instead of growing the heap.
            front: Some(Front {
                buf: Vec::with_capacity(if cfg!(feature = "std") { 32 * 1024 } else { max_points }),
                obs: Vec::with_capacity(if cfg!(feature = "std") { 16 * 1024 } else { max_points }),
                // fixed room on a microcontroller, so it never has to grow (and copy) mid-run
                low_mem: Vec::with_capacity(if cfg!(feature = "std") { 0 } else { LOW_MEM_MAX }),
                den: VoxelDenoiser::with_capacity(if cfg!(feature = "std") { 0 } else { max_points }),
                level: Leveler::default(),
                ground: GroundGrid::new(&p.ground, p.mount.x, p.mount.z),
                free: FreeSpace::new(p.free_space.bin_deg, p.free_space.max_range),
                n_band: 0,
                level_out: None,
                stage_ms: [0.0; 8],
            }),
            lodo: crate::lidar_odo::LidarOdo::default(),
            turn_policy: None,
            edges: EdgeTracker::new(&p.edges),
            junction: JunctionTracker::default(),
            two_point: TwoPoint::default(),
            tau: TauBrake::default(),
            drf: RiskField::default(),
            recheck: Recheck::default(),
            route,
            step: 0,
            mode: Mode::Follow,
            turn_target: 0.0,
            uturn_target: 0.0,
            dwell_t: 0.0,
            wait_t: 0.0,
            sweep_clear: false,
            straight: None,
            plan: None,
            leg: None,
            seg_travel: 0.0,
            pass_obj: None,
            passing: false,
            switch_t: 0.0,
            change_t: 0.0,
            w_hold: None,
            lane_bias: 0.0,
            ref_raw0: f32::NAN,
            centre: Default::default(),
            straight_rej: 0,
            bound: Vec::with_capacity(if cfg!(feature = "std") { 4096 } else { 0 }),
            ref_line: None,
            near_w: None,
            far_w: None,
            last_scan: None,
            since_scan: f32::INFINITY,
            v_target: 0.0,
            braking: false,
            obstacle: None,
            drop_prev: None,
            v: 0.0,
            w: 0.0,
            out: ScanOutput::default(),
            p,
        })
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn last_output(&self) -> &ScanOutput {
        &self.out
    }

    /// Start a new scan. `v_meas` sets the attention-corridor length.
    pub fn begin_scan(&mut self, v_meas: f32) {
        let c = &self.p.corridor;
        self.corridor_len = (c.base_length + v_meas.max(0.0) * c.look_ahead_time).clamp(c.base_length, c.max_length);
        self.front.as_mut().expect(FRONT_AWAY).buf.clear();
        self.centre.clear_points();
        self.bound.clear();
        self.n_in = 0;
    }

    /// Mark one point as walkway boundary (sensor frame; e.g. the camera's walkway edge, which it
    /// also sends through [`Hdm::ingest`]). Such points still bound the lane and stop the robot,
    /// but the risk field and the decision to overtake ignore them: the outer kerb of a bend
    /// seen straight ahead is the walkway turning, not something in the lane.
    #[inline]
    pub fn ingest_boundary(&mut self, sx: f32, sy: f32, sz: f32) {
        if !(sx.is_finite() && sy.is_finite() && sz.is_finite()) || self.bound.len() == self.bound.capacity() && !cfg!(feature = "std") {
            return;
        }
        let r = &self.rot;
        let m = &self.p.mount;
        let x = r[0][0] * sx + r[0][1] * sy + r[0][2] * sz + m.x;
        let y = r[1][0] * sx + r[1][1] * sy + r[1][2] * sz + m.y;
        if let Some(k) = bound_key(x, y) {
            self.bound.push(k);
        }
    }

    /// Add one floor point of a painted centre line (sensor frame, e.g. from the camera node).
    #[inline]
    pub fn ingest_paint(&mut self, sx: f32, sy: f32, sz: f32) {
        if !(sx.is_finite() && sy.is_finite() && sz.is_finite()) {
            return;
        }
        let r = &self.rot;
        let m = &self.p.mount;
        let x = r[0][0] * sx + r[0][1] * sy + r[0][2] * sz + m.x;
        let y = r[1][0] * sx + r[1][1] * sy + r[1][2] * sz + m.y;
        self.centre.push(&self.p.centre_line, x, y);
    }

    /// Paint points of the current scan.
    pub fn paint_points(&self) -> usize {
        self.centre.points()
    }

    /// Add one LiDAR point (sensor frame). Points outside the attention
    /// corridor, or on the robot itself, are dropped here, before any storage.
    #[inline]
    pub fn ingest(&mut self, sx: f32, sy: f32, sz: f32) {
        self.n_in += 1;
        if !(sx.is_finite() && sy.is_finite() && sz.is_finite()) {
            return;
        }
        let r = &self.rot;
        let m = &self.p.mount;
        let x = r[0][0] * sx + r[0][1] * sy + r[0][2] * sz + m.x;
        let y = r[1][0] * sx + r[1][1] * sy + r[1][2] * sz + m.y;
        let z = r[2][0] * sx + r[2][1] * sy + r[2][2] * sz + m.z;
        let c = &self.p.corridor;
        if x < -c.behind || x > self.corridor_len || y.abs() > c.half_width || z > self.z_max || z < -1.5 {
            return;
        }
        let rb = &self.p.robot;
        if x.abs() < 0.5 * rb.length + 0.05 && y.abs() < 0.5 * rb.width + 0.05 {
            return; // own body
        }
        let buf = &mut self.front.as_mut().expect(FRONT_AWAY).buf;
        if !cfg!(feature = "std") && buf.len() == buf.capacity() {
            return; // microcontroller: fixed buffer is full
        }
        buf.push(Point3 { x, y, z });
    }

    pub fn process_scan(&mut self, pose: Pose2, v_meas: f32, t: f64) -> &ScanOutput {
        let ctx = self.scan_begin(pose, t);
        let mut f = self.front.take().expect(FRONT_AWAY);
        f.perceive(&self.p, ctx.pose, t);
        self.front = Some(f);
        self.scan_finish(ctx, v_meas, t)
    }

    /// First part of [`Hdm::process_scan`]: correct the pose and start the scan's clocks.
    pub fn scan_begin(&mut self, pose: Pose2, t: f64) -> ScanCtx {
        let t0 = crate::clock::Stamp::now();
        let pose = if self.p.lidar_odo.enabled { self.lodo.correct(pose) } else { pose };
        let dt = self.last_scan.map_or(0.1, |(lt, _)| ((t - lt) as f32).clamp(0.01, 1.0));
        let travelled = self.last_scan.map_or(0.0, |(_, lp)| lp.dist(&pose));
        self.last_scan = Some((t, pose));
        self.since_scan = 0.0;
        self.change_t = (self.change_t - dt).max(0.0);
        ScanCtx { pose, dt, travelled, t0 }
    }

    /// Lend the perception part out (to run [`Front::perceive`] elsewhere). Until it is
    /// back, only [`Hdm::control_tick`] may be called.
    pub fn take_front(&mut self) -> Option<Front> {
        self.front.take()
    }

    pub fn put_front(&mut self, f: Front) {
        self.front = Some(f);
    }

    /// Last part of [`Hdm::process_scan`], after [`Front::perceive`]: LiDAR odometry,
    /// edges, risk, reference, route, braking.
    pub fn scan_finish(&mut self, ctx: ScanCtx, v_meas: f32, t: f64) -> &ScanOutput {
        let fr = self.front.take().expect(FRONT_AWAY);
        self.finish(&fr, ctx, v_meas, t);
        self.front = Some(fr);
        &self.out
    }

    fn finish(&mut self, fr: &Front, ctx: ScanCtx, v_meas: f32, t: f64) {
        let ScanCtx { pose, dt, travelled, t0 } = ctx;
        let mut stage_ms = fr.stage_ms;
        let mut lap = crate::clock::Stamp::now();
        let mut mark = |i: usize| {
            stage_ms[i] = lap.ms();
            lap = crate::clock::Stamp::now();
        };
        let p = &self.p;
        // LiDAR odometry sees the height-band obstacles only, as before the low-obstacle
        // memory added remembered points.
        if p.lidar_odo.enabled {
            self.lodo.update(&fr.obs[..fr.n_band], pose, t, &p.lidar_odo);
        }
        mark(4);
        let level = fr.level_out;
        // Every drop estimate is a lower bound on the true edge distance (ground was
        // seen up to there), so keep the larger of "now" and "before minus travel".
        // With no ground in sight (blind zone just before an edge), only the memory of
        // ground seen earlier minus the distance travelled is trusted; none at all → 0.
        let dc = fr.ground.drop_ahead(&p.ground);
        #[cfg(feature = "std")]
        if dc.blind && std::env::var("HDM_DEBUG_GROUND").is_ok() {
            eprintln!("ground blind at t={t:.1} pose ({:.2},{:.2},{:.0}°) level {:?}", pose.x, pose.y, pose.yaw.to_degrees(), level);
        }
        let mem = self.drop_prev.map(|(pd, at)| (pd - at.dist(&pose)).max(0.0));
        let seen = dc.ground_until.map(|d| mem.map_or(d, |m| d.max(m)));
        let blind = dc.blind.then(|| mem.unwrap_or(0.0));
        let drop = match (seen, blind) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        self.drop_prev = drop.map(|d| (d, pose));
        let front = 0.5 * p.robot.length;
        let half_tube = 0.5 * p.robot.width + p.tau.path_margin;

        let mut out = ScanOutput {
            corridor_len: self.corridor_len,
            n_in: self.n_in,
            n_kept: fr.buf.len(),
            n_obs: fr.obs.len(),
            drop_dist: drop,
            level,
            route_step: self.step,
            odo_scale: self.lodo.k,
            ..Default::default()
        };

        if matches!(self.mode, Mode::UTurn | Mode::Done) {
            // Turning in place: the body sweeps a circle; wait while anything is inside it.
            let sweep = 0.5 * p.robot.length.hypot(p.robot.width) + p.lane.clearance;
            self.sweep_clear = !fr.obs.iter().any(|q| q.0 * q.0 + q.1 * q.1 < sweep * sweep && q.2 > p.band.min_above_ground);
            self.obstacle = None;
            self.braking = false;
            self.v_target = 0.0;
            out.mode = self.mode;
            out.proc_ms = t0.ms();
            self.out = out;
            return;
        }
        if self.mode == Mode::Turning {
            let mut vt = p.junction.turn_speed;
            let mut path: (Option<(f32, f32)>, Option<(f32, f32)>) = (None, None);
            if let Some(pl) = self.plan.as_mut() {
                pl.advance(pose.x, pose.y);
                let (nw, fw) = (pl.ahead(p.lane.near), pl.ahead(p.lane.far));
                path = (Some(pose.to_local(nw.0, nw.1)), Some(pose.to_local(fw.0, fw.1)));
                vt = vt.min((p.robot.max_lat_accel * pl.radius).sqrt());
            }
            let path_y = |x: f32| match path {
                (Some((xn, yn)), Some((xf, yf))) if xn > 0.1 && xf > xn + 0.1 => {
                    if x <= xn {
                        yn * x / xn
                    } else {
                        yn + (yf - yn) * (x - xn) / (xf - xn)
                    }
                }
                _ => 0.0,
            };
            let d = match self.plan.as_ref() {
                Some(pl) => {
                    let local: Vec<(f32, f32)> = (pl.idx..(pl.idx + 32).min(pl.pts.len())).map(|i| pose.to_local(pl.pts[i].0, pl.pts[i].1)).collect();
                    nearest_on_path(&fr.obs, &local, front, half_tube, drop)
                }
                None => nearest_in_tube(&fr.obs, front, half_tube, path_y, drop),
            };
            #[cfg(feature = "std")]
            debug_close(&fr.obs, &self.bound, d, t, "turning");
            let to = self.tau.update(d, v_meas, dt, &p.tau);
            self.obstacle = d.map(|d| (d, pose));
            self.braking = to.braking;
            self.v_target = vt;
            out.near = path.0;
            out.far = path.1;
            out.mode = Mode::Turning;
            out.obstacle_dist = d;
            out.tau = to.tau;
            out.braking = to.braking;
            out.v_target = self.v_target;
            out.proc_ms = t0.ms();
            self.out = out;
            return;
        }

        // ③ edges and held width
        self.edges.measure(&fr.obs);
        self.edges.update(pose);
        mark(6);
        let (left, right) = (self.edges.left.line, self.edges.right.line);
        if let (Some(l), Some(r)) = (left, right) {
            let w = l.y(p.lane.near) - r.y(p.lane.near);
            if w > 0.0 {
                self.w_hold = Some((w, pose));
            }
        }
        let w_hold = self.w_hold.filter(|(_, at)| at.dist(&pose) <= p.lane.width_hold_distance).map(|(w, _)| w);
        // painted lane lines: when seen, the robot's own lane (nearest boundary each side) sets the
        // reference (keep / pass), else the edge rule
        self.centre.update(&p.centre_line, pose);
        let sign = p.lane.side.sign();
        self.centre.learn_half(&p.centre_line, left, right, p.c_min(), p.lane.near, pose);
        let centre = &self.centre;
        let centre_on = centre.active(&p.centre_line, left, right, pose);
        let paint_lane = [
            centre.left().map_or(f32::NAN, |l| l.a),
            centre.right().map_or(f32::NAN, |l| l.a),
            centre.half().unwrap_or(f32::NAN),
            if centre.line().is_some() { 1.0 } else if centre_on { 2.0 } else { 0.0 },
        ];
        let lane = |x: f32, pass: bool| {
            centre
                .reference(&p.centre_line, left, right, sign, p.c_min(), x, pass, pose)
                .unwrap_or_else(|| lane_ref(p, left, right, w_hold, x, pass))
        };

        // ⑤ risk field from points between the edges (edges themselves are not "risk", nor is
        // the walkway boundary the camera marked)
        let tol = 1.5 * p.edges.inlier_tol;
        self.bound.sort_unstable();
        self.bound.dedup();
        let bound = &self.bound;
        self.drf.build(
            fr.obs.iter().filter(|q| {
                let (x, y, _) = **q;
                !near_bound(bound, x, y)
                    && x > -p.robot.length
                    && x <= p.drf.length
                    && left.map_or(true, |l| y < l.y(x) - tol)
                    && right.map_or(true, |r| y > r.y(x) + tol)
            }),
            &p.drf,
        );
        let keep = |x: f32| lane(x, false);
        let pass = |x: f32| lane(x, true);
        let rn_keep = keep(p.lane.near);
        let two_lane = rn_keep.valid && !rn_keep.narrow;
        let risk_keep = self.drf.risk(|x| keep(x).y, &p.drf);
        // A passing lane only counts if the body keeps real side clearance from everything in
        // it; with too little room on either side a person stops and waits instead.
        let pass_room = |half: f32| {
            fr.obs.iter().filter(|q| q.0 > 0.0 && q.0 <= p.drf.length).all(|q| {
                let (x, y, _) = *q;
                let between = left.map_or(true, |l| y < l.y(x) - tol) && right.map_or(true, |r| y > r.y(x) + tol) && !near_bound(bound, x, y);
                !between || (y - pass(x).y).abs() - half >= p.drf.pass_clearance
            })
        };
        let risk_pass_raw = if two_lane && pass_room(0.5 * p.robot.width) { self.drf.risk(|x| pass(x).y, &p.drf) } else { f32::INFINITY };
        let risk_pass = risk_pass_raw + p.drf.keep_side_penalty;
        let want_switch = if !self.passing && p.drf.rule {
            two_lane && risk_pass_raw.is_finite() && risk_keep > 0.0
        } else if !self.passing {
            two_lane && risk_keep > risk_pass + p.drf.hysteresis
        } else {
            let beside = self.drf.beside(|x| keep(x).y, p.robot.length, half_tube);
            // like a driver overtaking: back to the kept lane only once past the obstacle
            let passed = self.pass_obj.map_or(true, |(wx, wy)| pose.to_local(wx, wy).0 < -(0.5 * p.robot.length + 0.5));
            (!two_lane || p.drf.rule || risk_pass > risk_keep + p.drf.hysteresis) && !beside && passed
        };
        self.switch_t = if want_switch { self.switch_t + dt } else { 0.0 };
        if self.switch_t >= p.drf.switch_time {
            self.passing = !self.passing;
            self.switch_t = 0.0;
            self.change_t = 3.0;
            self.pass_obj = if self.passing {
                // the nearest obstacle in the kept lane ahead is what we are passing
                fr.obs
                    .iter()
                    .filter(|q| q.0 > 0.0 && q.0 < p.drf.length && (q.1 - keep(q.0).y).abs() < half_tube && !near_bound(bound, q.0, q.1))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|q| pose.to_world(q.0, q.1))
            } else {
                None
            };
        }
        // give up on an obstacle that is far behind (or was never there) after a while
        if let Some((wx, wy)) = self.pass_obj {
            if pose.to_local(wx, wy).0 < -(p.robot.length + 3.0) {
                self.pass_obj = None;
            }
        }

        // ③ reference (centre of the kept half), rate-limited like a person easing over
        let mut rn = lane(p.lane.near, self.passing);
        let mut rf = lane(p.lane.far, self.passing);
        // Straight walkway: both edges measured (not predicted) and parallel.
        let consistent = match (left, right) {
            (Some(l), Some(r)) => !self.edges.left.held && !self.edges.right.held && (l.b - r.b).abs() < 0.12 && rn.valid,
            _ => false,
        };
        if consistent && !self.passing {
            let (l, r) = (left.unwrap(), right.unwrap());
            let kept = if p.lane.side == Side::Left { l.y(p.lane.near) } else { r.y(p.lane.near) };
            // One scan's edge slopes are noisy (a few degrees); a driver's sense of the
            // walkway direction is an average, so smooth it.
            let meas = wrap_angle(pose.yaw + (0.5 * (l.b + r.b)).atan());
            // A single scan far off the remembered heading (a side walkway pulling one edge, a
            // bend's start) is an outlier on a measured leg; only a lasting change replaces it.
            let heading = match self.straight {
                Some(prev) if prev.measured && wrap_angle(meas - prev.heading).abs() < 0.2 => {
                    self.straight_rej = 0;
                    Some(wrap_angle(prev.heading + 0.05 * wrap_angle(meas - prev.heading)))
                }
                Some(prev) if prev.measured && self.straight_rej < STRAIGHT_REJECT_MAX => {
                    self.straight_rej += 1;
                    None
                }
                #[allow(unused_variables)]
                prev => {
                    #[cfg(feature = "std")]
                    if std::env::var("HDM_DEBUG").is_ok() && prev.is_some_and(|p| p.measured) {
                        eprintln!("straight heading reset {:.0}° -> {:.0}° at ({:.2},{:.2})", prev.unwrap().heading.to_degrees(), meas.to_degrees(), pose.x, pose.y);
                    }
                    self.straight_rej = 0;
                    Some(meas)
                }
            };
            if let Some(heading) = heading {
                self.straight = Some(Straight {
                    heading,
                    point: pose.to_world(p.lane.near, rn.y),
                    width: rn.width,
                    ref_off: (kept - rn.y).abs(),
                    at: pose,
                    measured: true,
                });
            }
        } else if !centre_on && (!self.passing || !(rn.valid && rf.valid)) {
            // Junction or bend ahead, or the edges are lost: keep the remembered straight lane
            // line, like a driver holding course. While overtaking it is only a fallback.
            let edges_ok = rn.valid && rf.valid;
            if let Some(st) = self.straight.filter(|st| st.at.dist(&pose) <= p.junction.hold_straight && (st.measured || !edges_ok)) {
                let mut line = st.line_in(&pose);
                if self.passing {
                    // the passing lane is the centre of the other half
                    line.a -= p.lane.side.sign() * (st.width - 2.0 * st.ref_off).max(0.0);
                }
                rn = crate::reference::RefOut { y: line.y(p.lane.near), width: st.width, narrow: false, valid: true };
                rf = crate::reference::RefOut { y: line.y(p.lane.far), width: st.width, narrow: false, valid: true };
            }
        }
        if rn.valid && rf.valid {
            if self.mode == Mode::NoReference {
                self.mode = Mode::Follow;
            }
            let (xn, xf) = (p.lane.near, p.lane.far);
            let (mut yn, mut yf) = (rn.y, rf.y);
            self.ref_raw0 = yn - (yf - yn) / (xf - xn) * xn;
            if self.lane_bias != 0.0 && !self.passing {
                // camera correction (not while overtaking: the passing lane is the LiDAR's own
                // choice around an obstacle), never closer than c_min to a LiDAR edge
                let c = p.c_min();
                let shift = |x: f32, y: f32| {
                    let mut v = y + self.lane_bias;
                    if let Some(l) = left {
                        v = v.min(l.y(x) - c);
                    }
                    if let Some(r) = right {
                        v = v.max(r.y(x) + c);
                    }
                    v
                };
                yn = shift(xn, yn);
                yf = shift(xf, yf);
            }
            // With no previous reference (start, after a turn) ease over from where the robot is.
            {
                let prev = self.ref_line.map_or(Line { a: 0.0, b: 0.0 }, |(pl, pp)| pl.transform(&pp, &pose));
                // Lateral change is tied to distance travelled (a path angle, like a person
                // easing over), with only a tiny time term so it can still settle when stopped.
                let rate = if self.change_t > 0.0 { p.lane.change_rate } else { p.lane.ref_rate };
                let lim = rate * travelled + 0.02 * dt;
                yn = prev.y(xn) + (yn - prev.y(xn)).clamp(-lim, lim);
                yf = prev.y(xf) + (yf - prev.y(xf)).clamp(-lim, lim);
            }
            let b = (yf - yn) / (xf - xn);
            self.ref_line = Some((Line { a: yn - b * xn, b }, pose));
            self.near_w = Some(pose.to_world(xn, yn));
            self.far_w = Some(pose.to_world(xf, yf));
            out.near = Some((xn, yn));
            out.far = Some((xf, yf));
            out.width = (rn.width > 0.0).then_some(rn.width);
            out.narrow = rn.narrow;
        } else {
            self.mode = Mode::NoReference;
            self.ref_raw0 = f32::NAN;
            self.ref_line = None;
            self.near_w = None;
            self.far_w = None;
        }

        // ④ openings and route
        if let Some(st) = self.route.get(self.step).copied() {
            let (raw, line) = match st.side {
                Side::Left => (&self.edges.left.raw, left),
                Side::Right => (&self.edges.right.raw, right),
            };
            let cands = junction::detect(raw, &self.edges.xs, line, &fr.free, &fr.obs, &p.junction, st.side, p.edges.slice);
            self.junction.update(&cands, pose, &p.junction);
            out.candidates = cands.clone();
            let (lx, ly, lh, lo) = *self.leg.get_or_insert((pose.x, pose.y, pose.yaw, 0.0));
            let lh = self.straight.map_or(lh, |s| s.heading);
            self.seg_travel = (pose.x - lx) * lh.cos() + (pose.y - ly) * lh.sin() + lo;
            if st.action != junction::Action::Turn {
                // U-turn / stop at the map distance, or earlier if the way is blocked close to it
                // (the end of the walkway, a closed door): no point waiting there for ever.
                let dist = st.dist.unwrap_or(f32::INFINITY);
                let blocked = self.v < 0.03 && self.seg_travel > dist - 8.0 && self.obstacle.is_some_and(|(d, _)| d < 1.5);
                self.wait_t = if blocked { self.wait_t + dt } else { 0.0 };
                if self.seg_travel >= dist || self.wait_t > 3.0 {
                    self.wait_t = 0.0;
                    if st.action == junction::Action::UTurn {
                        self.mode = Mode::UTurn;
                        self.uturn_target = wrap_angle(lh + core::f32::consts::PI);
                        self.dwell_t = 0.0;
                    } else {
                        self.mode = Mode::Done;
                    }
                }
            }
            let target = if st.action != junction::Action::Turn { None } else { match st.dist {
                // Map prior: the confirmed opening closest to where the map says it is.
                Some(dist) => {
                    use crate::turn_policy as tp;
                    let ahead = dist - self.seg_travel;
                    // best confirmed opening near the expected place
                    let near_open = |win: f32| {
                        self.junction
                            .openings
                            .iter()
                            .filter(|o| o.index.is_some())
                            .map(|o| (o, pose.to_local(o.wx, o.wy).0))
                            .filter(|(_, x)| (x - ahead).abs() <= win)
                            .min_by(|a, b| (a.1 - ahead).abs().total_cmp(&(b.1 - ahead).abs()))
                            .map(|(o, x)| (o.clone(), x))
                    };
                    let seen_rule = near_open(p.junction.prior_window);
                    let rule = if seen_rule.is_some() { 1 } else if ahead <= p.junction.prior_commit { 3 } else { 0 };
                    let action = if self.turn_policy.is_some() && ahead <= p.junction.policy_from {
                        let seen = near_open(p.junction.policy_window);
                        let inp = tp::TurnInputs {
                            ahead,
                            seen: seen.as_ref().map(|(o, x)| (*x, o.cross_w, o.seen)),
                            straight_measured: self.straight.is_some_and(|s| s.measured),
                            straight_age: self.straight.map(|s| s.at.dist(&pose)),
                            left_valid: left.is_some(),
                            right_valid: right.is_some(),
                            width: if rn.valid { rn.width } else { 0.0 },
                            v: self.v,
                            obstacle: self.obstacle.map(|(d, _)| d),
                            passing: self.passing,
                            side: st.side.sign(),
                            odo_k: self.lodo.k,
                            leg: dist,
                        };
                        let feats = tp::features(&inp);
                        let mask = [true, seen.is_some(), true, true, true];
                        let step = self.step;
                        let mut a = self.turn_policy.as_mut().unwrap().decide(step, &feats, &mask, rule);
                        if a >= tp::N_ACT || !mask[a] {
                            a = 0;
                        }
                        // never drive past for ever: 3 m beyond the mapped turn, turn by the map
                        if a == 0 && ahead < -3.0 {
                            a = 3;
                        }
                        (a, seen)
                    } else {
                        (rule, seen_rule)
                    };
                    match action {
                        (0, _) => None,
                        (1, seen) => seen.map(|(o, _)| o),
                        (a, _) => {
                            // Turn where the map (corrected odometry) says the cross walkway is.
                            let shift = tp::MAP_SHIFT[(a - 2).min(2)];
                            if self.straight.is_none() {
                                // No straight stretch with both edges was seen on this leg: take the
                                // leg's heading from odometry and assume the robot is on its lane.
                                let w = rn.width.max(p.two_lane_width());
                                let ref_off = (p.lane.alpha * w).clamp(p.c_min(), p.lane.c_max.max(p.c_min()));
                                self.straight = Some(Straight { heading: lh, point: (pose.x, pose.y), width: w, ref_off, at: pose, measured: false });
                            }
                            self.straight.map(|stg| {
                                let at = (ahead + shift).max(0.0);
                                let (wx, wy) = (pose.x + at * stg.heading.cos(), pose.y + at * stg.heading.sin());
                                junction::Opening { wx, wy, width: 0.0, cross_w: stg.width, seen: 0, index: None }
                            })
                        }
                    }
                }
                None => self.junction.target(st.count).cloned(),
            }};
            if let Some(o) = target {
                if let Some(stg) = self.straight {
                    // Plan a smooth arc into the opening as soon as it is confirmed.
                    let pts: Vec<(f32, f32)> = fr.obs.iter().map(|q| pose.to_world(q.0, q.1)).collect();
                    let pl = turn::plan(&pose, &stg, (o.wx, o.wy), o.cross_w, st.side, p, &pts, p.junction.turn_inner_radius);
                    #[cfg(feature = "std")]
                    if std::env::var("HDM_DEBUG").is_ok() {
                        let (ex, ey) = pl.pts[pl.end_idx];
                        eprintln!("plan turn {:?} at pose ({:.2},{:.2},{:.0}°) O=({:.2},{:.2}) seen={} cross_w={:.2} r={:.2} end=({:.2},{:.2}) leg={:.1} s.w={:.2} s.ref={:.2} shift={:.2} legorig={:?}",
                            st.side, pose.x, pose.y, pose.yaw.to_degrees(), o.wx, o.wy, o.seen, o.cross_w, pl.radius, ex, ey, self.seg_travel, stg.width, stg.ref_off, pl.corner_shift, self.leg);
                    }
                    self.turn_target = pl.heading_out;
                    self.plan = Some(pl);
                    self.mode = Mode::Turning;
                } else if pose.to_local(o.wx, o.wy).0 <= p.junction.trigger_x {
                    self.mode = Mode::Turning;
                    self.turn_target = wrap_angle(pose.yaw + st.side.sign() * FRAC_PI_2);
                }
            }
            out.openings_confirmed = self.junction.confirmed;
        }

        // ⑤ tau braking on the path tube (also covers drop-offs)
        let path = (out.near, out.far);
        let path_y = |x: f32| match path {
            (Some((xn, yn)), Some((xf, yf))) => {
                if x <= xn {
                    yn * x / xn
                } else {
                    yn + (yf - yn) * (x - xn) / (xf - xn)
                }
            }
            _ => 0.0,
        };
        let d = nearest_in_tube(&fr.obs, front, half_tube, path_y, drop);
        #[cfg(feature = "std")]
        debug_close(&fr.obs, &self.bound, d, t, "follow");
        let to = self.tau.update(d, v_meas, dt, &p.tau);
        self.obstacle = d.map(|d| (d, pose));
        self.braking = to.braking;

        // ⑥ re-check the kept edge
        let (raw, pred) = match p.lane.side {
            Side::Left => (&self.edges.left.raw, self.edges.left.predicted),
            Side::Right => (&self.edges.right.raw, self.edges.right.predicted),
        };
        self.recheck.update(raw, &self.edges.xs, pred, p.lane.side.sign(), &p.recheck, dt);

        // speed target: min over risk, confidence, narrow path, curve
        let vmax = p.robot.max_speed;
        let risk_now = if self.passing { risk_pass_raw } else { risk_keep };
        let mut vt = if p.drf.rule { vmax } else { vmax * (1.0 - risk_now / p.drf.risk_max).clamp(p.drf.min_speed_frac, 1.0) };
        vt = vt.min(vmax * self.recheck.speed_factor(&p.recheck));
        if out.narrow {
            vt = vt.min(p.lane.narrow_speed);
        }
        if let Some((xf, yf)) = out.far {
            let k = 2.0 * yf / (xf * xf + yf * yf);
            if k.abs() > 1e-3 {
                vt = vt.min((p.robot.max_lat_accel / k.abs()).sqrt());
            }
        }
        if self.mode == Mode::NoReference {
            vt = 0.0;
        }
        self.v_target = vt;

        out.mode = self.mode;
        out.left = left;
        out.right = right;
        out.left_held = self.edges.left.held;
        out.right_held = self.edges.right.held;
        out.passing = self.passing;
        out.risk_keep = risk_keep;
        out.risk_pass = if two_lane { risk_pass_raw } else { -1.0 };
        out.obstacle_dist = d;
        out.tau = to.tau;
        out.braking = to.braking;
        out.coverage = self.recheck.coverage;
        out.residual = self.recheck.residual;
        out.confidence = self.recheck.conf;
        out.v_target = vt;
        out.paint_lane = paint_lane;
        out.lane = crate::lane_view::lane_view(
            &crate::lane_view::LaneInputs {
                left,
                right,
                left_held: self.edges.left.held,
                right_held: self.edges.right.held,
                w_hold,
                side: p.lane.side,
                half_width: 0.5 * p.robot.width,
                two_lane_width: p.two_lane_width(),
                v: v_meas,
                recheck_conf: self.recheck.conf,
                passing: self.passing,
                following: self.mode == Mode::Follow,
            },
            &crate::lane_view::LaneViewP::default(),
        );
        mark(7);
        out.stage_ms = stage_ms;
        out.proc_ms = t0.ms();
        self.out = out;
    }

    /// Use a learned turn decision instead of the hand-written rule (None = rule).
    pub fn set_turn_policy(&mut self, policy: Option<Box<dyn crate::turn_policy::TurnPolicy>>) {
        self.turn_policy = policy;
    }

    /// The odometry pose after the LiDAR scale correction (odometry frame).
    /// Shift the lane reference sideways (m, + = left) — the camera lane monitor's correction.
    pub fn set_lane_bias(&mut self, b: f32) {
        self.lane_bias = if b.is_finite() { b } else { 0.0 };
    }

    /// Lateral position of the unshifted reference at the robot base (robot frame of the last
    /// scan; NaN without a reference).
    pub fn ref_raw0(&self) -> f32 {
        self.ref_raw0
    }

    pub fn corrected_pose(&self) -> Pose2 {
        self.lodo.pose
    }

    /// Odometry scale learnt so far.
    pub fn out_k(&self) -> f32 {
        self.lodo.k
    }

    /// One control step. `pose` is the latest odometry pose.
    pub fn control_tick(&mut self, pose: Pose2, dt: f32) -> Cmd {
        let dt = dt.clamp(1e-3, 0.2);
        let pose = if self.p.lidar_odo.enabled { self.lodo.correct(pose) } else { pose };
        self.since_scan += dt;
        let p = &self.p;
        let stale = self.since_scan > p.safety.scan_timeout;
        let (mut vt, mut wt) = (0.0f32, 0.0f32);
        let mut finish_turn = false;
        let mut finish_uturn = false;
        match self.mode {
            Mode::Turning if self.plan.is_some() => {
                let pl = self.plan.as_mut().unwrap();
                pl.advance(pose.x, pose.y);
                let (nw, fw) = (pl.ahead(p.lane.near), pl.ahead(p.lane.far));
                let (xn, yn) = pose.to_local(nw.0, nw.1);
                let (xf, yf) = pose.to_local(fw.0, fw.1);
                let w_max = p.robot.max_yaw_rate.min(p.robot.max_lat_accel / self.v.max(0.1));
                wt = if p.two_point.pure_pursuit {
                    let (x, y) = if p.two_point.pp_look > 0.0 {
                        let q = pl.ahead(p.two_point.pp_look);
                        pose.to_local(q.0, q.1)
                    } else {
                        (xf, yf)
                    };
                    pure_pursuit(self.v, x, y, w_max, p.two_point.pp_gain)
                } else {
                    self.two_point.step(yn.atan2(xn.max(0.2)), yf.atan2(xf.max(0.5)), dt, &p.two_point, w_max, p.robot.max_yaw_accel)
                };
                vt = self.v_target;
                finish_turn = pl.done();
                // Blocked on the arc (someone standing in the corner, a kerb cut too close):
                // after a while give the arc up and drive the new walkway's lane like normal
                // driving, which can steer and pass around things; the arc cannot.
                let blocked = self.v < 0.03 && self.obstacle.is_some_and(|(d, _)| d < 1.0);
                self.wait_t = if blocked { self.wait_t + dt } else { 0.0 };
                if self.wait_t > p.junction.turn_give_up {
                    self.wait_t = 0.0;
                    finish_turn = true;
                }
            }
            Mode::Turning => {
                let err = wrap_angle(self.turn_target - pose.yaw);
                wt = (p.junction.turn_gain * err).clamp(-p.junction.turn_yaw_rate, p.junction.turn_yaw_rate);
                vt = p.junction.turn_speed;
                finish_turn = err.abs() < p.junction.heading_tol_deg.to_radians();
            }
            Mode::Follow => {
                if let (Some(nw), Some(fw)) = (self.near_w, self.far_w) {
                    let (xn, yn) = pose.to_local(nw.0, nw.1);
                    let (xf, yf) = pose.to_local(fw.0, fw.1);
                    let thn = yn.atan2(xn.max(0.2));
                    let thf = yf.atan2(xf.max(0.5));
                    // Comfortable lateral acceleration caps the yaw rate: |ω| ≤ a_lat / v.
                    let w_max = p.robot.max_yaw_rate.min(p.robot.max_lat_accel / self.v.max(0.1));
                    wt = if p.two_point.pure_pursuit {
                        let (x, y) = if p.two_point.pp_look > 0.0 {
                            // point at pp_look on the straight line through the near and far points
                            let t = (p.two_point.pp_look - p.lane.near) / (p.lane.far - p.lane.near).max(0.1);
                            (xn + t * (xf - xn), yn + t * (yf - yn))
                        } else {
                            (xf, yf)
                        };
                        pure_pursuit(self.v, x, y, w_max, p.two_point.pp_gain)
                    } else {
                        self.two_point.step(thn, thf, dt, &p.two_point, w_max, p.robot.max_yaw_accel)
                    };
                    vt = self.v_target;
                }
            }
            Mode::NoReference | Mode::Done => {}
            Mode::UTurn => {
                self.dwell_t += dt;
                if self.dwell_t >= p.junction.uturn_dwell && self.sweep_clear {
                    let err = wrap_angle(self.uturn_target - pose.yaw);
                    // start towards the kept side; near the end just close the error
                    let dir = if err.abs() > 2.6 { p.lane.side.sign() } else { err.signum() };
                    wt = dir * (p.junction.turn_gain * err.abs()).clamp(0.12, p.junction.uturn_yaw_rate);
                    finish_uturn = err.abs() < p.junction.heading_tol_deg.to_radians();
                }
            }
        }

        // obstacle / drop ahead: tau braking + physical stopping limit
        let (mut a_brake, mut emergency) = (0.0f32, false);
        if let Some((d0, at)) = self.obstacle {
            let d = d0 - at.dist(&pose);
            let gap = d - p.tau.stop_gap;
            if d <= p.tau.emergency_gap {
                emergency = true;
                vt = 0.0;
            } else if gap <= 0.02 {
                vt = 0.0; // reached the stop gap: normal stop
            } else {
                if self.braking && !p.tau.threshold {
                    a_brake = tau_decel(self.v, gap);
                    vt = vt.min((self.v - a_brake * dt).max(0.0));
                }
                vt = vt.min((2.0 * p.robot.max_decel * gap).max(0.0).sqrt());
            }
        }
        if stale {
            vt = 0.0;
            wt = 0.0;
        }

        let dv = vt - self.v;
        let up = p.robot.max_accel * dt;
        let down = if emergency || stale { p.robot.emergency_decel } else { p.robot.max_decel.max(a_brake) } * dt;
        self.v = (self.v + dv.clamp(-down, up)).max(0.0);

        let follow = self.mode == Mode::Follow && !stale;
        if follow && self.v < 0.03 && vt < 0.03 {
            // Standing still (e.g. waiting behind someone): do not spin in place.
            self.two_point.reset();
            self.w = 0.0;
        } else if follow {
            self.w = wt;
        } else {
            let lw = p.robot.max_yaw_accel * dt;
            self.w += (wt - self.w).clamp(-lw, lw);
        }
        if finish_turn {
            self.finish_turn(pose);
        }
        if finish_uturn {
            self.finish_turn(pose);
            // the new leg starts here, heading back
            self.leg = Some((pose.x, pose.y, self.uturn_target, 0.0));
            self.v = 0.0;
            self.w = 0.0;
        }
        Cmd { v: self.v, w: self.w }
    }

    fn finish_turn(&mut self, pose: Pose2) {
        self.mode = Mode::Follow;
        self.straight_rej = 0;
        // The arc ends about one radius past the corner of the previous leg.
        // The next leg is measured from the corner of the walkway centre lines.
        self.leg = self.plan.as_ref().map(|pl| (pl.corner.0, pl.corner.1, pl.heading_out, pl.corner_shift));
        // Keep driving along the planned exit lane until the new walkway's edges are seen
        // (a person does not stop dead after a corner because the kerb is hard to see).
        self.straight = self.plan.as_ref().map(|pl| {
            let end = pl.pts[pl.end_idx];
            let at = pose;
            Straight { heading: pl.heading_out, point: end, width: pl.new_width, ref_off: pl.new_ref_off, at, measured: false }
        });
        self.plan = None;
        self.step += 1;
        self.edges.reset();
        self.junction.reset();
        self.two_point.reset();
        self.tau.reset();
        self.recheck = Recheck::default();
        self.ref_line = None;
        self.near_w = None;
        self.far_w = None;
        self.passing = false;
        self.pass_obj = None;
        self.w_hold = None;
        self.centre.reset();
        self.obstacle = None;
        self.drop_prev = None;
    }
}

/// Like `nearest_in_tube` but along a sampled path (robot frame, 0.25 m apart):
/// the distance travelled along the path before the robot body would reach an
/// obstacle point. Used on turn arcs, where straight-line tubes cut the corner.
fn nearest_on_path(obs: &[(f32, f32, f32)], path: &[(f32, f32)], front: f32, half: f32, drop: Option<f32>) -> Option<f32> {
    let mut d = drop.map(|dd| (dd - front).max(0.0));
    for &(x, y, _) in obs {
        if x * x + y * y > 100.0 {
            continue;
        }
        for (i, &(px, py)) in path.iter().enumerate() {
            if crate::turn::within(x - px, y - py, half) {
                let dd = (i as f32 * 0.25 - front + 0.5 * half).max(0.0);
                if d.map_or(true, |c| dd < c) {
                    d = Some(dd);
                }
                break;
            }
        }
    }
    d
}

/// Free distance from the robot front to the nearest obstacle (or drop) inside
/// the tube of half-width `half` around the planned path `path_y(x)`.
fn nearest_in_tube(obs: &[(f32, f32, f32)], front: f32, half: f32, path_y: impl Fn(f32) -> f32, drop: Option<f32>) -> Option<f32> {
    let mut d = drop.map(|dd| (dd - front).max(0.0));
    for &(x, y, _) in obs {
        if x <= front || (y - path_y(x)).abs() > half {
            continue;
        }
        let dd = x - front;
        if d.map_or(true, |c| dd < c) {
            d = Some(dd);
        }
    }
    d
}

/// Cell key of a robot-frame position for [`Hdm::ingest_boundary`] (0.15 m cells, ±76 m).
fn bound_key(x: f32, y: f32) -> Option<u32> {
    let (i, j) = ((x / BOUND_CELL).floor() as i32 + 512, (y / BOUND_CELL).floor() as i32 + 512);
    ((0..1024).contains(&i) && (0..1024).contains(&j)).then_some(((i as u32) << 10) | j as u32)
}

const BOUND_CELL: f32 = 0.15;

/// Scans (about 1 s) a disagreeing edge heading must last before it replaces the remembered one.
const STRAIGHT_REJECT_MAX: u32 = 10;

/// Within one cell of a walkway-boundary point (`keys` sorted).
fn near_bound(keys: &[u32], x: f32, y: f32) -> bool {
    if keys.is_empty() {
        return false;
    }
    let Some(k) = bound_key(x, y) else { return false };
    let (i, j) = ((k >> 10) as i32, (k & 1023) as i32);
    (-1..=1).any(|di| (-1..=1).any(|dj| {
        let (a, b) = (i + di, j + dj);
        (0..1024).contains(&a) && (0..1024).contains(&b) && keys.binary_search(&(((a as u32) << 10) | b as u32)).is_ok()
    }))
}

/// HDM_DEBUG: what stops the robot close in front (about once a second while it is < 0.7 m).
#[cfg(feature = "std")]
fn debug_close(obs: &[(f32, f32, f32)], bound: &[u32], d: Option<f32>, t: f64, what: &str) {
    if std::env::var("HDM_DEBUG").is_err() || !d.is_some_and(|d| d < 0.7) || (t * 10.0) as i64 % 10 != 0 {
        return;
    }
    let mut c: Vec<_> = obs.iter().filter(|q| q.0 > 0.0 && q.0 < 1.6 && q.1.abs() < 0.8).collect();
    c.sort_by(|a, b| a.0.total_cmp(&b.0));
    let s: Vec<String> = c.iter().take(8).map(|q| format!("({:.2},{:+.2},h{:.2}{})", q.0, q.1, q.2, if near_bound(bound, q.0, q.1) { ",B" } else { "" })).collect();
    eprintln!("close {what} t={t:.1} d={:.2} n={} {}", d.unwrap(), c.len(), s.join(" "));
}

/// Debug accessors (offline replay, `examples/replay_scans.rs`).
impl Hdm {
    /// Standard error of the last levelling pitch.
    pub fn level_sd(&self) -> f32 {
        self.front.as_ref().map_or(0.0, |f| f.level.a_sd)
    }

    /// Ground cells the last levelling fit used (sensor-height frame, before levelling).
    pub fn level_cells(&self) -> Vec<(f32, f32, f32)> {
        self.front.as_ref().map_or_else(Vec::new, |f| f.level.cells().to_vec())
    }
}

/// Ablation baseline for two-point steering: pure pursuit to the far point.
fn pure_pursuit(v: f32, x: f32, y: f32, w_max: f32, gain: f32) -> f32 {
    let l2 = (x * x + y * y).max(0.25);
    (gain * v.max(0.1) * 2.0 * y / l2).clamp(-w_max, w_max)
}
