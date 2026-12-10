//! Minimal world + multi-beam LiDAR ray caster + unicycle robot, used by the
//! tests, the `sim` example and the benchmark. Not a physics simulator: the
//! robot follows commands exactly, so results show the algorithm, not the
//! drive train.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::Params;
use crate::pipeline::{Hdm, ScanOutput};
use crate::types::{wrap_angle, Cmd, Point3, Pose2};

/// Vertical wall segment from (x1, y1) to (x2, y2), between heights z0 and z1.
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub z0: f32,
    pub z1: f32,
}

#[derive(Clone, Debug, Default)]
pub struct World {
    pub walls: Vec<Wall>,
    /// Ground drops by `depth` for world x ≥ `x` (a curb or step down across the path).
    pub drop: Option<(f32, f32)>,
}

impl World {
    pub fn wall(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, h: f32) {
        self.walls.push(Wall { x1, y1, x2, y2, z0: 0.0, z1: h });
    }

    /// Axis-aligned box centred at (cx, cy) with size sx × sy and height h.
    pub fn boxed(&mut self, cx: f32, cy: f32, sx: f32, sy: f32, h: f32) {
        let (x0, x1, y0, y1) = (cx - 0.5 * sx, cx + 0.5 * sx, cy - 0.5 * sy, cy + 0.5 * sy);
        self.wall(x0, y0, x1, y0, h);
        self.wall(x1, y0, x1, y1, h);
        self.wall(x1, y1, x0, y1, h);
        self.wall(x0, y1, x0, y0, h);
    }

    /// Box of size sx × sy rotated by `yaw`, centred at (cx, cy), between heights z0 and z1.
    #[allow(clippy::too_many_arguments)]
    pub fn obox(&mut self, cx: f32, cy: f32, sx: f32, sy: f32, yaw: f32, z0: f32, z1: f32) {
        let (s, c) = yaw.sin_cos();
        let corner = |u: f32, v: f32| (cx + c * u - s * v, cy + s * u + c * v);
        let p = [corner(-sx / 2.0, -sy / 2.0), corner(sx / 2.0, -sy / 2.0), corner(sx / 2.0, sy / 2.0), corner(-sx / 2.0, sy / 2.0)];
        for k in 0..4 {
            let (a, b) = (p[k], p[(k + 1) % 4]);
            self.walls.push(Wall { x1: a.0, y1: a.1, x2: b.0, y2: b.1, z0, z1 });
        }
    }

    /// Straight path along +x: building wall on the left, 0.15 m curb on the right.
    pub fn straight(len: f32, y_left: f32, y_right: f32) -> World {
        let mut w = World::default();
        w.wall(-3.0, y_left, len, y_left, 3.0);
        w.wall(-3.0, y_right, len, y_right, 0.15);
        w
    }
}

#[inline]
fn ray_wall(sx: f32, sy: f32, dx: f32, dy: f32, w: &Wall) -> Option<f32> {
    let (ex, ey) = (w.x2 - w.x1, w.y2 - w.y1);
    let den = dx * ey - dy * ex;
    if den.abs() < 1e-9 {
        return None;
    }
    let (ax, ay) = (w.x1 - sx, w.y1 - sy);
    let t = (ax * ey - ay * ex) / den;
    let u = (ax * dy - ay * dx) / den;
    (t > 0.0 && (0.0..=1.0).contains(&u)).then_some(t)
}

#[inline]
fn rand01(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x as f32 / u32::MAX as f32
}

/// Spinning multi-beam LiDAR mounted level at (mount_x, 0, mount_z).
#[derive(Clone, Debug)]
pub struct Lidar {
    pub beams_deg: Vec<f32>,
    pub az_res_deg: f32,
    pub az_half_span_deg: f32,
    pub max_range: f32,
    pub noise: f32,
    pub mount_x: f32,
    pub mount_z: f32,
}

impl Default for Lidar {
    fn default() -> Self {
        Self {
            beams_deg: (0..16).map(|i| -15.0 + 2.0 * i as f32).collect(),
            az_res_deg: 0.4,
            az_half_span_deg: 180.0,
            max_range: 30.0,
            noise: 0.01,
            mount_x: 0.2,
            mount_z: 0.45,
        }
    }
}

impl Lidar {
    /// Points in the sensor frame.
    pub fn scan(&self, world: &World, pose: Pose2, out: &mut Vec<Point3>, rng: &mut u32) {
        out.clear();
        self.scan_each(world, pose, rng, |q| out.push(q));
    }

    /// Same points as [`Lidar::scan`], handed over one at a time instead of stored
    /// (a microcontroller has no room for a whole scan).
    pub fn scan_each(&self, world: &World, pose: Pose2, rng: &mut u32, mut f: impl FnMut(Point3)) {
        self.cast(world, pose, rng, None, |_, _, t, (sx, sy, sz), (dx, dy, dz)| {
            let (wx, wy, wz) = (sx + t * dx, sy + t * dy, sz + t * dz);
            let (bx, by) = pose.to_local(wx, wy);
            f(Point3::new(bx - self.mount_x, by, wz - sz));
        });
    }

    /// Raw returns as a spinning sensor reports them: beam index, azimuth step and the
    /// measured range (noise included). Same rays and random numbers as [`Lidar::scan_each`].
    pub fn scan_rays(&self, world: &World, pose: Pose2, rng: &mut u32, mut f: impl FnMut(usize, usize, f32)) {
        self.cast(world, pose, rng, None, |b, k, t, _, _| f(b, k, t));
    }

    /// Like [`Lidar::scan_rays`] for a sensor mounted with a small unknown tilt
    /// (`pitch`, `roll` in rad). The sensor still reports ranges on its own beam grid, so
    /// a point decoded with the nominal directions appears rotated by
    /// `R = R_roll(roll) * R_pitch(pitch)` (the rotation `site_dr` applies to its points:
    /// `x' = cos p x - sin p z`, ...). The rays therefore leave the sensor along `R^-1 d`.
    pub fn scan_rays_tilted(&self, world: &World, pose: Pose2, rng: &mut u32, pitch: f32, roll: f32, mut f: impl FnMut(usize, usize, f32)) {
        let (sp, cp) = pitch.sin_cos();
        let (sr, cr) = roll.sin_cos();
        self.cast(world, pose, rng, Some((sp, cp, sr, cr)), |b, k, t, _, _| f(b, k, t));
    }

    /// Azimuth steps per scan.
    pub fn n_az(&self) -> usize {
        (2.0 * self.az_half_span_deg / self.az_res_deg).round() as usize
    }

    /// Azimuth of step `k` in the sensor frame (rad).
    pub fn az_rad(&self, k: usize) -> f32 {
        (-self.az_half_span_deg + (k as f32 + 0.5) * self.az_res_deg).to_radians()
    }

    #[allow(clippy::type_complexity)]
    fn cast(
        &self,
        world: &World,
        pose: Pose2,
        rng: &mut u32,
        tilt: Option<(f32, f32, f32, f32)>,
        mut f: impl FnMut(usize, usize, f32, (f32, f32, f32), (f32, f32, f32)),
    ) {
        let (sx, sy) = pose.to_world(self.mount_x, 0.0);
        let sz = self.mount_z;
        let n_az = self.n_az();
        // Only walls that can be within range (large worlds).
        let near: Vec<&Wall> = world
            .walls
            .iter()
            .filter(|w| {
                let (ex, ey) = (w.x2 - w.x1, w.y2 - w.y1);
                let l2 = (ex * ex + ey * ey).max(1e-9);
                let t = (((sx - w.x1) * ex + (sy - w.y1) * ey) / l2).clamp(0.0, 1.0);
                let (dx, dy) = (w.x1 + t * ex - sx, w.y1 + t * ey - sy);
                dx * dx + dy * dy <= self.max_range * self.max_range
            })
            .collect();
        for (b, &el) in self.beams_deg.iter().enumerate() {
            let (dz, ce) = el.to_radians().sin_cos();
            for k in 0..n_az {
                let az = self.az_rad(k);
                let (dx, dy, dz) = match tilt {
                    None => {
                        let (s, c) = (pose.yaw + az).sin_cos();
                        (ce * c, ce * s, dz)
                    }
                    Some((sp, cp, sr, cr)) => {
                        // sensor-frame direction, un-rolled then un-pitched, then turned by yaw
                        let (sa, ca) = az.sin_cos();
                        let (x2, y2, z2) = (ce * ca, ce * sa, dz);
                        let (y1, z1) = (cr * y2 - sr * z2, sr * y2 + cr * z2);
                        let (x0, z0) = (cp * x2 + sp * z1, -sp * x2 + cp * z1);
                        let (sy, cy) = pose.yaw.sin_cos();
                        (cy * x0 - sy * y1, sy * x0 + cy * y1, z0)
                    }
                };
                let mut best = self.max_range;
                for w in &near {
                    if let Some(t) = ray_wall(sx, sy, dx, dy, w) {
                        let z = sz + t * dz;
                        if t < best && z >= w.z0 && z <= w.z1 {
                            best = t;
                        }
                    }
                }
                if dz < -1e-4 {
                    let mut t = -sz / dz;
                    if let Some((x0, depth)) = world.drop {
                        if sx + t * dx >= x0 {
                            t = (-depth - sz) / dz;
                        }
                    }
                    best = best.min(t);
                }
                if best < self.max_range {
                    let t = best + (rand01(rng) - 0.5) * 2.0 * self.noise;
                    f(b, k, t, (sx, sy, sz), (dx, dy, dz));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Trace {
    pub t: f32,
    pub pose: Pose2,
    pub cmd: Cmd,
}

pub struct SimRun {
    pub trace: Vec<Trace>,
    pub scans: Vec<ScanOutput>,
}

/// Run the closed loop: scans at 10 Hz, control at 50 Hz.
pub fn simulate(hdm: &mut Hdm, world: &World, lidar: &Lidar, start: Pose2, duration: f32, stop: impl Fn(&Pose2) -> bool) -> SimRun {
    let dt = 0.02f32;
    let (mut pose, mut v) = (start, 0.0f32);
    let mut rng = 0x1234_5678u32;
    let mut pts = Vec::with_capacity(32 * 1024);
    let mut trace = Vec::new();
    let mut scans = Vec::new();
    for k in 0..(duration / dt) as usize {
        let t = k as f32 * dt;
        if k % 5 == 0 {
            lidar.scan(world, pose, &mut pts, &mut rng);
            hdm.begin_scan(v);
            for q in &pts {
                hdm.ingest(q.x, q.y, q.z);
            }
            scans.push(hdm.process_scan(pose, v, t as f64).clone());
        }
        let cmd = hdm.control_tick(pose, dt);
        v = cmd.v;
        pose.x += v * pose.yaw.cos() * dt;
        pose.y += v * pose.yaw.sin() * dt;
        pose.yaw = wrap_angle(pose.yaw + cmd.w * dt);
        trace.push(Trace { t, pose, cmd });
        if stop(&pose) {
            break;
        }
    }
    SimRun { trace, scans }
}

/// Test scenes for the hospital-campus setting (keep left, 4 m path unless noted).
pub mod scenarios {
    use super::*;

    pub struct Scene {
        pub name: &'static str,
        pub world: World,
        pub params: Params,
        pub start: Pose2,
        pub duration: f32,
        pub stop_x: f32,
    }

    fn scene(name: &'static str, world: World, duration: f32, stop_x: f32) -> Scene {
        Scene { name, world, params: Params::default(), start: Pose2::new(0.0, 0.0, 0.0), duration, stop_x }
    }

    /// Wall at +1.8, curb at −2.2 → centre of the left half at y = 0.8.
    pub fn straight() -> Scene {
        scene("straight", World::straight(40.0, 1.8, -2.2), 40.0, 24.0)
    }

    /// Right side widens to −3.6 for 10 ≤ x ≤ 22 (w = 5.4 m) → reference moves from 0.8
    /// to 1.8 − 0.25·5.4 = 0.45 and back. Only the right side changes: an asymmetric path.
    pub fn widening() -> Scene {
        let mut w = World::default();
        w.wall(-3.0, 1.8, 45.0, 1.8, 3.0);
        for (a, b) in [((-3.0, -2.2), (10.0, -2.2)), ((10.0, -2.2), (10.0, -3.6)), ((10.0, -3.6), (22.0, -3.6)), ((22.0, -3.6), (22.0, -2.2)), ((22.0, -2.2), (45.0, -2.2))] {
            w.wall(a.0, a.1, b.0, b.1, 0.15);
        }
        scene("widening", w, 50.0, 38.0)
    }

    /// Cart parked against the right curb, sticking 0.6 m into the path.
    pub fn parked_cart() -> Scene {
        let mut w = World::straight(40.0, 1.8, -2.2);
        w.boxed(12.3, -1.9, 0.6, 0.6, 1.0);
        scene("parked_cart", w, 40.0, 22.0)
    }

    /// 2 m wide path, person standing in the middle: must stop, not squeeze past.
    pub fn blocked_narrow() -> Scene {
        let mut w = World::straight(30.0, 1.0, -1.0);
        w.boxed(12.0, 0.0, 0.4, 0.4, 1.7);
        scene("blocked_narrow", w, 50.0, 30.0)
    }

    /// Wheelchair in the left lane: pass on the right, then return left.
    pub fn passing() -> Scene {
        let mut w = World::straight(45.0, 1.8, -2.2);
        w.boxed(14.0, 0.8, 0.7, 0.7, 1.3);
        scene("passing", w, 50.0, 30.0)
    }

    /// Ground drops 0.15 m at x = 12 across the path (curb / step down).
    pub fn drop_off() -> Scene {
        let mut w = World::straight(30.0, 1.8, -2.2);
        w.drop = Some((12.0, 0.15));
        scene("drop_off", w, 40.0, 30.0)
    }

    /// Route "left@2": a doorway niche (not counted), opening 1 at x 14–16, opening 2 at x 24–26.5,
    /// and a person standing in alley 2 at y = 9 to stop for.
    pub fn junction() -> Scene {
        let mut w = World::default();
        w.wall(-3.0, 1.8, 8.0, 1.8, 3.0);
        w.wall(8.0, 1.8, 8.0, 2.1, 3.0);
        w.wall(8.0, 2.1, 8.6, 2.1, 3.0);
        w.wall(8.6, 2.1, 8.6, 1.8, 3.0);
        w.wall(8.6, 1.8, 14.0, 1.8, 3.0);
        w.wall(14.0, 1.8, 14.0, 12.0, 3.0);
        w.wall(16.0, 1.8, 16.0, 12.0, 3.0);
        w.wall(16.0, 1.8, 24.0, 1.8, 3.0);
        w.wall(24.0, 1.8, 24.0, 15.0, 3.0);
        w.wall(26.5, 1.8, 26.5, 15.0, 3.0);
        w.wall(26.5, 1.8, 40.0, 1.8, 3.0);
        w.wall(-3.0, -2.2, 40.0, -2.2, 0.15);
        w.boxed(25.25, 9.0, 0.5, 0.5, 1.7); // person standing in the alley (same as the Gazebo world)
        let mut s = scene("junction_left2", w, 80.0, 1e9);
        s.params.route = "left@2".into();
        s
    }

    pub fn all() -> Vec<Scene> {
        vec![straight(), widening(), parked_cart(), blocked_narrow(), passing(), drop_off(), junction()]
    }
}
