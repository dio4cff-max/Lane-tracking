//! Forward-looking stereo camera with walkway segmentation, for the sensor comparison in
//! `site_dr` (`SENSOR=lidar | camera | fusion`).
//!
//! This is a parametric model, not rendered images. It reproduces what a camera pipeline
//! would hand to the lane-keeping node, with the error sources that matter on a covered
//! walkway. All numbers below are assumptions (not calibrated against a real camera):
//!
//! * **Depth** (stereo): a pinhole grid of rays (`COLS` × `ROWS`, `HFOV` × `VFOV`) cast into
//!   the same world as the LiDAR. Depth error grows with the square of depth,
//!   σ_z = k·z² with k = σ_disparity / (f·baseline). For f ≈ 320 px (640 px over 90°),
//!   a 0.12 m baseline and 0.1–0.3 px sub-pixel error, k ≈ 0.0026–0.0078. Usable depth
//!   ends at `MAX_DEPTH`. Pixels can be invalid, more often on the plain concrete floor
//!   (little texture for stereo matching) than on objects.
//! * **Segmentation**: the walkway edge (the curb line) is found from appearance,
//!   whatever the curb height. Each visible, unoccluded curb edge within `SEG_RANGE` is
//!   sampled every 0.1 m. Samples can be missed (more often far away) or shifted sideways.
//!   They are handed to the node as points `VIRTUAL_H` above the ground, i.e. as a curb
//!   it can see. Hard shadows of the roof can be mistaken for an edge: sometimes a false
//!   1–3 m edge appears on the walkway ahead.
//! * **Glare**: leaving the roof into direct sun can blind the camera (auto-exposure),
//!   for 0.5–2 s at a random rate. It then reports nothing.
//!
//! Not modelled: night, rain, motion blur, rolling shutter, lens distortion.

use hdm_core::sim::{Wall, World};
use hdm_core::Pose2;

pub const HFOV_DEG: f32 = 90.0;
pub const VFOV_DEG: f32 = 60.0;
/// Pitched down so the floor just in front of the robot is in view (from about 0.45 m
/// ahead at the medium robot's mount height), as a camera for driving would be mounted.
pub const PITCH_DOWN_DEG: f32 = 15.0;
pub const COLS: usize = 160;
pub const ROWS: usize = 64;
pub const MAX_DEPTH: f32 = 10.0;
pub const SEG_RANGE: f32 = 8.0;
pub const VIRTUAL_H: f32 = 0.12;
const FRAME_DT: f32 = 0.1;

/// The camera's own random numbers (splitmix64), separate from the simulator's, so adding
/// a camera does not change the worlds or the LiDAR data.
pub struct CRng(pub u64);
impl CRng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn u(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.u()
    }
    fn normal(&mut self) -> f32 {
        let (u1, u2) = (self.u().max(1e-7), self.u());
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
    fn chance(&mut self, p: f32) -> bool {
        self.u() < p
    }
}

/// Camera error parameters drawn per world (domain randomization, scaled by `lv`).
#[derive(Clone, Debug)]
pub struct CamDr {
    pub k_depth: f32,
    pub inv_obj: f32,
    pub inv_ground: f32,
    pub seg_miss: f32,
    pub seg_sigma_r: f32,
    pub shadow_p: f32,
    pub glare_per_min: f32,
}

impl CamDr {
    pub fn draw(r: &mut CRng, lv: f32) -> CamDr {
        CamDr {
            k_depth: 0.0026 + r.range(0.0, 0.0052) * lv,
            inv_obj: r.range(0.0, 0.10) * lv,
            inv_ground: (0.05 + r.range(0.0, 0.25) * lv).min(0.9),
            seg_miss: (0.05 + r.range(0.0, 0.25) * lv).min(0.9),
            seg_sigma_r: 0.005 + r.range(0.0, 0.015) * lv,
            shadow_p: r.range(0.0, 0.3) * lv,
            glare_per_min: r.range(0.0, 2.0) * lv,
        }
    }
}

pub struct Camera {
    pub dr: CamDr,
    pub mount_x: f32,
    pub mount_z: f32,
    rng: CRng,
    blind_left: f32,
    pub blind_frames: usize,
    pub frames: usize,
    /// Curb edges (world frame), the walkway boundary the segmentation looks for.
    curbs: Vec<Wall>,
}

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

fn near_walls<'a>(walls: &'a [Wall], sx: f32, sy: f32, r: f32) -> Vec<&'a Wall> {
    walls
        .iter()
        .filter(|w| {
            let (ex, ey) = (w.x2 - w.x1, w.y2 - w.y1);
            let l2 = (ex * ex + ey * ey).max(1e-9);
            let t = (((sx - w.x1) * ex + (sy - w.y1) * ey) / l2).clamp(0.0, 1.0);
            let (dx, dy) = (w.x1 + t * ex - sx, w.y1 + t * ey - sy);
            dx * dx + dy * dy <= r * r
        })
        .collect()
}

impl Camera {
    pub fn new(dr: CamDr, seed: u64, mount_x: f32, mount_z: f32, curbs: Vec<Wall>) -> Camera {
        Camera { dr, mount_x, mount_z, rng: CRng(seed), blind_left: 0.0, blind_frames: 0, frames: 0, curbs }
    }

    /// One frame. `depth`: also report stereo depth points (camera-only mode).
    /// Points go to `f` in the sensor frame of the LiDAR mount (x forward, y left, z up,
    /// origin at (mount_x, 0, mount_z) on the robot), before any mounting tilt.
    pub fn frame(&mut self, world: &World, pose: Pose2, depth: bool, mut f: impl FnMut(f32, f32, f32)) {
        self.frames += 1;
        // glare: blind for a while, then recover
        if self.blind_left > 0.0 {
            self.blind_left -= FRAME_DT;
            self.blind_frames += 1;
            return;
        }
        if self.rng.chance(self.dr.glare_per_min / 60.0 * FRAME_DT) {
            self.blind_left = self.rng.range(0.5, 2.0);
            self.blind_frames += 1;
            return;
        }
        let (sx, sy) = pose.to_world(self.mount_x, 0.0);
        let sz = self.mount_z;
        let (syaw, cyaw) = pose.yaw.sin_cos();
        let to_sensor = |wx: f32, wy: f32, wz: f32| {
            let (bx, by) = pose.to_local(wx, wy);
            (bx - self.mount_x, by, wz - sz)
        };
        let near = near_walls(&world.walls, sx, sy, MAX_DEPTH + 0.5);
        let (th, tv) = ((0.5 * HFOV_DEG).to_radians().tan(), (0.5 * VFOV_DEG).to_radians().tan());
        let pitch = PITCH_DOWN_DEG.to_radians();
        let (sp, cp) = pitch.sin_cos();

        if depth {
            for j in 0..ROWS {
                let v = tv * (1.0 - 2.0 * (j as f32 + 0.5) / ROWS as f32);
                for i in 0..COLS {
                    let u = th * (2.0 * (i as f32 + 0.5) / COLS as f32 - 1.0);
                    // camera frame direction (1, -u, v), normalised; forward component = 1/n
                    let n = (1.0 + u * u + v * v).sqrt();
                    let (cx, cy, cz) = (1.0 / n, -u / n, v / n);
                    // pitched down: forward axis (1, 0, 0) becomes (cos p, 0, -sin p)
                    let (fx, fz) = (cp * cx + sp * cz, -sp * cx + cp * cz);
                    let (dx, dy, dz) = (cyaw * fx - syaw * cy, syaw * fx + cyaw * cy, fz);
                    let mut best = f32::INFINITY;
                    let mut ground = false;
                    for w in &near {
                        if let Some(t) = ray_wall(sx, sy, dx, dy, w) {
                            let z = sz + t * dz;
                            if t < best && z >= w.z0 && z <= w.z1 {
                                best = t;
                            }
                        }
                    }
                    if dz < -1e-4 {
                        let t = -sz / dz;
                        if t < best {
                            best = t;
                            ground = true;
                        }
                    }
                    let z_depth = best * cx;
                    if !best.is_finite() || z_depth > MAX_DEPTH || z_depth < 0.3 {
                        continue;
                    }
                    if self.rng.chance(if ground { self.dr.inv_ground } else { self.dr.inv_obj }) {
                        continue;
                    }
                    let zn = z_depth + self.rng.normal() * self.dr.k_depth * z_depth * z_depth;
                    if zn <= 0.3 {
                        continue;
                    }
                    let t = best * zn / z_depth;
                    let (p, q, r) = to_sensor(sx + t * dx, sy + t * dy, sz + t * dz);
                    f(p, q, r);
                }
            }
        }

        // walkway edge from segmentation
        let near_curbs = near_walls(&self.curbs, sx, sy, SEG_RANGE + 0.5);
        let occluders: Vec<&Wall> = near.iter().copied().filter(|w| w.z1 > 0.25).collect();
        let half_h = (0.5 * HFOV_DEG).to_radians();
        let half_v = (0.5 * VFOV_DEG).to_radians();
        for c in near_curbs {
            let (ex, ey) = (c.x2 - c.x1, c.y2 - c.y1);
            let len = ex.hypot(ey);
            if len < 0.3 {
                continue;
            }
            let (nx, ny) = (-ey / len, ex / len);
            let n_s = (len / 0.1).ceil() as usize;
            for s in 0..=n_s {
                let a = s as f32 / n_s as f32;
                let (px, py) = (c.x1 + a * ex, c.y1 + a * ey);
                let (bx, by, _) = to_sensor(px, py, 0.0);
                let r = bx.hypot(by);
                if bx < 0.3 || r > SEG_RANGE || by.atan2(bx).abs() > half_h || sz.atan2(bx) > pitch + half_v {
                    continue;
                }
                // line of sight to the curb foot, blocked by anything taller than a curb
                let (dx, dy) = ((px - sx) / r, (py - sy) / r);
                let dz = (0.03 - sz) / r;
                if occluders.iter().any(|w| ray_wall(sx, sy, dx, dy, w).is_some_and(|t| t < r - 0.05 && (w.z0..=w.z1).contains(&(sz + t * dz)))) {
                    continue;
                }
                if self.rng.chance(self.dr.seg_miss * (1.0 + r / SEG_RANGE)) {
                    continue;
                }
                let e = self.rng.normal() * (0.03 + self.dr.seg_sigma_r * r);
                let (p, q, z) = to_sensor(px + e * nx, py + e * ny, VIRTUAL_H);
                f(p, q, z);
            }
        }
        // a hard roof shadow taken for an edge
        if self.rng.chance(self.dr.shadow_p) {
            let (x, y) = (self.rng.range(2.0, SEG_RANGE), self.rng.range(-1.5, 1.5));
            let ang = self.rng.range(0.0, std::f32::consts::PI);
            let len = self.rng.range(1.0, 3.0);
            let (ca, sa) = (ang.cos(), ang.sin());
            let n = (len / 0.1) as usize;
            for s in 0..=n {
                let d = -0.5 * len + s as f32 * 0.1;
                let (bx, by) = (x + d * ca, y + d * sa);
                if bx > 0.3 && by.atan2(bx).abs() <= half_h {
                    f(bx, by, VIRTUAL_H - sz);
                }
            }
        }
    }
}
