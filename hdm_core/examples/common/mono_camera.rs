//! One wide-angle CSI camera on a Raspberry Pi 5 (no depth sensor, no AI accelerator) plus a
//! cheap forward time-of-flight sensor, for `site_dr` with `SENSOR=mono`.
//!
//! Parametric model, not rendered images. What the Pi would compute from each frame, and how it
//! goes wrong (all numbers are assumptions until checked on the real camera):
//!
//! * **Field of view:** 102° × 67° (a Camera Module 3 Wide class lens), pitched down by
//!   `pitch_deg`, at height `height` on the robot. Frames processed at 10 Hz on a coarse pixel
//!   grid (`COLS` × `ROWS`, about 160 × 100 px after downscaling, enough for a CPU-only pipeline).
//! * **Range from the ground contact (inverse perspective mapping):** a monocular camera on a
//!   flat walkway knows the range of a ground pixel from its depression angle α:
//!   r = h / tan α. Errors in α give range errors growing with r²/h: one pixel (102° / 640 px),
//!   per-frame pitching of the chassis (σ `pitch_noise_deg`), and a residual static mount error
//!   after calibration (a fraction of the randomized mount pitch). Objects take the range of
//!   their ground contact in the same column.
//! * **Segmentation:** walkway pixels become ground points (z = 0); pixels beyond a curb are not
//!   walkway (grass, road) and produce nothing; the walkway edge is found from appearance
//!   whatever the curb height (points `VIRTUAL_H` high, as a curb the node can see). Objects
//!   (people, pillars, walls) become points at their height, each missed with `miss_obj`.
//!   Misses, false edges from roof shadows and glare as in `camera.rs`.
//! * **Time of flight:** a forward ToF ranger (≈4 m, ±13°) at bumper height, for the
//!   emergency stop; it keeps working when the camera is blinded.
//!
//! Not modelled: night, rain, motion blur, rolling shutter, lens distortion beyond the
//! pixel error, slopes (IPM assumes a flat walkway).

use hdm_core::sim::{Wall, World};
use hdm_core::Pose2;

pub const HFOV_DEG: f32 = 102.0;
pub const VFOV_DEG: f32 = 67.0;
const COLS: usize = 160;
const ROWS: usize = 100;
const MAX_RANGE: f32 = 12.0;
const SEG_RANGE: f32 = 10.0;
const VIRTUAL_H: f32 = 0.12;
const FRAME_DT: f32 = 0.1;
const PIXEL_DEG: f32 = 102.0 / 640.0;
const TOF_RANGE: f32 = 4.0;
const TOF_HALF_DEG: f32 = 13.0;
const TOF_Z: f32 = 0.25;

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

/// Camera errors drawn per world (scaled by the randomization level `lv`).
#[derive(Clone, Debug)]
pub struct MonoDr {
    pub pitch_noise_deg: f32,
    pub static_pitch_deg: f32,
    pub miss_ground: f32,
    pub miss_obj: f32,
    pub seg_miss: f32,
    pub seg_sigma_px: f32,
    pub shadow_p: f32,
    pub glare_per_min: f32,
}

impl MonoDr {
    /// `mount_pitch_deg`: the randomized mount pitch of this world; after calibration a
    /// residual of 10–30 % of it is left.
    pub fn draw(r: &mut CRng, lv: f32, mount_pitch_deg: f32) -> MonoDr {
        MonoDr {
            pitch_noise_deg: 0.1 + r.range(0.0, 0.3) * lv,
            // MONO_CAL_RES: fixed residual fraction after calibration (test option); default 10-30 %
            static_pitch_deg: mount_pitch_deg
                * match std::env::var("MONO_CAL_RES").ok().and_then(|v| v.parse::<f32>().ok()) {
                    Some(f) => { let _ = r.range(0.1, 0.3); f }
                    None => r.range(0.1, 0.3),
                },
            miss_ground: r.range(0.02, 0.15) * lv,
            miss_obj: r.range(0.0, 0.10) * lv,
            seg_miss: (0.05 + r.range(0.0, 0.20) * lv).min(0.9),
            seg_sigma_px: 1.0 + r.range(0.0, 2.0) * lv,
            shadow_p: r.range(0.0, 0.3) * lv,
            glare_per_min: r.range(0.0, 2.0) * lv,
        }
    }
}

pub struct MonoCamera {
    pub dr: MonoDr,
    /// Camera position on the robot (x forward from the base, height above the floor).
    pub cam_x: f32,
    pub height: f32,
    pub pitch_deg: f32,
    /// The node's sensor frame (the configured mount): points are reported relative to it.
    pub frame_x: f32,
    pub frame_z: f32,
    rng: CRng,
    blind_left: f32,
    pub blind_frames: usize,
    pub frames: usize,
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

/// 2-D segment intersection (robot foot to a ground point crossing a curb line).
fn crosses(ax: f32, ay: f32, bx: f32, by: f32, w: &Wall) -> bool {
    let d = |px: f32, py: f32, qx: f32, qy: f32, rx: f32, ry: f32| (qx - px) * (ry - py) - (qy - py) * (rx - px);
    let (d1, d2) = (d(w.x1, w.y1, w.x2, w.y2, ax, ay), d(w.x1, w.y1, w.x2, w.y2, bx, by));
    let (d3, d4) = (d(ax, ay, bx, by, w.x1, w.y1), d(ax, ay, bx, by, w.x2, w.y2));
    d1 * d2 < 0.0 && d3 * d4 < 0.0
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

impl MonoCamera {
    #[allow(clippy::too_many_arguments)]
    pub fn new(dr: MonoDr, seed: u64, cam_x: f32, height: f32, pitch_deg: f32, frame_x: f32, frame_z: f32, curbs: Vec<Wall>) -> Self {
        Self { dr, cam_x, height, pitch_deg, frame_x, frame_z, rng: CRng(seed), blind_left: 0.0, blind_frames: 0, frames: 0, curbs }
    }

    /// Range a monocular camera reports for a ground contact at true horizontal range `r`.
    fn ipm(&mut self, r: f32, frame_pitch_err: f32) -> Option<f32> {
        let a = self.height.atan2(r);
        let e = (frame_pitch_err + self.rng.normal() * PIXEL_DEG * 0.5).to_radians();
        let a2 = a + e;
        if a2 <= 0.005 {
            return None;
        }
        let r2 = self.height / a2.tan();
        (r2 <= MAX_RANGE).then_some(r2)
    }

    /// One frame. Points go to `f` in the node's sensor frame (x forward, y left, z up,
    /// origin at (frame_x, 0, frame_z) on the robot).
    pub fn frame(&mut self, world: &World, pose: Pose2, mut f: impl FnMut(f32, f32, f32)) {
        self.frames += 1;
        let (sx, sy) = pose.to_world(self.cam_x, 0.0);
        let sz = self.height;
        let (syaw, cyaw) = pose.yaw.sin_cos();
        let (fx, fz) = (self.frame_x, self.frame_z);
        let out = |f: &mut dyn FnMut(f32, f32, f32), wx: f32, wy: f32, wz: f32| {
            let (bx, by) = pose.to_local(wx, wy);
            f(bx - fx, by, wz - fz);
        };
        let near = near_walls(&world.walls, sx, sy, MAX_RANGE + 0.5);

        // time-of-flight ranger at the bumper: works even when the camera is blind
        {
            let (tx, ty) = pose.to_world(0.4, 0.0);
            for k in 0..7 {
                let a = (-TOF_HALF_DEG + 2.0 * TOF_HALF_DEG * k as f32 / 6.0).to_radians();
                let (s, c) = (pose.yaw + a).sin_cos();
                let mut best = TOF_RANGE;
                for w in &near {
                    if let Some(t) = ray_wall(tx, ty, c, s, w) {
                        if t < best && (w.z0..=w.z1).contains(&TOF_Z) {
                            best = t;
                        }
                    }
                }
                if best < TOF_RANGE {
                    let t = best + self.rng.normal() * 0.02;
                    out(&mut f, tx + t * c, ty + t * s, TOF_Z);
                }
            }
        }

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
        let frame_pitch = self.dr.static_pitch_deg + self.rng.normal() * self.dr.pitch_noise_deg;
        let (th, tv) = ((0.5 * HFOV_DEG).to_radians().tan(), (0.5 * VFOV_DEG).to_radians().tan());
        let (sp, cp) = self.pitch_deg.to_radians().sin_cos();
        let curbs_near: Vec<Wall> = near_walls(&self.curbs, sx, sy, SEG_RANGE + 0.5).into_iter().copied().collect();

        for j in 0..ROWS {
            let v = tv * (1.0 - 2.0 * (j as f32 + 0.5) / ROWS as f32);
            for i in 0..COLS {
                let u = th * (2.0 * (i as f32 + 0.5) / COLS as f32 - 1.0);
                let n = (1.0 + u * u + v * v).sqrt();
                let (cx, cy, cz) = (1.0 / n, -u / n, v / n);
                let (qx, qz) = (cp * cx + sp * cz, -sp * cx + cp * cz);
                let (dx, dy, dz) = (cyaw * qx - syaw * cy, syaw * qx + cyaw * cy, qz);
                let mut best = f32::INFINITY;
                let mut obj = false;
                for w in &near {
                    if let Some(t) = ray_wall(sx, sy, dx, dy, w) {
                        let z = sz + t * dz;
                        if t < best && z >= w.z0 && z <= w.z1 {
                            best = t;
                            obj = true;
                        }
                    }
                }
                if dz < -1e-4 {
                    let t = -sz / dz;
                    if t < best {
                        best = t;
                        obj = false;
                    }
                }
                if !best.is_finite() {
                    continue;
                }
                let (hx, hy, hz) = (sx + best * dx, sy + best * dy, sz + best * dz);
                let hr = (hx - sx).hypot(hy - sy);
                if hr > MAX_RANGE {
                    continue;
                }
                if obj {
                    // an object pixel: low walls (curbs) are handled as the walkway edge below
                    if hz < 0.25 || self.rng.chance(self.dr.miss_obj) {
                        continue;
                    }
                    let Some(r2) = self.ipm(hr, frame_pitch) else { continue };
                    let k = r2 / hr;
                    out(&mut f, sx + (hx - sx) * k, sy + (hy - sy) * k, hz);
                } else {
                    // a ground pixel: walkway unless a curb lies between the robot and it
                    if curbs_near.iter().any(|w| crosses(pose.x, pose.y, hx, hy, w)) || self.rng.chance(self.dr.miss_ground) {
                        continue;
                    }
                    let Some(r2) = self.ipm(hr, frame_pitch) else { continue };
                    let k = r2 / hr;
                    out(&mut f, sx + (hx - sx) * k, sy + (hy - sy) * k, 0.0);
                }
            }
        }

        // walkway edge from segmentation (curb line, any height), with IPM range error
        let occluders: Vec<&Wall> = near.iter().copied().filter(|w| w.z1 > 0.25).collect();
        let half_h = (0.5 * HFOV_DEG).to_radians();
        let low = self.pitch_deg.to_radians() + (0.5 * VFOV_DEG).to_radians();
        for c in curbs_near {
            let (ex, ey) = (c.x2 - c.x1, c.y2 - c.y1);
            let len = ex.hypot(ey);
            if len < 0.3 {
                continue;
            }
            let n_s = (len / 0.1).ceil() as usize;
            for s in 0..=n_s {
                let a = s as f32 / n_s as f32;
                let (px, py) = (c.x1 + a * ex, c.y1 + a * ey);
                let (bx, by) = pose.to_local(px, py);
                let (rx, ry) = (bx - self.cam_x, by);
                let r = rx.hypot(ry);
                if rx < 0.2 || r > SEG_RANGE || ry.atan2(rx).abs() > half_h || sz.atan2(r) > low {
                    continue;
                }
                let (dx, dy) = ((px - sx) / r, (py - sy) / r);
                let dz = (0.03 - sz) / r;
                if occluders.iter().any(|w| ray_wall(sx, sy, dx, dy, w).is_some_and(|t| t < r - 0.05 && (w.z0..=w.z1).contains(&(sz + t * dz)))) {
                    continue;
                }
                if self.rng.chance(self.dr.seg_miss * (1.0 + r / SEG_RANGE)) {
                    continue;
                }
                // lateral pixel error, then the IPM range error along the ray
                let lat = self.rng.normal() * self.dr.seg_sigma_px * PIXEL_DEG.to_radians() * r;
                let Some(r2) = self.ipm(r, frame_pitch) else { continue };
                let (ux, uy) = ((px - sx) / r, (py - sy) / r);
                let (wx, wy) = (sx + ux * r2 - uy * lat, sy + uy * r2 + ux * lat);
                out(&mut f, wx, wy, VIRTUAL_H);
            }
        }
        // a hard roof shadow taken for an edge
        if self.rng.chance(self.dr.shadow_p) {
            let (x, y) = (self.rng.range(2.0, SEG_RANGE), self.rng.range(-1.5, 1.5));
            let ang = self.rng.range(0.0, std::f32::consts::PI);
            let len = self.rng.range(1.0, 3.0);
            let (ca, sa) = (ang.cos(), ang.sin());
            for s in 0..=(len / 0.1) as usize {
                let d = -0.5 * len + s as f32 * 0.1;
                let (bx, by) = (self.cam_x + x + d * ca, y + d * sa);
                if bx > self.cam_x + 0.2 {
                    f(bx - fx, by, VIRTUAL_H - fz);
                }
            }
        }
    }
}
