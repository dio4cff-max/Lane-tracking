//! Level the cloud against the ground the robot has just driven over.
//!
//! When the chassis pitches or rolls (accelerating, braking, a bump), every
//! ground point ahead appears lower or higher than it is, and a pitched sensor
//! can look exactly like a curb drop. Each scan, a plane z = a·x + b·y + c is
//! fitted robustly to the lowest points behind and beside the robot (ground it
//! has already driven over) and subtracted from every point. Ground ahead is
//! never used, so a real drop ahead cannot be mistaken for pitch.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::LevelP;
use crate::types::Point3;

#[derive(Clone, Debug, Default)]
pub struct Leveler {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    /// Standard error of the pitch `a` from the last fit (residual noise over the spread of the
    /// cells along x). Cells only beside the robot (the body hides the ground behind it) pin
    /// the pitch down badly: Gazebo hybrid, x within -1..0.6 m, curb faces as "ground" -> a 1.7°
    /// nose-up pitch, flat floor 2 m ahead read 9 cm low = a drop -> the robot stopped for good.
    pub a_sd: f32,
    pub ok: bool,
    /// Slow estimate of the ground offset (LiDAR mounted higher/lower than configured).
    pub c_est: f32,
    buf: Vec<(f32, f32, f32)>,
    cells: Vec<(f32, f32, f32)>,
    zmax: Vec<f32>,
    zs: Vec<f32>,
}

impl Leveler {
    /// Fit the ground plane. Returns false (and leaves the cloud alone) if there
    /// is not enough ground around the robot or the tilt is implausible.
    pub fn fit(&mut self, pts: &[Point3], p: &LevelP) -> bool {
        self.ok = false;
        // Lowest point per polar cell: walls and objects then contribute only their
        // base (≈ ground), never their sides.
        const SECT: usize = 72;
        let bins = (((p.r_max - p.r_min) / 0.25).ceil() as usize).max(1);
        self.cells.clear();
        self.cells.resize(SECT * bins, (0.0, 0.0, f32::INFINITY));
        self.zmax.clear();
        self.zmax.resize(SECT * bins, f32::NEG_INFINITY);
        for q in pts {
            let r = (q.x * q.x + q.y * q.y).sqrt();
            // Only ground the robot has already passed (behind and beside it): a drop
            // ahead must never be "levelled away" as if it were chassis pitch.
            if r < p.r_min || r >= p.r_max || q.z.abs() > p.z_band || q.x > p.x_max {
                continue;
            }
            let s = ((((q.y.atan2(q.x) + core::f32::consts::PI) / (2.0 * core::f32::consts::PI)) * SECT as f32) as usize).min(SECT - 1);
            let i = s * bins + (((r - p.r_min) / 0.25) as usize).min(bins - 1);
            if q.z < self.cells[i].2 {
                self.cells[i] = (q.x, q.y, q.z);
            }
            self.zmax[i] = self.zmax[i].max(q.z);
        }
        self.buf.clear();
        let mut quad = [0u32; 4];
        // A ground cell is flat: points stacked up a wall or object are not ground.
        for (&(x, y, z), &zt) in self.cells.iter().zip(&self.zmax) {
            if z.is_finite() && zt - z < p.flat {
                self.buf.push((x, y, z));
                quad[((x < 0.0) as usize) * 2 + (y < 0.0) as usize] += 1;
            }
        }
        // Need ground on both sides (roll) and spread along x (pitch).
        if self.buf.len() < p.min_points || quad[2] + quad[3] < (p.min_points / 4) as u32 || quad.iter().filter(|n| **n >= 3).count() < 2 {
            return false;
        }
        // Fit z = a·x + b·y + c. The offset c absorbs a LiDAR that sits a little higher or
        // lower than configured (mount tolerance, tyre wear, suspension sag): forcing the
        // plane through the origin would turn a 3 cm height error into a 2° "pitch" and
        // make flat ground ahead look like a drop. Start level and refit on points close
        // to the current plane (wall bases, curb tops and object bottoms stay out).
        // Start from the lower quartile of the cell heights, not from the learnt offset: curb
        // tops and other flat raised surfaces are always above the floor, and starting from
        // c_est let them in once c_est had crept up -- each fit then lifted c_est further
        // (Gazebo hospital seed 3, after a turn: rings at 2.3 and 2.8 m fell on both curbs,
        // c_est 0 -> 5 cm, pitch 3.5 deg, the floor 1.7 m ahead read 15 cm low -> a drop-off
        // at 0 m -> stopped for good).
        self.zs.clear();
        self.zs.extend(self.buf.iter().map(|q| q.2));
        let q = self.zs.len() / 4;
        let (_, &mut z_low, _) = self.zs.select_nth_unstable_by(q, |u, v| u.total_cmp(v));
        let (mut a, mut b, mut c) = (0.0f32, 0.0f32, z_low);
        // First pass: wide below the start plane (an unknown pitch tilts the ground either way),
        // narrow above it (raised flat surfaces -- curb tops, the low part of a curb face -- are
        // always above the floor; a wide gate above let a curb face 6-7 cm up tilt the fit).
        for (below, above) in [(2.0 * p.gate, p.gate), (p.gate, p.gate), (p.gate, p.gate)] {
            let mut m = [[0.0f64; 4]; 3];
            let mut n = 0usize;
            for &(x, y, z) in &self.buf {
                let e = z - (a * x + b * y + c);
                if e > above || e < -below {
                    continue;
                }
                let v = [x as f64, y as f64, 1.0];
                for i in 0..3 {
                    for j in 0..3 {
                        m[i][j] += v[i] * v[j];
                    }
                    m[i][3] += v[i] * z as f64;
                }
                n += 1;
            }
            if n < p.min_points / 2 {
                return false;
            }
            match solve3(m) {
                Some([sa, sb, sc]) => {
                    a = sa as f32;
                    b = sb as f32;
                    c = sc as f32;
                }
                None => return false,
            }
        }
        // The offset is a property of the mounting, constant over minutes: average it
        // slowly over many scans. Per scan, only pitch and roll are fitted, on top of that
        // average; a free per-scan offset trades off against pitch and makes the slope noisy.
        if c.abs() <= p.max_offset {
            self.c_est += p.offset_rate * (c - self.c_est);
        }
        c = self.c_est;
        let (mut sxx, mut sxy, mut syy, mut sxz, mut syz) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
        for &(x, y, z) in &self.buf {
            if (z - (a * x + b * y + c)).abs() > p.gate {
                continue;
            }
            let (x, y, z) = (x as f64, y as f64, (z - c) as f64);
            sxx += x * x;
            sxy += x * y;
            syy += y * y;
            sxz += x * z;
            syz += y * z;
        }
        let det = sxx * syy - sxy * sxy;
        if det.abs() < 1e-9 {
            return false;
        }
        a = ((sxz * syy - syz * sxy) / det) as f32;
        b = ((syz * sxx - sxz * sxy) / det) as f32;
        // Most ground cells must agree with the plane, or it is not trusted.
        let inl = self.buf.iter().filter(|(x, y, z)| (z - (a * x + b * y + c)).abs() <= p.gate).count();
        if (inl as f32) < 0.6 * self.buf.len() as f32 {
            return false;
        }
        {
            let (mut n, mut sx, mut sxx2, mut sr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for &(x, y, z) in &self.buf {
                let e = z - (a * x + b * y + c);
                if e.abs() <= p.gate {
                    n += 1.0;
                    sx += x as f64;
                    sxx2 += (x * x) as f64;
                    sr += (e * e) as f64;
                }
            }
            let var_x = ((sxx2 / n - (sx / n) * (sx / n)) as f32).max(1e-6);
            let sd = ((sr / (n - 3.0).max(1.0)) as f32).sqrt();
            self.a_sd = sd / (n as f32 * var_x).sqrt();
        }
        let max = p.max_tilt_deg.to_radians().tan();
        if a.abs() > max || b.abs() > max || c.abs() > p.max_offset {
            return false;
        }
        self.a = a;
        self.b = b;
        self.c = c;
        self.ok = true;
        true
    }

    /// The ground cells the last fit used (debugging).
    pub fn cells(&self) -> &[(f32, f32, f32)] {
        &self.buf
    }

    pub fn apply(&self, pts: &mut [Point3]) {
        if self.ok {
            for q in pts.iter_mut() {
                q.z -= self.a * q.x + self.b * q.y + self.c;
            }
        }
    }
}

/// Solve a 3×3 linear system given as an augmented matrix (Gaussian elimination).
fn solve3(mut m: [[f64; 4]; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let piv = (col..3).max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))?;
        if m[piv][col].abs() < 1e-9 {
            return None;
        }
        m.swap(col, piv);
        for r in 0..3 {
            if r != col {
                let f = m[r][col] / m[col][col];
                for k in col..4 {
                    m[r][k] -= f * m[col][k];
                }
            }
        }
    }
    Some([m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(pitch: f32, drop_ahead: bool) -> Vec<Point3> {
        // Ground points around the robot seen by a sensor pitched nose-up by `pitch` rad.
        let mut v = Vec::new();
        for k in 0..360 {
            for r in [1.7f32, 2.0, 2.4, 3.0, 3.7] {
                let az = (k as f32).to_radians();
                let (x, y) = (r * az.cos(), r * az.sin());
                let mut z = -x * pitch.tan();
                if drop_ahead && x > 2.2 && y.abs() < 1.0 {
                    z -= 0.15;
                }
                v.push(Point3::new(x, y, z));
            }
        }
        v
    }

    #[test]
    fn removes_pitch() {
        let mut pts = ring(3f32.to_radians(), false);
        let mut l = Leveler::default();
        assert!(l.fit(&pts, &LevelP::default()));
        l.apply(&mut pts);
        assert!(pts.iter().all(|q| q.z.abs() < 0.01));
    }

    #[test]
    fn keeps_a_real_drop() {
        let mut pts = ring(2f32.to_radians(), true);
        let mut l = Leveler::default();
        assert!(l.fit(&pts, &LevelP::default()));
        l.apply(&mut pts);
        let ahead: Vec<f32> = pts.iter().filter(|q| q.x > 2.5 && q.y.abs() < 0.5).map(|q| q.z).collect();
        assert!(ahead.iter().all(|z| *z < -0.12), "drop flattened away");
        let level_ahead: Vec<f32> = pts.iter().filter(|q| q.x > 1.0 && q.x < 2.1).map(|q| q.z).collect();
        assert!(level_ahead.iter().all(|z| z.abs() < 0.02), "pitch not removed");
    }

    #[test]
    fn mount_height_error_is_an_offset_not_a_tilt() {
        // LiDAR 3 cm higher than configured: all ground reads 3 cm low, ahead included.
        let mut pts = ring(0.0, false);
        for q in pts.iter_mut() {
            q.z -= 0.03;
        }
        let mut l = Leveler::default();
        // the offset is learnt over a few seconds of scans
        for _ in 0..200 {
            assert!(l.fit(&pts, &LevelP::default()));
        }
        assert!((l.c + 0.03).abs() < 0.003, "offset {}", l.c);
        assert!(l.a.abs() < 0.003 && l.b.abs() < 0.003, "height error read as tilt: a={} b={}", l.a, l.b);
        l.apply(&mut pts);
        let ahead: Vec<f32> = pts.iter().filter(|q| q.x > 3.0).map(|q| q.z).collect();
        assert!(ahead.iter().all(|z| z.abs() < 0.01), "ground ahead not level");
    }

    #[test]
    fn curbs_beside_the_robot_do_not_lift_the_ground() {
        // Ground cells (lowest point per cell, before levelling) from a Gazebo hospital run,
        // seed 3, just after a turn (replay of the bag, t = 79 s): the floor near 0, the left
        // curb face 6-7 cm and both curb tops 10-13 cm, because the rings at 2.3 and 2.8 m fall
        // on the curbs. The robot then stood still on the same scene. With the fit started
        // from the learnt offset and a wide gate above it, the offset crept to 5 cm and the
        // pitch to 3 deg: the floor ahead read as a drop and the robot stopped for good.
        let cells = [
            (-0.989, -1.151, 0.0066),
            (-0.971, -1.214, -0.0019),
            (-0.807, -1.348, -0.0009),
            (-0.987, -1.523, 0.0043),
            (-0.700, -1.422, -0.0010),
            (-0.560, -1.508, -0.0025),
            (-0.513, -1.520, 0.0001),
            (-0.717, -2.646, 0.1062),
            (-0.704, -2.666, 0.1044),
            (-0.319, -2.744, 0.1072),
            (0.359, -2.752, 0.1116),
            (0.483, -2.647, 0.0284),
            (0.492, -2.733, 0.1126),
            (0.453, 2.367, 0.0729),
            (0.355, 2.387, 0.0711),
            (0.388, 3.714, -0.0066),
            (0.037, 2.387, 0.0711),
            (0.077, 3.715, -0.0064),
            (-0.203, 2.404, 0.0639),
            (-0.261, 3.696, -0.0073),
            (-0.405, 2.371, 0.0625),
            (-0.502, 3.711, -0.0138),
            (-0.447, 2.395, 0.0571),
            (-0.928, 3.490, -0.0003),
            (-0.502, 1.525, 0.0002),
            (-0.870, 2.412, 0.1260),
            (-0.980, 3.483, -0.0016),
            (-0.610, 1.503, -0.0076),
            (-0.965, 2.440, 0.1180),
            (-0.720, 1.409, -0.0009),
            (-0.854, 1.313, -0.0011),
            (-0.992, 1.529, 0.0025),
            (-0.973, 1.200, 0.0003),
            (-0.990, 1.151, 0.0064),
        ];
        let pts: Vec<Point3> = cells.iter().map(|&(x, y, z)| Point3::new(x, y, z)).collect();
        let mut l = Leveler::default();
        for _ in 0..300 {
            assert!(l.fit(&pts, &LevelP::default()));
        }
        assert!(l.c.abs() < 0.01, "ground lifted onto the curbs: c = {}", l.c);
        assert!(l.a.abs() < 0.01, "curbs read as pitch: a = {}", l.a);
    }

    #[test]
    fn pitch_from_cells_beside_the_robot_is_uncertain() {
        // ground only beside the robot (x within -1..0.6 m), a little noise: the pitch
        // standard error is much larger than with ground all around
        let noisy = |pts: &mut Vec<Point3>| {
            for (k, q) in pts.iter_mut().enumerate() {
                q.z += 0.01 * ((k * 7919 % 13) as f32 / 6.0 - 1.0);
            }
        };
        let mut all = ring(0.0, false);
        noisy(&mut all);
        let mut side: Vec<Point3> = all.iter().copied().filter(|q| q.x > -1.0).collect();
        noisy(&mut side);
        let (mut la, mut ls) = (Leveler::default(), Leveler::default());
        assert!(la.fit(&all, &LevelP::default()) && ls.fit(&side, &LevelP::default()));
        assert!(ls.a_sd > 2.0 * la.a_sd, "all {} side {}", la.a_sd, ls.a_sd);
    }
}
