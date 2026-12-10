//! Local ground estimate on a polar grid, and drop-off detection.
//!
//! Each (sector, range-bin) cell keeps the lowest z seen. Walking outward from
//! the robot (ground = 0 under the robot), a cell is ground if its lowest z is
//! within the allowed slope of the previous ground height. This follows ramps
//! without assuming one global plane.
//!
//! Drop-off (curb, stairs going down) is flagged when, along the path:
//! * a cell is clearly lower than the ground before it, or
//! * ground returns stop although a LiDAR ring should still hit flat ground
//!   farther ahead and nothing blocks the view (the "shadow" behind an edge).

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::GroundP;
use core::f32::consts::PI;

pub struct GroundGrid {
    sectors: usize,
    bins: usize,
    bin: f32,
    max_range: f32,
    min_z: Vec<f32>,
    height: Vec<f32>,
    found: Vec<bool>,
    occl: Vec<f32>,
    /// Ranges where each downward LiDAR ring meets flat ground.
    expected: Vec<f32>,
    /// Pitch uncertainty (rad, 1 sigma) of the levelling: ground first seen at range r is
    /// compared with the height under the robot, which is only known to ± `k·sd·r` then.
    pitch_sd: f32,
}

impl GroundGrid {
    /// `sensor_x`, `sensor_height`: LiDAR position in base_link (ranges here are from base_link).
    pub fn new(p: &GroundP, sensor_x: f32, sensor_height: f32) -> Self {
        let sectors = p.sectors.max(8);
        let bins = (p.max_range / p.bin_size).ceil().max(1.0) as usize;
        let expected = Self::rings(p, sensor_x, sensor_height, 0.0);
        Self {
            sectors,
            bins,
            bin: p.bin_size,
            max_range: p.max_range,
            min_z: vec![f32::INFINITY; sectors * bins],
            height: vec![0.0; sectors * bins],
            found: vec![false; sectors * bins],
            occl: vec![f32::INFINITY; sectors],
            expected,
            pitch_sd: 0.0,
        }
    }

    /// Ranges where the downward rings meet the ground, for a sensor `height` above it
    /// and a ground slope `slope` (dz/dx, positive = ground rises ahead in the sensor's
    /// view, i.e. the sensor is pitched nose-down).
    fn rings(p: &GroundP, sensor_x: f32, height: f32, slope: f32) -> Vec<f32> {
        let mut e: Vec<f32> = p
            .beam_angles_deg
            .iter()
            // beams steeper than min_beam_deg hit the robot's own body, never the floor
            .filter(|a| **a < -0.5 && **a > p.min_beam_deg)
            .filter_map(|a| {
                let t = (-a.to_radians()).tan() + slope;
                (t > 1e-3).then(|| sensor_x + height / t)
            })
            .filter(|r| *r <= p.drop_check_to)
            .collect();
        e.sort_by(|a, b| a.total_cmp(b));
        e
    }

    /// Re-derive where the rings should meet the ground from the levelling estimate
    /// (true sensor height and pitch). Without it a pitched or higher-mounted sensor
    /// puts a ring further out than expected, and the "missing" ring reads as a drop.
    pub fn set_attitude(&mut self, p: &GroundP, sensor_x: f32, height: f32, slope: f32) {
        self.expected = Self::rings(p, sensor_x, height, slope);
    }

    /// Pitch uncertainty of the levelling (`Leveler::a_sd`; 0 = trust it fully).
    pub fn set_pitch_sd(&mut self, sd: f32) {
        self.pitch_sd = if sd.is_finite() { sd.max(0.0) } else { 0.0 };
    }

    /// Extra height tolerance for a cell at range `r` judged against the height under the
    /// robot (no ground cell before it in its sector).
    #[inline]
    fn anchor_slack(&self, p: &GroundP, r: f32) -> f32 {
        (p.pitch_sd_k * self.pitch_sd * r).min(p.max_pitch_slack)
    }

    #[inline]
    fn sector_of(&self, x: f32, y: f32) -> usize {
        let a = y.atan2(x);
        ((((a + PI) / (2.0 * PI)) * self.sectors as f32) as usize).min(self.sectors - 1)
    }

    #[inline]
    fn index(&self, x: f32, y: f32) -> Option<usize> {
        let r = (x * x + y * y).sqrt();
        if r >= self.max_range {
            return None;
        }
        Some(self.sector_of(x, y) * self.bins + ((r / self.bin) as usize).min(self.bins - 1))
    }

    pub fn clear(&mut self) {
        self.min_z.fill(f32::INFINITY);
        self.height.fill(0.0);
        self.found.fill(false);
        self.occl.fill(f32::INFINITY);
    }

    /// Range and bearing of (x, y), as `index` and `sector_of` compute them. Compute once
    /// per point and pass to the `*_polar` methods (atan2 and sqrt are slow on a
    /// microcontroller); the results are bit-for-bit the same.
    #[inline]
    pub fn polar(x: f32, y: f32) -> (f32, f32) {
        ((x * x + y * y).sqrt(), y.atan2(x))
    }

    #[inline]
    fn sector_of_angle(&self, a: f32) -> usize {
        ((((a + PI) / (2.0 * PI)) * self.sectors as f32) as usize).min(self.sectors - 1)
    }

    #[inline]
    fn index_polar(&self, r: f32, a: f32) -> Option<usize> {
        if r >= self.max_range {
            return None;
        }
        Some(self.sector_of_angle(a) * self.bins + ((r / self.bin) as usize).min(self.bins - 1))
    }

    #[inline]
    pub fn add_polar(&mut self, r: f32, a: f32, z: f32) {
        if let Some(i) = self.index_polar(r, a) {
            if z < self.min_z[i] {
                self.min_z[i] = z;
            }
        }
    }

    #[inline]
    pub fn height_at_polar(&self, r: f32, a: f32) -> f32 {
        match self.index_polar(r, a) {
            Some(i) => self.height[i],
            None => self.height[self.sector_of_angle(a) * self.bins + self.bins - 1],
        }
    }

    #[inline]
    pub fn note_obstacle_polar(&mut self, r: f32, a: f32) {
        let s = self.sector_of_angle(a);
        if r < self.occl[s] {
            self.occl[s] = r;
        }
    }

    #[inline]
    pub fn add(&mut self, x: f32, y: f32, z: f32) {
        if let Some(i) = self.index(x, y) {
            if z < self.min_z[i] {
                self.min_z[i] = z;
            }
        }
    }

    /// Walk outward per sector; a cell is ground if its lowest point is within the
    /// per-bin slope allowance of the ground before it. Chassis pitch is removed
    /// beforehand by `level`, so this can stay strict (curbs stay obstacles, steps
    /// down stay drops).
    pub fn solve(&mut self, p: &GroundP) {
        let allow = p.max_slope * self.bin + p.tol;
        for s in 0..self.sectors {
            let mut h = 0.0f32;
            let mut anchored = true;
            for b in 0..self.bins {
                let i = s * self.bins + b;
                let z = self.min_z[i];
                let slack = if anchored { self.anchor_slack(p, (b as f32 + 0.5) * self.bin) } else { 0.0 };
                if z.is_finite() && (z - h).abs() <= allow + slack {
                    h = z;
                    self.found[i] = true;
                    anchored = false;
                }
                self.height[i] = h;
            }
        }
    }

    /// Ground height under (x, y) in base_link.
    #[inline]
    pub fn height_at(&self, x: f32, y: f32) -> f32 {
        match self.index(x, y) {
            Some(i) => self.height[i],
            None => self.height[self.sector_of(x, y) * self.bins + self.bins - 1],
        }
    }

    /// Record an obstacle point so the drop check knows where the view is blocked.
    #[inline]
    pub fn note_obstacle(&mut self, x: f32, y: f32) {
        let s = self.sector_of(x, y);
        let r = (x * x + y * y).sqrt();
        if r < self.occl[s] {
            self.occl[s] = r;
        }
    }

    /// Drop-off check along the path.
    pub fn drop_ahead(&self, p: &GroundP) -> DropCheck {
        let half = p.path_half_angle_deg.to_radians();
        let mut out = DropCheck::default();
        for s in 0..self.sectors {
            let centre = (s as f32 + 0.5) / self.sectors as f32 * 2.0 * PI - PI;
            if centre.abs() > half {
                continue;
            }
            let occl = self.occl[s];
            let mut r_far: Option<f32> = None;
            let mut prev_h = 0.0f32;
            let mut lower = false;
            for b in 0..self.bins {
                let r = (b as f32 + 0.5) * self.bin;
                if r > p.drop_check_to || r + self.bin > occl {
                    break;
                }
                let i = s * self.bins + b;
                if self.found[i] {
                    r_far = Some(r);
                    prev_h = self.height[i];
                } else if r >= p.visible_from
                    && self.min_z[i].is_finite()
                    && self.min_z[i] < prev_h - p.drop_threshold - if r_far.is_none() { self.anchor_slack(p, r) } else { 0.0 }
                {
                    lower = true;
                    break;
                }
            }
            let last = r_far.unwrap_or(0.0);
            let ring_missing = self
                .expected
                .iter()
                .any(|e| *e >= p.visible_from && *e > last + 2.0 * self.bin && *e + 2.0 * self.bin < occl);
            if !(lower || ring_missing) {
                continue;
            }
            match r_far {
                // Ground was seen up to `last`: the edge is at least that far.
                Some(last) => {
                    let d = last + 0.5 * self.bin;
                    out.ground_until = Some(out.ground_until.map_or(d, |g| g.min(d)));
                }
                // No ground in sight at all although it should be visible.
                None => {
                    #[cfg(feature = "std")]
                    if std::env::var("HDM_DEBUG_GROUND").is_ok() {
                        let z: Vec<String> = (0..self.bins.min(10)).map(|b| format!("{:.2}", self.min_z[s * self.bins + b])).collect();
                        eprintln!("ground blind sector {s} ({:.0}°) occl {:.2} lower {lower} expected {:?} min_z[0..2m] {}", centre.to_degrees(), occl, self.expected, z.join(" "));
                    }
                    out.blind = true
                }
            }
        }
        out
    }
}

/// Result of the drop-off check. Distances are lower bounds on the edge distance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DropCheck {
    /// Ground seen up to here, then a drop or missing ground.
    pub ground_until: Option<f32>,
    /// A path sector shows no ground at all where it should.
    pub blind: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring_points(grid: &mut GroundGrid, z_of: impl Fn(f32) -> Option<f32>, p: &GroundP, h: f32) {
        // One ring hit per downward beam, straight ahead, at the flat-ground range.
        for a in p.beam_angles_deg.iter().filter(|a| **a < -0.5) {
            let r = h / (-a.to_radians()).tan();
            if let Some(z) = z_of(r) {
                for k in -25..=25 {
                    let az = (k as f32).to_radians();
                    grid.add(r * az.cos(), r * az.sin(), z);
                }
            }
        }
    }

    #[test]
    fn flat_ground_has_no_drop() {
        let p = GroundP::default();
        let mut g = GroundGrid::new(&p, 0.0, 0.45);
        ring_points(&mut g, |_| Some(0.0), &p, 0.45);
        g.solve(&p);
        assert_eq!(g.drop_ahead(&p), DropCheck::default());
    }

    #[test]
    fn curb_drop_is_detected() {
        let p = GroundP::default();
        let mut g = GroundGrid::new(&p, 0.0, 0.45);
        // Ground stops at 2.0 m (the lower road lies outside the checked range).
        ring_points(&mut g, |r| if r < 2.0 { Some(0.0) } else { None }, &p, 0.45);
        g.solve(&p);
        let d = g.drop_ahead(&p).ground_until.expect("drop expected");
        assert!(d > 1.0 && d < 2.6, "drop at {d}");
    }

    #[test]
    fn pitch_doubt_is_no_drop_but_a_step_still_is() {
        // levelling left 3.4° of pitch: flat ground reads 6 cm low per metre ahead (Gazebo:
        // 9 cm low at the first ring -> "drop", the robot stopped for good)
        let p = GroundP::default();
        let tilted = |g: &mut GroundGrid| ring_points(g, |r| Some(-0.06 * r), &p, 0.45);
        let mut g = GroundGrid::new(&p, 0.0, 0.45);
        tilted(&mut g);
        g.solve(&p);
        assert!(g.drop_ahead(&p) != DropCheck::default(), "test does not reproduce the false drop");
        // the levelling knows its pitch is uncertain (cells only beside the robot)
        let mut g = GroundGrid::new(&p, 0.0, 0.45);
        g.set_pitch_sd(0.01);
        tilted(&mut g);
        g.solve(&p);
        assert_eq!(g.drop_ahead(&p), DropCheck::default());
        // a real 15 cm step down just past the robot is still a drop with that doubt
        let mut g = GroundGrid::new(&p, 0.0, 0.45);
        g.set_pitch_sd(0.01);
        ring_points(&mut g, |_| Some(-0.15), &p, 0.45);
        g.solve(&p);
        assert!(g.drop_ahead(&p) != DropCheck::default(), "15 cm step missed");
    }
}
