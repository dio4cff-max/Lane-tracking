//! Correcting wheel odometry with what the LiDAR sees go past.
//!
//! Wheel odometry has a scale error (tyre wear, load, slip): 1–2 % is normal, which is
//! 2 m over a 100 m leg, enough to turn into the wrong place. A person judges distance
//! walked by watching things go by; here the roof pillars and wall corners do that.
//!
//! Tall points (pillars, wall corners, people) are grouped into small objects and
//! each object's centre is kept, in the odometry frame, with the scan's pose. About one
//! second later the same objects are seen again: predicted into the current robot frame
//! with the (corrected) odometry, they sit a little ahead of or behind where they are
//! seen. The median of that along-track offset, divided by the distance driven in
//! between, is the odometry's scale error; it is averaged slowly into a factor `k` that
//! multiplies every odometry increment from then on. Object centres are used rather than
//! raw points because points on a face parallel to the motion slide along with the
//! robot (the beams hit it at fixed angles) and would read as "not moving"; large objects
//! (walls) are left out for the same reason; the median ignores people who walk.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::types::{wrap_angle, Pose2};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LidarOdoP {
    pub enabled: bool,
    /// Points at least this high above the floor are features (pillars, walls, people).
    pub min_height: f32,
    /// Use features between these ranges (m) from the robot.
    pub r_min: f32,
    pub r_max: f32,
    /// Objects larger than this (m) in x or y are walls, not used.
    pub max_size: f32,
    /// Compare with the scan about this long ago (s), so the drive in between is long.
    pub baseline: f32,
    /// An object matches its earlier self if the centres are closer than this (m).
    pub match_dist: f32,
    /// Minimum matched objects to trust a comparison.
    pub min_matches: usize,
    /// Learning rate of the scale factor per trusted scan.
    pub rate: f32,
    /// Limits of the scale factor.
    pub k_min: f32,
    pub k_max: f32,
}

impl Default for LidarOdoP {
    fn default() -> Self {
        Self {
            enabled: true,
            min_height: 0.5,
            r_min: 1.0,
            r_max: 10.0,
            max_size: 0.6,
            baseline: 1.0,
            match_dist: 0.35,
            min_matches: 3,
            rate: 0.02,
            k_min: 0.92,
            k_max: 1.08,
        }
    }
}

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub struct LidarOdo {
    /// Scale applied to odometry increments.
    pub k: f32,
    /// Corrected pose and the raw pose it corresponds to.
    raw_last: Option<Pose2>,
    pub pose: Pose2,
    /// Recent scans: (time, pose, object centres in the odometry frame).
    hist: alloc::collections::VecDeque<(f64, Pose2, Vec<(f32, f32)>)>,
    /// Statistics for logging: trusted comparisons and the last measured error (m).
    pub trusted: u32,
    pub last_err: f32,
}

impl Default for LidarOdo {
    fn default() -> Self {
        Self { k: 1.0, raw_last: None, pose: Pose2::default(), hist: Default::default(), trusted: 0, last_err: 0.0 }
    }
}

impl LidarOdo {
    /// Corrected pose for a raw odometry pose (call with poses in time order).
    pub fn correct(&mut self, raw: Pose2) -> Pose2 {
        match self.raw_last {
            None => {
                self.pose = raw;
            }
            Some(last) => {
                let (dx, dy) = last.to_local(raw.x, raw.y);
                let dyaw = wrap_angle(raw.yaw - last.yaw);
                let (dx, dy) = (self.k * dx, self.k * dy);
                let (s, c) = self.pose.yaw.sin_cos();
                self.pose.x += c * dx - s * dy;
                self.pose.y += s * dx + c * dy;
                self.pose.yaw = wrap_angle(self.pose.yaw + dyaw);
            }
        }
        self.raw_last = Some(raw);
        self.pose
    }

    /// Update the scale from this scan's obstacle points `(x, y, height)` (robot frame)
    /// taken at the corrected pose `pose` at time `t`. Returns the measured along-track
    /// error (m) over the baseline if the comparison was trusted.
    pub fn update(&mut self, obs: &[(f32, f32, f32)], pose: Pose2, t: f64, p: &LidarOdoP) -> Option<f32> {
        let objs = objects(obs, p);
        let mut out = None;
        // the oldest kept scan that is at least `baseline` old
        while self.hist.len() > 1 && t - self.hist[1].0 >= p.baseline as f64 {
            self.hist.pop_front();
        }
        if let Some((t0, p0, prev)) = self.hist.front() {
            let (dx, _) = p0.to_local(pose.x, pose.y);
            let dyaw = wrap_angle(pose.yaw - p0.yaw).abs();
            if t - t0 >= 0.8 * p.baseline as f64 && dx > 0.25 && dyaw < 0.05 {
                let mut errs: Vec<f32> = Vec::new();
                for &(x, y) in &objs {
                    let best = prev
                        .iter()
                        .map(|&(wx, wy)| pose.to_local(wx, wy))
                        .map(|(px, py)| (px - x, (px - x).hypot(py - y)))
                        .min_by(|a, b| a.1.total_cmp(&b.1));
                    if let Some((e, d)) = best {
                        if d < p.match_dist {
                            errs.push(e);
                        }
                    }
                }
                if errs.len() >= p.min_matches {
                    errs.sort_by(f32::total_cmp);
                    let e = errs[errs.len() / 2];
                    // true travel = predicted + e  →  scale correction e / dx
                    let ratio = (e / dx).clamp(-0.2, 0.2);
                    self.k = (self.k * (1.0 + p.rate * ratio)).clamp(p.k_min, p.k_max);
                    self.trusted += 1;
                    self.last_err = e;
                    out = Some(e);
                }
            }
        }
        self.hist.push_back((t, pose, objs.iter().map(|&(x, y)| pose.to_world(x, y)).collect()));
        out
    }
}

/// Centres of small tall objects (pillars, people) in the robot frame.
fn objects(obs: &[(f32, f32, f32)], p: &LidarOdoP) -> Vec<(f32, f32)> {
    use crate::prelude::HashMap;
    const CELL: f32 = 0.2;
    let mut cells: HashMap<(i32, i32), Vec<(f32, f32)>> = HashMap::new();
    for q in obs {
        let r2 = q.0 * q.0 + q.1 * q.1;
        if q.2 >= p.min_height && r2 >= p.r_min * p.r_min && r2 <= p.r_max * p.r_max {
            cells.entry(((q.0 / CELL).floor() as i32, (q.1 / CELL).floor() as i32)).or_default().push((q.0, q.1));
        }
    }
    let mut seen = crate::prelude::HashSet::new();
    let mut out = Vec::new();
    let keys: Vec<(i32, i32)> = cells.keys().copied().collect();
    for k in keys {
        if !seen.insert(k) {
            continue;
        }
        // flood fill over neighbouring cells
        let mut stack = vec![k];
        let (mut sx, mut sy, mut n) = (0.0f32, 0.0f32, 0usize);
        let (mut x0, mut x1, mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        while let Some(c) = stack.pop() {
            for &(x, y) in &cells[&c] {
                sx += x;
                sy += y;
                n += 1;
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let nb = (c.0 + dx, c.1 + dy);
                    if cells.contains_key(&nb) && seen.insert(nb) {
                        stack.push(nb);
                    }
                }
            }
        }
        // Bounding-box centre, not the mean: which faces of a pillar are visible changes as
        // the robot passes (front face from afar, side face alongside), so the mean of the
        // points drifts with the robot; the face towards the path spans the whole pillar
        // length, so the extent along x stays put.
        // The corner nearest the robot along x is sampled densely from every viewpoint; the
        // far corner is at a grazing angle and is under-sampled more the further away the
        // object is, which would bias the estimate. Objects abeam (no clear near corner)
        // are skipped.
        let cx = 0.5 * (x0 + x1);
        if n >= 4 && x1 - x0 <= p.max_size && y1 - y0 <= p.max_size && cx.abs() > 1.0 {
            let _ = (sx, sy);
            out.push((if cx > 0.0 { x0 } else { x1 }, 0.5 * (y0 + y1)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pillars every 4 m on both sides of a straight walkway along +x.
    fn pillars(pose: &Pose2) -> Vec<(f32, f32, f32)> {
        let mut v = Vec::new();
        for k in -5..40 {
            for side in [-2.6f32, 2.6] {
                let (wx, wy) = (4.0 * k as f32, side);
                for dz in 0..6 {
                    for a in 0..6 {
                        let ang = a as f32 * core::f32::consts::PI / 3.0;
                        let (x, y) = pose.to_local(wx + 0.1 * ang.cos(), wy + 0.1 * ang.sin());
                        v.push((x, y, 0.6 + 0.3 * dz as f32));
                    }
                }
            }
        }
        v
    }

    #[test]
    fn learns_odometry_scale_from_pillars() {
        // odometry reports 3 % too little distance; the robot drives 60 m at 0.8 m/s
        let p = LidarOdoP::default();
        let mut lo = LidarOdo::default();
        let mut truth = Pose2::new(0.0, 0.0, 0.0);
        let mut raw = truth;
        for i in 0..750 {
            let corr = lo.correct(raw);
            lo.update(&pillars(&truth), corr, i as f64 * 0.1, &p);
            truth.x += 0.08;
            raw.x += 0.08 * 0.97;
        }
        assert!((lo.k - 1.0 / 0.97).abs() < 0.008, "k = {}", lo.k);
    }
}
