//! Turning into an opening the way a driver does it.
//!
//! * While the walkway is straight (both edges seen and parallel) the node keeps
//!   a [`Straight`]: the walkway heading and a point on the robot's lane line, in
//!   the odometry frame. When the edges stop agreeing (a junction or bend ahead)
//!   the robot keeps driving along this remembered line instead of chasing
//!   edges that bend away.
//! * When the route's opening is confirmed, [`plan`] builds the path: along the
//!   lane line, a quarter arc concentric with the inner corner, then out along
//!   the new lane. The same two-point steering follows it.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::Params;
use crate::types::{wrap_angle, Line, Pose2, Side};
use core::f32::consts::FRAC_PI_2;

#[derive(Clone, Copy, Debug)]
pub struct Straight {
    /// Walkway heading in the odometry frame.
    pub heading: f32,
    /// A point on the robot's lane line (odometry frame).
    pub point: (f32, f32),
    pub width: f32,
    /// Distance from the kept edge to the lane line.
    pub ref_off: f32,
    pub at: Pose2,
    /// Measured from two parallel edges (true) or only estimated (from a turn plan, or
    /// assumed from odometry). An estimate never overrides edges that are actually seen.
    pub measured: bool,
}

impl Straight {
    /// The remembered lane line in the robot frame at `pose`.
    pub fn line_in(&self, pose: &Pose2) -> Line {
        let (px, py) = pose.to_local(self.point.0, self.point.1);
        let b = wrap_angle(self.heading - pose.yaw).tan().clamp(-3.0, 3.0);
        Line { a: py - b * px, b }
    }
}

#[derive(Clone, Debug)]
pub struct TurnPlan {
    pub pts: Vec<(f32, f32)>,
    pub end_idx: usize,
    pub idx: usize,
    pub radius: f32,
    pub heading_out: f32,
    /// Intersection of the old and new lane lines (odometry frame).
    pub corner: (f32, f32),
    /// Along the new heading, the walkway centre-line corner lies this far behind `corner`.
    pub corner_shift: f32,
    /// The new walkway as planned: width and the lane's distance from the kept edge.
    pub new_width: f32,
    pub new_ref_off: f32,
}

const STEP: f32 = 0.25;

fn add(a: (f32, f32), b: (f32, f32), k: f32) -> (f32, f32) {
    (a.0 + b.0 * k, a.1 + b.1 * k)
}

// `f32` squared distances are within 2e-7 (relative) of the exact value and `hypot` is
// within one ulp, so pairs whose squared distance is clearly beyond a bound cannot
// change a `hypot` comparison or minimum. Only the borderline ones call `hypot`, which
// keeps the results bit-identical to calling it for every pair (on the chip `hypotf`
// is the slow part: ~1 µs each, and a turn plan used to make about a million calls).
const REL: f32 = 1e-6;

/// `dx.hypot(dy) <= r`, without calling `hypot` unless it is borderline.
#[inline]
pub(crate) fn within(dx: f32, dy: f32, r: f32) -> bool {
    let (d2, r2) = (dx * dx + dy * dy, r * r);
    if d2 < r2 * (1.0 - REL) {
        true
    } else if d2 > r2 * (1.0 + REL) {
        false
    } else {
        dx.hypot(dy) <= r
    }
}

/// Smallest `hypot` distance between a point of `a` and a point of `b` (infinity if
/// either is empty): the same value as folding `hypot` over every pair.
pub(crate) fn min_dist(a: &[(f32, f32)], b: &[(f32, f32)]) -> f32 {
    if a.is_empty() || b.is_empty() {
        return f32::INFINITY;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for c in b {
        x0 = x0.min(c.0);
        y0 = y0.min(c.1);
        x1 = x1.max(c.0);
        y1 = y1.max(c.1);
    }
    // Lower bound of the squared distance from `q` to the box around `b`.
    let box_d2 = |q: &(f32, f32)| {
        let dx = (x0 - q.0).max(q.0 - x1).max(0.0);
        let dy = (y0 - q.1).max(q.1 - y1).max(0.0);
        dx * dx + dy * dy
    };
    // Pass 1: smallest squared distance in f32.
    let mut m = f32::INFINITY;
    for q in a {
        if box_d2(q) > m * (1.0 + REL) {
            continue;
        }
        for c in b {
            let (dx, dy) = (c.0 - q.0, c.1 - q.1);
            m = m.min(dx * dx + dy * dy);
        }
    }
    // Pass 2: `hypot` only for pairs that could be the true minimum.
    let lim = m * (1.0 + 4.0 * REL) + f32::MIN_POSITIVE;
    let mut best = f32::INFINITY;
    for q in a {
        if box_d2(q) > lim {
            continue;
        }
        for c in b {
            let (dx, dy) = (c.0 - q.0, c.1 - q.1);
            if dx * dx + dy * dy <= lim {
                best = best.min(dx.hypot(dy));
            }
        }
    }
    best
}

/// `min_dist(a, b) >= lim`, answered without the exact minimum: it stops at the first pair
/// closer than `lim` and skips points of `a` whose distance to the box around `b` is clearly
/// beyond `lim`. Same answer as the comparison, bit for bit.
pub(crate) fn all_at_least(a: &[(f32, f32)], b: &[(f32, f32)], lim: f32) -> bool {
    if a.is_empty() || b.is_empty() || lim <= 0.0 {
        return true;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for c in b {
        x0 = x0.min(c.0);
        y0 = y0.min(c.1);
        x1 = x1.max(c.0);
        y1 = y1.max(c.1);
    }
    let (lo, hi) = (lim * lim * (1.0 - REL), lim * lim * (1.0 + REL));
    for q in a {
        let dx = (x0 - q.0).max(q.0 - x1).max(0.0);
        let dy = (y0 - q.1).max(q.1 - y1).max(0.0);
        if dx * dx + dy * dy > hi {
            continue;
        }
        for c in b {
            let (dx, dy) = (c.0 - q.0, c.1 - q.1);
            let d2 = dx * dx + dy * dy;
            if d2 < lo || (d2 <= hi && dx.hypot(dy) < lim) {
                return false;
            }
        }
    }
    true
}

/// Plan a turn towards `side` into the opening whose centre (on the current
/// edge line, odometry frame) is `o` and whose own width is `cross_w`.
///
/// The target lane uses the same "centre of the kept half" rule in the new
/// walkway. The arc radius is the largest (smoothest) one that keeps
/// `clearance` from every obstacle point seen around the corner (`pts`, odometry
/// frame); with no points it is the radius concentric with a corner rounded by
/// `default_inner`.
#[allow(clippy::too_many_arguments)]
pub fn plan(pose: &Pose2, s: &Straight, o: (f32, f32), cross_w: f32, side: Side, p: &Params, pts: &[(f32, f32)], default_inner: f32) -> TurnPlan {
    let keep = p.lane.side;
    let sg = side.sign();
    let h0 = s.heading;
    let h1 = wrap_angle(h0 + sg * FRAC_PI_2);
    let d0 = (h0.cos(), h0.sin());
    let d1 = (h1.cos(), h1.sin());
    let n0 = (-d0.1, d0.0);
    let n1 = (-d1.1, d1.0); // left of the new heading
    let w = if cross_w > p.robot.width { cross_w } else { s.width };
    let ref_off = if w < p.two_lane_width() { 0.5 * w } else { (p.lane.alpha * w).clamp(p.c_min(), p.lane.c_max.max(p.c_min())) };
    let lane_from_centre = w / 2.0 - ref_off;
    let off_t = match keep {
        Side::Left => lane_from_centre,
        Side::Right => -lane_from_centre,
    };
    let q = add(o, n1, off_t);
    let t = (q.0 - s.point.0) * d0.0 + (q.1 - s.point.1) * d0.1;
    let p_int = add(s.point, d0, t);
    let along = (p_int.0 - pose.x) * d0.0 + (p_int.1 - pose.y) * d0.1;
    let r_max = (along - 0.3).clamp(1.0, 6.0);
    let d_inner = if side == keep { s.ref_off } else { s.width - s.ref_off };
    let geom = |r: f32| {
        let start = add(p_int, d0, -r);
        let end = add(p_int, d1, r);
        let ctr = add(start, n0, sg * r);
        (start, end, ctr)
    };
    let arc = |r: f32, step: f32| -> Vec<(f32, f32)> {
        let (start, _, ctr) = geom(r);
        let a0 = (start.1 - ctr.1).atan2(start.0 - ctr.0);
        let n = ((FRAC_PI_2 * r) / step).ceil().max(2.0) as usize;
        (0..=n).map(|j| {
            let a = a0 + sg * FRAC_PI_2 * j as f32 / n as f32;
            (ctr.0 + r * a.cos(), ctr.1 + r * a.sin())
        }).collect()
    };
    let near: Vec<(f32, f32)> = pts
        .iter()
        .copied()
        .filter(|q| {
            let (dx, dy) = (q.0 - p_int.0, q.1 - p_int.1);
            let d2 = dx * dx + dy * dy;
            d2 < 81.0 * (1.0 - REL) || (d2 <= 81.0 * (1.0 + REL) && dx.hypot(dy) < 9.0)
        })
        .collect();
    let clear_path = |r: f32| -> Vec<(f32, f32)> {
        let (start, end, _) = geom(r);
        let mut path = arc(r, 0.25);
        for k in 1..=8 {
            path.push(add(start, d0, -0.25 * k as f32));
            path.push(add(end, d1, 0.25 * k as f32));
        }
        path
    };
    let need = 0.5 * p.robot.width + 0.25;
    // Points of the inner corner: behind the new lane line, on the turn side of the old one.
    let inner: Vec<(f32, f32)> = near
        .iter()
        .copied()
        .filter(|q| {
            let (dx, dy) = (q.0 - p_int.0, q.1 - p_int.1);
            dx * d0.0 + dy * d0.1 < 0.0 && sg * (dx * n0.0 + dy * n0.1) > 0.0
        })
        .collect();
    // Stay in the lane through the bend: keep about the straight's distance to the inner
    // edge (a rounded walkway gives the concentric arc, a sharp corner a tighter one).
    let keep_inner = d_inner - 0.25;
    let inner_path = |r: f32| -> Vec<(f32, f32)> {
        let (start, end, _) = geom(r);
        let mut path = arc(r, 0.25);
        path.push(start);
        path.push(end);
        path
    };
    let r = if near.is_empty() {
        (d_inner + default_inner).min(r_max)
    } else {
        // The largest radius whose path keeps `need` from every point (and the lane distance
        // from the inner corner). Only a yes/no per radius: the exact clearance is needed
        // only when no radius passes, to fall back to the clearest one.
        let mut chosen = None;
        let mut r = r_max;
        while r >= 1.0 {
            if all_at_least(&near, &clear_path(r), need) && (inner.is_empty() || all_at_least(&inner, &inner_path(r), keep_inner)) {
                chosen = Some(r);
                break;
            }
            r -= 0.25;
        }
        chosen.unwrap_or_else(|| {
            let mut best = (f32::NEG_INFINITY, 1.0f32);
            let mut r = r_max;
            while r >= 1.0 {
                let c = min_dist(&near, &clear_path(r));
                if c > best.0 {
                    best = (c, r);
                }
                r -= 0.25;
            }
            best.1
        })
    };
    let (start, end, _) = geom(r);
    let mut pts_out = Vec::new();
    let from = (pose.x - s.point.0) * d0.0 + (pose.y - s.point.1) * d0.1;
    let mut k = from;
    while k < t - r {
        pts_out.push(add(s.point, d0, k));
        k += STEP;
    }
    let _ = start;
    pts_out.extend(arc(r, STEP));
    let end_idx = pts_out.len() - 1;
    for j in 1..=40 {
        pts_out.push(add(end, d1, j as f32 * STEP));
    }
    // Old lane line is `old_off` left of the old centre line; d1 · (left of d0) = sg.
    let old_off = match keep {
        Side::Left => s.width / 2.0 - s.ref_off,
        Side::Right => -(s.width / 2.0 - s.ref_off),
    };
    TurnPlan { pts: pts_out, end_idx, idx: 0, radius: r, heading_out: h1, corner: p_int, corner_shift: sg * old_off, new_width: w, new_ref_off: ref_off }
}

impl TurnPlan {
    /// Move the progress index to the plan point closest to (x, y) (never backwards).
    pub fn advance(&mut self, x: f32, y: f32) {
        let hi = (self.idx + 40).min(self.pts.len() - 1);
        let mut best = (f32::INFINITY, self.idx);
        for i in self.idx..=hi {
            let (px, py) = self.pts[i];
            let d = (px - x).powi(2) + (py - y).powi(2);
            if d < best.0 {
                best = (d, i);
            }
        }
        self.idx = best.1;
    }

    /// Plan point `dist` metres ahead of the current progress.
    pub fn ahead(&self, dist: f32) -> (f32, f32) {
        self.pts[(self.idx + (dist / STEP) as usize).min(self.pts.len() - 1)]
    }

    pub fn done(&self) -> bool {
        self.idx >= self.end_idx + 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site() -> Params {
        let mut p = Params::default();
        p.lane.alpha = 0.35;
        p.lane.c_max = 2.0;
        p
    }

    #[test]
    fn left_turn_ends_in_the_new_lane() {
        // Walkway along +x, 5 m wide, lane 1.75 m from the left edge (y = +0.75 from centre 0).
        let s = Straight { heading: 0.0, point: (0.0, 0.75), width: 5.0, ref_off: 1.75, at: Pose2::default(), measured: true };
        // Cross walkway centred at x = 20, opening centre on the left edge line (y = 2.5).
        let prm = site();
        let p = plan(&Pose2::new(0.0, 0.75, 0.0), &s, (20.0, 2.5), 5.0, Side::Left, &prm, &[], 2.5);
        let (ex, ey) = p.pts[p.end_idx];
        // New heading +y: left cart lane is 0.75 m left (−x) of the cross centreline x = 20.
        assert!((ex - 19.25).abs() < 0.05, "end x {ex}");
        assert!(ey > 0.75);
        assert!((p.radius - 4.25).abs() < 1e-3);
    }

    #[test]
    fn right_turn_from_left_lane_uses_wide_arc() {
        let s = Straight { heading: 0.0, point: (0.0, 0.75), width: 5.0, ref_off: 1.75, at: Pose2::default(), measured: true };
        let prm = site();
        let p = plan(&Pose2::new(0.0, 0.75, 0.0), &s, (20.0, -2.5), 5.0, Side::Right, &prm, &[], 2.5);
        let (ex, _) = p.pts[p.end_idx];
        // New heading −y: left cart lane is 0.75 m left (+x) of the centreline.
        assert!((ex - 20.75).abs() < 0.05, "end x {ex}");
        assert!((p.radius - 5.75).abs() < 1e-3);
    }

    #[test]
    fn radius_shrinks_to_clear_a_sharp_corner() {
        let s = Straight { heading: 0.0, point: (0.0, 0.75), width: 5.0, ref_off: 1.75, at: Pose2::default(), measured: true };
        // Sharp inner corner at (17.5, 2.5): wall points along both edges.
        let mut pts = Vec::new();
        for k in 0..20 {
            pts.push((17.5 - 0.25 * k as f32, 2.5));
            pts.push((17.5, 2.5 + 0.25 * k as f32));
        }
        let p = plan(&Pose2::new(0.0, 0.75, 0.0), &s, (20.0, 2.5), 5.0, Side::Left, &site(), &pts, 2.5);
        let clear = pts.iter().map(|q| p.pts.iter().map(|c| (c.0 - q.0).hypot(c.1 - q.1)).fold(f32::INFINITY, f32::min)).fold(f32::INFINITY, f32::min);
        assert!(clear >= 0.55, "clearance {clear} with radius {}", p.radius);
    }

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn fast_distances_are_bit_identical_to_hypot() {
        let brute = |a: &[(f32, f32)], b: &[(f32, f32)]| a.iter().map(|q| b.iter().map(|c| (c.0 - q.0).hypot(c.1 - q.1)).fold(f32::INFINITY, f32::min)).fold(f32::INFINITY, f32::min);
        let mut s = 7u64;
        for trial in 0..400 {
            let scale = [0.01f32, 1.0, 9.0, 120.0][trial % 4];
            let off = (lcg(&mut s) * 150.0, lcg(&mut s) * 150.0);
            let na = 1 + (trial * 7) % 60;
            let nb = 1 + (trial * 3) % 40;
            let a: Vec<(f32, f32)> = (0..na).map(|_| (off.0 + lcg(&mut s) * scale, off.1 + lcg(&mut s) * scale)).collect();
            let mut b: Vec<(f32, f32)> = (0..nb).map(|_| (off.0 + lcg(&mut s) * scale, off.1 + lcg(&mut s) * scale)).collect();
            // Near-ties: points on a circle around a[0] at almost the same radius.
            if trial % 3 == 0 {
                let r = 0.5 * scale;
                for k in 0..16 {
                    let ang = k as f32 * 0.39;
                    b.push((a[0].0 + (r + k as f32 * 1e-7) * ang.cos(), a[0].1 + r * ang.sin()));
                }
            }
            let m = brute(&a, &b);
            assert_eq!(min_dist(&a, &b).to_bits(), m.to_bits(), "trial {trial}");
            for lim in [m, f32::from_bits(m.to_bits() + 1), f32::from_bits(m.to_bits() - 1), 0.5 * m, 2.0 * m, 0.3 * scale, -1.0] {
                assert_eq!(all_at_least(&a, &b, lim), m >= lim, "trial {trial} lim {lim}");
            }
            for q in &a {
                for c in &b {
                    let (dx, dy) = (c.0 - q.0, c.1 - q.1);
                    let r = dx.hypot(dy);
                    for rr in [r, f32::from_bits(r.to_bits() + 1), f32::from_bits(r.to_bits().saturating_sub(1)), 0.5 * scale] {
                        assert_eq!(within(dx, dy, rr), dx.hypot(dy) <= rr);
                    }
                }
            }
        }
        assert_eq!(min_dist(&[], &[(1.0, 1.0)]), f32::INFINITY);
    }
}
