//! Virtual-lane reference: "drive in the centre of the kept half".
//!
//! ```text
//! w ≥ W2 (two lanes):  y_ref = kept_edge − inward · clamp(α·w, c_min, c_max)
//! w <  W2 (narrow):    y_ref = centre of the path
//! passing:             y_ref = kept_edge − inward · clamp((1−α)·w, c_min, w − c_min)
//! ```
//! Because the robot measures both edges itself, a path that is wider on one
//! side still gives the centre of the kept half.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::Params;
use crate::types::{Line, Side};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RefOut {
    pub y: f32,
    pub width: f32,
    pub narrow: bool,
    pub valid: bool,
}

/// `w_hold`: last measured width, used when one edge is missing.
pub fn lane_ref(p: &Params, left: Option<Line>, right: Option<Line>, w_hold: Option<f32>, x: f32, pass: bool) -> RefOut {
    let open = |kept: f32, inward: f32| {
        // Only the kept edge is visible and the other side is open: treat the path as wide.
        let lane = p.robot.width + 2.0 * p.lane.clearance;
        let off = p.lane.c_max.max(p.c_min()) + if pass { lane } else { 0.0 };
        RefOut { y: kept + inward * off, width: 0.0, narrow: false, valid: true }
    };
    let (yl, yr) = match (left, right, w_hold) {
        (Some(l), Some(r), _) => (l.y(x), r.y(x)),
        (Some(l), None, Some(w)) => (l.y(x), l.y(x) - w),
        (None, Some(r), Some(w)) => (r.y(x) + w, r.y(x)),
        (Some(l), None, None) if p.lane.side == Side::Left => return open(l.y(x), -1.0),
        (None, Some(r), None) if p.lane.side == Side::Right => return open(r.y(x), 1.0),
        _ => return RefOut::default(),
    };
    let w = yl - yr;
    if w <= p.robot.width {
        return RefOut { y: 0.5 * (yl + yr), width: w.max(0.0), narrow: true, valid: false };
    }
    let (kept, inward) = match p.lane.side {
        Side::Left => (yl, -1.0),
        Side::Right => (yr, 1.0),
    };
    let c_min = p.c_min();
    if w < p.two_lane_width() {
        return RefOut { y: 0.5 * (yl + yr), width: w, narrow: true, valid: true };
    }
    let off = if pass {
        ((1.0 - p.lane.alpha) * w).clamp(c_min, (w - c_min).max(c_min))
    } else {
        (p.lane.alpha * w).clamp(c_min, p.lane.c_max.max(c_min))
    };
    RefOut { y: kept + inward * off, width: w, narrow: false, valid: true }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(a: f32) -> Option<Line> {
        Some(Line { a, b: 0.0 })
    }

    #[test]
    fn centre_of_left_half() {
        let p = Params::default();
        // 4 m path: left wall at +1.8, curb at −2.2 → 1.0 m from the wall.
        let r = lane_ref(&p, line(1.8), line(-2.2), None, 2.0, false);
        assert!(r.valid && !r.narrow);
        assert!((r.y - 0.8).abs() < 1e-5);
    }

    #[test]
    fn asymmetric_widening_is_capped() {
        let p = Params::default();
        // Right side opens to a plaza: w = 8 m → α·w = 2 m, capped at c_max = 1.5 m.
        let r = lane_ref(&p, line(1.8), line(-6.2), None, 2.0, false);
        assert!((r.y - 0.3).abs() < 1e-5);
    }

    #[test]
    fn narrow_path_uses_centre() {
        let p = Params::default();
        let r = lane_ref(&p, line(1.0), line(-1.0), None, 2.0, false);
        assert!(r.narrow && r.valid && r.y.abs() < 1e-5);
    }

    #[test]
    fn missing_right_edge_uses_held_width() {
        let p = Params::default();
        let r = lane_ref(&p, line(1.8), None, Some(4.0), 2.0, false);
        assert!((r.y - 0.8).abs() < 1e-5);
    }

    #[test]
    fn open_far_side_keeps_c_max_from_kept_edge() {
        let p = Params::default();
        let r = lane_ref(&p, line(1.8), None, None, 2.0, false);
        assert!(r.valid && (r.y - 0.3).abs() < 1e-5);
    }

    #[test]
    fn passing_lane_is_centre_of_other_half() {
        let p = Params::default();
        let r = lane_ref(&p, line(1.8), line(-2.2), None, 2.0, true);
        assert!((r.y - (1.8 - 3.0)).abs() < 1e-5);
    }
}
