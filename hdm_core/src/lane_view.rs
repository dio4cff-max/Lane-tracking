//! What the robot "sees" of its lane, and whether it is in it.
//!
//! A walkway without markings still has a lane in the head of a person walking on it:
//! the kept edge on one side, an imagined divider down the middle of the walkway on the
//! other. This module builds that picture from the two edge lines and answers the
//! question a driver keeps asking — *am I in my lane, and for how long?*
//!
//! ```text
//!   kept edge  ─────────────────────────   y_k      (left edge when keeping left)
//!                  ▲ gap_edge
//!               [robot]   ── heading θ
//!                  ▼ gap_div
//!   divider    - - - - - - - - - - - - -   y_d = ½(y_k + y_o)
//!
//!   other edge ─────────────────────────   y_o
//! ```
//!
//! *Time to line crossing* (TLC, a classic measure of how drivers keep lane) is the time
//! until the body reaches the kept edge or the divider at the current heading and speed.
//! On a narrow path (one lane) the far edge takes the place of the divider.
//!
//! Everything is in the robot frame (x ahead, y left), measured at the robot's position
//! (x = 0). Only the lines from [`crate::edges`] are used, so the lane picture is exactly
//! what the controller acts on.

#[allow(unused_imports)]
use crate::prelude::*;

use serde::Serialize;

use crate::types::{Line, Side};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LaneState {
    /// No lane picture (edges lost, turning at a junction, or too little confidence).
    #[default]
    Unknown,
    InLane,
    /// Inside, but close to (or heading soon into) the kept edge.
    NearEdge,
    /// Inside, but close to (or heading soon into) the divider.
    NearDivider,
    /// Body over the divider or the kept edge without meaning to be.
    OutOfLane,
    /// Deliberately in the other half to pass something (overtaking).
    Passing,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct LaneView {
    pub valid: bool,
    /// Kept edge, divider (None on a narrow path), and the opposite edge, robot frame.
    pub kept: Option<Line>,
    pub divider: Option<Line>,
    pub other: Option<Line>,
    /// Walkway width (m) and whether it is too narrow for two lanes.
    pub width: f32,
    pub narrow: bool,
    /// Robot centre from the walkway centre line, positive towards the kept side (m).
    pub offset: f32,
    /// Position inside the lane: 0 at the divider (or far edge), 1 at the kept edge.
    pub pos: f32,
    /// Heading relative to the walkway, positive when turning towards the kept edge (rad).
    pub heading: f32,
    /// Free space between the body and the kept edge / the divider (m, < 0: over it).
    pub gap_edge: f32,
    pub gap_div: f32,
    /// Time to line crossing (s); None when moving away from that line or standing.
    pub tlc_edge: Option<f32>,
    pub tlc_div: Option<f32>,
    /// 0..1: how much of the picture is measured rather than remembered.
    pub conf: f32,
    pub state: LaneState,
}

#[derive(Clone, Copy, Debug)]
pub struct LaneViewP {
    /// Gap (m) below which the robot counts as near a line.
    pub warn_gap: f32,
    /// TLC (s) below which the robot counts as heading into a line.
    pub warn_tlc: f32,
    /// Confidence below which the lane is reported as unknown.
    pub min_conf: f32,
}

impl Default for LaneViewP {
    fn default() -> Self {
        Self { warn_gap: 0.15, warn_tlc: 1.5, min_conf: 0.3 }
    }
}

/// Inputs gathered from one scan of the pipeline.
#[derive(Clone, Copy, Debug)]
pub struct LaneInputs {
    pub left: Option<Line>,
    pub right: Option<Line>,
    pub left_held: bool,
    pub right_held: bool,
    /// Last measured width, used when one edge is missing.
    pub w_hold: Option<f32>,
    pub side: Side,
    pub half_width: f32,
    /// Narrower than this is one lane (see [`crate::Params::two_lane_width`]).
    pub two_lane_width: f32,
    /// Forward speed (m/s).
    pub v: f32,
    /// Confidence of the kept edge from the re-check loop.
    pub recheck_conf: f32,
    pub passing: bool,
    /// False while turning at a junction, turning around, or stopped at the goal.
    pub following: bool,
}

pub fn lane_view(i: &LaneInputs, p: &LaneViewP) -> LaneView {
    let mut out = LaneView::default();
    if !i.following {
        return out;
    }
    let s = i.side.sign();
    let (kept_m, other_m, kept_held, other_held) = match i.side {
        Side::Left => (i.left, i.right, i.left_held, i.right_held),
        Side::Right => (i.right, i.left, i.right_held, i.left_held),
    };
    // Fill a missing edge from the remembered width, like a person who saw it a moment ago.
    let shift = |l: Line, by: f32| Line { a: l.a + by, b: l.b };
    let (kept, other, measured) = match (kept_m, other_m, i.w_hold) {
        (Some(k), Some(o), _) => (k, o, (!kept_held as u8 + !other_held as u8) as f32 / 2.0),
        (Some(k), None, Some(w)) => (k, shift(k, -s * w), if kept_held { 0.0 } else { 0.5 }),
        (None, Some(o), Some(w)) => (shift(o, s * w), o, if other_held { 0.0 } else { 0.5 }),
        _ => return out,
    };
    // distances across the walkway (perpendicular to the edges), not along the robot's y axis
    let c = 1.0 / (1.0 + (0.5 * (kept.b + other.b)).powi(2)).sqrt();
    let (yk, yo) = (c * kept.y(0.0), c * other.y(0.0));
    let width = s * (yk - yo);
    if width <= 2.0 * i.half_width {
        return out;
    }
    let narrow = width < i.two_lane_width;
    let divider = Line { a: 0.5 * (kept.a + other.a), b: 0.5 * (kept.b + other.b) };
    // inner boundary of the lane: the divider, or the far edge on a one-lane path
    let inner = if narrow { other } else { divider };
    let yi = c * inner.y(0.0);

    out.valid = true;
    out.kept = Some(kept);
    out.other = Some(other);
    out.divider = (!narrow).then_some(divider);
    out.width = width;
    out.narrow = narrow;
    out.offset = -s * c * divider.y(0.0);
    let lane_w = s * (yk - yi);
    out.pos = (-s * yi / lane_w).clamp(-1.0, 2.0);
    // walkway direction = mean slope of the two edges; robot heading relative to it
    out.heading = -s * divider.b.atan();
    out.gap_edge = s * yk - i.half_width;
    out.gap_div = -s * yi - i.half_width;
    let lat = i.v * out.heading.sin(); // towards the kept edge
    if lat > 1e-3 {
        out.tlc_edge = Some(out.gap_edge.max(0.0) / lat);
    } else if lat < -1e-3 {
        out.tlc_div = Some(out.gap_div.max(0.0) / -lat);
    }
    out.conf = (i.recheck_conf * (0.4 + 0.6 * measured)).clamp(0.0, 1.0);

    out.state = if out.conf < p.min_conf {
        LaneState::Unknown
    } else if i.passing {
        LaneState::Passing
    } else if out.gap_edge < 0.0 || out.gap_div < 0.0 {
        LaneState::OutOfLane
    } else if out.gap_edge < p.warn_gap || out.tlc_edge.map_or(false, |t| t < p.warn_tlc) {
        LaneState::NearEdge
    } else if out.gap_div < p.warn_gap || out.tlc_div.map_or(false, |t| t < p.warn_tlc) {
        LaneState::NearDivider
    } else {
        LaneState::InLane
    };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(yl: f32, yr: f32, b: f32) -> LaneInputs {
        LaneInputs {
            left: Some(Line { a: yl, b }),
            right: Some(Line { a: yr, b }),
            left_held: false,
            right_held: false,
            w_hold: None,
            side: Side::Left,
            half_width: 0.3,
            two_lane_width: 2.0,
            v: 1.0,
            recheck_conf: 1.0,
            passing: false,
            following: true,
        }
    }

    #[test]
    fn centred_in_left_half() {
        // 5 m walkway, robot 1.75 m from the left edge
        let v = lane_view(&inputs(1.75, -3.25, 0.0), &LaneViewP::default());
        assert!(v.valid && !v.narrow);
        assert!((v.width - 5.0).abs() < 1e-5);
        assert!((v.offset - 0.75).abs() < 1e-5);
        assert!((v.gap_edge - 1.45).abs() < 1e-5);
        assert!((v.gap_div - 0.45).abs() < 1e-5);
        assert!((v.pos - 0.3).abs() < 1e-5);
        assert_eq!(v.state, LaneState::InLane);
    }

    #[test]
    fn over_the_divider() {
        let v = lane_view(&inputs(2.6, -2.4, 0.0), &LaneViewP::default());
        assert!(v.offset < 0.0 && v.gap_div < 0.0);
        assert_eq!(v.state, LaneState::OutOfLane);
    }

    #[test]
    fn heading_into_the_edge_gives_tlc() {
        // edges slope down to the right in the robot frame: robot heads left, into the kept edge
        let v = lane_view(&inputs(1.75, -3.25, -0.5), &LaneViewP::default());
        assert!(v.heading > 0.0);
        let t = v.tlc_edge.unwrap();
        let c = 1.0 / 1.25f32.sqrt();
        assert!((v.gap_edge - (1.75 * c - 0.3)).abs() < 1e-5);
        assert!((t - v.gap_edge / (0.5f32.atan().sin())).abs() < 1e-3);
        assert_eq!(v.state, LaneState::InLane);
        let v = lane_view(&inputs(0.8, -4.2, -0.5), &LaneViewP::default());
        assert_eq!(v.state, LaneState::NearEdge);
    }

    #[test]
    fn missing_edge_filled_from_held_width() {
        let mut i = inputs(1.75, -3.25, 0.0);
        i.right = None;
        i.w_hold = Some(5.0);
        let v = lane_view(&i, &LaneViewP::default());
        assert!(v.valid && (v.offset - 0.75).abs() < 1e-5);
        assert!(v.conf < 0.8);
    }

    #[test]
    fn narrow_path_uses_far_edge() {
        let v = lane_view(&inputs(0.8, -0.8, 0.0), &LaneViewP::default());
        assert!(v.narrow && v.divider.is_none());
        assert!((v.gap_div - 0.5).abs() < 1e-5);
        assert_eq!(v.state, LaneState::InLane);
    }

    #[test]
    fn right_keeping_mirrors() {
        let mut i = inputs(3.25, -1.75, 0.0);
        i.side = Side::Right;
        let v = lane_view(&i, &LaneViewP::default());
        assert!((v.offset - 0.75).abs() < 1e-5 && v.state == LaneState::InLane);
    }

    #[test]
    fn unknown_without_edges_or_when_turning() {
        let mut i = inputs(1.75, -3.25, 0.0);
        i.following = false;
        assert_eq!(lane_view(&i, &LaneViewP::default()).state, LaneState::Unknown);
        let mut i = inputs(1.75, -3.25, 0.0);
        i.left = None;
        i.right = None;
        assert!(!lane_view(&i, &LaneViewP::default()).valid);
    }
}
