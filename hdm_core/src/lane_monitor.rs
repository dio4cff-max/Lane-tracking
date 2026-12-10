//! Lane monitor: is the robot inside its own lane? (camera only; it does not steer.)
//!
//! For the hybrid system: the 3D LiDAR and the navigation stack drive the robot, the camera only
//! checks the lane and reports. Input per camera frame (robot base frame): floor points of painted
//! lines and walkway-edge points from `camera_lane_node`. Both kinds are fitted as straight lines
//! and tracked with [`CentreLine`] (one instance for the paint, one for the edges, so a walkway
//! edge and a painted line never replace each other). The robot's lane is the nearest boundary on
//! each side, painted line or walkway edge (the same rule the core uses to drive with paint); with
//! one boundary only, the other is that boundary ± the learnt half width; when the paint is lost,
//! the lane is held from the remembered edge side for a while.
//!
//! Output ([`LaneStatus`]): where the robot is in the lane (offset from the lane centre, + = left),
//! the free margin from each side of the robot body to the boundary, the heading relative to the
//! lane, the kind of each boundary, and a debounced state:
//!
//! * `InLane` — both margins at least `warn_margin`;
//! * `NearBoundary` — a margin between 0 and `warn_margin`;
//! * `OutOfLane` — the body crosses a boundary (a margin below 0);
//! * `WrongLane` — inside a lane, but a painted line is where the walkway edge should be (e.g. in
//!   Gazebo the robot's lane has the walkway edge on its left and the yellow line on its right;
//!   the oncoming lane has them the other way round). Only `edge` expectations can show this: a
//!   lane between two painted lines looks the same as its neighbour;
//! * `NoLane` — no painted line seen or held: nothing to judge (the driving stack keeps the last
//!   offset from the walkway edge; the monitor does not guess a lane from the edges alone, since
//!   the leftmost lane can be a pedestrian lane).
//!
//! A state is reported after `confirm` consecutive frames agree (no flicker on one bad frame).

use crate::centre_line::{CentreLine, CentreLineP};
#[allow(unused_imports)]
use crate::prelude::*; // f32 maths without std
use crate::types::Pose2;
use serde::{Deserialize, Serialize};

/// What bounds the lane on one side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Boundary {
    Any,
    None,
    /// Painted line, style not known (yet).
    Paint,
    Edge,
    /// Painted line voted solid / dashed (`CentreLine::style`).
    Solid,
    Dashed,
}

impl Boundary {
    pub fn is_paint(self) -> bool {
        matches!(self, Boundary::Paint | Boundary::Solid | Boundary::Dashed)
    }

    /// `got` on a side where `self` is expected shows the robot is in another lane, beyond that
    /// side: paint where the walkway edge should be, or the other line style (hospital going lane:
    /// solid on the left, dashed on the right -> dashed on the left = the return lane, solid on
    /// the right = the pedestrian lane). An edge where paint is expected is only paint out of view
    /// (a bend), and `Paint` of unknown style proves nothing about the style.
    pub fn contradicts(self, got: Boundary) -> bool {
        match self {
            Boundary::Edge => got.is_paint(),
            Boundary::Solid => got == Boundary::Dashed,
            Boundary::Dashed => got == Boundary::Solid,
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaneCheck {
    NoLane,
    InLane,
    NearBoundary,
    OutOfLane,
    WrongLane,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LaneMonitorP {
    /// Half the robot body width (m).
    pub half_width: f32,
    /// `OutOfLane` needs this frame's evidence near the robot: at least `near_min` points (paint or
    /// edge, as the crossed boundary) within `near_x` ahead along it. A line fitted to far blobs
    /// and extended back to the robot is no proof (hospital clips: most false alarms), so without
    /// it the state is only `NearBoundary`.
    pub near_x: f32,
    pub near_min: usize,
    /// A margin below this is `NearBoundary`.
    pub warn_margin: f32,
    /// Frames a new state must hold before it is reported.
    pub confirm: u32,
    /// Frames an alarm (`OutOfLane` / `WrongLane`) must hold before it is reported: an alarm makes
    /// the robot act, so it needs more proof than other states. 6 frames (1.2 s at 5 fps) halved
    /// the false alarms on the hospital clips (3.4 % -> 1.7 %) and kept 80 % of the true off-lane
    /// frames (clip round 4).
    pub confirm_alarm: u32,
    /// Where along the robot the lane is judged (m ahead of the base; 0 = the base).
    pub x_eval: f32,
    /// A walkway edge closer than this to the paint on the same side is not used (as the core's
    /// `c_min`: a lane must leave room for the robot).
    pub c_min: f32,
    /// Expected boundary kinds of the robot's own lane (`any` = do not check; see
    /// [`Boundary::contradicts`]). Hospital going lane: `solid` left, `dashed` right; Gazebo
    /// (one yellow line): `edge` left, `paint` right.
    pub expect_left: Boundary,
    pub expect_right: Boundary,
    /// A lane wider than twice the learnt half width plus this, bounded by paint on one side and
    /// the walkway edge on the other, is a painted line missed (dashes out of view, or under the
    /// robot): the lane is that paint ∓ the learnt half width instead. Gazebo drift_corr: with the
    /// dashed line lost the "lane" ran from the solid line to the far walkway edge (4 m) and its
    /// centre, 1.6 m right, put the corrected robot on the dashed line.
    pub wide_tol: f32,
    /// Painted lines (same parameters as the driving core's `centre_line`).
    pub paint: CentreLineP,
    /// Walkway edge lines.
    pub edge: CentreLineP,
}

impl Default for LaneMonitorP {
    fn default() -> Self {
        Self {
            half_width: 0.3,
            near_x: 2.0,
            near_min: 8,
            warn_margin: 0.15,
            confirm: 3,
            confirm_alarm: 6,
            x_eval: 0.0,
            c_min: 0.4,
            wide_tol: 0.5,
            expect_left: Boundary::Any,
            expect_right: Boundary::Any,
            // min_run: a line through two separate blobs (patch + arrow) is no lane line (clips)
            // near paint / edges only: the lane is judged at the robot, and a straight line fitted to
            // 8 m of a bend misses it there by ~0.3 m (Gazebo hybrid_1)
            // max_age 15: a dashed line (1 m dash, 2 m gap) is out of the 4 m view for up to ~1 s;
            // forgotten sooner, the lane fell back to the walkway edge, 4 m wide (Gazebo hlanes_1)
            paint: CentreLineP { max_x: 4.0, min_run: 0.5, max_age: 15, ..CentreLineP::default() },
            edge: CentreLineP { tol: 0.12, min_inliers: 12, min_sep: 1.5, gate: 0.5, max_x: 4.0, max_y: 6.0, edge_hold: 0.0, ..CentreLineP::default() },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaneStatus {
    /// Debounced state.
    pub state: LaneCheck,
    /// This frame's state (before debouncing).
    pub raw: LaneCheck,
    /// Robot base relative to the lane centre at `x_eval` (m, + = left of the centre). NaN without a lane.
    pub offset: f32,
    /// Lane width (m).
    pub width: f32,
    /// Free space from the robot's left / right side to the boundary (m; < 0 = crossing it).
    pub margin_l: f32,
    pub margin_r: f32,
    /// Robot heading relative to the lane direction (rad, + = turned left).
    pub heading: f32,
    pub left: Boundary,
    pub right: Boundary,
    /// The lane comes from paint seen in the last frames (false: held from the edge).
    pub paint_seen: bool,
    /// Where the centre of the robot's own lane is, from the base (m, + = left; NaN without a
    /// lane): the lane centre, one lane width further when this frame shows the wrong lane.
    pub shift: f32,
}

#[derive(Default)]
pub struct LaneMonitor {
    paint: CentreLine,
    edge: CentreLine,
    shown: Option<LaneCheck>,
    cand: Option<(LaneCheck, u32)>,
}

impl LaneMonitor {
    /// Start a new camera frame.
    pub fn begin(&mut self) {
        self.paint.clear_points();
        self.edge.clear_points();
    }

    /// Floor point of a painted line (robot base frame).
    pub fn push_paint(&mut self, p: &LaneMonitorP, x: f32, y: f32) {
        self.paint.push(&p.paint, x, y);
    }

    /// Walkway-edge point (robot base frame).
    pub fn push_edge(&mut self, p: &LaneMonitorP, x: f32, y: f32) {
        self.edge.push(&p.edge, x, y);
    }

    /// Tracked lines after [`LaneMonitor::update`] (robot frame): paint left, paint right, edge
    /// left, edge right (edges before the under-the-robot check).
    pub fn lines(&self) -> [Option<crate::types::Line>; 4] {
        [self.paint.left(), self.paint.right(), self.edge.left(), self.edge.right()]
    }

    /// After a turn onto another walkway.
    pub fn reset(&mut self) {
        self.paint.reset();
        self.edge.reset();
    }

    /// Fit this frame's points (odometry pose of the frame) and judge the lane.
    pub fn update(&mut self, p: &LaneMonitorP, pose: Pose2) -> LaneStatus {
        self.edge.update(&p.edge, pose);
        // a walkway edge under the robot's own body is not one (the robot cannot stand on it): an
        // object straight ahead, whose base the floor projection stretches into a line along the
        // walkway (Gazebo: a person in front of the stopped robot)
        let under = |l: &crate::types::Line| l.y(p.x_eval).abs() < p.half_width;
        let (el, er) = (self.edge.left().filter(|l| !under(l)), self.edge.right().filter(|l| !under(l)));
        self.paint.update(&p.paint, pose);
        // the walkway edge lies outside the painted lines: an "edge" between the robot and paint on
        // the same side is the base of an object (Gazebo hlanes_1: a person in the pedestrian lane
        // made a 0.9 m lane)
        let x = p.x_eval;
        let el = el.filter(|e| self.paint.left().map_or(true, |l| e.y(x) >= l.y(x)));
        let er = er.filter(|e| self.paint.right().map_or(true, |r| e.y(x) <= r.y(x)));
        // an edge far beyond the learnt lane (the paint on that side missed) neither teaches the
        // half width nor bounds the lane (see `wide_tol`)
        let (el, er) = self.drop_far_edge(p, el, er);
        self.paint.learn_half(&p.paint, el, er, p.c_min, p.x_eval.max(0.5), pose);
        let mut st = LaneStatus {
            state: LaneCheck::NoLane,
            raw: LaneCheck::NoLane,
            offset: f32::NAN,
            width: f32::NAN,
            margin_l: f32::NAN,
            margin_r: f32::NAN,
            heading: f32::NAN,
            left: Boundary::None,
            right: Boundary::None,
            paint_seen: self.paint.line().is_some(),
            shift: f32::NAN,
        };
        if let Some(r) = self.paint.reference(&p.paint, el, er, 1.0, p.c_min, x, false, pose) {
            let ((bl, le), (br, re)) = self.paint.bounds_kind(el, er, p.c_min);
            let h = 0.5 * r.width;
            st.offset = -r.y;
            st.width = r.width;
            st.margin_l = r.y + h - p.half_width;
            st.margin_r = h - r.y - p.half_width;
            let kind = |b: Option<crate::types::Line>, e: bool, side: usize| match (b, e) {
                (None, _) => Boundary::None,
                (Some(_), true) => Boundary::Edge,
                (Some(_), false) => match self.paint.style(side) {
                    crate::centre_line::LineStyle::Solid => Boundary::Solid,
                    crate::centre_line::LineStyle::Dashed => Boundary::Dashed,
                    crate::centre_line::LineStyle::Unknown => Boundary::Paint,
                },
            };
            st.left = kind(bl, le, 0);
            st.right = kind(br, re, 1);
            // held from the edge (no paint now): the held side is an edge
            if !st.paint_seen {
                if st.left == Boundary::None && el.is_some() {
                    st.left = Boundary::Edge;
                }
                if st.right == Boundary::None && er.is_some() {
                    st.right = Boundary::Edge;
                }
            }
            let slope = match (bl, br) {
                (Some(l), Some(r)) => 0.5 * (l.b + r.b),
                (Some(l), None) => l.b,
                (None, Some(r)) => r.b,
                (None, None) => 0.0,
            };
            st.heading = -slope.atan();
            let m = st.margin_l.min(st.margin_r);
            // evidence of the wrong lane: paint on a side where the walkway edge should be (an edge
            // where paint should be is only paint out of view, e.g. in a bend)
            let wrong = |want: Boundary, got: Boundary| want.contradicts(got);
            let seen_near = |b: Option<crate::types::Line>, edge: bool| {
                b.is_some_and(|l| {
                    let c = if edge { &self.edge } else { &self.paint };
                    let tol = if edge { p.edge.tol } else { p.paint.tol };
                    c.support(&l, tol, p.near_x) >= p.near_min
                })
            };
            let crossed_ok = (st.margin_l >= 0.0 || seen_near(bl, le)) && (st.margin_r >= 0.0 || seen_near(br, re));
            let (wl, wr) = (wrong(p.expect_left, st.left), wrong(p.expect_right, st.right));
            st.shift = r.y + if wl { r.width } else if wr { -r.width } else { 0.0 };
            st.raw = if m < 0.0 && crossed_ok {
                LaneCheck::OutOfLane
            } else if m < 0.0 {
                LaneCheck::NearBoundary
            } else if wl || wr {
                LaneCheck::WrongLane
            } else if m < p.warn_margin {
                LaneCheck::NearBoundary
            } else {
                LaneCheck::InLane
            };
        }
        st.state = self.debounce(p, st.raw);
        st
    }

    fn drop_far_edge(&self, p: &LaneMonitorP, el: Option<crate::types::Line>, er: Option<crate::types::Line>) -> (Option<crate::types::Line>, Option<crate::types::Line>) {
        let (Some(hl), x) = (self.paint.half(), p.x_eval) else { return (el, er) };
        let ((bl, le), (br, re)) = self.paint.bounds_kind(el, er, p.c_min);
        match (bl, le, br, re) {
            (Some(l), false, Some(r), true) if l.y(x) - r.y(x) > 2.0 * hl + p.wide_tol => (el, None),
            (Some(l), true, Some(r), false) if l.y(x) - r.y(x) > 2.0 * hl + p.wide_tol => (None, er),
            _ => (el, er),
        }
    }

    fn debounce(&mut self, p: &LaneMonitorP, raw: LaneCheck) -> LaneCheck {
        if self.shown == Some(raw) {
            self.cand = None;
            return raw;
        }
        let n = match self.cand {
            Some((c, n)) if c == raw => n + 1,
            _ => 1,
        };
        let need = if matches!(raw, LaneCheck::OutOfLane | LaneCheck::WrongLane) { p.confirm_alarm.max(p.confirm) } else { p.confirm };
        if n >= need.max(1) || self.shown.is_none() {
            self.shown = Some(raw);
            self.cand = None;
        } else {
            self.cand = Some((raw, n));
        }
        self.shown.unwrap_or(raw)
    }
}

/// Steering back into the lane (user, 2026-12-08: on `out_of_lane` the robot returns to its
/// lane). The LiDAR keeps driving; the camera only shifts its reference sideways
/// ([`crate::pipeline::Hdm::set_lane_bias`]). On an alarm (and `near_boundary` with `on_near`)
/// the shift is set so the reference lies on the centre of the robot's own lane:
/// `target = status.shift - ref0`, with `ref0` the unshifted LiDAR reference at the base, both in
/// the robot frame — a direct measurement, so nothing winds up while the robot is still moving
/// over. Smoothed with `gain` per camera frame. While the robot is in its lane the shift is kept
/// (the LiDAR reference has a steady error, e.g. a wrong `alpha`); with no lane seen it is kept for
/// `hold_dist` metres, then faded out over `fade_dist`. Only a lane from paint seen now counts
/// (after a corner the monitor's lane is held from the old edges), and nothing is changed for
/// `settle_dist` metres after a turn or an overtake ([`LaneCorrector::pause`]; Gazebo corr_online:
/// a stale lane after a corner pushed the reference 1.4 m the wrong way).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LaneCorrectionP {
    pub enabled: bool,
    pub on_near: bool,
    pub gain: f32,
    pub max_bias: f32,
    pub hold_dist: f32,
    pub fade_dist: f32,
    pub settle_dist: f32,
}

impl Default for LaneCorrectionP {
    fn default() -> Self {
        Self { enabled: false, on_near: true, gain: 0.3, max_bias: 3.0, hold_dist: 10.0, fade_dist: 10.0, settle_dist: 3.0 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LaneCorrector {
    pub bias: f32,
    /// Metres travelled without a lane seen.
    blind: f32,
    /// Metres still to travel before the camera may change the bias again.
    settle: f32,
}

impl LaneCorrector {
    /// One camera status. `ref0`: [`crate::pipeline::Hdm::ref_raw0`]. Returns the new bias.
    pub fn status(&mut self, p: &LaneCorrectionP, state: Option<LaneCheck>, paint_seen: bool, shift: f32, ref0: f32) -> f32 {
        if !p.enabled {
            self.bias = 0.0;
            return 0.0;
        }
        let act = match state {
            Some(LaneCheck::OutOfLane | LaneCheck::WrongLane) => true,
            Some(LaneCheck::NearBoundary) => p.on_near,
            _ => false,
        };
        if matches!(state, Some(LaneCheck::InLane | LaneCheck::NearBoundary | LaneCheck::OutOfLane | LaneCheck::WrongLane)) && shift.is_finite() {
            self.blind = 0.0;
        }
        if act && paint_seen && self.settle <= 0.0 && shift.is_finite() && ref0.is_finite() {
            let target = (shift - ref0).clamp(-p.max_bias, p.max_bias);
            self.bias += p.gain.clamp(0.0, 1.0) * (target - self.bias);
        }
        self.bias
    }

    /// Distance travelled since the last call (m); fades the bias when no lane has been seen.
    pub fn travel(&mut self, p: &LaneCorrectionP, d: f32) -> f32 {
        self.blind += d.max(0.0);
        self.settle -= d.max(0.0);
        if self.blind > p.hold_dist && self.bias != 0.0 {
            let k = (d.max(0.0) / p.fade_dist.max(0.1)).min(1.0);
            let step = k * p.max_bias;
            self.bias = if self.bias > 0.0 { (self.bias - step).max(0.0) } else { (self.bias + step).min(0.0) };
        }
        self.bias
    }

    /// After a turn onto another walkway.
    pub fn reset(&mut self, p: &LaneCorrectionP) {
        *self = Self::default();
        self.pause(p);
    }

    /// Keep the bias as it is for the next `settle_dist` metres (call while overtaking).
    pub fn pause(&mut self, p: &LaneCorrectionP) {
        self.settle = p.settle_dist;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(m: &mut LaneMonitor, p: &LaneMonitorP, y: f32, paint: bool) {
        for k in 0..60 {
            let x = 1.0 + 4.0 * k as f32 / 60.0;
            if paint {
                m.push_paint(p, x, y);
            } else {
                m.push_edge(p, x, y);
            }
        }
    }

    /// Gazebo-like walkway: edge 2.5 m left of the yellow centre line; robot `off` m left of the line.
    fn frame(m: &mut LaneMonitor, p: &LaneMonitorP, off: f32) -> LaneStatus {
        m.begin();
        line(m, p, -off, true);
        line(m, p, 2.5 - off, false);
        line(m, p, -2.5 - off, false);
        m.update(p, Pose2::default())
    }

    #[test]
    fn in_lane_near_out_and_wrong_lane() {
        let p = LaneMonitorP { expect_left: Boundary::Edge, expect_right: Boundary::Paint, confirm: 1, confirm_alarm: 1, ..Default::default() };
        let mut m = LaneMonitor::default();
        // centre of the kept lane: 1.25 m left of the line
        let s = frame(&mut m, &p, 1.25);
        assert_eq!(s.state, LaneCheck::InLane, "{s:?}");
        assert!(s.offset.abs() < 0.03 && (s.width - 2.5).abs() < 0.05, "{s:?}");
        assert!(s.left == Boundary::Edge && s.right.is_paint(), "{s:?}");
        // 0.4 m from the line: right margin 0.1 -> near the boundary
        let mut m = LaneMonitor::default();
        let s = frame(&mut m, &p, 0.4);
        assert_eq!(s.state, LaneCheck::NearBoundary, "{s:?}");
        assert!((s.margin_r - 0.1).abs() < 0.03, "{s:?}");
        // robot 0.1 m left of the line: its body (0.3 m half width) crosses the line
        let mut m = LaneMonitor::default();
        let s = frame(&mut m, &p, 0.1);
        assert_eq!(s.state, LaneCheck::OutOfLane, "{s:?}");
        // in the oncoming lane (1.25 m right of the line): line left, edge right
        let mut m = LaneMonitor::default();
        let s = frame(&mut m, &p, -1.25);
        assert_eq!(s.state, LaneCheck::WrongLane, "{s:?}");
        assert!(s.left.is_paint() && s.right == Boundary::Edge, "{s:?}");
    }

    #[test]
    fn crossing_the_line_and_back() {
        // the robot drifts into the oncoming lane and returns: the line changes side with it
        let p = LaneMonitorP { expect_left: Boundary::Edge, expect_right: Boundary::Paint, confirm: 1, confirm_alarm: 1, ..Default::default() };
        let mut m = LaneMonitor::default();
        let mut last = None;
        for k in 0..=40 {
            // offset left of the line: 1.25 -> -1.25 -> 1.25 m in 0.125 m steps
            let off = 1.25 - 0.125 * (if k <= 20 { k } else { 40 - k }) as f32;
            last = Some(frame(&mut m, &p, off));
            if k == 20 {
                assert_eq!(last.unwrap().state, LaneCheck::WrongLane, "{last:?}");
            }
        }
        // (the pose stays fixed here while the line moves, so the smoothed line lags: settle)
        for _ in 0..6 {
            last = Some(frame(&mut m, &p, 1.25));
        }
        let s = last.unwrap();
        assert_eq!(s.state, LaneCheck::InLane, "{s:?}");
        assert!(s.offset.abs() < 0.05, "{s:?}");
    }

    #[test]
    fn edge_under_the_robot_is_an_object() {
        let p = LaneMonitorP { expect_left: Boundary::Edge, expect_right: Boundary::Paint, confirm: 1, confirm_alarm: 1, ..Default::default() };
        let mut m = LaneMonitor::default();
        m.begin();
        line(&mut m, &p, -1.25, true);
        line(&mut m, &p, 1.25, false);
        line(&mut m, &p, -0.15, false); // the base of something straight ahead
        let s = m.update(&p, Pose2::default());
        assert_eq!(s.state, LaneCheck::InLane, "{s:?}");
        assert!(s.offset.abs() < 0.03, "{s:?}");
    }

    #[test]
    fn far_paint_alone_is_no_proof_of_crossing() {
        // a line seen only 2.4-3.9 m ahead whose extension passes under the robot: near_boundary, not out
        let p = LaneMonitorP { confirm: 1, confirm_alarm: 1, ..Default::default() };
        let mut m = LaneMonitor::default();
        m.begin();
        for k in 0..40 {
            let x = 2.4 + 1.5 * k as f32 / 40.0;
            m.push_paint(&p, x, -0.1 + 0.05 * x);
        }
        line(&mut m, &p, 2.0, false);
        let s = m.update(&p, Pose2::default());
        assert!(s.margin_r < 0.0 || s.margin_l < 0.0, "{s:?}");
        assert_eq!(s.state, LaneCheck::NearBoundary, "{s:?}");
        // the same line seen from 1 m ahead: out of the lane
        let mut m = LaneMonitor::default();
        m.begin();
        for k in 0..40 {
            let x = 1.0 + 4.0 * k as f32 / 40.0;
            m.push_paint(&p, x, -0.1 + 0.05 * x);
        }
        line(&mut m, &p, 2.0, false);
        assert_eq!(m.update(&p, Pose2::default()).state, LaneCheck::OutOfLane);
    }

    #[test]
    fn no_paint_is_no_lane_and_state_is_debounced() {
        let p = LaneMonitorP { confirm: 3, edge: CentreLineP { edge_hold: 0.0, ..LaneMonitorP::default().edge }, paint: CentreLineP { edge_hold: 0.0, ..CentreLineP::default() }, ..Default::default() };
        let mut m = LaneMonitor::default();
        m.begin();
        line(&mut m, &p, 2.0, false);
        line(&mut m, &p, -3.0, false);
        assert_eq!(m.update(&p, Pose2::default()).state, LaneCheck::NoLane);
        // in lane from now on: shown only after 3 frames
        let states: Vec<_> = (0..4).map(|_| frame(&mut m, &p, 1.25).state).collect();
        assert_eq!(states, [LaneCheck::NoLane, LaneCheck::NoLane, LaneCheck::InLane, LaneCheck::InLane]);
        // an alarm needs confirm_alarm (6) frames
        let st: Vec<_> = (0..15).map(|_| frame(&mut m, &p, 0.1)).collect();
        let i = st.iter().position(|s| s.raw == LaneCheck::OutOfLane).expect("raw alarm");
        assert!(st[i..].iter().all(|s| s.raw == LaneCheck::OutOfLane));
        assert_eq!(st[i + 4].state, LaneCheck::InLane);
        assert_eq!(st[i + 5].state, LaneCheck::OutOfLane);
    }

    #[test]
    fn corrector_moves_the_reference_to_the_lane_centre_and_holds() {
        let p = LaneCorrectionP { enabled: true, gain: 0.5, ..Default::default() };
        let mut c = LaneCorrector::default();
        // LiDAR reference on the yellow line: lane centre 1.1 m left of the robot, reference at 0
        for _ in 0..20 {
            c.status(&p, Some(LaneCheck::OutOfLane), true, 1.1, 0.0);
        }
        assert!((c.bias - 1.1).abs() < 1e-3, "{c:?}");
        // the robot is back: the lane centre is at the robot, the unshifted reference 1.1 m right
        let b = c.status(&p, Some(LaneCheck::InLane), true, 0.0, -1.1);
        assert!((b - 1.1).abs() < 1e-3, "in lane holds: {b}");
        // no lane: held for hold_dist, then faded
        c.status(&p, Some(LaneCheck::NoLane), false, f32::NAN, -1.1);
        assert!((c.travel(&p, 9.0) - 1.1).abs() < 1e-3);
        c.travel(&p, 2.0);
        assert!(c.bias < 1.1 && c.bias > 0.0, "{c:?}");
        c.travel(&p, 20.0);
        assert_eq!(c.bias, 0.0);
        // disabled: no shift
        let off = LaneCorrectionP::default();
        assert_eq!(c.status(&off, Some(LaneCheck::OutOfLane), true, 1.0, 0.0), 0.0);
        // held lane (no paint now) or just after a turn: no change
        let mut c = LaneCorrector::default();
        assert_eq!(c.status(&p, Some(LaneCheck::OutOfLane), false, 1.0, 0.0), 0.0);
        c.reset(&p);
        assert_eq!(c.status(&p, Some(LaneCheck::OutOfLane), true, 1.0, 0.0), 0.0);
        c.travel(&p, 3.5);
        assert!(c.status(&p, Some(LaneCheck::OutOfLane), true, 1.0, 0.0) > 0.0);
    }

    #[test]
    fn wrong_lane_shift_is_one_lane_over() {
        // robot in the oncoming lane: paint on its left where the edge should be
        let p = LaneMonitorP { expect_left: Boundary::Edge, expect_right: Boundary::Paint, confirm: 1, confirm_alarm: 1, ..Default::default() };
        let mut m = LaneMonitor::default();
        let mut s = frame(&mut m, &p, 1.25);
        for k in 0..=20 {
            s = frame(&mut m, &p, 1.25 - 2.5 * k as f32 / 20.0);
        }
        assert_eq!(s.state, LaneCheck::WrongLane, "{s:?}");
        // one lane left of the current lane centre (the tracked line lags the last step a bit)
        assert!((s.shift - (s.width - s.offset)).abs() < 1e-3 && (s.shift - 2.5).abs() < 0.2, "{s:?}");
    }

    /// One scan of a hospital walkway seen from `off` m left of the going lane's centre (lane 2 m):
    /// solid line at +1, dashed at -1 (1 m dashes, 1 m gaps), edges at +3 and -3.
    fn hospital(m: &mut LaneMonitor, p: &LaneMonitorP, off: f32) -> LaneStatus {
        m.begin();
        for k in 0..60 {
            let x = 0.9 + 3.0 * k as f32 / 60.0;
            m.push_paint(p, x, 1.0 - off);
            if (x - 0.9) % 2.0 < 1.0 {
                m.push_paint(p, x, -1.0 - off);
            }
            m.push_edge(p, x, 3.0 - off);
            m.push_edge(p, x, -3.0 - off);
        }
        m.update(p, Pose2::default())
    }

    #[test]
    fn solid_and_dashed_tell_the_lane() {
        let p = LaneMonitorP { expect_left: Boundary::Solid, expect_right: Boundary::Dashed, confirm: 1, confirm_alarm: 1, ..Default::default() };
        // going lane
        let mut m = LaneMonitor::default();
        let s = (0..15).map(|_| hospital(&mut m, &p, 0.0)).last().unwrap();
        assert_eq!((s.left, s.right, s.state), (Boundary::Solid, Boundary::Dashed, LaneCheck::InLane), "{s:?}");
        // return lane (2 m right of it): dashed on the left -> wrong lane, go one lane left
        let mut m = LaneMonitor::default();
        let s = (0..15).map(|_| hospital(&mut m, &p, -2.0)).last().unwrap();
        assert_eq!((s.left, s.state), (Boundary::Dashed, LaneCheck::WrongLane), "{s:?}");
        assert!((s.shift - 2.0).abs() < 0.1, "{s:?}");
        // pedestrian lane (2 m left): solid on the right -> wrong lane, go one lane right
        let mut m = LaneMonitor::default();
        let s = (0..15).map(|_| hospital(&mut m, &p, 2.0)).last().unwrap();
        assert_eq!((s.right, s.state), (Boundary::Solid, LaneCheck::WrongLane), "{s:?}");
        assert!((s.shift + 2.0).abs() < 0.1, "{s:?}");
    }

    #[test]
    fn far_edge_is_no_lane_boundary_when_the_dashes_are_lost() {
        // going lane learnt (solid +1, dashed -1); then the dashes go out of view and stay away
        // longer than the paint track holds: the right boundary would be the far edge at -3
        let p = LaneMonitorP { expect_left: Boundary::Solid, expect_right: Boundary::Dashed, confirm: 1, confirm_alarm: 1, ..Default::default() };
        let mut m = LaneMonitor::default();
        for _ in 0..15 {
            hospital(&mut m, &p, 0.0);
        }
        let mut s = None;
        for _ in 0..30 {
            m.begin();
            for k in 0..60 {
                let x = 0.9 + 3.0 * k as f32 / 60.0;
                m.push_paint(&p, x, 1.0 - 0.6);
                m.push_edge(&p, x, 3.0 - 0.6);
                m.push_edge(&p, x, -3.0 - 0.6);
            }
            s = Some(m.update(&p, Pose2::default()));
        }
        let s = s.unwrap();
        // robot 0.6 m left of the lane centre: lane 2 m, centre 0.6 m right, not 1.6 m
        assert!((s.width - 2.0).abs() < 0.1 && (s.shift + 0.6).abs() < 0.1, "{s:?}");
        assert!(s.left.is_paint() && s.right == Boundary::None && s.state == LaneCheck::NearBoundary, "{s:?}");
    }

    #[test]
    fn an_edge_inside_the_paint_is_an_object() {
        // going lane: solid line 1 m left, dashes 1 m right; an object's base 0.6 m left of the
        // robot reads as a walkway edge
        let p = LaneMonitorP { confirm: 1, confirm_alarm: 1, ..Default::default() };
        let mut m = LaneMonitor::default();
        let mut s = None;
        for _ in 0..5 {
            m.begin();
            for k in 0..60 {
                let x = 0.9 + 3.0 * k as f32 / 60.0;
                m.push_paint(&p, x, 1.0);
                m.push_paint(&p, x, -1.0);
                m.push_edge(&p, x, 0.6);
                m.push_edge(&p, x, -3.0);
            }
            s = Some(m.update(&p, Pose2::default()));
        }
        let s = s.unwrap();
        assert!((s.width - 2.0).abs() < 0.05 && s.left.is_paint(), "{s:?}");
    }
}
