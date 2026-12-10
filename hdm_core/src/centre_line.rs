//! Painted lane lines (yellow lines on the walkway, from the camera) and the robot's own lane.
//!
//! A walkway may carry several painted lanes (e.g. two lanes split by a yellow centre line plus a
//! pedestrian lane beside them). The robot only needs its own lane: the space between the nearest
//! boundary on its left and the nearest on its right, where a boundary is a painted line or the
//! walkway edge, whichever is nearer.
//!
//! The camera node marks the floor points of the paint; here straight lines are fitted through them
//! (RANSAC, up to [`MAX_LINES`] per scan, so dashes and specks do not matter; curves and short
//! symbols fail and are ignored). The nearest line left of the robot and the nearest right of it are
//! tracked (each kept for a few scans when the paint is faded or hidden; while tracked, a fit only
//! replaces it within `gate`, so another marking cannot take its place). The lane rule then uses:
//!
//! * a boundary on both sides: their midpoint (no camera-height scale error, since both lateral
//!   distances scale alike), and that half width is remembered;
//! * one side only: that boundary ∓ the remembered half width (default `default_half`);
//! * no painted line at all: the usual edge rule ([`crate::reference::lane_ref`]), unchanged.
//!
//! Passing (overtaking) uses the neighbouring lane: one lane width towards the side opposite the
//! configured kept side.

use crate::prelude::*;
use crate::reference::RefOut;
use crate::types::{Line, Pose2};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CentreLineP {
    pub enabled: bool,
    /// Half width of the robot's lane before it has been seen bounded on both sides.
    pub default_half: f32,
    /// Largest half width learnt (a wider "lane" is a missed line).
    pub max_half: f32,
    /// RANSAC: inlier distance, minimum inliers, minimum length along the walkway.
    pub tol: f32,
    pub min_inliers: usize,
    pub min_span: f32,
    /// Largest |slope| accepted (the line runs along the walkway).
    pub max_slope: f32,
    /// Forget a line after this many scans without it.
    pub max_age: u32,
    /// While a line is tracked, only a fit within this lateral distance of it (at the robot)
    /// replaces it; it is let go after `max_age` scans without one.
    pub gate: f32,
    /// Only paint points in this window (robot frame) are used.
    pub max_x: f32,
    pub max_y: f32,
    /// Further lines of a scan must run parallel to the strongest (|slope difference| at most
    /// `max_skew`) and lie at least `min_sep` from it (lane lines are a lane apart; a fit across
    /// sun specks or a second edge of the same marking is neither).
    pub max_skew: f32,
    pub min_sep: f32,
    /// After the lane was bounded by a walkway edge on one side and a line on the other, keep
    /// using that edge ∓ the half width for this far (m) when the paint is lost (faded dashes).
    pub edge_hold: f32,
    /// Lane lines run along the walkway: while lines are tracked, a new fit's slope must be within
    /// this of their mean slope (0 = no check). A line through a painted arrow in the lane and a
    /// far dash runs across the walkway (hospital clip IMG_0606: lane < 1 m wide in 5% of frames).
    /// The walkway edges are no reference on real images (17% of true lines > 0.25 off them).
    pub max_dir_skew: f32,
    /// A fitted line must contain one unbroken run of inliers (gaps along x below 0.25 m) at least
    /// this long (m; 0 = no check): a dash or a solid line does, two separate blobs (a worn patch
    /// and an arrow) joined by a fit do not.
    pub min_run: f32,
}

impl Default for CentreLineP {
    fn default() -> Self {
        Self { enabled: true, default_half: 0.8, max_half: 2.0, tol: 0.10, min_inliers: 15, min_span: 1.0, max_slope: 1.2, max_age: 5, gate: 0.4, max_x: 8.0, max_y: 4.0, max_skew: 0.15, min_sep: 1.0, edge_hold: 15.0, max_dir_skew: 0.15, min_run: 0.0 }
    }
}

/// Largest number of paint points kept per scan (a fixed bound for the microcontroller build).
pub const MAX_PAINT: usize = 4096;
/// Lines fitted per scan.
pub const MAX_LINES: usize = 3;

/// A tracked line: the line, the pose it is expressed at, scans since it was last seen.
type Tracked = Option<(Line, Pose2, u32)>;

#[derive(Default)]
pub struct CentreLine {
    pts: Vec<(f32, f32)>,
    /// Nearest painted line left of the robot (0) and right of it (1).
    side: [Tracked; 2],
    /// Remembered half width of the robot's lane.
    half: Option<f32>,
    /// Side (0 left, 1 right) whose walkway edge last bounded the lane, and where that was.
    edge_mem: Option<(usize, Pose2)>,
    inl: Vec<bool>,
    used: Vec<bool>,
    /// Direction (slope, robot frame) the tracked lines give for this scan's fits.
    dir: Option<f32>,
    /// Solid (+) / dashed (-) vote of each tracked line, see [`CentreLine::style`].
    style: [f32; 2],
}

/// Painted line style.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LineStyle {
    #[default]
    Unknown,
    Solid,
    Dashed,
}

// Solid / dashed from one scan: the line's points from STYLE_X0 ahead, in STYLE_BIN cells along x.
// A gap of STYLE_GAP between painted cells = dashed; one run of STYLE_SOLID_LEN filled to
// STYLE_FILL = solid; else no vote. Votes are averaged (STYLE_EMA) per tracked line and decided
// past STYLE_ON. Hospital clips (CNN, 5 fps, 0.8-4 m): the solid yellow line votes solid in 74% of
// its frames and dashed in 2%; the dashed centre line dashed in 56-59%, solid in 1-3%.
const STYLE_X0: f32 = 0.8;
const STYLE_BIN: f32 = 0.2;
const STYLE_GAP: f32 = 0.6;
const STYLE_SOLID_LEN: f32 = 2.0;
const STYLE_FILL: f32 = 0.75;
const STYLE_EMA: f32 = 0.15;
const STYLE_ON: f32 = 0.3;
const STYLE_CELLS: usize = 64;

impl CentreLine {
    pub fn clear_points(&mut self) {
        self.pts.clear();
    }

    /// Paint floor point in the robot base frame.
    #[inline]
    pub fn push(&mut self, p: &CentreLineP, x: f32, y: f32) {
        if p.enabled && x > 0.0 && x < p.max_x && y.abs() < p.max_y && self.pts.len() < MAX_PAINT {
            self.pts.push((x, y));
        }
    }

    pub fn points(&self) -> usize {
        self.pts.len()
    }

    /// This scan's points within `tol` of `l` and nearer than `x_max` ahead.
    pub fn support(&self, l: &Line, tol: f32, x_max: f32) -> usize {
        self.pts.iter().filter(|&&(x, y)| x < x_max && (y - l.y(x)).abs() < tol).count()
    }

    /// After a turn: a new walkway.
    pub fn reset(&mut self) {
        self.side = [None, None];
        self.style = [0.0; 2];
        self.half = None;
        self.edge_mem = None;
    }

    /// Fit this scan's paint and age / blend the tracked lines (all in the frame of `pose`).
    pub fn update(&mut self, p: &CentreLineP, pose: Pose2) {
        // direction of the lines tracked so far (in this scan's frame): new fits must run along it
        let (mut sb, mut nb) = (0.0f32, 0.0f32);
        for (l, at, age) in self.side.iter().flatten() {
            if *age <= p.max_age {
                sb += l.transform(at, &pose).b;
                nb += 1.0;
            }
        }
        self.dir = if nb > 0.0 && p.max_dir_skew > 0.0 { Some(sb / nb) } else { None };
        let mut fits = [None; MAX_LINES];
        if p.enabled {
            self.fit_all(p, &mut fits);
        }
        let mut taken = [false; MAX_LINES];
        let mut seen = [false; 2];
        for s in 0..2 {
            let prev = self.side[s].map(|(l, at, age)| (l.transform(&at, &pose), age)).filter(|(_, age)| *age <= p.max_age);
            // the side a fit is on: where it passes the robot (x = 0)
            let on_side = |l: &Line| if s == 0 { l.a > 0.0 } else { l.a <= 0.0 };
            let pick = match prev {
                // tracked: the fit closest to it, within the gate
                Some((pl, _)) => (0..MAX_LINES)
                    .filter(|&k| !taken[k])
                    .filter_map(|k| fits[k].map(|l: Line| (k, l, (l.a - pl.a).abs())))
                    .filter(|&(_, _, d)| d < p.gate)
                    .min_by(|a, b| a.2.total_cmp(&b.2)),
                // not tracked: the nearest fit on this side
                None => (0..MAX_LINES)
                    .filter(|&k| !taken[k])
                    .filter_map(|k| fits[k].filter(|l| on_side(l)).map(|l| (k, l, l.a.abs())))
                    .min_by(|a, b| a.2.total_cmp(&b.2)),
            };
            self.side[s] = match (pick, prev) {
                (Some((k, c, _)), Some((pl, _))) => {
                    taken[k] = true;
                    seen[s] = true;
                    Some((Line { a: 0.5 * (pl.a + c.a), b: 0.5 * (pl.b + c.b) }, pose, 0))
                }
                (Some((k, c, _)), None) => {
                    taken[k] = true;
                    seen[s] = true;
                    self.style[s] = 0.0;
                    Some((c, pose, 0))
                }
                (None, Some((pl, age))) if age + 1 <= p.max_age => Some((pl, pose, age + 1)),
                (None, _) => {
                    self.style[s] = 0.0;
                    None
                }
            };
        }
        // one physical line tracked as both sides (the robot crossed it): keep the fresher one
        if let (Some((l0, _, a0)), Some((l1, _, a1))) = (self.side[0], self.side[1]) {
            if (l0.a - l1.a).abs() < p.gate {
                let drop = if a0 <= a1 { 1 } else { 0 };
                self.side[drop] = None;
                self.style[drop] = 0.0;
            }
        }
        // the robot crossed a tracked line: it is now on the other side (left = a > 0). Of two
        // lines on one side the nearer is kept.
        let mut lines = [self.side[0].take(), self.side[1].take()];
        let (old_style, old_seen) = (self.style, seen);
        self.style = [0.0; 2];
        seen = [false; 2];
        for (i, t) in lines.iter_mut().enumerate() {
            if let Some(tr) = t.take() {
                let s = if tr.0.a > 0.0 { 0 } else { 1 };
                let nearer = self.side[s].map_or(true, |o| tr.0.a.abs() < o.0.a.abs());
                if nearer {
                    self.side[s] = Some(tr);
                    self.style[s] = old_style[i];
                    seen[s] = old_seen[i];
                }
            }
        }
        // solid / dashed vote of the lines seen this scan
        for s in 0..2 {
            if let (true, Some((l, _, _))) = (seen[s], self.side[s]) {
                let v = self.style_vote(p, &l);
                self.style[s] += STYLE_EMA * (v - self.style[s]);
            }
        }
    }

    /// One scan's vote on a line: +1 solid, -1 dashed, 0 can't tell.
    fn style_vote(&self, p: &CentreLineP, l: &Line) -> f32 {
        let n = (((p.max_x - STYLE_X0) / STYLE_BIN) as usize).clamp(1, STYLE_CELLS);
        let mut cell = [false; STYLE_CELLS];
        for &(x, y) in &self.pts {
            if x >= STYLE_X0 && (y - l.y(x)).abs() < p.tol {
                let k = ((x - STYLE_X0) / STYLE_BIN) as usize;
                if k < n {
                    cell[k] = true;
                }
            }
        }
        let (mut first, mut last, mut cnt, mut gap, mut prev) = (usize::MAX, 0, 0, 0, None::<usize>);
        for (k, _) in cell[..n].iter().enumerate().filter(|(_, c)| **c) {
            first = first.min(k);
            last = k;
            cnt += 1;
            if let Some(q) = prev {
                gap = gap.max(k - q - 1);
            }
            prev = Some(k);
        }
        if cnt < 3 {
            return 0.0;
        }
        let ext = (last - first + 1) as f32 * STYLE_BIN;
        if gap as f32 * STYLE_BIN >= STYLE_GAP - 1e-3 {
            -1.0
        } else if ext >= STYLE_SOLID_LEN - 1e-3 && cnt as f32 * STYLE_BIN / ext >= STYLE_FILL {
            1.0
        } else {
            0.0
        }
    }

    /// Style of the tracked line on side 0 (left) / 1 (right), voted over the last scans.
    pub fn style(&self, side: usize) -> LineStyle {
        match self.style.get(side).copied().unwrap_or(0.0) {
            v if self.side[side.min(1)].is_some() && v > STYLE_ON => LineStyle::Solid,
            v if self.side[side.min(1)].is_some() && v < -STYLE_ON => LineStyle::Dashed,
            _ => LineStyle::Unknown,
        }
    }

    /// Nearest painted line left of the robot (in the current robot frame, after [`CentreLine::update`]).
    pub fn left(&self) -> Option<Line> {
        self.side[0].map(|(l, _, _)| l)
    }

    pub fn right(&self) -> Option<Line> {
        self.side[1].map(|(l, _, _)| l)
    }

    /// Any painted line tracked (the lane rule then comes from here).
    pub fn line(&self) -> Option<Line> {
        self.left().or(self.right())
    }

    pub fn half(&self) -> Option<f32> {
        self.half
    }

    /// The robot's lane boundaries: the nearer of painted line and walkway edge on each side
    /// (edges ignored if they would leave less than `2 c_min`).
    fn bounds(&self, edge_l: Option<Line>, edge_r: Option<Line>, c_min: f32) -> (Option<Line>, Option<Line>) {
        let ((l, _), (r, _)) = self.bounds_kind(edge_l, edge_r, c_min);
        (l, r)
    }

    /// [`CentreLine::bounds`] with, per side, whether the boundary is a walkway edge.
    pub fn bounds_kind(&self, edge_l: Option<Line>, edge_r: Option<Line>, c_min: f32) -> ((Option<Line>, bool), (Option<Line>, bool)) {
        let (pl, pr) = (self.left(), self.right());
        let (l, r) = self.bounds_raw(edge_l, edge_r, c_min);
        ((l, l.is_some() && l != pl), (r, r.is_some() && r != pr))
    }

    fn bounds_raw(&self, edge_l: Option<Line>, edge_r: Option<Line>, c_min: f32) -> (Option<Line>, Option<Line>) {
        let near = |a: Option<Line>, b: Option<Line>, left: bool| match (a, b) {
            (Some(x), Some(y)) => Some(if (x.a < y.a) == left { x } else { y }),
            (x, y) => x.or(y),
        };
        let (pl, pr) = (self.left(), self.right());
        let el = edge_l.filter(|e| e.a > 0.0);
        let er = edge_r.filter(|e| e.a < 0.0);
        let (l, r) = (near(pl, el, true), near(pr, er, false));
        match (l, r) {
            (Some(l), Some(r)) if l.a - r.a < 2.0 * c_min => (pl, pr),
            b => b,
        }
    }

    /// Reference at `x` from the painted lines, `None` without any. `sign` = +1 kept side left
    /// (pass on the right), −1 the other way; `pass` = the neighbouring lane instead.
    #[allow(clippy::too_many_arguments)]
    pub fn reference(&self, p: &CentreLineP, edge_l: Option<Line>, edge_r: Option<Line>, sign: f32, c_min: f32, x: f32, pass: bool, pose: Pose2) -> Option<RefOut> {
        if self.line().is_none() {
            return self.held(p, edge_l, edge_r, sign, x, pass, pose);
        }
        let half = self.half.unwrap_or(p.default_half);
        let (y, h) = match self.bounds(edge_l, edge_r, c_min) {
            (Some(l), Some(r)) => (0.5 * (l.y(x) + r.y(x)), 0.5 * (l.y(x) - r.y(x))),
            (Some(l), None) => (l.y(x) - half, half),
            (None, Some(r)) => (r.y(x) + half, half),
            (None, None) => return None,
        };
        let y = if pass { y - sign * 2.0 * h } else { y };
        Some(RefOut { y, width: 2.0 * h, narrow: false, valid: true })
    }

    /// No paint: the lane held from the remembered edge side (that edge ∓ the learnt half width),
    /// within `edge_hold` of where it was last seen bounding the lane, and only while that edge is
    /// still within about one lane of the robot.
    #[allow(clippy::too_many_arguments)]
    fn held(&self, p: &CentreLineP, edge_l: Option<Line>, edge_r: Option<Line>, sign: f32, x: f32, pass: bool, pose: Pose2) -> Option<RefOut> {
        let (s, at) = self.edge_mem?;
        let half = self.half?;
        if pose.dist(&at) > p.edge_hold {
            return None;
        }
        let e = if s == 0 { edge_l } else { edge_r }?;
        if e.a.abs() >= 2.0 * half + 0.5 {
            return None;
        }
        let y = e.y(x) + if s == 0 { -half } else { half };
        let y = if pass { y - sign * 2.0 * half } else { y };
        Some(RefOut { y, width: 2.0 * half, narrow: false, valid: true })
    }

    /// The painted lines set the lane this scan (tracked, or held from the remembered edge side).
    pub fn active(&self, p: &CentreLineP, edge_l: Option<Line>, edge_r: Option<Line>, pose: Pose2) -> bool {
        self.line().is_some() || self.held(p, edge_l, edge_r, 1.0, 0.0, false, pose).is_some()
    }

    /// Learn the half width when the lane is bounded on both sides, and which side (if any) is a
    /// walkway edge (once per scan, at `xn`).
    pub fn learn_half(&mut self, p: &CentreLineP, edge_l: Option<Line>, edge_r: Option<Line>, c_min: f32, xn: f32, pose: Pose2) {
        if self.line().is_none() {
            return;
        }
        let ((l, le), (r, re)) = self.bounds_kind(edge_l, edge_r, c_min);
        match (l.is_some(), le, r.is_some(), re) {
            (true, true, true, false) => self.edge_mem = Some((0, pose)),
            (true, false, true, true) => self.edge_mem = Some((1, pose)),
            (true, false, true, false) => self.edge_mem = None,
            _ => {
                if let Some((s, _)) = self.edge_mem {
                    self.edge_mem = Some((s, pose));
                }
            }
        }
        if let (Some(l), Some(r)) = (l, r) {
            let hw = 0.5 * (l.y(xn) - r.y(xn));
            if hw > c_min && hw <= p.max_half {
                self.half = Some(self.half.map_or(hw, |h| 0.9 * h + 0.1 * hw));
            }
        }
    }

    /// Up to [`MAX_LINES`] lines, strongest first (each fit removes its inliers).
    fn fit_all(&mut self, p: &CentreLineP, out: &mut [Option<Line>; MAX_LINES]) {
        self.used.clear();
        self.used.resize(self.pts.len(), false);
        for k in 0..MAX_LINES {
            out[k] = self.fit(p, if k == 0 { None } else { out[0] });
            let Some(l) = out[k] else { break };
            for (k, &(x, y)) in self.pts.iter().enumerate() {
                if (y - l.y(x)).abs() < p.tol {
                    self.used[k] = true;
                }
            }
        }
    }

    /// Strongest line among the unused points; with `first`, only lines parallel to it and at
    /// least `min_sep` away (measured at x = 2 m, inside the paint window).
    fn fit(&mut self, p: &CentreLineP, first: Option<Line>) -> Option<Line> {
        let dir = self.dir;
        let ok = |a: f32, b: f32| {
            dir.map_or(true, |d| (b - d).abs() <= p.max_dir_skew)
                && first.map_or(true, |f| (b - f.b).abs() <= p.max_skew && ((a + 2.0 * b) - f.y(2.0)).abs() >= p.min_sep)
        };
        let idx: Vec<usize> = (0..self.pts.len()).filter(|&k| !self.used[k]).collect();
        let n = idx.len();
        if n < p.min_inliers || n < 2 {
            return None;
        }
        // fixed seed: the same scan always gives the same lines
        let mut s = 0x2545_f491u32;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let pts = &self.pts;
        let mut best: Option<(f32, f32, usize)> = None;
        let mut run_x: Vec<f32> = Vec::new();
        for _ in 0..60 {
            let i = rnd() as usize % n;
            let mut j = rnd() as usize % (n - 1);
            if j >= i {
                j += 1;
            }
            let ((xi, yi), (xj, yj)) = (pts[idx[i]], pts[idx[j]]);
            if (xi - xj).abs() < 0.4 {
                continue;
            }
            let b = (yj - yi) / (xj - xi);
            if b.abs() > p.max_slope {
                continue;
            }
            let a = yi - b * xi;
            if !ok(a, b) {
                continue;
            }
            let (mut cnt, mut lo, mut hi) = (0usize, f32::INFINITY, f32::NEG_INFINITY);
            for &k in &idx {
                let (x, y) = pts[k];
                if (y - (a + b * x)).abs() < p.tol {
                    cnt += 1;
                    lo = lo.min(x);
                    hi = hi.max(x);
                }
            }
            if cnt >= p.min_inliers && hi - lo >= p.min_span && best.map_or(true, |(_, _, c)| cnt > c) {
                if p.min_run > 0.0 {
                    run_x.clear();
                    run_x.extend(idx.iter().map(|&k| pts[k]).filter(|&(x, y)| (y - (a + b * x)).abs() < p.tol).map(|(x, _)| x));
                    run_x.sort_unstable_by(|u, v| u.total_cmp(v));
                    let (mut longest, mut start) = (0.0f32, run_x[0]);
                    for w in run_x.windows(2) {
                        if w[1] - w[0] >= 0.25 {
                            start = w[1];
                        }
                        longest = longest.max(w[1] - start);
                    }
                    if longest < p.min_run {
                        continue;
                    }
                }
                best = Some((a, b, cnt));
            }
        }
        let (a, b, _) = best?;
        // least squares on the inliers
        self.inl.clear();
        self.inl.extend(pts.iter().enumerate().map(|(k, &(x, y))| !self.used[k] && (y - (a + b * x)).abs() < p.tol));
        let (mut sx, mut sy, mut sxx, mut sxy, mut m) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (&(x, y), &k) in pts.iter().zip(&self.inl) {
            if k {
                let (x, y) = (x as f64, y as f64);
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
                m += 1.0;
            }
        }
        let den = m * sxx - sx * sx;
        if den.abs() < 1e-9 {
            return ok(a, b).then_some(Line { a, b });
        }
        let bb = (m * sxy - sx * sy) / den;
        let l = Line { a: ((sy - bb * sx) / m) as f32, b: bb as f32 };
        ok(l.a, l.b).then_some(l)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(c: &mut CentreLine, p: &CentreLineP, y: f32, n: usize) {
        for k in 0..n {
            c.push(p, 1.0 + 4.0 * k as f32 / n as f32, y);
        }
    }

    #[test]
    fn fits_dashed_line_and_uses_the_nearest_boundaries() {
        let p = CentreLineP::default();
        let mut c = CentreLine::default();
        // dashes along y = -0.8 + 0.05 x, plus a few stray specks
        for k in 0..40 {
            let x = 1.0 + 0.15 * k as f32;
            if (k / 5) % 2 == 0 {
                c.push(&p, x, -0.8 + 0.05 * x + 0.01 * ((k % 3) as f32 - 1.0));
            }
        }
        c.push(&p, 3.0, 1.5);
        c.push(&p, 4.0, -2.5);
        c.update(&p, Pose2::default());
        let l = c.right().expect("line right of the robot");
        assert!(c.left().is_none());
        assert!((l.a + 0.8).abs() < 0.03 && (l.b - 0.05).abs() < 0.01, "{l:?}");
        // line only: default half to the left of it
        let r = c.reference(&p, None, None, 1.0, 0.55, 1.5, false, Pose2::default()).unwrap();
        assert!((r.y - (l.y(1.5) + p.default_half)).abs() < 1e-5);
        // left edge 2 m left of the line: midpoint; a right edge beyond the line is not the lane's
        let e = Line { a: l.a + 2.0, b: l.b };
        let far_r = Line { a: l.a - 1.5, b: l.b };
        let r = c.reference(&p, Some(e), Some(far_r), 1.0, 0.55, 1.5, false, Pose2::default()).unwrap();
        assert!((r.y - (l.y(1.5) + 1.0)).abs() < 1e-5 && (r.width - 2.0).abs() < 1e-5);
        // passing: one lane width to the right (kept side left)
        let rp = c.reference(&p, Some(e), Some(far_r), 1.0, 0.55, 1.5, true, Pose2::default()).unwrap();
        assert!((rp.y - (r.y - 2.0)).abs() < 1e-5);
        // forgotten after max_age scans without paint
        for _ in 0..=p.max_age {
            c.clear_points();
            c.update(&p, Pose2::default());
        }
        assert!(c.line().is_none());
    }

    #[test]
    fn no_line_through_an_arrow() {
        // lane lines at +0.75 / -0.75 along the walkway are tracked; then a scan sees a chevron
        // arrow in the lane (x 0.9-1.4) and only a far dash of the right line: a fit can join the
        // arrow to the dash, across the walkway
        let run = |p: &CentreLineP| {
            let mut c = CentreLine::default();
            mark(&mut c, p, 0.75, 40);
            mark(&mut c, p, -0.75, 40);
            c.update(p, Pose2::default());
            c.clear_points();
            for k in 0..40 {
                let t = k as f32 / 40.0;
                c.push(p, 0.9 + 0.5 * t, -0.3 + 0.6 * t);
                c.push(p, 0.9 + 0.5 * t, 0.3 - 0.6 * t);
            }
            for k in 0..20 {
                c.push(p, 3.0 + 0.05 * k as f32, -0.75);
            }
            c.update(p, Pose2::default());
            c
        };
        let p = CentreLineP::default();
        let c = run(&p);
        let (l, r) = (c.left().unwrap(), c.right().unwrap());
        assert!(l.b.abs() < 0.05 && r.b.abs() < 0.05 && (l.a - 0.75).abs() < 0.05 && (r.a + 0.75).abs() < 0.05, "{l:?} {r:?}");
        // with the check off, a line through the arrow replaces a lane line (what the clips showed)
        let c = run(&CentreLineP { max_dir_skew: 0.0, ..p.clone() });
        assert!([c.left(), c.right()].into_iter().flatten().any(|l| l.b.abs() > 0.15), "test does not reproduce the arrow fit");
    }

    #[test]
    fn own_lane_between_two_markings() {
        // three painted lanes: lines at +0.5 and -1.05 m (and another at +2.1 m); robot between
        let p = CentreLineP::default();
        let mut c = CentreLine::default();
        mark(&mut c, &p, 0.5, 60);
        mark(&mut c, &p, -1.05, 40);
        mark(&mut c, &p, 2.1, 80);
        c.update(&p, Pose2::default());
        assert!((c.left().unwrap().a - 0.5).abs() < 0.02 && (c.right().unwrap().a + 1.05).abs() < 0.02);
        let r = c.reference(&p, None, None, 1.0, 0.55, 1.5, false, Pose2::default()).unwrap();
        assert!((r.y + 0.275).abs() < 0.02 && (r.width - 1.55).abs() < 0.03, "{r:?}");
        // a nearer false edge (shadow) that would leave no room is ignored
        let bad = Line { a: -0.1, b: 0.0 };
        let r2 = c.reference(&p, None, Some(bad), 1.0, 0.55, 1.5, false, Pose2::default()).unwrap();
        assert!((r2.y - r.y).abs() < 1e-5);
        c.learn_half(&p, None, None, 0.55, 1.5, Pose2::default());
        assert!((c.half().unwrap() - 0.775).abs() < 0.02);
    }

    #[test]
    fn lane_held_from_the_edge_when_a_faded_line_is_lost() {
        // return lane: curb 0.9 m left, dashed line 0.7 m right
        let p = CentreLineP::default();
        let mut c = CentreLine::default();
        let curb = Line { a: 0.9, b: 0.0 };
        for _ in 0..3 {
            c.clear_points();
            mark(&mut c, &p, -0.7, 60);
            c.update(&p, Pose2::default());
            c.learn_half(&p, Some(curb), None, 0.55, 1.5, Pose2::default());
        }
        // the dashes fade out: forgotten after max_age scans, then the curb holds the lane
        for _ in 0..=p.max_age {
            c.clear_points();
            c.update(&p, Pose2::default());
        }
        assert!(c.line().is_none());
        let at = Pose2::new(5.0, 0.0, 0.0);
        assert!(c.active(&p, Some(curb), None, at));
        let r = c.reference(&p, Some(curb), None, 1.0, 0.55, 1.5, false, at).unwrap();
        assert!((r.y - 0.1).abs() < 0.02, "{r:?}");
        // too far on, or the edge is not the lane's (2.5 m away): back to the edge rule
        assert!(c.reference(&p, Some(curb), None, 1.0, 0.55, 1.5, false, Pose2::new(20.0, 0.0, 0.0)).is_none());
        assert!(c.reference(&p, Some(Line { a: 2.5, b: 0.0 }), None, 1.0, 0.55, 1.5, false, at).is_none());
    }

    #[test]
    fn a_fit_across_specks_is_not_a_second_line() {
        let p = CentreLineP::default();
        let mut c = CentreLine::default();
        mark(&mut c, &p, 0.5, 60);
        // specks along a steep line crossing the real one (sun patches)
        for k in 0..30 {
            let x = 1.0 + 0.1 * k as f32;
            c.push(&p, x, -0.6 + 0.4 * x);
        }
        c.update(&p, Pose2::default());
        assert!((c.left().unwrap().a - 0.5).abs() < 0.02);
        assert!(c.right().is_none(), "{:?}", c.right());
    }

    #[test]
    fn tracked_line_is_not_pulled_to_a_second_marking() {
        let p = CentreLineP::default();
        let mut c = CentreLine::default();
        mark(&mut c, &p, -0.8, 40);
        c.update(&p, Pose2::default());
        // a stronger marking a lane further out (pedestrian-lane line) appears beside the faded tracked one
        for _ in 0..3 {
            c.clear_points();
            mark(&mut c, &p, -0.8, 20);
            mark(&mut c, &p, -2.0, 80);
            c.update(&p, Pose2::default());
            assert!((c.right().unwrap().a + 0.8).abs() < 0.02);
        }
        // the tracked line is gone: forgotten after max_age + 1 scans, the other one taken next scan
        for _ in 0..p.max_age + 2 {
            c.clear_points();
            mark(&mut c, &p, -2.0, 80);
            c.update(&p, Pose2::default());
        }
        assert!((c.right().unwrap().a + 2.0).abs() < 0.02);
    }
}
