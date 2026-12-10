//! Left / right path edges from obstacle points.
//!
//! The area ahead is cut into slices along x. In each slice the nearest point
//! on the left (smallest positive y) and on the right (largest negative y) is
//! the raw edge. A deterministic RANSAC fits a line per side, so short objects
//! standing at the edge (a parked cart, a person) become outliers and do not
//! move the edge. The fitted line is blended with the previous line carried
//! forward by odometry, and held for a short distance when the edge vanishes.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::EdgesP;
use crate::types::{Line, Pose2};

#[derive(Clone, Debug, Default)]
pub struct SideTrack {
    pub line: Option<Line>,
    /// True while the line is a prediction (no measurement this frame).
    pub held: bool,
    /// Raw nearest-point y per slice (None = nothing seen in that slice).
    pub raw: Vec<Option<f32>>,
    /// Previous line carried to this frame by odometry, before the update.
    pub predicted: Option<Line>,
    pub inliers: usize,
    last_good: Option<Pose2>,
}

pub struct EdgeTracker {
    p: EdgesP,
    pub xs: Vec<f32>,
    pub left: SideTrack,
    pub right: SideTrack,
    prev_pose: Option<Pose2>,
    buf: Vec<(f32, f32)>,
}

impl EdgeTracker {
    pub fn new(p: &EdgesP) -> Self {
        let n = ((p.x_to - p.x_from) / p.slice).ceil().max(1.0) as usize;
        let xs = (0..n).map(|i| p.x_from + (i as f32 + 0.5) * p.slice).collect();
        let side = SideTrack { raw: vec![None; n], ..Default::default() };
        Self { p: p.clone(), xs, left: side.clone(), right: side, prev_pose: None, buf: Vec::with_capacity(n) }
    }

    pub fn reset(&mut self) {
        let n = self.xs.len();
        self.left = SideTrack { raw: vec![None; n], ..Default::default() };
        self.right = SideTrack { raw: vec![None; n], ..Default::default() };
        self.prev_pose = None;
    }

    /// Fill the raw per-slice edges from obstacle points (x, y, height).
    pub fn measure(&mut self, obs: &[(f32, f32, f32)]) {
        self.left.raw.fill(None);
        self.right.raw.fill(None);
        let n = self.xs.len();
        for &(x, y, _) in obs {
            if x < self.p.x_from || y.abs() > self.p.lateral_search {
                continue;
            }
            let i = ((x - self.p.x_from) / self.p.slice) as usize;
            if i >= n {
                continue;
            }
            if y > 0.0 {
                let cur = &mut self.left.raw[i];
                if cur.map_or(true, |c| y < c) {
                    *cur = Some(y);
                }
            } else {
                let cur = &mut self.right.raw[i];
                if cur.map_or(true, |c| y > c) {
                    *cur = Some(y);
                }
            }
        }
    }

    /// Fit, blend with the odometry prediction, or hold. Call after `measure`.
    pub fn update(&mut self, pose: Pose2) {
        let prev = self.prev_pose;
        for side in [&mut self.left, &mut self.right] {
            let predicted = match (side.line, prev) {
                (Some(l), Some(pp)) => Some(l.transform(&pp, &pose)),
                (l, _) => l,
            };
            side.predicted = predicted;
            match ransac(&side.raw, &self.xs, &self.p, &mut self.buf) {
                Some((m, n)) => {
                    let blended = match predicted {
                        Some(pl) if !side.held && (m.y(2.0) - pl.y(2.0)).abs() <= self.p.jump_gate => Line {
                            a: pl.a + self.p.ema * (m.a - pl.a),
                            b: pl.b + self.p.ema * (m.b - pl.b),
                        },
                        _ => m,
                    };
                    side.line = Some(blended);
                    side.held = false;
                    side.last_good = Some(pose);
                    side.inliers = n;
                }
                None => {
                    side.inliers = 0;
                    match (predicted, side.last_good) {
                        (Some(pl), Some(lg)) if lg.dist(&pose) <= self.p.hold_distance => {
                            side.line = Some(pl);
                            side.held = true;
                        }
                        _ => {
                            side.line = None;
                            side.held = false;
                        }
                    }
                }
            }
        }
        self.prev_pose = Some(pose);
    }
}

/// Deterministic RANSAC over all slice pairs, then least squares on the inliers.
pub fn ransac(raw: &[Option<f32>], xs: &[f32], p: &EdgesP, buf: &mut Vec<(f32, f32)>) -> Option<(Line, usize)> {
    buf.clear();
    buf.extend(raw.iter().zip(xs).filter_map(|(r, x)| r.map(|y| (*x, y))));
    if buf.len() < p.min_inliers.max(2) {
        return None;
    }
    let mut best: Option<(usize, f32, Line)> = None;
    for i in 0..buf.len() {
        for j in (i + 1)..buf.len() {
            let (x1, y1) = buf[i];
            let (x2, y2) = buf[j];
            if x2 - x1 < p.min_baseline {
                continue;
            }
            let b = (y2 - y1) / (x2 - x1);
            if b.abs() > p.max_slope {
                continue;
            }
            let l = Line { a: y1 - b * x1, b };
            let (mut n, mut sse) = (0usize, 0.0f32);
            for &(x, y) in buf.iter() {
                let r = (y - l.y(x)).abs();
                if r <= p.inlier_tol {
                    n += 1;
                    sse += r;
                }
            }
            if best.map_or(true, |(bn, bs, _)| n > bn || (n == bn && sse < bs)) {
                best = Some((n, sse, l));
            }
        }
    }
    let (n, _, l) = best?;
    if n < p.min_inliers {
        return None;
    }
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut xmin, mut xmax) = (f32::INFINITY, f32::NEG_INFINITY);
    for &(x, y) in buf.iter().filter(|(x, y)| (y - l.y(*x)).abs() <= p.inlier_tol) {
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        xmin = xmin.min(x);
        xmax = xmax.max(x);
    }
    if xmax - xmin < p.min_span {
        return None;
    }
    let nf = n as f32;
    let den = nf * sxx - sx * sx;
    let fit = if den.abs() < 1e-6 {
        l
    } else {
        let b = (nf * sxy - sx * sy) / den;
        Line { a: (sy - b * sx) / nf, b }
    };
    Some((fit, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cart_at_the_edge_is_an_outlier() {
        let p = EdgesP::default();
        let mut t = EdgeTracker::new(&p);
        let mut obs = Vec::new();
        for i in 0..60 {
            let x = 0.5 + i as f32 * 0.1;
            obs.push((x, 1.8, 0.5)); // wall on the left
            obs.push((x, -2.2, 0.1)); // curb on the right
        }
        for i in 0..5 {
            obs.push((3.0 + i as f32 * 0.1, -1.6, 0.6)); // parked cart sticking out 0.6 m
        }
        t.measure(&obs);
        t.update(Pose2::default());
        let r = t.right.line.unwrap();
        assert!((r.y(3.2) + 2.2).abs() < 0.05, "right edge moved to {}", r.y(3.2));
        assert!((t.left.line.unwrap().y(3.0) - 1.8).abs() < 0.05);
    }

    #[test]
    fn edge_is_held_then_dropped() {
        let p = EdgesP { hold_distance: 2.0, ..EdgesP::default() };
        let mut t = EdgeTracker::new(&p);
        let wall: Vec<_> = (0..60).map(|i| (0.5 + i as f32 * 0.1, 1.5, 0.5)).collect();
        t.measure(&wall);
        t.update(Pose2::new(0.0, 0.0, 0.0));
        t.measure(&[]);
        t.update(Pose2::new(1.0, 0.0, 0.0));
        assert!(t.left.held && t.left.line.is_some());
        t.measure(&[]);
        t.update(Pose2::new(3.0, 0.0, 0.0));
        assert!(t.left.line.is_none());
    }
}
