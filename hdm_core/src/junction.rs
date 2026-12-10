//! Openings between buildings and the topological route.
//!
//! An opening is a run of slices on one side where no edge is seen *and* the
//! space behind the edge line is free for `depth_check` metres, bounded by a
//! seen edge before and after it. Doorway niches (not deep) and gaps narrower
//! than `min_width` are ignored. Openings are tracked in the odometry frame
//! and counted once they have been seen in `confirm_frames` scans.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::JunctionP;
use crate::free_space::FreeSpace;
use crate::types::{Line, Pose2, Side};

/// What a route step does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Turn into an opening on `side`.
    Turn,
    /// At `dist` along this leg (or when blocked near it): wait, then turn around in place.
    UTurn,
    /// Stop for good at `dist` along this leg (end of the route).
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteStep {
    pub action: Action,
    pub side: Side,
    /// Take the n-th opening on that side (1-based).
    pub count: u32,
    /// Optional map prior: distance (m) from the start of this leg to the cross
    /// walkway's centre line. With it, only openings near that distance count, and
    /// the robot turns there by odometry if it sees no opening.
    pub dist: Option<f32>,
}

/// Parse `"left@2;right@1"`, with map distances `"left@1:17.1;right@1:30.6"`, and
/// `"uturn:38"` / `"stop:17"` (turn around / stop that far along the leg).
pub fn parse_route(s: &str) -> Result<Vec<RouteStep>, String> {
    s.split([';', ','])
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            let lower = t.to_ascii_lowercase();
            for (kw, action) in [("uturn", Action::UTurn), ("stop", Action::Stop)] {
                if let Some(rest) = lower.strip_prefix(kw) {
                    let d = rest.trim_start_matches(':').trim();
                    let dist = if d.is_empty() { None } else { Some(d.parse::<f32>().map_err(|_| format!("bad distance in route step '{t}'"))?) };
                    return Ok(RouteStep { action, side: Side::Left, count: 1, dist });
                }
            }
            let (side, n) = t.split_once('@').ok_or_else(|| format!("route step '{t}' needs side@count"))?;
            let side = match side.trim().to_ascii_lowercase().as_str() {
                "left" | "l" => Side::Left,
                "right" | "r" => Side::Right,
                other => return Err(format!("unknown side '{other}' in route step '{t}'")),
            };
            let (n, dist) = match n.split_once(':') {
                Some((c, d)) => (c, Some(d.trim().parse::<f32>().map_err(|_| format!("bad distance in route step '{t}'"))?)),
                None => (n, None),
            };
            let count: u32 = n.trim().parse().map_err(|_| format!("bad count in route step '{t}'"))?;
            if count == 0 {
                return Err(format!("count must be ≥ 1 in route step '{t}'"));
            }
            Ok(RouteStep { action: Action::Turn, side, count, dist })
        })
        .collect()
}

/// Candidate opening in the robot frame: (centre x, gap width in the edge, edge y,
/// width of the cross walkway between its own two edges).
pub type Candidate = (f32, f32, f32, f32);

#[allow(clippy::too_many_arguments)]
pub fn detect(
    raw: &[Option<f32>],
    xs: &[f32],
    side_line: Option<Line>,
    _free: &FreeSpace,
    obs: &[(f32, f32, f32)],
    p: &JunctionP,
    side: Side,
    slice: f32,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    let Some(edge) = side_line else { return out };
    let n = raw.len();
    let mut i = 0;
    while i < n {
        if raw[i].is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && raw[i].is_none() {
            i += 1;
        }
        let end = i; // exclusive
        // The edge must be seen before the gap. The far end may lie beyond the view
        // (wide walkway, rounded corner): the cross-walkway check below decides.
        let width = (end - start) as f32 * slice;
        if start == 0 || width < p.min_width {
            continue;
        }
        let mut xc = 0.5 * (xs[start] + xs[end - 1]);
        // Real opening, not a doorway niche: nothing stands just behind the gap.
        // (A line-of-sight test from the robot would hit the corner of the cross
        // walkway until the robot is almost there.)
        let half = 0.3 * width;
        let blocked = obs.iter().any(|(x, y, _)| {
            let beyond = (y - edge.y(*x)) * side.sign();
            (*x - xc).abs() <= half && beyond >= 0.3 && beyond <= p.depth_check
        });
        if blocked {
            continue;
        }
        // A real cross walkway shows its own two edges beyond the gap. A gap that is
        // only missing LiDAR returns (a low curb seen in bands) shows nothing there.
        if let Some((c, cross_w)) = refine_centre(obs, edge, side, xs[start] - 0.5 * slice, xs[start] + 12.0, p.min_width.max(0.8)) {
            {
                xc = c;
                out.push((xc, width, edge.y(xc), cross_w));
            }
        }
    }
    out
}

/// Centre and width of the cross walkway: the widest free stretch along x among
/// structures 1–4.5 m beyond the edge line, starting where the edge stops
/// (`x_start`). If the cross walkway's near side is hidden behind the corner (a
/// building), the stretch runs from `x_start` to its far side; if the near side
/// is visible (a low curb), from there to the far side. Nothing beyond → not a
/// real opening (e.g. a low curb only seen in LiDAR ring bands, grass behind it).
fn refine_centre(obs: &[(f32, f32, f32)], edge: Line, side: Side, x_start: f32, x_max: f32, min_gap: f32) -> Option<(f32, f32)> {
    let mut xs: Vec<f32> = obs
        .iter()
        .filter(|(x, y, _)| {
            let beyond = (y - edge.y(*x)) * side.sign();
            *x > x_start && *x <= x_max && (1.0..=4.5).contains(&beyond)
        })
        .map(|q| q.0)
        .collect();
    if xs.is_empty() {
        return None;
    }
    xs.push(x_start);
    xs.sort_by(|a, b| a.total_cmp(b));
    let (mut best, mut at) = (0.0f32, 0usize);
    for i in 1..xs.len() {
        if xs[i] - xs[i - 1] > best {
            best = xs[i] - xs[i - 1];
            at = i;
        }
    }
    (best >= min_gap).then(|| (0.5 * (xs[at] + xs[at - 1]), best))
}

#[derive(Clone, Debug)]
pub struct Opening {
    pub wx: f32,
    pub wy: f32,
    pub width: f32,
    /// Width of the cross walkway (between its own edges).
    pub cross_w: f32,
    pub seen: u32,
    pub index: Option<u32>,
}

#[derive(Default)]
pub struct JunctionTracker {
    pub openings: Vec<Opening>,
    pub confirmed: u32,
}

impl JunctionTracker {
    pub fn reset(&mut self) {
        self.openings.clear();
        self.confirmed = 0;
    }

    pub fn update(&mut self, cands: &[Candidate], pose: Pose2, p: &JunctionP) {
        for &(xc, w, ye, cw) in cands {
            let (wx, wy) = pose.to_world(xc, ye);
            match self.openings.iter_mut().find(|o| ((o.wx - wx).powi(2) + (o.wy - wy).powi(2)).sqrt() < p.match_radius) {
                Some(o) => {
                    o.wx = 0.7 * o.wx + 0.3 * wx;
                    o.wy = 0.7 * o.wy + 0.3 * wy;
                    o.width = o.width.max(w);
                    o.cross_w = 0.7 * o.cross_w + 0.3 * cw;
                    o.seen += 1;
                    if o.index.is_none() && o.seen >= p.confirm_frames {
                        self.confirmed += 1;
                        o.index = Some(self.confirmed);
                    }
                }
                None => self.openings.push(Opening { wx, wy, width: w, cross_w: cw, seen: 1, index: None }),
            }
        }
        // Forget unconfirmed openings far behind.
        self.openings.retain(|o| o.index.is_some() || pose.to_local(o.wx, o.wy).0 > -3.0);
    }

    pub fn target(&self, count: u32) -> Option<&Opening> {
        self.openings.iter().find(|o| o.index == Some(count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_parsing() {
        let r = parse_route("left@2; right@1").unwrap();
        assert_eq!(r, vec![RouteStep { action: Action::Turn, side: Side::Left, count: 2, dist: None }, RouteStep { action: Action::Turn, side: Side::Right, count: 1, dist: None }]);
        let r = parse_route("left@1:17.5;uturn:38;stop:17").unwrap();
        assert_eq!(r[0].dist, Some(17.5));
        assert_eq!((r[1].action, r[1].dist), (Action::UTurn, Some(38.0)));
        assert_eq!((r[2].action, r[2].dist), (Action::Stop, Some(17.0)));
        assert!(parse_route("").unwrap().is_empty());
        assert!(parse_route("up@1").is_err());
        assert!(parse_route("left@0").is_err());
    }
}
