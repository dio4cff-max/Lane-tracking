//! Driver's Risk Field (Kolekar, de Winter & Abbink, 2020, Nature
//! Communications, DOI 10.1038/s41467-020-18353-4), simplified:
//!
//! ```text
//! field(dx, dy) = (1 − dx/L) · exp(−dy² / 2σ²),   σ = σ0 + k·dx
//! risk(lane)    = Σ_cells min(cap, cost · field(dx, y − y_lane(dx)))
//! ```
//! The field is wide and faint far ahead, narrow and strong near the robot.
//! One field drives both speed (keep risk below a level) and lane choice.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::DrfP;
use crate::prelude::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub x: f32,
    pub y: f32,
    pub cost: f32,
}

#[derive(Default)]
pub struct RiskField {
    grid: HashMap<(i32, i32), f32>,
    pub cells: Vec<Cell>,
}

impl RiskField {
    /// Aggregate obstacle points (x, y, height above ground) into cells.
    pub fn build<'a>(&mut self, pts: impl Iterator<Item = &'a (f32, f32, f32)>, p: &DrfP) {
        self.grid.clear();
        let inv = 1.0 / p.cell.max(0.05);
        for &(x, y, h) in pts {
            let k = ((x * inv).floor() as i32, (y * inv).floor() as i32);
            let e = self.grid.entry(k).or_insert(0.0);
            if h > *e {
                *e = h;
            }
        }
        self.cells.clear();
        for (&(ix, iy), &hmax) in &self.grid {
            // Height heuristic for "person-like" (O2 placeholder until a real classifier exists).
            let person = hmax >= p.person_min_h && hmax <= p.person_max_h;
            self.cells.push(Cell {
                x: (ix as f32 + 0.5) * p.cell,
                y: (iy as f32 + 0.5) * p.cell,
                cost: if person { p.person_cost } else { p.default_cost },
            });
        }
    }

    #[inline]
    pub fn field(dx: f32, dy: f32, p: &DrfP) -> f32 {
        if dx <= 0.0 || dx > p.length {
            return 0.0;
        }
        let s = p.sigma0 + p.k_sigma * dx;
        (1.0 - dx / p.length) * (-dy * dy / (2.0 * s * s)).exp()
    }

    /// Risk felt when driving along `lane_y(x)`.
    pub fn risk(&self, lane_y: impl Fn(f32) -> f32, p: &DrfP) -> f32 {
        self.cells
            .iter()
            .filter(|c| c.x > 0.0 && c.x <= p.length)
            .map(|c| (c.cost * Self::field(c.x, c.y - lane_y(c.x), p)).min(p.cell_cap))
            .sum()
    }

    /// Something occupies the lane right beside the robot (do not cut back in yet).
    pub fn beside(&self, lane_y: impl Fn(f32) -> f32, robot_len: f32, half_width: f32) -> bool {
        self.cells
            .iter()
            .any(|c| c.x > -robot_len && c.x < 0.6 && (c.y - lane_y(c.x.max(0.0))).abs() < half_width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obstacle_in_lane_raises_that_lane_only() {
        let p = DrfP::default();
        let mut rf = RiskField::default();
        let pts: Vec<(f32, f32, f32)> =
            (0..4).flat_map(|i| (0..4).map(move |j| (3.0 + 0.1 * i as f32, 0.8 + 0.1 * j as f32, 1.0))).collect();
        rf.build(pts.iter(), &p);
        let keep = rf.risk(|_| 0.9, &p);
        let pass = rf.risk(|_| -1.2, &p);
        assert!(keep > 0.5 && pass < 0.05, "keep {keep} pass {pass}");
    }
}
