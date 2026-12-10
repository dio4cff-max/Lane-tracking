//! Re-check loop: compare the kept edge predicted by odometry with what the
//! LiDAR measures now. Missing edge (coverage ↓) or a mismatch (residual ↑)
//! lowers confidence, and confidence scales the speed.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::RecheckP;
use crate::types::Line;

#[derive(Clone, Debug)]
pub struct Recheck {
    pub conf: f32,
    pub coverage: f32,
    pub residual: f32,
}

impl Default for Recheck {
    fn default() -> Self {
        Self { conf: 1.0, coverage: 1.0, residual: 0.0 }
    }
}

impl Recheck {
    /// `side_sign`: +1 for the left edge, −1 for the right edge.
    ///
    /// A measurement much *closer* than the predicted edge means something stands
    /// between the robot and the edge (a wheelchair being passed): the edge is
    /// hidden there, not wrong, so that slice is left out. A measurement farther
    /// away (edge receded, opening) or no measurement counts as "edge not seen".
    pub fn update(&mut self, raw: &[Option<f32>], xs: &[f32], predicted: Option<Line>, side_sign: f32, p: &RecheckP, dt: f32) {
        let (mut total, mut seen, mut res, mut nres) = (0u32, 0u32, 0.0f32, 0u32);
        for (r, &x) in raw.iter().zip(xs) {
            if x < p.from || x > p.to {
                continue;
            }
            match (r, predicted) {
                (Some(y), Some(l)) if (l.y(x) - y) * side_sign > p.occlusion_gate => continue,
                (Some(y), Some(l)) => {
                    total += 1;
                    seen += 1;
                    res += (y - l.y(x)).abs();
                    nres += 1;
                }
                (Some(_), None) => {
                    total += 1;
                    seen += 1;
                }
                (None, _) => total += 1,
            }
        }
        self.coverage = if total > 0 { seen as f32 / total as f32 } else { 1.0 };
        self.residual = if nres > 0 { res / nres as f32 } else { 0.0 };
        let q = self.coverage * (1.0 - (self.residual / p.resid_scale).clamp(0.0, 1.0));
        self.conf += (q - self.conf) * (p.rate * dt).min(1.0);
    }

    pub fn speed_factor(&self, p: &RecheckP) -> f32 {
        p.min_speed_frac + (1.0 - p.min_speed_frac) * self.conf.clamp(0.0, 1.0)
    }
}
