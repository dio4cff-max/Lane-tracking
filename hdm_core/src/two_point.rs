//! Two-point visual control model of steering (Salvucci & Gray, 2004,
//! Perception 33(10):1233–1248, DOI 10.1068/p5343), adapted so that the
//! yaw rate ω plays the role of the steering angle:
//!
//! ```text
//! Δω = k_far·Δθ_far + k_near·Δθ_near + k_i·θ_near·Δt
//! ```
//! θ_near keeps the robot on the lane; θ_far anticipates the curve ahead.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::TwoPointP;

#[derive(Clone, Debug, Default)]
pub struct TwoPoint {
    prev: Option<(f32, f32)>,
    pub w: f32,
}

impl TwoPoint {
    pub fn reset(&mut self) {
        self.prev = None;
        self.w = 0.0;
    }

    /// Angles in rad (robot frame, + = left). Returns the new yaw-rate command.
    pub fn step(&mut self, th_near: f32, th_far: f32, dt: f32, p: &TwoPointP, w_max: f32, w_acc: f32) -> f32 {
        let (pn, pf) = self.prev.unwrap_or((th_near, th_far));
        let dw = p.k_far * (th_far - pf) + p.k_near * (th_near - pn) + p.k_i * th_near * dt;
        let lim = w_acc * dt;
        self.w = (self.w + dw.clamp(-lim, lim)).clamp(-w_max, w_max);
        self.prev = Some((th_near, th_far));
        self.w
    }
}
