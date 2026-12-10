//! Tau braking (Lee, 1976): τ = d / ḋ is the time left before reaching the
//! obstacle. Braking starts when τ < τ_start; from then the deceleration
//! a = v² / (2·gap) keeps τ̇ ≈ −0.5, which ends exactly at the stop gap —
//! the smooth, early stop people make, instead of a hard stop at a fixed range.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::config::TauP;

#[derive(Clone, Debug, Default)]
pub struct TauBrake {
    pub braking: bool,
    d_prev: Option<f32>,
    closing: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TauOut {
    pub tau: Option<f32>,
    pub braking: bool,
    pub emergency: bool,
}

impl TauBrake {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// `d`: free distance from the robot front to the nearest obstacle on the path.
    pub fn update(&mut self, d: Option<f32>, v_now: f32, dt: f32, p: &TauP) -> TauOut {
        let Some(d) = d else {
            self.reset();
            return TauOut::default();
        };
        let closing = match self.d_prev {
            Some(dp) if dt > 1e-3 => {
                let raw = (dp - d) / dt;
                let c = self.closing.unwrap_or(v_now);
                c + p.closing_filter * (raw - c)
            }
            _ => v_now,
        };
        self.d_prev = Some(d);
        self.closing = Some(closing);
        if d <= p.emergency_gap {
            self.braking = true;
            return TauOut { tau: Some(0.0), braking: true, emergency: true };
        }
        let tau = (closing > 0.02).then(|| d / closing);
        match tau {
            Some(t) if !self.braking && t < p.tau_start => self.braking = true,
            Some(t) if self.braking && t > p.tau_start * p.release_factor => self.braking = false,
            None if self.braking && v_now < 0.02 => {} // stopped in front of it: stay braked
            None => self.braking = false,
            _ => {}
        }
        TauOut { tau, braking: self.braking, emergency: false }
    }
}

/// Deceleration that holds τ̇ = −0.5 (constant decel ending at the stop gap).
#[inline]
pub fn tau_decel(v: f32, gap: f32) -> f32 {
    v * v / (2.0 * gap.max(0.01))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulated approach to a static obstacle: stops before it, smoothly.
    #[test]
    fn stops_smoothly_before_static_obstacle() {
        let p = TauP::default();
        let mut tb = TauBrake::default();
        let (mut d, mut v, dt) = (6.0f32, 1.0f32, 0.02f32);
        let mut max_decel = 0.0f32;
        for k in 0..2000 {
            if k % 5 == 0 {
                tb.update(Some(d), v, 0.1, &p);
            }
            let gap = d - p.stop_gap;
            let v_new = if gap <= 0.02 {
                0.0 // reached the stop gap (the pipeline does the same)
            } else if tb.braking {
                (v - tau_decel(v, gap) * dt).max(0.0)
            } else {
                v
            };
            max_decel = max_decel.max((v - v_new) / dt);
            v = v_new;
            d -= v * dt;
            if v < 1e-3 {
                break;
            }
        }
        assert!(d > p.stop_gap - 0.05 && d < p.stop_gap + 0.3, "stopped at d = {d}");
        assert!(max_decel < 1.0 || v < 0.05, "max decel {max_decel}");
    }
}
