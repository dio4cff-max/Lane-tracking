//! Polar free-space profile r(θ): nearest obstacle range per angle bin.

#[allow(unused_imports)]
use crate::prelude::*;

use core::f32::consts::PI;

pub struct FreeSpace {
    bin_rad: f32,
    max_range: f32,
    pub ranges: Vec<f32>,
}

impl FreeSpace {
    pub fn new(bin_deg: f32, max_range: f32) -> Self {
        let bin_rad = bin_deg.max(0.1).to_radians();
        let n = (2.0 * PI / bin_rad).ceil() as usize;
        Self { bin_rad, max_range, ranges: vec![max_range; n] }
    }

    #[inline]
    fn bin(&self, angle: f32) -> usize {
        (((angle + PI) / self.bin_rad) as usize).min(self.ranges.len() - 1)
    }

    pub fn clear(&mut self) {
        self.ranges.fill(self.max_range);
    }

    /// `add` with range and bearing already computed (see `GroundGrid::polar`).
    #[inline]
    pub fn add_polar(&mut self, r: f32, a: f32) {
        let b = self.bin(a);
        if r < self.ranges[b] {
            self.ranges[b] = r;
        }
    }

    #[inline]
    pub fn add(&mut self, x: f32, y: f32) {
        let r = (x * x + y * y).sqrt();
        let b = self.bin(y.atan2(x));
        if r < self.ranges[b] {
            self.ranges[b] = r;
        }
    }

    /// Nearest obstacle range in the direction of `angle` (rad, 0 = ahead).
    #[inline]
    pub fn range_at(&self, angle: f32) -> f32 {
        self.ranges[self.bin(angle)]
    }

    /// True if the straight segment from the robot to (x, y) is free of obstacles.
    pub fn is_free_to(&self, x: f32, y: f32) -> bool {
        self.range_at(y.atan2(x)) >= 0.95 * (x * x + y * y).sqrt()
    }
}
