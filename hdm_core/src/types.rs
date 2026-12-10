//! Small geometric types shared by every module.
//!
//! Frames follow REP-103: `base_link` has x forward, y left, z up, with the
//! origin on the ground under the robot centre (like `base_footprint`).

#[allow(unused_imports)]
use crate::prelude::*;

use serde::{Deserialize, Serialize};
use core::f32::consts::PI;

/// A 3D point in metres.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Point3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

/// Planar pose in the odometry frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Pose2 {
    pub x: f32,
    pub y: f32,
    pub yaw: f32,
}

impl Pose2 {
    pub const fn new(x: f32, y: f32, yaw: f32) -> Self {
        Self { x, y, yaw }
    }

    /// Point in this pose's local frame → odometry frame.
    #[inline]
    pub fn to_world(&self, px: f32, py: f32) -> (f32, f32) {
        let (s, c) = self.yaw.sin_cos();
        (self.x + c * px - s * py, self.y + s * px + c * py)
    }

    /// Odometry-frame point → this pose's local frame.
    #[inline]
    pub fn to_local(&self, wx: f32, wy: f32) -> (f32, f32) {
        let (s, c) = self.yaw.sin_cos();
        let (dx, dy) = (wx - self.x, wy - self.y);
        (c * dx + s * dy, -s * dx + c * dy)
    }

    #[inline]
    pub fn dist(&self, o: &Pose2) -> f32 {
        ((self.x - o.x).powi(2) + (self.y - o.y).powi(2)).sqrt()
    }
}

/// Wrap an angle to (-π, π].
#[inline]
pub fn wrap_angle(a: f32) -> f32 {
    let w = (a + PI).rem_euclid(2.0 * PI) - PI;
    if w <= -PI {
        w + 2.0 * PI
    } else {
        w
    }
}

/// Velocity command for a differential-drive base.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Cmd {
    /// Forward speed (m/s).
    pub v: f32,
    /// Yaw rate (rad/s), positive = turn left.
    pub w: f32,
}

/// Which side of the path the robot keeps to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    #[default]
    Left,
    Right,
}

impl Side {
    /// +1 for left (positive y), −1 for right.
    #[inline]
    pub fn sign(self) -> f32 {
        match self {
            Side::Left => 1.0,
            Side::Right => -1.0,
        }
    }

    pub fn other(self) -> Side {
        match self {
            Side::Left => Side::Right,
            Side::Right => Side::Left,
        }
    }
}

/// Straight line `y = a + b·x` in the robot frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Line {
    pub a: f32,
    pub b: f32,
}

impl Line {
    #[inline]
    pub fn y(&self, x: f32) -> f32 {
        self.a + self.b * x
    }

    /// Re-express a line known in the robot frame at pose `from` in the robot
    /// frame at pose `to` (both odometry poses).
    pub fn transform(&self, from: &Pose2, to: &Pose2) -> Line {
        let (x1, y1) = (0.0, self.y(0.0));
        let (x2, y2) = (5.0, self.y(5.0));
        let (w1x, w1y) = from.to_world(x1, y1);
        let (w2x, w2y) = from.to_world(x2, y2);
        let (l1x, l1y) = to.to_local(w1x, w1y);
        let (l2x, l2y) = to.to_local(w2x, w2y);
        if (l2x - l1x).abs() < 1e-3 {
            // Line is perpendicular to the new heading; keep the old one rather than divide by zero.
            return *self;
        }
        let b = (l2y - l1y) / (l2x - l1x);
        Line { a: l1y - b * l1x, b }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_round_trip() {
        let p = Pose2::new(1.0, -2.0, 0.7);
        let (wx, wy) = p.to_world(3.0, 0.5);
        let (lx, ly) = p.to_local(wx, wy);
        assert!((lx - 3.0).abs() < 1e-5 && (ly - 0.5).abs() < 1e-5);
    }

    #[test]
    fn line_transform_after_moving_forward() {
        // Wall 1.8 m to the left; robot drives 2 m forward → wall still 1.8 m left.
        let l = Line { a: 1.8, b: 0.0 };
        let t = l.transform(&Pose2::new(0.0, 0.0, 0.0), &Pose2::new(2.0, 0.0, 0.0));
        assert!((t.a - 1.8).abs() < 1e-4 && t.b.abs() < 1e-4);
        // Robot moves 0.5 m to the left → wall now 1.3 m away.
        let t = l.transform(&Pose2::new(0.0, 0.0, 0.0), &Pose2::new(0.0, 0.5, 0.0));
        assert!((t.a - 1.3).abs() < 1e-4);
    }

    #[test]
    fn wrap() {
        assert!((wrap_angle(3.5 * PI) - (-0.5 * PI)).abs() < 1e-5);
        assert!((wrap_angle(-0.25) + 0.25).abs() < 1e-6);
    }
}
