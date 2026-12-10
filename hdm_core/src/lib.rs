//! # hdm_core — Human-like Driving Model for an AMR with a 3D LiDAR
//!
//! A ROS-free library that turns one LiDAR scan plus odometry into a
//! velocity command, using models of how people drive on unmarked paths:
//!
//! | step | module | idea |
//! |---|---|---|
//! | ① | [`pipeline::Hdm::ingest`], [`ground`], [`denoise`] | attention corridor, local ground (ramps), height band, drop-off check |
//! | ② | [`free_space`] | nearest obstacle per angle, r(θ) |
//! | ③ | [`edges`], [`reference`] | left/right edges → centre of the kept half |
//! | ④ | [`junction`] | openings between buildings + turn-by-turn route |
//! | ⑤ | [`two_point`], [`tau`], [`drf`] | two-point steering, tau braking, Driver's Risk Field |
//! | ⑥ | [`recheck`] | predicted vs measured edge → confidence → speed |
//! | ⑦ | [`lane_view`] | the lane as the robot sees it: kept edge, divider, gaps, TLC, in-lane state |
//!
//! [`sim`] has a small ray-cast LiDAR world for tests and tuning.
//!
//! Without the default `std` feature the crate is `no_std` + `alloc` (microcontrollers).

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(not(feature = "std"), allow(unstable_name_collisions))]

extern crate alloc;

/// `sin`, `sqrt`, … as methods when there is no `std` (import [`fmath::F32Ext`]).
pub mod fmath;
pub mod hil;
pub mod clock;

/// What every module needs from `std`, taken from `alloc` / `core` so it also builds without `std`.
#[allow(unused_imports)]
pub(crate) mod prelude {
    pub use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
    #[cfg(not(feature = "std"))]
    pub use crate::fmath::F32Ext;
    // Ordered maps everywhere (keys are small integer tuples). `std`'s HashMap visits its
    // entries in a random order chosen per process, which made two runs of the same
    // simulation differ; a B-tree visits them in key order, so every run, on the PC and
    // on the microcontroller, gives the same result.
    pub type HashMap<K, V> = alloc::collections::BTreeMap<K, V>;
    pub type HashSet<K> = alloc::collections::BTreeSet<K>;
}

#[cfg(feature = "std")]
pub mod camera;
pub mod centre_line;
pub mod config;
pub mod denoise;
pub mod drf;
pub mod edges;
pub mod free_space;
pub mod ground;
pub mod junction;
pub mod lane_monitor;
pub mod lane_view;
pub mod level;
pub mod lidar_odo;
pub mod pipeline;
pub mod recheck;
pub mod reference;
#[cfg(feature = "std")]
pub mod seg_cnn;
pub mod sim;
pub mod tau;
pub mod turn;
pub mod turn_policy;
pub mod two_point;
pub mod types;

pub use config::Params;
pub use pipeline::{Hdm, Mode, ScanOutput};
pub use types::{Cmd, Line, Point3, Pose2, Side};
