//! All tunable parameters. Every field has a default, so a YAML file only
//! needs the values you want to change. Units: metres, seconds, radians
//! unless the name says `_deg`.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::types::Side;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    pub robot: RobotP,
    pub mount: MountP,
    pub corridor: CorridorP,
    pub band: BandP,
    pub ground: GroundP,
    pub denoise: DenoiseP,
    pub level: LevelP,
    pub lidar_odo: crate::lidar_odo::LidarOdoP,
    pub free_space: FreeSpaceP,
    pub edges: EdgesP,
    pub lane: LaneP,
    pub junction: JunctionP,
    pub two_point: TwoPointP,
    pub tau: TauP,
    pub drf: DrfP,
    pub recheck: RecheckP,
    pub safety: SafetyP,
    /// Painted centre line from the camera (unused when no paint points arrive).
    pub centre_line: crate::centre_line::CentreLineP,
    /// Steering back into the lane from the camera lane monitor (`/lane_status`); off by default.
    pub lane_correction: crate::lane_monitor::LaneCorrectionP,
    /// Turn-by-turn route, e.g. `"left@2;right@1"` = take the 2nd opening on
    /// the left, then the 1st on the right. Empty = just follow the lane.
    pub route: String,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            robot: RobotP::default(),
            mount: MountP::default(),
            corridor: CorridorP::default(),
            band: BandP::default(),
            ground: GroundP::default(),
            denoise: DenoiseP::default(),
            level: LevelP::default(),
            lidar_odo: crate::lidar_odo::LidarOdoP::default(),
            free_space: FreeSpaceP::default(),
            edges: EdgesP::default(),
            lane: LaneP::default(),
            junction: JunctionP::default(),
            two_point: TwoPointP::default(),
            tau: TauP::default(),
            drf: DrfP::default(),
            recheck: RecheckP::default(),
            safety: SafetyP::default(),
            centre_line: Default::default(),
            lane_correction: Default::default(),
            route: String::new(),
        }
    }
}

impl Params {
    /// Smallest distance from the kept edge to the robot centre.
    pub fn c_min(&self) -> f32 {
        0.5 * self.robot.width + self.lane.clearance
    }

    /// Free width needed for two lanes (keep lane + passing lane).
    pub fn two_lane_width(&self) -> f32 {
        2.0 * (self.robot.width + 2.0 * self.lane.clearance)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RobotP {
    pub width: f32,
    pub length: f32,
    pub height: f32,
    pub max_speed: f32,
    pub max_accel: f32,
    /// Normal comfortable deceleration.
    pub max_decel: f32,
    /// Hard limit used only for emergency stops.
    pub emergency_decel: f32,
    pub max_yaw_rate: f32,
    pub max_yaw_accel: f32,
    /// Lateral acceleration a person finds comfortable; sets curve speed.
    pub max_lat_accel: f32,
}

impl Default for RobotP {
    fn default() -> Self {
        Self {
            width: 0.6,
            length: 0.8,
            height: 0.9,
            max_speed: 1.0,
            max_accel: 0.4,
            max_decel: 0.8,
            emergency_decel: 2.0,
            max_yaw_rate: 1.0,
            max_yaw_accel: 3.0,
            max_lat_accel: 0.5,
        }
    }
}

/// LiDAR pose on the robot (sensor frame → base_link).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MountP {
    pub x: f32,
    pub y: f32,
    /// Height of the LiDAR above the ground.
    pub z: f32,
    pub roll: f32,
    pub pitch: f32,
    pub yaw: f32,
}

impl Default for MountP {
    fn default() -> Self {
        Self { x: 0.2, y: 0.0, z: 0.45, roll: 0.0, pitch: 0.0, yaw: 0.0 }
    }
}

/// Attention corridor: only points in this box are kept.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CorridorP {
    /// L = base_length + v · look_ahead_time, clamped to max_length.
    pub look_ahead_time: f32,
    pub base_length: f32,
    pub max_length: f32,
    pub half_width: f32,
    /// Keep points this far behind the robot (for the "beside" check).
    pub behind: f32,
}

impl Default for CorridorP {
    fn default() -> Self {
        Self { look_ahead_time: 3.5, base_length: 4.0, max_length: 8.0, half_width: 4.5, behind: 1.0 }
    }
}

/// Height band relative to the local ground.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BandP {
    pub min_above_ground: f32,
    pub margin_above_robot: f32,
    /// Remember low obstacles (≤ low_max_height) for this long (s); 0 = off.
    pub low_memory_time: f32,
    /// ... and use the memory only within this radius of the sensor (the blind zone).
    pub low_memory_radius: f32,
    pub low_max_height: f32,
    /// Returns needed in a 20 cm cell before it is remembered (noise never is).
    pub low_min_support: u16,
}

impl Default for BandP {
    fn default() -> Self {
        Self { min_above_ground: 0.06, margin_above_robot: 0.15, low_memory_time: 4.0, low_memory_radius: 2.0, low_max_height: 0.35, low_min_support: 3 }
    }
}

/// Local ground estimate on a polar grid + drop-off (curb, stairs) check.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GroundP {
    pub sectors: usize,
    pub bin_size: f32,
    pub max_range: f32,
    /// Max ground rise per metre (0.15 ≈ 8.5° ramp).
    pub max_slope: f32,
    pub tol: f32,
    /// Ground lower than this below the previous cell counts as a drop.
    pub drop_threshold: f32,
    /// Only check drops in [visible_from, drop_check_to].
    pub visible_from: f32,
    pub drop_check_to: f32,
    /// Sectors within ± this angle of straight ahead are "the path".
    pub path_half_angle_deg: f32,
    /// Vertical beam angles of the LiDAR (used to know where ground should be seen).
    pub beam_angles_deg: Vec<f32>,
    /// Beams below this angle are blocked by the robot's own body (a LiDAR just above a
    /// tall cabinet): they are not expected to reach the floor.
    pub min_beam_deg: f32,
    /// Ground first seen ahead is compared with the height under the robot; that height is
    /// only as good as the levelling's pitch: allow `pitch_sd_k` standard errors of it times
    /// the range, at most `max_pitch_slack` (m), so a step down of 0.15 m is still a drop.
    pub pitch_sd_k: f32,
    pub max_pitch_slack: f32,
}

impl Default for GroundP {
    fn default() -> Self {
        Self {
            sectors: 72,
            bin_size: 0.25,
            max_range: 8.0,
            max_slope: 0.15,
            tol: 0.05,
            drop_threshold: 0.08,
            visible_from: 1.0,
            drop_check_to: 4.0,
            path_half_angle_deg: 15.0,
            beam_angles_deg: (0..16).map(|i| -15.0 + 2.0 * i as f32).collect(),
            min_beam_deg: -90.0,
            pitch_sd_k: 3.0,
            max_pitch_slack: 0.06,
        }
    }
}

/// Light outlier removal (rain drops, dust).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DenoiseP {
    pub enabled: bool,
    pub voxel: f32,
    /// Minimum points in the 3×3×3 voxel neighbourhood to keep a point.
    pub min_points: u16,
}

impl Default for DenoiseP {
    fn default() -> Self {
        Self { enabled: true, voxel: 0.2, min_points: 2 }
    }
}

/// Level the cloud against the ground plane around the robot (removes chassis pitch/roll).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LevelP {
    pub enabled: bool,
    pub r_min: f32,
    pub r_max: f32,
    /// Only points within ± this of z = 0 are ground candidates.
    pub z_band: f32,
    /// Final inlier distance to the plane.
    pub gate: f32,
    pub max_tilt_deg: f32,
    pub min_points: usize,
    /// Use only points with x ≤ this (behind/beside the robot).
    pub x_max: f32,
    /// A cell is flat ground only if its points span less than this in height.
    pub flat: f32,
    /// Largest accepted ground offset (m): LiDAR mounted higher/lower than configured.
    pub max_offset: f32,
    /// Per-scan learning rate of that offset (it is constant, so learn it slowly).
    pub offset_rate: f32,
}

impl Default for LevelP {
    fn default() -> Self {
        Self { enabled: true, r_min: 1.0, r_max: 4.0, z_band: 0.3, gate: 0.04, max_tilt_deg: 5.0, min_points: 20, x_max: 0.5, flat: 0.06, max_offset: 0.08, offset_rate: 0.05 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FreeSpaceP {
    pub bin_deg: f32,
    pub max_range: f32,
}

impl Default for FreeSpaceP {
    fn default() -> Self {
        Self { bin_deg: 1.0, max_range: 10.0 }
    }
}

/// Left/right edge estimation from obstacle points.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EdgesP {
    pub slice: f32,
    pub x_from: f32,
    pub x_to: f32,
    pub lateral_search: f32,
    pub inlier_tol: f32,
    pub min_inliers: usize,
    /// Inliers must span at least this long in x (rejects short objects like a parked cart).
    pub min_span: f32,
    pub min_baseline: f32,
    pub max_slope: f32,
    /// Blend factor for new measurements (1 = trust measurement only).
    pub ema: f32,
    /// A jump bigger than this at x = 2 m is taken as a real change, not noise.
    pub jump_gate: f32,
    /// Keep using a predicted edge for this distance after it disappears.
    pub hold_distance: f32,
}

impl Default for EdgesP {
    fn default() -> Self {
        Self {
            slice: 0.25,
            x_from: 0.4,
            x_to: 6.0,
            lateral_search: 4.5,
            inlier_tol: 0.12,
            min_inliers: 5,
            min_span: 1.5,
            min_baseline: 1.0,
            max_slope: 1.2,
            ema: 0.5,
            jump_gate: 0.4,
            hold_distance: 3.0,
        }
    }
}

/// Virtual lane rule: reference = kept edge − clamp(α·w, c_min, c_max).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LaneP {
    pub side: Side,
    /// 0.25 = centre of the kept half.
    pub alpha: f32,
    /// Margin between robot body and the edge; c_min = width/2 + clearance.
    pub clearance: f32,
    pub c_max: f32,
    /// Max change of the reference per metre travelled.
    pub ref_rate: f32,
    /// Faster rate allowed while changing lane (passing / returning).
    pub change_rate: f32,
    pub near: f32,
    pub far: f32,
    /// Speed cap when the path is narrower than two lanes.
    pub narrow_speed: f32,
    /// Keep using the last measured path width this far after one edge disappears.
    pub width_hold_distance: f32,
}

impl Default for LaneP {
    fn default() -> Self {
        Self {
            side: Side::Left,
            alpha: 0.25,
            clearance: 0.25,
            c_max: 1.5,
            ref_rate: 0.2,
            change_rate: 0.3,
            near: 1.5,
            far: 4.0,
            narrow_speed: 0.4,
            width_hold_distance: 4.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JunctionP {
    pub min_width: f32,
    /// How far past the edge must be free to call it a real opening (not a doorway niche).
    pub depth_check: f32,
    pub confirm_frames: u32,
    pub match_radius: f32,
    /// Start turning when the opening centre is this far ahead (robot x).
    pub trigger_x: f32,
    pub turn_speed: f32,
    pub turn_yaw_rate: f32,
    pub turn_gain: f32,
    pub heading_tol_deg: f32,
    /// Assumed rounding of the inner corner; the turn arc keeps the lane's distance to it.
    pub turn_inner_radius: f32,
    /// How far the remembered straight lane line may be used after the edges stop agreeing.
    pub hold_straight: f32,
    /// With a map distance: accept openings within ± this of the expected position.
    pub prior_window: f32,
    /// With a map distance: turn by odometry when the expected centre is this close
    /// and no opening has been confirmed.
    pub prior_commit: f32,
    /// U-turn: stand still this long first (loading / unloading), then turn in place at
    /// up to this yaw rate, once nothing is within the swept circle.
    pub uturn_dwell: f32,
    /// Give up a blocked turning arc after this long (s) and follow the new lane instead.
    pub turn_give_up: f32,
    /// A learned turn policy is asked from this map distance before the turn (m), and
    /// sees openings within ± `policy_window` of the expected place.
    pub policy_from: f32,
    pub policy_window: f32,
    pub uturn_yaw_rate: f32,
}

impl Default for JunctionP {
    fn default() -> Self {
        Self {
            min_width: 0.9,
            depth_check: 1.5,
            confirm_frames: 3,
            match_radius: 0.8,
            trigger_x: 0.3,
            turn_speed: 0.5,
            turn_yaw_rate: 0.6,
            turn_gain: 1.5,
            heading_tol_deg: 6.0,
            turn_inner_radius: 2.0,
            hold_straight: 20.0,
            prior_window: 5.0,
            prior_commit: 7.0,
            uturn_dwell: 5.0,
            turn_give_up: 4.0,
            policy_from: 12.0,
            policy_window: 6.0,
            uturn_yaw_rate: 0.5,
        }
    }
}

/// Salvucci & Gray (2004) two-point steering: ω̇ = k_far·θ̇_far + k_near·θ̇_near + k_i·θ_near.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TwoPointP {
    pub k_far: f32,
    pub k_near: f32,
    pub k_i: f32,
    /// Ablation: steer with pure pursuit to the far point instead (ω = v·2y/(x²+y²)).
    pub pure_pursuit: bool,
    /// Pure pursuit only: look-ahead distance (m); 0 = the far point (`lane.far`).
    pub pp_look: f32,
    /// Pure pursuit only: gain on the curvature.
    pub pp_gain: f32,
}

impl Default for TwoPointP {
    fn default() -> Self {
        Self { k_far: 2.0, k_near: 1.0, k_i: 1.6, pure_pursuit: false, pp_look: 0.0, pp_gain: 1.0 }
    }
}

/// Lee (1976) tau braking: start when τ < tau_start, then hold τ̇ ≈ −0.5.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TauP {
    pub tau_start: f32,
    /// Gap left between robot front and the obstacle when stopped.
    pub stop_gap: f32,
    /// Hard stop when the free distance falls to this (absolute, not added to stop_gap).
    pub emergency_gap: f32,
    pub path_margin: f32,
    pub release_factor: f32,
    /// Low-pass factor for the closing-speed estimate.
    pub closing_filter: f32,
    /// Ablation: no tau braking; only the constant-deceleration stopping limit (max_decel).
    pub threshold: bool,
}

impl Default for TauP {
    fn default() -> Self {
        Self {
            tau_start: 3.0,
            stop_gap: 0.5,
            emergency_gap: 0.25,
            path_margin: 0.15,
            release_factor: 1.5,
            closing_filter: 0.5,
            threshold: false,
        }
    }
}

/// Kolekar et al. (2020) Driver's Risk Field.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DrfP {
    pub length: f32,
    pub sigma0: f32,
    pub k_sigma: f32,
    pub cell: f32,
    pub cell_cap: f32,
    /// Risk at which speed drops to min_speed_frac · max_speed.
    pub risk_max: f32,
    pub min_speed_frac: f32,
    /// Extra cost of using the passing lane (keeps the robot on its side).
    pub keep_side_penalty: f32,
    /// Minimum side gap (m) between the body and any obstacle for the passing lane to be usable.
    pub pass_clearance: f32,
    pub hysteresis: f32,
    pub switch_time: f32,
    pub default_cost: f32,
    /// Heuristic: a cluster this tall is treated as a person (higher consequence).
    pub person_cost: f32,
    pub person_min_h: f32,
    pub person_max_h: f32,
    /// Ablation: rule-based overtaking instead of the risk field: full speed (no risk slow-down),
    /// pass whenever anything is in the own lane within `length` and the other lane has room.
    pub rule: bool,
}

impl Default for DrfP {
    fn default() -> Self {
        Self {
            length: 7.0,
            sigma0: 0.2,
            k_sigma: 0.12,
            cell: 0.2,
            cell_cap: 0.6,
            risk_max: 3.0,
            min_speed_frac: 0.15,
            keep_side_penalty: 0.3,
            pass_clearance: 0.3,
            hysteresis: 0.2,
            switch_time: 0.3,
            default_cost: 1.0,
            person_cost: 1.3,
            person_min_h: 1.2,
            person_max_h: 2.1,
            rule: false,
        }
    }
}

/// Re-check loop: compare predicted kept edge with the measured one.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecheckP {
    pub from: f32,
    pub to: f32,
    pub resid_scale: f32,
    /// A measurement closer than the predicted edge by more than this is an object
    /// hiding the edge (ignored), not a wrong edge.
    pub occlusion_gate: f32,
    pub rate: f32,
    pub min_speed_frac: f32,
}

impl Default for RecheckP {
    fn default() -> Self {
        Self { from: 0.5, to: 4.0, resid_scale: 0.3, occlusion_gate: 0.4, rate: 2.5, min_speed_frac: 0.3 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SafetyP {
    /// Stop if no scan arrives for this long.
    pub scan_timeout: f32,
}

impl Default for SafetyP {
    fn default() -> Self {
        Self { scan_timeout: 0.5 }
    }
}
