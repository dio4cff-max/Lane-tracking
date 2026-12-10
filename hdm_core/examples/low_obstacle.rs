//! Low obstacles in the lane: does the robot stop for (or drive around) a box that the lowest
//! LiDAR ring stops seeing as the robot comes close, with and without the low-obstacle memory?
//!
//!   cargo run --release --example low_obstacle -- hdm_sim/runs/robots_rust/params_medium.yaml
//!
//! Straight 5 m walkway (building wall left, 0.15 m curb right), robot in the centre of the left
//! half (y = 0.75). A 0.4 × 0.4 m box of each height stands 15 m ahead, centred in the lane or
//! shifted 0.3 m. 16-beam LiDAR, −15..+15°, at x 0.2 m, z 0.45 m: its lowest ring misses the top
//! of a box of height h closer than (0.45 − h) / tan 15° from the sensor.

use hdm_core::sim::{simulate, Lidar, World};
use hdm_core::{Hdm, Params, Pose2};

fn box_dist(px: f32, py: f32, c: (f32, f32), half: f32) -> f32 {
    ((px - c.0).abs() - half).max(0.0).hypot(((py - c.1).abs() - half).max(0.0))
}

fn main() {
    let path = std::env::args().nth(1).expect("params yaml");
    let base: Params = serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let lidar = Lidar { mount_x: base.mount.x, mount_z: base.mount.z, ..Lidar::default() };
    let (rl, rw) = (base.robot.length, base.robot.width);
    println!("height_m,offset_m,memory,result,min_gap_m,stop_x_m,time_s");
    for &h in &[0.06f32, 0.10, 0.15, 0.20, 0.30, 0.50] {
        for &off in &[0.0f32, 0.3] {
            for memory in [true, false] {
                let mut p = base.clone();
                p.route = String::new();
                if !memory {
                    p.band.low_memory_time = 0.0;
                }
                let mut w = World::default();
                w.wall(-3.0, 2.5, 60.0, 2.5, 3.0);
                w.wall(-3.0, -2.5, 60.0, -2.5, 0.15);
                let c = (15.0f32, 0.75 + off);
                w.obox(c.0, c.1, 0.4, 0.4, 0.0, 0.0, h);
                let mut hdm = Hdm::new(p).unwrap();
                let run = simulate(&mut hdm, &w, &lidar, Pose2::new(0.0, 0.75, 0.0), 60.0, |q| q.x > 25.0);
                // closest approach of the robot's outline to the box
                let mut gap = f32::INFINITY;
                for tr in &run.trace {
                    let (s, co) = tr.pose.yaw.sin_cos();
                    for i in 0..=20 {
                        for j in 0..=10 {
                            if i != 0 && i != 20 && j != 0 && j != 10 {
                                continue;
                            }
                            let (u, v) = (-0.5 * rl + rl * i as f32 / 20.0, -0.5 * rw + rw * j as f32 / 10.0);
                            let (x, y) = (tr.pose.x + co * u - s * v, tr.pose.y + s * u + co * v);
                            gap = gap.min(box_dist(x, y, c, 0.2));
                        }
                    }
                }
                let last = run.trace.last().unwrap();
                let result = if gap <= 0.0 {
                    "collision"
                } else if last.pose.x > 25.0 {
                    "passed"
                } else {
                    "stopped"
                };
                println!("{h:.2},{off:.1},{},{result},{gap:.3},{:.2},{:.1}", if memory { "on" } else { "off" }, last.pose.x, last.t);
            }
        }
    }
}
