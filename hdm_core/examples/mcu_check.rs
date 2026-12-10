//! Same short runs as the boot benchmark of `hdm_esp32`, on the PC, so the two can be
//! compared line by line (pose after N scans, lane state, time per stage).
//!
//! cargo run --release --example mcu_check

use hdm_core::sim::{scenarios, Lidar};
use hdm_core::types::wrap_angle;
use hdm_core::Hdm;

pub const SCANS: usize = 40;
pub const AZ_RES: [f32; 3] = [0.4, 1.0, 2.0];

fn main() {
    for name in ["straight", "parked_cart"] {
        for &az in &AZ_RES {
            let scene = scenarios::all().into_iter().find(|s| s.name == name).unwrap();
            let lidar = Lidar { az_res_deg: az, ..Lidar::default() };
            let mut hdm = Hdm::new(scene.params.clone()).unwrap();
            let (mut pose, mut v, mut t, mut rng) = (scene.start, 0.0f32, 0.0f32, 0x1234_5678u32);
            let (mut proc, mut stages, mut n_in, mut n_kept) = (0.0f32, [0.0f32; 8], 0usize, 0usize);
            for _ in 0..SCANS {
                hdm.begin_scan(v);
                lidar.scan_each(&scene.world, pose, &mut rng, |q| hdm.ingest(q.x, q.y, q.z));
                let out = hdm.process_scan(pose, v, t as f64);
                proc += out.proc_ms;
                for i in 0..8 {
                    stages[i] += out.stage_ms[i];
                }
                n_in += out.n_in;
                n_kept += out.n_kept;
                for _ in 0..5 {
                    let dt = 0.02;
                    let cmd = hdm.control_tick(pose, dt);
                    v = cmd.v;
                    pose.x += v * pose.yaw.cos() * dt;
                    pose.y += v * pose.yaw.sin() * dt;
                    pose.yaw = wrap_angle(pose.yaw + cmd.w * dt);
                    t += dt;
                }
            }
            let out = hdm.last_output();
            let n = SCANS as f32;
            println!(
                "BENCH {name} az={az:.1} pts_in={} kept={} | x={:.3} y={:+.4} yaw={:+.4} v={:.3} lane={:?} off={:+.3} | process_scan {:.3} ms | stages {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3}",
                n_in / SCANS,
                n_kept / SCANS,
                pose.x,
                pose.y,
                pose.yaw,
                v,
                out.lane.state,
                out.lane.offset,
                proc / n,
                stages[0] / n,
                stages[1] / n,
                stages[2] / n,
                stages[3] / n,
                stages[4] / n,
                stages[5] / n,
                stages[6] / n,
                stages[7] / n,
            );
        }
    }
}
