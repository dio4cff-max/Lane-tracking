//! Time per scan (ingest + process) on a dense 360° 16-beam scan.
//! `cargo run --release -p hdm_core --example bench`

use hdm_core::sim::{scenarios, Lidar};
use hdm_core::{Hdm, Pose2};
use std::time::Instant;

fn main() {
    let scene = scenarios::passing();
    let lidar = Lidar { az_res_deg: 0.2, ..Lidar::default() }; // 1800 × 16 = 28.8k rays
    let mut pts = Vec::new();
    let mut rng = 1u32;
    let mut hdm = Hdm::new(scene.params.clone()).unwrap();
    let mut times = Vec::new();
    let mut t_ing = Vec::new();
    let mut t_proc = Vec::new();
    let mut kept = 0;
    for i in 0..300 {
        let pose = Pose2::new(4.0 + 0.03 * i as f32, 0.8, 0.0);
        lidar.scan(&scene.world, pose, &mut pts, &mut rng);
        let t0 = Instant::now();
        hdm.begin_scan(1.0);
        for q in &pts {
            hdm.ingest(q.x, q.y, q.z);
        }
        let t1 = Instant::now();
        let out = hdm.process_scan(pose, 1.0, i as f64 * 0.1);
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        t_ing.push((t1 - t0).as_secs_f64() * 1e3);
        t_proc.push(t1.elapsed().as_secs_f64() * 1e3);
        kept = out.n_kept;
    }
    times.sort_by(|a, b| a.total_cmp(b));
    t_ing.sort_by(|a, b| a.total_cmp(b));
    t_proc.sort_by(|a, b| a.total_cmp(b));
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!("points per scan: {}  kept after attention corridor: {}", pts.len(), kept);
    println!("per scan: mean {mean:.3} ms  p50 {:.3}  p99 {:.3}  max {:.3}", times[150], times[297], times[299]);
    println!("  ingest (per point filter, {} pts): p50 {:.3} ms   process_scan: p50 {:.3} ms  p99 {:.3}", pts.len(), t_ing[150], t_proc[150], t_proc[297]);
}
