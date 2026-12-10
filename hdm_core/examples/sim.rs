//! Closed-loop runs of every test scene with a summary table.
//!
//! ```text
//! cargo run --release -p hdm_core --example sim            # summary
//! cargo run --release -p hdm_core --example sim -- out_dir # + one CSV trace per scene
//! ```

use hdm_core::sim::{scenarios, simulate, Lidar};
use hdm_core::Hdm;
use std::io::Write;

fn main() {
    let csv_dir = std::env::args().nth(1);
    let lidar = Lidar::default();
    println!("{:<16} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8} {:>9}", "scene", "t(s)", "x_end", "y_end", "yaw_end", "v_min*", "a_max", "scan ms");
    for s in scenarios::all() {
        let mut hdm = Hdm::new(s.params.clone()).expect("params");
        let stop_x = s.stop_x;
        let run = simulate(&mut hdm, &s.world, &lidar, s.start, s.duration, |p| p.x > stop_x || p.y > 8.0);
        let last = run.trace.last().unwrap();
        let v_min = run.trace.iter().filter(|t| t.t > 3.0).map(|t| t.cmd.v).fold(f32::INFINITY, f32::min);
        let a_max = run.trace.windows(2).map(|w| (w[0].cmd.v - w[1].cmd.v) / 0.02).fold(0.0f32, f32::max);
        let ms = run.scans.iter().map(|o| o.proc_ms).sum::<f32>() / run.scans.len() as f32;
        println!(
            "{:<16} {:>6.1} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>9.3}",
            s.name, last.t, last.pose.x, last.pose.y, last.pose.yaw.to_degrees(), v_min, a_max, ms
        );
        if let Some(dir) = &csv_dir {
            std::fs::create_dir_all(dir).unwrap();
            let mut f = std::fs::File::create(format!("{dir}/{}.csv", s.name)).unwrap();
            writeln!(f, "t,x,y,yaw,v,w").unwrap();
            for t in &run.trace {
                writeln!(f, "{:.2},{:.3},{:.3},{:.3},{:.3},{:.3}", t.t, t.pose.x, t.pose.y, t.pose.yaw, t.cmd.v, t.cmd.w).unwrap();
            }
        }
    }
    println!("* v_min after the first 3 s; a_max = largest deceleration (m/s²)");
}
