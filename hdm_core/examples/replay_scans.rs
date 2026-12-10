//! Replay recorded scans (open loop: the recorded odometry, not this node's commands) and print
//! what the perception sees, for debugging drop-offs and levelling.
//!
//!     replay_scans params.yaml scans.bin [T_FROM T_TO] [--dump T] [--time]
//!
//! scans.bin from hdm_sim/scripts/bag_to_scans.py. Prints one line per scan in [T_FROM, T_TO]:
//! level (pitch a, roll b, offset c), pitch sd, drop distance, obstacle distance, mode.
//! `--dump T`: also write the levelling input cells of the first scan at or after T to
//! level_cells.csv (x, y, z after levelling would be z - a x - b y - c).
//! `--time`: no per-scan lines; time ingest + process_scan of every scan and print mean, p50, p99,
//! max (ms) -- run on the robot's computer with a bag from the robot (`cargo run --release`).
use hdm_core::{Hdm, Params, Pose2};
use std::io::Read;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p: Params = serde_yaml::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let mut buf = Vec::new();
    std::fs::File::open(&a[2]).unwrap().read_to_end(&mut buf).unwrap();
    let t_from: f64 = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let t_to: f64 = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(1e9);
    let dump: Option<f64> = a.iter().position(|s| s == "--dump").and_then(|i| a.get(i + 1)).and_then(|s| s.parse().ok());
    let mut dumped = false;
    let timing = a.iter().any(|s| s == "--time");
    let mut ms: Vec<f64> = Vec::new();
    let mut h = Hdm::new(p).unwrap();
    let (mut o, mut n_scans) = (0usize, 0usize);
    let f32_at = |b: &[u8], i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    while o + 28 <= buf.len() {
        let t = f64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        let (x, y, yaw, v) = (f32_at(&buf, o + 8), f32_at(&buf, o + 12), f32_at(&buf, o + 16), f32_at(&buf, o + 20));
        let n = u32::from_le_bytes(buf[o + 24..o + 28].try_into().unwrap()) as usize;
        o += 28;
        let t0 = std::time::Instant::now();
        h.begin_scan(v);
        let mut pts = Vec::with_capacity(n);
        for k in 0..n {
            let q = o + 12 * k;
            let (px, py, pz) = (f32_at(&buf, q), f32_at(&buf, q + 4), f32_at(&buf, q + 8));
            pts.push((px, py, pz));
            h.ingest(px, py, pz);
        }
        o += 12 * n;
        n_scans += 1;
        let out = h.process_scan(Pose2 { x, y, yaw }, v, t).clone();
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
        if !timing && t >= t_from && t <= t_to {
            let l = out.level.map(|(a, b, c)| format!("a {:+.4} b {:+.4} c {:+.4}", a, b, c)).unwrap_or_else(|| "level none".into());
            println!(
                "t {t:7.2} pose ({x:6.2},{y:6.2},{:4.0}°) v {v:.2} | {l} sd {:.4} | drop {:?} obst {:?} brake {} mode {:?}",
                yaw.to_degrees(),
                h.level_sd(),
                out.drop_dist.map(|d| (d * 100.0).round() / 100.0),
                out.obstacle_dist.map(|d| (d * 100.0).round() / 100.0),
                out.braking as u8,
                out.mode
            );
        }
        if let (Some(td), false) = (dump, dumped) {
            if t >= td {
                dumped = true;
                let cells = h.level_cells();
                let s: String = cells.iter().map(|(x, y, z)| format!("{x:.3},{y:.3},{z:.4}\n")).collect();
                std::fs::write("level_cells.csv", format!("x,y,z\n{s}")).unwrap();
                let raw: String = pts.iter().map(|(x, y, z)| format!("{x:.3},{y:.3},{z:.4}\n")).collect();
                std::fs::write("raw_scan.csv", format!("x,y,z\n{raw}")).unwrap();
                eprintln!("dumped {} level cells and {} raw points at t {t:.2}", cells.len(), pts.len());
            }
        }
    }
    eprintln!("{n_scans} scans replayed");
    if timing && !ms.is_empty() {
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        ms.sort_by(|p, q| p.total_cmp(q));
        let q = |f: f64| ms[((ms.len() - 1) as f64 * f).round() as usize];
        println!("ingest+process_scan per scan (ms): mean {mean:.2} p50 {:.2} p99 {:.2} max {:.2} over {} scans", q(0.5), q(0.99), q(1.0), ms.len());
    }
}
