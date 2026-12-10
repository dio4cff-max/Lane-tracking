//! Print scan-by-scan state for one scene: `cargo run --example debug_scene -- passing`
use hdm_core::sim::{scenarios, simulate, Lidar};
use hdm_core::Hdm;

fn main() {
    let name = std::env::args().nth(1).unwrap_or_else(|| "straight".into());
    let s = scenarios::all().into_iter().find(|s| s.name == name).expect("unknown scene");
    let mut hdm = Hdm::new(s.params.clone()).unwrap();
    let stop_x = s.stop_x;
    let run = simulate(&mut hdm, &s.world, &Lidar::default(), s.start, s.duration, |p| p.x > stop_x || p.y > 8.0);
    for (i, o) in run.scans.iter().enumerate() {
        let tr = run.trace[(i * 5).min(run.trace.len() - 1)];
        println!(
            "t={:5.1} x={:6.2} y={:5.2} yaw={:6.1} v={:4.2} w={:5.2} | {:?} L={:?} R={:?} near={:?} pass={} rk={:.2} rp={:.2} d={:?} tau={:?} brk={} drop={:?} conf={:.2} vt={:.2} open={}",
            tr.t, tr.pose.x, tr.pose.y, tr.pose.yaw.to_degrees(), tr.cmd.v, tr.cmd.w, o.mode,
            o.left.map(|l| (l.a * 100.0).round() / 100.0), o.right.map(|l| (l.a * 100.0).round() / 100.0),
            o.near.map(|n| (n.1 * 100.0).round() / 100.0), o.passing, o.risk_keep, o.risk_pass,
            o.obstacle_dist.map(|d| (d * 100.0).round() / 100.0), o.tau.map(|d| (d * 10.0).round() / 10.0), o.braking,
            o.drop_dist.map(|d| (d * 100.0).round() / 100.0), o.confidence, o.v_target, o.openings_confirmed
        );
    }
}
