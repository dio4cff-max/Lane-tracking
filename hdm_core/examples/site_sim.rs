//! Fast closed-loop run on a site exported by hdm_sim/scripts/hospital_world.py.
//!
//! ```text
//! cargo run --release -p hdm_core --example site_sim -- boxes.json site.yaml [out.csv]
//! ```
//! The LiDAR sits at `mount.x / mount.z` from the YAML; `LIDAR="beams,vmin,vmax,x,z"`
//! (from `hdm_sim/scripts/robots.py lidar NAME`) sets the full sensor of a robot preset.
use hdm_core::sim::{simulate, Lidar, World};
use hdm_core::{Hdm, Params, Pose2};
use std::io::Write;

#[derive(serde::Deserialize)]
struct BoxJ { cx: f32, cy: f32, yaw: f32, sx: f32, sy: f32, z0: f32, z1: f32 }
#[derive(serde::Deserialize)]
struct Site { start: (f32, f32, f32), boxes: Vec<BoxJ> }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let site: Site = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let mut params: Params = serde_yaml::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap();
    if let Ok(r) = std::env::var("ROUTE") {
        params.route = r;
    }
    let mut world = World::default();
    for b in &site.boxes {
        world.obox(b.cx, b.cy, b.sx, b.sy, b.yaw, b.z0, b.z1);
    }
    let start = Pose2::new(site.start.0, site.start.1, site.start.2);
    let mut lidar = Lidar { mount_x: params.mount.x, mount_z: params.mount.z, ..Lidar::default() };
    if let Ok(spec) = std::env::var("LIDAR") {
        let v: Vec<f32> = spec.split(',').map(|t| t.trim().parse().unwrap()).collect();
        let n = v[0] as usize;
        lidar.beams_deg = (0..n).map(|i| v[1] + (v[2] - v[1]) * i as f32 / (n - 1) as f32).collect();
        lidar.mount_x = v[3];
        lidar.mount_z = v[4];
    }
    if let Ok(pz) = std::env::var("PROBE") {
        let v: Vec<f32> = pz.split(',').map(|t| t.parse().unwrap()).collect();
        let pose = Pose2::new(v[0], v[1], v[2].to_radians());
        // BODY="L,W,z0,z1": the robot's own body as a box (Gazebo's LiDAR sees it).
        if let Ok(b) = std::env::var("BODY") {
            let b: Vec<f32> = b.split(',').map(|t| t.parse().unwrap()).collect();
            world.obox(pose.x, pose.y, b[0], b[1], pose.yaw, b[2], b[3]);
        }
        let mut hdm = Hdm::new(params.clone()).unwrap();
        let (mut pts, mut rng) = (Vec::new(), 3u32);
        for k in 0..4 {
            lidar.scan(&world, pose, &mut pts, &mut rng);
            hdm.begin_scan(0.8);
            for q in &pts {
                hdm.ingest(q.x, q.y, q.z);
            }
            let o = hdm.process_scan(pose, 0.8, k as f64 * 0.1);
            println!("probe {k}: L={:?} R={:?} w={:?} d={:?} cands={:?} open={} mode={:?} level={:?}", o.left, o.right, o.width, o.obstacle_dist, o.candidates, o.openings_confirmed, o.mode, o.level);
        }
        return;
    }
    let mut hdm = Hdm::new(params).unwrap();
    let still = std::cell::Cell::new(0u32);
    let last = std::cell::Cell::new(start);
    let run = simulate(&mut hdm, &world, &lidar, start, 1800.0, |p| {
        // stop after standing still (not even turning) for 12 s once moved away from the start
        let moved = p.dist(&last.get()) < 1e-4 && (p.yaw - last.get().yaw).abs() < 1e-5 && p.dist(&start) > 5.0;
        still.set(if moved { still.get() + 1 } else { 0 });
        last.set(*p);
        still.get() > 600
    });
    let mut f = a.get(3).map(|p| std::fs::File::create(p).unwrap());
    if let Some(f) = f.as_mut() {
        writeln!(f, "t,x,y,yaw,v,wz,mode,passing,braking,openings").unwrap();
    }
    for (i, t) in run.trace.iter().enumerate() {
        let o = &run.scans[(i / 5).min(run.scans.len() - 1)];
        if let Some(f) = f.as_mut() {
            if i % 5 == 0 {
                writeln!(f, "{:.2},{:.3},{:.3},{:.4},{:.3},{:.3},{:?},{},{},{}", t.t, t.pose.x, t.pose.y, t.pose.yaw, t.cmd.v, t.cmd.w,
                    o.mode, o.passing as u8, o.braking as u8, o.openings_confirmed).unwrap();
            }
        }
        if let Ok(w) = std::env::var("DEBUG_T") {
            let (t0, t1) = w.split_once(':').map(|(a, b)| (a.parse::<f32>().unwrap(), b.parse::<f32>().unwrap())).unwrap();
            if i % 5 == 0 && t.t >= t0 && t.t <= t1 {
                println!("  t={:5.1} x={:6.2} y={:6.2} yaw={:6.1} v={:.2} {:?} L={:?} R={:?} near={:?} d={:?} drop={:?} open={} w={:?}",
                    t.t, t.pose.x, t.pose.y, t.pose.yaw.to_degrees(), t.cmd.v, o.mode, o.left.map(|l| (l.a * 100.0).round() / 100.0),
                    o.right.map(|l| (l.a * 100.0).round() / 100.0), o.near.map(|n| (n.1 * 100.0).round() / 100.0), o.obstacle_dist,
                    o.drop_dist, o.openings_confirmed, o.width);
                if !o.candidates.is_empty() { println!("      cands={:?}", o.candidates); }
            }
        }
        if i % 1000 == 0 {
            println!("t={:6.1} x={:7.2} y={:7.2} yaw={:7.1} v={:.2} {:?} step={} open={} pass={}", t.t, t.pose.x, t.pose.y,
                t.pose.yaw.to_degrees(), t.cmd.v, o.mode, o.route_step, o.openings_confirmed, o.passing);
        }
    }
    let l = run.trace.last().unwrap();
    let ms = run.scans.iter().map(|o| o.proc_ms).sum::<f32>() / run.scans.len() as f32;
    println!("FINAL t={:.1} x={:.2} y={:.2} yaw={:.1} route_step={} proc={:.2} ms", l.t, l.pose.x, l.pose.y, l.pose.yaw.to_degrees(),
        run.scans.last().unwrap().route_step, ms);
}
