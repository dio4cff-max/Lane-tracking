//! PC side of the hardware-in-the-loop test (firmware: `hdm_esp32/src/bin/hil.rs`).
//!
//! The PC simulates the world, the 16-beam LiDAR and the robot. It streams each scan to the
//! board as azimuth blocks of ranges, sends odometry at 50 Hz and drives the robot with the
//! commands the board returns.
//!
//! ```text
//! cargo run --release --example hil_host -- --mode lockstep --scene parked_cart --az 1.0
//! cargo run --release --example hil_host -- --mode realtime --scene parked_cart --az 1.0
//! ```
//!
//! - `lockstep`: one step at a time. A copy of the pipeline on the PC gets the same bytes,
//!   and every result and command from the board is compared with it bit for bit.
//! - `realtime`: wall-clock pacing (scan every 100 ms, odometry every 20 ms). The robot moves
//!   with the latest command received, as a motor controller would. Measures link
//!   latency and how stale commands get while the board is busy with a scan.
//!
//! Results go to `hdm_esp32/hil_runs/<mode>_<scene>_az<az>/`.

use std::{
    collections::HashMap,
    fs::{self, File},
    io::Write,
    sync::mpsc::{self, Receiver},
    thread,
    time::{Duration, Instant},
};

use hdm_core::{
    Hdm, Pose2,
    hil::{Calib, Rd, ScanDone, ty},
    sim::{Lidar, World, scenarios},
    types::wrap_angle,
};

#[path = "common/hil_link.rs"]
mod hil_link;
use hil_link::*;

const DT: f32 = 0.02;
const TICKS_PER_SCAN: u32 = 5;
/// Azimuth blocks per scan part: lockstep sends whole scans fast; real time streams small
/// parts spread over the scan period, as a spinning sensor does.
const BLOCKS_LOCKSTEP: usize = 32;
const BLOCKS_REALTIME: usize = 10;

struct Args {
    port: String,
    baud: u32,
    scene: String,
    az: f32,
    mode: String,
    cores: u8,
}

fn args() -> Args {
    let mut a = Args { port: "/dev/ttyACM0".into(), baud: 3_000_000, scene: "parked_cart".into(), az: 1.0, mode: "lockstep".into(), cores: 1 };
    let v: Vec<String> = std::env::args().skip(1).collect();
    for p in v.chunks(2) {
        let val = p.get(1).cloned().unwrap_or_default();
        match p[0].as_str() {
            "--port" => a.port = val,
            "--baud" => a.baud = val.parse().expect("baud"),
            "--scene" => a.scene = val,
            "--az" => a.az = val.parse().expect("az"),
            "--mode" => a.mode = val,
            "--cores" => a.cores = val.parse().expect("cores"),
            o => panic!("unknown option {o}"),
        }
    }
    a
}

fn step(p: &mut Pose2, v: f32, w: f32) {
    p.x += v * p.yaw.cos() * DT;
    p.y += v * p.yaw.sin() * DT;
    p.yaw = wrap_angle(p.yaw + w * DT);
}

/// Distance from the robot centre to the nearest wall or obstacle box edge (2D).
fn clearance(world: &World, p: Pose2) -> f32 {
    world
        .walls
        .iter()
        .filter(|w| w.z1 > 0.05 && w.z0 < 0.5)
        .map(|w| {
            let (ex, ey) = (w.x2 - w.x1, w.y2 - w.y1);
            let l2 = (ex * ex + ey * ey).max(1e-9);
            let t = (((p.x - w.x1) * ex + (p.y - w.y1) * ey) / l2).clamp(0.0, 1.0);
            ((w.x1 + t * ex - p.x).powi(2) + (w.y1 + t * ey - p.y).powi(2)).sqrt()
        })
        .fold(f32::INFINITY, f32::min)
}

fn main() {
    let a = args();
    let scenes = scenarios::all();
    let scene_i = scenes.iter().position(|s| s.name == a.scene).expect("scene");
    let scene = &scenes[scene_i];
    let lidar = Lidar { az_res_deg: a.az, ..Lidar::default() };
    let calib = Calib::from_lidar(&lidar);
    let out_dir = format!("{}/../hdm_esp32/hil_runs/{}_{}_az{}_{}core", env!("CARGO_MANIFEST_DIR"), a.mode, a.scene, a.az, a.cores);
    fs::create_dir_all(&out_dir).unwrap();

    let (rd, mut port) = open(&a.port, a.baud);
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || reader(rd, tx));
    let (heap, hdm_bytes) = start(&mut port, &rx, scene_i as u8, None, &lidar, &calib, a.cores);
    let scan_bytes: usize = scan_frames(0, &ray_scan(&lidar, &scene.world, scene.start, &mut 1u32), scene.start, 0.0, 0.0, BLOCKS_LOCKSTEP)
        .iter()
        .map(|f| f.len())
        .sum();
    let link_bps = a.baud as f64 / 10.0; // 8N1: 10 bits per byte
    let head = format!(
        "mode {} on {} core(s), scene {} az {} deg: {} blocks x {} beams, {} B per scan on the wire ({:.1} ms at {} baud); board heap {} B, Hdm {} B",
        a.mode,
        a.cores,
        a.scene,
        a.az,
        lidar.n_az(),
        lidar.beams_deg.len(),
        scan_bytes,
        scan_bytes as f64 / link_bps * 1e3,
        a.baud,
        heap,
        hdm_bytes
    );
    println!("{head}");
    let summary = match a.mode.as_str() {
        "lockstep" => lockstep(&mut port, &rx, scene, &lidar, &calib, &out_dir),
        "realtime" => realtime(port, &rx, scene, &lidar, &out_dir),
        m => panic!("unknown mode {m}"),
    };
    println!("{summary}");
    fs::write(format!("{out_dir}/summary.txt"), format!("{head}\n{summary}\n")).unwrap();
}

fn lockstep(port: &mut File, rx: &Receiver<Msg>, scene: &scenarios::Scene, lidar: &Lidar, calib: &Calib, out: &str) -> String {
    let mut shadow = Hdm::new(scene.params.clone()).unwrap();
    let (mut pose, mut v, mut t, mut rng) = (scene.start, 0.0f32, 0.0f32, 0x1234_5678u32);
    let mut csv = String::from("seq,t,x,y,yaw,v,n_in,n_kept,rx_ms,proc_ms,scan_latency_ms,cmd_rtt_ms_mean,match,ring_max,ring_lost\n");
    let (mut seq, mut exact, mut discrete, mut ticks) = (0u16, 0u32, 0u32, 0u32);
    let (mut d_off, mut d_v, mut d_w) = (0.0f32, 0.0f32, 0.0f32);
    let mut first_diff: Option<String> = None;
    let (mut lat, mut rtt, mut procs, mut rxs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut min_clear = f32::INFINITY;
    let mut last = ScanDone::default();
    while t <= scene.duration && pose.x <= scene.stop_x {
        let blocks = ray_scan(lidar, &scene.world, pose, &mut rng);
        shadow.begin_scan(v);
        ingest_all(&mut shadow, calib, &blocks);
        for f in scan_frames(seq, &blocks, pose, v, t as f64, BLOCKS_LOCKSTEP) {
            port.write_all(&f).unwrap();
        }
        let sent = Instant::now();
        let m = wait(rx, ty::SCAN_DONE, Duration::from_secs(3)).unwrap_or_else(|| panic!("no SCAN_DONE; board printed:\n{}", stray_text()));
        let d = ScanDone::read(&mut Rd::new(&m.pl));
        lat.push((m.at - sent).as_secs_f64() * 1e3);
        procs.push(d.proc_us as f64 / 1e3);
        rxs.push(d.rx_us as f64 / 1e3);
        let o = shadow.process_scan(pose, v, t as f64);
        let same_discrete = d.seq == seq
            && d.n_in as usize == o.n_in
            && d.n_kept as usize == o.n_kept
            && d.lane_state == o.lane.state as u8
            && d.mode == o.mode as u8;
        discrete += !same_discrete as u32;
        d_off = d_off.max((d.offset - o.lane.offset).abs());
        let mut ok = same_discrete && d.offset.to_bits() == o.lane.offset.to_bits();
        let mut r_sum = 0.0;
        for _ in 0..TICKS_PER_SCAN {
            let s = Instant::now();
            port.write_all(&odom_frame(ticks, pose, DT)).unwrap();
            let m = wait(rx, ty::CMD, Duration::from_secs(1)).unwrap_or_else(|| panic!("no CMD; board printed:\n{}", stray_text()));
            let ms = (m.at - s).as_secs_f64() * 1e3;
            rtt.push(ms);
            r_sum += ms;
            let mut r = Rd::new(&m.pl);
            let (tick, cv, cw) = (r.u32(), r.f32(), r.f32());
            let c = shadow.control_tick(pose, DT);
            d_v = d_v.max((cv - c.v).abs());
            d_w = d_w.max((cw - c.w).abs());
            let same = tick == ticks && cv.to_bits() == c.v.to_bits() && cw.to_bits() == c.w.to_bits();
            if !same && first_diff.is_none() {
                first_diff = Some(format!("scan {seq} tick {ticks}: board v {cv:e} w {cw:e}, PC v {:e} w {:e}", c.v, c.w));
            }
            ok &= same;
            v = cv;
            step(&mut pose, cv, cw);
            t += DT;
            ticks += 1;
            min_clear = min_clear.min(clearance(&scene.world, pose));
        }
        exact += ok as u32;
        csv += &format!(
            "{},{:.2},{:.4},{:.4},{:.5},{:.4},{},{},{:.2},{:.2},{:.2},{:.3},{},{},{}\n",
            seq,
            t,
            pose.x,
            pose.y,
            pose.yaw,
            v,
            d.n_in,
            d.n_kept,
            d.rx_us as f64 / 1e3,
            d.proc_us as f64 / 1e3,
            lat.last().unwrap(),
            r_sum / TICKS_PER_SCAN as f64,
            ok as u8,
            d.ring_max,
            d.ring_lost
        );
        last = d;
        seq = seq.wrapping_add(1);
    }
    fs::write(format!("{out}/scans.csv"), csv).unwrap();
    let n = lat.len();
    let pc = pc_only(scene, lidar, calib);
    format!(
        "scans {n} ticks {ticks} | board vs PC copy fed the same data: {exact} of {n} scans bit-identical, {discrete} with a different point count, lane state or mode; \
         largest difference: offset {d_off:.1e} m, v {d_v:.1e} m/s, w {d_w:.1e} rad/s; first difference: {}\n\
         end t={t:.1}s x={:.3} y={:+.4} yaw={:+.5} (PC alone: x={:.3} y={:+.4} yaw={:+.5}) | min clearance {:.2} m\n\
         per scan (ms): board receive+decode {:.1} median, process_scan {:.1} median / {:.1} max, last part sent -> result {:.1} median / {:.1} max\n\
         per tick: odometry -> command round trip {:.2} ms median / {:.2} max | ring max {} B, lost {} B, board heap {} B",
        first_diff.unwrap_or_else(|| "none".into()),
        pose.x,
        pose.y,
        pose.yaw,
        pc.x,
        pc.y,
        pc.yaw,
        min_clear,
        pct(&mut rxs, 0.5),
        pct(&mut procs.clone(), 0.5),
        pct(&mut procs, 1.0),
        pct(&mut lat.clone(), 0.5),
        pct(&mut lat, 1.0),
        pct(&mut rtt.clone(), 0.5),
        pct(&mut rtt, 1.0),
        last.ring_max,
        last.ring_lost,
        last.heap_used
    )
}

/// The same closed loop on the PC alone (same scans, same encoding), for the end pose.
fn pc_only(scene: &scenarios::Scene, lidar: &Lidar, calib: &Calib) -> Pose2 {
    let mut h = Hdm::new(scene.params.clone()).unwrap();
    let (mut pose, mut v, mut t, mut rng) = (scene.start, 0.0f32, 0.0f32, 0x1234_5678u32);
    while t <= scene.duration && pose.x <= scene.stop_x {
        let blocks = ray_scan(lidar, &scene.world, pose, &mut rng);
        h.begin_scan(v);
        ingest_all(&mut h, calib, &blocks);
        h.process_scan(pose, v, t as f64);
        for _ in 0..TICKS_PER_SCAN {
            let c = h.control_tick(pose, DT);
            v = c.v;
            step(&mut pose, c.v, c.w);
            t += DT;
        }
    }
    pose
}

fn realtime(port: File, rx: &Receiver<Msg>, scene: &scenarios::Scene, lidar: &Lidar, out: &str) -> String {
    let (hi_tx, hi_rx) = mpsc::channel();
    let (lo_tx, lo_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let w = thread::spawn(move || writer(port, hi_rx, lo_rx, done_tx));

    let (mut pose, mut t, mut rng) = (scene.start, 0.0f32, 0x1234_5678u32);
    let (mut cmd_v, mut cmd_w, mut cmd_tick) = (0.0f32, 0.0f32, None::<u32>);
    let mut odom_sent: HashMap<u32, Instant> = HashMap::new();
    let mut scan_sent: HashMap<u16, Instant> = HashMap::new();
    let (mut rtt, mut ages, mut lat, mut procs, mut rxs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut core1: Vec<f64> = Vec::new();
    let (mut overruns, mut min_clear, mut seq) = (0u32, f32::INFINITY, 0u16);
    let mut last = ScanDone::default();
    let mut ticks_csv = String::from("tick,t,x,y,yaw,v,w,cmd_age_ticks\n");
    let t0 = Instant::now();
    let mut tick = 0u32;
    while t <= scene.duration && pose.x <= scene.stop_x {
        let due = t0 + Duration::from_secs_f64(tick as f64 * DT as f64);
        let now = Instant::now();
        if now < due {
            thread::sleep(due - now);
        } else if now - due > Duration::from_millis(5) {
            overruns += 1;
        }
        // everything that came back since the last tick
        while let Ok(m) = rx.try_recv() {
            let mut r = Rd::new(&m.pl);
            match m.ty {
                ty::CMD => {
                    let (k, v, w) = (r.u32(), r.f32(), r.f32());
                    if let Some(s) = odom_sent.remove(&k) {
                        rtt.push((m.at - s).as_secs_f64() * 1e3);
                    }
                    if cmd_tick.is_none_or(|c| k > c) {
                        (cmd_v, cmd_w, cmd_tick) = (v, w, Some(k));
                    }
                }
                ty::SCAN_DONE => {
                    let d = ScanDone::read(&mut r);
                    if let Some(s) = scan_sent.remove(&d.seq) {
                        lat.push((m.at - s).as_secs_f64() * 1e3);
                    }
                    procs.push(d.proc_us as f64 / 1e3);
                    rxs.push(d.rx_us as f64 / 1e3);
                    core1.push(d.core1_us as f64 / 1e3);
                    last = d;
                }
                ty::LOG => println!("board: {}", String::from_utf8_lossy(&m.pl)),
                _ => {}
            }
        }
        while let Ok((s, at)) = done_rx.try_recv() {
            scan_sent.insert(s, at);
        }
        // the robot moves with the newest command (zero-order hold)
        let age = cmd_tick.map(|c| tick.saturating_sub(c + 1)).unwrap_or(u32::MAX);
        if tick > 0 {
            step(&mut pose, cmd_v, cmd_w);
            t += DT;
            if age != u32::MAX {
                ages.push(age as f64);
            }
        }
        min_clear = min_clear.min(clearance(&scene.world, pose));
        ticks_csv += &format!("{tick},{t:.2},{:.4},{:.4},{:.5},{cmd_v:.4},{cmd_w:.4},{age}\n", pose.x, pose.y, pose.yaw);
        if tick % TICKS_PER_SCAN == 0 {
            let blocks = ray_scan(lidar, &scene.world, pose, &mut rng);
            let frames = scan_frames(seq, &blocks, pose, cmd_v, t as f64, BLOCKS_REALTIME);
            let n = frames.len();
            // spread over the next scan period, like a sensor that sends as it turns
            let period = Duration::from_secs_f64((DT * TICKS_PER_SCAN as f32) as f64);
            let start = Instant::now();
            for (i, f) in frames.into_iter().enumerate() {
                let due = start + period.mul_f64(i as f64 / n as f64);
                lo_tx.send(Out::Chunk { seq, last: i + 1 == n, due, bytes: f }).unwrap();
            }
            seq = seq.wrapping_add(1);
        }
        odom_sent.insert(tick, Instant::now());
        hi_tx.send(Out::Odom(odom_frame(tick, pose, DT))).unwrap();
        tick += 1;
    }
    // let the last answers arrive
    let end = Instant::now() + Duration::from_millis(500);
    while let Some(m) = wait(rx, ty::SCAN_DONE, end.saturating_duration_since(Instant::now())) {
        last = ScanDone::read(&mut Rd::new(&m.pl));
    }
    drop(hi_tx);
    drop(lo_tx);
    let _ = w.join();
    fs::write(format!("{out}/ticks.csv"), ticks_csv).unwrap();
    let wall = t0.elapsed().as_secs_f64();
    let stale = ages.iter().filter(|&&a| a >= 1.0).count();
    format!(
        "ticks {tick} scans {} answered {} in {wall:.1} s wall for {t:.1} s simulated, PC tick overruns {overruns} | end x={:.2} y={:+.3} yaw={:+.4} | min clearance {:.2} m\n\
         odometry -> command: {:.2} ms median, {:.2} p99, {:.2} max | command age at use: median {:.0} ticks, max {:.0} ticks, {:.0}% of ticks used a command older than the previous tick\n\
         scan: last part -> result on the board {:.1} ms median / {:.1} max (core 1 perception {:.1} median), board receive+decode {:.1} ms median, last part queued -> result {:.1} ms median / {:.1} max\n\
         ring max {} B of 16384, lost {} B",
        seq,
        procs.len(),
        pose.x,
        pose.y,
        pose.yaw,
        min_clear,
        pct(&mut rtt.clone(), 0.5),
        pct(&mut rtt.clone(), 0.99),
        pct(&mut rtt, 1.0),
        pct(&mut ages.clone(), 0.5),
        pct(&mut ages.clone(), 1.0),
        100.0 * stale as f64 / ages.len().max(1) as f64,
        pct(&mut procs.clone(), 0.5),
        pct(&mut procs, 1.0),
        pct(&mut core1, 0.5),
        pct(&mut rxs, 0.5),
        pct(&mut lat.clone(), 0.5),
        pct(&mut lat, 1.0),
        last.ring_max,
        last.ring_lost
    )
}
