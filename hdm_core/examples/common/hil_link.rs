//! Serial link to the HIL firmware (`hdm_esp32/src/bin/hil.rs`), shared by `hil_host`
//! (short test scenes) and `site_dr` (`NODE=hil`, the hospital route).
#![allow(dead_code)]

use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    io::{Read, Write},
    process::Command,
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
    thread,
    time::{Duration, Instant},
};

use hdm_core::{
    Hdm, Pose2,
    hil::{self, Calib, Parser, Rd, Wr, ty},
    sim::{Lidar, World},
};

/// A message from the board with its arrival time.
pub struct Msg {
    pub ty: u8,
    pub pl: Vec<u8>,
    pub at: Instant,
}

pub fn open(port: &str, baud: u32) -> (File, File) {
    let ok = Command::new("stty")
        .args(["-F", port, &baud.to_string(), "raw", "-echo", "-hupcl", "min", "0", "time", "1"])
        .status()
        .expect("stty");
    assert!(ok.success(), "stty failed for {port}");
    let f = OpenOptions::new().read(true).write(true).open(port).expect("open port");
    let r = f.try_clone().unwrap();
    (r, f)
}

/// Text the board printed outside frames (boot messages, panics), kept for error reports.
static STRAY: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

pub fn stray_text() -> String {
    let v = STRAY.lock().unwrap();
    String::from_utf8_lossy(&v).chars().filter(|c| !c.is_control() || *c == '\n').collect()
}

pub fn reader(mut port: File, tx: Sender<Msg>) {
    let mut p = Parser::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = match port.read(&mut buf) {
            Ok(n) => n,
            Err(_) => return,
        };
        let at = Instant::now();
        let skipped = p.skipped;
        for &b in &buf[..n] {
            if let Some((t, pl)) = p.push(b) {
                if tx.send(Msg { ty: t, pl: pl.to_vec(), at }).is_err() {
                    return;
                }
            }
        }
        if p.skipped != skipped {
            let mut v = STRAY.lock().unwrap();
            v.extend_from_slice(&buf[..n]);
            let k = v.len().saturating_sub(4096);
            v.drain(..k);
        }
    }
}

pub fn framed(t: u8, payload: &[u8]) -> Vec<u8> {
    let mut f = Vec::new();
    hil::frame(&mut f, t, payload);
    f
}

/// Wait for a message of type `want`; LOG lines are printed, other types are skipped.
pub fn wait(rx: &Receiver<Msg>, want: u8, timeout: Duration) -> Option<Msg> {
    let end = Instant::now() + timeout;
    loop {
        let left = end.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(m) if m.ty == want => return Some(m),
            Ok(m) if m.ty == ty::LOG => println!("board: {}", String::from_utf8_lossy(&m.pl)),
            Ok(_) => {}
            Err(_) => return None,
        }
    }
}

/// One scan as the sensor would send it: per azimuth step, a range for every beam (0 = none).
pub fn ray_scan(lidar: &Lidar, world: &World, pose: Pose2, rng: &mut u32) -> Vec<Vec<u16>> {
    let mut blocks = vec![vec![0u16; lidar.beams_deg.len()]; lidar.n_az()];
    lidar.scan_rays(world, pose, rng, |b, k, t| blocks[k][b] = hil::quantize(t));
    blocks
}

pub fn scan_frames(seq: u16, blocks: &[Vec<u16>], pose: Pose2, v: f32, t: f64, per: usize) -> Vec<Vec<u8>> {
    let n_chunks = blocks.len().div_ceil(per);
    let mut out = Vec::new();
    for (c, part) in blocks.chunks(per).enumerate() {
        let flags = (c == 0) as u8 | (((c + 1 == n_chunks) as u8) << 1);
        let mut w = Wr::default();
        w.u16(seq).u8(flags).u8(part.len() as u8);
        if c == 0 {
            w.f32(pose.x).f32(pose.y).f32(pose.yaw).f32(v).f64(t);
        }
        for (i, b) in part.iter().enumerate() {
            w.u16((c * per + i) as u16);
            for &r in b {
                w.u16(r);
            }
        }
        out.push(framed(ty::SCAN, &w.0));
    }
    out
}

/// Same order of `ingest` calls as the firmware.
pub fn ingest_all(h: &mut Hdm, calib: &Calib, blocks: &[Vec<u16>]) {
    for (k, b) in blocks.iter().enumerate() {
        for (i, &r) in b.iter().enumerate() {
            if r > 0 {
                let (x, y, z) = calib.point(i, k, r);
                h.ingest(x, y, z);
            }
        }
    }
}

pub fn odom_frame(tick: u32, p: Pose2, dt: f32) -> Vec<u8> {
    let mut w = Wr::default();
    w.u32(tick).f32(p.x).f32(p.y).f32(p.yaw).f32(dt);
    framed(ty::ODOM, &w.0)
}

/// Start a scene on the board and send the calibration table. With `params_json`, the
/// board builds the pipeline from those parameters (scene index ignored).
pub fn start(port: &mut File, rx: &Receiver<Msg>, scene_i: u8, params_json: Option<&[u8]>, lidar: &Lidar, calib: &Calib, cores: u8) -> (u32, u32) {
    let mut w = Wr::default();
    let scene = if params_json.is_some() { hil::SCENE_PARAMS } else { scene_i };
    w.u8(scene).u8(lidar.beams_deg.len() as u8).u16(lidar.n_az() as u16).u8((cores >= 2) as u8);
    let start = framed(ty::START, &w.0);
    for attempt in 0..10 {
        if let Some(js) = params_json {
            for (i, part) in js.chunks(1024).enumerate() {
                let mut w = Wr::default();
                w.u16((i * 1024) as u16).u16(js.len() as u16);
                w.0.extend_from_slice(part);
                port.write_all(&framed(ty::PARAMS, &w.0)).unwrap();
            }
        }
        port.write_all(&start).unwrap();
        if let Some(m) = wait(rx, ty::READY, Duration::from_secs(1)) {
            let mut r = Rd::new(&m.pl);
            let (heap, hdm) = (r.u32(), r.u32());
            for (i, part) in calib.sc.chunks(400).enumerate() {
                let mut w = Wr::default();
                w.u16((i * 400) as u16).u16(part.len() as u16);
                for &(s, c) in part {
                    w.f32(s).f32(c);
                }
                port.write_all(&framed(ty::CALIB, &w.0)).unwrap();
            }
            return (heap, hdm);
        }
        println!("no answer from the board (attempt {}); board printed:\n{}", attempt + 1, stray_text());
    }
    panic!("board did not answer START");
}

pub enum Out {
    Odom(Vec<u8>),
    /// A scan part, not to be sent before `due`.
    Chunk { seq: u16, last: bool, due: Instant, bytes: Vec<u8> },
}

/// Odometry goes out at once; scan parts go out at their due time, in order.
pub fn writer(mut port: File, hi: Receiver<Out>, lo: Receiver<Out>, done: Sender<(u16, Instant)>) {
    let mut queue: VecDeque<Out> = Default::default();
    let mut lo_open = true;
    loop {
        while lo_open {
            match lo.try_recv() {
                Ok(o) => queue.push_back(o),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(_) => lo_open = false,
            }
        }
        if let Ok(Out::Odom(b)) = hi.try_recv() {
            port.write_all(&b).unwrap();
            continue;
        }
        let now = Instant::now();
        let wait_for = match queue.front() {
            Some(Out::Chunk { due, .. }) if *due <= now => {
                if let Some(Out::Chunk { seq, last, bytes, .. }) = queue.pop_front() {
                    port.write_all(&bytes).unwrap();
                    if last {
                        let _ = done.send((seq, Instant::now()));
                    }
                }
                continue;
            }
            Some(Out::Chunk { due, .. }) => (*due - now).min(Duration::from_micros(500)),
            _ if !lo_open => return,
            _ => Duration::from_micros(500),
        };
        match hi.recv_timeout(wait_for) {
            Ok(Out::Odom(b)) => port.write_all(&b).unwrap(),
            Ok(_) | Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                if queue.is_empty() && !lo_open {
                    return;
                }
                thread::sleep(wait_for);
            }
        }
    }
}

pub fn pct(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// The board as the robot's node, one run after another (used by `site_dr`, `NODE=hil`).
///
/// - lockstep: every scan and tick waits for the board's answer (no timing effects).
/// - realtime: the caller's loop is paced to the wall clock (`pace`), scan parts are
///   spread over the scan period, and each tick uses the newest command that has arrived,
///   as a motor controller would.
pub struct Board {
    pub realtime: bool,
    pub cores: u8,
    port: File,
    rx: Receiver<Msg>,
    hi: Option<Sender<Out>>,
    lo: Option<Sender<Out>>,
    done_rx: Option<Receiver<(u16, Instant)>>,
    writer: Option<thread::JoinHandle<()>>,
    t0: Instant,
    seq: u16,
    dt: f32,
    period: Duration,
    cmd: (f32, f32, Option<u32>),
    pub last: hil::ScanDone,
    odom_sent: std::collections::HashMap<u32, Instant>,
    scan_sent: std::collections::HashMap<u16, Instant>,
    pub st: BoardStats,
}

#[derive(Default)]
pub struct BoardStats {
    pub rtt: Vec<f64>,
    pub ages: Vec<f64>,
    pub lat: Vec<f64>,
    pub procs: Vec<f64>,
    pub core1: Vec<f64>,
    pub rxs: Vec<f64>,
    pub overruns: u32,
    pub scans: u32,
    pub ticks: u32,
    pub heap: u32,
    pub hdm_bytes: u32,
    pub max_kept: u32,
    /// One line per scan result: seq, n_in, n_kept, rx, proc, core1 (ms), mode, step, heap.
    pub csv: String,
}

impl Board {
    pub fn connect(port: &str, baud: u32, cores: u8, realtime: bool, dt: f32, ticks_per_scan: u32) -> Board {
        let (rd, port) = open(port, baud);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || reader(rd, tx));
        Board {
            realtime,
            cores,
            port,
            rx,
            hi: None,
            lo: None,
            done_rx: None,
            writer: None,
            t0: Instant::now(),
            seq: 0,
            dt,
            period: Duration::from_secs_f32(dt * ticks_per_scan as f32),
            cmd: (0.0, 0.0, None),
            last: Default::default(),
            odom_sent: Default::default(),
            scan_sent: Default::default(),
            st: Default::default(),
        }
    }

    /// New run: send the parameters (JSON) and the calibration table, reset the clock.
    pub fn begin_run(&mut self, params_json: &[u8], lidar: &Lidar, calib: &Calib) {
        // answers left over from the previous run
        while self.rx.recv_timeout(Duration::from_millis(200)).is_ok() {}
        let (heap, hdm_bytes) = start(&mut self.port, &self.rx, 0, Some(params_json), lidar, calib, self.cores);
        self.st = BoardStats { heap, hdm_bytes, ..Default::default() };
        self.seq = 0;
        self.cmd = (0.0, 0.0, None);
        self.last = Default::default();
        self.odom_sent.clear();
        self.scan_sent.clear();
        if self.realtime {
            let (hi_tx, hi_rx) = mpsc::channel();
            let (lo_tx, lo_rx) = mpsc::channel();
            let (done_tx, done_rx) = mpsc::channel();
            let port = self.port.try_clone().unwrap();
            self.writer = Some(thread::spawn(move || writer(port, hi_rx, lo_rx, done_tx)));
            (self.hi, self.lo, self.done_rx) = (Some(hi_tx), Some(lo_tx), Some(done_rx));
        }
        self.t0 = Instant::now();
    }

    fn on_scan_done(&mut self, m: &Msg) -> hil::ScanDone {
        let d = hil::ScanDone::read(&mut Rd::new(&m.pl));
        if let Some(s) = self.scan_sent.remove(&d.seq) {
            self.st.lat.push((m.at - s).as_secs_f64() * 1e3);
        }
        self.st.procs.push(d.proc_us as f64 / 1e3);
        self.st.rxs.push(d.rx_us as f64 / 1e3);
        self.st.core1.push(d.core1_us as f64 / 1e3);
        self.st.max_kept = self.st.max_kept.max(d.n_kept);
        if self.st.csv.is_empty() {
            self.st.csv = "seq,n_in,n_kept,rx_ms,proc_ms,core1_ms,mode,route_step,heap\n".into();
        }
        self.st.csv += &format!(
            "{},{},{},{:.2},{:.2},{:.2},{},{},{}\n",
            d.seq, d.n_in, d.n_kept, d.rx_us as f64 / 1e3, d.proc_us as f64 / 1e3, d.core1_us as f64 / 1e3, d.mode, d.route_step, d.heap_used
        );
        self.st.scans += 1;
        self.last = d;
        d
    }

    /// Everything that came back so far (real time).
    fn drain(&mut self) {
        if let Some(d) = &self.done_rx {
            while let Ok((s, at)) = d.try_recv() {
                self.scan_sent.insert(s, at);
            }
        }
        while let Ok(m) = self.rx.try_recv() {
            match m.ty {
                ty::CMD => {
                    let mut r = Rd::new(&m.pl);
                    let (k, v, w) = (r.u32(), r.f32(), r.f32());
                    if let Some(s) = self.odom_sent.remove(&k) {
                        self.st.rtt.push((m.at - s).as_secs_f64() * 1e3);
                    }
                    if self.cmd.2.is_none_or(|c| k > c) {
                        self.cmd = (v, w, Some(k));
                    }
                }
                ty::SCAN_DONE => {
                    self.on_scan_done(&m);
                }
                ty::LOG => println!("board: {}", String::from_utf8_lossy(&m.pl)),
                _ => {}
            }
        }
    }

    /// Real time: wait until tick `k` is due.
    pub fn pace(&mut self, k: usize) {
        let due = self.t0 + Duration::from_secs_f64(k as f64 * self.dt as f64);
        let now = Instant::now();
        if now < due {
            thread::sleep(due - now);
        } else if now - due > Duration::from_millis(5) {
            self.st.overruns += 1;
        }
    }

    /// Hand a scan to the board. Lockstep: returns the board's result for it. Real time:
    /// the parts are queued over the scan period; returns the newest result so far.
    pub fn scan(&mut self, blocks: &[Vec<u16>], pose: Pose2, v: f32, t: f64) -> hil::ScanDone {
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1);
        if !self.realtime {
            for f in scan_frames(seq, blocks, pose, v, t, 32) {
                self.port.write_all(&f).unwrap();
            }
            let sent = Instant::now();
            self.scan_sent.insert(seq, sent);
            loop {
                let m = wait(&self.rx, ty::SCAN_DONE, Duration::from_secs(3))
                    .unwrap_or_else(|| panic!("no SCAN_DONE; board printed:\n{}", stray_text()));
                let d = self.on_scan_done(&m);
                if d.seq == seq {
                    return d;
                }
            }
        }
        let frames = scan_frames(seq, blocks, pose, v, t, 10);
        let n = frames.len();
        let start = Instant::now();
        let lo = self.lo.as_ref().unwrap();
        for (i, f) in frames.into_iter().enumerate() {
            let due = start + self.period.mul_f64(i as f64 / n as f64);
            lo.send(Out::Chunk { seq, last: i + 1 == n, due, bytes: f }).unwrap();
        }
        self.drain();
        self.last
    }

    /// Odometry for tick `k`; returns the command to drive with now.
    pub fn tick(&mut self, k: u32, odo: Pose2) -> (u32, f32, f32) {
        if !self.realtime {
            self.port.write_all(&odom_frame(k, odo, self.dt)).unwrap();
            let s = Instant::now();
            let m = wait(&self.rx, ty::CMD, Duration::from_secs(1)).unwrap_or_else(|| panic!("no CMD; board printed:\n{}", stray_text()));
            self.st.rtt.push((m.at - s).as_secs_f64() * 1e3);
            self.st.ticks += 1;
            let mut r = Rd::new(&m.pl);
            return (r.u32(), r.f32(), r.f32());
        }
        self.drain();
        let (v, w, c) = self.cmd;
        if let Some(c) = c {
            self.st.ages.push(k.saturating_sub(c + 1) as f64);
        }
        self.odom_sent.insert(k, Instant::now());
        self.hi.as_ref().unwrap().send(Out::Odom(odom_frame(k, odo, self.dt))).unwrap();
        self.st.ticks += 1;
        (c.unwrap_or(0), v, w)
    }

    /// End of a run: stop the writer, ask for the corrected pose and learnt scale.
    pub fn end_run(&mut self) -> (Pose2, f32) {
        if self.realtime {
            (self.hi, self.lo) = (None, None);
            if let Some(w) = self.writer.take() {
                let _ = w.join();
            }
            let end = Instant::now() + Duration::from_millis(300);
            while let Some(m) = wait(&self.rx, ty::SCAN_DONE, end.saturating_duration_since(Instant::now())) {
                self.on_scan_done(&m);
            }
        }
        self.port.write_all(&framed(ty::QUERY, &[])).unwrap();
        let m = wait(&self.rx, ty::STATE, Duration::from_secs(2)).unwrap_or_else(|| panic!("no STATE; board printed:\n{}", stray_text()));
        let mut r = Rd::new(&m.pl);
        (Pose2::new(r.f32(), r.f32(), r.f32()), r.f32())
    }

    pub fn summary(&mut self) -> String {
        let s = &mut self.st;
        let stale = s.ages.iter().filter(|&&a| a >= 1.0).count();
        format!(
            "{} core(s) {}: scans answered {} ticks {} | board heap {} B, Hdm {} B, most points kept {} | PC tick overruns {}\n\
             odometry -> command {:.2} ms median / {:.2} p99 / {:.2} max | command age at use median {:.0} max {:.0} ticks, {:.1}% older than the previous tick\n\
             scan: board receive {:.1} ms median, last part -> result on board {:.1} median / {:.1} max (core 1 {:.1} median), last part sent -> result at PC {:.1} median / {:.1} max\n\
             ring max {} B, lost {} B",
            self.cores,
            if self.realtime { "realtime" } else { "lockstep" },
            s.scans,
            s.ticks,
            s.heap,
            s.hdm_bytes,
            s.max_kept,
            s.overruns,
            pct(&mut s.rtt.clone(), 0.5),
            pct(&mut s.rtt.clone(), 0.99),
            pct(&mut s.rtt, 1.0),
            pct(&mut s.ages.clone(), 0.5),
            pct(&mut s.ages.clone(), 1.0),
            100.0 * stale as f64 / s.ages.len().max(1) as f64,
            pct(&mut s.rxs, 0.5),
            pct(&mut s.procs.clone(), 0.5),
            pct(&mut s.procs, 1.0),
            pct(&mut s.core1, 0.5),
            pct(&mut s.lat.clone(), 0.5),
            pct(&mut s.lat, 1.0),
            self.last.ring_max,
            self.last.ring_lost
        )
    }
}
