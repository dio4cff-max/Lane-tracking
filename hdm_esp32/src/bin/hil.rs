//! Hardware-in-the-loop: the PC simulates the world, the LiDAR and the robot; this board runs
//! the `hdm_core` pipeline on what arrives over UART and sends drive commands back.
//!
//! - LiDAR data arrives as azimuth blocks of ranges (see `hdm_core::hil`), odometry at 50 Hz.
//! - A UART receive interrupt copies bytes into a 16 KB ring, so data keeps arriving while
//!   a scan is being processed.
//! - **One core** (START flag 0): core 0 does everything; odometry waits while
//!   `process_scan` runs.
//! - **Two cores** (START flag 1): core 1 runs the heavy perception stages
//!   (`Front::perceive`: denoise … low-obstacle memory); core 0 keeps answering odometry
//!   and runs the light rest (`scan_finish`). Parts of the next scan that arrive meanwhile
//!   wait in a pending buffer until the perception buffers are back.
//! - The parameters come from a built-in test scene, or as JSON from the PC (`PARAMS`,
//!   e.g. the hospital route of `site_dr`, whose route differs from run to run).
//! - The OLED shows link and timing figures, redrawn every 2 s.
//!
//! Host: `cargo run --release --example hil_host` in `hdm_core`.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::{boxed::Box, format, vec::Vec};
use alloc::collections::VecDeque;
use core::{
    cell::RefCell,
    ptr::addr_of_mut,
    sync::atomic::{AtomicBool, Ordering},
};

use critical_section::Mutex;
use embedded_graphics::{
    mono_font::{MonoTextStyle, ascii::FONT_5X8},
    pixelcolor::BinaryColor,
    prelude::*,
    text::{Baseline, Text},
};
use esp_backtrace as _;
use esp_hal::{
    Blocking,
    clock::CpuClock,
    delay::Delay,
    gpio::{Level, Output, OutputConfig},
    handler, main,
    spi::{
        Mode,
        master::{Config as SpiConfig, Spi},
    },
    system::{CpuControl, Stack},
    time::{Instant, Rate},
    uart::{Config as UartConfig, RxConfig, Uart, UartInterrupt},
};
use hdm_core::{
    Hdm, Params, Pose2,
    hil::{self, Calib, Parser, Rd, ScanDone, Wr, ty},
    pipeline::{Front, ScanCtx},
    sim::scenarios,
};
use ssd1306::{Ssd1306, prelude::*};

esp_bootloader_esp_idf::esp_app_desc!();

/// Link speed. The CH343 bridge on the board and the ESP32-S3 UART both handle it.
const BAUD: u32 = 3_000_000;
const RING: usize = 16 * 1024;
/// Finest LiDAR setting accepted (360 = 1 deg steps, about 4.4k points per scan).
const MAX_AZ: usize = 360;
/// Point buffers sized for 1 deg scans; frees about 100 KB against the default 8192.
const MAX_POINTS: usize = 5 * 1024;
/// Scan parts that arrive while core 1 has the perception buffers.
const PENDING_MAX: usize = 16 * 1024;

fn micros() -> u64 {
    Instant::now().duration_since_epoch().as_micros()
}

struct Ring {
    buf: [u8; RING],
    head: usize,
    tail: usize,
    max: usize,
    lost: u32,
    errors: u32,
}

impl Ring {
    fn len(&self) -> usize {
        (self.head + RING - self.tail) % RING
    }
    fn push(&mut self, data: &[u8]) {
        for &b in data {
            if self.len() == RING - 1 {
                self.lost += 1;
                continue;
            }
            self.buf[self.head] = b;
            self.head = (self.head + 1) % RING;
        }
        self.max = self.max.max(self.len());
    }
    fn pop(&mut self, out: &mut [u8]) -> usize {
        let mut n = 0;
        while n < out.len() && self.tail != self.head {
            out[n] = self.buf[self.tail];
            self.tail = (self.tail + 1) % RING;
            n += 1;
        }
        n
    }
}

static SERIAL: Mutex<RefCell<Option<Uart<'static, Blocking>>>> = Mutex::new(RefCell::new(None));
static RX: Mutex<RefCell<Ring>> =
    Mutex::new(RefCell::new(Ring { buf: [0; RING], head: 0, tail: 0, max: 0, lost: 0, errors: 0 }));

#[handler]
fn uart_isr() {
    critical_section::with(|cs| {
        let mut s = SERIAL.borrow_ref_mut(cs);
        let Some(u) = s.as_mut() else { return };
        let mut ring = RX.borrow_ref_mut(cs);
        let mut tmp = [0u8; 128];
        loop {
            match u.read_buffered(&mut tmp) {
                Ok(0) => break,
                Ok(n) => ring.push(&tmp[..n]),
                Err(_) => {
                    ring.errors += 1;
                    break;
                }
            }
        }
        u.clear_interrupts(UartInterrupt::RxFifoFull | UartInterrupt::RxTimeout);
    });
}

fn send(ty: u8, payload: &[u8]) {
    let mut f = Vec::with_capacity(payload.len() + 7);
    hil::frame(&mut f, ty, payload);
    let mut d = &f[..];
    while !d.is_empty() {
        let n = critical_section::with(|cs| SERIAL.borrow_ref_mut(cs).as_mut().map(|u| u.write(d).unwrap_or(0)).unwrap_or(0));
        d = &d[n..];
    }
}

fn heap_used() -> usize {
    esp_alloc::HEAP.stats().current_usage
}

/// Work handed to core 1, and its answer.
struct Job {
    front: Front,
    params: &'static Params,
    pose: Pose2,
    t: f64,
}
static JOB: Mutex<RefCell<Option<Job>>> = Mutex::new(RefCell::new(None));
static DONE: Mutex<RefCell<Option<(Front, u32)>>> = Mutex::new(RefCell::new(None));
static JOB_READY: AtomicBool = AtomicBool::new(false);
static JOB_DONE: AtomicBool = AtomicBool::new(false);
static mut CORE1_STACK: Stack<{ 16 * 1024 }> = Stack::new();

/// Idle wait of core 1. In internal RAM: spinning in code fetched from flash shares the
/// instruction cache with core 0 and slowed it by about 12%.
#[esp_hal::ram]
fn wait_for_job() {
    while !JOB_READY.load(Ordering::Acquire) {
        core::hint::spin_loop();
    }
}

fn core1_loop() {
    loop {
        wait_for_job();
        let job = critical_section::with(|cs| JOB.borrow_ref_mut(cs).take());
        JOB_READY.store(false, Ordering::Release);
        if let Some(mut j) = job {
            let t0 = micros();
            j.front.perceive(j.params, j.pose, j.t);
            let us = (micros() - t0) as u32;
            critical_section::with(|cs| DONE.borrow_ref_mut(cs).replace((j.front, us)));
            JOB_DONE.store(true, Ordering::Release);
        }
    }
}

fn take_done() -> Option<(Front, u32)> {
    if !JOB_DONE.load(Ordering::Acquire) {
        return None;
    }
    JOB_DONE.store(false, Ordering::Release);
    critical_section::with(|cs| DONE.borrow_ref_mut(cs).take())
}

/// The scan being received.
#[derive(Default)]
struct ScanIn {
    seq: u16,
    pose: Pose2,
    v: f32,
    t: f64,
    t_first: u64,
    active: bool,
}

/// A scan whose perception runs on core 1.
struct InFlight {
    ctx: ScanCtx,
    seq: u16,
    v: f32,
    t: f64,
    rx_us: u32,
    t_begin: u64,
}

#[derive(Default)]
struct Stats {
    scans: u32,
    ticks: u32,
    proc_sum: u64,
    proc_max: u64,
    pending_max: usize,
    pending_lost: u32,
}

struct Board {
    scenes: &'static [scenarios::Scene],
    scene_i: usize,
    /// Parameters in use (a scene's, or `custom` ones from the PC, leaked while in use
    /// because core 1 borrows them).
    params: &'static Params,
    custom: bool,
    json: Vec<u8>,
    dual: bool,
    hdm: Option<Hdm>,
    calib: Calib,
    scan: ScanIn,
    inflight: Option<InFlight>,
    pending: VecDeque<Vec<u8>>,
    pending_bytes: usize,
    st: Stats,
}

impl Board {
    fn ring_stats() -> (u32, u32, u32) {
        critical_section::with(|cs| {
            let ring = RX.borrow_ref(cs);
            (ring.max as u32, ring.lost, ring.errors)
        })
    }

    fn reply_scan(&mut self, seq: u16, rx_us: u32, total_us: u64, core1_us: u32) {
        let out = self.hdm.as_ref().unwrap().last_output();
        let (ring_max, lost, _) = Self::ring_stats();
        let d = ScanDone {
            seq,
            n_in: out.n_in as u32,
            n_kept: out.n_kept as u32,
            rx_us,
            proc_us: total_us as u32,
            lane_state: out.lane.state as u8,
            mode: out.mode as u8,
            offset: out.lane.offset,
            heap_used: heap_used() as u32,
            ring_max,
            ring_lost: lost + self.st.pending_lost,
            core1_us,
            route_step: out.route_step.min(255) as u8,
        };
        let mut w = Wr::default();
        d.write(&mut w);
        send(ty::SCAN_DONE, &w.0);
        self.st.scans += 1;
        self.st.proc_sum += total_us;
        self.st.proc_max = self.st.proc_max.max(total_us);
    }

    /// Wait for core 1 and take the perception buffers back (before a restart).
    fn recall_front(&mut self) {
        if self.inflight.take().is_some() {
            loop {
                if let Some((f, _)) = take_done() {
                    if let Some(h) = self.hdm.as_mut() {
                        h.put_front(f);
                    }
                    break;
                }
            }
        }
    }

    /// Finish a scan still on core 1 (so the state asked for is current).
    fn recall_front_and_finish(&mut self) {
        while self.inflight.is_some() {
            self.poll_core1();
        }
    }

    fn start(&mut self, r: &mut Rd) {
        self.recall_front();
        let scene_i = r.u8() as usize;
        let n_beams = r.u8() as usize;
        let n_az = r.u16() as usize;
        let dual = r.u8() != 0;
        if n_az > MAX_AZ {
            send(ty::LOG, format!("refused: {} azimuth steps > {} (point buffers); use 1.0 deg or coarser", n_az, MAX_AZ).as_bytes());
            return;
        }
        self.dual = dual;
        drop(self.hdm.take()); // free the old pipeline first: two do not fit in RAM
        let custom = if scene_i == hil::SCENE_PARAMS as usize {
            match serde_json::from_slice::<Params>(&self.json) {
                Ok(p) => Some(p),
                Err(e) => {
                    send(ty::LOG, format!("bad PARAMS ({} B): {}", self.json.len(), e).as_bytes());
                    return;
                }
            }
        } else {
            self.scene_i = scene_i.min(self.scenes.len() - 1);
            None
        };
        // core 1 is idle (recall_front), so the old parameters can go
        if self.custom {
            // SAFETY: came from Box::leak below and nothing borrows it any more
            drop(unsafe { Box::from_raw(self.params as *const Params as *mut Params) });
        }
        self.custom = custom.is_some();
        self.params = match custom {
            Some(p) => Box::leak(Box::new(p)),
            None => &self.scenes[self.scene_i].params,
        };
        self.calib = Calib { n_beams, sc: Vec::new() };
        self.calib.sc.reserve_exact(n_beams + n_az);
        let h0 = heap_used();
        self.hdm = match Hdm::with_capacity(self.params.clone(), MAX_POINTS) {
            Ok(h) => Some(h),
            Err(e) => {
                send(ty::LOG, format!("params rejected: {e}").as_bytes());
                return;
            }
        };
        let hb = heap_used() - h0;
        self.scan = ScanIn::default();
        self.pending.clear();
        self.pending_bytes = 0;
        self.st = Stats::default();
        critical_section::with(|cs| {
            let mut ring = RX.borrow_ref_mut(cs);
            (ring.max, ring.lost, ring.errors) = (0, 0, 0);
        });
        let mut w = Wr::default();
        w.u32(heap_used() as u32).u32(hb as u32);
        send(ty::READY, &w.0);
        send(ty::LOG, format!("{} on {} core(s), Hdm {} B", self.name(), if dual { 2 } else { 1 }, hb).as_bytes());
    }

    fn name(&self) -> &str {
        if self.custom { "params from PC" } else { self.scenes[self.scene_i].name }
    }

    /// Part of the JSON parameters.
    fn params_part(&mut self, r: &mut Rd) {
        let off = r.u16() as usize;
        let total = r.u16() as usize;
        let data = r.rest();
        if off == 0 {
            self.json.clear();
        }
        if self.json.len() == off && off + data.len() <= total {
            self.json.extend_from_slice(data);
        }
    }

    /// End-of-run state: corrected pose and learnt odometry scale.
    fn query(&mut self) {
        let Some(h) = self.hdm.as_ref() else { return };
        let p = h.corrected_pose();
        let mut w = Wr::default();
        w.f32(p.x).f32(p.y).f32(p.yaw).f32(h.out_k());
        send(ty::STATE, &w.0);
    }

    /// One scan part; the perception buffers must be here.
    fn scan_part(&mut self, pl: &[u8]) {
        let Some(h) = self.hdm.as_mut() else { return };
        let mut r = Rd::new(pl);
        let seq = r.u16();
        let flags = r.u8();
        let n_blocks = r.u8() as usize;
        if flags & 1 != 0 {
            let (x, y, yaw, v) = (r.f32(), r.f32(), r.f32(), r.f32());
            let t = r.f64();
            self.scan = ScanIn { seq, pose: Pose2::new(x, y, yaw), v, t, t_first: micros(), active: true };
            h.begin_scan(v);
        }
        if !self.scan.active || seq != self.scan.seq {
            return; // a part of a scan whose start was lost
        }
        for _ in 0..n_blocks {
            let k = r.u16() as usize;
            for b in 0..self.calib.n_beams {
                let range = r.u16();
                if range > 0 {
                    let (x, y, z) = self.calib.point(b, k, range);
                    h.ingest(x, y, z);
                }
            }
        }
        if flags & 2 == 0 {
            return;
        }
        let rx_us = (micros() - self.scan.t_first) as u32;
        self.scan.active = false;
        let (pose, v, t) = (self.scan.pose, self.scan.v, self.scan.t);
        let t_begin = micros();
        if !self.dual {
            h.process_scan(pose, v, t);
            self.reply_scan(seq, rx_us, micros() - t_begin, 0);
            return;
        }
        let ctx = h.scan_begin(pose, t);
        let front = h.take_front().expect("front");
        let params: &'static Params = self.params;
        critical_section::with(|cs| JOB.borrow_ref_mut(cs).replace(Job { front, params, pose: ctx.pose(), t }));
        JOB_READY.store(true, Ordering::Release);
        self.inflight = Some(InFlight { ctx, seq, v, t, rx_us, t_begin });
    }

    /// A scan part from the link: now, or later if core 1 has the buffers.
    fn scan_frame(&mut self, pl: &[u8]) {
        if self.inflight.is_none() && self.pending.is_empty() {
            self.scan_part(pl);
            return;
        }
        if self.pending_bytes + pl.len() > PENDING_MAX {
            self.st.pending_lost += pl.len() as u32;
            return;
        }
        self.pending_bytes += pl.len();
        self.pending.push_back(pl.to_vec());
        self.st.pending_max = self.st.pending_max.max(self.pending_bytes);
    }

    /// Core 1 finished: finish the scan here, then catch up with waiting parts.
    fn poll_core1(&mut self) {
        if self.inflight.is_none() {
            return;
        }
        let Some((front, core1_us)) = take_done() else { return };
        let f = self.inflight.take().unwrap();
        let h = self.hdm.as_mut().unwrap();
        h.put_front(front);
        h.scan_finish(f.ctx, f.v, f.t);
        self.reply_scan(f.seq, f.rx_us, micros() - f.t_begin, core1_us);
        while self.inflight.is_none() {
            let Some(pl) = self.pending.pop_front() else { break };
            self.pending_bytes -= pl.len();
            self.scan_part(&pl);
        }
    }

    fn odom(&mut self, r: &mut Rd) {
        let Some(h) = self.hdm.as_mut() else { return };
        let tick = r.u32();
        let (x, y, yaw, dt) = (r.f32(), r.f32(), r.f32(), r.f32());
        let t0 = micros();
        let cmd = h.control_tick(Pose2::new(x, y, yaw), dt);
        let us = (micros() - t0) as u32;
        let mut w = Wr::default();
        w.u32(tick).f32(cmd.v).f32(cmd.w).u32(us);
        send(ty::CMD, &w.0);
        self.st.ticks += 1;
    }
}

#[main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    esp_alloc::heap_allocator!(#[esp_hal::ram(reclaimed)] size: 73744);
    esp_alloc::heap_allocator!(size: 260 * 1024);
    hdm_core::clock::set_micros(micros);

    // ---- second core: perception jobs
    let mut cpu = CpuControl::new(p.CPU_CTRL);
    let _core1 = cpu
        .start_app_core(unsafe { &mut *addr_of_mut!(CORE1_STACK) }, core1_loop)
        .expect("start core 1");

    // ---- OLED (status only)
    let mut rst = Output::new(p.GPIO14, Level::Low, OutputConfig::default());
    Delay::new().delay_millis(10);
    rst.set_high();
    Delay::new().delay_millis(20);
    let spi = Spi::new(p.SPI2, SpiConfig::default().with_frequency(Rate::from_mhz(8)).with_mode(Mode::_0))
        .expect("SPI config")
        .with_sck(p.GPIO12)
        .with_mosi(p.GPIO11);
    let cs = Output::new(p.GPIO10, Level::High, OutputConfig::default());
    let dc = Output::new(p.GPIO9, Level::Low, OutputConfig::default());
    let dev = embedded_hal_bus::spi::ExclusiveDevice::new_no_delay(spi, cs).expect("SPI device");
    let mut display =
        Ssd1306::new(SPIInterface::new(dev, dc), DisplaySize128x64, DisplayRotation::Rotate0).into_buffered_graphics_mode();
    let _ = display.init();
    let style = MonoTextStyle::new(&FONT_5X8, BinaryColor::On);
    let mut draw = |text: &str| {
        display.clear_buffer();
        let _ = Text::with_baseline(text, Point::new(0, 0), style, Baseline::Top).draw(&mut display);
        let _ = display.flush();
    };
    draw(&format!("HIL over UART\n{} baud\nwaiting for PC...", BAUD));

    // ---- UART0 (the USB bridge), receive by interrupt into the ring
    let cfg = UartConfig::default()
        .with_baudrate(BAUD)
        .with_rx(RxConfig::default().with_fifo_full_threshold(64).with_timeout(10));
    let mut uart = Uart::new(p.UART0, cfg).expect("UART").with_tx(p.GPIO43).with_rx(p.GPIO44);
    uart.set_interrupt_handler(uart_isr);
    critical_section::with(|cs| {
        uart.listen(UartInterrupt::RxFifoFull | UartInterrupt::RxTimeout);
        SERIAL.borrow_ref_mut(cs).replace(uart);
    });
    send(ty::LOG, format!("hdm_esp32 hil ready, {} baud, 2 cores", BAUD).as_bytes());

    let scenes: &'static [scenarios::Scene] = Vec::leak(scenarios::all());
    let mut b = Board {
        scenes,
        scene_i: 0,
        params: &scenes[0].params,
        custom: false,
        json: Vec::new(),
        dual: false,
        hdm: None,
        calib: Calib::default(),
        scan: ScanIn::default(),
        inflight: None,
        pending: VecDeque::new(),
        pending_bytes: 0,
        st: Stats::default(),
    };
    let mut parser = Parser::new();
    let mut last_draw = micros();
    let mut chunk = [0u8; 256];

    loop {
        b.poll_core1();
        let n = critical_section::with(|cs| RX.borrow_ref_mut(cs).pop(&mut chunk));
        for &byte in &chunk[..n] {
            let Some((t, pl)) = parser.push(byte) else { continue };
            let mut r = Rd::new(pl);
            match t {
                ty::START => b.start(&mut r),
                ty::CALIB => {
                    let first = r.u16() as usize;
                    let count = r.u16() as usize;
                    b.calib.sc.truncate(first);
                    for _ in 0..count {
                        let s = r.f32();
                        let c = r.f32();
                        b.calib.sc.push((s, c));
                    }
                }
                ty::SCAN => b.scan_frame(pl),
                ty::ODOM => b.odom(&mut r),
                ty::PARAMS => b.params_part(&mut r),
                ty::QUERY => {
                    b.recall_front_and_finish();
                    b.query();
                }
                _ => {}
            }
            b.poll_core1();
        }

        // ---- status on the OLED every 2 s (about 3 ms; the ring keeps receiving)
        if micros() - last_draw > 2_000_000 {
            last_draw = micros();
            let (ring_max, lost, errs) = Board::ring_stats();
            let mean = if b.st.scans > 0 { b.st.proc_sum as f32 / b.st.scans as f32 / 1000.0 } else { 0.0 };
            draw(&format!(
                "HIL {} core(s)\n{}\nscans {} ticks {}\nscan {:.1} max {:.1} ms\nring {} pend {} B\nlost {} err {} crc {}\nheap {} B",
                if b.dual { 2 } else { 1 },
                b.name(),
                b.st.scans,
                b.st.ticks,
                mean,
                b.st.proc_max as f32 / 1000.0,
                ring_max,
                b.st.pending_max,
                lost + b.st.pending_lost,
                errs,
                parser.crc_errors,
                heap_used()
            ));
        }
    }
}
