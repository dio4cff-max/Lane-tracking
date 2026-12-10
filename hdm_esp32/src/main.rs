//! hdm_core on an ESP32-S3, in closed loop with the simulated LiDAR, lane view on the OLED.
//!
//! Everything runs on the chip: the ray-cast LiDAR (16 beams, 0.4° steps, as in the paper),
//! the full `hdm_core` pipeline (built `no_std`) and the robot. The OLED shows what the
//! robot "sees" of its lane; the serial port prints timing and memory once a second.
//!
//! Wiring (SPI OLED, buttons to GND):
//!   SCK 12 · MOSI 11 · CS 10 · DC 9 · RES 14 · UP 4 · DOWN 5 · LEFT 6 · RIGHT 7 · OK 15 · BACK 16
//! Buttons: LEFT/RIGHT scene · OK restart · BACK pause · UP/DOWN zoom.
#![no_std]
#![no_main]

extern crate alloc;

use alloc::{format, vec::Vec};

use embedded_graphics::{
    mono_font::{MonoTextStyle, ascii::FONT_5X8},
    pixelcolor::BinaryColor,
    prelude::*,
    primitives::{Line as GLine, PrimitiveStyle, Rectangle},
    text::{Baseline, Text},
};
use esp_backtrace as _;
use esp_hal::{
    clock::CpuClock,
    delay::Delay,
    gpio::{Input, InputConfig, Level, Output, OutputConfig, Pull},
    main,
    spi::{
        Mode,
        master::{Config as SpiConfig, Spi},
    },
    time::{Instant, Rate},
};
use esp_println::println;
use hdm_core::{
    Hdm, Pose2,
    fmath::F32Ext,
    lane_view::LaneState,
    sim::{Lidar, scenarios},
    types::wrap_angle,
};
use ssd1306::{Ssd1306, prelude::*};

esp_bootloader_esp_idf::esp_app_desc!();

fn micros() -> u64 {
    Instant::now().duration_since_epoch().as_micros()
}

/// One scene being driven.
struct Run {
    idx: usize,
    hdm: Hdm,
    pose: Pose2,
    v: f32,
    t: f32,
}

fn start(idx: usize, scenes: &[scenarios::Scene]) -> Run {
    let s = &scenes[idx];
    let hdm = Hdm::new(s.params.clone()).expect("params");
    println!("== scene {} ({}/{})", s.name, idx + 1, scenes.len());
    Run { idx, hdm, pose: s.start, v: 0.0, t: 0.0 }
}

/// LiDAR azimuth steps tried (degrees): 0.4 is the paper's 16-beam model, 2.0 is close to
/// the point rate of a low-cost UART LiDAR.
const AZ_RES: [f32; 3] = [0.4, 1.0, 2.0];
const BENCH_SCANS: usize = 40;

/// Mirror of `hdm_core/examples/mcu_check.rs`: prints one line to compare with the PC.
fn bench(name: &str, az: f32) {
    let scene = scenarios::all().into_iter().find(|s| s.name == name).unwrap();
    let lidar = Lidar { az_res_deg: az, ..Lidar::default() };
    let h0 = esp_alloc::HEAP.stats().current_usage;
    let mut hdm = Hdm::new(scene.params.clone()).unwrap();
    let h_new = esp_alloc::HEAP.stats().current_usage - h0;
    let mut n_obs = 0usize;
    let (mut pose, mut v, mut t, mut rng) = (scene.start, 0.0f32, 0.0f32, 0x1234_5678u32);
    let (mut proc, mut stages, mut n_in, mut n_kept, mut scan_us, mut peak) = (0.0f32, [0.0f32; 8], 0usize, 0usize, 0u64, 0usize);
    let mut ray_us = 0u64;
    for _ in 0..BENCH_SCANS {
        // ingest alone: points from the ray caster are first counted (ray cost), then fed
        let t0 = micros();
        let mut r2 = rng;
        let mut sink = 0.0f32;
        lidar.scan_each(&scene.world, pose, &mut r2, |q| sink += q.x + q.y + q.z);
        ray_us += micros() - t0;
        core::hint::black_box(sink);
        let t0 = micros();
        hdm.begin_scan(v);
        lidar.scan_each(&scene.world, pose, &mut rng, |q| hdm.ingest(q.x, q.y, q.z));
        scan_us += micros() - t0;
        let out = hdm.process_scan(pose, v, t as f64);
        proc += out.proc_ms;
        for i in 0..8 {
            stages[i] += out.stage_ms[i];
        }
        n_in += out.n_in;
        n_kept += out.n_kept;
        n_obs = n_obs.max(out.n_obs);
        peak = peak.max(esp_alloc::HEAP.stats().current_usage);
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
    let n = BENCH_SCANS as f32;
    let ingest_ms = (scan_us as f32 - ray_us as f32) / n / 1000.0;
    println!(
        "BENCH {} az={:.1} pts_in={} kept={} | x={:.3} y={:+.4} yaw={:+.4} v={:.3} lane={:?} off={:+.3} | process_scan {:.3} ms | stages {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} | ingest {:.2} ms raycast {:.1} ms | obs max {} | Hdm::new {} B, heap peak {} B",
        name,
        az,
        n_in / BENCH_SCANS,
        n_kept / BENCH_SCANS,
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
        ingest_ms,
        ray_us as f32 / n / 1000.0,
        n_obs,
        h_new,
        peak
    );
}

fn state_name(s: LaneState) -> &'static str {
    match s {
        LaneState::Unknown => "UNKNOWN",
        LaneState::InLane => "IN LANE",
        LaneState::NearEdge => "NEAR EDGE",
        LaneState::NearDivider => "NEAR DIV",
        LaneState::OutOfLane => "OUT!",
        LaneState::Passing => "PASSING",
    }
}

/// Running max / mean of a timing in microseconds, reset every report.
#[derive(Default, Clone, Copy)]
struct Stat {
    n: u32,
    sum: u64,
    max: u64,
}

impl Stat {
    fn add(&mut self, us: u64) {
        self.n += 1;
        self.sum += us;
        self.max = self.max.max(us);
    }
    fn mean_ms(&self) -> f32 {
        if self.n == 0 { 0.0 } else { self.sum as f32 / self.n as f32 / 1000.0 }
    }
    fn max_ms(&self) -> f32 {
        self.max as f32 / 1000.0
    }
}

#[allow(clippy::large_stack_frames)]
#[main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    // Heap: the RAM the bootloader used, plus a block of main RAM. No PSRAM on this chip.
    esp_alloc::heap_allocator!(#[esp_hal::ram(reclaimed)] size: 73744);
    esp_alloc::heap_allocator!(size: 300 * 1024);
    hdm_core::clock::set_micros(micros);
    println!("hdm_esp32: hdm_core no_std on ESP32-S3 @ 240 MHz");

    // ---- buttons: UP DOWN LEFT RIGHT OK BACK
    let pu = InputConfig::default().with_pull(Pull::Up);
    let keys = [
        Input::new(p.GPIO4, pu),
        Input::new(p.GPIO5, pu),
        Input::new(p.GPIO6, pu),
        Input::new(p.GPIO7, pu),
        Input::new(p.GPIO15, pu),
        Input::new(p.GPIO16, pu),
    ];
    let mut was = [false; 6];

    // ---- OLED (SSD1306-compatible, SPI)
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
    if let Err(e) = display.init() {
        println!("display init failed: {:?}", e);
    }

    // ---- boot benchmark: same runs as `cargo run --example mcu_check` on the PC
    {
        let style = MonoTextStyle::new(&FONT_5X8, BinaryColor::On);
        display.clear_buffer();
        let _ = Text::with_baseline("hdm_core no_std\nESP32-S3 benchmark\n\nrunning...", Point::new(0, 0), style, Baseline::Top)
            .draw(&mut display);
        let _ = display.flush();
        for name in ["straight", "parked_cart"] {
            for &az in &AZ_RES {
                bench(name, az);
            }
        }
        println!("bench done, heap now {} B", esp_alloc::HEAP.stats().current_usage);
    }

    let heap0 = esp_alloc::HEAP.stats().current_usage;
    let scenes: Vec<scenarios::Scene> = scenarios::all();
    let mut az_i = 0usize;
    let mut lidar = Lidar { az_res_deg: AZ_RES[az_i], ..Lidar::default() };
    println!(
        "lidar {} beams x {} az = {} rays/scan; scenes use {} B heap",
        lidar.beams_deg.len(),
        (2.0 * lidar.az_half_span_deg / lidar.az_res_deg) as u32,
        lidar.beams_deg.len() as u32 * (2.0 * lidar.az_half_span_deg / lidar.az_res_deg) as u32,
        esp_alloc::HEAP.stats().current_usage - heap0
    );
    let mut run = start(2, &scenes); // begin with the parked cart
    let mut rng = 0x1234_5678u32;
    let mut paused = false;
    let mut scale = 5.0f32; // px per metre
    let (mut st_ray, mut st_scan, mut st_proc, mut st_ctl, mut st_draw) =
        (Stat::default(), Stat::default(), Stat::default(), Stat::default(), Stat::default());
    let mut scans = 0u32;
    let mut heap_peak = 0usize;
    let (mut stage_sum, mut stage_n) = ([0.0f32; 8], 0u32);
    let mut last_report = micros();
    let style = MonoTextStyle::new(&FONT_5X8, BinaryColor::On);
    let on = PrimitiveStyle::with_stroke(BinaryColor::On, 1);

    loop {
        // ---- buttons (edge on press)
        let now: [bool; 6] = core::array::from_fn(|i| keys[i].is_low());
        let pressed: [bool; 6] = core::array::from_fn(|i| now[i] && !was[i]);
        was = now;
        if pressed[0] {
            scale = (scale * 1.5).min(16.0);
        }
        if pressed[1] {
            scale = (scale / 1.5).max(2.0);
        }
        if pressed[2] {
run = {
                let i = (run.idx + scenes.len() - 1) % scenes.len();
                drop(run); // free the old pipeline first: two do not fit in RAM
                start(i, &scenes)
            };
        }
        if pressed[3] {
run = {
                let i = (run.idx + 1) % scenes.len();
                drop(run); // free the old pipeline first: two do not fit in RAM
                start(i, &scenes)
            };
        }
        if pressed[4] {
            // OK: next LiDAR density (0.4° / 1° / 2° azimuth steps), restart the scene
            az_i = (az_i + 1) % AZ_RES.len();
            lidar = Lidar { az_res_deg: AZ_RES[az_i], ..Lidar::default() };
            println!("lidar azimuth step {:.1} deg", lidar.az_res_deg);
run = {
                let i = run.idx;
                drop(run); // free the old pipeline first: two do not fit in RAM
                start(i, &scenes)
            };
        }
        if pressed[5] {
            paused = !paused;
        }

        let scene = &scenes[run.idx];
        if !paused {
            // ---- one LiDAR scan (10 Hz in simulated time) + 5 control ticks (50 Hz)
            // Ray casting is the simulator, not the robot: timed alone every 10th scan.
            if scans.is_multiple_of(10) {
                let t0 = micros();
                let mut n = 0u32;
                lidar.scan_each(&scene.world, run.pose, &mut rng.clone(), |_| n += 1);
                st_ray.add(micros() - t0);
            }
            let t0 = micros();
            run.hdm.begin_scan(run.v);
            let hdm = &mut run.hdm;
            lidar.scan_each(&scene.world, run.pose, &mut rng, |q| hdm.ingest(q.x, q.y, q.z));
            st_scan.add(micros() - t0);
            let t0 = micros();
            run.hdm.process_scan(run.pose, run.v, run.t as f64);
            st_proc.add(micros() - t0);
            heap_peak = heap_peak.max(esp_alloc::HEAP.stats().current_usage);
            let sm = run.hdm.last_output().stage_ms;
            if sm.iter().any(|&v| v > 0.0) {
                for i in 0..8 {
                    stage_sum[i] += sm[i];
                }
                stage_n += 1;
            }
            let t0 = micros();
            for _ in 0..5 {
                let dt = 0.02;
                let cmd = run.hdm.control_tick(run.pose, dt);
                run.v = cmd.v;
                run.pose.x += run.v * run.pose.yaw.cos() * dt;
                run.pose.y += run.v * run.pose.yaw.sin() * dt;
                run.pose.yaw = wrap_angle(run.pose.yaw + cmd.w * dt);
                run.t += dt;
            }
            st_ctl.add(micros() - t0);
            scans += 1;
            if run.t > scene.duration || run.pose.x > scene.stop_x {
                println!("   end t={:.1}s x={:.1} y={:.2}", run.t, run.pose.x, run.pose.y);
run = {
                    let i = (run.idx + 1) % scenes.len();
                    drop(run); // free the old pipeline first: two do not fit in RAM
                    start(i, &scenes)
                };
            }
        }

        // ---- draw
        let t0 = micros();
        let out = run.hdm.last_output();
        let lane = &out.lane;
        display.clear_buffer();
        {
            // left 64x64: bird's-eye, robot at (32, 52) facing up
            let mut view = display.cropped(&Rectangle::new(Point::new(0, 0), Size::new(64, 64)));
            let to_px = |x: f32, y: f32| Point::new((32.0 - y * scale) as i32, (52.0 - x * scale) as i32);
            // real walls and curbs (thin) from the simulated world
            for w in &scene.world.walls {
                let (ax, ay) = run.pose.to_local(w.x1, w.y1);
                let (bx, by) = run.pose.to_local(w.x2, w.y2);
                if ax.max(bx) < -12.0 || ax.min(bx) > 15.0 || ay.max(by) < -8.0 || ay.min(by) > 8.0 {
                    continue;
                }
                let (pa, pb) = (to_px(ax, ay), to_px(bx, by));
                // dotted: every other pixel
                let n = (pa.x - pb.x).abs().max((pa.y - pb.y).abs()).max(1);
                for k in (0..=n).step_by(3) {
                    let q = pa + (pb - pa) * k / n;
                    let _ = Pixel(q, BinaryColor::On).draw(&mut view);
                }
            }
            // the lane the robot sees: kept edge solid, divider dashed, own half dotted
            if lane.valid {
                let x_far = 12.0 / scale * 5.0;
                if let Some(k) = lane.kept {
                    let _ = GLine::new(to_px(-2.0, k.y(-2.0)), to_px(x_far, k.y(x_far))).into_styled(on).draw(&mut view);
                }
                if let Some(o) = lane.other {
                    let _ = GLine::new(to_px(-2.0, o.y(-2.0)), to_px(x_far, o.y(x_far))).into_styled(on).draw(&mut view);
                }
                let inner = lane.divider.or(lane.other);
                if let Some(d) = lane.divider {
                    for i in 0..12 {
                        let (x0, x1) = (-2.0 + i as f32 * 1.0, -2.0 + i as f32 * 1.0 + 0.5);
                        let _ = GLine::new(to_px(x0, d.y(x0)), to_px(x1, d.y(x1))).into_styled(on).draw(&mut view);
                    }
                }
                if let (Some(k), Some(d)) = (lane.kept, inner) {
                    for py in (0..64).step_by(4) {
                        let x = (52.0 - py as f32) / scale;
                        let (y0, y1) = (k.y(x), d.y(x));
                        let (pa, pb) = (to_px(x, y0).x, to_px(x, y1).x);
                        for px in (pa.min(pb) + 2..pa.max(pb) - 1).step_by(4) {
                            let _ = Pixel(Point::new(px, py), BinaryColor::On).draw(&mut view);
                        }
                    }
                }
            }
            // robot
            let rb = &run.hdm.p.robot;
            let (hw, hl) = (0.5 * rb.width * scale, 0.5 * rb.length * scale);
            let _ = Rectangle::new(Point::new((32.0 - hw) as i32, (52.0 - hl) as i32), Size::new((2.0 * hw) as u32 + 1, (2.0 * hl) as u32 + 1))
                .into_styled(PrimitiveStyle::with_fill(BinaryColor::On))
                .draw(&mut view);
        }
        let _ = GLine::new(Point::new(64, 0), Point::new(64, 63)).into_styled(on).draw(&mut display);
        // right: numbers
        let tlc = match (lane.tlc_edge, lane.tlc_div) {
            (Some(t), _) | (None, Some(t)) => format!("TLC {:.1}s", t.min(99.0)),
            _ => format!("TLC --"),
        };
        let lines = [
            format!("{}", if paused { "PAUSED" } else { state_name(lane.state) }),
            format!("{:.10}", scene.name),
            format!("off {:+.2}", lane.offset),
            format!("gE {:.2}", lane.gap_edge),
            format!("gD {:.2}", lane.gap_div),
            tlc,
            format!("hdm {:.1}ms", st_proc.mean_ms().max(out.proc_ms)),
            format!("az{:.1} v{:.1}", lidar.az_res_deg, run.v),
        ];
        for (i, l) in lines.iter().enumerate() {
            let _ = Text::with_baseline(l, Point::new(67, i as i32 * 8), style, Baseline::Top).draw(&mut display);
        }
        if lane.state == LaneState::OutOfLane || lane.state == LaneState::Passing {
            let _ = Rectangle::new(Point::new(65, 0), Size::new(63, 8))
                .into_styled(PrimitiveStyle::with_stroke(BinaryColor::On, 1))
                .draw(&mut display);
        }
        let _ = display.flush();
        st_draw.add(micros() - t0);

        // ---- report once a second
        if micros() - last_report >= 1_000_000 {
            let h = esp_alloc::HEAP.stats();
            println!(
                "[{}] t={:.1}s x={:.1} y={:+.2} v={:.2} {:?} lane={} off={:+.2} | pts in/kept {}/{} | ms mean/max: raycast {:.1}/{:.1} scan+ingest {:.1}/{:.1} process_scan {:.2}/{:.2} control(5) {:.2}/{:.2} draw {:.1} | heap now {} of {} B, peak after scan {} B | scans {}",
                scene.name,
                run.t,
                run.pose.x,
                run.pose.y,
                run.v,
                out.mode,
                state_name(lane.state),
                lane.offset,
                out.n_in,
                out.n_kept,
                st_ray.mean_ms(),
                st_ray.max_ms(),
                st_scan.mean_ms(),
                st_scan.max_ms(),
                st_proc.mean_ms(),
                st_proc.max_ms(),
                st_ctl.mean_ms(),
                st_ctl.max_ms(),
                st_draw.mean_ms(),
                h.current_usage,
                h.size,
                heap_peak,
                scans
            );
            if stage_n > 0 {
                let m: [f32; 8] = core::array::from_fn(|i| stage_sum[i] / stage_n as f32);
                println!(
                    "    stages ms: denoise {:.1} level {:.1} ground {:.1} band {:.1} lidar_odo {:.1} low_mem {:.1} edges {:.1} rest {:.1}",
                    m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]
                );
            }
            (stage_sum, stage_n) = ([0.0; 8], 0);
            st_ray = Stat::default();
            st_scan = Stat::default();
            st_proc = Stat::default();
            st_ctl = Stat::default();
            st_draw = Stat::default();
            last_report = micros();
        }
    }
}
