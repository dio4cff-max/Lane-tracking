//! Closed-loop acceptance tests on the simulated hospital-campus scenes.
//! Run with `cargo test -p hdm_core --release` (debug builds are slow).

use hdm_core::sim::scenarios::{self, Scene};
use hdm_core::sim::{simulate, Lidar, SimRun};
use hdm_core::Hdm;

fn run(s: &Scene) -> SimRun {
    let mut hdm = Hdm::new(s.params.clone()).expect("params");
    let stop_x = s.stop_x;
    simulate(&mut hdm, &s.world, &Lidar::default(), s.start, s.duration, |p| p.x > stop_x || p.y > 8.0)
}

/// RMSE and max |y − y_ref| for x in [x0, x1].
fn lateral(r: &SimRun, x0: f32, x1: f32, y_ref: f32) -> (f32, f32) {
    let e: Vec<f32> = r.trace.iter().filter(|t| t.pose.x >= x0 && t.pose.x <= x1).map(|t| t.pose.y - y_ref).collect();
    assert!(!e.is_empty(), "robot never reached x in [{x0}, {x1}]");
    let rmse = (e.iter().map(|v| v * v).sum::<f32>() / e.len() as f32).sqrt();
    (rmse, e.iter().fold(0.0f32, |m, v| m.max(v.abs())))
}

fn max_decel(r: &SimRun) -> f32 {
    r.trace.windows(2).map(|w| (w[0].cmd.v - w[1].cmd.v) / (w[1].t - w[0].t)).fold(0.0, f32::max)
}

fn max_x(r: &SimRun) -> f32 {
    r.trace.iter().map(|t| t.pose.x).fold(f32::MIN, f32::max)
}

#[test]
fn straight_keeps_centre_of_left_half() {
    let r = run(&scenarios::straight());
    let (rmse, max) = lateral(&r, 10.0, 20.0, 0.8);
    assert!(rmse < 0.03 && max < 0.06, "rmse {rmse} max {max}");
}

#[test]
fn asymmetric_widening_moves_reference_and_back() {
    let r = run(&scenarios::widening());
    // The robot anticipates: it eases over before x = 10 and back before x = 22.
    let (rmse, _) = lateral(&r, 12.0, 16.0, 0.45);
    assert!(rmse < 0.08, "wide section rmse {rmse}");
    let (rmse, _) = lateral(&r, 31.0, 37.0, 0.8);
    assert!(rmse < 0.03, "after section rmse {rmse}");
}

#[test]
fn parked_cart_at_edge_is_ignored() {
    let r = run(&scenarios::parked_cart());
    let (_, max) = lateral(&r, 8.0, 16.0, 0.8);
    assert!(max < 0.1, "max deviation {max}");
}

#[test]
fn blocked_narrow_path_stops_smoothly_before_person() {
    let r = run(&scenarios::blocked_narrow());
    let gap = 11.8 - (max_x(&r) + 0.4);
    assert!(gap > 0.3 && gap < 0.8, "stopped with gap {gap}");
    assert!(max_decel(&r) < 1.2, "decel {}", max_decel(&r));
}

#[test]
fn passes_wheelchair_on_the_right_and_returns_left() {
    let r = run(&scenarios::passing());
    // Box spans x 13.65–14.35, y 0.45–1.15; robot is 0.8 × 0.6.
    let clearance = r
        .trace
        .iter()
        .filter(|t| (t.pose.x - 14.0).abs() < 0.35 + 0.4)
        .map(|t| (t.pose.y - 0.8).abs() - 0.35 - 0.3)
        .fold(f32::INFINITY, f32::min);
    assert!(clearance > 0.3, "clearance {clearance}");
    let (rmse, _) = lateral(&r, 24.0, 29.0, 0.8);
    assert!(rmse < 0.05, "did not return to the left lane: rmse {rmse}");
}

#[test]
fn stops_before_drop_off() {
    let r = run(&scenarios::drop_off());
    let front = max_x(&r) + 0.4;
    assert!(front < 12.0, "front reached {front} (edge at 12.0)");
    assert!(front > 10.5, "stopped too early: front {front}");
    assert!(max_decel(&r) < 1.2, "decel {}", max_decel(&r));
}

#[test]
fn route_left_at_second_opening() {
    let r = run(&scenarios::junction());
    let last = r.trace.last().unwrap().pose;
    assert!(last.y > 6.0, "did not enter the opening: {last:?}");
    assert!(last.x > 24.2 && last.x < 26.3, "wrong opening: {last:?}");
    assert!((last.yaw - std::f32::consts::FRAC_PI_2).abs() < 0.17, "heading {last:?}");
}

/// Painted centre line (camera): wall at +1.8, curb at −2.2, yellow line at y = −1.0 (an off-centre
/// marking, so the line rule and the edge rule disagree). Edge and line both seen → midpoint of
/// the kept edge and the line, 0.4; the edge rule alone would give 0.8. Paint stops at x = 22:
/// the line is held a few scans, then the edge rule takes over again.
#[test]
fn painted_centre_line_sets_the_lane() {
    use hdm_core::types::{wrap_angle, Pose2};
    let s = scenarios::straight();
    // the lane is held from the left edge for edge_hold after the paint ends (faded dashes);
    // 5 m here so the return to the edge rule happens inside this 40 m walkway
    let mut params = s.params.clone();
    params.centre_line.edge_hold = 5.0;
    let mut hdm = Hdm::new(params).expect("params");
    let m = s.params.mount.clone();
    let lidar = Lidar::default();
    let (dt, mut pose, mut v, mut rng) = (0.02f32, s.start, 0.0f32, 0x1234_5678u32);
    let mut pts = Vec::new();
    let mut ys: Vec<(f32, f32)> = Vec::new();
    for k in 0..(40.0 / dt) as usize {
        if k % 5 == 0 {
            lidar.scan(&s.world, pose, &mut pts, &mut rng);
            hdm.begin_scan(v);
            for q in &pts {
                hdm.ingest(q.x, q.y, q.z);
            }
            let mut wx = pose.x + 1.0;
            while wx < (pose.x + 6.0).min(22.0) {
                let (lx, ly) = pose.to_local(wx, -1.0);
                hdm.ingest_paint(lx - m.x, ly - m.y, -m.z);
                wx += 0.05;
            }
            hdm.process_scan(pose, v, (k as f32 * dt) as f64);
        }
        let cmd = hdm.control_tick(pose, dt);
        v = cmd.v;
        pose = Pose2::new(pose.x + v * pose.yaw.cos() * dt, pose.y + v * pose.yaw.sin() * dt, wrap_angle(pose.yaw + cmd.w * dt));
        ys.push((pose.x, pose.y));
        if pose.x > 34.0 {
            break;
        }
    }
    let mean = |x0: f32, x1: f32| {
        let v: Vec<f32> = ys.iter().filter(|p| p.0 >= x0 && p.0 <= x1).map(|p| p.1).collect();
        assert!(!v.is_empty(), "never reached x in [{x0}, {x1}]");
        v.iter().sum::<f32>() / v.len() as f32
    };
    let (with_line, held, after) = (mean(12.0, 18.0), mean(22.5, 25.0), mean(30.0, 34.0));
    eprintln!("painted line: y {with_line:.3} with the line (want 0.4), {held:.3} held from the edge just after it (want 0.4), {after:.3} after the hold (want 0.8)");
    assert!((with_line - 0.4).abs() < 0.06, "with line: y {with_line}");
    assert!((held - 0.4).abs() < 0.06, "held from the edge: y {held}");
    assert!((after - 0.8).abs() < 0.06, "after the hold: y {after}");
}
