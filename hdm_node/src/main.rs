//! ROS 2 node (r2r) around `hdm_core`.
//!
//! Subscribes: `points_topic` (sensor_msgs/PointCloud2), `odom_topic` (nav_msgs/Odometry)
//! Publishes:  `cmd_topic` (geometry_msgs/Twist) at `control_hz`,
//!             `/hdm/state` (std_msgs/String, JSON of the last scan),
//!             `/hdm/markers` (visualization_msgs/MarkerArray, for RViz)
//! With `lane_correction.enabled` in the YAML it also subscribes `lane_status_topic`
//! (std_msgs/String, JSON from `lane_monitor_node`) and shifts the lane reference back into the
//! robot's own lane (`hdm_core::lane_monitor::LaneCorrector`).
//!
//! Parameters (all optional):
//!   config_file  YAML with hdm_core::Params (missing keys keep their defaults)
//!   route        overrides `route` in the YAML, e.g. "left@2;right@1"
//!   points_topic, odom_topic, cmd_topic, base_frame, control_hz, publish_markers
//!
//! `hdm_node --dump-config` prints the default YAML and exits.

use futures::{executor::LocalPool, stream::StreamExt, task::LocalSpawnExt};
use hdm_core::lane_view::LaneState;
use hdm_core::{Cmd, Hdm, Params, Pose2, ScanOutput};
use r2r::builtin_interfaces::msg::Time;
use r2r::geometry_msgs::msg::{Point, Twist, Vector3};
use r2r::nav_msgs::msg::Odometry;
use r2r::sensor_msgs::msg::PointCloud2;
use r2r::std_msgs::msg::{ColorRGBA, Header, String as StringMsg};
use r2r::visualization_msgs::msg::{Marker, MarkerArray};
use r2r::QosProfile;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

// visualization_msgs/Marker constants
const LINE_STRIP: i32 = 4;
const SPHERE_LIST: i32 = 7;
const LINE_LIST: i32 = 5;
const TEXT_VIEW_FACING: i32 = 9;
const TRIANGLE_LIST: i32 = 11;
const ADD: i32 = 0;
const DELETE: i32 = 2;
const FLOAT32: u8 = 7;

#[derive(Default)]
struct OdomState {
    pose: Pose2,
    v: f32,
    have: bool,
}

struct Layout {
    x: usize,
    y: usize,
    z: usize,
    /// Optional `label` field (camera node): 1 = painted centre line, 2 = walkway edge.
    label: Option<usize>,
    step: usize,
}

fn layout(msg: &PointCloud2) -> Result<Layout, String> {
    if msg.is_bigendian {
        return Err("big-endian PointCloud2 is not supported".into());
    }
    let field = |n: &str| -> Result<usize, String> {
        let f = msg.fields.iter().find(|f| f.name == n).ok_or_else(|| format!("PointCloud2 has no '{n}' field"))?;
        if f.datatype != FLOAT32 {
            return Err(format!("field '{n}' is datatype {}, expected FLOAT32 (7)", f.datatype));
        }
        Ok(f.offset as usize)
    };
    let label = if msg.fields.iter().any(|f| f.name == "label") { Some(field("label")?) } else { None };
    let l = Layout { x: field("x")?, y: field("y")?, z: field("z")?, label, step: msg.point_step as usize };
    if l.step < 12 || l.x.max(l.y).max(l.z).max(l.label.unwrap_or(0)) + 4 > l.step {
        return Err(format!("point_step {} is too small for x/y/z offsets", l.step));
    }
    Ok(l)
}

/// Feed every point of the cloud into the core; the core drops points outside
/// the attention corridor right here, so nothing else is stored.
fn ingest_cloud(h: &mut Hdm, msg: &PointCloud2, v: f32) -> Result<(), String> {
    let l = layout(msg)?;
    let data = &msg.data;
    let rows = msg.height.max(1) as usize;
    let cols = msg.width as usize;
    let row_step = (msg.row_step as usize).max(cols * l.step);
    let rd = |o: usize| f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
    h.begin_scan(v);
    for r in 0..rows {
        for c in 0..cols {
            let b = r * row_step + c * l.step;
            if b + l.step > data.len() {
                return Ok(());
            }
            let (x, y, z) = (rd(b + l.x), rd(b + l.y), rd(b + l.z));
            match l.label.map(|o| rd(b + o)) {
                Some(k) if k > 1.5 => {
                    // walkway edge: a curb as before, but marked as the walkway's boundary
                    h.ingest(x, y, z);
                    h.ingest_boundary(x, y, z);
                }
                Some(k) if k > 0.5 => h.ingest_paint(x, y, z),
                _ => h.ingest(x, y, z),
            }
        }
    }
    Ok(())
}

fn yaw_from_quat(x: f64, y: f64, z: f64, w: f64) -> f32 {
    (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z)) as f32
}

fn stamp_secs(t: &Time, start: Instant) -> f64 {
    if t.sec == 0 && t.nanosec == 0 {
        start.elapsed().as_secs_f64()
    } else {
        t.sec as f64 + t.nanosec as f64 * 1e-9
    }
}

fn color(r: f32, g: f32, b: f32) -> ColorRGBA {
    ColorRGBA { r, g, b, a: 1.0 }
}

fn pt(x: f32, y: f32) -> Point {
    Point { x: x as f64, y: y as f64, z: 0.05 }
}

fn base_marker(header: &Header, id: i32, kind: i32) -> Marker {
    let mut m = Marker { header: header.clone(), ns: "hdm".into(), id, type_: kind, action: ADD, ..Default::default() };
    m.pose.orientation.w = 1.0;
    m.scale.x = 0.05;
    m.scale.y = 0.05;
    m.scale.z = 0.05;
    m
}

fn markers(o: &ScanOutput, header: &Header) -> MarkerArray {
    let mut out = Vec::new();
    let line = |id: i32, l: Option<hdm_core::Line>, c: ColorRGBA| {
        let mut m = base_marker(header, id, LINE_STRIP);
        match l {
            Some(l) => {
                m.color = c;
                m.points = (0..=12).map(|i| { let x = 0.5 * i as f32; pt(x, l.y(x)) }).collect();
            }
            None => m.action = DELETE,
        }
        m
    };
    out.push(line(0, o.left, color(0.2, 0.5, 1.0)));
    out.push(line(1, o.right, color(0.2, 0.5, 1.0)));
    let mut r = base_marker(header, 2, LINE_STRIP);
    let mut p = base_marker(header, 3, SPHERE_LIST);
    match (o.near, o.far) {
        (Some((xn, yn)), Some((xf, yf))) => {
            r.color = color(1.0, 0.8, 0.0);
            r.scale.x = 0.08;
            r.points = vec![pt(0.0, 0.0), pt(xn, yn), pt(xf, yf)];
            p.color = color(1.0, 0.5, 0.0);
            p.scale = Vector3 { x: 0.2, y: 0.2, z: 0.2 };
            p.points = vec![pt(xn, yn), pt(xf, yf)];
        }
        _ => {
            r.action = DELETE;
            p.action = DELETE;
        }
    }
    out.push(r);
    out.push(p);
    // The lane as the robot sees it: a translucent ribbon from the kept edge to the divider
    // (or far edge), coloured by the in-lane state, and the divider dashed.
    let lv = &o.lane;
    let mut fill = base_marker(header, 5, TRIANGLE_LIST);
    let mut dash = base_marker(header, 6, LINE_LIST);
    match (lv.valid, lv.kept, lv.divider.or(lv.other)) {
        (true, Some(k), Some(i)) => {
            let (r, g, b) = match lv.state {
                LaneState::InLane => (0.1, 0.8, 0.2),
                LaneState::NearEdge | LaneState::NearDivider => (1.0, 0.8, 0.0),
                LaneState::OutOfLane => (1.0, 0.1, 0.1),
                LaneState::Passing => (0.3, 0.5, 1.0),
                LaneState::Unknown => (0.5, 0.5, 0.5),
            };
            fill.color = ColorRGBA { r, g, b, a: 0.25 };
            fill.scale = Vector3 { x: 1.0, y: 1.0, z: 1.0 };
            for j in 0..12 {
                let (x0, x1) = (0.5 * j as f32, 0.5 * (j + 1) as f32);
                let (a0, a1, b0, b1) = (pt(x0, k.y(x0)), pt(x1, k.y(x1)), pt(x0, i.y(x0)), pt(x1, i.y(x1)));
                fill.points.extend([a0.clone(), b0.clone(), a1.clone(), a1, b0, b1]);
            }
            match lv.divider {
                Some(d) => {
                    dash.color = color(1.0, 1.0, 1.0);
                    dash.scale.x = 0.06;
                    dash.points = (0..12).step_by(2).flat_map(|j| { let x = 0.5 * j as f32; [pt(x, d.y(x)), pt(x + 0.5, d.y(x + 0.5))] }).collect();
                }
                None => dash.action = DELETE,
            }
        }
        _ => {
            fill.action = DELETE;
            dash.action = DELETE;
        }
    }
    out.push(fill);
    out.push(dash);
    let mut t = base_marker(header, 4, TEXT_VIEW_FACING);
    t.color = color(1.0, 1.0, 1.0);
    t.scale.z = 0.25;
    t.pose.position.z = 1.5;
    t.text = format!(
        "{:?}{} v*={:.2} conf={:.2}{}{}\nlane {:?} off={:+.2} gapE={:.2} gapD={:.2}{}",
        o.mode,
        if o.passing { " PASS" } else { "" },
        o.v_target,
        o.confidence,
        o.tau.map(|v| format!(" tau={v:.1}")).unwrap_or_default(),
        o.drop_dist.map(|v| format!(" DROP {v:.1}m")).unwrap_or_default(),
        lv.state,
        lv.offset,
        lv.gap_edge,
        lv.gap_div,
        lv.tlc_edge.or(lv.tlc_div).map(|v| format!(" TLC={v:.1}s")).unwrap_or_default(),
    );
    out.push(t);
    MarkerArray { markers: out }
}

fn param_or<T>(node: &r2r::Node, name: &str, default: T) -> T
where
    r2r::ParameterValue: TryInto<T, Error = r2r::WrongParameterType>,
{
    node.get_parameter::<T>(name).unwrap_or(default)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|a| a == "--dump-config") {
        print!("{}", serde_yaml::to_string(&Params::default())?);
        return Ok(());
    }

    let ctx = r2r::Context::create()?;
    let mut node = r2r::Node::create(ctx, "hdm_node", "")?;

    let config_file: String = param_or(&node, "config_file", String::new());
    let mut params: Params = if config_file.is_empty() {
        Params::default()
    } else {
        let text = std::fs::read_to_string(&config_file).map_err(|e| format!("cannot read config_file '{config_file}': {e}"))?;
        serde_yaml::from_str(&text).map_err(|e| format!("bad YAML in '{config_file}': {e}"))?
    };
    let route: String = param_or(&node, "route", String::new());
    if !route.is_empty() {
        params.route = route;
    }
    let points_topic: String = param_or(&node, "points_topic", "/points".to_string());
    let odom_topic: String = param_or(&node, "odom_topic", "/odom".to_string());
    let cmd_topic: String = param_or(&node, "cmd_topic", "/cmd_vel".to_string());
    let base_frame: String = param_or(&node, "base_frame", "base_link".to_string());
    let control_hz: f64 = param_or(&node, "control_hz", 50.0f64).clamp(5.0, 200.0);
    let publish_markers: bool = param_or(&node, "publish_markers", true);
    let lane_status_topic: String = param_or(&node, "lane_status_topic", "/lane_status".to_string());
    let corr_p = params.lane_correction.clone();

    r2r::log_info!(
        node.logger(),
        "hdm_node: points={points_topic} odom={odom_topic} cmd={cmd_topic} control={control_hz} Hz keep={:?} route='{}' config='{}'",
        params.lane.side,
        params.route,
        config_file
    );

    let hdm = Rc::new(RefCell::new(Hdm::new(params)?));
    let odom = Rc::new(RefCell::new(OdomState::default()));
    let start = Instant::now();

    let mut cloud_sub = node.subscribe::<PointCloud2>(&points_topic, QosProfile::sensor_data())?;
    let mut odom_sub = node.subscribe::<Odometry>(&odom_topic, QosProfile::default())?;
    let cmd_pub = node.create_publisher::<Twist>(&cmd_topic, QosProfile::default())?;
    let state_pub = node.create_publisher::<StringMsg>("/hdm/state", QosProfile::default())?;
    let marker_pub = node.create_publisher::<MarkerArray>("/hdm/markers", QosProfile::default())?;
    let mut status_sub = if corr_p.enabled { Some(node.subscribe::<StringMsg>(&lane_status_topic, QosProfile::default())?) } else { None };
    let mut timer = node.create_wall_timer(Duration::from_secs_f64(1.0 / control_hz))?;
    let logger = node.logger().to_string();

    let mut pool = LocalPool::new();
    let spawner = pool.spawner();

    {
        let odom = odom.clone();
        spawner.spawn_local(async move {
            while let Some(m) = odom_sub.next().await {
                let p = &m.pose.pose;
                let mut o = odom.borrow_mut();
                o.pose = Pose2::new(
                    p.position.x as f32,
                    p.position.y as f32,
                    yaw_from_quat(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w),
                );
                o.v = m.twist.twist.linear.x as f32;
                o.have = true;
            }
        })?;
    }

    {
        let (hdm, odom, logger) = (hdm.clone(), odom.clone(), logger.clone());
        spawner.spawn_local(async move {
            let mut warned = false;
            while let Some(mut msg) = cloud_sub.next().await {
                let (pose, v, have) = {
                    let o = odom.borrow();
                    (o.pose, o.v, o.have)
                };
                if !have {
                    if !warned {
                        r2r::log_warn!(&logger, "waiting for odometry before using scans");
                        warned = true;
                    }
                    continue;
                }
                let mut h = hdm.borrow_mut();
                if let Err(e) = ingest_cloud(&mut h, &msg, v) {
                    r2r::log_error!(&logger, "skipping scan: {e}");
                    continue;
                }
                let t = stamp_secs(&msg.header.stamp, start);
                let out = h.process_scan(pose, v, t).clone();
                drop(h);
                let _ = state_pub.publish(&StringMsg { data: serde_json::to_string(&out).unwrap_or_default() });
                if publish_markers {
                    msg.header.frame_id = base_frame.clone();
                    let _ = marker_pub.publish(&markers(&out, &msg.header));
                }
            }
        })?;
    }

    if let Some(mut sub) = status_sub.take() {
        // camera lane monitor -> lateral shift of the LiDAR lane reference
        let (hdm, odom, logger) = (hdm.clone(), odom.clone(), logger.clone());
        r2r::log_info!(&logger, "lane correction on: {lane_status_topic} {corr_p:?}");
        spawner.spawn_local(async move {
            use hdm_core::lane_monitor::{LaneCheck, LaneCorrector};
            let mut c = LaneCorrector::default();
            let mut last_pose: Option<Pose2> = None;
            let mut logged = 0.0f32;
            while let Some(m) = sub.next().await {
                let pose = odom.borrow().pose;
                let d = last_pose.map_or(0.0, |q| q.dist(&pose));
                last_pose = Some(pose);
                let v: serde_json::Value = serde_json::from_str(&m.data).unwrap_or_default();
                let state: Option<LaneCheck> = serde_json::from_value(v["state"].clone()).ok();
                let shift = v["shift"].as_f64().map_or(f32::NAN, |x| x as f32);
                let paint_seen = v["paint_seen"].as_bool().unwrap_or(false);
                let mut h = hdm.borrow_mut();
                // a turn onto another walkway: the old shift means nothing there
                if matches!(h.mode(), hdm_core::Mode::Turning | hdm_core::Mode::UTurn) {
                    c.reset(&corr_p);
                } else {
                    c.travel(&corr_p, d);
                    if h.last_output().passing {
                        c.pause(&corr_p);
                    }
                    c.status(&corr_p, state, paint_seen, shift, h.ref_raw0());
                }
                h.set_lane_bias(c.bias);
                drop(h);
                if (c.bias - logged).abs() > 0.1 {
                    r2r::log_info!(&logger, "lane bias {:+.2} m (camera: {:?}, shift {:+.2})", c.bias, state, shift);
                    logged = c.bias;
                }
            }
        })?;
    }

    {
        let (hdm, odom) = (hdm.clone(), odom.clone());
        spawner.spawn_local(async move {
            let mut last = Instant::now();
            while timer.tick().await.is_ok() {
                let now = Instant::now();
                let dt = (now - last).as_secs_f32();
                last = now;
                let (pose, have) = {
                    let o = odom.borrow();
                    (o.pose, o.have)
                };
                let cmd = if have { hdm.borrow_mut().control_tick(pose, dt) } else { Cmd::default() };
                let _ = cmd_pub.publish(&Twist {
                    linear: Vector3 { x: cmd.v as f64, y: 0.0, z: 0.0 },
                    angular: Vector3 { x: 0.0, y: 0.0, z: cmd.w as f64 },
                });
            }
        })?;
    }

    loop {
        node.spin_once(Duration::from_millis(2));
        pool.run_until_stalled();
    }
}
