//! lane_monitor_node: camera lane monitor for the hybrid system (3D LiDAR + navigation drive,
//! the camera only checks that the robot is inside its own lane). Does not publish commands.
//!
//! Subscribes `points_topic` (camera_lane_node output, PointCloud2 with `label`: 1 = painted line,
//! 2 = walkway edge; sensor frame offset from the base by `frame_x`, `frame_y`) and `odom_topic`.
//! Publishes `status_topic` (std_msgs/String, JSON of `hdm_core::lane_monitor::LaneStatus` plus
//! `t`, or `{"state":"no_camera"}` when no camera frame came for `stale_s`). State changes are
//! logged. Logic and parameters: `hdm_core::lane_monitor` (YAML `config`, keys of `LaneMonitorP`).
//!
//! Test parameters: `csv` (path: one row per frame), `gt_topic` (nav_msgs/Odometry ground truth,
//! only written to the CSV).

use futures::{executor::LocalPool, stream::StreamExt, task::LocalSpawnExt};
use hdm_core::lane_monitor::{LaneCheck, LaneMonitor, LaneMonitorP};
use hdm_core::Pose2;
use r2r::nav_msgs::msg::Odometry;
use r2r::sensor_msgs::msg::PointCloud2;
use r2r::std_msgs::msg::String as StringMsg;
use r2r::QosProfile;
use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;
use std::time::Instant;

fn param<T>(node: &r2r::Node, name: &str, d: T) -> T
where
    r2r::ParameterValue: TryInto<T, Error = r2r::WrongParameterType>,
{
    node.get_parameter::<T>(name).unwrap_or(d)
}

fn pose_of(o: &Odometry) -> Pose2 {
    let p = &o.pose.pose;
    let q = &p.orientation;
    let yaw = (2.0 * (q.w * q.z + q.x * q.y)).atan2(1.0 - 2.0 * (q.y * q.y + q.z * q.z)) as f32;
    Pose2::new(p.position.x as f32, p.position.y as f32, yaw)
}

/// (x, y, label) of every point; None if the cloud has no float32 x / y / label.
fn points(msg: &PointCloud2) -> Option<Vec<(f32, f32, f32)>> {
    let off = |n: &str| msg.fields.iter().find(|f| f.name == n && f.datatype == 7).map(|f| f.offset as usize);
    let (ox, oy, ol) = (off("x")?, off("y")?, off("label")?);
    let step = msg.point_step as usize;
    if msg.is_bigendian || step < 12 {
        return None;
    }
    let d = &msg.data;
    let rd = |o: usize| f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    let n = (msg.width * msg.height.max(1)) as usize;
    Some((0..n).map(|k| k * step).filter(|b| b + step <= d.len()).map(|b| (rd(b + ox), rd(b + oy), rd(b + ol))).collect())
}

fn name(s: LaneCheck) -> String {
    serde_json::to_value(s).ok().and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = r2r::Context::create()?;
    let mut node = r2r::Node::create(ctx, "lane_monitor", "")?;
    let cfg: String = param(&node, "config", String::new());
    let p: LaneMonitorP = if cfg.is_empty() { LaneMonitorP::default() } else { serde_yaml::from_str(&std::fs::read_to_string(&cfg)?)? };
    let points_topic: String = param(&node, "points_topic", "/csi/points".to_string());
    let odom_topic: String = param(&node, "odom_topic", "/odom".to_string());
    let status_topic: String = param(&node, "status_topic", "/lane_status".to_string());
    let gt_topic: String = param(&node, "gt_topic", String::new());
    let csv_path: String = param(&node, "csv", String::new());
    let fx = param(&node, "frame_x", 0.2f64) as f32;
    let fy = param(&node, "frame_y", 0.0f64) as f32;
    let stale_s = param(&node, "stale_s", 1.0f64);
    let logger = node.logger().to_string();
    r2r::log_info!(&logger, "lane_monitor: {points_topic} -> {status_topic}, expect left {:?} right {:?}, half width {}", p.expect_left, p.expect_right, p.half_width);

    let odom = Rc::new(RefCell::new(None::<Pose2>));
    let gt = Rc::new(RefCell::new(None::<Pose2>));
    let last = Rc::new(RefCell::new(Instant::now()));
    let publisher = node.create_publisher::<StringMsg>(&status_topic, QosProfile::default())?;
    let mut csv = if csv_path.is_empty() {
        None
    } else {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&csv_path)?);
        writeln!(f, "t,ox,oy,oyaw,gx,gy,gyaw,state,raw,offset,width,margin_l,margin_r,heading,left,right,paint_seen,n_paint,n_edge")?;
        Some(f)
    };

    let mut pool = LocalPool::new();
    let spawner = pool.spawner();
    {
        let mut sub = node.subscribe::<Odometry>(&odom_topic, QosProfile::default())?;
        let odom = odom.clone();
        spawner.spawn_local(async move {
            while let Some(o) = sub.next().await {
                *odom.borrow_mut() = Some(pose_of(&o));
            }
        })?;
    }
    if !gt_topic.is_empty() {
        let mut sub = node.subscribe::<Odometry>(&gt_topic, QosProfile::default())?;
        let gt = gt.clone();
        spawner.spawn_local(async move {
            while let Some(o) = sub.next().await {
                *gt.borrow_mut() = Some(pose_of(&o));
            }
        })?;
    }
    {
        let mut sub = node.subscribe::<PointCloud2>(&points_topic, QosProfile::sensor_data())?;
        let (odom, gt, last, publisher, logger) = (odom.clone(), gt.clone(), last.clone(), publisher.clone(), logger.clone());
        spawner.spawn_local(async move {
            let mut mon = LaneMonitor::default();
            let mut shown = None;
            while let Some(msg) = sub.next().await {
                let Some(pose) = *odom.borrow() else { continue };
                let Some(pts) = points(&msg) else {
                    r2r::log_error!(&logger, "{points_topic}: need float32 x, y, label fields");
                    continue;
                };
                *last.borrow_mut() = Instant::now();
                mon.begin();
                let (mut np, mut ne) = (0, 0);
                for (x, y, k) in pts {
                    if !(x.is_finite() && y.is_finite()) {
                        continue;
                    }
                    if k > 1.5 {
                        mon.push_edge(&p, x + fx, y + fy);
                        ne += 1;
                    } else if k > 0.5 {
                        mon.push_paint(&p, x + fx, y + fy);
                        np += 1;
                    }
                }
                let st = mon.update(&p, pose);
                let t = msg.header.stamp.sec as f64 + msg.header.stamp.nanosec as f64 * 1e-9;
                if shown != Some(st.state) {
                    r2r::log_info!(&logger, "t={t:.1} lane: {} (offset {:+.2} m, margins L {:.2} R {:.2}, {:?}|{:?})", name(st.state), st.offset, st.margin_l, st.margin_r, st.left, st.right);
                    shown = Some(st.state);
                }
                let mut v = serde_json::to_value(st).unwrap_or_default();
                v["t"] = serde_json::json!(t);
                let _ = publisher.publish(&StringMsg { data: v.to_string() });
                if let Some(f) = csv.as_mut() {
                    let g = gt.borrow().unwrap_or(Pose2::new(f32::NAN, f32::NAN, f32::NAN));
                    let _ = writeln!(
                        f,
                        "{t:.3},{:.3},{:.3},{:.4},{:.3},{:.3},{:.4},{},{},{:.3},{:.3},{:.3},{:.3},{:.4},{:?},{:?},{},{np},{ne}",
                        pose.x, pose.y, pose.yaw, g.x, g.y, g.yaw, name(st.state), name(st.raw), st.offset, st.width, st.margin_l, st.margin_r, st.heading, st.left, st.right, st.paint_seen as u8
                    );
                    let _ = f.flush();
                }
            }
        })?;
    }
    let (mut stale_said, mut last_pub) = (false, Instant::now());
    loop {
        node.spin_once(std::time::Duration::from_millis(20));
        pool.run_until_stalled();
        let quiet = last.borrow().elapsed().as_secs_f64() > stale_s;
        if quiet && last_pub.elapsed().as_secs_f64() > stale_s {
            let _ = publisher.publish(&StringMsg { data: r#"{"state":"no_camera"}"#.into() });
            last_pub = Instant::now();
            if !stale_said {
                r2r::log_warn!(&logger, "no camera frame for {stale_s} s");
            }
        }
        stale_said = quiet;
    }
}
