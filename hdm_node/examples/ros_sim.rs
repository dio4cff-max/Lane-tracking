//! Closed loop through real ROS 2 topics, without a robot:
//! publishes `/points` (PointCloud2, 10 Hz) from the hdm_core ray-cast world and
//! `/odom` (50 Hz) from a unicycle driven by `/cmd_vel`.
//!
//! ```text
//! ros_sim [scene] [seconds]      scene = straight | widening | parked_cart | blocked_narrow
//!                                        | passing | drop_off | junction_left2
//! ```

use futures::{executor::LocalPool, stream::StreamExt, task::LocalSpawnExt};
use hdm_core::sim::{scenarios, Lidar};
use hdm_core::types::wrap_angle;
use hdm_core::Pose2;
use r2r::geometry_msgs::msg::Twist;
use r2r::nav_msgs::msg::Odometry;
use r2r::sensor_msgs::msg::{PointCloud2, PointField};
use r2r::QosProfile;
use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).unwrap_or_else(|| "straight".into());
    let seconds: f32 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(25.0);
    let scene = scenarios::all().into_iter().find(|s| s.name == name).ok_or(format!("unknown scene '{name}'"))?;
    let lidar = Lidar::default();

    let ctx = r2r::Context::create()?;
    let mut node = r2r::Node::create(ctx, "hdm_ros_sim", "")?;
    let mut cmd_sub = node.subscribe::<Twist>("/cmd_vel", QosProfile::default())?;
    let odom_pub = node.create_publisher::<Odometry>("/odom", QosProfile::default())?;
    let cloud_pub = node.create_publisher::<PointCloud2>("/points", QosProfile::sensor_data())?;
    let mut timer = node.create_wall_timer(Duration::from_millis(20))?;

    let cmd = Rc::new(RefCell::new((0.0f32, 0.0f32)));
    let done = Rc::new(RefCell::new(false));
    let mut pool = LocalPool::new();
    let spawner = pool.spawner();
    {
        let cmd = cmd.clone();
        spawner.spawn_local(async move {
            while let Some(t) = cmd_sub.next().await {
                *cmd.borrow_mut() = (t.linear.x as f32, t.angular.z as f32);
            }
        })?;
    }
    {
        let (cmd, done) = (cmd.clone(), done.clone());
        spawner.spawn_local(async move {
            let mut pose: Pose2 = scene.start;
            let mut pts = Vec::with_capacity(32 * 1024);
            let mut rng = 0x1234_5678u32;
            let start = Instant::now();
            let (mut k, mut last_print) = (0u64, 0.0f32);
            while timer.tick().await.is_ok() {
                let t = start.elapsed().as_secs_f32();
                let (v, w) = *cmd.borrow();
                let dt = 0.02;
                pose.x += v * pose.yaw.cos() * dt;
                pose.y += v * pose.yaw.sin() * dt;
                pose.yaw = wrap_angle(pose.yaw + w * dt);

                let stamp = r2r::Clock::to_builtin_time(&start.elapsed().saturating_add(Duration::from_secs(1)));
                let mut od = Odometry::default();
                od.header.stamp = stamp.clone();
                od.header.frame_id = "odom".into();
                od.child_frame_id = "base_link".into();
                od.pose.pose.position.x = pose.x as f64;
                od.pose.pose.position.y = pose.y as f64;
                od.pose.pose.orientation.z = (pose.yaw as f64 * 0.5).sin();
                od.pose.pose.orientation.w = (pose.yaw as f64 * 0.5).cos();
                od.twist.twist.linear.x = v as f64;
                od.twist.twist.angular.z = w as f64;
                let _ = odom_pub.publish(&od);

                if k % 5 == 0 {
                    lidar.scan(&scene.world, pose, &mut pts, &mut rng);
                    let mut data = Vec::with_capacity(pts.len() * 12);
                    for p in &pts {
                        data.extend_from_slice(&p.x.to_le_bytes());
                        data.extend_from_slice(&p.y.to_le_bytes());
                        data.extend_from_slice(&p.z.to_le_bytes());
                    }
                    let field = |n: &str, o: u32| PointField { name: n.into(), offset: o, datatype: 7, count: 1 };
                    let mut pc = PointCloud2 {
                        height: 1,
                        width: pts.len() as u32,
                        fields: vec![field("x", 0), field("y", 4), field("z", 8)],
                        is_bigendian: false,
                        point_step: 12,
                        row_step: 12 * pts.len() as u32,
                        data,
                        is_dense: true,
                        ..Default::default()
                    };
                    pc.header.stamp = stamp;
                    pc.header.frame_id = "lidar".into();
                    let _ = cloud_pub.publish(&pc);
                }
                k += 1;
                if t - last_print >= 2.0 {
                    println!("t={t:5.1} x={:6.2} y={:5.2} yaw={:6.1} v={v:4.2} w={w:5.2}", pose.x, pose.y, pose.yaw.to_degrees());
                    last_print = t;
                }
                if t >= seconds || pose.x > scene.stop_x || pose.y > 8.0 {
                    println!("FINAL x={:.3} y={:.3} yaw_deg={:.1}", pose.x, pose.y, pose.yaw.to_degrees());
                    *done.borrow_mut() = true;
                    break;
                }
            }
        })?;
    }
    while !*done.borrow() {
        node.spin_once(Duration::from_millis(2));
        pool.run_until_stalled();
    }
    Ok(())
}
