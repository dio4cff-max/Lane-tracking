//! camera_lane_node: camera image → points for hdm_node (one wide camera, Raspberry Pi 5, CPU only).
//!
//! Subscribes `image_topic` (sensor_msgs/Image, rgb8 or bgr8), publishes `points_topic`
//! (sensor_msgs/PointCloud2, x y z label float32, in the node's sensor frame `frame_id`).
//! label 0 = walkway / object point (as from the LiDAR), 1 = floor point of the painted
//! yellow centre line (adaptive or cnn mode), which hdm_node feeds to the core's centre-line lane rule,
//! 2 = walkway-edge ("virtual curb") point: a curb for the core, also marked as walkway boundary
//! (`Hdm::ingest_boundary`), so it is never treated as something in the lane to overtake.
//! The work is hdm_core::camera (all buffers allocated once; a frame allocates nothing but the
//! outgoing message).
//!
//! Parameters: camera_config (YAML, hdm_core::camera::CameraConfig), mode (adaptive | gazebo | cnn),
//! seg_model (seg_model.bin for mode cnn; overrides the config's seg_model),
//! image_topic (/csi/image), points_topic (/csi/points), frame_id (lidar_link), every_nth (1).

use futures::{executor::LocalPool, stream::StreamExt, task::LocalSpawnExt};
use hdm_core::camera::{CameraConfig, Mode, Perception};
use r2r::sensor_msgs::msg::{Image, PointCloud2, PointField};
use r2r::QosProfile;
use std::time::Instant;

fn param<T>(node: &r2r::Node, name: &str, d: T) -> T
where
    r2r::ParameterValue: TryInto<T, Error = r2r::WrongParameterType>,
{
    node.get_parameter::<T>(name).unwrap_or(d)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = r2r::Context::create()?;
    let mut node = r2r::Node::create(ctx, "camera_lane", "")?;
    let cfg_path: String = param(&node, "camera_config", String::new());
    let mut cfg: CameraConfig = if cfg_path.is_empty() { CameraConfig::default() } else { serde_yaml::from_str(&std::fs::read_to_string(&cfg_path)?)? };
    let mode = match param(&node, "mode", "adaptive".to_string()).as_str() {
        "gazebo" => Mode::Gazebo,
        "cnn" => Mode::Cnn,
        _ => Mode::Adaptive,
    };
    let seg_model: String = param(&node, "seg_model", String::new());
    if !seg_model.is_empty() {
        cfg.seg_model = seg_model;
    }
    let image_topic: String = param(&node, "image_topic", "/csi/image".to_string());
    let points_topic: String = param(&node, "points_topic", "/csi/points".to_string());
    let frame_id: String = param(&node, "frame_id", "lidar_link".to_string());
    let every: i64 = param(&node, "every_nth", 1i64);
    let logger = node.logger().to_string();
    r2r::log_info!(&logger, "camera_lane: {image_topic} -> {points_topic} mode={mode:?} config='{cfg_path}'");

    let mut per = Perception::try_new(cfg, mode)?;
    let mut sub = node.subscribe::<Image>(&image_topic, QosProfile::sensor_data())?;
    let publisher = node.create_publisher::<PointCloud2>(&points_topic, QosProfile::sensor_data())?;
    let mut pool = LocalPool::new();
    let spawner = pool.spawner();
    spawner.spawn_local(async move {
        let (mut pts, mut bgr, mut n, mut ms_sum) = (Vec::new(), Vec::new(), 0u64, 0.0f64);
        while let Some(img) = sub.next().await {
            n += 1;
            if (n - 1) % every.max(1) as u64 != 0 {
                continue;
            }
            let (w, h, step) = (img.width as usize, img.height as usize, img.step as usize);
            let t0 = Instant::now();
            let src: &[u8] = match img.encoding.as_str() {
                "bgr8" => &img.data,
                "rgb8" => {
                    bgr.resize(w * h * 3, 0);
                    for y in 0..h {
                        for x in 0..w {
                            let s = y * step + 3 * x;
                            let d = 3 * (y * w + x);
                            bgr[d] = img.data[s + 2];
                            bgr[d + 1] = img.data[s + 1];
                            bgr[d + 2] = img.data[s];
                        }
                    }
                    &bgr
                }
                e => {
                    r2r::log_error!(&logger, "unsupported image encoding {e} (need rgb8 or bgr8)");
                    continue;
                }
            };
            let stride = if img.encoding == "bgr8" { step } else { 3 * w };
            per.process(src, w, h, stride, &mut pts);
            let zf = -per.cam.cfg.frame_z;
            let n_pts = pts.len() + per.line.len();
            let mut data = Vec::with_capacity(n_pts * 16);
            let edge = per.edge.clone();
            let labelled = pts.iter().enumerate().map(|(i, p)| [p[0], p[1], p[2], if edge.contains(&i) { 2.0 } else { 0.0 }]).chain(per.line.iter().map(|q| [q[0], q[1], zf, 1.0]));
            for p in labelled {
                for v in p {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
            let field = |name: &str, offset: u32| PointField { name: name.into(), offset, datatype: 7, count: 1 };
            let mut header = img.header.clone();
            header.frame_id = frame_id.clone();
            let msg = PointCloud2 {
                header,
                height: 1,
                width: n_pts as u32,
                fields: vec![field("x", 0), field("y", 4), field("z", 8), field("label", 12)],
                is_bigendian: false,
                point_step: 16,
                row_step: 16 * n_pts as u32,
                data,
                is_dense: true,
            };
            let _ = publisher.publish(&msg);
            ms_sum += t0.elapsed().as_secs_f64() * 1000.0;
            if n % 100 == 0 {
                r2r::log_info!(&logger, "{n} frames, {:.1} ms per frame, {} points, {} line points", ms_sum / (n as f64 / every.max(1) as f64), pts.len(), per.line.len());
            }
        }
    })?;
    loop {
        node.spin_once(std::time::Duration::from_millis(20));
        pool.run_until_stalled();
    }
}
