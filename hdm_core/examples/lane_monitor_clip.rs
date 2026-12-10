//! Run the camera lane monitor (hdm_core::camera + hdm_core::lane_monitor, as camera_lane_node +
//! lane_monitor_node do on the robot) on a clip, frames piped in as raw BGR:
//!
//!   ffmpeg -i CLIP -vf fps=5,scale=960:540 -f rawvideo -pix_fmt bgr24 - \
//!     | lane_monitor_clip CAMERA.yaml MODE W H FPS OUT.csv [MONITOR.yaml]
//!
//! MODE: adaptive | cnn=PATH/seg_model.bin. No odometry on a clip: every frame uses the same pose
//! (the cart moves slowly; lines are re-fitted every frame). Writes one CSV row per frame.
use hdm_core::camera::{CameraConfig, Mode, Perception};
use hdm_core::lane_monitor::{LaneMonitor, LaneMonitorP};
use hdm_core::types::Pose2;
use std::io::{Read, Write};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: lane_monitor_clip CAMERA.yaml MODE W H FPS OUT.csv [MONITOR.yaml]");
        std::process::exit(2);
    }
    let mut cfg: CameraConfig = serde_yaml::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let mode = match a[2].as_str() {
        m if m.starts_with("cnn=") => {
            cfg.seg_model = m[4..].to_string();
            Mode::Cnn
        }
        "gazebo" => Mode::Gazebo,
        _ => Mode::Adaptive,
    };
    let (w, h): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let fps: f64 = a[5].parse().unwrap();
    let p: LaneMonitorP = a.get(7).map_or_else(LaneMonitorP::default, |f| serde_yaml::from_str(&std::fs::read_to_string(f).unwrap()).unwrap());
    let mut per = Perception::try_new(cfg, mode).unwrap();
    let fx = per.cam.cfg.frame_x;
    let mut mon = LaneMonitor::default();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[6]).unwrap());
    writeln!(out, "t,state,raw,offset,width,margin_l,margin_r,heading,left,right,paint_seen,n_paint,n_edge,pitch_deg,ms,pl_a,pl_b,pr_a,pr_b,el_a,el_b,er_a,er_b").unwrap();
    // DUMP_POINTS=1: every frame's paint (1) and edge (2) points in OUT.pts ("frame kind x y", base frame)
    let mut dump = std::env::var("DUMP_POINTS").ok().map(|_| std::io::BufWriter::new(std::fs::File::create(format!("{}.pts", a[6])).unwrap()));
    let mut buf = vec![0u8; w * h * 3];
    let mut pts = Vec::new();
    let stdin = std::io::stdin();
    let mut inp = stdin.lock();
    let mut k = 0usize;
    let name = |v: serde_json::Value| v.as_str().unwrap_or("").to_string();
    while inp.read_exact(&mut buf).is_ok() {
        let t0 = std::time::Instant::now();
        per.process(&buf, w, h, 3 * w, &mut pts);
        mon.begin();
        let (mut np, mut ne) = (0, 0);
        for q in &per.line {
            mon.push_paint(&p, q[0] + fx, q[1]);
            np += 1;
        }
        for i in per.edge.clone() {
            mon.push_edge(&p, pts[i][0] + fx, pts[i][1]);
            ne += 1;
        }
        let st = mon.update(&p, Pose2::default());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(d) = dump.as_mut() {
            for q in &per.line {
                writeln!(d, "{k} 1 {:.3} {:.3}", q[0] + fx, q[1]).unwrap();
            }
            for i in per.edge.clone() {
                writeln!(d, "{k} 2 {:.3} {:.3}", pts[i][0] + fx, pts[i][1]).unwrap();
            }
        }
        let ab = |l: Option<hdm_core::types::Line>| l.map_or("nan,nan".to_string(), |l| format!("{:.3},{:.4}", l.a, l.b));
        let ls = mon.lines();
        let lines = format!("{},{},{},{}", ab(ls[0]), ab(ls[1]), ab(ls[2]), ab(ls[3]));
        writeln!(
            out,
            "{:.2},{},{},{:.3},{:.3},{:.3},{:.3},{:.4},{:?},{:?},{},{np},{ne},{:.2},{ms:.2},{lines}",
            k as f64 / fps,
            name(serde_json::to_value(st.state).unwrap()),
            name(serde_json::to_value(st.raw).unwrap()),
            st.offset,
            st.width,
            st.margin_l,
            st.margin_r,
            st.heading,
            st.left,
            st.right,
            st.paint_seen as u8,
            per.cam.cfg.pitch_deg
        )
        .unwrap();
        k += 1;
    }
    eprintln!("{k} frames");
}
