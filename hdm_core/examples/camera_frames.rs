//! Run hdm_core::camera on raw BGR frames (for the frame-by-frame check against lanecam.py).
//!   camera_frames CONFIG.yaml MODE IN_DIR OUT_DIR   (MODE adaptive | gazebo | cnn=MODEL.bin)   (IN_DIR: NNNNN.bgr files + size.txt "w h")
//! Writes OUT_DIR/NNNNN.txt (points), NNNNN.line.txt (painted-line floor points, base frame) and
//! lines.csv (tracked nearest painted line left and right of the robot, as the core does).
use hdm_core::camera::{CameraConfig, Mode, Perception};
use hdm_core::centre_line::{CentreLine, CentreLineP};
use hdm_core::types::Pose2;
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut cfg: CameraConfig = serde_yaml::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    // MODE: adaptive | gazebo | cnn=PATH/seg_model.bin
    let mode = match a[2].as_str() {
        "adaptive" => Mode::Adaptive,
        m if m.starts_with("cnn=") => {
            cfg.seg_model = m[4..].to_string();
            Mode::Cnn
        }
        _ => Mode::Gazebo,
    };
    let size = std::fs::read_to_string(format!("{}/size.txt", a[3])).unwrap();
    let v: Vec<usize> = size.split_whitespace().map(|t| t.parse().unwrap()).collect();
    let mut files: Vec<_> = std::fs::read_dir(&a[3]).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bgr")).collect();
    files.sort();
    let mut per = Perception::new(cfg, mode);
    let mut pts = Vec::new();
    std::fs::create_dir_all(&a[4]).unwrap();
    let mut total = 0.0;
    let fx = per.cam.cfg.frame_x;
    let cp = CentreLineP::default();
    let mut track = CentreLine::default();
    let mut csv = std::fs::File::create(format!("{}/lines.csv", a[4])).unwrap();
    writeln!(csv, "frame,n_paint,left_a,left_b,right_a,right_b,pitch_deg,pitch_est").unwrap();
    for f in &files {
        let raw = std::fs::read(f).unwrap();
        let t0 = std::time::Instant::now();
        per.process(&raw, v[0], v[1], 3 * v[0], &mut pts);
        total += t0.elapsed().as_secs_f64();
        let mut o = std::fs::File::create(format!("{}/{}.txt", a[4], f.file_stem().unwrap().to_string_lossy())).unwrap();
        for p in &pts { writeln!(o, "{} {} {}", p[0], p[1], p[2]).unwrap(); }
        let stem = f.file_stem().unwrap().to_string_lossy().to_string();
        let mut o = std::fs::File::create(format!("{}/{}.line.txt", a[4], stem)).unwrap();
        track.clear_points();
        for q in &per.line {
            writeln!(o, "{} {}", q[0] + fx, q[1]).unwrap();
            track.push(&cp, q[0] + fx, q[1]);
        }
        track.update(&cp, Pose2::default());
        let ab = |l: Option<hdm_core::types::Line>| l.map_or("nan,nan".to_string(), |l| format!("{},{}", l.a, l.b));
        let est = per.pitch.as_ref().and_then(|p| p.last).map_or("nan".to_string(), |t| t.to_string());
        writeln!(csv, "{stem},{},{},{},{},{est}", per.line.len(), ab(track.left()), ab(track.right()), per.cam.cfg.pitch_deg).unwrap();
    }
    eprintln!("{} frames, {:.2} ms per frame", files.len(), 1000.0 * total / files.len().max(1) as f64);
}
