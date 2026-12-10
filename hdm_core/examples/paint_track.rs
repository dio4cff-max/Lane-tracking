//! Track painted lane lines over a sequence of paint point files (parity check against lanecam.py).
//!     paint_track DIR        (DIR/NNNNN.paint: "x y" per line, robot base frame; robot standing still)
//! Prints per frame: name, left a b, right a b (nan when none).
use hdm_core::centre_line::{CentreLine, CentreLineP};
use hdm_core::types::Pose2;
fn main() {
    let d = std::env::args().nth(1).expect("DIR");
    let mut files: Vec<_> = std::fs::read_dir(&d).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "paint")).collect();
    files.sort();
    let p = CentreLineP::default();
    let mut c = CentreLine::default();
    let ab = |l: Option<hdm_core::types::Line>| l.map_or("nan nan".to_string(), |l| format!("{} {}", l.a, l.b));
    for f in &files {
        c.clear_points();
        for ln in std::fs::read_to_string(f).unwrap().lines() {
            let v: Vec<f32> = ln.split_whitespace().map(|t| t.parse().unwrap()).collect();
            if v.len() == 2 {
                c.push(&p, v[0], v[1]);
            }
        }
        c.update(&p, Pose2::default());
        println!("{} {} {}", f.file_stem().unwrap().to_string_lossy(), ab(c.left()), ab(c.right()));
    }
}
