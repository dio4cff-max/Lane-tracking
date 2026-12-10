//! Feed a recorded point cloud (CSV x,y,z in the sensor frame) to the node a few times
//! at a fixed pose and print what it sees.  `cloud_probe params.yaml cloud.csv`
use hdm_core::{Hdm, Params, Pose2};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p: Params = serde_yaml::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let pts: Vec<(f32, f32, f32)> = std::fs::read_to_string(&a[2]).unwrap().lines().map(|l| {
        let v: Vec<f32> = l.split(',').map(|t| t.parse().unwrap()).collect();
        (v[0], v[1], v[2])
    }).collect();
    let mut h = Hdm::new(p).unwrap();
    for k in 0..5 {
        h.begin_scan(0.0);
        for q in &pts { h.ingest(q.0, q.1, q.2); }
        let o = h.process_scan(Pose2::default(), 0.0, k as f64 * 0.1);
        println!("{k}: L={:?} R={:?} w={:?} d={:?} level={:?} mode={:?} conf={}", o.left, o.right, o.width, o.obstacle_dist, o.level, o.mode, o.confidence);
    }
}
