//! One scan at a given pose in a scene: `probe_pose -- junction_left2 25.09 2.32 103.4`
use hdm_core::sim::{scenarios, Lidar};
use hdm_core::{Hdm, Pose2};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let s = scenarios::all().into_iter().find(|s| s.name == a[1]).unwrap();
    let pose = Pose2::new(a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse::<f32>().unwrap().to_radians());
    let mut hdm = Hdm::new(s.params.clone()).unwrap();
    let (mut pts, mut rng) = (Vec::new(), 7u32);
    for k in 0..3 {
        Lidar::default().scan(&s.world, pose, &mut pts, &mut rng);
        hdm.begin_scan(0.5);
        for q in &pts { hdm.ingest(q.x, q.y, q.z); }
        let o = hdm.process_scan(pose, 0.5, k as f64 * 0.1);
        println!("scan {k}: level={:?} drop={:?} obs={:?} L={:?} R={:?} near={:?} mode={:?} cands={:?} open={}", o.level, o.drop_dist, o.obstacle_dist, o.left, o.right, o.near, o.mode, o.candidates, o.openings_confirmed);
    }
}
