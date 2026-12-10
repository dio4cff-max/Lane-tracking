//! Parity and speed check of the plain-Rust walkway CNN against the numpy / PyTorch reference.
//!     seg_cnn_check MODEL.bin DIR W H [repeats]
//! Reads DIR/*.bgr (raw packed BGR, W x H), writes DIR/<name>.cls (one class byte per pixel) and
//! prints the median time per frame.
use hdm_core::seg_cnn::SegNet;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let reps: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(5);
    let mut net = SegNet::load(&a[1]).unwrap_or_else(|e| panic!("{e}"));
    let mut files: Vec<_> = std::fs::read_dir(&a[2]).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bgr")).collect();
    files.sort();
    let mut out = vec![0u8; w * h];
    let mut t = Vec::new();
    for f in &files {
        let img = std::fs::read(f).unwrap();
        for _ in 0..reps {
            let t0 = Instant::now();
            net.classes(&img, w, h, &mut out);
            t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        std::fs::write(f.with_extension("cls"), &out).unwrap();
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{} frames, median {:.2} ms/frame, min {:.2} ms", files.len(), t[t.len() / 2], t[0]);
}
