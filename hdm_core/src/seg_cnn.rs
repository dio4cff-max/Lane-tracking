//! Small walkway segmentation CNN, plain Rust (no ML runtime): class per pixel, 0 other,
//! 1 walkway, 2 yellow painted line.
//!
//! The network is trained in PyTorch (`hdm_sim/camera_lane/seg/model.py`, `train.py`) and exported
//! with batch norm folded into the convolutions as `seg_model.bin`:
//! `b"SEG1"`, u32 layer count, then per layer u32 cout, cin per group, k, groups; f32 weights
//! `[cout][cin_g][k][k]`; f32 bias `[cout]` (little endian). The layer order and the stride /
//! dilation / ReLU of each layer are fixed by the architecture ([`SPEC`]); the numpy reference
//! `seg/infer_np.py` does the same arithmetic.
//!
//! Input: the processing image (BGR, `w` × `h`, both even), halved by a 2 × 2 mean as in training.
//! About 29 MFLOPs for 320 × 180. Buffers are reused between frames.

#[allow(unused_imports)]
use crate::prelude::*;

/// (stride, dilation, relu) per layer, in file order (model.LAYERS).
const SPEC: [(usize, usize, bool); 17] = [
    (2, 1, true),  // stem 3x3 3->16
    (2, 1, true),  // b1.dw
    (1, 1, true),  // b1.pw 16->32
    (1, 1, true),  // b2.dw
    (1, 1, true),  // b2.pw
    (2, 1, true),  // b3.dw
    (1, 1, true),  // b3.pw 32->64
    (1, 2, true),  // b4.dw (dilation 2)
    (1, 1, true),  // b4.pw
    (1, 4, true),  // b5.dw (dilation 4)
    (1, 1, true),  // b5.pw
    (1, 1, false), // se 64->64 (sigmoid gate on the global mean)
    (1, 1, true),  // d1.dw (96)
    (1, 1, true),  // d1.pw 96->32
    (1, 1, true),  // d2.dw (48)
    (1, 1, true),  // d2.pw 48->16
    (1, 1, false), // head 16->3
];

pub const CLASSES: usize = 3;

struct Layer {
    cout: usize,
    cin_g: usize,
    k: usize,
    groups: usize,
    s: usize,
    d: usize,
    relu: bool,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// Feature map, channel-major (c, h, w).
#[derive(Default, Clone)]
struct T {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

impl T {
    fn shape(&mut self, c: usize, h: usize, w: usize) {
        self.c = c;
        self.h = h;
        self.w = w;
        self.d.clear();
        self.d.resize(c * h * w, 0.0);
    }
}

pub struct SegNet {
    l: Vec<Layer>,
    x: T,
    s1: T,
    s2: T,
    a: T,
    b: T,
    c: T,
    cat: T,
    up_lo: T,
}

impl SegNet {
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 8 || &buf[..4] != b"SEG1" {
            return Err("not a SEG1 model file".into());
        }
        let u32_at = |o: usize| -> Result<usize, String> {
            buf.get(o..o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize).ok_or_else(|| "model file truncated".to_string())
        };
        let n = u32_at(4)?;
        if n != SPEC.len() {
            return Err(format!("model has {n} layers, this build expects {}", SPEC.len()));
        }
        let mut off = 8;
        let mut l = Vec::with_capacity(n);
        for &(s, d, relu) in SPEC.iter() {
            let (cout, cin_g, k, groups) = (u32_at(off)?, u32_at(off + 4)?, u32_at(off + 8)?, u32_at(off + 12)?);
            off += 16;
            let mut f = |len: usize| -> Result<Vec<f32>, String> {
                let b = buf.get(off..off + 4 * len).ok_or_else(|| "model file truncated".to_string())?;
                off += 4 * len;
                Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            };
            let w = f(cout * cin_g * k * k)?;
            let b = f(cout)?;
            l.push(Layer { cout, cin_g, k, groups, s, d, relu, w, b });
        }
        if off != buf.len() {
            return Err("trailing bytes in model file".into());
        }
        let ok = l[0].k == 3 && l[0].cin_g == 3 && l[16].cout == CLASSES && l.iter().all(|y| y.groups == 1 || y.groups == y.cout && y.cin_g == 1);
        if !ok {
            return Err("unexpected layer shapes in model file".into());
        }
        Ok(Self { l, x: T::default(), s1: T::default(), s2: T::default(), a: T::default(), b: T::default(), c: T::default(), cat: T::default(), up_lo: T::default() })
    }

    #[cfg(feature = "std")]
    pub fn load(path: &str) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::from_bytes(&b).map_err(|e| format!("{path}: {e}"))
    }

    /// BGR image `w` × `h` (3 bytes per pixel, packed) → class per pixel into `out` (len w*h).
    pub fn classes(&mut self, bgr: &[u8], w: usize, h: usize, out: &mut [u8]) {
        assert!(w % 2 == 0 && h % 2 == 0 && bgr.len() >= 3 * w * h && out.len() >= w * h);
        self.forward(bgr, w, h);
        // logits (80 x 45) -> w x h, bilinear, then argmax
        let lo = &self.a;
        let (xi, yi) = (interp(w, lo.w), interp(h, lo.h));
        let plane = lo.h * lo.w;
        for (oy, &(y0, y1, fy)) in yi.iter().enumerate() {
            for (ox, &(x0, x1, fx)) in xi.iter().enumerate() {
                let mut best = (f32::NEG_INFINITY, 0u8);
                for ch in 0..CLASSES {
                    let p = &lo.d[ch * plane..];
                    let top = p[y0 * lo.w + x0] * (1.0 - fx) + p[y0 * lo.w + x1] * fx;
                    let bot = p[y1 * lo.w + x0] * (1.0 - fx) + p[y1 * lo.w + x1] * fx;
                    let v = top * (1.0 - fy) + bot * fy;
                    if v > best.0 {
                        best = (v, ch as u8);
                    }
                }
                out[oy * w + ox] = best.1;
            }
        }
    }

    /// Logits at half the network input (into `self.a`).
    fn forward(&mut self, bgr: &[u8], w: usize, h: usize) {
        let (iw, ih) = (w / 2, h / 2);
        self.x.shape(3, ih, iw);
        for y in 0..ih {
            for x in 0..iw {
                for ch in 0..3 {
                    // BGR -> RGB, 0..1, 2 x 2 mean
                    let src = 2 - ch;
                    let p = |yy: usize, xx: usize| bgr[3 * (yy * w + xx) + src] as f32 / 255.0;
                    let v = 0.25 * (p(2 * y, 2 * x) + p(2 * y + 1, 2 * x) + p(2 * y, 2 * x + 1) + p(2 * y + 1, 2 * x + 1));
                    self.x.d[(ch * ih + y) * iw + x] = v;
                }
            }
        }
        let l = &self.l;
        conv(&l[0], &self.x, &mut self.s1);
        // b1 (stride 2, 16 -> 32), b2 (residual)
        conv(&l[1], &self.s1, &mut self.a);
        conv(&l[2], &self.a, &mut self.b);
        conv(&l[3], &self.b, &mut self.a);
        conv(&l[4], &self.a, &mut self.s2);
        add(&mut self.s2, &self.b);
        // b3 (stride 2, 32 -> 64), b4, b5 (residual, dilated)
        conv(&l[5], &self.s2, &mut self.a);
        conv(&l[6], &self.a, &mut self.b);
        for (dw, pw) in [(7, 8), (9, 10)] {
            conv(&l[dw], &self.b, &mut self.a);
            conv(&l[pw], &self.a, &mut self.c);
            add(&mut self.b, &self.c);
        }
        // squeeze-excitation on the global mean
        let y = &mut self.b;
        let plane = y.h * y.w;
        let m: Vec<f32> = (0..y.c).map(|ch| y.d[ch * plane..(ch + 1) * plane].iter().sum::<f32>() / plane as f32).collect();
        let se = &l[11];
        for co in 0..se.cout {
            let z = se.b[co] + (0..se.cin_g).map(|ci| se.w[co * se.cin_g + ci] * m[ci]).sum::<f32>();
            let g = 1.0 / (1.0 + (-z).exp());
            y.d[co * plane..(co + 1) * plane].iter_mut().for_each(|v| *v *= g);
        }
        // decoder: up to s2, concat, d1; up to s1, concat, d2; head
        upsample_cat(&self.b, &self.s2, &mut self.cat);
        conv(&l[12], &self.cat, &mut self.a);
        conv(&l[13], &self.a, &mut self.c);
        upsample_cat(&self.c, &self.s1, &mut self.cat);
        conv(&l[14], &self.cat, &mut self.a);
        conv(&l[15], &self.a, &mut self.up_lo);
        conv(&l[16], &self.up_lo, &mut self.a);
    }
}

fn add(y: &mut T, x: &T) {
    debug_assert_eq!(y.d.len(), x.d.len());
    y.d.iter_mut().zip(&x.d).for_each(|(a, b)| *a += b);
}

/// Source indices and weight for bilinear resampling, align_corners = False (as PyTorch).
fn interp(n_out: usize, n_in: usize) -> Vec<(usize, usize, f32)> {
    (0..n_out)
        .map(|o| {
            let src = (((o as f64 + 0.5) * n_in as f64 / n_out as f64) - 0.5).max(0.0);
            let i0 = (src.floor() as usize).min(n_in - 1);
            let i1 = (i0 + 1).min(n_in - 1);
            (i0, i1, (src - i0 as f64) as f32)
        })
        .collect()
}

/// `cat` = [upsample(x to skip's size), skip] along channels.
fn upsample_cat(x: &T, skip: &T, cat: &mut T) {
    let (h, w) = (skip.h, skip.w);
    cat.shape(x.c + skip.c, h, w);
    let (xi, yi) = (interp(w, x.w), interp(h, x.h));
    for ch in 0..x.c {
        let p = &x.d[ch * x.h * x.w..(ch + 1) * x.h * x.w];
        let o = &mut cat.d[ch * h * w..(ch + 1) * h * w];
        for (oy, &(y0, y1, fy)) in yi.iter().enumerate() {
            for (ox, &(x0, x1, fx)) in xi.iter().enumerate() {
                let top = p[y0 * x.w + x0] * (1.0 - fx) + p[y0 * x.w + x1] * fx;
                let bot = p[y1 * x.w + x0] * (1.0 - fx) + p[y1 * x.w + x1] * fx;
                o[oy * w + ox] = top * (1.0 - fy) + bot * fy;
            }
        }
    }
    cat.d[x.c * h * w..].copy_from_slice(&skip.d);
}

fn conv(l: &Layer, x: &T, y: &mut T) {
    if l.k == 1 {
        pointwise(l, x, y);
    } else if l.groups == 1 {
        full3(l, x, y);
    } else {
        depthwise3(l, x, y);
    }
    if l.relu {
        y.d.iter_mut().for_each(|v| *v = v.max(0.0));
    }
}

fn out_size(n: usize, l: &Layer) -> usize {
    let p = l.d * (l.k / 2);
    (n + 2 * p - l.d * (l.k - 1) - 1) / l.s + 1
}

fn pointwise(l: &Layer, x: &T, y: &mut T) {
    debug_assert_eq!(l.cin_g, x.c);
    let plane = x.h * x.w;
    y.shape(l.cout, x.h, x.w);
    for co in 0..l.cout {
        let o = &mut y.d[co * plane..(co + 1) * plane];
        o.fill(l.b[co]);
        for ci in 0..x.c {
            let wv = l.w[co * l.cin_g + ci];
            let xin = &x.d[ci * plane..(ci + 1) * plane];
            o.iter_mut().zip(xin).for_each(|(a, &b)| *a += wv * b);
        }
    }
}

fn depthwise3(l: &Layer, x: &T, y: &mut T) {
    debug_assert_eq!(l.cout, x.c);
    let (ho, wo) = (out_size(x.h, l), out_size(x.w, l));
    let (s, d) = (l.s, l.d as isize);
    y.shape(l.cout, ho, wo);
    for ch in 0..x.c {
        let p = &x.d[ch * x.h * x.w..(ch + 1) * x.h * x.w];
        let k = &l.w[ch * 9..ch * 9 + 9];
        let o = &mut y.d[ch * ho * wo..(ch + 1) * ho * wo];
        for oy in 0..ho {
            let cy = (oy * s) as isize;
            for ox in 0..wo {
                let cx = (ox * s) as isize;
                let mut acc = l.b[ch];
                for i in 0..3isize {
                    let yy = cy + (i - 1) * d;
                    if yy < 0 || yy >= x.h as isize {
                        continue;
                    }
                    let row = &p[yy as usize * x.w..];
                    for j in 0..3isize {
                        let xx = cx + (j - 1) * d;
                        if xx >= 0 && xx < x.w as isize {
                            acc += k[(i * 3 + j) as usize] * row[xx as usize];
                        }
                    }
                }
                o[oy * wo + ox] = acc;
            }
        }
    }
}

fn full3(l: &Layer, x: &T, y: &mut T) {
    debug_assert_eq!(l.cin_g, x.c);
    let (ho, wo) = (out_size(x.h, l), out_size(x.w, l));
    let (s, d) = (l.s, l.d as isize);
    y.shape(l.cout, ho, wo);
    for co in 0..l.cout {
        let o = &mut y.d[co * ho * wo..(co + 1) * ho * wo];
        for oy in 0..ho {
            for ox in 0..wo {
                let (cy, cx) = ((oy * s) as isize, (ox * s) as isize);
                let mut acc = l.b[co];
                for ci in 0..x.c {
                    let p = &x.d[ci * x.h * x.w..];
                    let k = &l.w[(co * x.c + ci) * 9..];
                    for i in 0..3isize {
                        let yy = cy + (i - 1) * d;
                        if yy < 0 || yy >= x.h as isize {
                            continue;
                        }
                        for j in 0..3isize {
                            let xx = cx + (j - 1) * d;
                            if xx >= 0 && xx < x.w as isize {
                                acc += k[(i * 3 + j) as usize] * p[yy as usize * x.w + xx as usize];
                            }
                        }
                    }
                }
                o[oy * wo + ox] = acc;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_matches_pytorch_half_pixel_rule() {
        // 2 -> 4: sources -0.25(clamped 0), 0.25, 0.75, 1.25(i0 = 1, i1 clamped to 1)
        let v = interp(4, 2);
        assert_eq!((v[0].0, v[0].1), (0, 1));
        assert!(v[0].2.abs() < 1e-6);
        assert!((v[1].2 - 0.25).abs() < 1e-6 && (v[2].2 - 0.75).abs() < 1e-6);
        assert_eq!((v[3].0, v[3].1), (1, 1));
    }

    #[test]
    fn rejects_bad_files() {
        assert!(SegNet::from_bytes(b"NOPE\0\0\0\0").is_err());
        assert!(SegNet::from_bytes(b"SEG1\x11\0\0\0").is_err()); // 17 layers announced, none present
    }
}
