//! Camera lane perception: one wide camera on a flat walkway → the same kind of points a 3D LiDAR
//! gives (ground, walkway edge as a "virtual curb", object columns with their measured height), so
//! the rest of the pipeline drives on a camera unchanged.
//!
//! Port of `hdm_sim/camera_lane/lanecam.py` (same rules, checked frame by frame against it).
//!
//! * [`Camera`]: geometry from [`CameraConfig`] (field of view or calibration with distortion,
//!   height, pitch, roll). For every pixel of the processing image it precomputes where the ray
//!   meets the floor (inverse perspective mapping), once.
//! * [`Perception::process`]: downscale (area average) → HSV → walkway / off-walkway ground / sky
//!   masks ([`Mode::Gazebo`] fixed colours, [`Mode::Adaptive`] walkway colour learnt every frame
//!   from the floor just ahead) → points.
//!
//!   [`Mode::Cnn`]: a small CNN ([`crate::seg_cnn`]) that labels walkway / yellow line / other and
//!   was trained with synthetic shadows and sun patches (the colour rules split shaded paving off).
//! * Yellow painted centre line ([`Mode::Adaptive`]; class 2 in [`Mode::Cnn`]): thin yellow stripes with paving on both
//!   sides; kept as walkway and returned separately in [`Perception::line`] for the lane rule.
//!
//! The image buffers are allocated once in [`Perception::new`]; per frame only small tables
//! (one entry per connected region) are allocated.

#[allow(unused_imports)]
use crate::prelude::*;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    pub image_width: u32,
    pub image_height: u32,
    pub process_width: u32,
    /// Horizontal field of view, used when no calibration (fx..cy) is given.
    pub hfov_deg: f32,
    pub fx: Option<f32>,
    pub fy: Option<f32>,
    pub cx: Option<f32>,
    pub cy: Option<f32>,
    /// k1 k2 p1 p2 k3 (OpenCV model).
    pub dist: Vec<f32>,
    /// Lens ahead of the robot base (m).
    pub cam_x: f32,
    /// Lens above the floor (m).
    pub height: f32,
    /// Downward tilt (deg).
    pub pitch_deg: f32,
    /// Right side down positive (deg).
    pub roll_deg: f32,
    /// Origin of the node's sensor frame on the robot (the configured mount).
    pub frame_x: f32,
    pub frame_z: f32,
    pub max_range: f32,
    /// Estimate the downward tilt from the image ([`PitchTracker`]); `pitch_deg` is then only the
    /// start value (raised to [`PitchTracker::START_DEG`]).
    pub auto_pitch: bool,
    /// Walkway CNN weights (`seg_model.bin`) for [`Mode::Cnn`].
    pub seg_model: String,
    /// Paint blobs wider than this on the ground (m, across their main direction) are not lane
    /// lines: arrows, symbols, sun patches (0 = keep all).
    pub paint_max_width: f32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            image_width: 640,
            image_height: 360,
            process_width: 320,
            hfov_deg: 102.0,
            fx: None,
            fy: None,
            cx: None,
            cy: None,
            dist: Vec::new(),
            cam_x: 0.3,
            height: 0.8,
            pitch_deg: 15.0,
            roll_deg: 0.0,
            frame_x: 0.2,
            frame_z: 0.45,
            max_range: 12.0,
            auto_pitch: false,
            seg_model: String::new(),
            paint_max_width: 0.35,
        }
    }
}

/// Height given to walkway-edge points (a curb the pipeline can see).
pub const CURB_Z: f32 = 0.12;

pub struct Camera {
    pub cfg: CameraConfig,
    pub w: usize,
    pub h: usize,
    pub gx: Vec<f32>,
    pub gy: Vec<f32>,
    pub below: Vec<bool>,
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
    pub dz: Vec<f32>,
    /// Unit ray of every pixel in the camera body frame before pitch (x fwd, y left, z up).
    pub ray: Vec<[f32; 3]>,
    /// Focal length in processing pixels.
    pub f: f32,
    pub horizon_row: usize,
}

impl Camera {
    pub fn new(cfg: CameraConfig) -> Self {
        let w = cfg.process_width as usize;
        let h = ((cfg.process_width as f32) * cfg.image_height as f32 / cfg.image_width as f32).round() as usize;
        let s = w as f32 / cfg.image_width as f32;
        let (fx, fy, cx, cy, dist) = match (cfg.fx, cfg.fy, cfg.cx, cfg.cy) {
            (Some(fx), Some(fy), Some(cx), Some(cy)) => {
                let mut d = [0.0f32; 5];
                for (k, v) in cfg.dist.iter().take(5).enumerate() {
                    d[k] = *v;
                }
                (fx * s, fy * s, cx * s, cy * s, d)
            }
            _ => {
                let f = (w as f32 / 2.0) / (cfg.hfov_deg.to_radians() / 2.0).tan();
                (f, f, (w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0, [0.0; 5])
            }
        };
        let has_dist = dist.iter().any(|v| *v != 0.0);
        let n = w * h;
        let (mut gx, mut gy, mut below) = (vec![0.0f32; n], vec![0.0f32; n], vec![false; n]);
        let (mut dxv, mut dyv, mut dzv) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        let mut ray = vec![[0.0f32; 3]; n];
        let (sr, cr) = cfg.roll_deg.to_radians().sin_cos();
        let (sp, cp) = cfg.pitch_deg.to_radians().sin_cos();
        let mut horizon_row = h;
        for v in 0..h {
            for u in 0..w {
                let (mut xn, mut yn) = ((u as f32 - cx) / fx, (v as f32 - cy) / fy);
                if has_dist {
                    (xn, yn) = undistort(xn, yn, &dist);
                }
                let (bx, by0, bz0) = (1.0f32, -xn, -yn);
                let (by, bz) = (cr * by0 - sr * bz0, sr * by0 + cr * bz0);
                let (dx, dz) = (cp * bx + sp * bz, -sp * bx + cp * bz);
                let i = v * w + u;
                let nr = (bx * bx + by * by + bz * bz).sqrt();
                ray[i] = [bx / nr, by / nr, bz / nr];
                dxv[i] = dx;
                dyv[i] = by;
                dzv[i] = dz;
                if dz < -1e-4 {
                    let t = -cfg.height / dz;
                    gx[i] = cfg.cam_x + t * dx;
                    gy[i] = t * by;
                    if (gx[i] - cfg.cam_x).hypot(gy[i]) < cfg.max_range {
                        below[i] = true;
                        horizon_row = horizon_row.min(v);
                    }
                }
            }
        }
        if horizon_row == h {
            horizon_row = 0;
        }
        Self { cfg, w, h, gx, gy, below, dx: dxv, dy: dyv, dz: dzv, ray, f: fx, horizon_row }
    }

    /// Rebuild the floor geometry for another downward tilt (allocates; done only when it changes).
    pub fn set_pitch(&mut self, pitch_deg: f32) {
        *self = Camera::new(CameraConfig { pitch_deg, ..self.cfg.clone() });
    }
}

/// Inverse of the OpenCV distortion model, by fixed-point iteration (as cv::undistortPoints).
fn undistort(xd: f32, yd: f32, d: &[f32; 5]) -> (f32, f32) {
    let (k1, k2, p1, p2, k3) = (d[0], d[1], d[2], d[3], d[4]);
    let (mut x, mut y) = (xd, yd);
    for _ in 0..20 {
        let r2 = x * x + y * y;
        let icdist = 1.0 / (1.0 + ((k3 * r2 + k2) * r2 + k1) * r2);
        let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        x = (xd - dx) * icdist;
        y = (yd - dy) * icdist;
    }
    (x, y)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Fixed colour rules for the Gazebo site.
    Gazebo,
    /// Walkway colour (Lab) and texture learnt every frame from the floor 1.2–3 m ahead.
    Adaptive,
    /// Small CNN trained on labelled walkway frames with heavy shadow / sun augmentation
    /// ([`crate::seg_cnn`], weights from `CameraConfig::seg_model`).
    Cnn,
}

/// Reused buffers and the adaptive colour model.
pub struct Perception {
    pub cam: Camera,
    pub mode: Mode,
    small: Vec<u8>,
    hh: Vec<u8>,
    ss: Vec<u8>,
    vv: Vec<u8>,
    pub walk: Vec<bool>,
    pub off: Vec<bool>,
    pub sky: Vec<bool>,
    /// Yellow centre-line pixels of the last frame.
    pub paint: Vec<bool>,
    /// Floor points of the painted centre line, last frame (node sensor frame, x y).
    pub line: Vec<[f32; 2]>,
    /// Index range in the last `process` output of the walkway-edge ("virtual curb") points.
    pub edge: core::ops::Range<usize>,
    tmp: Vec<bool>,
    tmp2: Vec<bool>,
    labels: Vec<u32>,
    stack: Vec<u32>,
    /// Per paint blob: count and sums of x, y, x², y², xy on the ground.
    blob: Vec<[f64; 6]>,
    lab: Vec<[f32; 3]>,
    fbuf: Vec<f32>,
    fbuf2: Vec<f32>,
    tex: Vec<f32>,
    seedbuf: Vec<f32>,
    model: Option<[f32; 6]>,
    best: Vec<i32>,
    /// Automatic pitch (when `cfg.auto_pitch`).
    pub pitch: Option<PitchTracker>,
    cnn: Option<crate::seg_cnn::SegNet>,
    /// Class per pixel of the last frame in [`Mode::Cnn`] (0 other, 1 walkway, 2 yellow line).
    pub cls: Vec<u8>,
}

impl Perception {
    /// Panics in [`Mode::Cnn`] when `cfg.seg_model` cannot be loaded (see [`Perception::try_new`]).
    pub fn new(cfg: CameraConfig, mode: Mode) -> Self {
        Self::try_new(cfg, mode).unwrap_or_else(|e| panic!("camera perception: {e}"))
    }

    pub fn try_new(mut cfg: CameraConfig, mode: Mode) -> Result<Self, String> {
        let cnn = if mode == Mode::Cnn {
            if cfg.seg_model.is_empty() {
                return Err("mode cnn needs seg_model (path of seg_model.bin)".into());
            }
            Some(crate::seg_cnn::SegNet::load(&cfg.seg_model)?)
        } else {
            None
        };
        let pitch = cfg.auto_pitch.then(PitchTracker::default);
        if pitch.is_some() {
            cfg.pitch_deg = cfg.pitch_deg.max(PitchTracker::START_DEG);
        }
        let cam = Camera::new(cfg);
        let n = cam.w * cam.h;
        if cnn.is_some() && (cam.w % 2 != 0 || cam.h % 2 != 0) {
            return Err(format!("mode cnn needs an even processing size, got {} x {}", cam.w, cam.h));
        }
        Ok(Self {
            mode,
            small: vec![0; 3 * n],
            hh: vec![0; n],
            ss: vec![0; n],
            vv: vec![0; n],
            walk: vec![false; n],
            off: vec![false; n],
            sky: vec![false; n],
            paint: vec![false; n],
            line: Vec::with_capacity(n / 8),
            edge: 0..0,
            tmp: vec![false; n],
            tmp2: vec![false; n],
            labels: vec![0; n],
            stack: Vec::with_capacity(n),
            blob: Vec::with_capacity(256),
            lab: if mode == Mode::Adaptive { vec![[0.0; 3]; n] } else { Vec::new() },
            fbuf: if mode == Mode::Adaptive { vec![0.0; n] } else { Vec::new() },
            fbuf2: if mode == Mode::Adaptive { vec![0.0; n] } else { Vec::new() },
            tex: if mode == Mode::Adaptive { vec![0.0; n] } else { Vec::new() },
            seedbuf: Vec::with_capacity(n),
            model: None,
            best: vec![-1; cam.w],
            pitch,
            cls: if cnn.is_some() { vec![0; n] } else { Vec::new() },
            cnn,
            cam,
        })
    }

    /// One BGR frame (`src_w` × `src_h`, 3 bytes per pixel, rows `stride` bytes apart) → points in
    /// the node's sensor frame, appended to `out` after clearing it.
    pub fn process(&mut self, bgr: &[u8], src_w: usize, src_h: usize, stride: usize, out: &mut Vec<[f32; 3]>) {
        out.clear();
        self.line.clear();
        self.paint.fill(false);
        area_resize(bgr, src_w, src_h, stride, &mut self.small, self.cam.w, self.cam.h);
        hsv(&self.small, &mut self.hh, &mut self.ss, &mut self.vv);
        match self.mode {
            Mode::Gazebo => self.segment_gazebo(),
            Mode::Adaptive => {
                if !self.segment_adaptive() {
                    return;
                }
            }
            Mode::Cnn => self.segment_cnn(),
        }
        self.paint_shape();
        self.points(out);
        let (w, c) = (self.cam.w, &self.cam);
        for i in 0..w * self.cam.h {
            if self.paint[i] {
                self.line.push([c.gx[i] - c.cfg.frame_x, c.gy[i]]);
            }
        }
        // after this frame: a new geometry applies from the next frame on
        if let Some(mut pt) = self.pitch.take() {
            if let Some(p) = pt.update(&self.cam, &self.walk, &self.paint) {
                self.cam.set_pitch(p);
            }
            self.pitch = Some(pt);
        }
    }

    /// Yellow painted line: yellow, with plain paving within `k` pixels left and right in the same
    /// row (a thin stripe, not dry grass or a yellow wall); blocks and specks dropped.
    fn paint_mask(&mut self) {
        let (w, h) = (self.cam.w, self.cam.h);
        let k = 12usize;
        let paving = |i: usize, s: &[u8], v: &[u8]| s[i] <= 40 && v[i] >= 90;
        for y in 0..h {
            // cumulative count of paving pixels in this row
            let mut cs = [0u16; 2048];
            for x in 0..w {
                cs[x + 1] = cs[x] + paving(y * w + x, &self.ss, &self.vv) as u16;
            }
            for x in 0..w {
                let i = y * w + x;
                let (hh, s, v) = (self.hh[i], self.ss[i], self.vv[i]);
                let cand = (14..=38).contains(&hh) && s >= 45 && v >= 80 && self.cam.below[i];
                let left = cs[x] - cs[x.saturating_sub(k)] > 0;
                let right = cs[(x + 1 + k).min(w)] - cs[(x + 1).min(w)] > 0;
                self.tmp[i] = cand && left && right;
            }
        }
        let nl = label(&self.tmp, w, h, true, &mut self.labels, &mut self.stack);
        // area and bounding box per region
        let mut st = vec![(0u32, usize::MAX, 0usize, usize::MAX, 0usize); nl as usize + 1];
        for y in 0..h {
            for x in 0..w {
                let l = self.labels[y * w + x] as usize;
                if l > 0 {
                    let e = &mut st[l];
                    e.0 += 1;
                    e.1 = e.1.min(x);
                    e.2 = e.2.max(x);
                    e.3 = e.3.min(y);
                    e.4 = e.4.max(y);
                }
            }
        }
        let max_area = (w * h / 40) as u32;
        for i in 0..w * h {
            let l = self.labels[i] as usize;
            self.paint[i] = l > 0 && {
                let (a, x0, x1, y0, y1) = st[l];
                let (bw, bh) = ((x1 - x0 + 1) as f32, (y1 - y0 + 1) as f32);
                a >= 4 && a <= max_area && (a as f32) <= 0.6 * bw * bh + 8.0
            };
        }
    }

    /// Keep only paint blobs that are thin on the ground like a lane line: width across the blob's
    /// main direction (from the spread of its pixels' ground positions; a uniform stripe of width
    /// W has variance W²/12 across it) at most `paint_max_width`. A yellow arrow or symbol beside
    /// the lines is wider, and a line fitted through it would put a lane boundary inside the lane.
    fn paint_shape(&mut self) {
        let mw = self.cam.cfg.paint_max_width as f64;
        if mw <= 0.0 {
            return;
        }
        let (w, h) = (self.cam.w, self.cam.h);
        let n = label(&self.paint, w, h, true, &mut self.labels, &mut self.stack) as usize;
        if n == 0 {
            return;
        }
        self.blob.clear();
        self.blob.resize(n + 1, [0.0; 6]);
        for i in 0..w * h {
            let l = self.labels[i] as usize;
            if l > 0 {
                let (x, y) = (self.cam.gx[i] as f64, self.cam.gy[i] as f64);
                let e = &mut self.blob[l];
                e[0] += 1.0;
                e[1] += x;
                e[2] += y;
                e[3] += x * x;
                e[4] += y * y;
                e[5] += x * y;
            }
        }
        for e in self.blob.iter_mut() {
            let c = e[0];
            let thin = c > 0.0 && {
                let (mx, my) = (e[1] / c, e[2] / c);
                let (a, d, b) = (e[3] / c - mx * mx, e[4] / c - my * my, e[5] / c - mx * my);
                let lmin = 0.5 * (a + d) - ((0.5 * (a - d)).powi(2) + b * b).sqrt();
                (12.0 * lmin.max(0.0)).sqrt() <= mw
            };
            e[0] = if thin { 1.0 } else { 0.0 };
        }
        for i in 0..w * h {
            let l = self.labels[i] as usize;
            if l > 0 && self.blob[l][0] == 0.0 {
                self.paint[i] = false;
            }
        }
    }

    fn segment_gazebo(&mut self) {
        let n = self.cam.w * self.cam.h;
        for i in 0..n {
            let (h, s, v) = (self.hh[i], self.ss[i], self.vv[i]);
            let b = self.cam.below[i];
            self.walk[i] = s <= 16 && v >= 150 && v <= 245 && b;
            self.off[i] = s >= 18 && (8..=90).contains(&h) && b && !self.walk[i];
            self.tmp2[i] = s <= 48 && v >= 130; // "bright": may join the walkway beside it
            self.sky[i] = v >= 225 && (85..=135).contains(&h);
        }
        self.finish();
    }

    /// Classes from the CNN; the same clean-up as the colour rules: "other" ground touching the
    /// image sides is off-walkway, "other" elsewhere below the horizon is an object.
    fn segment_cnn(&mut self) {
        let (w, h) = (self.cam.w, self.cam.h);
        if let Some(net) = self.cnn.as_mut() {
            net.classes(&self.small, w, h, &mut self.cls);
        }
        for i in 0..w * h {
            let (c, bl) = (self.cls[i], self.cam.below[i]);
            self.walk[i] = c >= 1 && bl;
            self.off[i] = c == 0 && bl;
            self.paint[i] = c == 2 && bl;
            self.tmp2[i] = self.walk[i];
            self.sky[i] = self.cam.dz[i] > 0.02 && self.vv[i] >= 170 && self.ss[i] <= 90;
        }
        self.finish();
        for i in 0..w * h {
            self.paint[i] &= self.walk[i];
        }
    }

    fn segment_adaptive(&mut self) -> bool {
        let (w, h) = (self.cam.w, self.cam.h);
        let n = w * h;
        for i in 0..n {
            self.lab[i] = lab_u8(self.small[3 * i], self.small[3 * i + 1], self.small[3 * i + 2]);
            self.fbuf[i] = self.lab[i][0];
        }
        // local texture: standard deviation of L over 5 x 5
        box5(&self.fbuf, &mut self.tex, w, h); // mean
        for i in 0..n {
            self.fbuf[i] = self.lab[i][0] * self.lab[i][0];
        }
        box5(&self.fbuf, &mut self.fbuf2, w, h); // mean of squares
        for i in 0..n {
            self.tex[i] = (self.fbuf2[i] - self.tex[i] * self.tex[i]).max(0.0).sqrt();
        }
        self.paint_mask();
        // floor 1.2-3 m ahead, +-0.5 m: the robot is on the walkway (the paint is not the paving)
        let cx = self.cam.cfg.cam_x;
        let paint = core::mem::take(&mut self.paint);
        let seed = |i: usize, cam: &Camera| cam.below[i] && cam.gx[i] > cx + 1.2 && cam.gx[i] < cx + 3.0 && cam.gy[i].abs() < 0.5 && !paint[i];
        let cnt = (0..n).filter(|&i| seed(i, &self.cam)).count();
        if cnt >= 40 {
            let stat = |k: usize, this: &mut Self| -> (f32, f32) {
                this.seedbuf.clear();
                for i in 0..n {
                    if seed(i, &this.cam) {
                        this.seedbuf.push(if k < 3 { this.lab[i][k] } else { this.tex[i] });
                    }
                }
                let med = median(&mut this.seedbuf);
                for x in this.seedbuf.iter_mut() {
                    *x = (*x - med).abs();
                }
                (med, 1.4826 * median(&mut this.seedbuf))
            };
            let (ml, _) = stat(0, self);
            let (ma, sa) = stat(1, self);
            let (mb, sb) = stat(2, self);
            let (mt, _) = stat(3, self);
            let cur = [ml, ma, mb, sa.max(2.0), sb.max(2.0), mt];
            self.model = Some(match self.model {
                None => cur,
                Some(m) => core::array::from_fn(|k| 0.8 * m[k] + 0.2 * cur[k]),
            });
        }
        self.paint = paint;
        let Some([ml, ma, mb, sa, sb, mt]) = self.model else { return false };
        let tex_max = (2.5 * mt + 3.0).max(6.0);
        for i in 0..n {
            let [l, a, b] = self.lab[i];
            let d = ((a - ma) / sa).hypot((b - mb) / sb);
            let ratio = l / ml.max(1.0);
            let smooth = self.tex[i] <= tex_max;
            let bl = self.cam.below[i];
            let pt = self.paint[i];
            self.walk[i] = (d < 3.5 && ratio > 0.35 && ratio < 1.6 && smooth || pt) && bl;
            let (hh, ss, vv) = (self.hh[i], self.ss[i], self.vv[i]);
            let veg = ss >= 25 && (8..=90).contains(&hh);
            self.off[i] = (veg || !smooth) && bl && !self.walk[i] && !pt;
            self.tmp2[i] = d < 7.0 && ratio > 0.28 || pt;
            self.sky[i] = self.cam.dz[i] > 0.02 && vv >= 170 && ss <= 90;
        }
        self.finish();
        for i in 0..n {
            self.paint[i] &= self.walk[i];
        }
        true
    }

    /// Shared clean-up (see lanecam._finish). `tmp2` holds the "bright" mask on entry.
    fn finish(&mut self) {
        let (w, h) = (self.cam.w, self.cam.h);
        // off-walkway ground lies beside the walkway: keep regions touching the left/right side
        let nl = label(&self.off, w, h, true, &mut self.labels, &mut self.stack);
        let mut keep = vec_flags(nl);
        for y in 0..h {
            for x in [0, 1, w - 2, w - 1] {
                let l = self.labels[y * w + x];
                if l > 0 {
                    keep[l as usize] = true;
                }
            }
        }
        for i in 0..w * h {
            self.off[i] = self.labels[i] > 0 && keep[self.labels[i] as usize];
        }
        // walk = open3(walk)
        morph(&self.walk, &mut self.tmp, w, h, 1, false);
        morph(&self.tmp, &mut self.walk, w, h, 1, true);
        // walk |= below & !off & bright & dilate5(walk)
        morph(&self.walk, &mut self.tmp, w, h, 2, true);
        for i in 0..w * h {
            self.walk[i] |= self.cam.below[i] && !self.off[i] && self.tmp2[i] && self.tmp[i];
        }
        // walk = close5(walk) & below & !off
        morph(&self.walk, &mut self.tmp, w, h, 2, true);
        morph(&self.tmp, &mut self.walk, w, h, 2, false);
        for i in 0..w * h {
            self.walk[i] = self.walk[i] && self.cam.below[i] && !self.off[i];
        }
        // the robot's walkway: sizeable regions reaching the bottom band
        let nl = label(&self.walk, w, h, false, &mut self.labels, &mut self.stack);
        let mut area = vec![0u32; nl as usize + 1];
        for &l in &self.labels {
            area[l as usize] += 1;
        }
        let min_area = 300.max(w * h / 200) as u32;
        let mut keep = vec_flags(nl);
        for y in h - h / 6..h {
            for x in w / 8..w - w / 8 {
                let l = self.labels[y * w + x];
                if l > 0 && area[l as usize] >= min_area {
                    keep[l as usize] = true;
                }
            }
        }
        for i in 0..w * h {
            self.walk[i] = self.labels[i] > 0 && keep[self.labels[i] as usize];
        }
    }

    fn points(&mut self, out: &mut Vec<[f32; 3]>) {
        let (w, h) = (self.cam.w, self.cam.h);
        let c = &self.cam;
        let (fx, fz) = (c.cfg.frame_x, c.cfg.frame_z);
        // ground: every 2nd row, every 4th column
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(4) {
                let i = y * w + x;
                if self.walk[i] {
                    out.push([c.gx[i] - fx, c.gy[i], -fz]);
                }
            }
        }
        // walkway edge: walkway pixel with off-walkway ground left, right or above
        let e0 = out.len();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let nb = (x > 0 && self.off[i - 1]) || (x + 1 < w && self.off[i + 1]) || (y > 0 && self.off[i - w]);
                if self.walk[i] && nb {
                    out.push([c.gx[i] - fx, c.gy[i], CURB_Z - fz]);
                }
            }
        }
        self.edge = e0..out.len();
        // objects: lowest object pixel standing on ground in each column
        let obj = |i: usize, y: usize| y >= c.horizon_row && c.below[i] && !self.walk[i] && !self.off[i];
        self.best.fill(-1);
        for y in 0..h - 1 {
            for x in 0..w {
                let i = y * w + x;
                if obj(i, y) && (self.walk[i + w] || self.off[i + w]) {
                    self.best[x] = y as i32;
                }
            }
        }
        // column order as numpy's nonzero(): by the row of the first contact, then column
        let mut order: Vec<(usize, usize)> = Vec::new();
        let mut seen_first = vec![usize::MAX; w];
        for y in 0..h - 1 {
            for x in 0..w {
                let i = y * w + x;
                if seen_first[x] == usize::MAX && obj(i, y) && (self.walk[i + w] || self.off[i + w]) {
                    seen_first[x] = order.len();
                    order.push((x, 0));
                }
            }
        }
        for (x, _) in order {
            let r = self.best[x] as usize;
            let g = (r + 1) * w + x;
            let (px, py) = (c.gx[g], c.gy[g]);
            let rng = (px - c.cfg.cam_x).hypot(py);
            let mut top = r;
            while top > 0 {
                let j = (top - 1) * w + x;
                if !(!self.walk[j] && !self.off[j] && !self.sky[j]) {
                    break;
                }
                top -= 1;
            }
            let t = top * w + x;
            let hz = c.dx[t].hypot(c.dy[t]);
            let z_top = if top > 0 { c.cfg.height + rng * c.dz[t] / hz.max(1e-6) } else { 2.0 };
            let z_top = z_top.clamp(0.05, 2.0);
            let n = ((z_top as f64 + 1e-6 - 0.06) / 0.2).ceil().max(0.0) as usize;
            for k in 0..n {
                out.push([px - fx, py, (0.06 + 0.2 * k as f64) as f32 - fz]);
            }
            out.push([px - fx, py, z_top - fz]);
        }
    }
}

fn vec_flags(n: u32) -> Vec<bool> {
    vec![false; n as usize + 1]
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Area-average downscale (OpenCV INTER_AREA for shrinking).
fn area_resize(src: &[u8], sw: usize, sh: usize, stride: usize, dst: &mut [u8], dw: usize, dh: usize) {
    let (sx, sy) = (sw as f32 / dw as f32, sh as f32 / dh as f32);
    let integer = (sx - sx.round()).abs() < 1e-6 && (sy - sy.round()).abs() < 1e-6;
    if integer {
        let (kx, ky) = (sx.round() as usize, sy.round() as usize);
        let area = (kx * ky) as u32;
        for y in 0..dh {
            for x in 0..dw {
                let mut acc = [0u32; 3];
                for j in 0..ky {
                    let row = (y * ky + j) * stride;
                    for i in 0..kx {
                        let p = row + 3 * (x * kx + i);
                        acc[0] += src[p] as u32;
                        acc[1] += src[p + 1] as u32;
                        acc[2] += src[p + 2] as u32;
                    }
                }
                for c in 0..3 {
                    dst[3 * (y * dw + x) + c] = ((acc[c] + area / 2) / area) as u8;
                }
            }
        }
        return;
    }
    for y in 0..dh {
        let (y0, y1) = (y as f32 * sy, (y + 1) as f32 * sy);
        for x in 0..dw {
            let (x0, x1) = (x as f32 * sx, (x + 1) as f32 * sx);
            let mut acc = [0f32; 3];
            let mut wsum = 0.0f32;
            let mut j = y0.floor() as usize;
            while (j as f32) < y1 && j < sh {
                let wy = (y1.min(j as f32 + 1.0) - y0.max(j as f32)).max(0.0);
                let mut i = x0.floor() as usize;
                while (i as f32) < x1 && i < sw {
                    let wx = (x1.min(i as f32 + 1.0) - x0.max(i as f32)).max(0.0);
                    let p = j * stride + 3 * i;
                    for c in 0..3 {
                        acc[c] += wx * wy * src[p + c] as f32;
                    }
                    wsum += wx * wy;
                    i += 1;
                }
                j += 1;
            }
            for c in 0..3 {
                dst[3 * (y * dw + x) + c] = (acc[c] / wsum.max(1e-6)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// OpenCV 8-bit BGR → HSV (H 0..180, S and V 0..255).
fn hsv(bgr: &[u8], hh: &mut [u8], ss: &mut [u8], vv: &mut [u8]) {
    for i in 0..hh.len() {
        let (b, g, r) = (bgr[3 * i] as i32, bgr[3 * i + 1] as i32, bgr[3 * i + 2] as i32);
        let v = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let diff = v - mn;
        let s = if v == 0 { 0 } else { ((255 * diff) as f32 / v as f32).round() as i32 };
        let mut h = if diff == 0 {
            0.0
        } else if v == r {
            60.0 * (g - b) as f32 / diff as f32
        } else if v == g {
            120.0 + 60.0 * (b - r) as f32 / diff as f32
        } else {
            240.0 + 60.0 * (r - g) as f32 / diff as f32
        };
        if h < 0.0 {
            h += 360.0;
        }
        hh[i] = ((h / 2.0).round() as i32).clamp(0, 180) as u8;
        ss[i] = s.clamp(0, 255) as u8;
        vv[i] = v as u8;
    }
}

/// OpenCV-like 8-bit Lab (L 0..255, a and b offset by 128), as floats.
fn lab_u8(b: u8, g: u8, r: u8) -> [f32; 3] {
    let lin = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let (r, g, b) = (lin(r), lin(g), lin(b));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    let f = |t: f32| if t > 0.008856 { t.powf(1.0 / 3.0) } else { 7.787 * t + 16.0 / 116.0 };
    let l = if y > 0.008856 { 116.0 * y.powf(1.0 / 3.0) - 16.0 } else { 903.3 * y };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [(l * 255.0 / 100.0).round(), (500.0 * (fx - fy) + 128.0).round(), (200.0 * (fy - fz) + 128.0).round()]
}

/// 5 x 5 box mean with mirrored borders (OpenCV BORDER_REFLECT_101).
fn box5(src: &[f32], dst: &mut [f32], w: usize, h: usize) {
    let refl = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let mut i = i;
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * n - 2 - i;
        }
        i as usize
    };
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0f32;
            for dy in -2..=2isize {
                let yy = refl(y as isize + dy, h);
                for dx in -2..=2isize {
                    s += src[yy * w + refl(x as isize + dx, w)];
                }
            }
            dst[y * w + x] = s / 25.0;
        }
    }
}

/// Binary erosion (dilate = false) or dilation with a (2r+1)^2 square; pixels outside the image
/// are ignored, as OpenCV's default border for morphology.
fn morph(src: &[bool], dst: &mut [bool], w: usize, h: usize, r: usize, dilate: bool) {
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r).min(h - 1));
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(r), (x + r).min(w - 1));
            let mut any = false;
            let mut all = true;
            'o: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    let v = src[yy * w + xx];
                    any |= v;
                    all &= v;
                    if dilate && any || !dilate && !all {
                        break 'o;
                    }
                }
            }
            dst[y * w + x] = if dilate { any } else { all };
        }
    }
}

/// Connected components of `mask` (8- or 4-connected); labels 1..=n written to `labels`, 0 outside.
fn label(mask: &[bool], w: usize, h: usize, eight: bool, labels: &mut [u32], stack: &mut Vec<u32>) -> u32 {
    labels.fill(0);
    let mut n = 0u32;
    for start in 0..w * h {
        if !mask[start] || labels[start] != 0 {
            continue;
        }
        n += 1;
        labels[start] = n;
        stack.clear();
        stack.push(start as u32);
        while let Some(p) = stack.pop() {
            let (x, y) = (p as usize % w, p as usize / w);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if (dx == 0 && dy == 0) || (!eight && dx != 0 && dy != 0) {
                        continue;
                    }
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let q = ny as usize * w + nx as usize;
                    if mask[q] && labels[q] == 0 {
                        labels[q] = n;
                        stack.push(q as u32);
                    }
                }
            }
        }
    }
    n
}


// ------------------------------------------------------------------------------------------------
// Automatic pitch (same method as lanecam.py). Walkway edges and the painted line are parallel on
// the floor, so they share one vanishing direction d. Each image line and the camera centre span a
// plane; d lies in all of them. For a level floor d = (cos t cos psi, sin psi, sin t cos psi) in the
// camera body frame before pitch, so the pitch t = atan2(d_z, d_x) whatever the heading psi. No
// camera height and no metric scale are needed.

/// Median of recent per-frame estimates; asks for a new geometry when it moves by more than `step`.
pub struct PitchTracker {
    est: Vec<f32>,
    next: usize,
    window: usize,
    pub min_samples: usize,
    pub step: f32,
    /// Geometry changes so far.
    pub changes: u32,
    /// Last per-frame estimate (deg), if the frame gave one.
    pub last: Option<f32>,
    lines: [Vec<[f32; 3]>; 3],
    scratch: Vec<f32>,
}

impl Default for PitchTracker {
    fn default() -> Self {
        Self { est: Vec::with_capacity(60), next: 0, window: 60, min_samples: 15, step: 0.3, changes: 0, last: None, lines: Default::default(), scratch: Vec::with_capacity(60) }
    }
}

impl PitchTracker {
    /// Begin steep: a too-shallow guess hides the far floor (and with it the edges).
    pub const START_DEG: f32 = 30.0;

    /// Feed one segmented frame; returns the new pitch (deg) when the geometry should change.
    pub fn update(&mut self, cam: &Camera, walk: &[bool], paint: &[bool]) -> Option<f32> {
        self.last = self.frame(cam, walk, paint);
        if let Some(t) = self.last {
            if self.est.len() < self.window {
                self.est.push(t);
            } else {
                self.est[self.next] = t;
                self.next = (self.next + 1) % self.window;
            }
        }
        if self.est.len() < self.min_samples {
            return None;
        }
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.est);
        let m = median(&mut self.scratch);
        if (m - cam.cfg.pitch_deg).abs() > self.step {
            self.changes += 1;
            return Some(m);
        }
        None
    }

    /// Pitch (deg) from one frame, or None (fewer than two straight lines, or they disagree).
    pub fn frame(&mut self, cam: &Camera, walk: &[bool], paint: &[bool]) -> Option<f32> {
        let (w, h) = (cam.w, cam.h);
        let v0 = cam.horizon_row + 2;
        let span = (h / 10).max(12);
        for l in self.lines.iter_mut() {
            l.clear();
        }
        // left / right walkway boundary where it is inside the image; painted line: mean column
        for v in v0..h {
            let row = &walk[v * w..(v + 1) * w];
            if let (Some(first), Some(last)) = (row.iter().position(|&b| b), row.iter().rposition(|&b| b)) {
                if first >= 3 {
                    self.lines[0].push(cam.ray[v * w + first]);
                }
                if last + 4 <= w {
                    self.lines[1].push(cam.ray[v * w + last]);
                }
            }
            let (mut cnt, mut sum) = (0usize, 0usize);
            for (u, &p) in paint[v * w..(v + 1) * w].iter().enumerate() {
                if p {
                    cnt += 1;
                    sum += u;
                }
            }
            if cnt > 0 {
                let u = ((sum as f32 / cnt as f32).round() as usize).min(w - 1);
                self.lines[2].push(cam.ray[v * w + u]);
            }
        }
        let tol = 0.8 / cam.f;
        let mut rng = 0x9e37_79b9u32;
        let mut normals: [[f64; 3]; 3] = [[0.0; 3]; 3];
        let mut k = 0;
        for l in &self.lines {
            if let Some(n) = line_plane(l, tol, span, &mut rng) {
                normals[k] = n;
                k += 1;
            }
        }
        if k < 2 {
            return None;
        }
        let mut m = [[0.0f64; 3]; 3];
        for n in &normals[..k] {
            for a in 0..3 {
                for b in 0..3 {
                    m[a][b] += n[a] * n[b];
                }
            }
        }
        let (val, vec) = sym3_eig(m);
        // two lines always meet; a third must agree, and no two may be nearly the same line
        if val[1].max(0.0).sqrt() < 0.05 {
            return None;
        }
        let mut d = [vec[0][0], vec[1][0], vec[2][0]];
        if normals[..k].iter().any(|n| (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]).abs() > 0.01) {
            return None;
        }
        if d[0] < 0.0 {
            d = [-d[0], -d[1], -d[2]];
        }
        // the walkway runs roughly ahead; a far-off direction means two unrelated lines (a junction)
        if d[1].atan2(d[0]).to_degrees().abs() > 25.0 {
            return None;
        }
        let t = d[2].atan2(d[0]).to_degrees() as f32;
        (0.0..=60.0).contains(&t).then_some(t)
    }
}

/// Plane through the origin containing most unit rays (RANSAC; a boundary is straight near the
/// robot but may bend or break farther on). Normal, or None if fewer than `min_rows` fit within `tol`.
fn line_plane(r: &[[f32; 3]], tol: f32, min_rows: usize, rng: &mut u32) -> Option<[f64; 3]> {
    let n = r.len();
    if n < min_rows {
        return None;
    }
    let mut rnd = || {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 17;
        *rng ^= *rng << 5;
        *rng as usize
    };
    let dot = |a: &[f32; 3], b: &[f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (mut best, mut best_n) = (0usize, [0.0f32; 3]);
    for _ in 0..40 {
        let (i, j) = (rnd() % n, rnd() % n);
        if i.abs_diff(j) < min_rows / 2 {
            continue;
        }
        let (a, b) = (r[i], r[j]);
        let c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let nn = dot(&c, &c).sqrt();
        if nn < 1e-6 {
            continue;
        }
        let c = [c[0] / nn, c[1] / nn, c[2] / nn];
        let cnt = r.iter().filter(|q| dot(q, &c).abs() < tol).count();
        if cnt >= min_rows && cnt > best {
            best = cnt;
            best_n = c;
        }
    }
    if best == 0 {
        return None;
    }
    let mut m = [[0.0f64; 3]; 3];
    for q in r.iter().filter(|q| dot(q, &best_n).abs() < tol) {
        for a in 0..3 {
            for b in 0..3 {
                m[a][b] += q[a] as f64 * q[b] as f64;
            }
        }
    }
    let (_, vec) = sym3_eig(m);
    Some([vec[0][0], vec[1][0], vec[2][0]])
}

/// Eigenvalues (ascending) and eigenvectors (columns, same order) of a symmetric 3 × 3 matrix
/// (cyclic Jacobi).
fn sym3_eig(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..30 {
        let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        if off < 1e-30 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let val = [a[idx[0]][idx[0]], a[idx[1]][idx[1]], a[idx[2]][idx[2]]];
    let mut vec = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            vec[r][c] = v[r][idx[c]];
        }
    }
    (val, vec)
}

#[cfg(test)]
mod pitch_tests {
    use super::*;

    #[test]
    fn eig_finds_the_null_direction_of_two_planes() {
        let (n1, n2) = ([0.0, 0.6, 0.8f64], [0.0, -0.6, 0.8f64]);
        let mut m = [[0.0; 3]; 3];
        for n in [n1, n2] {
            for a in 0..3 {
                for b in 0..3 {
                    m[a][b] += n[a] * n[b];
                }
            }
        }
        let (val, vec) = sym3_eig(m);
        assert!(val[0].abs() < 1e-12 && (vec[0][0].abs() - 1.0).abs() < 1e-9, "{val:?} {vec:?}");
    }

    #[test]
    fn pitch_from_synthetic_walkway() {
        // render a straight 4 m walkway (edges at y = +-2) and a centre line seen at 20 deg down,
        // starting from a 30 deg guess
        let truth = CameraConfig { pitch_deg: 20.0, height: 0.63, ..Default::default() };
        let tcam = Camera::new(truth.clone());
        let n = tcam.w * tcam.h;
        let (mut walk, mut paint) = (vec![false; n], vec![false; n]);
        for i in 0..n {
            if tcam.below[i] {
                let y = tcam.gy[i] + 0.3 * (tcam.gx[i] - tcam.cfg.cam_x) * 0.1; // walkway at 1.7 deg to the robot
                walk[i] = y.abs() < 2.0;
                paint[i] = y.abs() < 0.05;
            }
        }
        let guess = Camera::new(CameraConfig { pitch_deg: 30.0, ..truth });
        let t = PitchTracker::default().frame(&guess, &walk, &paint).expect("estimate");
        assert!((t - 20.0).abs() < 0.5, "estimated {t}");
    }
}
