//! Hardware-in-the-loop link: the PC simulates the world, LiDAR and robot; the
//! microcontroller runs the pipeline and returns drive commands over a serial line.
//!
//! The LiDAR data is sent like a spinning multi-beam sensor sends it: one *block* per
//! azimuth step, holding a range for every beam (0 = no return). The receiver turns ranges
//! into points with a calibration table (sin/cos of each beam and azimuth), which the PC
//! sends once at start, as real sensors ship correction tables. Both sides then use the
//! very same table, so the microcontroller and a PC copy of the pipeline see bit-identical
//! points. This is our own format, not the protocol of any particular sensor.
//!
//! Frame: `A5 5A | type u8 | len u16 | payload | crc16` (little endian; CRC-16/CCITT-FALSE
//! over type, len and payload). Payloads are plain little-endian fields, see [`Msg`].

#[allow(unused_imports)]
use crate::prelude::*;

pub const SYNC: [u8; 2] = [0xA5, 0x5A];
/// Largest payload accepted (a scan chunk of 32 blocks x 16 beams is 1.1 KB).
pub const MAX_PAYLOAD: usize = 4096;
/// Range unit on the wire: 1 mm, so a u16 covers 65 m.
pub const RANGE_UNIT: f32 = 0.001;
/// START scene index meaning "the parameters sent with PARAMS" (e.g. the hospital route).
pub const SCENE_PARAMS: u8 = 0xFF;

/// Mode as sent in [`ScanDone::mode`].
pub fn mode_from_u8(m: u8) -> crate::Mode {
    use crate::Mode::*;
    match m {
        0 => Follow,
        1 => Turning,
        2 => NoReference,
        3 => UTurn,
        _ => Done,
    }
}

pub mod ty {
    /// PC -> MCU: start a scene. `scene u8, n_beams u8, n_az u16, two_cores u8`;
    /// scene [`super::SCENE_PARAMS`] uses the parameters sent with [`PARAMS`].
    pub const START: u8 = 0x01;
    /// PC -> MCU: calibration table part. `first u16, count u16, (sin f32, cos f32) * count`;
    /// indices 0..n_beams are beam elevations, then n_az azimuth steps.
    pub const CALIB: u8 = 0x02;
    /// PC -> MCU: part of a scan. `seq u16, flags u8 (1 = first, 2 = last), n_blocks u8`,
    /// then for the first part `x y yaw v f32, t f64`, then blocks `k u16, range u16 * n_beams`.
    pub const SCAN: u8 = 0x03;
    /// PC -> MCU: odometry for one control tick. `tick u32, x y yaw dt f32`
    pub const ODOM: u8 = 0x04;
    /// PC -> MCU: part of the parameters as JSON (`Params`). `offset u16, total u16, bytes`
    pub const PARAMS: u8 = 0x05;
    /// PC -> MCU: ask for the end state (no payload); answered with [`STATE`].
    pub const QUERY: u8 = 0x06;
    /// MCU -> PC: scene ready. `heap_used u32, hdm_bytes u32`
    pub const READY: u8 = 0x81;
    /// MCU -> PC: scan processed. See [`super::ScanDone`].
    pub const SCAN_DONE: u8 = 0x82;
    /// MCU -> PC: command for one tick. `tick u32, v f32, w f32, us_since_rx u32`
    pub const CMD: u8 = 0x83;
    /// MCU -> PC: text.
    pub const LOG: u8 = 0x84;
    /// MCU -> PC: corrected pose and learnt odometry scale. `x y yaw k f32`
    pub const STATE: u8 = 0x85;
}

pub fn crc16(data: &[u8]) -> u16 {
    let mut c: u16 = 0xFFFF;
    for &b in data {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 };
        }
    }
    c
}

/// Append one frame to `out`.
pub fn frame(out: &mut Vec<u8>, ty: u8, payload: &[u8]) {
    let start = out.len();
    out.extend_from_slice(&SYNC);
    out.push(ty);
    out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    out.extend_from_slice(payload);
    let crc = crc16(&out[start + 2..]);
    out.extend_from_slice(&crc.to_le_bytes());
}

/// Byte-at-a-time frame parser. Bad CRCs and stray bytes (boot text, panics) are skipped.
pub struct Parser {
    buf: Vec<u8>,
    need: usize,
    /// A frame was handed out: start over at the next byte.
    done: bool,
    pub crc_errors: u32,
    pub skipped: u32,
}

impl Default for Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Parser {
    pub fn new() -> Self {
        Self { buf: Vec::with_capacity(MAX_PAYLOAD + 7), need: 0, done: false, crc_errors: 0, skipped: 0 }
    }

    /// Feed one byte; returns `(type, payload)` when a whole valid frame has arrived.
    pub fn push(&mut self, b: u8) -> Option<(u8, &[u8])> {
        if self.done {
            self.done = false;
            self.buf.clear();
        }
        let n = self.buf.len();
        if n < 2 {
            if b == SYNC[n] {
                self.buf.push(b);
            } else {
                self.skipped += 1;
                self.buf.clear();
                if b == SYNC[0] {
                    self.buf.push(b);
                }
            }
            return None;
        }
        self.buf.push(b);
        if self.buf.len() == 5 {
            let len = u16::from_le_bytes([self.buf[3], self.buf[4]]) as usize;
            if len > MAX_PAYLOAD {
                self.skipped += 5;
                self.buf.clear();
                return None;
            }
            self.need = 5 + len + 2;
        }
        if self.buf.len() >= 5 && self.buf.len() == self.need {
            let len = self.need - 7;
            let crc = u16::from_le_bytes([self.buf[5 + len], self.buf[6 + len]]);
            if crc16(&self.buf[2..5 + len]) == crc {
                self.done = true;
                return Some((self.buf[2], &self.buf[5..5 + len]));
            }
            self.crc_errors += 1;
            self.buf.clear();
        }
        None
    }
}

/// Little-endian reader over a payload.
pub struct Rd<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Rd<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut a = [0u8; N];
        if self.i + N <= self.b.len() {
            a.copy_from_slice(&self.b[self.i..self.i + N]);
        }
        self.i += N;
        a
    }
    pub fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }
    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take())
    }
    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    pub fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take())
    }
    pub fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.take())
    }
    pub fn rest(&self) -> &'a [u8] {
        &self.b[self.i.min(self.b.len())..]
    }
    pub fn ok(&self) -> bool {
        self.i <= self.b.len()
    }
}

/// Little-endian writer.
#[derive(Default)]
pub struct Wr(pub Vec<u8>);

impl Wr {
    pub fn u8(&mut self, v: u8) -> &mut Self {
        self.0.push(v);
        self
    }
    pub fn u16(&mut self, v: u16) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f64(&mut self, v: f64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

/// Result of one scan, sent back by the microcontroller.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ScanDone {
    pub seq: u16,
    pub n_in: u32,
    pub n_kept: u32,
    /// From the first scan part arriving to the last part ingested (receive + decode).
    pub rx_us: u32,
    /// From the last part to the result: `process_scan`, or with two cores
    /// `scan_begin` .. `scan_finish` including the wait for the second core.
    pub proc_us: u32,
    pub lane_state: u8,
    pub mode: u8,
    pub offset: f32,
    pub heap_used: u32,
    /// Most bytes waiting in the receive ring so far, and bytes lost because it was full.
    pub ring_max: u32,
    pub ring_lost: u32,
    /// Time of the perception stages on the second core (0 = one core).
    pub core1_us: u32,
    /// Route steps done (turns taken), as in `ScanOutput::route_step`.
    pub route_step: u8,
}

impl ScanDone {
    pub fn write(&self, w: &mut Wr) {
        w.u16(self.seq).u32(self.n_in).u32(self.n_kept).u32(self.rx_us).u32(self.proc_us);
        w.u8(self.lane_state).u8(self.mode).f32(self.offset).u32(self.heap_used).u32(self.ring_max).u32(self.ring_lost).u32(self.core1_us);
        w.u8(self.route_step);
    }
    pub fn read(r: &mut Rd) -> Self {
        Self {
            seq: r.u16(),
            n_in: r.u32(),
            n_kept: r.u32(),
            rx_us: r.u32(),
            proc_us: r.u32(),
            lane_state: r.u8(),
            mode: r.u8(),
            offset: r.f32(),
            heap_used: r.u32(),
            ring_max: r.u32(),
            ring_lost: r.u32(),
            core1_us: r.u32(),
            route_step: r.u8(),
        }
    }
}

/// Calibration table: sin/cos of each beam elevation, then of each azimuth step.
#[derive(Clone, Debug, Default)]
pub struct Calib {
    pub n_beams: usize,
    pub sc: Vec<(f32, f32)>,
}

impl Calib {
    /// Built on the PC from the simulated sensor (same expressions as `sim::Lidar`).
    pub fn from_lidar(l: &crate::sim::Lidar) -> Self {
        let mut sc = Vec::new();
        for &el in &l.beams_deg {
            sc.push(el.to_radians().sin_cos());
        }
        let n_az = l.n_az();
        for k in 0..n_az {
            sc.push(l.az_rad(k).sin_cos());
        }
        Self { n_beams: l.beams_deg.len(), sc }
    }

    /// Point in the sensor frame for beam `b`, azimuth step `k`, raw range `r` (mm).
    #[inline]
    pub fn point(&self, b: usize, k: usize, r: u16) -> (f32, f32, f32) {
        let t = r as f32 * RANGE_UNIT;
        let (dz, ce) = self.sc[b];
        let (s, c) = self.sc[self.n_beams + k];
        (t * ce * c, t * ce * s, t * dz)
    }
}

/// Range on the wire for a measured distance (0 = no return).
#[inline]
pub fn quantize(t: f32) -> u16 {
    let q = (t / RANGE_UNIT + 0.5) as i64;
    q.clamp(1, u16::MAX as i64) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_codes_match_the_enum() {
        use crate::Mode::*;
        for m in [Follow, Turning, NoReference, UTurn, Done] {
            assert_eq!(mode_from_u8(m as u8), m);
        }
    }

    #[test]
    fn frames_roundtrip_through_noise() {
        let mut out = b"boot text \xA5 junk".to_vec();
        let mut w = Wr::default();
        w.u32(7).f32(1.5);
        frame(&mut out, ty::ODOM, &w.0);
        out.push(0x00);
        frame(&mut out, ty::LOG, b"hi");
        let mut bad = Vec::new();
        frame(&mut bad, ty::LOG, b"bad");
        bad[6] ^= 1;
        out.extend_from_slice(&bad);
        frame(&mut out, ty::LOG, b"end");
        let mut p = Parser::new();
        let mut got = Vec::new();
        for &b in &out {
            if let Some((t, pl)) = p.push(b) {
                got.push((t, pl.to_vec()));
            }
        }
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].0, ty::ODOM);
        let mut r = Rd::new(&got[0].1);
        assert_eq!((r.u32(), r.f32()), (7, 1.5));
        assert_eq!(got[1], (ty::LOG, b"hi".to_vec()));
        assert_eq!(got[2], (ty::LOG, b"end".to_vec()));
        assert_eq!(p.crc_errors, 1);
    }
}
