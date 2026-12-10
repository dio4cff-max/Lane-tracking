//! Learned turn decision: *when* (and against which estimate) to commit to a route turn.
//!
//! Everything else stays rule-based: lane keeping, the turning arc, tau braking, the
//! drop-off check and the turning-in-place sweep test. A policy only answers one
//! question, about ten times a second while a mapped turn is near: wait, turn at the
//! opening I can see, or turn where the map (corrected odometry) says the cross walkway
//! is, possibly shifted by ±1.5 m. If it has not committed 3 m past the mapped turn, the
//! map turn is forced, so a policy can never make the robot drive past for ever.

#[allow(unused_imports)]
use crate::prelude::*;

/// Number of features given to a policy (see [`features`]).
pub const N_FEAT: usize = 17;
/// Actions: 0 wait · 1 turn at the seen opening · 2/3/4 turn at the map position −1.5/0/+1.5 m.
pub const N_ACT: usize = 5;
/// Shift of the map position for actions 2, 3, 4.
pub const MAP_SHIFT: [f32; 3] = [-1.5, 0.0, 1.5];

/// One decision: (route step, features, mask, rule action, chosen action, log-probability).
pub type Decision = (usize, [f32; N_FEAT], [bool; N_ACT], usize, usize, f32);
/// Decisions shared with whoever runs the robot (simulator, logger).
#[cfg(feature = "std")]
pub type DecisionLog = std::sync::Arc<std::sync::Mutex<Vec<Decision>>>;

pub trait TurnPolicy: Send {
    /// Choose an action in `0..N_ACT`. `mask[a] == false` means the action is not
    /// available now (no opening seen). `rule` is what the hand-written rule would do
    /// (for imitation and comparison). `step` is the route step (which turn).
    fn decide(&mut self, step: usize, feats: &[f32; N_FEAT], mask: &[bool; N_ACT], rule: usize) -> usize;
}

/// Inputs to the decision, all already computed by the pipeline.
pub struct TurnInputs {
    /// Map distance still to go to the cross walkway's centre line (m, corrected odometry).
    pub ahead: f32,
    /// Best confirmed opening near the expected place: along-track distance (m), width of
    /// the cross walkway (m), times seen.
    pub seen: Option<(f32, f32, u32)>,
    pub straight_measured: bool,
    /// Distance driven since the straight memory was last refreshed (m), if any.
    pub straight_age: Option<f32>,
    pub left_valid: bool,
    pub right_valid: bool,
    pub width: f32,
    pub v: f32,
    pub obstacle: Option<f32>,
    pub passing: bool,
    /// +1 for a left turn, −1 for a right turn.
    pub side: f32,
    /// Odometry scale learnt from LiDAR.
    pub odo_k: f32,
    /// Length of this leg on the map (m).
    pub leg: f32,
}

/// Fixed-scale feature vector (roughly −1…1) for a small network.
pub fn features(i: &TurnInputs) -> [f32; N_FEAT] {
    let (has, sx, sw, sn) = match i.seen {
        Some((x, w, n)) => (1.0, x, w, n as f32),
        None => (0.0, i.ahead, 0.0, 0.0),
    };
    let c = |v: f32, lo: f32, hi: f32| v.clamp(lo, hi);
    [
        c(i.ahead / 10.0, -1.0, 2.0),
        has,
        c((sx - i.ahead) / 5.0, -2.0, 2.0) * has,
        c(sx / 10.0, -1.0, 2.0) * has,
        c(sn / 5.0, 0.0, 2.0),
        c(sw / 5.0, 0.0, 2.0),
        i.straight_measured as u8 as f32,
        c(i.straight_age.unwrap_or(20.0) / 20.0, 0.0, 1.5),
        i.left_valid as u8 as f32,
        i.right_valid as u8 as f32,
        c(i.width / 5.0, 0.0, 2.0),
        c(i.v, 0.0, 1.5),
        c(i.obstacle.unwrap_or(5.0) / 5.0, 0.0, 1.0),
        i.passing as u8 as f32,
        i.side,
        c((i.odo_k - 1.0) * 20.0, -2.0, 2.0),
        c(i.leg / 100.0, 0.0, 1.5),
    ]
}

/// Small MLP policy (tanh hidden layer, softmax output): `w1` is H × N_FEAT, `w2` is
/// N_ACT × H. `greedy` picks the most likely allowed action; otherwise it samples.
#[cfg(feature = "std")]
pub struct MlpPolicy {
    w1: Vec<Vec<f32>>,
    b1: Vec<f32>,
    w2: Vec<Vec<f32>>,
    b2: Vec<f32>,
    pub greedy: bool,
    rng: u64,
    pub log: DecisionLog,
}

#[cfg(feature = "std")]
impl MlpPolicy {
    #[allow(clippy::too_many_arguments)]
    pub fn new(w1: Vec<Vec<f32>>, b1: Vec<f32>, w2: Vec<Vec<f32>>, b2: Vec<f32>, greedy: bool, seed: u64, log: DecisionLog) -> Result<Self, String> {
        if w1.iter().any(|r| r.len() != N_FEAT) || w1.len() != b1.len() || w2.len() != N_ACT || b2.len() != N_ACT || w2.iter().any(|r| r.len() != b1.len()) {
            return Err("policy shape does not match N_FEAT / N_ACT".into());
        }
        Ok(Self { w1, b1, w2, b2, greedy, rng: seed | 1, log })
    }

    /// Action probabilities (masked).
    pub fn probs(&self, f: &[f32; N_FEAT], mask: &[bool; N_ACT]) -> [f32; N_ACT] {
        let h: Vec<f32> = self.w1.iter().zip(&self.b1).map(|(w, b)| (w.iter().zip(f).map(|(a, x)| a * x).sum::<f32>() + b).tanh()).collect();
        let mut z = [0.0f32; N_ACT];
        for a in 0..N_ACT {
            z[a] = if mask[a] { self.w2[a].iter().zip(&h).map(|(w, x)| w * x).sum::<f32>() + self.b2[a] } else { f32::NEG_INFINITY };
        }
        let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut p = [0.0f32; N_ACT];
        let mut s = 0.0;
        for a in 0..N_ACT {
            p[a] = if mask[a] { (z[a] - m).exp() } else { 0.0 };
            s += p[a];
        }
        for v in p.iter_mut() {
            *v /= s;
        }
        p
    }

    fn uniform(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(feature = "std")]
impl TurnPolicy for MlpPolicy {
    fn decide(&mut self, step: usize, feats: &[f32; N_FEAT], mask: &[bool; N_ACT], rule: usize) -> usize {
        let p = self.probs(feats, mask);
        let a = if self.greedy {
            (0..N_ACT).filter(|a| mask[*a]).max_by(|x, y| p[*x].total_cmp(&p[*y])).unwrap_or(0)
        } else {
            let u = self.uniform();
            let mut acc = 0.0;
            let mut pick = 0;
            for a in 0..N_ACT {
                acc += p[a];
                if mask[a] && u <= acc {
                    pick = a;
                    break;
                }
                pick = a;
            }
            pick
        };
        self.log.lock().unwrap().push((step, *feats, *mask, rule, a, p[a].max(1e-8).ln()));
        a
    }
}

/// Records what the rule decides (for imitation learning); always returns the rule.
#[cfg(feature = "std")]
pub struct RuleRecorder {
    pub log: DecisionLog,
}

#[cfg(feature = "std")]
impl TurnPolicy for RuleRecorder {
    fn decide(&mut self, step: usize, feats: &[f32; N_FEAT], mask: &[bool; N_ACT], rule: usize) -> usize {
        self.log.lock().unwrap().push((step, *feats, *mask, rule, rule, 0.0));
        rule
    }
}
