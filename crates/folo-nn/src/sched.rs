//! LR / momentum schedule (docs/MODEL.md §8.4, `folo.sched` in docs/FORMAT.md): linear warmup followed by
//! linear, cosine, WSD, cosine-with-restarts (SGDR), polynomial decay, or OneCycleLR.

use serde::{Deserialize, Serialize};

use crate::optim::{Optimizer, ParamGroup, is_bias_group};
use crate::{Error, Result};

/// Default decay-phase fraction for [`DecayKind::Wsd`] (last 20%).
pub const WSD_DEFAULT_DECAY_FRACTION: f64 = 0.2;
/// Default number of equal cosine cycles for [`DecayKind::CosineRestarts`].
pub const DEFAULT_RESTART_CYCLES: u64 = 3;
/// Default cycle-length multiplier (`T_mult`) for [`DecayKind::CosineRestarts`].
pub const DEFAULT_RESTART_MULT: u64 = 1;
/// Default exponent `p` for [`DecayKind::Polynomial`] (`1.0`, matching linear decay).
pub const DEFAULT_POLY_POWER: f64 = 1.0;
/// Default rising-phase fraction for [`DecayKind::OneCycle`] (Smith & Topin 2019: `0.3`).
pub const DEFAULT_ONE_CYCLE_PCT_START: f64 = 0.3;
/// Default initial LR divisor for [`DecayKind::OneCycle`] (Smith & Topin 2019: `25.0`).
pub const DEFAULT_ONE_CYCLE_DIV_FACTOR: f64 = 25.0;

/// The decay shape after warmup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecayKind {
    /// `lf(t) = (1 − t / max(T − 1, 1)) · (1 − lrf) + lrf`.
    Linear,
    /// `lf(t) = lrf + (1 − lrf) · (1 + cos(π · t / max(T − 1, 1))) / 2`.
    Cosine,
    /// Warmup–Stable–Decay: holds `1.0` then decays over the final `decay_fraction` with [`WsdTail`].
    Wsd,
    /// Cosine annealing with warm restarts (SGDR).
    CosineRestarts,
    /// Power-law polynomial decay: `lf(t) = lrf + (1 − lrf) · (1 − x)^p`.
    Polynomial,
    /// OneCycleLR (Smith & Topin 2019): cosine rise then cosine anneal with inverse momentum cycling (`warmup_iters == 0`).
    OneCycle,
}

/// Decay tail shape for [`DecayKind::Wsd`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WsdTail {
    /// Linear decay from `1.0` to `lrf` (default).
    #[default]
    Linear,
    /// Half-cosine decay from `1.0` to `lrf`.
    Cosine,
    /// `1 − sqrt(u)` decay from `1.0` to `lrf`.
    Sqrt,
}

/// The unit the schedule advances in (optimizer steps).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SchedUnit {
    /// One `optimizer.step()`.
    Iteration,
}

/// `folo.sched` (docs/FORMAT.md).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedContract {
    /// Decay shape.
    #[serde(rename = "type")]
    pub kind: DecayKind,
    /// Always `"iteration"`.
    pub unit: SchedUnit,
    /// Number of epochs.
    pub epochs: u64,
    /// Optimizer steps per epoch (`spe`).
    pub steps_per_epoch: u64,
    /// Final LR fraction.
    pub lrf: f64,
    /// Warmup length `W` in iterations.
    pub warmup_iters: u64,
    /// Bias group LR at iteration 0.
    pub warmup_bias_lr: f64,
    /// Momentum / β1 at iteration 0.
    pub warmup_momentum: f64,
    /// Completed iterations; equals `sched.__step`.
    pub step: u64,
    /// [`DecayKind::Wsd`] decay fraction in `(0, 1]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decay_fraction: Option<f64>,
    /// [`DecayKind::Wsd`] decay tail shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wsd_tail: Option<WsdTail>,
    /// [`DecayKind::CosineRestarts`] first post-warmup cycle length `T_0 >= 1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart_period: Option<u64>,
    /// [`DecayKind::CosineRestarts`] cycle-length multiplier `T_mult >= 1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart_mult: Option<u64>,
    /// [`DecayKind::Polynomial`] decay exponent `p > 0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poly_power: Option<f64>,
    /// [`DecayKind::OneCycle`] rising-phase fraction in `(0, 1)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub one_cycle_pct_start: Option<f64>,
    /// [`DecayKind::OneCycle`] initial LR divisor `>= 1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub one_cycle_div_factor: Option<f64>,
}

/// Schedule state: parameters and iteration counter `t`.
///
/// ```
/// use folo_nn::{DecayKind, LrSchedule};
/// let s = LrSchedule::new(DecayKind::Linear, 30, 13, 0.01, 3.0, 0.1, 0.8).unwrap();
/// assert_eq!((s.total_iters(), s.warmup_iters()), (390, 100));
/// assert_eq!(s.lf(0), 1.0);
/// assert!((s.lf(389) - 0.01).abs() < 1e-15);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LrSchedule {
    c: SchedContract,
}

/// Warmup floor in iterations (docs/MODEL.md §8.4), capped to 30% of the run.
pub const WARMUP_FLOOR: u64 = 100;
const WARMUP_FLOOR_TENTHS: u64 = 3;

/// Compute warmup iterations with [`WARMUP_FLOOR`] (capped to 30% of `epochs * steps_per_epoch`).
pub fn warmup_iters(warmup_epochs: f64, epochs: u64, steps_per_epoch: u64) -> u64 {
    warmup_iters_floor(warmup_epochs, epochs, steps_per_epoch, WARMUP_FLOOR)
}

/// [`warmup_iters`] with an explicit `floor` (still capped to 30% of the run and `(epochs - 1) * spe`).
pub fn warmup_iters_floor(warmup_epochs: f64, epochs: u64, steps_per_epoch: u64, floor: u64) -> u64 {
    if warmup_epochs.is_nan() || warmup_epochs <= 0.0 {
        return 0;
    }
    let total = epochs.saturating_mul(steps_per_epoch);
    let floor = floor.min(total.saturating_mul(WARMUP_FLOOR_TENTHS) / 10);
    let w = ((warmup_epochs * steps_per_epoch as f64).round() as u64).max(floor);
    w.min(epochs.saturating_sub(1).saturating_mul(steps_per_epoch))
}

#[inline]
fn interp(t: u64, w: u64, a: f64, b: f64) -> f64 {
    a + (b - a) * (t as f64 / w as f64)
}

#[inline]
fn cos_decay(u: f64) -> f64 {
    0.5 * (1.0 + (std::f64::consts::PI * u).cos())
}

#[inline]
fn cos_rise(u: f64) -> f64 {
    0.5 * (1.0 - (std::f64::consts::PI * u).cos())
}

impl LrSchedule {
    /// Build a schedule computing `warmup_iters` from `warmup_epochs` via [`warmup_iters`].
    pub fn new(
        kind: DecayKind,
        epochs: u64,
        steps_per_epoch: u64,
        lrf: f64,
        warmup_epochs: f64,
        warmup_bias_lr: f64,
        warmup_momentum: f64,
    ) -> Result<Self> {
        let w = warmup_iters(warmup_epochs, epochs, steps_per_epoch);
        Self::with_warmup_iters(kind, epochs, steps_per_epoch, lrf, w, warmup_bias_lr, warmup_momentum)
    }

    /// Build a schedule with an exact warmup length in iterations.
    pub fn with_warmup_iters(
        kind: DecayKind,
        epochs: u64,
        steps_per_epoch: u64,
        lrf: f64,
        warmup_iters: u64,
        warmup_bias_lr: f64,
        warmup_momentum: f64,
    ) -> Result<Self> {
        Self::from_contract(SchedContract {
            kind,
            unit: SchedUnit::Iteration,
            epochs,
            steps_per_epoch,
            lrf,
            warmup_iters,
            warmup_bias_lr,
            warmup_momentum,
            step: 0,
            decay_fraction: None,
            wsd_tail: None,
            restart_period: None,
            restart_mult: None,
            poly_power: None,
            one_cycle_pct_start: None,
            one_cycle_div_factor: None,
        })
    }

    /// Configure decay fraction `(0, 1]` and tail shape on [`DecayKind::Wsd`].
    pub fn with_wsd(mut self, decay_fraction: f64, tail: WsdTail) -> Result<Self> {
        (self.c.decay_fraction, self.c.wsd_tail) = (Some(decay_fraction), Some(tail));
        Self::from_contract(self.c)
    }

    /// Configure first post-warmup cycle length (`period >= 1`) and multiplier (`mult >= 1`) on [`DecayKind::CosineRestarts`].
    pub fn with_restarts(mut self, period: u64, mult: u64) -> Result<Self> {
        (self.c.restart_period, self.c.restart_mult) = (Some(period), Some(mult));
        Self::from_contract(self.c)
    }

    /// Configure power exponent (`power > 0`, finite) on [`DecayKind::Polynomial`].
    pub fn with_poly_power(mut self, power: f64) -> Result<Self> {
        self.c.poly_power = Some(power);
        Self::from_contract(self.c)
    }

    /// Configure rising fraction `(0, 1)` and initial divisor `>= 1` on [`DecayKind::OneCycle`].
    pub fn with_one_cycle(mut self, pct_start: f64, div_factor: f64) -> Result<Self> {
        (self.c.one_cycle_pct_start, self.c.one_cycle_div_factor) = (Some(pct_start), Some(div_factor));
        Self::from_contract(self.c)
    }

    /// Validate and construct a schedule from a `folo.sched` contract.
    pub fn from_contract(c: SchedContract) -> Result<Self> {
        let err = |msg: String| Err(Error::Invalid(format!("schedule: {msg}")));
        if ![c.lrf, c.warmup_bias_lr, c.warmup_momentum].iter().all(|v| v.is_finite())
            || c.steps_per_epoch == 0
            || c.epochs == 0
        {
            return err(format!("invalid parameters {c:?}"));
        }
        let total = c.epochs.checked_mul(c.steps_per_epoch).ok_or_else(|| {
            Error::Invalid(format!("schedule: {} epochs × {} steps overflows", c.epochs, c.steps_per_epoch))
        })?;
        if c.warmup_iters > total {
            return err(format!("warmup {} is longer than the run ({total})", c.warmup_iters));
        }
        if c.step > total {
            return err(format!("step {} is past the end ({total})", c.step));
        }
        for (present, req, desc) in [
            (
                c.decay_fraction.is_some() || c.wsd_tail.is_some(),
                DecayKind::Wsd,
                "decay_fraction / wsd_tail are only valid for wsd",
            ),
            (
                c.restart_period.is_some() || c.restart_mult.is_some(),
                DecayKind::CosineRestarts,
                "restart_period / restart_mult are only valid for cosine_restarts",
            ),
            (c.poly_power.is_some(), DecayKind::Polynomial, "poly_power is only valid for polynomial"),
            (
                c.one_cycle_pct_start.is_some() || c.one_cycle_div_factor.is_some(),
                DecayKind::OneCycle,
                "one_cycle_* fields are only valid for one_cycle",
            ),
        ] {
            if present && c.kind != req {
                return err(format!("{desc}, got {:?}", c.kind));
            }
        }
        if let Some(df) = c.decay_fraction
            && (!df.is_finite() || df <= 0.0 || df > 1.0)
        {
            return err(format!("decay_fraction must be in (0, 1], got {df}"));
        }
        if c.restart_period == Some(0) {
            return err("restart_period must be >= 1".into());
        }
        if c.restart_mult == Some(0) {
            return err("restart_mult must be >= 1".into());
        }
        if let Some(p) = c.poly_power
            && (!p.is_finite() || p <= 0.0)
        {
            return err(format!("poly_power must be finite and > 0, got {p}"));
        }
        if c.kind == DecayKind::OneCycle {
            if c.warmup_iters > 0 {
                return err(format!(
                    "one_cycle manages its own warmup via pct_start/div_factor; warmup_iters must be 0, got {}",
                    c.warmup_iters
                ));
            }
            if !(0.0..=1.0).contains(&c.lrf) {
                return err(format!("one_cycle lrf must be in 0..=1, got {}", c.lrf));
            }
        }
        if let Some(pct) = c.one_cycle_pct_start
            && (!pct.is_finite() || pct <= 0.0 || pct >= 1.0)
        {
            return err(format!("one_cycle_pct_start must be finite and in (0, 1), got {pct}"));
        }
        if let Some(div) = c.one_cycle_div_factor
            && (!div.is_finite() || div < 1.0)
        {
            return err(format!("one_cycle_div_factor must be finite and >= 1, got {div}"));
        }
        Ok(LrSchedule { c })
    }

    /// The `folo.sched` contract (with the current step).
    pub fn contract(&self) -> &SchedContract {
        &self.c
    }

    /// `T = epochs · steps_per_epoch`.
    pub fn total_iters(&self) -> u64 {
        self.c.epochs * self.c.steps_per_epoch
    }

    /// Warmup length `W`.
    pub fn warmup_iters(&self) -> u64 {
        self.c.warmup_iters
    }

    /// Iteration counter `t` (completed optimizer steps).
    pub fn step(&self) -> u64 {
        self.c.step
    }

    /// Count one optimizer step.
    pub fn advance(&mut self) {
        self.c.step += 1;
    }

    /// Decay multiplier `lf(t)` (clamped at `T - 1` for `t >= T`).
    pub fn lf(&self, t: u64) -> f64 {
        let total = self.total_iters();
        let denom = total.saturating_sub(1).max(1) as f64;
        let lrf = self.c.lrf;
        let x = (t as f64 / denom).min(1.0);
        match self.c.kind {
            DecayKind::Linear => (1.0 - x) * (1.0 - lrf) + lrf,
            DecayKind::Cosine => lrf + (1.0 - lrf) * (1.0 + (std::f64::consts::PI * x).cos()) / 2.0,
            DecayKind::Wsd => {
                let (w, last) = (self.c.warmup_iters, total.saturating_sub(1));
                let tc = t.min(last);
                if tc < w || total <= 1 {
                    return if t >= total && total <= 1 { lrf } else { 1.0 };
                }
                if t >= last {
                    return lrf;
                }
                let df = self.c.decay_fraction.unwrap_or(WSD_DEFAULT_DECAY_FRACTION);
                let (last_f, tc_f) = (last as f64, tc as f64);
                let decay_start = (w as f64).max(last_f * (1.0 - df));
                if tc_f <= decay_start || last_f <= decay_start {
                    return 1.0;
                }
                let u = ((tc_f - decay_start) / (last_f - decay_start)).clamp(0.0, 1.0);
                let keep = match self.c.wsd_tail.unwrap_or_default() {
                    WsdTail::Linear => 1.0 - u,
                    WsdTail::Cosine => cos_decay(u),
                    WsdTail::Sqrt => 1.0 - u.sqrt(),
                };
                keep + (1.0 - keep) * lrf
            }
            DecayKind::CosineRestarts => {
                let w = self.c.warmup_iters;
                let tc = t.min(total.saturating_sub(1));
                if tc < w {
                    return 1.0;
                }
                let period = self.c.restart_period.unwrap_or_else(|| {
                    total.saturating_sub(w).max(1).div_ceil(DEFAULT_RESTART_CYCLES).max(1)
                });
                let mult = self.c.restart_mult.unwrap_or(DEFAULT_RESTART_MULT);
                let mut rem = (tc - w) as u128;
                let len: u128 = if mult == 1 {
                    rem %= period as u128;
                    period as u128
                } else {
                    let mut cur = period as u128;
                    while rem >= cur {
                        rem -= cur;
                        cur *= mult as u128;
                    }
                    cur
                };
                let u = if len <= 1 { 0.0 } else { rem as f64 / (len - 1) as f64 };
                let keep = cos_decay(u);
                keep + (1.0 - keep) * lrf
            }
            DecayKind::Polynomial => {
                let keep = (1.0 - x).powf(self.c.poly_power.unwrap_or(DEFAULT_POLY_POWER));
                keep + (1.0 - keep) * lrf
            }
            DecayKind::OneCycle => {
                if total <= 1 {
                    return 1.0;
                }
                let pct = self.c.one_cycle_pct_start.unwrap_or(DEFAULT_ONE_CYCLE_PCT_START);
                let div = self.c.one_cycle_div_factor.unwrap_or(DEFAULT_ONE_CYCLE_DIV_FACTOR);
                if x <= pct {
                    let rise = cos_rise(x / pct);
                    rise + (1.0 - rise) * (1.0 / div)
                } else {
                    let keep = cos_decay(((x - pct) / (1.0 - pct)).min(1.0));
                    keep + (1.0 - keep) * lrf
                }
            }
        }
    }

    /// Effective LR multiplier `lr(t) / base_lr` for non-bias parameter groups (includes warmup ramp).
    pub fn effective_lf(&self, t: u64) -> f64 {
        let f = self.lf(t);
        if t < self.c.warmup_iters { interp(t, self.c.warmup_iters, 0.0, f) } else { f }
    }

    /// Learning rate of `group` at iteration `t`.
    pub fn lr_at(&self, t: u64, group: &ParamGroup) -> f64 {
        let target = group.base_lr * self.lf(t);
        if t < self.c.warmup_iters {
            let start = if is_bias_group(&group.name) { self.c.warmup_bias_lr } else { 0.0 };
            interp(t, self.c.warmup_iters, start, target)
        } else {
            target
        }
    }

    /// Momentum (SGD μ / AdamW β1) of `group` at iteration `t`.
    pub fn momentum_at(&self, t: u64, group: &ParamGroup) -> f64 {
        if self.c.kind == DecayKind::OneCycle {
            let total = self.total_iters();
            if total <= 1 {
                return group.base_momentum;
            }
            let x = (t as f64 / (total - 1) as f64).min(1.0);
            let pct = self.c.one_cycle_pct_start.unwrap_or(DEFAULT_ONE_CYCLE_PCT_START);
            let (m_max, m_min) = (group.base_momentum, self.c.warmup_momentum);
            return if x <= pct {
                m_max + (m_min - m_max) * cos_rise(x / pct)
            } else {
                m_min + (m_max - m_min) * cos_rise(((x - pct) / (1.0 - pct)).min(1.0))
            };
        }
        if t < self.c.warmup_iters {
            interp(t, self.c.warmup_iters, self.c.warmup_momentum, group.base_momentum)
        } else {
            group.base_momentum
        }
    }

    /// Set every group's `lr` and `momentum` for the current iteration.
    pub fn apply(&self, opt: &mut dyn Optimizer) {
        self.apply_to_groups(opt.groups_mut());
    }

    /// Set every [`ParamGroup`]'s `lr` and `momentum` for the current iteration.
    pub fn apply_to_groups(&self, groups: &mut [ParamGroup]) {
        let t = self.c.step;
        for g in groups {
            g.lr = self.lr_at(t, g);
            g.momentum = self.momentum_at(t, g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::Tensor;

    fn mk_group(name: &str, lr: f64, mom: f64) -> ParamGroup {
        ParamGroup::new(name, vec![("w".into(), Tensor::zeros([1]))]).lr(lr).momentum(mom)
    }

    fn sched(kind: DecayKind, epochs: u64, spe: u64, lrf: f64, w: u64) -> LrSchedule {
        LrSchedule::with_warmup_iters(kind, epochs, spe, lrf, w, 0.0, 0.8).unwrap()
    }

    fn assert_round_trip(s: &LrSchedule, must_contain: &[&str]) {
        let json = serde_json::to_string(s.contract()).unwrap();
        for needle in must_contain {
            assert!(json.contains(needle), "missing {needle} in {json}");
        }
        assert_eq!(LrSchedule::from_contract(serde_json::from_str(&json).unwrap()).unwrap(), *s);
    }

    #[test]
    fn the_factor_ends_at_lrf() {
        let (lrf, group) = (0.01, mk_group("decay", 0.01, 0.9));
        for kind in [DecayKind::Linear, DecayKind::Cosine, DecayKind::Wsd] {
            for (epochs, spe) in [(2, 1), (1, 3), (10, 13)] {
                let s = LrSchedule::new(kind, epochs, spe, lrf, 0.0, 0.0, 0.8).unwrap();
                let total = s.total_iters();
                assert!(
                    (s.lf(total - 1) - lrf).abs() < 1e-15 && s.lf(total) == s.lf(total - 1),
                    "{kind:?} T={total}"
                );
                let mut c = s.contract().clone();
                c.step = total;
                assert!(LrSchedule::from_contract(c).unwrap().lr_at(total, &group) >= 0.01 * lrf - 1e-18);
            }
        }
    }

    #[test]
    fn docs_model_10_4() {
        let nb = 800usize.div_ceil(16);
        let acc = crate::optim::accumulate_steps(64, 16);
        let spe = nb.div_ceil(acc) as u64;
        assert_eq!((nb, acc, spe), (50, 4, 13));
        let s = LrSchedule::new(DecayKind::Linear, 30, spe, 0.01, 3.0, 0.1, 0.8).unwrap();
        assert_eq!((s.total_iters(), s.warmup_iters()), (390, 100));
        for ((we, e, s_pe), want) in [
            ((0.0, 30, 13), 0),
            ((3.0, 1, 13), 0),
            ((3.0, 10, 13), 39),
            ((3.0, 12, 3), 10),
            ((0.5, 37, 9), 99),
            ((0.5, 334, 1), 100),
            ((3.0, 4, 3), 9),
        ] {
            assert_eq!(warmup_iters(we, e, s_pe), want);
        }
        assert_eq!(
            (
                warmup_iters_floor(3.0, 100, 4, 0),
                warmup_iters_floor(3.0, 100, 4, 100),
                warmup_iters_floor(0.0, 100, 4, 0)
            ),
            (12, warmup_iters(3.0, 100, 4), 0)
        );

        let lr0 = 0.01;
        let (decay, bias) = (mk_group("decay", lr0, 0.937), mk_group("bias", lr0, 0.937));
        let lf = |t: f64| (1.0 - t / 389.0) * (1.0 - 0.01) + 0.01;
        for t in [0u64, 50, 99, 100, 389] {
            let target = lr0 * lf(t as f64);
            let (wd, wb, wm) = if t < 100 {
                let f = t as f64 / 100.0;
                (target * f, 0.1 + (target - 0.1) * f, 0.8 + (0.937 - 0.8) * f)
            } else {
                (target, target, 0.937)
            };
            assert!(
                (s.lr_at(t, &decay) - wd).abs() < 1e-15
                    && (s.lr_at(t, &bias) - wb).abs() < 1e-15
                    && (s.momentum_at(t, &decay) - wm).abs() < 1e-15,
                "t={t}"
            );
        }
        assert_eq!((s.lr_at(0, &decay), s.lr_at(0, &bias), s.lf(0)), (0.0, 0.1, 1.0));
        assert!((s.lf(389) - 0.01).abs() < 1e-15);

        let c = sched(DecayKind::Cosine, 10, 13, 0.01, 0);
        assert_eq!((c.lf(0), c.lr_at(0, &decay)), (1.0, lr0));
        assert!(
            (c.lf(129) - 0.01).abs() < 1e-15
                && (c.lf(64) - (0.01 + 0.99 * cos_decay(64.0 / 129.0))).abs() < 1e-15
        );
        let one = LrSchedule::new(DecayKind::Linear, 1, 1, 0.01, 3.0, 0.1, 0.8).unwrap();
        assert_eq!((one.warmup_iters(), one.lr_at(0, &decay)), (0, lr0));
    }

    #[test]
    fn malformed_contracts_are_errors() {
        let good =
            LrSchedule::new(DecayKind::Linear, 10, 13, 0.01, 3.0, 0.1, 0.8).unwrap().contract().clone();
        let bad = |f: &dyn Fn(&mut SchedContract)| {
            let mut c = good.clone();
            f(&mut c);
            LrSchedule::from_contract(c).unwrap_err().to_string()
        };
        for (f, needle) in [
            (
                &(|c: &mut SchedContract| (c.epochs, c.steps_per_epoch) = (u64::MAX, 2))
                    as &dyn Fn(&mut SchedContract),
                "overflows",
            ),
            (&|c| c.warmup_iters = 131, "warmup"),
            (&|c| c.step = 131, "past the end"),
            (&|c| c.steps_per_epoch = 0, "invalid"),
            (&|c| c.lrf = f64::NAN, "invalid"),
            (&|c| c.decay_fraction = Some(0.2), "wsd"),
            (&|c| c.wsd_tail = Some(WsdTail::Cosine), "wsd"),
            (&|c| c.restart_period = Some(10), "cosine_restarts"),
            (&|c| c.restart_mult = Some(2), "cosine_restarts"),
        ] {
            assert!(bad(f).contains(needle), "missing `{needle}`");
        }
        assert_eq!(warmup_iters(3.0, u64::MAX, u64::MAX), u64::MAX);
        assert!(LrSchedule::new(DecayKind::Linear, u64::MAX, 2, 0.01, 3.0, 0.1, 0.8).is_err());

        let wsd = sched(DecayKind::Wsd, 10, 10, 0.01, 0);
        for df in [0.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(wsd.clone().with_wsd(df, WsdTail::Linear).is_err());
        }
        assert!(wsd.with_restarts(10, 2).is_err());
        let sgdr = sched(DecayKind::CosineRestarts, 10, 10, 0.01, 0);
        assert!(
            sgdr.clone().with_restarts(0, 1).is_err()
                && sgdr.clone().with_restarts(10, 0).is_err()
                && sgdr.with_wsd(0.2, WsdTail::Linear).is_err()
        );
    }

    #[test]
    fn wsd_plateau_tails_and_contract_round_trip() {
        let lrf = 0.01;
        let s = LrSchedule::with_warmup_iters(DecayKind::Wsd, 101, 1, lrf, 10, 0.1, 0.8).unwrap();
        let decay_g = mk_group("decay", 0.01, 0.9);
        assert!(s.lr_at(0, &decay_g) == 0.0 && (s.lr_at(5, &decay_g) - 0.005).abs() < 1e-15);
        for t in 10..=80 {
            assert!(s.lf(t) == 1.0 && (s.lr_at(t, &decay_g) - 0.01).abs() < 1e-15, "plateau t={t}");
        }
        assert!((s.lf(90) - 0.505).abs() < 1e-14 && (s.lf(100) - lrf).abs() < 1e-15 && s.lf(101) == lrf);

        for (tail, mid) in
            [(WsdTail::Linear, 0.5), (WsdTail::Cosine, 0.5), (WsdTail::Sqrt, 1.0 - 0.5f64.sqrt())]
        {
            let st = s.clone().with_wsd(0.2, tail).unwrap();
            assert!((1..=101).all(|t| st.lf(t) <= st.lf(t - 1) + 1e-15), "{tail:?} non-monotonic");
            assert!(st.lf(80) == 1.0 && (st.lf(100) - lrf).abs() < 1e-15);
            assert!((st.lf(90) - (lrf + (1.0 - lrf) * mid)).abs() < 1e-14, "{tail:?} mid");
        }

        let lin = sched(DecayKind::Linear, 10, 13, lrf, 0);
        let wsd_lin = sched(DecayKind::Wsd, 10, 13, lrf, 0).with_wsd(1.0, WsdTail::Linear).unwrap();
        let cos = sched(DecayKind::Cosine, 10, 13, lrf, 0);
        let wsd_cos = sched(DecayKind::Wsd, 10, 13, lrf, 0).with_wsd(1.0, WsdTail::Cosine).unwrap();
        for t in 0..=130 {
            assert!(
                (wsd_lin.lf(t) - lin.lf(t)).abs() < 1e-15 && (wsd_cos.lf(t) - cos.lf(t)).abs() < 1e-15,
                "t={t}"
            );
        }

        let tiny = sched(DecayKind::Wsd, 10, 1, lrf, 0).with_wsd(1e-17, WsdTail::Linear).unwrap();
        assert_eq!((tiny.lf(8), tiny.lf(9), sched(DecayKind::Wsd, 1, 1, lrf, 0).lf(0)), (1.0, lrf, 1.0));
        let long_w = sched(DecayKind::Wsd, 101, 1, lrf, 90);
        assert!(
            long_w.lf(85) == 1.0
                && long_w.lf(90) == 1.0
                && (long_w.lf(95) - 0.505).abs() < 1e-14
                && (long_w.lf(100) - lrf).abs() < 1e-15
        );
        let all_w = sched(DecayKind::Wsd, 10, 1, lrf, 10);
        assert_eq!((all_w.lf(9), all_w.lf(10)), (1.0, 1.0));

        let legacy = r#"{"type":"linear","unit":"iteration","epochs":10,"steps_per_epoch":13,"lrf":0.01,"warmup_iters":0,"warmup_bias_lr":0.0,"warmup_momentum":0.8,"step":0}"#;
        assert_eq!(LrSchedule::from_contract(serde_json::from_str(legacy).unwrap()).unwrap(), lin);
        let lin_json = serde_json::to_string(lin.contract()).unwrap();
        assert!(!lin_json.contains("decay_fraction") && !lin_json.contains("restart_period"));
        assert_round_trip(&wsd_cos, &[r#""type":"wsd""#, r#""wsd_tail":"cosine""#]);
    }

    #[test]
    fn cosine_restarts_cycles_mult_warmup_and_json() {
        let lrf = 0.01;
        let cos = sched(DecayKind::Cosine, 10, 10, lrf, 0);
        let sgdr1 = sched(DecayKind::CosineRestarts, 10, 10, lrf, 0).with_restarts(100, 1).unwrap();
        assert!((0..=100).all(|t| (sgdr1.lf(t) - cos.lf(t)).abs() < 1e-15));

        let def = sched(DecayKind::CosineRestarts, 9, 10, lrf, 0);
        assert!([0u64, 30, 60].iter().all(|&s| def.lf(s) == 1.0 && (def.lf(s + 29) - lrf).abs() < 1e-15));

        let p1 = sched(DecayKind::CosineRestarts, 10, 1, 2.0, 0).with_restarts(1, 2).unwrap();
        assert!(p1.lf(0) == 1.0 && p1.lf(1) == 1.0 && (p1.lf(2) - 2.0).abs() < 1e-15);
        let max_lrf = sched(DecayKind::CosineRestarts, 10, 1, f64::MAX, 0).with_restarts(5, 1).unwrap();
        assert_eq!((max_lrf.lf(0), max_lrf.lf(4)), (1.0, f64::MAX));

        let eq = LrSchedule::with_warmup_iters(DecayKind::CosineRestarts, 10, 10, lrf, 10, 0.1, 0.8)
            .unwrap()
            .with_restarts(30, 1)
            .unwrap();
        assert!((0..10).all(|t| eq.lf(t) == 1.0) && eq.lf(100) == eq.lf(99));
        assert!([10u64, 40, 70].iter().all(|&s| eq.lf(s) == 1.0 && (eq.lf(s + 29) - lrf).abs() < 1e-15));

        let geo = sched(DecayKind::CosineRestarts, 7, 10, lrf, 0).with_restarts(10, 2).unwrap();
        assert!(
            [(0, 9), (10, 29), (30, 69)]
                .iter()
                .all(|&(a, b)| geo.lf(a) == 1.0 && (geo.lf(b) - lrf).abs() < 1e-15)
        );
        assert_eq!(geo.lf(70), geo.lf(69));

        let huge = sched(DecayKind::CosineRestarts, 1 << 40, 1, lrf, 0).with_restarts(10, 2).unwrap();
        let v = huge.lf((1 << 40) - 1);
        assert!(v.is_finite() && (lrf..=1.0).contains(&v));

        let (all_w, one) =
            (sched(DecayKind::CosineRestarts, 5, 1, lrf, 5), sched(DecayKind::CosineRestarts, 1, 1, lrf, 0));
        assert_eq!((all_w.lf(0), all_w.lf(5), one.lf(0), one.lf(1)), (1.0, 1.0, 1.0, 1.0));
        assert_round_trip(
            &geo,
            &[r#""type":"cosine_restarts""#, r#""restart_period":10"#, r#""restart_mult":2"#],
        );
    }

    #[test]
    fn effective_lf_ramps_during_warmup_and_matches_lf_after() {
        let (lr0, decay) = (0.01, mk_group("decay", 0.01, 0.937));
        for kind in [DecayKind::Linear, DecayKind::Cosine, DecayKind::Wsd, DecayKind::Polynomial] {
            let s = LrSchedule::with_warmup_iters(kind, 10, 10, 0.01, 20, 0.1, 0.8).unwrap();
            assert_eq!(s.effective_lf(0), 0.0, "{kind:?} t=0");
            assert!((0..100).all(|t| (s.effective_lf(t) - s.lr_at(t, &decay) / lr0).abs() < 1e-14));
            assert!((20..100).all(|t| s.effective_lf(t) == s.lf(t)));
        }
    }
}
