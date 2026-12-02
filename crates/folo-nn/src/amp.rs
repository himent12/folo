//! Dynamic loss scaling for mixed-precision training (PyTorch's `torch.cuda.amp.GradScaler`, `folo.amp`).

use folo_core::{DType, Tensor, no_grad};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::optim::simd::unscale_check_slice;
use crate::optim::{PAR_THRESHOLD, check_aliasing, cpu_fast};
use crate::{Error, Result};

/// PyTorch's initial loss scale, `2^16`.
pub const INIT_SCALE: f64 = 65536.0;
/// Growth factor after [`GROWTH_INTERVAL`] finite steps.
pub const GROWTH_FACTOR: f64 = 2.0;
/// Backoff factor after a step with non-finite gradients.
pub const BACKOFF_FACTOR: f64 = 0.5;
/// Finite steps in a row before the scale grows.
pub const GROWTH_INTERVAL: u64 = 2000;
/// Largest loss scale (`2^126`): both `S` and `1/S` stay normal `f32`.
pub const MAX_SCALE: f64 = (1u128 << 126) as f64;
/// Smallest loss scale (`2^-126`).
pub const MIN_SCALE: f64 = 1.0 / MAX_SCALE;

/// Whether `s` and `1 / s` are both normal `f32` values.
pub fn usable_scale(s: f64) -> bool {
    let f = s as f32;
    f > 0.0 && f.is_normal() && (1.0 / f).is_normal()
}

/// Device-only non-blocking half of [`unscale_`]: returns `Ok(Some(flag))` (`U32` scalar on device, `0` iff all
/// finite) when all `grads` share one non-CPU device and the multi-tensor kernel applies; otherwise `Ok(None)`.
pub fn unscale_prepare_device_(grads: &[&Tensor], inv_scale: f32) -> Result<Option<Tensor>> {
    let Some(dev) = grads.first().map(|g| g.device()) else { return Ok(None) };
    if dev.is_cpu() || !grads.iter().all(|g| g.device() == dev) {
        return Ok(None);
    }
    let _g = no_grad();
    let flag = Tensor::zeros_with([1], DType::U32, dev)?;
    Ok(Tensor::unscale_check_many_(grads, inv_scale, &flag)?.then_some(flag))
}

/// Multiply every tensor of `grads` by `inv_scale` in place and return whether every result is finite.
/// Tensors must not share storage.
pub fn unscale_(grads: &[&Tensor], inv_scale: f32) -> Result<bool> {
    let _g = no_grad();
    let mut finite = true;
    if cpu_fast(grads) {
        if grads.len() > 1
            && grads.iter().map(|g| g.numel()).sum::<usize>() >= PAR_THRESHOLD
            && check_aliasing(grads.iter().copied(), std::iter::empty()).0
        {
            return folo_core::cpu::in_pool(|| {
                let flags = grads
                    .par_iter()
                    .map(|g| {
                        let _g = no_grad();
                        Ok(g.update_f32(|s| unscale_check_slice(s, inv_scale))?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(flags.into_iter().all(|ok| ok))
            });
        }
        for g in grads {
            finite &= g.update_f32(|s| unscale_check_slice(s, inv_scale))?;
        }
        return Ok(finite);
    }
    let (mut flags, mut sums) = (Vec::new(), Vec::new());
    let rest = if let Some(flag) = unscale_prepare_device_(grads, inv_scale)? {
        flags.push(flag);
        &[][..]
    } else {
        grads
    };
    for g in rest {
        let dev = g.device();
        if !dev.is_cpu() {
            let idx = match flags.iter().position(|f: &Tensor| f.device() == dev) {
                Some(i) => i,
                None => {
                    flags.push(Tensor::zeros_with([1], DType::U32, dev)?);
                    flags.len() - 1
                }
            };
            if g.unscale_check_(inv_scale, &flags[idx])? {
                continue;
            }
        }
        if cpu_fast(&[g]) {
            finite &= g.update_f32(|s| unscale_check_slice(s, inv_scale))?;
            continue;
        }
        g.mul_scalar_assign(inv_scale)?;
        if dev.is_cpu() && g.dtype() == DType::F32 {
            finite &= g.contiguous()?.with_f32_slice(|s| s.iter().all(|v| v.is_finite()))?;
        } else {
            sums.push(g.mul_scalar(0.0)?.sum_all()?.to_dtype(DType::F32)?.to_device(folo_core::Device::Cpu)?);
        }
    }
    for f in &flags {
        finite &= f.to_vec::<u32>()?[0] == 0;
    }
    for s in &sums {
        finite &= s.item::<f32>()? == 0.0;
    }
    Ok(finite)
}

/// Outcome of [`GradScaler::update`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleUpdate {
    /// The step was taken; the scale is unchanged.
    Kept,
    /// The step was taken and completed a growth interval: the scale grew.
    Grew,
    /// The gradients were not finite: the step was skipped and the scale backed off.
    BackedOff,
}

/// The `folo.amp` checkpoint entry (docs/FORMAT.md).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmpContract {
    /// Current loss scale.
    pub scale: f64,
    /// [`GradScaler::growth_factor`].
    pub growth_factor: f64,
    /// [`GradScaler::backoff_factor`].
    pub backoff_factor: f64,
    /// [`GradScaler::growth_interval`].
    pub growth_interval: u64,
    /// Finite steps since the last growth or backoff.
    pub growth_tracker: u64,
    /// Steps skipped for non-finite gradients over the whole run.
    pub skipped_steps: u64,
    /// Consecutive steps skipped up to now (`0` after a finite step).
    pub skip_streak: u64,
}

/// Dynamic loss scaler for mixed-precision training.
#[derive(Debug, Clone, PartialEq)]
pub struct GradScaler {
    c: AmpContract,
}

impl Default for GradScaler {
    fn default() -> Self {
        GradScaler {
            c: AmpContract {
                scale: INIT_SCALE,
                growth_factor: GROWTH_FACTOR,
                backoff_factor: BACKOFF_FACTOR,
                growth_interval: GROWTH_INTERVAL,
                growth_tracker: 0,
                skipped_steps: 0,
                skip_streak: 0,
            },
        }
    }
}

impl GradScaler {
    /// PyTorch defaults: scale `2^16`, growth 2 every 2000 finite steps, backoff 0.5.
    pub fn new() -> Self {
        Self::default()
    }

    /// Explicit settings (`usable_scale(init_scale)`, `growth_factor > 1`, `0 < backoff_factor < 1`, `growth_interval >= 1`).
    pub fn with_options(
        init_scale: f64,
        growth_factor: f64,
        backoff_factor: f64,
        growth_interval: u64,
    ) -> Result<Self> {
        let s = GradScaler {
            c: AmpContract {
                scale: init_scale,
                growth_factor,
                backoff_factor,
                growth_interval,
                ..Self::default().c
            },
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<()> {
        let c = &self.c;
        let ok = usable_scale(c.scale)
            && c.growth_factor.is_finite()
            && c.growth_factor > 1.0
            && c.backoff_factor > 0.0
            && c.backoff_factor < 1.0
            && c.growth_interval >= 1
            && c.growth_tracker < c.growth_interval;
        if ok {
            Ok(())
        } else {
            Err(Error::Invalid(format!("invalid loss scaler settings or state: {self:?}")))
        }
    }

    /// Current loss scale `S`.
    pub fn scale(&self) -> f64 {
        self.c.scale
    }

    /// `1 / S` as `f32`.
    pub fn inv_scale(&self) -> f32 {
        (1.0 / self.c.scale) as f32
    }

    /// Growth factor.
    pub fn growth_factor(&self) -> f64 {
        self.c.growth_factor
    }

    /// Backoff factor.
    pub fn backoff_factor(&self) -> f64 {
        self.c.backoff_factor
    }

    /// Finite steps in a row before the scale grows.
    pub fn growth_interval(&self) -> u64 {
        self.c.growth_interval
    }

    /// Finite steps since the last growth or backoff.
    pub fn growth_tracker(&self) -> u64 {
        self.c.growth_tracker
    }

    /// Steps skipped for non-finite gradients so far.
    pub fn skipped_steps(&self) -> u64 {
        self.c.skipped_steps
    }

    /// Consecutive skipped steps up to now (`0` after a finite step).
    pub fn skip_streak(&self) -> u64 {
        self.c.skip_streak
    }

    /// Record step outcome (`found_inf` = skipped step): back off on overflow, else advance growth tracker.
    pub fn update(&mut self, found_inf: bool) -> ScaleUpdate {
        if found_inf {
            let backed = self.c.scale * self.c.backoff_factor;
            if usable_scale(backed) {
                self.c.scale = backed;
            }
            self.c.growth_tracker = 0;
            self.c.skipped_steps += 1;
            self.c.skip_streak += 1;
            return ScaleUpdate::BackedOff;
        }
        self.c.skip_streak = 0;
        self.c.growth_tracker += 1;
        if self.c.growth_tracker < self.c.growth_interval {
            return ScaleUpdate::Kept;
        }
        self.c.growth_tracker = 0;
        let grown = self.c.scale * self.c.growth_factor;
        if usable_scale(grown) {
            self.c.scale = grown;
            ScaleUpdate::Grew
        } else {
            ScaleUpdate::Kept
        }
    }

    /// The `folo.amp` checkpoint entry.
    pub fn contract(&self) -> AmpContract {
        self.c
    }

    /// Construct and validate a scaler from a `folo.amp` entry.
    pub fn from_contract(c: &AmpContract) -> Result<Self> {
        let s = GradScaler { c: *c };
        s.validate()?;
        if s.c.skip_streak > s.c.skipped_steps {
            return Err(Error::Invalid(format!(
                "loss scaler state with more skips in a row than in all: {s:?}"
            )));
        }
        Ok(s)
    }

    /// Compact JSON for `folo.amp`.
    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.contract()).expect("the contract serialises")
    }

    /// Parse a `folo.amp` JSON value.
    pub fn from_json(s: &str) -> Result<Self> {
        let c: AmpContract = serde_json::from_str(s)
            .map_err(|e| Error::Metadata(format!("folo.amp is not a loss scaler state: {e}")))?;
        Self::from_contract(&c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflow_skips_and_backs_off() {
        let mut s = GradScaler::new();
        assert!((0..5).all(|_| s.update(false) == ScaleUpdate::Kept) && s.growth_tracker() == 5);
        assert_eq!(
            (s.update(true), s.scale(), s.growth_tracker(), s.skipped_steps()),
            (ScaleUpdate::BackedOff, 32768.0, 0, 1)
        );
        assert_eq!(
            (s.update(true), s.scale(), s.skipped_steps(), s.skip_streak()),
            (ScaleUpdate::BackedOff, 16384.0, 2, 2)
        );
        assert_eq!((s.update(false), s.skipped_steps(), s.skip_streak()), (ScaleUpdate::Kept, 2, 0));
    }

    #[test]
    fn grows_after_the_interval_of_finite_steps() {
        let mut s = GradScaler::with_options(8.0, 2.0, 0.5, 3).unwrap();
        assert_eq!(
            [s.update(false), s.update(false), s.update(false)],
            [ScaleUpdate::Kept, ScaleUpdate::Kept, ScaleUpdate::Grew]
        );
        assert_eq!((s.scale(), s.growth_tracker(), s.update(true)), (16.0, 0, ScaleUpdate::BackedOff));
        assert_eq!([s.update(false), s.update(false)], [ScaleUpdate::Kept; 2]);
        assert_eq!((s.scale(), s.update(false), s.scale()), (8.0, ScaleUpdate::Grew, 16.0));
        let mut d = GradScaler::new();
        let grew = (0..2000).filter(|_| d.update(false) == ScaleUpdate::Grew).count();
        assert_eq!((grew, d.scale(), d.growth_tracker()), (1, 131072.0, 0));
    }

    #[test]
    fn the_scale_stays_a_usable_f32() {
        let p = |e: i32| 2f64.powi(e);
        assert_eq!((MAX_SCALE, MIN_SCALE), (p(126), p(-126)));
        assert!(usable_scale(p(126)) && usable_scale(p(-126)) && usable_scale(1.0));
        assert!(
            !usable_scale(p(127)) && !usable_scale(p(128)) && !usable_scale(p(-127)) && !usable_scale(0.0)
        );
        let mut s = GradScaler::with_options(p(125), 2.0, 0.5, 1).unwrap();
        assert_eq!(
            (s.update(false), s.scale(), s.update(false), s.scale()),
            (ScaleUpdate::Grew, p(126), ScaleUpdate::Kept, p(126))
        );
        assert!(((s.scale() as f32) * s.inv_scale() - 1.0).abs() < 1e-6 && s.inv_scale().is_normal());
        let mut s = GradScaler::with_options(p(-126), 2.0, 0.5, 1).unwrap();
        assert_eq!((s.update(true), s.scale(), s.skipped_steps()), (ScaleUpdate::BackedOff, p(-126), 1));
        for bad in [p(127), p(128), f64::MAX, f64::INFINITY, p(-127)] {
            assert!(GradScaler::with_options(bad, 2.0, 0.5, 1).is_err(), "{bad:e}");
            assert!(
                GradScaler::from_contract(&AmpContract { scale: bad, ..GradScaler::new().contract() })
                    .is_err()
            );
        }
    }

    #[test]
    fn contract_round_trips_exactly() {
        let mut s = GradScaler::new();
        for i in 0..37 {
            s.update(i % 11 == 3);
        }
        let back = GradScaler::from_json(&s.to_json()).unwrap();
        assert_eq!(
            (&back, back.scale().to_bits(), back.skip_streak()),
            (&s, s.scale().to_bits(), s.skip_streak())
        );
        assert!(GradScaler::from_json("{\"scale\": 1.0}").is_err());
        assert!(
            GradScaler::from_contract(&AmpContract { growth_tracker: s.growth_interval(), ..s.contract() })
                .is_err()
        );
        assert!(
            GradScaler::from_contract(&AmpContract { skip_streak: s.skipped_steps() + 1, ..s.contract() })
                .is_err()
        );
        for (sc, gf, bf, gi) in
            [(0.0, 2.0, 0.5, 1), (1.0, 1.0, 0.5, 1), (1.0, 2.0, 1.0, 1), (1.0, 2.0, 0.5, 0)]
        {
            assert!(GradScaler::with_options(sc, gf, bf, gi).is_err());
        }
    }
}
