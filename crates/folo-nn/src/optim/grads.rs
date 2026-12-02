//! Gradient accumulation over several backward passes, and global-norm clipping.

use std::collections::{HashMap, HashSet};

use folo_core::backend::{NormReduce, OptimStep};
use folo_core::{DType, Device, Grads, Tensor, TensorId, no_grad};
use rayon::prelude::*;

use super::simd::{
    ScaledSumSq, axpby_slice, check_finite_slice, check_sum_sq_f64_slice, scale_slice_f64, sum_sq_f64_slice,
    unscale_check_slice, unscale_check_sum_sq_slice,
};
use super::{GradSource, PAR_THRESHOLD, cpu_fast, storage_key};
use crate::Result;

/// Prepared device-side norm reduction for two-phase mixed-precision unscale+clip
/// ([`GradAccumulator::unscale_clip_device_prepare`] / [`DeviceUnscaleClip::apply`]).
pub struct DeviceUnscaleClip<'a> {
    acc: &'a mut GradAccumulator,
    plan: ClipPlan,
}

impl std::fmt::Debug for DeviceUnscaleClip<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceUnscaleClip")
            .field("max_norm", &self.plan.max_norm)
            .field("pre", &self.plan.pre)
            .field("r_shape", self.plan.r.shape())
            .finish()
    }
}

impl DeviceUnscaleClip<'_> {
    /// Device `F32` scalar whose single value is finite iff every accumulated gradient was finite.
    pub fn finite_scalar(&self) -> &Tensor {
        &self.plan.r
    }

    /// Phase 2 of device unscale+clip: applies the two-factor clip multipliers in place.
    pub fn apply(self) -> Result<()> {
        self.acc.apply_clip_device(&self.plan)
    }
}

struct ClipPlan {
    r: Tensor,
    root: Tensor,
    h: Tensor,
    one: Tensor,
    max_norm: f64,
    pre: f32,
}

struct Slot {
    param: Tensor,
    buf: Option<Tensor>,
    valid: bool,
    adopted: bool,
}

#[inline]
fn is_cpu_fast_pair(buf: &Tensor, g: &Tensor) -> bool {
    cpu_fast(&[buf]) && g.device().is_cpu() && g.dtype() == DType::F32 && buf.shape() == g.shape()
}

/// Sums the gradients of a fixed set of parameters over several backward passes (docs/MODEL.md §8.3),
/// reusing private buffers across windows (or adopting unaliased owned buffers via [`GradAccumulator::add_owned`]).
pub struct GradAccumulator {
    slots: Vec<Slot>,
    index: HashMap<TensorId, usize>,
    passes: usize,
}

impl GradAccumulator {
    /// An accumulator for `params` (gradients of other tensors are ignored).
    pub fn new(params: &[Tensor]) -> Self {
        let (mut index, mut slots) = (HashMap::with_capacity(params.len()), Vec::with_capacity(params.len()));
        for p in params {
            if let std::collections::hash_map::Entry::Vacant(e) = index.entry(p.id()) {
                e.insert(slots.len());
                slots.push(Slot { param: p.clone(), buf: None, valid: false, adopted: false });
            }
        }
        GradAccumulator { slots, index, passes: 0 }
    }

    fn valid_bufs(&self) -> impl Iterator<Item = &Tensor> {
        self.slots.iter().filter(|s| s.valid).map(|s| s.buf.as_ref().expect("valid"))
    }

    fn valid_bufs_vec(&self) -> Vec<&Tensor> {
        self.valid_bufs().collect()
    }

    fn fold_valid_bufs<T: Send, A>(
        &self,
        par: bool,
        init: A,
        f: impl Fn(&Tensor) -> Result<T> + Sync,
        mut fold: impl FnMut(A, T) -> A,
    ) -> Result<A> {
        if par {
            let items: Vec<T> = folo_core::cpu::in_pool(|| {
                self.slots
                    .par_iter()
                    .filter(|s| s.valid)
                    .map(|s| {
                        let _g = no_grad();
                        f(s.buf.as_ref().expect("valid"))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            Ok(items.into_iter().fold(init, fold))
        } else {
            self.valid_bufs().try_fold(init, |acc, b| Ok(fold(acc, f(b)?)))
        }
    }

    /// Add the gradients of one backward pass, copying into private accumulation buffers.
    pub fn add(&mut self, grads: &Grads) -> Result<()> {
        let _g = no_grad();
        let pairs: Vec<(usize, &Tensor)> =
            self.slots.iter().enumerate().filter_map(|(i, s)| grads.get(&s.param).map(|g| (i, g))).collect();
        let empty_snaps = self.snapshot_aliased_empty(&pairs)?;
        self.add_valid_pairs(&pairs)?;
        for (pos, &(i, g)) in pairs.iter().enumerate() {
            if !self.slots[i].valid {
                let src = empty_snaps.get(pos).and_then(Option::as_ref).unwrap_or(g);
                copy_into_private_slot(&mut self.slots[i], src)?;
            }
        }
        self.passes += 1;
        Ok(())
    }

    /// Add the gradients of one backward pass, taking ownership of `grads` and adopting unaliased
    /// contiguous `F32` buffers on empty slots with zero copy (released on [`GradAccumulator::zero`]).
    pub fn add_owned(&mut self, mut grads: Grads) -> Result<()> {
        let _g = no_grad();
        let key_counts = if self.slots.iter().any(|s| !s.valid && grads.get(&s.param).is_some()) {
            let mut counts: HashMap<usize, u32> = HashMap::with_capacity(self.slots.len() * 3);
            for s in &self.slots {
                *counts.entry(storage_key(&s.param)).or_insert(0) += 2;
                if let Some(b) = &s.buf {
                    *counts.entry(storage_key(b)).or_insert(0) += 2;
                }
                if let Some(g) = grads.get(&s.param) {
                    *counts.entry(storage_key(g)).or_insert(0) += 1;
                }
            }
            counts
        } else {
            HashMap::new()
        };

        let extracted: Vec<(usize, Tensor)> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| grads.remove(&s.param).map(|g| (i, g)))
            .collect();
        drop(grads);

        let all_pairs: Vec<(usize, &Tensor)> = extracted.iter().map(|(i, g)| (*i, g)).collect();
        let empty_snaps = self.snapshot_aliased_empty(&all_pairs)?;
        self.add_valid_pairs(&all_pairs)?;

        for (pos, (i, g)) in extracted.into_iter().enumerate() {
            let s = &mut self.slots[i];
            if s.valid {
                continue;
            }
            if let Some(snap) = empty_snaps.get(pos).and_then(Option::as_ref) {
                copy_into_private_slot(s, snap)?;
                continue;
            }
            let can_adopt = !g.requires_grad()
                && g.dtype() == DType::F32
                && g.device() == s.param.device()
                && g.shape() == s.param.shape()
                && g.is_contiguous()
                && g.layout().offset() == 0
                && g.with_view(|v| v.storage.len() == g.numel())
                && key_counts.get(&storage_key(&g)).copied().unwrap_or(0) == 1;
            if can_adopt {
                (s.buf, s.valid, s.adopted) = (Some(g), true, true);
            } else {
                copy_into_private_slot(s, &g)?;
            }
        }
        self.passes += 1;
        Ok(())
    }

    fn snapshot_aliased_empty(&self, pairs: &[(usize, &Tensor)]) -> Result<Vec<Option<Tensor>>> {
        if !pairs.iter().any(|&(i, _)| !self.slots[i].valid)
            || !pairs.iter().any(|&(i, _)| self.slots[i].buf.is_some())
        {
            return Ok(Vec::new());
        }
        let written_keys: HashSet<usize> =
            pairs.iter().filter_map(|&(i, _)| self.slots[i].buf.as_ref().map(storage_key)).collect();
        let mut snaps = Vec::new();
        for (pos, &(i, g)) in pairs.iter().enumerate() {
            if !self.slots[i].valid && written_keys.contains(&storage_key(g)) {
                if snaps.is_empty() {
                    snaps.resize(pairs.len(), None);
                }
                snaps[pos] = Some(g.mul_scalar(1.0)?);
            }
        }
        Ok(snaps)
    }

    fn add_valid_pairs(&mut self, pairs: &[(usize, &Tensor)]) -> Result<()> {
        let mut written_keys = HashSet::new();
        let mut valid_count = 0usize;
        for &(i, _) in pairs {
            if self.slots[i].valid {
                written_keys.insert(storage_key(self.slots[i].buf.as_ref().expect("valid")));
                valid_count += 1;
            }
        }
        if valid_count == 0 {
            return Ok(());
        }
        let mut snapshots: Vec<Option<Tensor>> = vec![None; pairs.len()];
        for (pos, &(i, g)) in pairs.iter().enumerate() {
            if self.slots[i].valid && written_keys.contains(&storage_key(g)) {
                snapshots[pos] = Some(g.mul_scalar(1.0)?);
            }
        }
        let grad_at = |pos: usize| -> &Tensor { snapshots[pos].as_ref().unwrap_or(pairs[pos].1) };
        let mut dev_done = vec![false; pairs.len()];

        if pairs.iter().any(|&(i, _)| self.slots[i].valid && !self.slots[i].param.device().is_cpu()) {
            let (mut idxs, mut bufs, mut gs) = (Vec::new(), Vec::new(), Vec::new());
            for (pos, &(i, _)) in pairs.iter().enumerate() {
                let s = &self.slots[i];
                if s.valid && !s.param.device().is_cpu() {
                    idxs.push(pos);
                    bufs.push(s.buf.as_ref().expect("valid"));
                    gs.push(grad_at(pos));
                }
            }
            if !bufs.is_empty()
                && Tensor::optimizer_step_many_(
                    &bufs,
                    &gs,
                    &vec![Vec::new(); bufs.len()],
                    &OptimStep::Axpby { a: 1.0, b: 1.0 },
                )?
            {
                idxs.into_iter().for_each(|pos| dev_done[pos] = true);
            }
        }

        if written_keys.len() == valid_count {
            let cpu_fast_total: usize = pairs
                .iter()
                .enumerate()
                .filter_map(|(pos, &(i, _))| {
                    if dev_done[pos] || !self.slots[i].valid {
                        return None;
                    }
                    let (buf, g) = (self.slots[i].buf.as_ref().expect("valid"), grad_at(pos));
                    is_cpu_fast_pair(buf, g).then_some(buf.numel())
                })
                .sum();
            if cpu_fast_total >= PAR_THRESHOLD {
                let mut fast_items: Vec<(&Tensor, &Tensor)> = Vec::with_capacity(valid_count);
                for (pos, &(i, _)) in pairs.iter().enumerate() {
                    if dev_done[pos] || !self.slots[i].valid {
                        continue;
                    }
                    let (buf, g) = (self.slots[i].buf.as_ref().expect("valid"), grad_at(pos));
                    if is_cpu_fast_pair(buf, g) {
                        fast_items.push((buf, g));
                        dev_done[pos] = true;
                    }
                }
                folo_core::cpu::in_pool(|| {
                    fast_items.par_iter().try_for_each(|&(buf, g)| -> Result<()> {
                        let _g = no_grad();
                        g.with_f32_slice(|gs| buf.update_f32(|bs| axpby_slice(bs, gs, 1.0, 1.0)))??;
                        Ok(())
                    })
                })?;
            }
        }

        for (pos, &(i, _)) in pairs.iter().enumerate() {
            if dev_done[pos] || !self.slots[i].valid {
                continue;
            }
            let (buf, g) = (self.slots[i].buf.as_ref().expect("valid"), grad_at(pos));
            if !buf.device().is_cpu() && buf.optimizer_step_(g, &[], &OptimStep::Axpby { a: 1.0, b: 1.0 })? {
                continue;
            }
            if is_cpu_fast_pair(buf, g) {
                g.with_f32_slice(|gs| buf.update_f32(|bs| axpby_slice(bs, gs, 1.0, 1.0)))??;
            } else {
                buf.add_assign(g)?;
            }
        }
        Ok(())
    }

    /// Move the tracked parameters and the accumulation buffers to `device`, in place.
    pub fn to_device(&mut self, device: Device) -> Result<()> {
        for s in &self.slots {
            s.param.to_device_(device)?;
            if let Some(b) = &s.buf {
                b.to_device_(device)?;
            }
        }
        Ok(())
    }

    /// Backward passes added since the last [`GradAccumulator::zero`].
    pub fn passes(&self) -> usize {
        self.passes
    }

    /// True if at least one parameter has a gradient.
    pub fn has_grads(&self) -> bool {
        self.slots.iter().any(|s| s.valid)
    }

    /// Forget the accumulated gradients (keeping private buffers for reuse and dropping adopted buffers).
    pub fn zero(&mut self) {
        for s in &mut self.slots {
            s.valid = false;
            if s.adopted {
                (s.buf, s.adopted) = (None, false);
            }
        }
        self.passes = 0;
    }

    /// The global L2 norm `sqrt(Σ g²)` over every accumulated gradient (overflow- and underflow-safe).
    pub fn global_norm(&self) -> Result<f64> {
        if self.on_device()
            && let Some(n) = device_global_norm(&self.valid_bufs_vec())?
        {
            return Ok(n);
        }
        let par = !self.on_device() && self.valid_bufs().map(Tensor::numel).sum::<usize>() >= PAR_THRESHOLD;
        self.fold_valid_bufs(par, ScaledSumSq::ZERO, scaled_sum_sq, ScaledSumSq::merge).map(ScaledSumSq::norm)
    }

    /// docs/MODEL.md §8.3: clip every gradient by `max_norm / (n + 1e-6)` when `n > max_norm` (`<= 0` disables).
    pub fn clip_grad_norm(&mut self, max_norm: f64) -> Result<f64> {
        if self.on_device() {
            if max_norm > 0.0 {
                self.clip_grad_norm_device(max_norm, 1.0)?;
            }
            return Ok(f64::NAN);
        }
        let n = self.global_norm()?;
        if max_norm > 0.0 && n.is_finite() && n > max_norm {
            self.scale_cpu_valid_f64(max_norm / (n + 1e-6))?;
        }
        Ok(n)
    }

    /// Adaptive Gradient Clipping (Brock et al. 2021) across every accumulated gradient in place.
    pub fn clip_grad_agc(&mut self, clip_factor: f64, eps: f64, skip_1d: bool) -> Result<super::AgcStats> {
        super::agc::validate_agc_params(clip_factor, eps)?;
        let mut stats = super::AgcStats::default();
        for s in self.slots.iter().filter(|s| s.valid && !(skip_1d && s.param.dims().len() < 2)) {
            stats = stats.merge(super::agc::clip_grad_agc_tensor(
                &s.param,
                s.buf.as_ref().expect("valid"),
                clip_factor,
                eps,
            )?);
        }
        Ok(stats)
    }

    fn scale_cpu_valid_f64(&self, c64: f64) -> Result<()> {
        let _g = no_grad();
        let par = self.valid_bufs().map(Tensor::numel).sum::<usize>() >= PAR_THRESHOLD;
        self.fold_valid_bufs(
            par,
            (),
            |b| {
                if cpu_fast(&[b]) {
                    b.update_f32(|s| scale_slice_f64(s, c64))?;
                } else {
                    let mut vals = b.to_dtype(DType::F32)?.to_vec::<f32>()?;
                    scale_slice_f64(&mut vals, c64);
                    b.copy_from(&Tensor::from_vec(vals, b.shape().clone())?.to_dtype(b.dtype())?)?;
                }
                Ok(())
            },
            |(), ()| (),
        )
    }

    /// Mixed precision (docs/MODEL.md §8.8): unscale accumulated gradients by `inv_scale = 1 / S`, clip to
    /// `max_norm` (`<= 0` disables), and return whether every gradient is finite.
    pub fn unscale_clip(&mut self, inv_scale: f32, max_norm: f64) -> Result<bool> {
        let _g = no_grad();
        if !self.has_grads() {
            return Ok(true);
        }
        if !self.on_device() && self.valid_bufs().all(|b| cpu_fast(&[b])) {
            let par = self.valid_bufs().map(Tensor::numel).sum::<usize>() >= PAR_THRESHOLD;
            let unit = inv_scale == 1.0;
            if max_norm <= 0.0 {
                return self.fold_valid_bufs(
                    par,
                    true,
                    |b| {
                        Ok(if unit {
                            b.with_f32_slice(check_finite_slice)?
                        } else {
                            b.update_f32(|buf| unscale_check_slice(buf, inv_scale))?
                        })
                    },
                    |ok, f| ok & f,
                );
            }
            let (finite, acc_sq) = self.fold_valid_bufs(
                par,
                (true, ScaledSumSq::ZERO),
                |b| {
                    let (ok, sq) = if unit {
                        b.with_f32_slice(check_sum_sq_f64_slice)?
                    } else {
                        b.update_f32(|buf| unscale_check_sum_sq_slice(buf, inv_scale))?
                    };
                    Ok((ok, ScaledSumSq::from_sq_f64(sq)))
                },
                |(ok, acc), (f, q)| (ok & f, acc.merge(q)),
            )?;
            let n = acc_sq.norm();
            if !finite || !n.is_finite() {
                return Ok(false);
            }
            if n > max_norm {
                self.scale_cpu_valid_f64(max_norm / (n + 1e-6))?;
            }
            return Ok(true);
        }
        if self.on_device() && max_norm > 0.0 {
            return Ok(self.clip_grad_norm_device(max_norm, inv_scale)?.item::<f32>()?.is_finite());
        }
        let bufs = self.valid_bufs_vec();
        if !crate::amp::unscale_(&bufs, inv_scale)? {
            return Ok(false);
        }
        self.clip_grad_norm(max_norm)?;
        Ok(true)
    }

    /// Two-phase GPU mixed-precision unscale+clip, phase 1: encodes the norm reduction without a host sync.
    pub fn unscale_clip_device_prepare(
        &mut self,
        inv_scale: f32,
        max_norm: f64,
    ) -> Result<Option<DeviceUnscaleClip<'_>>> {
        if max_norm.is_nan() || max_norm <= 0.0 || !self.all_valid_on_single_device() {
            return Ok(None);
        }
        let plan = self.prepare_clip_device(max_norm, inv_scale)?;
        Ok(Some(DeviceUnscaleClip { acc: self, plan }))
    }

    /// Non-blocking GPU unscale+check when clipping is disabled (`max_norm <= 0.0`).
    pub fn unscale_prepare_device(&mut self, inv_scale: f32) -> Result<Option<Tensor>> {
        if !self.all_valid_on_single_device() {
            return Ok(None);
        }
        crate::amp::unscale_prepare_device_(&self.valid_bufs_vec(), inv_scale)
    }

    fn on_device(&self) -> bool {
        self.slots.iter().any(|s| s.valid && !s.param.device().is_cpu())
    }

    fn all_valid_on_single_device(&self) -> bool {
        let mut dev: Option<Device> = None;
        for b in self.valid_bufs() {
            let d = b.device();
            if d.is_cpu() || dev.is_some_and(|prev| prev != d) {
                return false;
            }
            dev = Some(d);
        }
        dev.is_some()
    }

    fn clip_grad_norm_device(&mut self, max_norm: f64, pre: f32) -> Result<Tensor> {
        let plan = self.prepare_clip_device(max_norm, pre)?;
        self.apply_clip_device(&plan)?;
        Ok(plan.r)
    }

    fn prepare_clip_device(&self, max_norm: f64, pre: f32) -> Result<ClipPlan> {
        let _g = no_grad();
        let ps = device_peak_and_sum(&self.valid_bufs_vec(), true)?.expect("fallback enabled");
        Ok(ClipPlan { r: ps.sum.sqrt()?, root: ps.root, h: ps.h, one: ps.one, max_norm, pre })
    }

    fn apply_clip_device(&mut self, plan: &ClipPlan) -> Result<()> {
        let _g = no_grad();
        let bufs = self.valid_bufs_vec();
        let (r, root, h, one) = (&plan.r, &plan.root, &plan.h, &plan.one);
        let (max, pre_f) = (plan.max_norm as f32, plan.pre as f64);
        let clip = r.mul(root)?.gt(&h.mul_scalar((plan.max_norm / pre_f) as f32)?)?;
        let k = h.mul_scalar(max)?.div(&r.add(&h.mul(h)?.mul_scalar((1e-6 / pre_f) as f32)?)?)?;
        let keep = if plan.pre == 1.0 { one.clone() } else { one.mul_scalar(plan.pre)? };
        let (f1, f2) = (clip.where_cond(h, &keep)?, clip.where_cond(&k, one)?);
        if !Tensor::scale_many_(&bufs, &f1, &f2)? {
            for b in &bufs {
                b.mul_assign(&f1)?;
                b.mul_assign(&f2)?;
            }
        }
        Ok(())
    }
}

struct PeakSum {
    peak: Tensor,
    one: Tensor,
    root: Tensor,
    h: Tensor,
    sum: Tensor,
}

fn device_peak_and_sum(bufs: &[&Tensor], allow_fallback: bool) -> Result<Option<PeakSum>> {
    let cat = |v: Vec<Tensor>| -> Result<Tensor> {
        let refs: Vec<&Tensor> = v.iter().collect();
        Ok(Tensor::cat(&refs, 0)?)
    };
    let peak = match Tensor::norm_partials_many(bufs, NormReduce::AbsMax, None)? {
        Some(p) => p.max_all()?,
        None if allow_fallback => {
            cat(bufs.iter().map(|b| Ok(b.abs()?.max_all()?.reshape([1])?)).collect::<Result<Vec<_>>>()?)?
                .max_all()?
        }
        None => return Ok(None),
    };
    let one = peak.ones_like()?;
    let root = peak.gt_scalar(0.0)?.where_cond(&peak, &one)?.sqrt()?;
    let h = root.recip()?;
    let sum = match Tensor::norm_partials_many(bufs, NormReduce::ScaledSquares, Some(&h))? {
        Some(p) => p.sum_all()?,
        None if allow_fallback => cat(bufs
            .iter()
            .map(|b| Ok(b.mul(&h)?.mul(&h)?.square()?.sum_all()?.reshape([1])?))
            .collect::<Result<Vec<_>>>()?)?
        .sum_all()?,
        None => return Ok(None),
    };
    Ok(Some(PeakSum { peak, one, root, h, sum }))
}

fn copy_into_private_slot(s: &mut Slot, g: &Tensor) -> Result<()> {
    let buf = match &s.buf {
        Some(b) if !s.adopted => b.clone(),
        _ => {
            let b = Tensor::zeros_with(s.param.shape(), DType::F32, s.param.device())?;
            (s.buf, s.adopted) = (Some(b.clone()), false);
            b
        }
    };
    let g_f32;
    let src = if buf.same_storage(g) {
        g_f32 = g.to_dtype(DType::F32)?.mul_scalar(1.0)?;
        &g_f32
    } else {
        g
    };
    if is_cpu_fast_pair(&buf, src) {
        src.with_f32_slice(|gs| buf.update_f32(|bs| bs.copy_from_slice(gs)))??;
    } else {
        buf.copy_from(&src.to_dtype(DType::F32)?)?;
    }
    s.valid = true;
    Ok(())
}

impl GradSource for GradAccumulator {
    fn grad(&self, param: &Tensor) -> Option<&Tensor> {
        let s = &self.slots[*self.index.get(&param.id())?];
        if s.valid { s.buf.as_ref() } else { None }
    }
}

/// The global L2 norm of the gradients of `params` found in `grads`.
pub fn global_grad_norm(params: &[Tensor], grads: &dyn GradSource) -> Result<f64> {
    let gs: Vec<&Tensor> = params.iter().filter_map(|p| grads.grad(p)).collect();
    if gs.is_empty() {
        return Ok(0.0);
    }
    if !gs[0].device().is_cpu()
        && let Some(n) = device_global_norm(&gs)?
    {
        return Ok(n);
    }
    let all_cpu = gs.iter().all(|g| g.device().is_cpu());
    let total: usize = gs.iter().map(|g| g.numel()).sum();
    if all_cpu && total >= PAR_THRESHOLD {
        let partials: Vec<ScaledSumSq> =
            folo_core::cpu::in_pool(|| gs.par_iter().map(|g| scaled_sum_sq(g)).collect::<Result<Vec<_>>>())?;
        return Ok(partials.into_iter().fold(ScaledSumSq::ZERO, ScaledSumSq::merge).norm());
    }
    gs.iter().try_fold(ScaledSumSq::ZERO, |acc, &g| Ok(acc.merge(scaled_sum_sq(g)?))).map(ScaledSumSq::norm)
}

fn device_global_norm(bufs: &[&Tensor]) -> Result<Option<f64>> {
    let non_empty: Vec<&Tensor> = bufs.iter().copied().filter(|b| b.numel() > 0).collect();
    let Some(first) = non_empty.first() else {
        return Ok(Some(0.0));
    };
    let dev = first.device();
    if dev.is_cpu() || !non_empty.iter().all(|b| b.device() == dev && b.dtype() == DType::F32) {
        return Ok(None);
    }
    let mut seen = HashSet::with_capacity(non_empty.len());
    if !non_empty.iter().all(|b| seen.insert(storage_key(b))) {
        return Ok(None);
    }
    let _g = no_grad();
    let Some(ps) = device_peak_and_sum(&non_empty, false)? else {
        return Ok(None);
    };
    let pair = Tensor::cat(&[&ps.peak.reshape([1])?, &ps.sum.reshape([1])?], 0)?.to_vec::<f32>()?;
    let (p, s) = (pair[0], pair[1]);
    if p.is_nan() {
        return Ok(Some(f64::NAN));
    }
    if p.is_infinite() {
        return Ok(Some(f64::INFINITY));
    }
    if p < f32::MIN_POSITIVE || !s.is_finite() {
        return Ok(None);
    }
    Ok(Some((p as f64) * (s as f64).sqrt()))
}

fn scaled_sum_sq(g: &Tensor) -> Result<ScaledSumSq> {
    let sq = if g.device().is_cpu() && g.dtype() == DType::F32 {
        g.with_f32_slice(sum_sq_f64_slice)?
    } else {
        sum_sq_f64_slice(&g.to_dtype(DType::F32)?.to_vec::<f32>()?)
    };
    Ok(ScaledSumSq::from_sq_f64(sq))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_grad_norm_does_not_zero_finite_grads_when_norm_is_infinite() {
        let p_fin = Tensor::from_vec(vec![1.0f32, 2.0], [2]).unwrap().requires_grad_();
        let p_inf = Tensor::from_vec(vec![3.0f32, 4.0], [2]).unwrap().requires_grad_();
        let mut acc = GradAccumulator::new(&[p_fin.clone(), p_inf.clone()]);
        let g_fin = Tensor::from_vec(vec![3.0f32, -4.0], [2]).unwrap();
        let g_inf = Tensor::from_vec(vec![f32::INFINITY, 1.0], [2]).unwrap();
        let loss = p_fin
            .mul(&g_fin)
            .unwrap()
            .sum_all()
            .unwrap()
            .add(&p_inf.mul(&g_inf).unwrap().sum_all().unwrap())
            .unwrap();
        acc.add(&loss.backward().unwrap()).unwrap();

        let n = acc.clip_grad_norm(1.0).unwrap();
        assert!(n.is_infinite() && n.is_sign_positive(), "expected +Inf norm, got {n}");
        assert_eq!(acc.grad(&p_fin).unwrap().to_vec::<f32>().unwrap(), vec![3.0, -4.0]);
        let inf_vals = acc.grad(&p_inf).unwrap().to_vec::<f32>().unwrap();
        assert!(inf_vals[0].is_infinite() && inf_vals[0].is_sign_positive() && inf_vals[1] == 1.0);
    }
}
