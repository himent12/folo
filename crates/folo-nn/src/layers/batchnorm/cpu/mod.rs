//! Fused CPU training kernel for [`super::BatchNorm2d`] (identity, SiLU, and ReLU activations).
//!
//! `mod.rs` schedules the work by channel; `kernels.rs` holds the per-plane loops and `avx2.rs` their vector forms.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod kernels;
#[cfg(test)]
mod tests;

use std::marker::PhantomData;

use folo_core::Tensor;
use rayon::prelude::*;

use crate::Result;
#[cfg(test)]
pub(super) use kernels::FORCE_FALLBACK;
pub(super) use kernels::{ACT_NONE, ACT_RELU, ACT_SILU};
use kernels::{ChParams, Moments, backward_dx, backward_sums, normalize, plane_stats};

/// Fewer values than this run on the calling thread: waking the pool costs more than the work.
const PAR_MIN: usize = 1 << 14;
/// A channel of at least this many values also runs its images in parallel when there are few channels per thread.
const PAR_CHANNEL_MIN: usize = 1 << 15;

/// How an `[nb, c, hw]` tensor is split. Channels are the tasks: both passes over a channel then find its planes in
/// cache. Only the schedule depends on the thread count, never a result.
#[derive(Clone, Copy)]
struct Plan {
    nb: usize,
    c: usize,
    hw: usize,
    /// `nb · c · hw`.
    len: usize,
    par: bool,
    par_images: bool,
}

impl Plan {
    /// `None` if a product of the dimensions overflows `usize`: a wrapped length could match a short buffer, and
    /// [`Self::range`] would then point outside it or at another plane. A view with repeated elements can have such
    /// dimensions on a 32-bit target.
    fn new([nb, c, h, w]: [usize; 4]) -> Option<Self> {
        let hw = h.checked_mul(w)?;
        // Checked on its own because `hw` may be 0.
        nb.checked_mul(c)?;
        let len = nb.checked_mul(hw)?.checked_mul(c)?;
        Some(Self { nb, c, hw, len, par: false, par_images: false }.scheduled())
    }

    /// The same planes, split for the current thread pool.
    fn scheduled(self) -> Self {
        let (per_channel, threads) = (self.nb * self.hw, rayon::current_num_threads());
        let par = threads > 1 && self.len >= PAR_MIN;
        let par_images = par && self.nb > 1 && per_channel >= PAR_CHANNEL_MIN && self.c < 8 * threads;
        Self { par, par_images, ..self }
    }

    /// `f(channel)` for every channel, in order.
    fn channels<R: Send>(&self, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
        if self.par { (0..self.c).into_par_iter().map(f).collect() } else { (0..self.c).map(f).collect() }
    }

    /// `f(image)` for every image of one channel, folded in image order.
    fn images<R: Send, A>(
        &self,
        f: impl Fn(usize) -> R + Sync + Send,
        init: A,
        fold: impl Fn(A, R) -> A,
    ) -> A {
        if self.par_images {
            let parts: Vec<R> = (0..self.nb).into_par_iter().map(f).collect();
            parts.into_iter().fold(init, fold)
        } else {
            (0..self.nb).map(f).fold(init, fold)
        }
    }

    /// Where plane `(b, ch)` lies. Nothing wraps for `b < nb` and `ch < c`, since [`Self::new`] checked the products.
    fn range(&self, b: usize, ch: usize) -> std::ops::Range<usize> {
        let base = (b * self.c + ch) * self.hw;
        base..base + self.hw
    }
}

/// A buffer of `nb · c` planes that tasks write one plane at a time.
struct Planes<'a> {
    ptr: *mut f32,
    plan: Plan,
    _buf: PhantomData<&'a mut [f32]>,
}

// SAFETY: threads only reach the buffer through `Planes::plane`, whose callers never share a plane.
unsafe impl Sync for Planes<'_> {}

impl<'a> Planes<'a> {
    fn new(buf: &'a mut [f32], plan: Plan) -> Self {
        assert_eq!(buf.len(), plan.len);
        Self { ptr: buf.as_mut_ptr(), plan, _buf: PhantomData }
    }

    /// Plane `(b, ch)`.
    ///
    /// # Safety
    /// No other reference to the same plane is alive.
    #[allow(clippy::mut_from_ref)]
    unsafe fn plane(&self, b: usize, ch: usize) -> &mut [f32] {
        assert!(b < self.plan.nb && ch < self.plan.c);
        // SAFETY: `new` checked that the buffer holds every plane; the caller has this one to itself.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(self.plan.range(b, ch).start), self.plan.hw) }
    }
}

fn channel_params(sum: f64, m2: f64, n: f64, eps: f64, g: f32, b: f32) -> (ChParams, f32) {
    let v = m2 / n;
    let i = (1.0 / (v + eps).sqrt()) as f32;
    let p = ChParams { m: (sum / n) as f32, i, s: i * g, b, k: g * i / n as f32 };
    (p, v as f32)
}

/// Train-mode BatchNorm + activation `ACT` on CPU: `f64` statistics, fused activation forward, and hand-written
/// backward. Returns `(y, mean, biased_var)`.
pub(super) fn train_cpu_raw<const ACT: u8>(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f64,
) -> Result<(Tensor, Vec<f32>, Vec<f32>)> {
    let (nb, c, h, w) = x.dims4()?;
    let Some(plan) = Plan::new([nb, c, h, w]) else {
        return Err(crate::Error::Invalid(format!(
            "batch_norm: [{nb}, {c}, {h}, {w}] has too many elements"
        )));
    };
    let n = (nb * plan.hw) as f64;
    let (g, bv) = (gamma.to_vec::<f32>()?, beta.to_vec::<f32>()?);

    let (y, channels) = x.with_f32_slice(|xs| {
        let mut y = folo_core::cpu::take_buffer(xs.len());
        let out = Planes::new(&mut y, plan);
        let channels = plan.channels(|ch| {
            let (sum, mom) = plan.images(
                |b| plane_stats(&xs[plan.range(b, ch)]),
                (0.0, Moments::default()),
                |(s, m), (ps, pm)| (s + ps, Moments::merge(m, pm)),
            );
            let (p, v) = channel_params(sum, mom.m2, n, eps, g[ch], bv[ch]);
            // SAFETY: only this call of the closure touches plane `(b, ch)`.
            let write = |b| normalize::<ACT>(unsafe { out.plane(b, ch) }, &xs[plan.range(b, ch)], p);
            plan.images(write, (), |_, _| ());
            (p, v)
        });
        (y, channels)
    })?;
    let (params, var): (Vec<ChParams>, Vec<f32>) = channels.into_iter().unzip();

    let mean: Vec<f32> = params.iter().map(|p| p.m).collect();
    let y = Tensor::from_vec(y, x.shape().clone())?;
    if !(folo_core::is_grad_enabled() && (x.requires_grad() || gamma.requires_grad() || beta.requires_grad()))
    {
        return Ok((y, mean, var));
    }
    let (xd, shape) = (x.detach(), x.shape().clone());
    let name = match ACT {
        ACT_SILU => "batch_norm2d_silu",
        ACT_RELU => "batch_norm2d_relu",
        _ => "batch_norm2d",
    };
    // γ and β are already copied into `params`, and the output is not read.
    let y = Tensor::custom_op_only_saved(name, &[x, gamma, beta], &[x], y, move |gy| {
        let gy = gy.contiguous()?;
        let plan = plan.scheduled();
        let (dx, dg, db) = gy.with_f32_slice(|gs| {
            xd.with_f32_slice(|xs| {
                let mut dx = folo_core::cpu::take_buffer(xs.len());
                let out = Planes::new(&mut dx, plan);
                let sums = plan.channels(|ch| {
                    let p = params[ch];
                    let first = |b| {
                        let r = plan.range(b, ch);
                        // SAFETY: only this call of the closure touches plane `(b, ch)` during the first pass.
                        backward_sums::<ACT>(unsafe { out.plane(b, ch) }, &gs[r.clone()], &xs[r], p)
                    };
                    let (sg, sgx) = plan.images(first, (0.0, 0.0), |a, v| (a.0 + v.0, a.1 + v.1));
                    let (sg, sgx) = (sg as f32, sgx as f32);
                    let second = |b| {
                        let r = plan.range(b, ch);
                        // SAFETY: as in the first pass, which is over.
                        let o = unsafe { out.plane(b, ch) };
                        backward_dx::<ACT>(o, &gs[r.clone()], &xs[r], p, n as f32, (sg, sgx));
                    };
                    plan.images(second, (), |_, _| ());
                    (sg, sgx)
                });
                let (db, dg): (Vec<f32>, Vec<f32>) = sums.into_iter().unzip();
                (dx, dg, db)
            })
        })??;
        Ok(vec![
            Some(Tensor::from_vec(dx, shape.clone())?),
            Some(Tensor::from_vec(dg, [c])?),
            Some(Tensor::from_vec(db, [c])?),
        ])
    })?;
    Ok((y, mean, var))
}

#[cfg(test)]
pub(super) fn train_cpu<const ACT: u8>(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let c = x.dims4()?.1;
    let (y, mean, var) = train_cpu_raw::<ACT>(x, gamma, beta, eps)?;
    Ok((y, Tensor::from_vec(mean, [c])?, Tensor::from_vec(var, [c])?))
}
