//! Multi-head scaled dot-product attention on CPU `F32`, forward and backward (`Tensor::flash_attn`,
//! `Tensor::flash_attn_with` and `Tensor::fused_qkv_flash_attn`).
//!
//! The forward pass gives each of up to eight queries one SIMD lane ([`tile`], with AVX2+FMA kernels in
//! `avx2.rs`). Inference and training share it, so recording a graph does not change a bit of the output;
//! training also keeps each query's log sum of exponentials. The gradient ([`backward`](mod@backward)) works on
//! blocks of queries and keys through the packed GEMM micro-kernels.
//!
//! Every output element is reduced in an order fixed by the shapes, so results do not depend on the thread
//! count, on the other queries of a tile (a KV-cache decode step equals the same row of a full causal pass), or
//! on the platform's `exp`. Anything computed for a key behind a causal mask is discarded before it
//! reaches a sum, so a NaN or infinity in the future cannot leak.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod backward;
#[cfg(test)]
mod backward_tests;
#[cfg(test)]
mod tests;
mod tile;

pub(crate) use backward::backward;

use super::alloc_uninit;
use super::elementwise::{SendPtr, ln_scalar};
use super::snapshot::run_reading;
use crate::backend::FlashAttnParams;
use crate::{Error, Result, Tensor};
use tile::{QUERIES, Tile, run_tile, tile_scratch};

const OP: &str = "flash_attn";
/// Smallest `heads * queries * keys * width` worth handing to the thread pool, about 15 µs of serial work.
const PAR_WORK_MIN: usize = 1 << 17;

/// Whether the AVX2+FMA kernels can run here.
fn has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    return super::has_avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

fn too_large() -> Error {
    Error::invalid_arg(OP, "the inputs are too large for the address space")
}

/// A computed scratch length, or an error if it overflowed or cannot be allocated.
fn scratch_len(floats: Option<usize>) -> Result<usize> {
    floats.filter(|&n| n <= isize::MAX as usize / size_of::<f32>()).ok_or_else(too_large)
}

/// Validated shape of one call. `heads` counts `batch * heads` planes.
#[derive(Clone, Copy)]
struct Geometry {
    heads: usize,
    heads_per_batch: usize,
    n_q: usize,
    n_kv: usize,
    d: usize,
    /// `past_len` if the causal mask hides at least one key from some query.
    past: Option<usize>,
    scale: f32,
    bnhd: bool,
}

impl Geometry {
    /// The caller has checked that `[B, H, N_q, D]` `q` and `[B, H, N_kv, D]` `k` and `v` agree.
    fn new(q: &Tensor, k: &Tensor, p: &FlashAttnParams) -> Result<Self> {
        let ((b, h, n_q, d), n_kv) = (q.dims4()?, k.dims4()?.2);
        // Offsets and lengths stay below these products. The backward pass needs room for twice the keys.
        let fits = |dims: [usize; 5]| dims.into_iter().try_fold(1, usize::checked_mul).is_some();
        if !fits([2, b, h, n_q, d]) || !fits([2, b, h, n_kv, d]) {
            return Err(too_large());
        }
        Ok(Self {
            heads: b * h,
            heads_per_batch: h,
            n_q,
            n_kv,
            d,
            past: (p.causal && p.past_len < n_kv).then_some(p.past_len),
            scale: p.scale,
            bnhd: p.out_bnhd,
        })
    }

    /// Keys `0..visible(qi)` are visible to query `qi`.
    fn visible(&self, qi: usize) -> usize {
        self.past.map_or(self.n_kv, |past| self.n_kv.min(past + qi + 1))
    }

    /// Offset of the output row of query `qi` in head plane `head`.
    fn out_offset(&self, head: usize, qi: usize) -> usize {
        let (bi, hi) = (head / self.heads_per_batch, head % self.heads_per_batch);
        if self.bnhd {
            ((bi * self.n_q + qi) * self.heads_per_batch + hi) * self.d
        } else {
            (head * self.n_q + qi) * self.d
        }
    }

    /// Distance between the output rows of consecutive queries of one head.
    fn out_stride(&self) -> usize {
        if self.bnhd { self.heads_per_batch * self.d } else { self.d }
    }

    fn parallel(&self, tasks: usize) -> bool {
        let keys = self.visible(self.n_q.saturating_sub(1));
        let work = (self.heads * self.n_q).saturating_mul(keys).saturating_mul(self.d);
        cfg!(not(target_arch = "wasm32"))
            && tasks > 1
            && work >= PAR_WORK_MIN
            && rayon::current_num_threads() > 1
    }
}

/// `softmax(Q K^T * scale) V` of three validated CPU `F32` tensors, and with `p.save_lse` the `[B, H, N_q]` log
/// sums that [`backward`](backward::backward) needs.
pub(crate) fn forward(inputs: [&Tensor; 3], p: FlashAttnParams) -> Result<(Tensor, Option<Tensor>)> {
    forward_impl(inputs, p, has_simd())
}

fn forward_impl([q, k, v]: [&Tensor; 3], p: FlashAttnParams, simd: bool) -> Result<(Tensor, Option<Tensor>)> {
    let (g, (b, h, n_q, d)) = (Geometry::new(q, k, &p)?, q.dims4()?);
    let (n_kv, stride, empty) = (g.n_kv, g.out_stride(), q.numel() == 0 || k.numel() == 0);
    let scratch = if empty { 0 } else { scratch_len(tile_scratch(g.visible(n_q - 1), d))? };
    let mut y = alloc_uninit(q.numel());
    let mut lse = alloc_uninit(if p.save_lse { g.heads * n_q } else { 0 });
    if empty {
        y.fill(0.0);
        // Without features every score is zero, so the sum counts the visible keys.
        lse.iter_mut().enumerate().for_each(|(i, lse)| *lse = ln_scalar(g.visible(i % n_q) as f32));
    } else {
        let blocks = n_q.div_ceil(QUERIES);
        let tasks = g.heads * blocks;
        let parallel = g.parallel(tasks);
        // Tiles are independent, so how many run together only affects the locking overhead.
        let grain = tasks.div_ceil(4 * rayon::current_num_threads());
        let (y_out, lse_out) = (SendPtr(y.as_mut_ptr()), SendPtr(lse.as_mut_ptr()));
        run_reading([q, k, v], OP, (tasks, grain, parallel), scratch, |[q, k, v], buf, t| {
            let (head, q0) = (t / blocks, t % blocks * QUERIES);
            let (m, row) = (QUERIES.min(n_q - q0), head * n_q + q0);
            let (common, limit) = (g.visible(q0), g.visible(q0 + m - 1));
            let (kv, keys) = (head * n_kv * d, limit * d);
            let tile = Tile {
                q: &q[row * d..(row + m) * d],
                k: &k[kv..kv + keys],
                v: &v[kv..kv + keys],
                m,
                d,
                common,
                limit,
                scale: g.scale,
            };
            // SAFETY: each tile owns its `m` output rows, spaced by `stride`, and its `m` log sums. Both buffers
            // cover every query of every head and outlive the tasks. `simd` implies AVX2+FMA.
            unsafe {
                let lse = p.save_lse.then(|| std::slice::from_raw_parts_mut(lse_out.ptr().add(row), m));
                run_tile(&tile, y_out.ptr().add(g.out_offset(head, q0)), stride, lse, buf, simd);
            }
        })?;
    }
    let y = Tensor::from_vec(y, if g.bnhd { [b, n_q, h, d] } else { [b, h, n_q, d] })?;
    Ok((y, p.save_lse.then(|| Tensor::from_vec(lse, [b, h, n_q])).transpose()?))
}
