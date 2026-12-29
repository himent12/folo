//! CPU inference for multi-head scaled dot-product attention (`Tensor::flash_attn` /
//! `Tensor::flash_attn_with` / `Tensor::fused_qkv_flash_attn`).
//!
//! Carries up to eight queries down a key column together (with a dedicated eight-key-at-a-time
//! single-query path for `N_q = 1` KV-cache decode and `N_q % 8 = 1` tails). Every reduction visits
//! features and keys in increasing index order without FMA contraction, keeping results bitwise
//! identical to the scalar reference across all shapes, causal masks, layouts, and Rayon worker
//! counts.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(test)]
mod tests;

use super::elementwise::SendPtr;
use super::{alloc_uninit, f32s, recycle, snapshots_f32};
use crate::backend::FlashAttnParams;
use crate::ops::with_views_of;
use crate::{Result, Tensor};
use rayon::prelude::*;

pub(super) const QUERIES: usize = 8;
const KEYS_SCALAR: usize = 4;
pub(super) const COLS: usize = 8;
/// Cap per-worker score scratch at `32 * MAX_KEYS` bytes (512 KiB).
pub(super) const MAX_KEYS: usize = 16_384;
/// Cap head width to match the GPU FlashAttention limit (`MAX_DEPTH * 8 * 8 = 64 KiB` max scratch).
pub(super) const MAX_DEPTH: usize = 1024;
/// Minimum `B * H * N_q * max_k * D` proxy before fanning out across Rayon workers.
const PAR_WORK_MIN: usize = 32_768;

/// Choose an L1-resident key tile length (`<= 16 KiB` of `V` + `<= 4 KiB` of `scores`) for `P @ V`.
#[inline(always)]
pub(super) fn pv_kv_tile(d: usize) -> usize {
    (4096 / d.max(1)).clamp(16, 128)
}

/// The caller has already validated the three CPU F32 tensors.
pub(crate) fn forward(inputs: [&Tensor; 3], p: FlashAttnParams) -> Result<Option<Tensor>> {
    #[cfg(target_arch = "x86_64")]
    let allow_avx2 = super::has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let allow_avx2 = false;
    forward_impl(inputs, p, allow_avx2)
}

pub(super) fn forward_impl(
    [q, k, v]: [&Tensor; 3],
    p: FlashAttnParams,
    allow_avx2: bool,
) -> Result<Option<Tensor>> {
    let (b, h, n_q, d) = q.dims4()?;
    let (bk, hk, n_kv, dk) = k.dims4()?;
    if p.save_lse
        || crate::is_grad_enabled()
        || b == 0
        || h == 0
        || n_q == 0
        || n_kv == 0
        || d == 0
        || (bk, hk, dk) != (b, h, d)
        || v.dims() != [b, h, n_kv, d]
        || n_kv > MAX_KEYS
        || d > MAX_DEPTH
    {
        return Ok(None);
    }
    let causal = p.causal && p.past_len < n_kv;
    let max_k_all = if causal {
        let Some(end) = p.past_len.checked_add(n_q) else { return Ok(None) };
        n_kv.min(end)
    } else {
        n_kv
    };

    let shape = if p.out_bnhd { [b, n_q, h, d] } else { [b, h, n_q, d] };
    let out_stride = if p.out_bnhd { h * d } else { d };
    let q_blocks = n_q.div_ceil(QUERIES);
    let total_tiles = b * h * q_blocks;
    let work = (b * h * n_q).saturating_mul(max_k_all).saturating_mul(d);
    let can_par = total_tiles > 1 && work >= PAR_WORK_MIN && rayon::current_num_threads() > 1;
    // For tiny query counts (e.g. KV-cache decode), each K/V float is read once, so
    // snapshotting K and V costs more memory traffic than computing directly in place.
    let zero_copy_serial = !can_par || n_q <= 4;

    let run_tile_slices =
        |t: usize, qs: &[f32], ks: &[f32], vs: &[f32], y_ptr: SendPtr<f32>, scratch: &mut WorkerScratch| {
            let bh = t / q_blocks;
            let qb = t % q_blocks;
            let (bi, hi) = (bh / h, bh % h);
            let q_start = qb * QUERIES;
            let m = QUERIES.min(n_q - q_start);
            let q_off = (bh * n_q + q_start) * d;
            let kv_off = bh * n_kv * d;
            let out_off = if p.out_bnhd { ((bi * n_q + q_start) * h + hi) * d } else { q_off };
            let (k_common, k_limit, causal_base) = if causal {
                let base = p.past_len + q_start;
                (n_kv.min(base + 1), n_kv.min(base + m), base)
            } else {
                (n_kv, n_kv, 0)
            };
            let tile = Tile {
                q: &qs[q_off..q_off + m * d],
                k: &ks[kv_off..kv_off + k_limit * d],
                v: &vs[kv_off..kv_off + k_limit * d],
                // SAFETY: each tile `(bi, hi, qb)` owns a disjoint set of `m` output rows of length `d`
                // spaced by `out_stride` (`d` for BHND, `h * d` for BNHD).
                out_ptr: unsafe { y_ptr.ptr().add(out_off) },
                out_stride,
                m,
                d,
                k_common,
                k_limit,
                causal_base,
                scale: p.scale,
            };
            #[cfg(target_arch = "x86_64")]
            if allow_avx2 {
                // SAFETY: caller verified AVX2 support; all slice bounds match `tile`.
                unsafe { avx2::run_tile_avx2(tile, scratch) };
                return;
            }
            let _ = allow_avx2;
            run_tile_scalar(tile, scratch);
        };

    if zero_copy_serial && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() {
        // Pre-allocate output and scratch before taking read locks (a poisoned pool fill can use Rayon).
        // The compute loop below runs strictly serially so no Rayon work stealing happens under locks.
        let mut y = alloc_uninit(q.numel());
        let mut scratch = WorkerScratch::new(max_k_all, d);
        let y_ptr = SendPtr(y.as_mut_ptr());
        let ran = with_views_of([q, k, v], |views| -> Result<bool> {
            let (Some(qr), Some(kr), Some(vr)) = (
                views[0].layout.contiguous_range(),
                views[1].layout.contiguous_range(),
                views[2].layout.contiguous_range(),
            ) else {
                return Ok(false);
            };
            let (qs, ks, vs) = (
                &f32s(&views[0], "flash_attn")?[qr],
                &f32s(&views[1], "flash_attn")?[kr],
                &f32s(&views[2], "flash_attn")?[vr],
            );
            for t in 0..total_tiles {
                run_tile_slices(t, qs, ks, vs, y_ptr, &mut scratch);
            }
            Ok(true)
        })?;
        drop(scratch);
        if ran {
            return Tensor::from_vec(y, shape).map(Some);
        }
        recycle(y);
    }

    let [q, k, v] = snapshots_f32([q, k, v], "flash_attn")?;
    let mut y = alloc_uninit(q.len());
    let y_ptr = SendPtr(y.as_mut_ptr());
    if can_par {
        (0..total_tiles).into_par_iter().with_min_len(1).for_each_init(
            || WorkerScratch::new(max_k_all, d),
            |scratch, t| run_tile_slices(t, &q, &k, &v, y_ptr, scratch),
        );
    } else {
        let mut scratch = WorkerScratch::new(max_k_all, d);
        for t in 0..total_tiles {
            run_tile_slices(t, &q, &k, &v, y_ptr, &mut scratch);
        }
    }
    Tensor::from_vec(y, shape).map(Some)
}

/// Per-worker pooled scratch (`scores`, `packed` transposed queries, and `y_acc` output rows),
/// backed by `folo-core`'s buffer cache so warm calls perform zero heap allocations or zero-fills.
pub(super) struct WorkerScratch {
    buf: Vec<f32>,
    scores_len: usize,
    packed_len: usize,
}

impl WorkerScratch {
    fn new(max_k: usize, d: usize) -> Self {
        let scores_len = max_k * QUERIES;
        let packed_len = d * QUERIES;
        let y_len = d * QUERIES;
        Self { buf: alloc_uninit(scores_len + packed_len + y_len), scores_len, packed_len }
    }

    #[inline(always)]
    pub(super) fn split_mut(&mut self) -> (&mut [f32], &mut [f32], &mut [f32]) {
        let (scores, rest) = self.buf.split_at_mut(self.scores_len);
        let (packed, y_acc) = rest.split_at_mut(self.packed_len);
        (scores, packed, y_acc)
    }
}

impl Drop for WorkerScratch {
    fn drop(&mut self) {
        recycle(std::mem::take(&mut self.buf));
    }
}

#[derive(Clone, Copy)]
pub(super) struct Tile<'a> {
    pub(super) q: &'a [f32],
    pub(super) k: &'a [f32],
    pub(super) v: &'a [f32],
    pub(super) out_ptr: *mut f32,
    pub(super) out_stride: usize,
    pub(super) m: usize,
    pub(super) d: usize,
    pub(super) k_common: usize,
    pub(super) k_limit: usize,
    pub(super) causal_base: usize,
    pub(super) scale: f32,
}

#[inline(always)]
pub(super) fn update_peak_scalar(peak: &mut f32, z: f32) {
    if z > *peak || z.is_nan() {
        *peak = z;
    }
}

/// Write `m` rows of length `d` from `y` into `tile.out_ptr` strided by `tile.out_stride`.
#[inline(always)]
pub(super) unsafe fn write_tile_out(y: &[f32], out_ptr: *mut f32, out_stride: usize, m: usize, d: usize) {
    for r in 0..m {
        // SAFETY: caller guarantees each row `r * out_stride .. r * out_stride + d` is disjointly owned.
        unsafe {
            std::ptr::copy_nonoverlapping(y.as_ptr().add(r * d), out_ptr.add(r * out_stride), d);
        }
    }
}

/// Pack `m` query rows (`[m, d]`) into `packed[..d * QUERIES]` (`[d, QUERIES]`), zeroing unused lanes `m..QUERIES`.
#[inline(always)]
pub(super) fn pack_queries(q: &[f32], m: usize, d: usize, packed: &mut [f32]) {
    let packed_rows = packed[..d * QUERIES].as_chunks_mut::<QUERIES>().0;
    if m < QUERIES {
        for p in packed_rows.iter_mut() {
            *p = [0.0; QUERIES];
        }
    }
    for (r, row) in q.chunks_exact(d).take(m).enumerate() {
        for (p, &z) in packed_rows.iter_mut().zip(row) {
            p[r] = z;
        }
    }
}

/// Exact max-shifted softmax over `scores[0..k_limit]`, returning per-lane `inv = 1 / sum` (`0` if `sum == 0`).
#[inline(always)]
pub(super) fn softmax_tile_scores(
    scores: &mut [[f32; QUERIES]],
    peak: [f32; QUERIES],
    m: usize,
    k_common: usize,
    k_limit: usize,
    causal_base: usize,
) -> [f32; QUERIES] {
    let mut sum = [0f32; QUERIES];
    if m == QUERIES {
        for s in &mut scores[..k_common] {
            for j in 0..QUERIES {
                let e = (s[j] - peak[j]).exp();
                s[j] = e;
                sum[j] += e;
            }
        }
    } else {
        for s in &mut scores[..k_common] {
            for j in 0..m {
                let e = (s[j] - peak[j]).exp();
                s[j] = e;
                sum[j] += e;
            }
        }
    }
    for (kj, s) in scores[k_common..k_limit].iter_mut().enumerate() {
        let r_start = (k_common + kj) - causal_base;
        for j in r_start..m {
            let e = (s[j] - peak[j]).exp();
            s[j] = e;
            sum[j] += e;
        }
    }
    let mut inv = [0f32; QUERIES];
    for j in 0..m {
        inv[j] = if sum[j] == 0.0 { 0.0 } else { 1.0 / sum[j] };
    }
    inv
}

fn run_single_query_scalar(tile: Tile<'_>, scores: &mut [f32], y: &mut [f32]) {
    let Tile { q, k, v, out_ptr, out_stride, d, k_limit, scale, .. } = tile;
    let mut peak = f32::NEG_INFINITY;
    for (dst, k_row) in scores[..k_limit].iter_mut().zip(k.chunks_exact(d)) {
        let mut acc = -0.0f32;
        for (&qv, &kv) in q.iter().zip(k_row) {
            acc += qv * kv;
        }
        let z = acc * scale;
        *dst = z;
        update_peak_scalar(&mut peak, z);
    }
    let mut sum = 0.0f32;
    for s in &mut scores[..k_limit] {
        let e = (*s - peak).exp();
        *s = e;
        sum += e;
    }
    let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    let y_row = &mut y[..d];
    y_row.fill(0.0);
    for (&s, v_row) in scores[..k_limit].iter().zip(v.chunks_exact(d)) {
        let w = s * inv;
        for (dst, &vv) in y_row.iter_mut().zip(v_row) {
            *dst += w * vv;
        }
    }
    // SAFETY: `tile.out_ptr` owns this single output row of length `d`.
    unsafe { write_tile_out(y_row, out_ptr, out_stride, 1, d) };
}

fn run_tile_scalar(tile: Tile<'_>, scratch: &mut WorkerScratch) {
    let (scores_flat, packed_flat, y) = scratch.split_mut();
    if tile.m == 1 {
        run_single_query_scalar(tile, scores_flat, y);
        return;
    }
    let Tile { q, k, v, out_ptr, out_stride, m, d, k_common, k_limit, causal_base, scale } = tile;
    pack_queries(q, m, d, packed_flat);
    let packed = packed_flat[..d * QUERIES].as_chunks::<QUERIES>().0;
    let scores = scores_flat[..k_limit * QUERIES].as_chunks_mut::<QUERIES>().0;

    let mut peak = [f32::NEG_INFINITY; QUERIES];
    let mut kj = 0usize;
    while kj + KEYS_SCALAR <= k_common {
        let mut acc = [[-0f32; QUERIES]; KEYS_SCALAR];
        let keys = &k[kj * d..(kj + KEYS_SCALAR) * d];
        for (i, col) in packed.iter().enumerate() {
            for (r, row) in acc.iter_mut().enumerate() {
                let x = keys[r * d + i];
                for (dst, &qv) in row.iter_mut().zip(col) {
                    *dst += qv * x;
                }
            }
        }
        for (r, row) in acc.into_iter().enumerate() {
            let dst = &mut scores[kj + r];
            for j in 0..m {
                let z = row[j] * scale;
                dst[j] = z;
                update_peak_scalar(&mut peak[j], z);
            }
        }
        kj += KEYS_SCALAR;
    }
    while kj < k_common {
        let mut acc = [-0f32; QUERIES];
        let k_row = &k[kj * d..(kj + 1) * d];
        for (col, &x) in packed.iter().zip(k_row) {
            for (dst, &qv) in acc.iter_mut().zip(col) {
                *dst += qv * x;
            }
        }
        let dst = &mut scores[kj];
        for j in 0..m {
            let z = acc[j] * scale;
            dst[j] = z;
            update_peak_scalar(&mut peak[j], z);
        }
        kj += 1;
    }
    for kj in k_common..k_limit {
        let r_start = kj - causal_base;
        let mut acc = [-0f32; QUERIES];
        let k_row = &k[kj * d..(kj + 1) * d];
        for (col, &x) in packed.iter().zip(k_row) {
            for j in r_start..m {
                acc[j] += col[j] * x;
            }
        }
        let dst = &mut scores[kj];
        for j in r_start..m {
            let z = acc[j] * scale;
            dst[j] = z;
            update_peak_scalar(&mut peak[j], z);
        }
    }

    let inv = softmax_tile_scores(scores, peak, m, k_common, k_limit, causal_base);
    let y_active = &mut y[..m * d];
    y_active.fill(0.0);

    let pv_tile = pv_kv_tile(d);
    let mut kb = 0usize;
    while kb < k_common {
        let kb_end = (kb + pv_tile).min(k_common);
        for s in &mut scores[kb..kb_end] {
            for j in 0..m {
                s[j] *= inv[j];
            }
        }
        for (s, values) in scores[kb..kb_end].iter().zip(v[kb * d..kb_end * d].chunks_exact(d)) {
            for r in 0..m {
                let w = s[r];
                let yr = &mut y_active[r * d..(r + 1) * d];
                for (dst, &z) in yr.iter_mut().zip(values) {
                    *dst += w * z;
                }
            }
        }
        kb = kb_end;
    }
    for kj in k_common..k_limit {
        let r_start = kj - causal_base;
        let values = &v[kj * d..(kj + 1) * d];
        for r in r_start..m {
            let w = scores[kj][r] * inv[r];
            let yr = &mut y_active[r * d..(r + 1) * d];
            for (dst, &z) in yr.iter_mut().zip(values) {
                *dst += w * z;
            }
        }
    }
    // SAFETY: `tile.out_ptr` owns `m` output rows of length `d` spaced by `out_stride`.
    unsafe { write_tile_out(y_active, out_ptr, out_stride, m, d) };
}
