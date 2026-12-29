//! CPU inference for multi-head scaled dot-product attention (`Tensor::flash_attn` /
//! `Tensor::flash_attn_with` / `Tensor::fused_qkv_flash_attn`).
//!
//! Carries up to eight queries down a key column together (with a dedicated eight-key-at-a-time
//! single-query path for `N_q = 1` KV-cache decode and `N_q % 8 = 1` tails). Every reduction visits
//! features and keys in increasing index order without FMA contraction, keeping finite/infinite
//! outputs bitwise identical to the scalar reference (and matching NaN positions) across all
//! supported shapes, causal masks, layouts, and Rayon worker counts.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(test)]
mod tests;

use std::cell::RefCell;

use super::elementwise::SendPtr;
use super::{alloc_uninit, f32s, is_poison_uninit, par_for, recycle, snapshots_f32};
use crate::backend::FlashAttnParams;
use crate::ops::try_with_views_dyn;
use crate::{Result, Tensor};

pub(super) const QUERIES: usize = 8;
const KEYS_SCALAR: usize = 4;
/// Cap per-worker score scratch at `32 * MAX_KEYS` bytes (512 KiB).
pub(super) const MAX_KEYS: usize = 16_384;
/// Cap head width to match the GPU FlashAttention limit (`MAX_DEPTH * 8 * 8 = 64 KiB` max scratch).
pub(super) const MAX_DEPTH: usize = 1024;
/// Maximum per-thread scratch retained in TLS (160 KiB: covers up to `N_kv = 4096, D = 512`
/// without reallocating or touching the buffer cache); larger tiles fall back to `alloc_uninit`/`recycle`.
const TLS_SCRATCH_CAP: usize = 40_960;
/// Minimum `B * H * N_q * max_k * D` proxy before fanning out across Rayon workers.
const PAR_WORK_MIN: usize = 32_768;

thread_local! {
    static ATTN_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Choose a key tile length for `P @ V`: keeps the `V` tile at `<= 16 KiB` for `d <= 256` (up to
/// `64 KiB` at `d = 1024` with the minimum 16-key tile) and `scores` tile at `<= 4 KiB`.
#[inline(always)]
pub(super) fn pv_kv_tile(d: usize) -> usize {
    (4096 / d.max(1)).clamp(16, 128)
}

/// The caller has already validated the three CPU F32 tensors.
pub(crate) fn forward(inputs: [&Tensor; 3], p: FlashAttnParams) -> Result<Option<Tensor>> {
    forward_impl(inputs, p, true)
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
    let Some(bh) = b.checked_mul(h) else { return Ok(None) };
    let Some(q_elems) = bh.checked_mul(n_q).and_then(|n| n.checked_mul(d)) else { return Ok(None) };
    let Some(kv_elems) = bh.checked_mul(n_kv).and_then(|n| n.checked_mul(d)) else { return Ok(None) };
    let Some(out_stride) = (if p.out_bnhd { h.checked_mul(d) } else { Some(d) }) else {
        return Ok(None);
    };
    if q.numel() != q_elems || k.numel() != kv_elems || v.numel() != kv_elems {
        return Ok(None);
    }
    let causal = p.causal && p.past_len < n_kv;
    let max_k_all = if causal {
        let Some(end) = p.past_len.checked_add(n_q) else { return Ok(None) };
        n_kv.min(end)
    } else {
        n_kv
    };
    let q_blocks = n_q.div_ceil(QUERIES);
    let Some(total_tiles) = bh.checked_mul(q_blocks) else { return Ok(None) };

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = allow_avx2 && super::has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = {
        let _ = allow_avx2;
        false
    };

    let shape = if p.out_bnhd { [b, n_q, h, d] } else { [b, h, n_q, d] };
    let work = (bh * n_q).saturating_mul(max_k_all).saturating_mul(d);
    let can_par = total_tiles > 1 && work >= PAR_WORK_MIN && rayon::current_num_threads() > 1;
    // For tiny query counts (e.g. KV-cache decode), each K/V float is read once, so
    // snapshotting K and V costs more memory traffic than computing directly in place.
    let zero_copy_serial = !can_par || n_q <= 4;

    let run_tile_slices = |t: usize,
                           qs: &[f32],
                           ks: &[f32],
                           vs: &[f32],
                           y_ptr: SendPtr<f32>,
                           scratch: &mut WorkerScratch<'_>| {
        let bh_i = t / q_blocks;
        let qb = t % q_blocks;
        let (bi, hi) = (bh_i / h, bh_i % h);
        let q_start = qb * QUERIES;
        let m = QUERIES.min(n_q - q_start);
        let q_off = (bh_i * n_q + q_start) * d;
        let kv_off = bh_i * n_kv * d;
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
            // SAFETY: `q_elems == b * h * n_q * d` was verified without overflow above; each tile
            // `(bi, hi, qb)` owns a disjoint set of `m` output rows of length `d` spaced by `out_stride`.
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
        if use_avx2 {
            // SAFETY: `use_avx2` verified runtime AVX2 support; all slice bounds match `tile`.
            unsafe { avx2::run_tile_avx2(tile, scratch) };
            return;
        }
        let _ = use_avx2;
        run_tile_scalar(tile, scratch);
    };

    if zero_copy_serial && q.is_contiguous() && k.is_contiguous() && v.is_contiguous() {
        // Pre-allocate output and scratch before taking non-blocking read locks (a poisoned pool
        // fill can use Rayon). `try_with_views_dyn` deduplicates cells and avoids lock-order
        // deadlocks against concurrent multi-tensor writers; if any input is write-locked we
        // decline so the scalar fallback locks one tensor at a time.
        let mut y = alloc_uninit(q_elems);
        let y_ptr = SendPtr(y.as_mut_ptr());
        let outcome = with_worker_scratch(max_k_all, d, |scratch| {
            try_with_views_dyn(&[q, k, v], |views| -> Result<bool> {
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
                if qs.len() != q_elems || ks.len() != kv_elems || vs.len() != kv_elems {
                    return Ok(false);
                }
                for t in 0..total_tiles {
                    run_tile_slices(t, qs, ks, vs, y_ptr, scratch);
                }
                Ok(true)
            })
        });
        match outcome {
            Some(Ok(true)) => return Tensor::from_vec(y, shape).map(Some),
            Some(Err(e)) => {
                recycle(y);
                return Err(e);
            }
            None => {
                recycle(y);
                return Ok(None);
            }
            Some(Ok(false)) => recycle(y),
        }
    }

    // Snapshot one tensor at a time (matching `flash_attn_cpu_f32`) so no code path ever blocks
    // holding more than one storage lock simultaneously.
    let [q] = snapshots_f32([q], "flash_attn")?;
    let [k] = snapshots_f32([k], "flash_attn")?;
    let [v] = snapshots_f32([v], "flash_attn")?;
    if q.len() != q_elems || k.len() != kv_elems || v.len() != kv_elems {
        return Ok(None);
    }
    let mut y = alloc_uninit(q_elems);
    let y_ptr = SendPtr(y.as_mut_ptr());
    if can_par {
        par_for(total_tiles, &|t| {
            with_worker_scratch(max_k_all, d, |scratch| run_tile_slices(t, &q, &k, &v, y_ptr, scratch));
        });
    } else {
        with_worker_scratch(max_k_all, d, |scratch| {
            for t in 0..total_tiles {
                run_tile_slices(t, &q, &k, &v, y_ptr, scratch);
            }
        });
    }
    Tensor::from_vec(y, shape).map(Some)
}

/// Per-worker scratch (`scores`, `packed` transposed queries, and `y_acc` output rows).
/// Tiles up to [`TLS_SCRATCH_CAP`] floats (160 KiB) reuse a thread-local buffer with zero heap
/// allocation; larger tiles borrow from `folo-core`'s pooled `alloc_uninit`/`recycle` cache.
pub(super) struct WorkerScratch<'a> {
    buf: &'a mut [f32],
    scores_len: usize,
    packed_len: usize,
}

impl WorkerScratch<'_> {
    #[inline(always)]
    pub(super) fn split_mut(&mut self) -> (&mut [f32], &mut [f32], &mut [f32]) {
        let (scores, rest) = self.buf.split_at_mut(self.scores_len);
        let (packed, y_acc) = rest.split_at_mut(self.packed_len);
        (scores, packed, y_acc)
    }
}

struct RecycleGuard(Vec<f32>);

impl Drop for RecycleGuard {
    fn drop(&mut self) {
        recycle(std::mem::take(&mut self.0));
    }
}

fn with_worker_scratch<R>(max_k: usize, d: usize, f: impl FnOnce(&mut WorkerScratch<'_>) -> R) -> R {
    let scores_len = max_k * QUERIES;
    let packed_len = d * QUERIES;
    let total = scores_len + packed_len + d * QUERIES;
    if total <= TLS_SCRATCH_CAP {
        let mut f = Some(f);
        let res = ATTN_SCRATCH.try_with(|cell| {
            let Ok(mut buf) = cell.try_borrow_mut() else { return None };
            if buf.len() < total {
                let target = total.next_power_of_two().min(TLS_SCRATCH_CAP);
                let add = target - buf.len();
                if buf.capacity() < target {
                    buf.reserve_exact(add);
                }
                buf.resize(target, 0.0);
            }
            if is_poison_uninit() {
                buf[..total].fill(f32::NAN);
            }
            let mut scratch = WorkerScratch { buf: &mut buf[..total], scores_len, packed_len };
            Some((f.take().unwrap())(&mut scratch))
        });
        if let Ok(Some(out)) = res {
            return out;
        }
        let mut guard = RecycleGuard(alloc_uninit(total));
        let mut scratch = WorkerScratch { buf: &mut guard.0[..total], scores_len, packed_len };
        return (f.take().unwrap())(&mut scratch);
    }
    let mut guard = RecycleGuard(alloc_uninit(total));
    let mut scratch = WorkerScratch { buf: &mut guard.0[..total], scores_len, packed_len };
    f(&mut scratch)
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
    if z.is_nan() {
        *peak = f32::NAN;
    } else if z > *peak {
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

fn run_tile_scalar(tile: Tile<'_>, scratch: &mut WorkerScratch<'_>) {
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
