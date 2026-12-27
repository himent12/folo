//! Direct NCHW tiled online-softmax multi-head Area Self-Attention for CPU `F32` `no_grad` inference.
//!
//! Reads contiguous `[B, 3C, H, W]` Q/K/V slices directly without 5-D `permute().contiguous()` copies,
//! accumulates directly onto uniquely owned `pe` (zero `attn` or `combined` allocations), reuses
//! bounded thread-local scratch, dispatches x86-64 AVX2+FMA microkernels ([`avx2`]) with a portable
//! scalar fallback everywhere else, and guarantees bit-determinism across Rayon thread counts.

use std::cell::RefCell;

use folo_core::Tensor;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use crate::model::attn_simd::has_avx2_fma;
use crate::model::attn_simd::{
    fast_exp_neg_scalar, is_cpu_f32, nan_max, with_stack_or_heap, with_tls_f32_scratch,
};

/// Maximum queries per macro-strip so running accumulators stay L2-resident and stack flags stay fixed.
pub(super) const Q_MACRO_MAX: usize = 512;
/// Retain cap for per-worker TLS scratch (`256 KiB` per worker thread).
pub(super) const MAX_AREA_ATTN_TLS_ELEMS: usize = 65_536;
/// FLOP-proxy threshold above which Area Self-Attention fans out across Rayon workers.
const AREA_ATTN_PAR_MIN: usize = 250_000;

thread_local! {
    pub(super) static AREA_ATTN_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Result of attempting the direct NCHW CPU `F32` `no_grad` Area Self-Attention + PE fast path.
pub(super) enum AreaAttnOutcome {
    /// Computed directly on CPU `F32` `no_grad` without 5-D permutes.
    Computed(Tensor),
    /// Inputs were ineligible (grad enabled, non-CPU, non-`F32`, empty, or mismatched shapes).
    Fallback { qkv: Tensor, pe: Tensor },
}

/// Compute fused NCHW Area Self-Attention from `qkv` (`[B, 3C, H, W]`) and add it to `pe`
/// (`[B, C, H, W]`), reusing uniquely owned tight `pe` storage in place with zero locks held across
/// Rayon and falling back to non-mutating owned snapshots when either input is shared, offset,
/// prefix-narrowed, or non-contiguous.
#[allow(clippy::too_many_arguments)]
pub(super) fn area_attn_plus_pe_cpu(
    qkv: Tensor,
    pe: Tensor,
    b: usize,
    heads: usize,
    hd: usize,
    a: usize,
    l: usize,
    h: usize,
    w: usize,
    scale: f32,
) -> folo_core::Result<AreaAttnOutcome> {
    let Some(c) = heads.checked_mul(hd) else {
        return Ok(AreaAttnOutcome::Fallback { qkv, pe });
    };
    let Some(c3) = c.checked_mul(3) else {
        return Ok(AreaAttnOutcome::Fallback { qkv, pe });
    };
    let Some(n) = a.checked_mul(l) else {
        return Ok(AreaAttnOutcome::Fallback { qkv, pe });
    };
    let Some(hw) = h.checked_mul(w) else {
        return Ok(AreaAttnOutcome::Fallback { qkv, pe });
    };
    let Some(total_out) = b.checked_mul(c).and_then(|v| v.checked_mul(n)) else {
        return Ok(AreaAttnOutcome::Fallback { qkv, pe });
    };
    if folo_core::is_grad_enabled()
        || total_out == 0
        || n != hw
        || !is_cpu_f32(&qkv, &[b, c3, h, w])
        || !is_cpu_f32(&pe, &[b, c, h, w])
    {
        return Ok(AreaAttnOutcome::Fallback { qkv, pe });
    }

    // Extract uniquely owned tight buffers (zero copy, zero locks) or snapshot serially before
    // entering Rayon so NO `StorageCell` lock is ever held across parallel joins and shared,
    // offset, or oversized `pe` storage is never mutated.
    let qkv_vec = match qkv.try_into_unique_cpu_f32() {
        Ok(v) => v,
        Err(qkv) => folo_core::cpu::snapshot_f32(&qkv)?,
    };
    let mut pe_vec = match pe.try_into_unique_cpu_f32() {
        Ok(v) => v,
        Err(pe) => match folo_core::cpu::snapshot_f32(&pe) {
            Ok(v) => v,
            Err(err) => {
                folo_core::cpu::recycle_buffer(qkv_vec);
                return Err(err);
            }
        },
    };

    area_attn_nchw_slices(&qkv_vec, &mut pe_vec, b, heads, hd, a, l, scale, true);
    folo_core::cpu::recycle_buffer(qkv_vec);
    Ok(AreaAttnOutcome::Computed(Tensor::from_vec(pe_vec, [b, c, h, w])?))
}

/// Direct NCHW multi-head Area Self-Attention over contiguous `qkv_s` (`[B, 3C, H, W]`) into `out_s`
/// (`[B, C, H, W]`), either overwriting (`accumulate == false`) or adding (`accumulate == true`).
///
/// Bit-deterministic across Rayon thread counts; uses AVX2+FMA L1-tiled online softmax on x86-64
/// and a portable online-softmax fallback everywhere else.
#[allow(clippy::too_many_arguments)]
pub(super) fn area_attn_nchw_slices(
    qkv_s: &[f32],
    out_s: &mut [f32],
    b: usize,
    heads: usize,
    hd: usize,
    a: usize,
    l: usize,
    scale: f32,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    area_attn_nchw_slices_impl(qkv_s, out_s, b, heads, hd, a, l, scale, accumulate, use_avx2);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn area_attn_nchw_slices_impl(
    qkv_s: &[f32],
    out_s: &mut [f32],
    b: usize,
    heads: usize,
    hd: usize,
    a: usize,
    l: usize,
    scale: f32,
    accumulate: bool,
    use_avx2: bool,
) {
    let c = heads.checked_mul(hd).expect("area_attn_nchw_slices: c overflow");
    let n = a.checked_mul(l).expect("area_attn_nchw_slices: n overflow");
    let total_out =
        b.checked_mul(c).and_then(|v| v.checked_mul(n)).expect("area_attn_nchw_slices: out overflow");
    let total_qkv = total_out.checked_mul(3).expect("area_attn_nchw_slices: qkv overflow");
    assert!(qkv_s.len() >= total_qkv && out_s.len() >= total_out, "area_attn_nchw_slices: slice too short");
    if total_out == 0 {
        return;
    }

    let total_units = b * heads * a;
    let work = total_units.saturating_mul(l).saturating_mul(l).saturating_mul(hd).saturating_mul(2);
    let num_threads = rayon::current_num_threads();
    let use_par = work >= AREA_ATTN_PAR_MIN && num_threads > 1;

    let q_strip_len = if use_par {
        let target_tasks = num_threads.saturating_mul(2).max(1);
        let q_strips = if total_units < target_tasks && l >= 64 {
            target_tasks.div_ceil(total_units).min(l / 32).max(1)
        } else {
            1
        };
        if q_strips > 1 { l.div_ceil(q_strips).next_multiple_of(4).min(l) } else { l }
    } else {
        l
    };

    struct AreaTask<'a> {
        bi: usize,
        hi: usize,
        ai: usize,
        q_start: usize,
        out_rows: Vec<&'a mut [f32]>,
    }

    let strips_per_area = l.div_ceil(q_strip_len);
    let mut tasks: Vec<AreaTask<'_>> = Vec::with_capacity(total_units * strips_per_area);
    for (bh, head_out) in out_s[..total_out].chunks_exact_mut(hd * n).enumerate() {
        let (bi, hi) = (bh / heads, bh % heads);
        let base_idx = tasks.len();
        for ai in 0..a {
            let mut q0 = 0usize;
            while q0 < l {
                tasks.push(AreaTask { bi, hi, ai, q_start: q0, out_rows: Vec::with_capacity(hd) });
                q0 += q_strip_len;
            }
        }
        for d_row in head_out.chunks_exact_mut(n) {
            for (ai, area_row) in d_row.chunks_exact_mut(l).enumerate() {
                for (si, strip) in area_row.chunks_mut(q_strip_len).enumerate() {
                    tasks[base_idx + ai * strips_per_area + si].out_rows.push(strip);
                }
            }
        }
    }

    let run_task = |mut task: AreaTask<'_>| {
        let q_len = task.out_rows[0].len();
        let q_base = (task.bi * 3 * c + task.hi * hd) * n + task.ai * l;
        let k_base = q_base + c * n;
        let v_base = k_base + c * n;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified above.
            unsafe {
                super::avx2::area_attn_task_avx2(
                    qkv_s,
                    q_base,
                    k_base,
                    v_base,
                    hd,
                    n,
                    l,
                    task.q_start,
                    q_len,
                    scale,
                    accumulate,
                    &mut task.out_rows,
                )
            };
            return;
        }
        let _ = use_avx2;
        area_attn_task_scalar(
            qkv_s,
            q_base,
            k_base,
            v_base,
            hd,
            n,
            l,
            task.q_start,
            q_len,
            scale,
            accumulate,
            &mut task.out_rows,
        );
    };

    if use_par {
        tasks.into_par_iter().for_each(run_task);
    } else {
        tasks.into_iter().for_each(run_task);
    }
}

/// Exact IEEE-754 single-query fallback when any scaled score in `0..l` is non-finite (`NaN` or `±Inf`).
#[allow(clippy::too_many_arguments)]
pub(super) fn exact_ieee_query_fallback(
    qkv_s: &[f32],
    q_base: usize,
    k_base: usize,
    v_base: usize,
    hd: usize,
    n: usize,
    l: usize,
    qi: usize,
    out_q_idx: usize,
    scale: f32,
    accumulate: bool,
    out_rows: &mut [&mut [f32]],
) {
    with_stack_or_heap::<f32, 512, _>(l, 0.0, |sc| {
        let mut m = f32::NEG_INFINITY;
        for (j, slot) in sc.iter_mut().enumerate() {
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qkv_s[q_base + d * n + qi] * qkv_s[k_base + d * n + j];
            }
            let v = dot * scale;
            *slot = v;
            m = nan_max(m, v);
        }
        let mut sum = 0.0f32;
        for s in sc.iter_mut() {
            let e = (*s - m).exp();
            *s = e;
            sum += e;
        }
        let inv = if sum == 0.0 { 0.0 } else { 1.0 / sum };
        for (d, out_row) in out_rows.iter_mut().enumerate().take(hd) {
            let v_row = &qkv_s[v_base + d * n..v_base + d * n + l];
            let mut acc = 0.0f32;
            for (&s, &v) in sc.iter().zip(v_row) {
                acc += (s * inv) * v;
            }
            if accumulate {
                out_row[out_q_idx] += acc;
            } else {
                out_row[out_q_idx] = acc;
            }
        }
    });
}

#[inline]
fn online_softmax_row_scalar(
    row: &mut [f32],
    scale: f32,
    first_block: bool,
    m_run: &mut f32,
    sum_run: &mut f32,
) -> Option<f32> {
    let mut m_blk = f32::NEG_INFINITY;
    let mut nf = false;
    for x in row.iter_mut() {
        let v = *x * scale;
        *x = v;
        if !v.is_finite() {
            nf = true;
        }
        if v > m_blk {
            m_blk = v;
        }
    }
    if nf {
        return None;
    }
    let m_new = if first_block { m_blk } else { m_run.max(m_blk) };
    let mut blk_sum = 0.0f32;
    for x in row.iter_mut() {
        let e = fast_exp_neg_scalar(*x - m_new);
        *x = e;
        blk_sum += e;
    }
    if first_block {
        *m_run = m_new;
        *sum_run = blk_sum;
        Some(0.0)
    } else {
        let alpha = fast_exp_neg_scalar(*m_run - m_new);
        *m_run = m_new;
        *sum_run = (*sum_run).mul_add(alpha, blk_sum);
        Some(alpha)
    }
}

/// Portable scalar tiled online-softmax Area Self-Attention for one `(bi, hi, ai, q_start..q_start+q_len)` task.
#[allow(clippy::too_many_arguments)]
fn area_attn_task_scalar(
    qkv_s: &[f32],
    q_base: usize,
    k_base: usize,
    v_base: usize,
    hd: usize,
    n: usize,
    l: usize,
    q_start: usize,
    q_len: usize,
    scale: f32,
    accumulate: bool,
    out_rows: &mut [&mut [f32]],
) {
    let bk_cap = ((4096 / hd.max(1)).clamp(32, 128)) & !15;
    let bk = bk_cap.min(l).max(1);
    let q_macro_cap = ((16_384 / hd.max(1)).clamp(64, Q_MACRO_MAX)) & !7;
    let q_macro = q_macro_cap.min(q_len).max(1);
    let scratch_len = bk + 2 * q_macro + q_macro * hd;

    with_tls_f32_scratch(&AREA_ATTN_SCRATCH, scratch_len, MAX_AREA_ATTN_TLS_ELEMS, |scratch| {
        let (scores, rest) = scratch.split_at_mut(bk);
        let (m_run, rest) = rest.split_at_mut(q_macro);
        let (sum_run, o_run) = rest.split_at_mut(q_macro);

        let mut q_macro_off = 0usize;
        while q_macro_off < q_len {
            let qm = (q_len - q_macro_off).min(q_macro);
            let mut non_finite = [false; Q_MACRO_MAX];

            let mut k0 = 0usize;
            while k0 < l {
                let kb = (l - k0).min(bk);
                let first_block = k0 == 0;
                let s_blk = &mut scores[..kb];
                for q in 0..qm {
                    if non_finite[q] {
                        continue;
                    }
                    let qi = q_start + q_macro_off + q;
                    s_blk.fill(0.0);
                    for d in 0..hd {
                        let qv = qkv_s[q_base + d * n + qi];
                        let k_row = &qkv_s[k_base + d * n + k0..k_base + d * n + k0 + kb];
                        for (s, &kv) in s_blk.iter_mut().zip(k_row) {
                            *s = qv.mul_add(kv, *s);
                        }
                    }
                    let Some(alpha) =
                        online_softmax_row_scalar(s_blk, scale, first_block, &mut m_run[q], &mut sum_run[q])
                    else {
                        non_finite[q] = true;
                        continue;
                    };
                    let o_q = &mut o_run[q * hd..(q + 1) * hd];
                    for (d, o_slot) in o_q.iter_mut().enumerate().take(hd) {
                        let v_row = &qkv_s[v_base + d * n + k0..v_base + d * n + k0 + kb];
                        let mut acc = 0.0f32;
                        for (&sv, &vv) in s_blk.iter().zip(v_row) {
                            acc = sv.mul_add(vv, acc);
                        }
                        *o_slot = if first_block { acc } else { o_slot.mul_add(alpha, acc) };
                    }
                }
                k0 += kb;
            }

            for q in 0..qm {
                let out_q = q_macro_off + q;
                if !non_finite[q] {
                    let inv = 1.0 / sum_run[q];
                    let o_q = &mut o_run[q * hd..(q + 1) * hd];
                    let mut out_non_finite = !inv.is_finite();
                    for oq in o_q.iter_mut() {
                        let v = *oq * inv;
                        *oq = v;
                        if !v.is_finite() {
                            out_non_finite = true;
                        }
                    }
                    if !out_non_finite {
                        for (out_row, &v) in out_rows.iter_mut().zip(o_q.iter()).take(hd) {
                            if accumulate {
                                out_row[out_q] += v;
                            } else {
                                out_row[out_q] = v;
                            }
                        }
                        continue;
                    }
                }
                exact_ieee_query_fallback(
                    qkv_s,
                    q_base,
                    k_base,
                    v_base,
                    hd,
                    n,
                    l,
                    q_start + out_q,
                    out_q,
                    scale,
                    accumulate,
                    out_rows,
                );
            }
            q_macro_off += qm;
        }
    });
}
