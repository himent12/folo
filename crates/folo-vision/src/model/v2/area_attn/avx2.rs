//! x86-64 AVX2+FMA L1-tiled online-softmax Area Self-Attention microkernels.
//!
//! Packs `K` (`[num_j16, hd, 16]`) and transposed `V` (`[num_d16, kb, 16]`) once per KV block into
//! L1-resident panels (eliminating 4 KiB stride aliasing and scalar tails), saturates both FMA ports
//! via 4×16 register-blocked `Q^T K` and `P V` microkernels, fuses online-softmax rescaling (`alpha`)
//! into `P V` accumulator loads, and writes back with an in-register 8×8 AVX2 transpose.

use std::arch::x86_64::*;

use super::cpu::{AREA_ATTN_SCRATCH, MAX_AREA_ATTN_TLS_ELEMS, Q_MACRO_MAX, exact_ieee_query_fallback};
use crate::model::attn_simd::{
    fast_exp_neg_avx2, fast_exp_neg_scalar, hmax_avx2, hsum_avx2, is_non_finite_avx2, with_tls_f32_scratch,
};

/// Query micro-tile rows processed together in AVX2+FMA QK and PV microkernels.
const BQ: usize = 4;

/// In-register 8×8 `f32` matrix transpose using AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose8x8_ps(r: [__m256; 8]) -> [__m256; 8] {
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);

    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

    [
        _mm256_permute2f128_ps::<0x20>(u0, u4),
        _mm256_permute2f128_ps::<0x20>(u1, u5),
        _mm256_permute2f128_ps::<0x20>(u2, u6),
        _mm256_permute2f128_ps::<0x20>(u3, u7),
        _mm256_permute2f128_ps::<0x31>(u0, u4),
        _mm256_permute2f128_ps::<0x31>(u1, u5),
        _mm256_permute2f128_ps::<0x31>(u2, u6),
        _mm256_permute2f128_ps::<0x31>(u3, u7),
    ]
}

/// Pack `K[0..hd, k0..k0+kb]` into L1-friendly `[num_j16, hd, 16]` panels (zero-padding columns `>= kb`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_k_panel(
    qkv_s: &[f32],
    k_base: usize,
    hd: usize,
    n: usize,
    k0: usize,
    kb: usize,
    num_j16: usize,
    k_panel: &mut [f32],
) {
    for d in 0..hd {
        let k_row = &qkv_s[k_base + d * n + k0..k_base + d * n + k0 + kb];
        for p in 0..num_j16 {
            let j0 = p * 16;
            let dst = &mut k_panel[(p * hd + d) * 16..(p * hd + d + 1) * 16];
            let valid = (kb - j0).min(16);
            if valid == 16 {
                dst.copy_from_slice(&k_row[j0..j0 + 16]);
            } else {
                dst[..valid].copy_from_slice(&k_row[j0..j0 + valid]);
                dst[valid..].fill(0.0);
            }
        }
    }
}

/// Transpose-pack `V[0..hd, k0..k0+kb]` into `[num_d16, kb, 16]` panels (zero-padding dims `>= hd`).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_v_panel_avx2(
    qkv_s: &[f32],
    v_base: usize,
    hd: usize,
    n: usize,
    k0: usize,
    kb: usize,
    num_d16: usize,
    v_panel: &mut [f32],
) {
    let vp_src = qkv_s.as_ptr();
    let vp_dst = v_panel.as_mut_ptr();
    for dp in 0..num_d16 {
        let panel_off = dp * kb * 16;
        for half in 0..2usize {
            let d_off = dp * 16 + half * 8;
            let h_off = half * 8;
            if d_off + 8 <= hd {
                let mut j = 0usize;
                // SAFETY: `d_off + 8 <= hd` and `j + 8 <= kb` guarantee every load/store is in bounds.
                unsafe {
                    while j + 8 <= kb {
                        let mut rows = [_mm256_setzero_ps(); 8];
                        for (ri, slot) in rows.iter_mut().enumerate() {
                            *slot = _mm256_loadu_ps(vp_src.add(v_base + (d_off + ri) * n + k0 + j));
                        }
                        let cols = transpose8x8_ps(rows);
                        for (ci, col) in cols.into_iter().enumerate() {
                            _mm256_storeu_ps(vp_dst.add(panel_off + (j + ci) * 16 + h_off), col);
                        }
                        j += 8;
                    }
                    for jj in j..kb {
                        let dst = vp_dst.add(panel_off + jj * 16 + h_off);
                        for ri in 0..8 {
                            *dst.add(ri) = *vp_src.add(v_base + (d_off + ri) * n + k0 + jj);
                        }
                    }
                }
            } else {
                let valid = hd.saturating_sub(d_off);
                // SAFETY: `panel_off + jj * 16 + h_off + 8 <= num_d16 * kb * 16`.
                unsafe {
                    for jj in 0..kb {
                        let dst = vp_dst.add(panel_off + jj * 16 + h_off);
                        for ri in 0..valid {
                            *dst.add(ri) = *vp_src.add(v_base + (d_off + ri) * n + k0 + jj);
                        }
                        for ri in valid..8 {
                            *dst.add(ri) = 0.0;
                        }
                    }
                }
            }
        }
    }
}

/// `R`-row × 16-column register-blocked `Q_tile^T @ K_panel` microkernel (zero tail branches).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn qk_panel_avx2<const R: usize>(
    q_tile: &[f32],
    k_panel: &[f32],
    scores: &mut [f32],
    hd: usize,
    num_j16: usize,
    kb_pad16: usize,
) {
    let (qp, kp, sp) = (q_tile.as_ptr(), k_panel.as_ptr(), scores.as_mut_ptr());
    // SAFETY: caller ensures `q_tile.len() >= hd * R`, `k_panel.len() >= num_j16 * hd * 16`,
    // `scores.len() >= R * kb_pad16`, and `num_j16 * 16 == kb_pad16`.
    unsafe {
        for p in 0..num_j16 {
            let mut a0 = [_mm256_setzero_ps(); R];
            let mut a1 = [_mm256_setzero_ps(); R];
            let p_base = kp.add(p * hd * 16);
            for d in 0..hd {
                let kd = p_base.add(d * 16);
                let k0 = _mm256_loadu_ps(kd);
                let k1 = _mm256_loadu_ps(kd.add(8));
                let qd = qp.add(d * R);
                for r in 0..R {
                    let qv = _mm256_set1_ps(*qd.add(r));
                    a0[r] = _mm256_fmadd_ps(qv, k0, a0[r]);
                    a1[r] = _mm256_fmadd_ps(qv, k1, a1[r]);
                }
            }
            let j0 = p * 16;
            for r in 0..R {
                let dst = sp.add(r * kb_pad16 + j0);
                _mm256_storeu_ps(dst, a0[r]);
                _mm256_storeu_ps(dst.add(8), a1[r]);
            }
        }
    }
}

/// 8-wide AVX2+FMA online-softmax update over one score row `row[..kb]`.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn online_softmax_row_avx2(
    row: &mut [f32],
    scale: f32,
    first_block: bool,
    m_run: &mut f32,
    sum_run: &mut f32,
) -> Option<f32> {
    let len = row.len();
    let ptr = row.as_mut_ptr();
    let v_scale = _mm256_set1_ps(scale);
    let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut non_fin = _mm256_setzero_si256();
    let mut i = 0usize;

    // SAFETY: `i + 8 <= len` inside SIMD loops; scalar tails access `i..len` through `ptr`.
    unsafe {
        while i + 8 <= len {
            let v = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), v_scale);
            _mm256_storeu_ps(ptr.add(i), v);
            vmax = _mm256_max_ps(vmax, v);
            non_fin = _mm256_or_si256(non_fin, is_non_finite_avx2(v, exp_mask));
            i += 8;
        }
        let mut m_blk = hmax_avx2(vmax);
        let mut nf = _mm256_movemask_epi8(non_fin) != 0;
        for idx in i..len {
            let p = ptr.add(idx);
            let v = *p * scale;
            *p = v;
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
        let v_mnew = _mm256_set1_ps(m_new);
        let mut vsum = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 8 <= len {
            let e = fast_exp_neg_avx2(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(j)), v_mnew));
            _mm256_storeu_ps(ptr.add(j), e);
            vsum = _mm256_add_ps(vsum, e);
            j += 8;
        }
        let mut blk_sum = hsum_avx2(vsum);
        for idx in j..len {
            let p = ptr.add(idx);
            let e = fast_exp_neg_scalar(*p - m_new);
            *p = e;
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
}

/// `R`-row × 16-channel register-blocked `o_run = alpha * o_run + P @ V_panel` microkernel (zero tail branches).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
#[inline]
unsafe fn pv_panel_avx2<const R: usize>(
    scores: &[f32],
    v_panel: &[f32],
    o_run: &mut [f32],
    alphas: &[f32; R],
    first_block: bool,
    kb: usize,
    kb_pad16: usize,
    num_d16: usize,
    hd_pad16: usize,
) {
    let (sp, vp, op_base) = (scores.as_ptr(), v_panel.as_ptr(), o_run.as_mut_ptr());
    // SAFETY: caller ensures `scores.len() >= R * kb_pad16`, `v_panel.len() >= num_d16 * kb * 16`,
    // `o_run.len() >= R * hd_pad16`, and `num_d16 * 16 == hd_pad16`.
    unsafe {
        for dp in 0..num_d16 {
            let d0 = dp * 16;
            let mut o0 = [_mm256_setzero_ps(); R];
            let mut o1 = [_mm256_setzero_ps(); R];
            if !first_block {
                for r in 0..R {
                    let va = _mm256_set1_ps(alphas[r]);
                    let op = op_base.add(r * hd_pad16 + d0);
                    o0[r] = _mm256_mul_ps(_mm256_loadu_ps(op), va);
                    o1[r] = _mm256_mul_ps(_mm256_loadu_ps(op.add(8)), va);
                }
            }
            let vp_dp = vp.add(dp * kb * 16);
            for j in 0..kb {
                let vj = vp_dp.add(j * 16);
                let v0 = _mm256_loadu_ps(vj);
                let v1 = _mm256_loadu_ps(vj.add(8));
                for r in 0..R {
                    let pv = _mm256_set1_ps(*sp.add(r * kb_pad16 + j));
                    o0[r] = _mm256_fmadd_ps(pv, v0, o0[r]);
                    o1[r] = _mm256_fmadd_ps(pv, v1, o1[r]);
                }
            }
            for r in 0..R {
                let op = op_base.add(r * hd_pad16 + d0);
                _mm256_storeu_ps(op, o0[r]);
                _mm256_storeu_ps(op.add(8), o1[r]);
            }
        }
    }
}

/// Transpose-store (or accumulate) already-normalized `o_run[0..qm, 0..hd]` into `out_rows`.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
unsafe fn writeback_o_avx2(
    o_run: &[f32],
    qm: usize,
    hd: usize,
    hd_pad16: usize,
    q_macro_off: usize,
    accumulate: bool,
    out_rows: &mut [&mut [f32]],
) {
    let op_src = o_run.as_ptr();
    let mut d0 = 0usize;
    while d0 + 8 <= hd {
        let mut q0 = 0usize;
        while q0 + 8 <= qm {
            // SAFETY: `d0 + 8 <= hd <= hd_pad16` and `q0 + 8 <= qm`; every `out_rows[d0 + i]` has `>= q_macro_off + qm`.
            unsafe {
                let mut rows = [_mm256_setzero_ps(); 8];
                for (r, slot) in rows.iter_mut().enumerate() {
                    *slot = _mm256_loadu_ps(op_src.add((q0 + r) * hd_pad16 + d0));
                }
                let cols = transpose8x8_ps(rows);
                for (i, col) in cols.into_iter().enumerate() {
                    let dst = out_rows[d0 + i].as_mut_ptr().add(q_macro_off + q0);
                    if accumulate {
                        _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), col));
                    } else {
                        _mm256_storeu_ps(dst, col);
                    }
                }
            }
            q0 += 8;
        }
        for d in d0..d0 + 8 {
            let row = &mut out_rows[d][q_macro_off..q_macro_off + qm];
            for q in q0..qm {
                let v = o_run[q * hd_pad16 + d];
                if accumulate {
                    row[q] += v;
                } else {
                    row[q] = v;
                }
            }
        }
        d0 += 8;
    }
    for d in d0..hd {
        let row = &mut out_rows[d][q_macro_off..q_macro_off + qm];
        for q in 0..qm {
            let v = o_run[q * hd_pad16 + d];
            if accumulate {
                row[q] += v;
            } else {
                row[q] = v;
            }
        }
    }
}

/// AVX2+FMA L1-tiled online-softmax Area Self-Attention for one `(bi, hi, ai, q_start..q_start+q_len)` task.
///
/// Checks out thread-local scratch outside the `#[target_feature]` body so the inner kernel runs as
/// one flat AVX2+FMA function with full microkernel inlining (Rust closures do not inherit outer
/// `#[target_feature]` attributes).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn area_attn_task_avx2(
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
    let num_d16 = hd.div_ceil(16);
    let hd_pad16 = num_d16 * 16;
    let bk_cap = ((4096 / hd.max(1)).clamp(32, 128)) & !15;
    let bk = bk_cap.min(l).max(1);
    let bk_pad16_max = bk.next_multiple_of(16);
    let q_macro_cap = ((16_384 / hd_pad16).clamp(64, Q_MACRO_MAX)) & !7;
    let q_macro = q_macro_cap.min(q_len).max(1);

    let k_panel_len = bk_pad16_max * hd;
    let v_panel_len = bk * hd_pad16;
    let scores_len = BQ * bk_pad16_max;
    let q_tile_len = hd * BQ;
    let scratch_len = k_panel_len + v_panel_len + scores_len + q_tile_len + 2 * q_macro + q_macro * hd_pad16;

    with_tls_f32_scratch(&AREA_ATTN_SCRATCH, scratch_len, MAX_AREA_ATTN_TLS_ELEMS, |scratch| {
        // SAFETY: caller verified `has_avx2_fma()`.
        unsafe {
            area_attn_task_avx2_inner(
                qkv_s,
                q_base,
                k_base,
                v_base,
                hd,
                n,
                l,
                q_start,
                q_len,
                scale,
                accumulate,
                num_d16,
                hd_pad16,
                bk,
                bk_pad16_max,
                q_macro,
                scratch,
                out_rows,
            );
        }
    });
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn area_attn_task_avx2_inner(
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
    num_d16: usize,
    hd_pad16: usize,
    bk: usize,
    bk_pad16_max: usize,
    q_macro: usize,
    scratch: &mut [f32],
    out_rows: &mut [&mut [f32]],
) {
    let k_panel_len = bk_pad16_max * hd;
    let v_panel_len = bk * hd_pad16;
    let scores_len = BQ * bk_pad16_max;
    let q_tile_len = hd * BQ;

    let (k_panel, rest) = scratch.split_at_mut(k_panel_len);
    let (v_panel, rest) = rest.split_at_mut(v_panel_len);
    let (scores, rest) = rest.split_at_mut(scores_len);
    let (q_tile, rest) = rest.split_at_mut(q_tile_len);
    let (m_run, rest) = rest.split_at_mut(q_macro);
    let (sum_run, o_run) = rest.split_at_mut(q_macro);

    let mut q_macro_off = 0usize;
    while q_macro_off < q_len {
        let qm = (q_len - q_macro_off).min(q_macro);
        let mut non_finite = [false; Q_MACRO_MAX];
        let mut any_non_finite = false;

        let mut k0 = 0usize;
        while k0 < l {
            let kb = (l - k0).min(bk);
            let num_j16 = kb.div_ceil(16);
            let kb_pad16 = num_j16 * 16;
            let first_block = k0 == 0;

            pack_k_panel(qkv_s, k_base, hd, n, k0, kb, num_j16, &mut k_panel[..kb_pad16 * hd]);
            // SAFETY: AVX2 enabled on this function; `v_panel` has length `>= kb * hd_pad16`.
            unsafe {
                pack_v_panel_avx2(qkv_s, v_base, hd, n, k0, kb, num_d16, &mut v_panel[..kb * hd_pad16]);
            }

            let mut q0 = 0usize;
            while q0 + BQ <= qm {
                let qi_base = q_start + q_macro_off + q0;
                for d in 0..hd {
                    let src = &qkv_s[q_base + d * n + qi_base..q_base + d * n + qi_base + BQ];
                    q_tile[d * BQ..(d + 1) * BQ].copy_from_slice(src);
                }
                // SAFETY: AVX2+FMA enabled; slice sizes match `BQ`, `hd`, `num_j16`, `kb_pad16`.
                unsafe {
                    qk_panel_avx2::<BQ>(
                        &q_tile[..hd * BQ],
                        &k_panel[..kb_pad16 * hd],
                        &mut scores[..BQ * kb_pad16],
                        hd,
                        num_j16,
                        kb_pad16,
                    );
                }
                let mut alphas = [0.0f32; BQ];
                for (r, alpha_slot) in alphas.iter_mut().enumerate() {
                    let row = &mut scores[r * kb_pad16..r * kb_pad16 + kb];
                    if non_finite[q0 + r] {
                        row.fill(0.0);
                        continue;
                    }
                    // SAFETY: AVX2+FMA enabled.
                    match unsafe {
                        online_softmax_row_avx2(
                            row,
                            scale,
                            first_block,
                            &mut m_run[q0 + r],
                            &mut sum_run[q0 + r],
                        )
                    } {
                        Some(a) => *alpha_slot = a,
                        None => {
                            non_finite[q0 + r] = true;
                            any_non_finite = true;
                            row.fill(0.0);
                        }
                    }
                }
                // SAFETY: AVX2+FMA enabled; slice sizes match `BQ`, `kb`, `kb_pad16`, `num_d16`, `hd_pad16`.
                unsafe {
                    pv_panel_avx2::<BQ>(
                        &scores[..BQ * kb_pad16],
                        &v_panel[..kb * hd_pad16],
                        &mut o_run[q0 * hd_pad16..(q0 + BQ) * hd_pad16],
                        &alphas,
                        first_block,
                        kb,
                        kb_pad16,
                        num_d16,
                        hd_pad16,
                    );
                }
                q0 += BQ;
            }

            for q in q0..qm {
                let qi = q_start + q_macro_off + q;
                for (d, q_slot) in q_tile.iter_mut().enumerate().take(hd) {
                    *q_slot = qkv_s[q_base + d * n + qi];
                }
                // SAFETY: AVX2+FMA enabled; slice sizes match `R = 1`.
                unsafe {
                    qk_panel_avx2::<1>(
                        &q_tile[..hd],
                        &k_panel[..kb_pad16 * hd],
                        &mut scores[..kb_pad16],
                        hd,
                        num_j16,
                        kb_pad16,
                    );
                }
                let mut alphas = [0.0f32; 1];
                let row = &mut scores[..kb];
                if non_finite[q] {
                    row.fill(0.0);
                } else {
                    // SAFETY: AVX2+FMA enabled.
                    match unsafe {
                        online_softmax_row_avx2(row, scale, first_block, &mut m_run[q], &mut sum_run[q])
                    } {
                        Some(a) => alphas[0] = a,
                        None => {
                            non_finite[q] = true;
                            any_non_finite = true;
                            row.fill(0.0);
                        }
                    }
                }
                // SAFETY: AVX2+FMA enabled; slice sizes match `R = 1`.
                unsafe {
                    pv_panel_avx2::<1>(
                        &scores[..kb_pad16],
                        &v_panel[..kb * hd_pad16],
                        &mut o_run[q * hd_pad16..(q + 1) * hd_pad16],
                        &alphas,
                        first_block,
                        kb,
                        kb_pad16,
                        num_d16,
                        hd_pad16,
                    );
                }
            }
            k0 += kb;
        }

        // Normalize `o_run` in place (L1/L2-hot) and detect any non-finite output (e.g., large
        // finite `V` overflowing unnormalized `sum(exp * V)` before dividing by `sum_w`) BEFORE
        // touching `out_rows`, so `accumulate == true` never double-adds earlier channels.
        let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
        let o_ptr = o_run.as_mut_ptr();
        for q in 0..qm {
            if non_finite[q] {
                continue;
            }
            let inv = 1.0 / sum_run[q];
            if !inv.is_finite() {
                non_finite[q] = true;
                any_non_finite = true;
                continue;
            }
            let vinv = _mm256_set1_ps(inv);
            let mut nf = _mm256_setzero_si256();
            // SAFETY: AVX2 enabled; `hd_pad16` is a multiple of 16 (hence 8) and `o_run` has
            // `>= qm * hd_pad16` elements. Padding lanes `hd..hd_pad16` are `0.0` whenever
            // `!non_finite[q]`, so `0.0 * finite_inv == 0.0` never causes false positives.
            let nf_mask = unsafe {
                let row_ptr = o_ptr.add(q * hd_pad16);
                let mut d = 0usize;
                while d < hd_pad16 {
                    let v = _mm256_mul_ps(_mm256_loadu_ps(row_ptr.add(d)), vinv);
                    _mm256_storeu_ps(row_ptr.add(d), v);
                    nf = _mm256_or_si256(nf, is_non_finite_avx2(v, exp_mask));
                    d += 8;
                }
                _mm256_movemask_epi8(nf)
            };
            if nf_mask != 0 {
                non_finite[q] = true;
                any_non_finite = true;
            }
        }

        if !any_non_finite {
            // SAFETY: AVX2 enabled; `o_run` has `qm * hd_pad16` already-normalized floats.
            unsafe {
                writeback_o_avx2(
                    &o_run[..qm * hd_pad16],
                    qm,
                    hd,
                    hd_pad16,
                    q_macro_off,
                    accumulate,
                    out_rows,
                );
            }
        } else {
            for q in 0..qm {
                let out_q = q_macro_off + q;
                if non_finite[q] {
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
                    continue;
                }
                let o_q = &o_run[q * hd_pad16..q * hd_pad16 + hd];
                for (out_row, &v) in out_rows.iter_mut().zip(o_q).take(hd) {
                    if accumulate {
                        out_row[out_q] += v;
                    } else {
                        out_row[out_q] = v;
                    }
                }
            }
        }
        q_macro_off += qm;
    }
}
