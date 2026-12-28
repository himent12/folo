//! x86-64 AVX2+FMA L1-tiled online-softmax Area Self-Attention microkernels.
//!
//! Packs `K` (`[num_j16, hd, 16]`) and transposed `V` (`[num_d16, kb, 16]`) once per KV block into
//! L1-resident panels (eliminating 4 KiB stride aliasing and scalar tails), saturates both FMA ports
//! via 4×16 register-blocked `Q^T K` and `P V` microkernels, fuses online-softmax rescaling (`alpha`)
//! into `P V` accumulator loads, and writes back with an in-register 8×8 AVX2 transpose.

use std::arch::x86_64::*;

use super::cpu::{
    AREA_ATTN_SCRATCH, AreaTaskSpec, MAX_AREA_ATTN_TLS_ELEMS, Q_MACRO_MAX, exact_ieee_query_fallback,
};
use crate::model::attn_simd::{is_non_finite_avx2, online_softmax_row_avx2, with_tls_f32_scratch};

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
    let (vp_src, vp_dst) = (qkv_s.as_ptr(), v_panel.as_mut_ptr());
    for dp in 0..num_d16 {
        let panel_off = dp * kb * 16;
        for half in 0..2usize {
            let (d_off, h_off) = (dp * 16 + half * 8, half * 8);
            let valid = hd.saturating_sub(d_off).min(8);
            let mut j = 0usize;
            // SAFETY: `d_off + valid <= hd`, `j + 8 <= kb` in the SIMD loop, and `panel_off + jj * 16 + h_off + 8 <= num_d16 * kb * 16`.
            unsafe {
                if valid == 8 {
                    while j + 8 <= kb {
                        let mut rows = [_mm256_setzero_ps(); 8];
                        for (ri, slot) in rows.iter_mut().enumerate() {
                            *slot = _mm256_loadu_ps(vp_src.add(v_base + (d_off + ri) * n + k0 + j));
                        }
                        for (ci, col) in transpose8x8_ps(rows).into_iter().enumerate() {
                            _mm256_storeu_ps(vp_dst.add(panel_off + (j + ci) * 16 + h_off), col);
                        }
                        j += 8;
                    }
                }
                for jj in j..kb {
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

#[inline]
fn writeback_scalar(
    o_run: &[f32],
    d_range: std::ops::Range<usize>,
    q_range: std::ops::Range<usize>,
    hd_pad16: usize,
    q_macro_off: usize,
    accumulate: bool,
    out_rows: &mut [&mut [f32]],
) {
    for d in d_range {
        let row = &mut out_rows[d][q_macro_off..];
        for q in q_range.clone() {
            let v = o_run[q * hd_pad16 + d];
            if accumulate {
                row[q] += v;
            } else {
                row[q] = v;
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
        writeback_scalar(o_run, d0..d0 + 8, q0..qm, hd_pad16, q_macro_off, accumulate, out_rows);
        d0 += 8;
    }
    writeback_scalar(o_run, d0..hd, 0..qm, hd_pad16, q_macro_off, accumulate, out_rows);
}

#[derive(Clone, Copy)]
struct TaskGeom {
    s: AreaTaskSpec,
    num_d16: usize,
    hd_pad16: usize,
    bk: usize,
    bk_pad16_max: usize,
    q_macro: usize,
}

#[derive(Clone, Copy)]
struct KvBlock {
    kb: usize,
    num_j16: usize,
    kb_pad16: usize,
    first_block: bool,
}

struct QTileState<'a> {
    k_panel: &'a [f32],
    v_panel: &'a [f32],
    q_tile: &'a mut [f32],
    scores: &'a mut [f32],
    m_run: &'a mut [f32],
    sum_run: &'a mut [f32],
    o_run: &'a mut [f32],
    non_finite: &'a mut [bool; Q_MACRO_MAX],
    any_non_finite: &'a mut bool,
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn run_q_tile_avx2<const R: usize>(
    qkv_s: &[f32],
    g: TaskGeom,
    kv: KvBlock,
    q_macro_off: usize,
    q0: usize,
    st: &mut QTileState<'_>,
) {
    let qi_base = g.s.q_start + q_macro_off + q0;
    for d in 0..g.s.hd {
        let src = &qkv_s[g.s.q_base + d * g.s.n + qi_base..g.s.q_base + d * g.s.n + qi_base + R];
        st.q_tile[d * R..(d + 1) * R].copy_from_slice(src);
    }
    // SAFETY: AVX2+FMA enabled; slice sizes match `R`, `hd`, `num_j16`, `kb_pad16`.
    unsafe {
        qk_panel_avx2::<R>(
            &st.q_tile[..g.s.hd * R],
            &st.k_panel[..kv.kb_pad16 * g.s.hd],
            &mut st.scores[..R * kv.kb_pad16],
            g.s.hd,
            kv.num_j16,
            kv.kb_pad16,
        );
    }
    let mut alphas = [0.0f32; R];
    for (r, alpha_slot) in alphas.iter_mut().enumerate() {
        let row = &mut st.scores[r * kv.kb_pad16..r * kv.kb_pad16 + kv.kb];
        if st.non_finite[q0 + r] {
            row.fill(0.0);
            continue;
        }
        // SAFETY: AVX2+FMA enabled by target_feature on `run_q_tile_avx2`.
        match unsafe {
            online_softmax_row_avx2(
                row,
                g.s.scale,
                kv.first_block,
                &mut st.m_run[q0 + r],
                &mut st.sum_run[q0 + r],
            )
        } {
            Some(a) => *alpha_slot = a,
            None => {
                (st.non_finite[q0 + r], *st.any_non_finite) = (true, true);
                row.fill(0.0);
            }
        }
    }
    // SAFETY: AVX2+FMA enabled; slice sizes match `R`, `kb`, `kb_pad16`, `num_d16`, `hd_pad16`.
    unsafe {
        pv_panel_avx2::<R>(
            &st.scores[..R * kv.kb_pad16],
            &st.v_panel[..kv.kb * g.hd_pad16],
            &mut st.o_run[q0 * g.hd_pad16..(q0 + R) * g.hd_pad16],
            &alphas,
            kv.first_block,
            kv.kb,
            kv.kb_pad16,
            g.num_d16,
            g.hd_pad16,
        );
    }
}

/// AVX2+FMA L1-tiled online-softmax Area Self-Attention for one `(bi, hi, ai, q_start..q_start+q_len)` task.
pub(super) unsafe fn area_attn_task_avx2(qkv_s: &[f32], s: AreaTaskSpec, out_rows: &mut [&mut [f32]]) {
    let num_d16 = s.hd.div_ceil(16);
    let hd_pad16 = num_d16 * 16;
    let bk = (((4096 / s.hd.max(1)).clamp(32, 128)) & !15).min(s.l).max(1);
    let bk_pad16_max = bk.next_multiple_of(16);
    let q_macro = (((16_384 / hd_pad16).clamp(64, Q_MACRO_MAX)) & !7).min(s.q_len).max(1);
    let g = TaskGeom { s, num_d16, hd_pad16, bk, bk_pad16_max, q_macro };
    let scratch_len = bk_pad16_max * s.hd
        + bk * hd_pad16
        + BQ * bk_pad16_max
        + s.hd * BQ
        + 2 * q_macro
        + q_macro * hd_pad16;
    with_tls_f32_scratch(&AREA_ATTN_SCRATCH, scratch_len, MAX_AREA_ATTN_TLS_ELEMS, |scratch| {
        // SAFETY: caller verified `has_avx2_fma()`.
        unsafe { area_attn_task_avx2_inner(qkv_s, g, scratch, out_rows) };
    });
}

#[target_feature(enable = "avx2,fma")]
unsafe fn area_attn_task_avx2_inner(
    qkv_s: &[f32],
    g: TaskGeom,
    scratch: &mut [f32],
    out_rows: &mut [&mut [f32]],
) {
    let (k_panel, rest) = scratch.split_at_mut(g.bk_pad16_max * g.s.hd);
    let (v_panel, rest) = rest.split_at_mut(g.bk * g.hd_pad16);
    let (scores, rest) = rest.split_at_mut(BQ * g.bk_pad16_max);
    let (q_tile, rest) = rest.split_at_mut(g.s.hd * BQ);
    let (m_run, rest) = rest.split_at_mut(g.q_macro);
    let (sum_run, o_run) = rest.split_at_mut(g.q_macro);

    let mut q_macro_off = 0usize;
    while q_macro_off < g.s.q_len {
        let qm = (g.s.q_len - q_macro_off).min(g.q_macro);
        let mut non_finite = [false; Q_MACRO_MAX];
        let mut any_non_finite = false;

        let mut k0 = 0usize;
        while k0 < g.s.l {
            let kb = (g.s.l - k0).min(g.bk);
            let num_j16 = kb.div_ceil(16);
            let kb_pad16 = num_j16 * 16;
            let kv = KvBlock { kb, num_j16, kb_pad16, first_block: k0 == 0 };

            pack_k_panel(
                qkv_s,
                g.s.k_base,
                g.s.hd,
                g.s.n,
                k0,
                kb,
                num_j16,
                &mut k_panel[..kb_pad16 * g.s.hd],
            );
            // SAFETY: AVX2 enabled on this function; `v_panel` has length `>= kb * hd_pad16`.
            unsafe {
                pack_v_panel_avx2(
                    qkv_s,
                    g.s.v_base,
                    g.s.hd,
                    g.s.n,
                    k0,
                    kb,
                    g.num_d16,
                    &mut v_panel[..kb * g.hd_pad16],
                );
            }

            let mut st = QTileState {
                k_panel,
                v_panel,
                q_tile,
                scores,
                m_run,
                sum_run,
                o_run,
                non_finite: &mut non_finite,
                any_non_finite: &mut any_non_finite,
            };
            let mut q0 = 0usize;
            while q0 + BQ <= qm {
                // SAFETY: AVX2+FMA enabled; all scratch slices cover `BQ` rows.
                unsafe { run_q_tile_avx2::<BQ>(qkv_s, g, kv, q_macro_off, q0, &mut st) };
                q0 += BQ;
            }
            for q in q0..qm {
                // SAFETY: AVX2+FMA enabled; all scratch slices cover `1` row.
                unsafe { run_q_tile_avx2::<1>(qkv_s, g, kv, q_macro_off, q, &mut st) };
            }
            k0 += kb;
        }

        let exp_mask = _mm256_set1_epi32(0x7f80_0000u32 as i32);
        let o_ptr = o_run.as_mut_ptr();
        for q in 0..qm {
            if non_finite[q] {
                continue;
            }
            let inv = 1.0 / sum_run[q];
            if !inv.is_finite() {
                (non_finite[q], any_non_finite) = (true, true);
                continue;
            }
            let vinv = _mm256_set1_ps(inv);
            let mut nf = _mm256_setzero_si256();
            // SAFETY: AVX2 enabled; `hd_pad16` is a multiple of 16 and padding lanes are `0.0`.
            let nf_mask = unsafe {
                let row_ptr = o_ptr.add(q * g.hd_pad16);
                let mut d = 0usize;
                while d < g.hd_pad16 {
                    let v = _mm256_mul_ps(_mm256_loadu_ps(row_ptr.add(d)), vinv);
                    _mm256_storeu_ps(row_ptr.add(d), v);
                    nf = _mm256_or_si256(nf, is_non_finite_avx2(v, exp_mask));
                    d += 8;
                }
                _mm256_movemask_epi8(nf)
            };
            if nf_mask != 0 {
                (non_finite[q], any_non_finite) = (true, true);
            }
        }

        if !any_non_finite {
            // SAFETY: AVX2 enabled; `o_run` has `qm * hd_pad16` already-normalized floats.
            unsafe {
                writeback_o_avx2(
                    &o_run[..qm * g.hd_pad16],
                    qm,
                    g.s.hd,
                    g.hd_pad16,
                    q_macro_off,
                    g.s.accumulate,
                    out_rows,
                );
            }
        } else {
            for (q, &nf) in non_finite.iter().enumerate().take(qm) {
                let out_q = q_macro_off + q;
                if nf {
                    exact_ieee_query_fallback(qkv_s, g.s, g.s.q_start + out_q, out_q, out_rows);
                } else {
                    writeback_scalar(
                        o_run,
                        0..g.s.hd,
                        q..q + 1,
                        g.hd_pad16,
                        q_macro_off,
                        g.s.accumulate,
                        out_rows,
                    );
                }
            }
        }
        q_macro_off += qm;
    }
}
