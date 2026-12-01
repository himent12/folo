//! Fused L1-tiled AVX2+FMA multi-head attention (`Q^T K` -> scaled `softmax` -> `V @ A^T`) for CPU inference.
//!
//! Eliminates the `O(n²)` global `scores` buffer allocation and collapses all heads and sub-steps into a
//! single parallel pass over disjoint query tiles while staying bit-deterministic across thread counts.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use rayon::prelude::*;

use super::softmax_row_scaled_scalar;
#[cfg(target_arch = "x86_64")]
use super::{has_avx2_fma, hsum_avx2, softmax_row_scaled_avx2};

/// Compute multi-head scaled dot-product attention `O[b * heads, n, hd]` directly from packed
/// `qkv_s` (`[b, heads, 2*kd + hd, n]`) using L1-resident per-tile `scores` buffers.
///
/// Output layout is `[b * heads, n, hd]` (`o_bnhd.len() >= b * heads * n * hd`), so every query tile
/// `(bi, hi, q0..q1)` owns a disjoint mutable slice and executes in a single parallel dispatch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_attn_o_bnhd(
    qkv_s: &[f32],
    b: usize,
    heads: usize,
    kd: usize,
    hd: usize,
    n: usize,
    scale: f32,
    o_bnhd: &mut [f32],
) {
    let total_heads = b.checked_mul(heads).expect("fused_attn_o_bnhd: overflow");
    if total_heads == 0 || n == 0 || hd == 0 {
        return;
    }
    let qkv_ch = kd.checked_mul(2).and_then(|v| v.checked_add(hd)).expect("fused_attn_o_bnhd: overflow");
    let head_stride = qkv_ch.checked_mul(n).expect("fused_attn_o_bnhd: overflow");
    let batch_stride = heads.checked_mul(head_stride).expect("fused_attn_o_bnhd: overflow");
    let total_qkv = b.checked_mul(batch_stride).expect("fused_attn_o_bnhd: overflow");
    let total_out =
        total_heads.checked_mul(n).and_then(|v| v.checked_mul(hd)).expect("fused_attn_o_bnhd: overflow");
    assert!(qkv_s.len() >= total_qkv && o_bnhd.len() >= total_out, "fused_attn_o_bnhd: slice too short");
    let tile_q = if n <= 512 { 8 } else { 4 };

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_fma();

    let run_tile = |scores_buf: &mut Vec<f32>, hi_global: usize, q0: usize, dst_tile: &mut [f32]| {
        let base = (hi_global / heads) * batch_stride + (hi_global % heads) * head_stride;
        let (q, k, v) = (
            &qkv_s[base..base + kd * n],
            &qkv_s[base + kd * n..base + 2 * kd * n],
            &qkv_s[base + 2 * kd * n..base + (2 * kd + hd) * n],
        );
        let qb = dst_tile.len() / hd;
        let need = qb * n;
        if scores_buf.len() < need {
            scores_buf.resize(need, 0.0);
        }
        let scores = &mut scores_buf[..need];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: `avx2` and `fma` detected above; slice bounds verified by construction.
            unsafe { fused_attn_tile_avx2(q, k, v, kd, hd, n, q0, qb, scale, scores, dst_tile) };
            return;
        }
        fused_attn_tile_scalar(q, k, v, kd, hd, n, q0, qb, scale, scores, dst_tile);
    };

    let out_slice = &mut o_bnhd[..total_out];
    let work = total_heads.saturating_mul(n).saturating_mul(n).saturating_mul(kd + hd);
    if work >= 500_000 && n.is_multiple_of(tile_q) {
        let tph = n / tile_q;
        out_slice.par_chunks_exact_mut(tile_q * hd).enumerate().for_each_init(
            || Vec::with_capacity(tile_q * n),
            |buf, (idx, dst)| run_tile(buf, idx / tph, (idx % tph) * tile_q, dst),
        );
    } else if work >= 500_000 {
        let mut tiles = Vec::with_capacity(total_heads * n.div_ceil(tile_q));
        for (hi, ho) in out_slice.chunks_exact_mut(n * hd).enumerate() {
            for (ti, dst) in ho.chunks_mut(tile_q * hd).enumerate() {
                tiles.push((hi, ti * tile_q, dst));
            }
        }
        tiles.into_par_iter().for_each_init(
            || Vec::with_capacity(tile_q * n),
            |buf, (hi, q0, dst)| run_tile(buf, hi, q0, dst),
        );
    } else {
        let mut buf = Vec::with_capacity(tile_q * n);
        for (hi, ho) in out_slice.chunks_exact_mut(n * hd).enumerate() {
            for (ti, dst) in ho.chunks_mut(tile_q * hd).enumerate() {
                run_tile(&mut buf, hi, ti * tile_q, dst);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fused_attn_tile_scalar(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kd: usize,
    hd: usize,
    n: usize,
    q0: usize,
    qb: usize,
    scale: f32,
    scores: &mut [f32],
    dst_tile: &mut [f32],
) {
    scores.fill(0.0);
    for d in 0..kd {
        let q_row = &q[d * n..(d + 1) * n];
        let k_row = &k[d * n..(d + 1) * n];
        for r in 0..qb {
            let qv = q_row[q0 + r];
            let s_row = &mut scores[r * n..(r + 1) * n];
            for j in 0..n {
                s_row[j] += qv * k_row[j];
            }
        }
    }
    for r in 0..qb {
        softmax_row_scaled_scalar(&mut scores[r * n..(r + 1) * n], scale);
    }
    for r in 0..qb {
        let s_row = &scores[r * n..(r + 1) * n];
        let dst_row = &mut dst_tile[r * hd..(r + 1) * hd];
        for d in 0..hd {
            let v_row = &v[d * n..(d + 1) * n];
            let mut acc = 0.0f32;
            for j in 0..n {
                acc += s_row[j] * v_row[j];
            }
            dst_row[d] = acc;
        }
    }
}

/// `R`-row × 16-column register-blocked `Q^T @ K` kernel (monomorphized for `R = 4` and `R = 1`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn qk_rows_avx2<const R: usize>(
    qp: *const f32,
    kp: *const f32,
    sp: *mut f32,
    kd: usize,
    n: usize,
    q0: usize,
    r0: usize,
) {
    let mut j = 0usize;
    // SAFETY: caller guarantees `r0 + R <= qb`, `q0 + r0 + R <= n`, and `scores`/`q`/`k` bounds.
    unsafe {
        while j + 16 <= n {
            let (mut a0, mut a1) = ([_mm256_setzero_ps(); R], [_mm256_setzero_ps(); R]);
            for d in 0..kd {
                let dn = d * n;
                let k_ptr = kp.add(dn + j);
                let (k0, k1) = (_mm256_loadu_ps(k_ptr), _mm256_loadu_ps(k_ptr.add(8)));
                let q_row = qp.add(dn + q0 + r0);
                for ri in 0..R {
                    let qv = _mm256_set1_ps(*q_row.add(ri));
                    a0[ri] = _mm256_fmadd_ps(qv, k0, a0[ri]);
                    a1[ri] = _mm256_fmadd_ps(qv, k1, a1[ri]);
                }
            }
            for ri in 0..R {
                _mm256_storeu_ps(sp.add((r0 + ri) * n + j), a0[ri]);
                _mm256_storeu_ps(sp.add((r0 + ri) * n + j + 8), a1[ri]);
            }
            j += 16;
        }
        while j + 8 <= n {
            let mut a0 = [_mm256_setzero_ps(); R];
            for d in 0..kd {
                let dn = d * n;
                let k0 = _mm256_loadu_ps(kp.add(dn + j));
                let q_row = qp.add(dn + q0 + r0);
                for ri in 0..R {
                    a0[ri] = _mm256_fmadd_ps(_mm256_set1_ps(*q_row.add(ri)), k0, a0[ri]);
                }
            }
            for ri in 0..R {
                _mm256_storeu_ps(sp.add((r0 + ri) * n + j), a0[ri]);
            }
            j += 8;
        }
        for jj in j..n {
            let mut t = [0.0f32; R];
            for d in 0..kd {
                let dn = d * n;
                let kv = *kp.add(dn + jj);
                let q_row = qp.add(dn + q0 + r0);
                for ri in 0..R {
                    t[ri] = (*q_row.add(ri)).mul_add(kv, t[ri]);
                }
            }
            for (ri, &tv) in t.iter().enumerate() {
                *sp.add((r0 + ri) * n + jj) = tv;
            }
        }
    }
}

/// `R`-row × `C`-channel register-blocked `scores @ V^T` dot-product kernel (monomorphized for `(4,2)`, `(4,1)`,
/// `(1,4)`, `(1,1)`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn sv_block_avx2<const R: usize, const C: usize>(
    sp: *const f32,
    vp: *const f32,
    dp: *mut f32,
    hd: usize,
    n: usize,
    r0: usize,
    d0: usize,
) {
    // SAFETY: caller guarantees `r0 + R <= qb`, `d0 + C <= hd`, and `scores`/`v`/`dst_tile` bounds.
    unsafe {
        let mut sps = [sp; R];
        for (ri, slot) in sps.iter_mut().enumerate() {
            *slot = sp.add((r0 + ri) * n);
        }
        let mut vps = [vp; C];
        for (ci, slot) in vps.iter_mut().enumerate() {
            *slot = vp.add((d0 + ci) * n);
        }
        let mut acc = [[_mm256_setzero_ps(); R]; C];
        let mut j = 0usize;
        while j + 8 <= n {
            let mut vs = [_mm256_setzero_ps(); C];
            for ci in 0..C {
                vs[ci] = _mm256_loadu_ps(vps[ci].add(j));
            }
            for ri in 0..R {
                let sr = _mm256_loadu_ps(sps[ri].add(j));
                for ci in 0..C {
                    acc[ci][ri] = _mm256_fmadd_ps(sr, vs[ci], acc[ci][ri]);
                }
            }
            j += 8;
        }
        let mut t = [[0.0f32; R]; C];
        for ci in 0..C {
            for ri in 0..R {
                t[ci][ri] = hsum_avx2(acc[ci][ri]);
            }
        }
        for jj in j..n {
            let mut vs = [0.0f32; C];
            for ci in 0..C {
                vs[ci] = *vps[ci].add(jj);
            }
            for ri in 0..R {
                let sr = *sps[ri].add(jj);
                for ci in 0..C {
                    t[ci][ri] = sr.mul_add(vs[ci], t[ci][ri]);
                }
            }
        }
        for ri in 0..R {
            for ci in 0..C {
                *dp.add((r0 + ri) * hd + d0 + ci) = t[ci][ri];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_attn_tile_avx2(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kd: usize,
    hd: usize,
    n: usize,
    q0: usize,
    qb: usize,
    scale: f32,
    scores: &mut [f32],
    dst_tile: &mut [f32],
) {
    let (qp, kp, vp, sp, dp) =
        (q.as_ptr(), k.as_ptr(), v.as_ptr(), scores.as_mut_ptr(), dst_tile.as_mut_ptr());

    // 1. scores[qb, n] = Q[:, q0..q0+qb]^T @ K[:, 0..n]
    let mut r0 = 0usize;
    while r0 + 4 <= qb {
        // SAFETY: `r0 + 4 <= qb`, `q0 + r0 + 4 <= n`.
        unsafe { qk_rows_avx2::<4>(qp, kp, sp, kd, n, q0, r0) };
        r0 += 4;
    }
    for r in r0..qb {
        // SAFETY: `r < qb`, `q0 + r < n`.
        unsafe { qk_rows_avx2::<1>(qp, kp, sp, kd, n, q0, r) };
    }

    // 2. In-L1 scaled softmax over the `qb` score rows.
    for r in 0..qb {
        // SAFETY: `avx2` + `fma` enabled on this function.
        unsafe { softmax_row_scaled_avx2(&mut scores[r * n..(r + 1) * n], scale) };
    }

    // Re-derive a fresh read pointer after mutable softmax borrows of `scores` (Stacked Borrows soundness).
    let sp = scores.as_ptr();

    // 3. dst_tile[qb, hd] = scores[qb, n] @ V[hd, n]^T
    let mut r0 = 0usize;
    while r0 + 4 <= qb {
        let mut d = 0usize;
        while d + 2 <= hd {
            // SAFETY: `r0 + 4 <= qb`, `d + 2 <= hd`.
            unsafe { sv_block_avx2::<4, 2>(sp, vp, dp, hd, n, r0, d) };
            d += 2;
        }
        if d < hd {
            // SAFETY: `r0 + 4 <= qb`, `d < hd`.
            unsafe { sv_block_avx2::<4, 1>(sp, vp, dp, hd, n, r0, d) };
        }
        r0 += 4;
    }
    for r in r0..qb {
        let mut d = 0usize;
        while d + 4 <= hd {
            // SAFETY: `r < qb`, `d + 4 <= hd`.
            unsafe { sv_block_avx2::<1, 4>(sp, vp, dp, hd, n, r, d) };
            d += 4;
        }
        while d < hd {
            // SAFETY: `r < qb`, `d < hd`.
            unsafe { sv_block_avx2::<1, 1>(sp, vp, dp, hd, n, r, d) };
            d += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_attn_matches_ieee_reference_even_and_odd_shapes() {
        for &(b, heads, kd, hd, n) in &[(1, 2, 32, 64, 400), (2, 3, 13, 19, 37)] {
            let head_stride = (2 * kd + hd) * n;
            let qkv: Vec<f32> = (0..b * heads * head_stride)
                .map(|i| ((i as f32 * 0.17).sin() * 0.8) + ((i as f32 * 0.03).cos() * 0.3))
                .collect();
            let scale = (kd as f64).powf(-0.5) as f32;
            let mut got = vec![0.0f32; b * heads * n * hd];
            fused_attn_o_bnhd(&qkv, b, heads, kd, hd, n, scale, &mut got);

            // Reference in f64 per (bi, hi).
            for bi in 0..b {
                for hi in 0..heads {
                    let base = (bi * heads + hi) * head_stride;
                    let q = &qkv[base..base + kd * n];
                    let k = &qkv[base + kd * n..base + 2 * kd * n];
                    let v = &qkv[base + 2 * kd * n..base + (2 * kd + hd) * n];
                    let out_head = &got[(bi * heads + hi) * n * hd..(bi * heads + hi + 1) * n * hd];
                    for i in 0..n {
                        let mut row = vec![0.0f64; n];
                        let mut mx = f64::NEG_INFINITY;
                        for j in 0..n {
                            let mut s = 0.0f64;
                            for d in 0..kd {
                                s += f64::from(q[d * n + i]) * f64::from(k[d * n + j]);
                            }
                            let sv = s * f64::from(scale);
                            row[j] = sv;
                            mx = mx.max(sv);
                        }
                        let mut sum = 0.0f64;
                        for r in &mut row {
                            *r = (*r - mx).exp();
                            sum += *r;
                        }
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for j in 0..n {
                                acc += (row[j] / sum) * f64::from(v[d * n + j]);
                            }
                            let g = out_head[i * hd + d];
                            assert!(
                                (f64::from(g) - acc).abs() < 1e-4,
                                "shape ({b},{heads},{kd},{hd},{n}) bi={bi} hi={hi} i={i} d={d}: got {g} want {acc}"
                            );
                        }
                    }
                }
            }
        }
    }
}
