//! Slice-level AVX2/FMA and portable scalar kernels for 2-D RoPE and fused QKV + QK-RMSNorm + 2-D RoPE.
//!
//! `rope2d` uses non-FMA AVX2 arithmetic (`a * c - b * s`, `a * s + b * c`, with IEEE sign-bit flip for
//! inverse) so its output is bit-for-bit identical to the scalar formula across finite values, signed zeros,
//! and infinities (and propagates NaNs consistently). Fused QKV forward and backward kernels share one
//! deterministic reduction order per head and preserve `f64`-rescaled extreme-magnitude RMSNorm handling on
//! the cold path.

use crate::cpu::elementwise::SendPtr;
#[cfg(target_arch = "x86_64")]
use crate::cpu::{has_avx2, has_avx2_fma};

/// Contiguous `F32` 2-D RoPE cosine/sine tables for grid `[gh, gw]` with per-axis width `q = head_dim / 4`.
#[derive(Clone, Copy)]
pub(super) struct RopeTables<'a> {
    pub ch: &'a [f32],
    pub sh: &'a [f32],
    pub cw: &'a [f32],
    pub sw: &'a [f32],
    pub gh: usize,
    pub gw: usize,
    pub q: usize,
}

/// Pre-sliced per-token 2-D RoPE `(cos_h, sin_h, cos_w, sin_w)` rows of length `q = head_dim / 4`.
#[derive(Clone, Copy)]
pub(super) struct RopeRow<'a> {
    pub ch: &'a [f32],
    pub sh: &'a [f32],
    pub cw: &'a [f32],
    pub sw: &'a [f32],
    pub q: usize,
}

/// Output pointers for a fused QKV forward pass over `[B, H, N, hd]` (plus optional `[2, B, H, N]` rstd).
#[derive(Clone, Copy)]
pub(super) struct QkvFwdOut {
    pub qo: SendPtr<f32>,
    pub ko: SendPtr<f32>,
    pub vo: SendPtr<f32>,
    pub rstd_q: Option<SendPtr<f32>>,
    pub rstd_k: Option<SendPtr<f32>>,
}

/// Optional per-head RMSNorm weights, epsilons, and 2-D RoPE tables for fused QKV forward/backward.
#[derive(Clone, Copy)]
pub(super) struct QkvKernelCfg<'a> {
    pub qk_norm: bool,
    pub wq: Option<&'a [f32]>,
    pub wk: Option<&'a [f32]>,
    pub eps_q: f32,
    pub eps_k: f32,
    pub rope: Option<RopeTables<'a>>,
}

// ---------- Scalar building blocks & extreme-magnitude cold path ----------

#[inline(always)]
pub(super) fn rotate_2d_head_scalar<const INV: bool>(
    src: &[f32],
    dst: &mut [f32],
    q: usize,
    ch_r: &[f32],
    sh_r: &[f32],
    cw_r: &[f32],
    sw_r: &[f32],
) {
    for j in 0..q {
        let (a, b, c) = (src[j], src[q + j], ch_r[j]);
        let s = if INV { -sh_r[j] } else { sh_r[j] };
        dst[j] = a * c - b * s;
        dst[q + j] = a * s + b * c;
        let (a, b, c) = (src[2 * q + j], src[3 * q + j], cw_r[j]);
        let s = if INV { -sw_r[j] } else { sw_r[j] };
        dst[2 * q + j] = a * c - b * s;
        dst[3 * q + j] = a * s + b * c;
    }
}

/// Cold-path `f64`-rescaled RMS statistic when `f32` sum-of-squares overflows, underflows near `eps == 0`,
/// or encounters non-finite inputs. Matches the reference `rms_rstd_cpu` formula on every IEEE-754 edge case.
#[cold]
fn rms_rstd_cold(xs: &[f32], eps: f32) -> (f32, f32, f32) {
    let (mut sq, mut amax) = (0.0f32, 0.0f32);
    for &v in xs {
        sq += v * v;
        amax = amax.max(v.abs());
    }
    let (ms, eps_sqrt) = (sq / (xs.len() as f32), eps.sqrt());
    if !sq.is_nan() && (sq.is_infinite() || (ms < 1e-30 && eps < 1e-30)) && amax > 0.0 && amax.is_finite() {
        let s = amax.max(eps_sqrt) as f64;
        let usq: f64 = xs.iter().map(|&v| ((v as f64) / s).powi(2)).sum();
        let es = (eps_sqrt as f64) / s;
        let inv_rms_s = (1.0 / (usq / (xs.len() as f64) + es * es).sqrt()) as f32;
        return (((inv_rms_s as f64) / s) as f32, (1.0 / s) as f32, inv_rms_s);
    }
    (1.0 / (ms + eps).sqrt(), 0.0, 0.0)
}

#[cold]
pub(super) fn norm_head_cold(
    src: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    eps: f32,
    rope_rows: Option<RopeRow<'_>>,
) -> f32 {
    let (r, si, ir) = rms_rstd_cold(src, eps);
    let scale = |j: usize| {
        let xh = if si == 0.0 { src[j] * r } else { (src[j] * si) * ir };
        w.map_or(xh, |wv| xh * wv[j])
    };
    if let Some(rr) = rope_rows {
        let q = rr.q;
        for j in 0..q {
            let (a, b, c, s) = (scale(j), scale(q + j), rr.ch[j], rr.sh[j]);
            dst[j] = a * c - b * s;
            dst[q + j] = a * s + b * c;
            let (a, b, c, s) = (scale(2 * q + j), scale(3 * q + j), rr.cw[j], rr.sw[j]);
            dst[2 * q + j] = a * c - b * s;
            dst[3 * q + j] = a * s + b * c;
        }
    } else {
        for (j, out) in dst.iter_mut().enumerate() {
            *out = scale(j);
        }
    }
    r
}

#[inline]
fn norm_head_scalar(
    src: &[f32],
    dst: &mut [f32],
    w: Option<&[f32]>,
    eps: f32,
    rope_rows: Option<RopeRow<'_>>,
) -> f32 {
    let mut sq = 0.0f32;
    for &v in src {
        sq += v * v;
    }
    let ms = sq / (src.len() as f32);
    if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
        return norm_head_cold(src, dst, w, eps, rope_rows);
    }
    let r = 1.0 / (ms + eps).sqrt();
    let scale = |j: usize| {
        let xh = src[j] * r;
        w.map_or(xh, |wv| xh * wv[j])
    };
    if let Some(rr) = rope_rows {
        let q = rr.q;
        for j in 0..q {
            let (a, b, c, s) = (scale(j), scale(q + j), rr.ch[j], rr.sh[j]);
            dst[j] = a * c - b * s;
            dst[q + j] = a * s + b * c;
            let (a, b, c, s) = (scale(2 * q + j), scale(3 * q + j), rr.cw[j], rr.sw[j]);
            dst[2 * q + j] = a * c - b * s;
            dst[3 * q + j] = a * s + b * c;
        }
    } else {
        for (j, out) in dst.iter_mut().enumerate() {
            *out = scale(j);
        }
    }
    r
}

// ---------- Dispatching slice drivers called by `mod.rs` ----------

/// Apply 2-D RoPE (forward or inverse) to `row_count` contiguous `[gw, d]` spatial rows starting at `row0`.
pub(super) fn rope2d_rows(
    src: &[f32],
    dst: &mut [f32],
    tabs: &RopeTables<'_>,
    row0: usize,
    row_count: usize,
    d: usize,
    inverse: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: AVX2 detected above; slice dimensions validated by caller.
        unsafe {
            if inverse {
                super::avx2::rope2d_rows_avx2::<true>(src, dst, tabs, row0, row_count, d);
            } else {
                super::avx2::rope2d_rows_avx2::<false>(src, dst, tabs, row0, row_count, d);
            }
        }
        return;
    }
    let (gh, gw, q) = (tabs.gh, tabs.gw, tabs.q);
    let row_len = gw * d;
    for r in 0..row_count {
        let yi = (row0 + r) % gh;
        let (ch_r, sh_r) = (&tabs.ch[yi * q..(yi + 1) * q], &tabs.sh[yi * q..(yi + 1) * q]);
        let src_row = &src[r * row_len..(r + 1) * row_len];
        let dst_row = &mut dst[r * row_len..(r + 1) * row_len];
        for xi in 0..gw {
            let off = xi * d;
            let (cw_r, sw_r) = (&tabs.cw[xi * q..(xi + 1) * q], &tabs.sw[xi * q..(xi + 1) * q]);
            if inverse {
                rotate_2d_head_scalar::<true>(
                    &src_row[off..off + d],
                    &mut dst_row[off..off + d],
                    q,
                    ch_r,
                    sh_r,
                    cw_r,
                    sw_r,
                );
            } else {
                rotate_2d_head_scalar::<false>(
                    &src_row[off..off + d],
                    &mut dst_row[off..off + d],
                    q,
                    ch_r,
                    sh_r,
                    cw_r,
                    sw_r,
                );
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn process_qk_head_fwd(
    src: &[f32],
    dst: &mut [f32],
    qk_norm: bool,
    w: Option<&[f32]>,
    eps: f32,
    rope_rows: Option<RopeRow<'_>>,
    #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) -> f32 {
    if qk_norm {
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            // SAFETY: AVX2+FMA detected by caller; lengths validated by caller.
            return unsafe { super::avx2::norm_head_avx2(src, dst, w, eps, rope_rows) };
        }
        return norm_head_scalar(src, dst, w, eps, rope_rows);
    }
    if let Some(rr) = rope_rows {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && rr.q >= 4 {
            // SAFETY: AVX2 detected by caller; lengths validated by caller.
            unsafe { super::avx2::rotate_2d_head_avx2::<false>(src, dst, rr.q, rr.ch, rr.sh, rr.cw, rr.sw) };
            return 0.0;
        }
        rotate_2d_head_scalar::<false>(src, dst, rr.q, rr.ch, rr.sh, rr.cw, rr.sw);
    } else {
        dst.copy_from_slice(src);
    }
    0.0
}

/// Process tokens `n0..n1` of batch `bi` from contiguous `[B, N, 3*D]` `xs` into disjoint BHND outputs.
///
/// # Safety
/// Every concurrent caller must own a disjoint `(bi, n0..n1)` token range across all `QkvFwdOut` buffers.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn qkv_fwd_tile(
    xs: &[f32],
    out: QkvFwdOut,
    cfg: &QkvKernelCfg<'_>,
    bi: usize,
    n0: usize,
    n1: usize,
    n: usize,
    h: usize,
    hd: usize,
) {
    let d = h * hd;
    #[cfg(target_arch = "x86_64")]
    let (use_avx2_fma, use_avx2) = (has_avx2_fma(), has_avx2());

    // Process up to 8 heads per mini-block so active output write streams stay bounded (<= 24) while
    // keeping each token's packed `[3*D]` QKV slice and RoPE rows hot in L1.
    let run_span = |h0: usize, h1: usize, t0: usize, t1: usize| {
        for ni in t0..t1 {
            let row = (bi * n + ni) * (3 * d);
            let rope_rows = cfg.rope.map(|rt| {
                let (yi, xi, q) = (ni / rt.gw, ni % rt.gw, rt.q);
                RopeRow {
                    ch: &rt.ch[yi * q..(yi + 1) * q],
                    sh: &rt.sh[yi * q..(yi + 1) * q],
                    cw: &rt.cw[xi * q..(xi + 1) * q],
                    sw: &rt.sw[xi * q..(xi + 1) * q],
                    q,
                }
            });
            for hi in h0..h1 {
                let qs = &xs[row + hi * hd..row + (hi + 1) * hd];
                let ks = &xs[row + d + hi * hd..row + d + (hi + 1) * hd];
                let vs = &xs[row + 2 * d + hi * hd..row + 2 * d + (hi + 1) * hd];
                let head_tok = (bi * h + hi) * n + ni;
                let out_off = head_tok * hd;
                // SAFETY: caller guarantees `(bi, n0..n1)` is disjoint across concurrent tasks.
                let (qd, kd, vd) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(out.qo.ptr().add(out_off), hd),
                        std::slice::from_raw_parts_mut(out.ko.ptr().add(out_off), hd),
                        std::slice::from_raw_parts_mut(out.vo.ptr().add(out_off), hd),
                    )
                };
                vd.copy_from_slice(vs);
                let rq = process_qk_head_fwd(
                    qs,
                    qd,
                    cfg.qk_norm,
                    cfg.wq,
                    cfg.eps_q,
                    rope_rows,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2_fma,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2,
                );
                let rk = process_qk_head_fwd(
                    ks,
                    kd,
                    cfg.qk_norm,
                    cfg.wk,
                    cfg.eps_k,
                    rope_rows,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2_fma,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2,
                );
                if let (Some(rq_p), Some(rk_p)) = (out.rstd_q, out.rstd_k) {
                    // SAFETY: `head_tok` is unique to `(bi, hi, ni)` within this task's disjoint `n0..n1`.
                    unsafe {
                        *rq_p.ptr().add(head_tok) = rq;
                        *rk_p.ptr().add(head_tok) = rk;
                    }
                }
            }
        }
    };

    if h <= 8 {
        run_span(0, h, n0, n1);
    } else {
        let mut t0 = n0;
        while t0 < n1 {
            let t1 = (t0 + 4).min(n1);
            let mut h0 = 0;
            while h0 < h {
                let h1 = (h0 + 8).min(h);
                run_span(h0, h1, t0, t1);
                h0 = h1;
            }
            t0 = t1;
        }
    }
}

fn rms_bwd_head_scalar(
    x: &[f32],
    gp: &[f32],
    w: Option<&[f32]>,
    r: f32,
    dx: Option<&mut [f32]>,
    mut dw: Option<&mut [f32]>,
) {
    let hd = x.len();
    if let Some(dx_s) = dx {
        let mut dot = 0.0f32;
        for j in 0..hd {
            let xh = x[j] * r;
            let gw = w.map_or(gp[j], |wv| gp[j] * wv[j]);
            dot += gw * xh;
        }
        let c2 = dot / (hd as f32);
        for j in 0..hd {
            let xh = x[j] * r;
            let gv = gp[j];
            let gw = w.map_or(gv, |wv| gv * wv[j]);
            dx_s[j] = r * (gw - xh * c2);
            if let Some(dw_s) = dw.as_deref_mut() {
                dw_s[j] += gv * xh;
            }
        }
    } else if let Some(dw_s) = dw {
        for j in 0..hd {
            dw_s[j] += gp[j] * (x[j] * r);
        }
    }
}

/// Fused backward over global tokens `tok0..tok1` (`0..B*N`), writing disjoint `dqkv` rows and accumulating
/// into block-private `dw_q` / `dw_k` buffers.
///
/// When `cfg.rope.is_some() && cfg.qk_norm && hd > 256`, the caller must supply a pre-allocated `gp_scratch`
/// slice of length `>= hd` so no heap allocation occurs while a storage read guard is held.
#[allow(clippy::too_many_arguments)]
pub(super) fn qkv_bwd_block(
    qkv: &[f32],
    grads: [Option<&[f32]>; 3],
    rstd_qk: Option<&[f32]>,
    cfg: &QkvKernelCfg<'_>,
    mut dqkv_block: Option<&mut [f32]>,
    mut dw_q: Option<&mut [f32]>,
    mut dw_k: Option<&mut [f32]>,
    gp_scratch: &mut [f32],
    tok0: usize,
    tok1: usize,
    b: usize,
    n: usize,
    h: usize,
    hd: usize,
) {
    let (d, m) = (h * hd, b * h * n);
    #[cfg(target_arch = "x86_64")]
    let (use_avx2_fma, use_avx2) = (has_avx2_fma(), has_avx2());
    let mut stack_gp = [0.0f32; 256];
    debug_assert!(!(cfg.rope.is_some() && cfg.qk_norm && hd > 256) || gp_scratch.len() >= hd);

    for (local_t, tok) in (tok0..tok1).enumerate() {
        let (bi, ni) = (tok / n, tok % n);
        let row_qkv = tok * (3 * d);
        let dqkv_row = dqkv_block.as_deref_mut().map(|s| &mut s[local_t * (3 * d)..(local_t + 1) * (3 * d)]);
        let rope_rows = cfg.rope.map(|rt| {
            let (yi, xi, q) = (ni / rt.gw, ni % rt.gw, rt.q);
            RopeRow {
                ch: &rt.ch[yi * q..(yi + 1) * q],
                sh: &rt.sh[yi * q..(yi + 1) * q],
                cw: &rt.cw[xi * q..(xi + 1) * q],
                sw: &rt.sw[xi * q..(xi + 1) * q],
                q,
            }
        });

        let (dq_part, dk_part, dv_part) = match dqkv_row {
            Some(row) => {
                let (q_s, rest) = row.split_at_mut(d);
                let (k_s, v_s) = rest.split_at_mut(d);
                (Some(q_s), Some(k_s), Some(v_s))
            }
            None => (None, None, None),
        };

        for (idx, g_opt, w_opt, dx_part, mut dw_part) in [
            (0usize, grads[0], cfg.wq, dq_part, dw_q.as_deref_mut()),
            (1usize, grads[1], cfg.wk, dk_part, dw_k.as_deref_mut()),
        ] {
            let Some(g_all) = g_opt else {
                if let Some(dx_s) = dx_part {
                    dx_s.fill(0.0);
                }
                continue;
            };
            if dx_part.is_none() && dw_part.is_none() {
                continue;
            }
            let rstd_base = idx * m;
            let mut dx_part = dx_part;
            for hi in 0..h {
                let head_tok = (bi * h + hi) * n + ni;
                let g_head = &g_all[head_tok * hd..(head_tok + 1) * hd];
                let dx_head = dx_part.as_deref_mut().map(|s| &mut s[hi * hd..(hi + 1) * hd]);
                if !cfg.qk_norm {
                    if let Some(dx_h) = dx_head {
                        if let Some(rr) = rope_rows {
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 && rr.q >= 4 {
                                // SAFETY: AVX2 detected above; slice bounds validated.
                                unsafe {
                                    super::avx2::rotate_2d_head_avx2::<true>(
                                        g_head, dx_h, rr.q, rr.ch, rr.sh, rr.cw, rr.sw,
                                    );
                                }
                                continue;
                            }
                            rotate_2d_head_scalar::<true>(g_head, dx_h, rr.q, rr.ch, rr.sh, rr.cw, rr.sw);
                        } else {
                            dx_h.copy_from_slice(g_head);
                        }
                    }
                    continue;
                }

                let gp: &[f32] = if let Some(rr) = rope_rows {
                    let buf: &mut [f32] = if hd <= 256 { &mut stack_gp[..hd] } else { &mut gp_scratch[..hd] };
                    #[cfg(target_arch = "x86_64")]
                    let done_simd = if use_avx2 && rr.q >= 4 {
                        // SAFETY: AVX2 detected above; slice bounds validated.
                        unsafe {
                            super::avx2::rotate_2d_head_avx2::<true>(
                                g_head, buf, rr.q, rr.ch, rr.sh, rr.cw, rr.sw,
                            );
                        }
                        true
                    } else {
                        false
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let done_simd = false;
                    if !done_simd {
                        rotate_2d_head_scalar::<true>(g_head, buf, rr.q, rr.ch, rr.sh, rr.cw, rr.sw);
                    }
                    buf
                } else {
                    g_head
                };

                let x_head = &qkv[row_qkv + idx * d + hi * hd..row_qkv + idx * d + (hi + 1) * hd];
                let r = rstd_qk.expect("rstd_qk")[rstd_base + head_tok];
                #[cfg(target_arch = "x86_64")]
                if use_avx2_fma {
                    // SAFETY: AVX2+FMA detected above; slice lengths all equal `hd`.
                    unsafe {
                        super::avx2::rms_bwd_head_avx2(x_head, gp, w_opt, r, dx_head, dw_part.as_deref_mut());
                    }
                    continue;
                }
                rms_bwd_head_scalar(x_head, gp, w_opt, r, dx_head, dw_part.as_deref_mut());
            }
        }

        if let Some(dv_s) = dv_part {
            if let Some(g_v) = grads[2] {
                for hi in 0..h {
                    let head_tok = (bi * h + hi) * n + ni;
                    dv_s[hi * hd..(hi + 1) * hd].copy_from_slice(&g_v[head_tok * hd..(head_tok + 1) * hd]);
                }
            } else {
                dv_s.fill(0.0);
            }
        }
    }
}
