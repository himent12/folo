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

impl<'a> RopeTables<'a> {
    #[inline(always)]
    fn row(&self, ni: usize) -> RopeRow<'a> {
        let (yi, xi, q) = (ni / self.gw, ni % self.gw, self.q);
        RopeRow {
            ch: &self.ch[yi * q..(yi + 1) * q],
            sh: &self.sh[yi * q..(yi + 1) * q],
            cw: &self.cw[xi * q..(xi + 1) * q],
            sw: &self.sw[xi * q..(xi + 1) * q],
            q,
        }
    }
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

#[derive(Clone, Copy)]
struct Isa {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    #[cfg(target_arch = "x86_64")]
    fma: bool,
}

impl Isa {
    #[inline(always)]
    fn detect() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            avx2: has_avx2(),
            #[cfg(target_arch = "x86_64")]
            fma: has_avx2_fma(),
        }
    }
}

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
        for (o0, o1, c, s) in [(j, q + j, ch_r[j], sh_r[j]), (2 * q + j, 3 * q + j, cw_r[j], sw_r[j])] {
            let (a, b, s) = (src[o0], src[o1], if INV { -s } else { s });
            (dst[o0], dst[o1]) = (a * c - b * s, a * s + b * c);
        }
    }
}

/// Cold-path `f64`-rescaled RMS statistic when `f32` sum-of-squares overflows, underflows near `eps == 0`,
/// or encounters non-finite inputs. Matches the reference `rms_rstd_cpu` formula on every IEEE-754 edge case.
#[cold]
fn rms_rstd_cold(xs: &[f32], eps: f32) -> (f32, f32, f32) {
    let (sq, amax) = xs.iter().fold((0.0f32, 0.0f32), |(sq, am), &v| (sq + v * v, am.max(v.abs())));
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

#[inline(always)]
fn apply_scale_rope(dst: &mut [f32], rope_rows: Option<RopeRow<'_>>, scale: impl Fn(usize) -> f32) {
    if let Some(rr) = rope_rows {
        let q = rr.q;
        for j in 0..q {
            for (o0, o1, c, s) in [(j, q + j, rr.ch[j], rr.sh[j]), (2 * q + j, 3 * q + j, rr.cw[j], rr.sw[j])]
            {
                let (a, b) = (scale(o0), scale(o1));
                (dst[o0], dst[o1]) = (a * c - b * s, a * s + b * c);
            }
        }
    } else {
        dst.iter_mut().enumerate().for_each(|(j, out)| *out = scale(j));
    }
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
    apply_scale_rope(dst, rope_rows, |j| {
        let xh = if si == 0.0 { src[j] * r } else { (src[j] * si) * ir };
        w.map_or(xh, |wv| xh * wv[j])
    });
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
    let sq: f32 = src.iter().map(|&v| v * v).sum();
    let ms = sq / (src.len() as f32);
    if !sq.is_finite() || (ms < 1e-30 && eps < 1e-30) {
        return norm_head_cold(src, dst, w, eps, rope_rows);
    }
    let r = 1.0 / (ms + eps).sqrt();
    apply_scale_rope(dst, rope_rows, |j| w.map_or(src[j] * r, |wv| (src[j] * r) * wv[j]));
    r
}

#[inline(always)]
fn rotate_2d_head<const INV: bool>(src: &[f32], dst: &mut [f32], rr: RopeRow<'_>, isa: Isa) {
    #[cfg(target_arch = "x86_64")]
    if isa.avx2 && rr.q >= 4 {
        // SAFETY: AVX2 detected by caller; slice bounds validated by caller.
        unsafe { super::avx2::rotate_2d_head_avx2::<INV>(src, dst, rr.q, rr.ch, rr.sh, rr.cw, rr.sw) };
        return;
    }
    let _ = isa;
    rotate_2d_head_scalar::<INV>(src, dst, rr.q, rr.ch, rr.sh, rr.cw, rr.sw);
}

#[inline(always)]
fn rope2d_rows_scalar<const INV: bool>(
    src: &[f32],
    dst: &mut [f32],
    tabs: &RopeTables<'_>,
    row0: usize,
    row_count: usize,
    d: usize,
) {
    let ((gh, gw, q), row_len) = ((tabs.gh, tabs.gw, tabs.q), tabs.gw * d);
    for r in 0..row_count {
        let yi = (row0 + r) % gh;
        let (ch_r, sh_r) = (&tabs.ch[yi * q..(yi + 1) * q], &tabs.sh[yi * q..(yi + 1) * q]);
        let (src_row, dst_row) =
            (&src[r * row_len..(r + 1) * row_len], &mut dst[r * row_len..(r + 1) * row_len]);
        for xi in 0..gw {
            let (off, cw_r, sw_r) = (xi * d, &tabs.cw[xi * q..(xi + 1) * q], &tabs.sw[xi * q..(xi + 1) * q]);
            rotate_2d_head_scalar::<INV>(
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
    if inverse {
        rope2d_rows_scalar::<true>(src, dst, tabs, row0, row_count, d);
    } else {
        rope2d_rows_scalar::<false>(src, dst, tabs, row0, row_count, d);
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
    isa: Isa,
) -> f32 {
    if qk_norm {
        #[cfg(target_arch = "x86_64")]
        if isa.fma {
            // SAFETY: AVX2+FMA detected by caller; lengths validated by caller.
            return unsafe { super::avx2::norm_head_avx2(src, dst, w, eps, rope_rows) };
        }
        return norm_head_scalar(src, dst, w, eps, rope_rows);
    }
    match rope_rows {
        Some(rr) => rotate_2d_head::<false>(src, dst, rr, isa),
        None => dst.copy_from_slice(src),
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
    let (d, isa) = (h * hd, Isa::detect());
    // Process up to 8 heads per mini-block so active output write streams stay bounded (<= 24) while
    // keeping each token's packed `[3*D]` QKV slice and RoPE rows hot in L1.
    let run_span = |h0: usize, h1: usize, t0: usize, t1: usize| {
        for ni in t0..t1 {
            let (row, rope_rows) = ((bi * n + ni) * (3 * d), cfg.rope.map(|rt| rt.row(ni)));
            for hi in h0..h1 {
                let head_tok = (bi * h + hi) * n + ni;
                let out_off = head_tok * hd;
                // SAFETY: caller guarantees `(bi, n0..n1)` is disjoint across concurrent tasks.
                let [qd, kd, vd] = [out.qo, out.ko, out.vo]
                    .map(|p| unsafe { std::slice::from_raw_parts_mut(p.ptr().add(out_off), hd) });
                vd.copy_from_slice(&xs[row + 2 * d + hi * hd..row + 2 * d + (hi + 1) * hd]);
                let rq = process_qk_head_fwd(
                    &xs[row + hi * hd..row + (hi + 1) * hd],
                    qd,
                    cfg.qk_norm,
                    cfg.wq,
                    cfg.eps_q,
                    rope_rows,
                    isa,
                );
                let rk = process_qk_head_fwd(
                    &xs[row + d + hi * hd..row + d + (hi + 1) * hd],
                    kd,
                    cfg.qk_norm,
                    cfg.wk,
                    cfg.eps_k,
                    rope_rows,
                    isa,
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
        for t0 in (n0..n1).step_by(4) {
            for h0 in (0..h).step_by(8) {
                run_span(h0, (h0 + 8).min(h), t0, (t0 + 4).min(n1));
            }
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
        let dot: f32 = (0..hd).map(|j| w.map_or(gp[j], |wv| gp[j] * wv[j]) * (x[j] * r)).sum();
        let c2 = dot / (hd as f32);
        for j in 0..hd {
            let (xh, gv) = (x[j] * r, gp[j]);
            dx_s[j] = r * (w.map_or(gv, |wv| gv * wv[j]) - xh * c2);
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
    let ((d, m), isa, mut stack_gp) = ((h * hd, b * h * n), Isa::detect(), [0.0f32; 256]);
    debug_assert!(!(cfg.rope.is_some() && cfg.qk_norm && hd > 256) || gp_scratch.len() >= hd);
    for (local_t, tok) in (tok0..tok1).enumerate() {
        let ((bi, ni), row_qkv) = ((tok / n, tok % n), tok * (3 * d));
        let rope_rows = cfg.rope.map(|rt| rt.row(ni));
        let (dq_part, dk_part, dv_part) = match dqkv_block.as_deref_mut() {
            Some(b_s) => {
                let (q_s, rest) = b_s[local_t * (3 * d)..(local_t + 1) * (3 * d)].split_at_mut(d);
                let (k_s, v_s) = rest.split_at_mut(d);
                (Some(q_s), Some(k_s), Some(v_s))
            }
            None => (None, None, None),
        };
        for (idx, g_opt, w_opt, mut dx_part, mut dw_part) in [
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
            for hi in 0..h {
                let head_tok = (bi * h + hi) * n + ni;
                let g_head = &g_all[head_tok * hd..(head_tok + 1) * hd];
                let dx_head = dx_part.as_deref_mut().map(|s| &mut s[hi * hd..(hi + 1) * hd]);
                if !cfg.qk_norm {
                    if let Some(dx_h) = dx_head {
                        match rope_rows {
                            Some(rr) => rotate_2d_head::<true>(g_head, dx_h, rr, isa),
                            None => dx_h.copy_from_slice(g_head),
                        }
                    }
                    continue;
                }
                let gp: &[f32] = if let Some(rr) = rope_rows {
                    let buf = if hd <= 256 { &mut stack_gp[..hd] } else { &mut gp_scratch[..hd] };
                    rotate_2d_head::<true>(g_head, buf, rr, isa);
                    buf
                } else {
                    g_head
                };
                let (x_head, r) = (
                    &qkv[row_qkv + idx * d + hi * hd..row_qkv + idx * d + (hi + 1) * hd],
                    rstd_qk.expect("rstd_qk")[idx * m + head_tok],
                );
                #[cfg(target_arch = "x86_64")]
                if isa.fma {
                    // SAFETY: AVX2+FMA detected above; slice lengths all equal `hd`.
                    unsafe {
                        super::avx2::rms_bwd_head_avx2(x_head, gp, w_opt, r, dx_head, dw_part.as_deref_mut())
                    };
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
