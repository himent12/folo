//! Differentiable WebGPU-portable 2-D bilinear point sampling kernels (`bilinear_pts`):
//! - `bilinear_pts_fwd`: single-dispatch forward for contiguous `FEAT [B, C, H, W]` (`F32` or `F16`),
//!   `PX [B, M]`, `PY [B, M]` (`F32`, `M = K · pts`) with `folo-core`-exact `min_num(max_num(raw, 0), lim)`
//!   clamping (`NaN -> 0`), writing `[B, K, C · pts]` in `F32` with exact `[B, K, C, pts]` layout
//!   (4 storage buffers, zero subgroups, zero barriers). For `pts = 1`, this is `[B, M, C]`; for
//!   `pts = 9`, this matches `SparseQueryRefiner::sample_9pt_level`'s layout and weights directly with
//!   zero transpose or contiguous copy (within FMA tolerance `<= 1e-5` F32 / `<= 1e-2` F16 vs unfused).
//! - `bilinear_pts_bwd_coords`: atomic-free per-`(b, m)` reduction across `C` computing `D_PX` and/or
//!   `D_PY` (`[B, M]` in `F32`) matching `folo-core`'s exact clamped subgradient
//!   (`!is_nan(raw) && 0 <= raw <= lim`) (6 storage buffers, zero subgroups, zero barriers).
//! - `bilinear_pts_bwd_mark` + `bilinear_pts_bwd_accum`: bit-exact deterministic two-pass packed
//!   `vec4<u32>` occupancy-bitmap backward computing `D_FEAT` (`[B, C, H, W]` in `F32`) in strictly
//!   ascending `m` order with integer `atomicOr` marking and zero floating-point atomics (`DIRECT`
//!   register-accumulated + `C4` 4-channel tiling for `HW <= 2048` up to 16 MiB, else power-of-two
//!   bucketed `R <= 128`).

mod shader;
#[cfg(test)]
mod tests;

use super::fdr_mhc::{check_storage_buf_fit, check_u32_len};
use crate::DType;
use crate::backend::{ctx_storage_limit, storage_fits_limit};
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::{check_dtypes, check_storage_slots, prod, push_uz, spec_f16_flags};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};
use shader::{
    gen_bilinear_pts_bwd_accum, gen_bilinear_pts_bwd_coords, gen_bilinear_pts_bwd_mark, gen_bilinear_pts_fwd,
};

/// Default upper bound on spatial hash buckets `R` per batch item for [`bilinear_pts_bwd_feat`].
pub const BILINEAR_PTS_DEFAULT_BUCKETS: usize = 128;

/// Maximum spatial size `HW` eligible for the zero-clear, register-accumulated `DIRECT` backward
/// path (`R == HW`) under the default policy when its bitmap fits within [`DIRECT_EXTRA_MAX_BYTES`].
/// Covers `SparseQueryRefiner` 640p `P5` (`20×20 = 400`) and `P4` (`40×40 = 1600`) as well as 800p
/// `P5` (`25×25 = 625`).
const BILINEAR_PTS_DIRECT_MAX_HW: usize = 2048;
const DIRECT_EXTRA_MAX_BYTES: u64 = 16 << 20;

/// Kernel definition for `bilinear_pts_fwd`.
pub(in crate::kernels::vision) static BILINEAR_PTS_FWD: KernelDef =
    KernelDef::generated("bilinear_pts_fwd", &[R, R, R, RW], gen_bilinear_pts_fwd);

/// Kernel definition for `bilinear_pts_bwd_coords`.
pub(in crate::kernels::vision) static BILINEAR_PTS_BWD_COORDS: KernelDef =
    KernelDef::generated("bilinear_pts_bwd_coords", &[R, R, R, R, RW, RW], gen_bilinear_pts_bwd_coords);

/// Kernel definition for `bilinear_pts_bwd_mark`.
pub(in crate::kernels::vision) static BILINEAR_PTS_BWD_MARK: KernelDef =
    KernelDef::generated("bilinear_pts_bwd_mark", &[R, R, RW], gen_bilinear_pts_bwd_mark);

/// Kernel definition for `bilinear_pts_bwd_accum`.
pub(in crate::kernels::vision) static BILINEAR_PTS_BWD_ACCUM: KernelDef =
    KernelDef::generated("bilinear_pts_bwd_accum", &[R, R, R, R, RW], gen_bilinear_pts_bwd_accum);

/// Selects `(r_buckets, direct, bm_words, bm_bytes)` for the packed `vec4<u32>` backward occupancy
/// bitmap `[B, ceil(ceil(M / 32) / 4), R, 4]` under `ctx`'s effective storage binding limit, or
/// `None` if even `R = 1` does not fit.
pub fn bilinear_pts_bwd_buckets(
    ctx: &GpuContext,
    b: usize,
    hw: usize,
    m: usize,
    max_buckets: usize,
) -> Option<(usize, bool, usize, u64)> {
    if b == 0 || hw == 0 || m == 0 {
        return None;
    }
    let cap_max = if max_buckets == 0 { BILINEAR_PTS_DEFAULT_BUCKETS } else { max_buckets };
    let words4 = m.div_ceil(32).div_ceil(4);
    let limit = ctx_storage_limit(ctx);
    let try_fit = |r: usize| -> Option<(usize, usize, u64)> {
        let bm_words = b.checked_mul(words4)?.checked_mul(r)?.checked_mul(4)?;
        if bm_words > u32::MAX as usize {
            return None;
        }
        let bm_bytes = (bm_words as u64).checked_mul(4)?;
        storage_fits_limit(limit, bm_bytes).then_some((r, bm_words, bm_bytes))
    };
    if hw <= cap_max
        && let Some((r, bm_words, bm_bytes)) = try_fit(hw)
    {
        return Some((r, true, bm_words, bm_bytes));
    }
    if hw <= 1 {
        return None;
    }
    let cap = (hw - 1).min(cap_max);
    let mut r = 1usize << (usize::BITS - 1 - cap.leading_zeros());
    while r >= 1 {
        if let Some((r, bm_words, bm_bytes)) = try_fit(r) {
            return Some((r, false, bm_words, bm_bytes));
        }
        r >>= 1;
    }
    None
}

/// Default bucket policy for [`bilinear_pts_bwd_feat`] and [`crate::try_bilinear_pts_sample`]:
/// uses `DIRECT` (`R == HW`) for `HW <= 128` whenever it fits device limits, additionally promotes
/// `129 <= HW <= 2048` (640p `P5` `20×20` and `P4` `40×40`) to `DIRECT` when its bitmap is at most
/// 16 MiB and fits device limits, and otherwise falls back to [`bilinear_pts_bwd_buckets`] with
/// [`BILINEAR_PTS_DEFAULT_BUCKETS`].
pub fn bilinear_pts_bwd_default_buckets(
    ctx: &GpuContext,
    b: usize,
    hw: usize,
    m: usize,
) -> Option<(usize, bool, usize, u64)> {
    if hw > BILINEAR_PTS_DEFAULT_BUCKETS
        && hw <= BILINEAR_PTS_DIRECT_MAX_HW
        && let Some((r, true, bm_words, bm_bytes)) =
            bilinear_pts_bwd_buckets(ctx, b, hw, m, BILINEAR_PTS_DIRECT_MAX_HW)
        && bm_bytes <= DIRECT_EXTRA_MAX_BYTES
    {
        return Some((r, true, bm_words, bm_bytes));
    }
    bilinear_pts_bwd_buckets(ctx, b, hw, m, BILINEAR_PTS_DEFAULT_BUCKETS)
}

fn check_bilinear_dims(
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    op: &'static str,
) -> Result<(usize, usize, usize, usize, usize)> {
    shape_error_if!(pts == 0, format!("{op}: pts must be >= 1, got 0"));
    shape_error_if!(
        !stride.is_finite() || stride <= 0.0,
        format!("{op}: stride must be finite and > 0, got {stride}")
    );
    let hw = prod(&[h, w])?;
    let m = prod(&[k, pts])?;
    let coord_elems = prod(&[b, m])?;
    let feat_elems = prod(&[b, c, hw])?;
    let out_elems = prod(&[b, k, c, pts])?;
    shape_error_if!(
        out_elems > 0 && hw == 0,
        format!("{op}: cannot sample non-empty output from empty spatial map {h}x{w}")
    );
    Ok((hw, m, coord_elems, feat_elems, out_elems))
}

fn check_aligned_storage_fit(
    ctx: &GpuContext,
    buf: &wgpu::Buffer,
    elems: usize,
    dtype: DType,
    label: &str,
) -> Result<()> {
    check_storage_buf_fit(ctx, buf, elems, dtype, false, label)?;
    shape_error_if!(
        !buf.size().is_multiple_of(4),
        format!("{label}: storage buffer size {} must be a multiple of 4 bytes", buf.size())
    );
    Ok(())
}

fn check_no_alias(
    op: &'static str,
    outputs: &[(&str, &wgpu::Buffer)],
    inputs: &[(&str, &wgpu::Buffer)],
) -> Result<()> {
    for (i, &(oname, obuf)) in outputs.iter().enumerate() {
        for &(other_name, other_buf) in &outputs[i + 1..] {
            shape_error_if!(
                obuf == other_buf,
                format!("{op}: writable output `{oname}` aliases writable output `{other_name}`")
            );
        }
        for &(iname, ibuf) in inputs {
            shape_error_if!(obuf == ibuf, format!("{op}: writable output `{oname}` aliases input `{iname}`"));
        }
    }
    Ok(())
}

/// Single-dispatch WebGPU-portable 2-D bilinear point sampling forward for contiguous inputs:
/// `FEAT [B, C, H, W]` (`F32` or `F16`) + `PX [B, K·pts]` (`F32`) + `PY [B, K·pts]` (`F32`) ->
/// `OUT [B, K, C·pts]` (`F32`, layout `[B, K, C, pts]`).
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_fwd(
    ctx: &GpuContext,
    feat: &wgpu::Buffer,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    out: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    feat_dtype: DType,
) -> Result<()> {
    const OP: &str = "bilinear_pts_fwd";
    check_storage_slots(ctx, 4, OP)?;
    check_dtypes(ctx, &[feat_dtype], OP)?;
    let (_, _, coord_elems, feat_elems, out_elems) = check_bilinear_dims([b, c, h, w], k, pts, stride, OP)?;
    check_aligned_storage_fit(ctx, feat, feat_elems, feat_dtype, "bilinear_pts_fwd feat")?;
    check_aligned_storage_fit(ctx, px, coord_elems, DType::F32, "bilinear_pts_fwd px")?;
    check_aligned_storage_fit(ctx, py, coord_elems, DType::F32, "bilinear_pts_fwd py")?;
    check_aligned_storage_fit(ctx, out, out_elems, DType::F32, "bilinear_pts_fwd out")?;
    check_no_alias(OP, &[("out", out)], &[("feat", feat), ("px", px), ("py", py)])?;
    if out_elems == 0 {
        return Ok(());
    }
    check_u32_len(feat_elems.max(coord_elems).max(out_elems), OP)?;

    let spec = spec_f16_flags(Spec::new(), &[("FEAT_F16", feat_dtype == DType::F16)]);
    let kern = ctx.kernel(&BILINEAR_PTS_FWD, spec)?;
    let p = push_uz(Params::new(), &[out_elems, c, h, w, k, pts])?.f(stride);
    ctx.dispatch(&kern, &[feat, px, py, out], &p, ctx.grid_1d(out_elems as u64, 256)?)
}

/// Atomic-free coordinate backward for `bilinear_pts`: computes `d_px` and/or `d_py` (`[B, K·pts]`
/// in `F32`) matching `folo-core`'s exact clamped subgradient.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_bwd_coords(
    ctx: &GpuContext,
    feat: &wgpu::Buffer,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_px: Option<&wgpu::Buffer>,
    d_py: Option<&wgpu::Buffer>,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    [feat_dtype, grad_dtype]: [DType; 2],
) -> Result<()> {
    const OP: &str = "bilinear_pts_bwd_coords";
    let (need_px, need_py) = (d_px.is_some(), d_py.is_some());
    check_storage_slots(ctx, 6, OP)?;
    check_dtypes(ctx, &[feat_dtype, grad_dtype], OP)?;
    let (hw, _, coord_elems, feat_elems, out_elems) = check_bilinear_dims([b, c, h, w], k, pts, stride, OP)?;
    check_aligned_storage_fit(ctx, feat, feat_elems, feat_dtype, "bilinear_pts_bwd_coords feat")?;
    check_aligned_storage_fit(ctx, px, coord_elems, DType::F32, "bilinear_pts_bwd_coords px")?;
    check_aligned_storage_fit(ctx, py, coord_elems, DType::F32, "bilinear_pts_bwd_coords py")?;
    check_aligned_storage_fit(ctx, grad_out, out_elems, grad_dtype, "bilinear_pts_bwd_coords grad_out")?;
    let mut outputs = Vec::with_capacity(2);
    if let Some(buf) = d_px {
        check_aligned_storage_fit(ctx, buf, coord_elems, DType::F32, "bilinear_pts_bwd_coords d_px")?;
        outputs.push(("d_px", buf));
    }
    if let Some(buf) = d_py {
        check_aligned_storage_fit(ctx, buf, coord_elems, DType::F32, "bilinear_pts_bwd_coords d_py")?;
        outputs.push(("d_py", buf));
    }
    check_no_alias(OP, &outputs, &[("feat", feat), ("px", px), ("py", py), ("grad_out", grad_out)])?;
    if (!need_px && !need_py) || coord_elems == 0 {
        return Ok(());
    }
    if c == 0 || hw == 0 {
        let bytes = DType::F32.bytes(coord_elems);
        if let Some(buf) = d_px {
            ctx.clear(buf, bytes);
        }
        if let Some(buf) = d_py {
            ctx.clear(buf, bytes);
        }
        return Ok(());
    }
    check_u32_len(feat_elems.max(coord_elems).max(out_elems), OP)?;

    let spec = spec_f16_flags(
        Spec::new().bool("NEED_PX", need_px).bool("NEED_PY", need_py),
        &[("FEAT_F16", feat_dtype == DType::F16), ("GRAD_F16", grad_dtype == DType::F16)],
    );
    let kern = ctx.kernel(&BILINEAR_PTS_BWD_COORDS, spec)?;
    let p = push_uz(Params::new(), &[coord_elems, c, h, w, k, pts])?.f(stride);
    let d = ctx.dummy();
    ctx.dispatch(
        &kern,
        &[feat, px, py, grad_out, d_px.unwrap_or(d), d_py.unwrap_or(d)],
        &p,
        ctx.grid_1d(coord_elems as u64, 256)?,
    )
}

/// Bit-exact deterministic two-pass packed `vec4<u32>` occupancy-bitmap feature backward for
/// `bilinear_pts`: computes `d_feat_f32` (`[B, C, H, W]` in `F32`) in strictly ascending `m` order
/// with zero floating-point atomics.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_bwd_feat(
    ctx: &GpuContext,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat_f32: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    grad_dtype: DType,
) -> Result<()> {
    bilinear_pts_bwd_feat_with_policy(
        ctx,
        px,
        py,
        grad_out,
        d_feat_f32,
        [b, c, h, w],
        k,
        pts,
        stride,
        grad_dtype,
        None,
    )
}

/// Like [`bilinear_pts_bwd_feat`] with an explicit bucket cap `max_buckets`.
#[allow(clippy::too_many_arguments)]
pub fn bilinear_pts_bwd_feat_with_buckets(
    ctx: &GpuContext,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat_f32: &wgpu::Buffer,
    dims: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    grad_dtype: DType,
    max_buckets: usize,
) -> Result<()> {
    bilinear_pts_bwd_feat_with_policy(
        ctx,
        px,
        py,
        grad_out,
        d_feat_f32,
        dims,
        k,
        pts,
        stride,
        grad_dtype,
        Some(max_buckets),
    )
}

#[allow(clippy::too_many_arguments)]
fn bilinear_pts_bwd_feat_with_policy(
    ctx: &GpuContext,
    px: &wgpu::Buffer,
    py: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_feat_f32: &wgpu::Buffer,
    [b, c, h, w]: [usize; 4],
    k: usize,
    pts: usize,
    stride: f32,
    grad_dtype: DType,
    explicit_max_buckets: Option<usize>,
) -> Result<()> {
    const OP: &str = "bilinear_pts_bwd_feat";
    check_storage_slots(ctx, 5, OP)?;
    check_dtypes(ctx, &[grad_dtype], OP)?;
    let (hw, m, coord_elems, feat_elems, out_elems) = check_bilinear_dims([b, c, h, w], k, pts, stride, OP)?;
    check_aligned_storage_fit(ctx, px, coord_elems, DType::F32, "bilinear_pts_bwd_feat px")?;
    check_aligned_storage_fit(ctx, py, coord_elems, DType::F32, "bilinear_pts_bwd_feat py")?;
    check_aligned_storage_fit(ctx, grad_out, out_elems, grad_dtype, "bilinear_pts_bwd_feat grad_out")?;
    check_aligned_storage_fit(ctx, d_feat_f32, feat_elems, DType::F32, "bilinear_pts_bwd_feat d_feat")?;
    check_no_alias(OP, &[("d_feat", d_feat_f32)], &[("px", px), ("py", py), ("grad_out", grad_out)])?;
    if feat_elems == 0 {
        return Ok(());
    }
    if m == 0 {
        ctx.clear(d_feat_f32, DType::F32.bytes(feat_elems));
        return Ok(());
    }
    check_u32_len(feat_elems.max(coord_elems).max(out_elems), OP)?;

    let plan = match explicit_max_buckets {
        Some(max_b) => bilinear_pts_bwd_buckets(ctx, b, hw, m, max_b),
        None => bilinear_pts_bwd_default_buckets(ctx, b, hw, m),
    };
    let Some((r_buckets, direct, _bm_words, bm_bytes)) = plan else {
        return Err(GpuError::Limit(format!(
            "{OP}: bitmap for ({b}, {hw}, {m}) exceeds storage buffer limits"
        )));
    };
    let words4 = m.div_ceil(32).div_ceil(4);
    let c4 = direct && c.is_multiple_of(4) && b.saturating_mul(c / 4).saturating_mul(r_buckets) >= 4096;
    let d_groups = if c4 { c / 4 } else { c };
    let invoc = prod(&[b, d_groups, r_buckets])?;
    check_u32_len(invoc, OP)?;

    let bm = ctx.alloc(bm_bytes.max(16))?;
    ctx.clear(bm.raw(), bm_bytes);
    if !direct {
        ctx.clear(d_feat_f32, DType::F32.bytes(feat_elems));
    }

    let r_mask = r_buckets - 1;
    let r_shift = r_buckets.trailing_zeros() as usize;

    let mark_k = ctx.kernel(&BILINEAR_PTS_BWD_MARK, Spec::new().bool("DIRECT", direct))?;
    let mark_p = push_uz(Params::new(), &[coord_elems, m, h, w, words4, r_buckets, r_mask])?.f(stride);
    ctx.dispatch(&mark_k, &[px, py, bm.raw()], &mark_p, ctx.grid_1d(coord_elems as u64, 256)?)?;

    let accum_spec = spec_f16_flags(
        Spec::new().bool("DIRECT", direct).bool("C4", c4),
        &[("GRAD_F16", grad_dtype == DType::F16)],
    );
    let accum_k = ctx.kernel(&BILINEAR_PTS_BWD_ACCUM, accum_spec)?;
    let accum_p =
        push_uz(Params::new(), &[invoc, d_groups, c, h, w, k, pts, words4, r_buckets, r_mask, r_shift])?
            .f(stride);
    ctx.dispatch(
        &accum_k,
        &[grad_out, px, py, bm.raw(), d_feat_f32],
        &accum_p,
        ctx.grid_1d(invoc as u64, 64)?,
    )
}
