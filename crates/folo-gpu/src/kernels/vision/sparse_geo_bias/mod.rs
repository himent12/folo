//! Fused differentiable WebGPU-portable pairwise geometric relation bias kernels (`sparse_geo_bias`)
//! for `SparseQueryRefiner`:
//! - `sparse_geo_bias_fwd`: single-dispatch forward computing the exact 5-D geometric box relations
//!   `[log(|cx_i - cx_j|/w_i + 1e-3), log(|cy_i - cy_j|/h_i + 1e-3), log(clamp(w_j/w_i, 1e-4, 1e4)),
//!   log(clamp(h_j/h_i, 1e-4, 1e4)), IoU(b_i, b_j)]` + `w2 @ SiLU(w1 @ r + b1)` directly in registers
//!   from `boxes [B, N, 4]` (`F32`) into `out [B, heads, N, N]` (`F32`), eliminating `[B, N, N, 5]`
//!   and chunked MLP intermediates (5 storage buffers, zero subgroups, zero atomics).
//! - `sparse_geo_bias_bwd_boxes`: atomic-free bitwise-deterministic `d_boxes [B, N, 4]` backward
//!   (one 64-thread workgroup per `(b, k)` accumulating query-side `(k, o)` and key-side `(o, k)`
//!   derivatives with shared geometry and shared-memory tree reduction; 6 storage buffers).
//! - `sparse_geo_bias_bwd_params_part` + `sparse_geo_bias_bwd_params_reduce`: two-pass atomic-free
//!   bitwise-deterministic split-K reduction for `(d_w1, d_b1, d_w2)` in native `F32`/`F16` dtypes
//!   (6 + 4 storage buffers, zero subgroups, zero floating-point atomics).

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
    gen_sparse_geo_bias_bwd_boxes, gen_sparse_geo_bias_bwd_params_part,
    gen_sparse_geo_bias_bwd_params_reduce, gen_sparse_geo_bias_fwd,
};

/// Maximum supported hidden width `H_geo` for the fused pairwise geometric bias MLP.
pub const SPARSE_GEO_BIAS_MAX_HIDDEN: usize = 32;

/// Maximum supported attention head count `heads` for the fused pairwise geometric bias MLP.
pub const SPARSE_GEO_BIAS_MAX_HEADS: usize = 32;

/// Maximum split-K partial-sum workgroups for parameter backward reductions.
const SPARSE_GEO_BIAS_MAX_PARAM_SPLITS: usize = 512;

/// Kernel definition for `sparse_geo_bias_fwd`.
pub(in crate::kernels::vision) static SPARSE_GEO_BIAS_FWD: KernelDef =
    KernelDef::generated("sparse_geo_bias_fwd", &[R, R, R, R, RW], gen_sparse_geo_bias_fwd);

/// Kernel definition for `sparse_geo_bias_bwd_boxes`.
pub(in crate::kernels::vision) static SPARSE_GEO_BIAS_BWD_BOXES: KernelDef =
    KernelDef::generated("sparse_geo_bias_bwd_boxes", &[R, R, R, R, R, RW], gen_sparse_geo_bias_bwd_boxes);

/// Kernel definition for `sparse_geo_bias_bwd_params_part`.
pub(in crate::kernels::vision) static SPARSE_GEO_BIAS_BWD_PARAMS_PART: KernelDef = KernelDef::generated(
    "sparse_geo_bias_bwd_params_part",
    &[R, R, R, R, R, RW],
    gen_sparse_geo_bias_bwd_params_part,
);

/// Kernel definition for `sparse_geo_bias_bwd_params_reduce`.
pub(in crate::kernels::vision) static SPARSE_GEO_BIAS_BWD_PARAMS_REDUCE: KernelDef = KernelDef::generated(
    "sparse_geo_bias_bwd_params_reduce",
    &[R, RW, RW, RW],
    gen_sparse_geo_bias_bwd_params_reduce,
);

#[inline]
fn p_mode_for(heads: usize) -> u32 {
    if heads <= 4 {
        0
    } else if heads <= 8 {
        1
    } else {
        2
    }
}

#[inline]
fn param_tile_i(heads: usize) -> usize {
    if heads <= 8 { 4 } else { 2 }
}

/// Computes `(splits, total_tiles, tiles_per_split, tiles_i, tiles_j, part_bytes)` for
/// [`sparse_geo_bias_bwd_params`], capping `splits` so the `F32` partials buffer fits within `ctx`'s
/// effective storage binding limit, or returning `None` if even `splits == 1` exceeds device limits.
pub fn sparse_geo_bias_bwd_param_splits(
    ctx: &GpuContext,
    b: usize,
    n: usize,
    h_geo: usize,
    heads: usize,
) -> Option<(usize, usize, usize, usize, usize, u64)> {
    if b == 0 || n == 0 || h_geo == 0 || heads == 0 {
        return None;
    }
    if h_geo > SPARSE_GEO_BIAS_MAX_HIDDEN || heads > SPARSE_GEO_BIAS_MAX_HEADS {
        return None;
    }
    let tile_i = param_tile_i(heads);
    let tiles_i = n.div_ceil(tile_i);
    let tiles_j = n.div_ceil(32);
    let total_tiles = b.checked_mul(tiles_i)?.checked_mul(tiles_j)?;
    if total_tiles > u32::MAX as usize {
        return None;
    }
    let total_params = h_geo.checked_mul(6usize.checked_add(heads)?)?;
    let limit = ctx_storage_limit(ctx);
    let max_by_limit = (limit / 4) / (total_params as u64);
    let max_splits = SPARSE_GEO_BIAS_MAX_PARAM_SPLITS
        .min(total_tiles)
        .min(usize::try_from(max_by_limit).unwrap_or(usize::MAX));
    if max_splits == 0 {
        return None;
    }
    let tiles_per_split = total_tiles.div_ceil(max_splits);
    let splits = total_tiles.div_ceil(tiles_per_split);
    let part_elems = total_params.checked_mul(splits)?;
    if part_elems > u32::MAX as usize {
        return None;
    }
    let part_bytes = (part_elems as u64).checked_mul(4)?;
    storage_fits_limit(limit, part_bytes).then_some((
        splits,
        total_tiles,
        tiles_per_split,
        tiles_i,
        tiles_j,
        part_bytes,
    ))
}

struct GeoDims {
    boxes_elems: usize,
    w1_elems: usize,
    b1_elems: usize,
    w2_elems: usize,
    out_elems: usize,
}

fn check_geo_dims([b, n, h_geo, heads]: [usize; 4], op: &'static str) -> Result<GeoDims> {
    shape_error_if!(
        h_geo == 0 || h_geo > SPARSE_GEO_BIAS_MAX_HIDDEN,
        format!("{op}: h_geo must be in 1..={SPARSE_GEO_BIAS_MAX_HIDDEN}, got {h_geo}")
    );
    shape_error_if!(
        heads == 0 || heads > SPARSE_GEO_BIAS_MAX_HEADS,
        format!("{op}: heads must be in 1..={SPARSE_GEO_BIAS_MAX_HEADS}, got {heads}")
    );
    let boxes_elems = prod(&[b, n, 4])?;
    let w1_elems = prod(&[h_geo, 5])?;
    let b1_elems = h_geo;
    let w2_elems = prod(&[heads, h_geo])?;
    let out_elems = prod(&[b, heads, n, n])?;
    Ok(GeoDims { boxes_elems, w1_elems, b1_elems, w2_elems, out_elems })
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

/// Single-dispatch WebGPU-portable fused pairwise geometric relation bias forward:
/// `boxes [B, N, 4]` (`F32`) + `w1 [H_geo, 5]` + `b1 [H_geo]` + `w2 [heads, H_geo]` ->
/// `out [B, heads, N, N]` (`F32`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_geo_bias_fwd(
    ctx: &GpuContext,
    boxes: &wgpu::Buffer,
    w1: &wgpu::Buffer,
    b1: &wgpu::Buffer,
    w2: &wgpu::Buffer,
    out: &wgpu::Buffer,
    [b, n, h_geo, heads]: [usize; 4],
    [w1_dt, b1_dt, w2_dt]: [DType; 3],
) -> Result<()> {
    const OP: &str = "sparse_geo_bias_fwd";
    check_storage_slots(ctx, 5, OP)?;
    check_dtypes(ctx, &[w1_dt, b1_dt, w2_dt], OP)?;
    let d = check_geo_dims([b, n, h_geo, heads], OP)?;
    check_aligned_storage_fit(ctx, boxes, d.boxes_elems, DType::F32, "sparse_geo_bias_fwd boxes")?;
    check_aligned_storage_fit(ctx, w1, d.w1_elems, w1_dt, "sparse_geo_bias_fwd w1")?;
    check_aligned_storage_fit(ctx, b1, d.b1_elems, b1_dt, "sparse_geo_bias_fwd b1")?;
    check_aligned_storage_fit(ctx, w2, d.w2_elems, w2_dt, "sparse_geo_bias_fwd w2")?;
    check_aligned_storage_fit(ctx, out, d.out_elems, DType::F32, "sparse_geo_bias_fwd out")?;
    check_no_alias(OP, &[("out", out)], &[("boxes", boxes), ("w1", w1), ("b1", b1), ("w2", w2)])?;
    if d.out_elems == 0 {
        return Ok(());
    }
    let tiles_i = n.div_ceil(8);
    let tiles_j = n.div_ceil(32);
    let total_wgs = prod(&[b, tiles_i, tiles_j])?;
    check_u32_len(d.boxes_elems.max(d.out_elems).max(total_wgs), OP)?;

    let spec = spec_f16_flags(
        Spec::new().u32("P_MODE", p_mode_for(heads)),
        &[("W1_F16", w1_dt == DType::F16), ("B1_F16", b1_dt == DType::F16), ("W2_F16", w2_dt == DType::F16)],
    );
    let kern = ctx.kernel(&SPARSE_GEO_BIAS_FWD, spec)?;
    let p = push_uz(Params::new(), &[total_wgs, n, h_geo, heads, tiles_i, tiles_j])?;
    ctx.dispatch(&kern, &[boxes, w1, b1, w2, out], &p, ctx.grid_1d(total_wgs as u64 * 256, 256)?)
}

/// Atomic-free bitwise-deterministic box-coordinate backward for `sparse_geo_bias`:
/// computes `d_boxes [B, N, 4]` (`F32`) from `(boxes, w1, b1, w2, grad_out)`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_geo_bias_bwd_boxes(
    ctx: &GpuContext,
    boxes: &wgpu::Buffer,
    w1: &wgpu::Buffer,
    b1: &wgpu::Buffer,
    w2: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_boxes: &wgpu::Buffer,
    [b, n, h_geo, heads]: [usize; 4],
    [w1_dt, b1_dt, w2_dt, grad_dt]: [DType; 4],
) -> Result<()> {
    const OP: &str = "sparse_geo_bias_bwd_boxes";
    check_storage_slots(ctx, 6, OP)?;
    check_dtypes(ctx, &[w1_dt, b1_dt, w2_dt, grad_dt], OP)?;
    let d = check_geo_dims([b, n, h_geo, heads], OP)?;
    check_aligned_storage_fit(ctx, boxes, d.boxes_elems, DType::F32, "sparse_geo_bias_bwd_boxes boxes")?;
    check_aligned_storage_fit(ctx, w1, d.w1_elems, w1_dt, "sparse_geo_bias_bwd_boxes w1")?;
    check_aligned_storage_fit(ctx, b1, d.b1_elems, b1_dt, "sparse_geo_bias_bwd_boxes b1")?;
    check_aligned_storage_fit(ctx, w2, d.w2_elems, w2_dt, "sparse_geo_bias_bwd_boxes w2")?;
    check_aligned_storage_fit(ctx, grad_out, d.out_elems, grad_dt, "sparse_geo_bias_bwd_boxes grad_out")?;
    check_aligned_storage_fit(ctx, d_boxes, d.boxes_elems, DType::F32, "sparse_geo_bias_bwd_boxes d_boxes")?;
    check_no_alias(
        OP,
        &[("d_boxes", d_boxes)],
        &[("boxes", boxes), ("w1", w1), ("b1", b1), ("w2", w2), ("grad_out", grad_out)],
    )?;
    if d.out_elems == 0 {
        return Ok(());
    }
    let bn = prod(&[b, n])?;
    check_u32_len(d.boxes_elems.max(d.out_elems).max(bn), OP)?;

    let spec = spec_f16_flags(
        Spec::new().u32("P_MODE", p_mode_for(heads)),
        &[
            ("W1_F16", w1_dt == DType::F16),
            ("B1_F16", b1_dt == DType::F16),
            ("W2_F16", w2_dt == DType::F16),
            ("GRAD_F16", grad_dt == DType::F16),
        ],
    );
    let kern = ctx.kernel(&SPARSE_GEO_BIAS_BWD_BOXES, spec)?;
    let p = push_uz(Params::new(), &[bn, n, h_geo, heads])?;
    ctx.dispatch(&kern, &[boxes, w1, b1, w2, grad_out, d_boxes], &p, ctx.grid_1d(bn as u64 * 64, 64)?)
}

/// Atomic-free bitwise-deterministic two-pass split-K parameter backward for `sparse_geo_bias`:
/// computes any requested subset of `(d_w1, d_b1, d_w2)` in their respective native `F32`/`F16` dtypes.
#[allow(clippy::too_many_arguments)]
pub fn sparse_geo_bias_bwd_params(
    ctx: &GpuContext,
    boxes: &wgpu::Buffer,
    w1: &wgpu::Buffer,
    b1: &wgpu::Buffer,
    w2: &wgpu::Buffer,
    grad_out: &wgpu::Buffer,
    d_w1: Option<&wgpu::Buffer>,
    d_b1: Option<&wgpu::Buffer>,
    d_w2: Option<&wgpu::Buffer>,
    [b, n, h_geo, heads]: [usize; 4],
    [w1_dt, b1_dt, w2_dt, grad_dt]: [DType; 4],
) -> Result<()> {
    const OP: &str = "sparse_geo_bias_bwd_params";
    let (need_w1, need_b1, need_w2) = (d_w1.is_some(), d_b1.is_some(), d_w2.is_some());
    check_storage_slots(ctx, 6, OP)?;
    check_dtypes(ctx, &[w1_dt, b1_dt, w2_dt, grad_dt], OP)?;
    let d = check_geo_dims([b, n, h_geo, heads], OP)?;
    check_aligned_storage_fit(ctx, boxes, d.boxes_elems, DType::F32, "sparse_geo_bias_bwd_params boxes")?;
    check_aligned_storage_fit(ctx, w1, d.w1_elems, w1_dt, "sparse_geo_bias_bwd_params w1")?;
    check_aligned_storage_fit(ctx, b1, d.b1_elems, b1_dt, "sparse_geo_bias_bwd_params b1")?;
    check_aligned_storage_fit(ctx, w2, d.w2_elems, w2_dt, "sparse_geo_bias_bwd_params w2")?;
    check_aligned_storage_fit(ctx, grad_out, d.out_elems, grad_dt, "sparse_geo_bias_bwd_params grad_out")?;
    let mut outputs = Vec::with_capacity(3);
    if let Some(buf) = d_w1 {
        check_aligned_storage_fit(ctx, buf, d.w1_elems, w1_dt, "sparse_geo_bias_bwd_params d_w1")?;
        outputs.push(("d_w1", buf));
    }
    if let Some(buf) = d_b1 {
        check_aligned_storage_fit(ctx, buf, d.b1_elems, b1_dt, "sparse_geo_bias_bwd_params d_b1")?;
        outputs.push(("d_b1", buf));
    }
    if let Some(buf) = d_w2 {
        check_aligned_storage_fit(ctx, buf, d.w2_elems, w2_dt, "sparse_geo_bias_bwd_params d_w2")?;
        outputs.push(("d_w2", buf));
    }
    check_no_alias(
        OP,
        &outputs,
        &[("boxes", boxes), ("w1", w1), ("b1", b1), ("w2", w2), ("grad_out", grad_out)],
    )?;
    if !(need_w1 || need_b1 || need_w2) {
        return Ok(());
    }
    if d.out_elems == 0 {
        if let Some(buf) = d_w1 {
            ctx.clear(buf, w1_dt.bytes(d.w1_elems));
        }
        if let Some(buf) = d_b1 {
            ctx.clear(buf, b1_dt.bytes(d.b1_elems));
        }
        if let Some(buf) = d_w2 {
            ctx.clear(buf, w2_dt.bytes(d.w2_elems));
        }
        return Ok(());
    }
    check_u32_len(d.boxes_elems.max(d.out_elems), OP)?;

    let Some((splits, total_tiles, tiles_per_split, tiles_i, tiles_j, part_bytes)) =
        sparse_geo_bias_bwd_param_splits(ctx, b, n, h_geo, heads)
    else {
        return Err(GpuError::Limit(format!(
            "{OP}: partials buffer for ({b}, {n}, {h_geo}, {heads}) exceeds storage buffer limits"
        )));
    };
    let part = ctx.alloc(part_bytes.max(4))?;
    let p_mode = p_mode_for(heads);
    let h_wide = h_geo > 16;
    let part_wg: u64 = if p_mode == 2 { 64 } else { 128 };

    let part_spec = spec_f16_flags(
        Spec::new().u32("P_MODE", p_mode).bool("H_WIDE", h_wide),
        &[
            ("W1_F16", w1_dt == DType::F16),
            ("B1_F16", b1_dt == DType::F16),
            ("W2_F16", w2_dt == DType::F16),
            ("GRAD_F16", grad_dt == DType::F16),
        ],
    );
    let part_k = ctx.kernel(&SPARSE_GEO_BIAS_BWD_PARAMS_PART, part_spec)?;
    let part_p =
        push_uz(Params::new(), &[splits, total_tiles, tiles_per_split, n, h_geo, heads, tiles_i, tiles_j])?;
    ctx.dispatch(
        &part_k,
        &[boxes, w1, b1, w2, grad_out, part.raw()],
        &part_p,
        ctx.grid_1d(splits as u64 * part_wg, part_wg as u32)?,
    )?;

    let total_params = prod(&[h_geo, 6 + heads])?;
    let red_spec = spec_f16_flags(
        Spec::new().bool("NEED_W1", need_w1).bool("NEED_B1", need_b1).bool("NEED_W2", need_w2),
        &[
            ("W1_F16", need_w1 && w1_dt == DType::F16),
            ("B1_F16", need_b1 && b1_dt == DType::F16),
            ("W2_F16", need_w2 && w2_dt == DType::F16),
        ],
    );
    let red_k = ctx.kernel(&SPARSE_GEO_BIAS_BWD_PARAMS_REDUCE, red_spec)?;
    let red_p = push_uz(Params::new(), &[total_params, splits, h_geo])?;
    let scratch_w1 = d_w1.is_none().then(|| ctx.alloc(4)).transpose()?;
    let scratch_b1 = d_b1.is_none().then(|| ctx.alloc(4)).transpose()?;
    let scratch_w2 = d_w2.is_none().then(|| ctx.alloc(4)).transpose()?;
    ctx.dispatch(
        &red_k,
        &[
            part.raw(),
            d_w1.unwrap_or_else(|| scratch_w1.as_ref().expect("scratch_w1").raw()),
            d_b1.unwrap_or_else(|| scratch_b1.as_ref().expect("scratch_b1").raw()),
            d_w2.unwrap_or_else(|| scratch_w2.as_ref().expect("scratch_w2").raw()),
        ],
        &red_p,
        ctx.grid_1d(total_params as u64 * 64, 64)?,
    )
}
