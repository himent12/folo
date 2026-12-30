//! Fused differentiable WebGPU-portable `SparseQueryRefiner` CDN loss kernels (`cdn_loss`):
//! - `sparse_cdn_decode_fwd` / `sparse_cdn_decode_bwd`: single-dispatch softmax DFL decode (with
//!   optional `dfl_margin`) forward and iterative-layer backward.
//! - `sparse_cdn_box_fwd` / `sparse_cdn_box_bwd`: fused DFL decode + CIoU + Charbonnier normalized
//!   L1 + optional IoU quality BCE loss forward (also emitting `pd_boxes [N, 4]` and detached
//!   `iou_det [N]`) and analytical backward (`<= 8` storage buffers, zero subgroups, zero atomics).
//! - `sparse_cdn_cls_fwd` / `sparse_cdn_cls_bwd`: fused CDN classification loss forward and
//!   analytical backward supporting Plain BCE, MAL (`mal_gamma > 0`), VFL, and QFL (`qfl_beta >= 0`)
//!   (`<= 8` storage buffers, zero subgroups, zero atomics).
//! - `sparse_cdn_reduce_sum`: deterministic 1-workgroup binary-tree reduction for multi-WG scalar
//!   loss partials.

mod shader;
#[cfg(test)]
mod tests;

use super::fdr_mhc::{check_storage_buf_fit, check_u32_len};
use crate::DType;
use crate::context::GpuContext;
use crate::detect::ClsLossKind;
use crate::error::Result;
use crate::kernels::detect::MAX_REG_MAX;
use crate::kernels::strided::fill_words;
use crate::kernels::{check_storage_slots, prod, push_uz};
use crate::pipeline::{Access, KernelDef, Params, Spec, SpecVal};

use Access::{Read as R, ReadWrite as RW};
use shader::{
    BOX_FWD_WG, CLS_FWD_WG, MAX_REDUCE_WGS, gen_sparse_cdn_box_bwd, gen_sparse_cdn_box_fwd,
    gen_sparse_cdn_cls_bwd, gen_sparse_cdn_cls_fwd, gen_sparse_cdn_decode_bwd, gen_sparse_cdn_decode_fwd,
    gen_sparse_cdn_reduce_sum,
};

/// Kernel definition for `sparse_cdn_decode_fwd`.
pub(in crate::kernels::vision) static SPARSE_CDN_DECODE_FWD: KernelDef =
    KernelDef::generated("sparse_cdn_decode_fwd", &[R, R, RW], gen_sparse_cdn_decode_fwd);

/// Kernel definition for `sparse_cdn_decode_bwd`.
pub(in crate::kernels::vision) static SPARSE_CDN_DECODE_BWD: KernelDef =
    KernelDef::generated("sparse_cdn_decode_bwd", &[R, R, R, R, RW], gen_sparse_cdn_decode_bwd);

/// Kernel definition for `sparse_cdn_box_fwd`.
pub(in crate::kernels::vision) static SPARSE_CDN_BOX_FWD: KernelDef =
    KernelDef::generated("sparse_cdn_box_fwd", &[R, R, R, R, R, RW, RW, RW], gen_sparse_cdn_box_fwd);

/// Kernel definition for `sparse_cdn_box_bwd`.
pub(in crate::kernels::vision) static SPARSE_CDN_BOX_BWD: KernelDef =
    KernelDef::generated("sparse_cdn_box_bwd", &[R, R, R, R, R, R, RW, RW], gen_sparse_cdn_box_bwd);

/// Kernel definition for `sparse_cdn_cls_fwd`.
pub(in crate::kernels::vision) static SPARSE_CDN_CLS_FWD: KernelDef =
    KernelDef::generated("sparse_cdn_cls_fwd", &[R, R, R, R, R, R, RW], gen_sparse_cdn_cls_fwd);

/// Kernel definition for `sparse_cdn_cls_bwd`.
pub(in crate::kernels::vision) static SPARSE_CDN_CLS_BWD: KernelDef =
    KernelDef::generated("sparse_cdn_cls_bwd", &[R, R, R, R, R, R, R, RW], gen_sparse_cdn_cls_bwd);

/// Kernel definition for `sparse_cdn_reduce_sum`.
pub(in crate::kernels::vision) static SPARSE_CDN_REDUCE_SUM: KernelDef =
    KernelDef::generated("sparse_cdn_reduce_sum", &[R, RW], gen_sparse_cdn_reduce_sum);

/// Precompile spec validation for all `sparse_cdn_*` kernels (called from `kernels::bounds`).
pub(crate) fn precompilable(name: &str, spec: &Spec) -> bool {
    let req_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), Some(SpecVal::Bool(_))));
    let u32_in =
        |k: &str, lo: u32, hi: u32| matches!(spec.get(k), Some(SpecVal::U32(v)) if (lo..=hi).contains(&v));
    let r_ok = || {
        matches!(
            spec.get("R"),
            Some(SpecVal::U32(r)) if r == 0 || (2..=MAX_REG_MAX).contains(&(r as usize))
        )
    };
    if spec.is_f16() || spec.is_subgroups() {
        return false;
    }
    match name {
        "sparse_cdn_decode_fwd" | "sparse_cdn_decode_bwd" => r_ok() && req_bools(&["HAS_MARGIN"]),
        "sparse_cdn_box_fwd" => r_ok() && req_bools(&["HAS_MARGIN", "HAS_IOU"]),
        "sparse_cdn_box_bwd" => {
            r_ok()
                && req_bools(&["HAS_MARGIN", "HAS_IOU", "NEED_BOX", "NEED_IOU"])
                && (spec.get_bool("NEED_BOX") || spec.get_bool("NEED_IOU"))
                && (!spec.get_bool("NEED_IOU") || spec.get_bool("HAS_IOU"))
        }
        "sparse_cdn_cls_fwd" | "sparse_cdn_cls_bwd" => {
            u32_in("CLS_KIND", 0, 2)
                && u32_in("NEG_MODE", 0, 3)
                && u32_in("QFL_MODE", 0, 3)
                && (spec.get_u32("CLS_KIND", 0) == 2 || spec.get_u32("QFL_MODE", 0) == 0)
                && req_bools(&["USES_QUALITY"])
        }
        "sparse_cdn_reduce_sum" => true,
        _ => false,
    }
}

/// Read-only `F32` buffer slice with explicit element offset (enables zero-copy views into packed `DnBatch`).
#[derive(Clone, Copy)]
pub struct BufSlice<'a> {
    /// Backing storage buffer.
    pub buf: &'a wgpu::Buffer,
    /// Starting element offset in `f32` units.
    pub offset: usize,
}

impl<'a> BufSlice<'a> {
    /// Construct a slice starting at element `offset`.
    #[inline]
    pub const fn new(buf: &'a wgpu::Buffer, offset: usize) -> Self {
        Self { buf, offset }
    }
}

/// Scalar hyperparameters for [`sparse_cdn_box_fwd`] and [`sparse_cdn_box_bwd`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdnBoxParams {
    /// Number of denoising queries (`N = B * N_dn`).
    pub n: usize,
    /// DFL bins per box side (`>= 2`).
    pub reg_max: usize,
    /// Pixels removed per side after DFL decode (`0..=4`).
    pub dfl_margin: u32,
    /// Input image width in pixels (`> 0`).
    pub img_w: f32,
    /// Input image height in pixels (`> 0`).
    pub img_h: f32,
    /// Combined box loss multiplier (`box_gain / norm_pos >= 0`).
    pub box_scale: f32,
    /// Combined IoU BCE loss multiplier (`iou_loss_gain / norm_pos >= 0`, `0` disables IoU term).
    pub iou_scale: f32,
}

/// Scalar hyperparameters for [`sparse_cdn_cls_fwd`] and [`sparse_cdn_cls_bwd`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdnClsParams {
    /// Number of denoising queries (`N = B * N_dn`).
    pub n: usize,
    /// Number of object classes (`nc`).
    pub nc: usize,
    /// Classification loss family (`Bce` / `Vfl` / `Qfl`).
    pub cls_loss: ClsLossKind,
    /// MAL background exponent (used when `cls_loss == ClsLossKind::Bce`, `0.0` = plain BCE).
    pub mal_gamma: f32,
    /// VFL negative weight `alpha` (used when `cls_loss == ClsLossKind::Vfl`).
    pub vfl_alpha: f32,
    /// VFL negative focal exponent `gamma` (used when `cls_loss == ClsLossKind::Vfl`).
    pub vfl_gamma: f32,
    /// QFL focal exponent `beta` (used when `cls_loss == ClsLossKind::Qfl`).
    pub qfl_beta: f32,
    /// Combined classification loss multiplier (`cls_gain / norm_pos >= 0`).
    pub cls_scale: f32,
}

#[inline]
fn r_spec_for(reg_max: usize) -> u32 {
    if reg_max <= MAX_REG_MAX { reg_max as u32 } else { 0 }
}

#[inline]
fn box_fwd_wgs(n: usize) -> usize {
    n.div_ceil(BOX_FWD_WG as usize).clamp(1, MAX_REDUCE_WGS)
}

#[inline]
fn cls_fwd_wgs(total: usize) -> usize {
    total.div_ceil(CLS_FWD_WG as usize).clamp(1, MAX_REDUCE_WGS)
}

fn check_f32_slice(
    ctx: &GpuContext,
    s: BufSlice<'_>,
    elems: usize,
    op: &'static str,
    label: &str,
) -> Result<()> {
    let end = s
        .offset
        .checked_add(elems)
        .ok_or_else(|| crate::error::GpuError::Limit(format!("{label}: offset + elems overflows")))?;
    check_u32_len(end, op)?;
    check_storage_buf_fit(ctx, s.buf, end, DType::F32, false, label)?;
    shape_error_if!(
        !s.buf.size().is_multiple_of(4),
        format!("{label}: storage buffer size {} must be a multiple of 4 bytes", s.buf.size())
    );
    Ok(())
}

fn check_f32_out(
    ctx: &GpuContext,
    buf: &wgpu::Buffer,
    elems: usize,
    op: &'static str,
    label: &str,
) -> Result<()> {
    check_u32_len(elems, op)?;
    check_storage_buf_fit(ctx, buf, elems, DType::F32, false, label)?;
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

fn check_box_params(p: &CdnBoxParams, op: &'static str) -> Result<usize> {
    shape_error_if!(p.reg_max < 2, format!("{op}: reg_max must be >= 2, got {}", p.reg_max));
    shape_error_if!(
        !p.img_w.is_finite() || p.img_w <= 0.0 || !p.img_h.is_finite() || p.img_h <= 0.0,
        format!("{op}: img_w/img_h must be finite and > 0, got ({}, {})", p.img_w, p.img_h)
    );
    shape_error_if!(
        !p.box_scale.is_finite() || p.box_scale < 0.0 || !p.iou_scale.is_finite() || p.iou_scale < 0.0,
        format!("{op}: box_scale/iou_scale must be finite and >= 0, got ({}, {})", p.box_scale, p.iou_scale)
    );
    prod(&[p.n, 4, p.reg_max])
}

fn cls_spec_and_scalars(p: &CdnClsParams, op: &'static str) -> Result<(Spec, f32, f32, f32)> {
    shape_error_if!(
        !p.cls_scale.is_finite() || p.cls_scale < 0.0,
        format!("{op}: cls_scale must be finite and >= 0, got {}", p.cls_scale)
    );
    let (cls_kind, neg_sc, neg_gm, qfl_beta, uses_quality) = match p.cls_loss {
        ClsLossKind::Bce => {
            shape_error_if!(
                !p.mal_gamma.is_finite() || p.mal_gamma < 0.0,
                format!("{op}: mal_gamma must be finite and >= 0, got {}", p.mal_gamma)
            );
            (0u32, 1.0f32, p.mal_gamma, 0.0f32, p.mal_gamma > 0.0)
        }
        ClsLossKind::Vfl => {
            shape_error_if!(
                !p.vfl_alpha.is_finite()
                    || p.vfl_alpha < 0.0
                    || !p.vfl_gamma.is_finite()
                    || p.vfl_gamma < 0.0,
                format!("{op}: invalid vfl_alpha={} / vfl_gamma={}", p.vfl_alpha, p.vfl_gamma)
            );
            (1u32, p.vfl_alpha, p.vfl_gamma, 0.0f32, true)
        }
        ClsLossKind::Qfl => {
            shape_error_if!(
                !p.qfl_beta.is_finite() || p.qfl_beta < 0.0,
                format!("{op}: qfl_beta must be finite and >= 0, got {}", p.qfl_beta)
            );
            (2u32, 1.0f32, p.qfl_beta, p.qfl_beta, true)
        }
    };
    let mode_of = |e: f32| -> u32 {
        if e == 0.0 {
            0
        } else if e == 1.0 {
            1
        } else if e == 2.0 {
            2
        } else {
            3
        }
    };
    let neg_mode = mode_of(neg_gm);
    let qfl_mode = if cls_kind == 2 { mode_of(qfl_beta) } else { 0 };
    let spec = Spec::new()
        .u32("CLS_KIND", cls_kind)
        .u32("NEG_MODE", neg_mode)
        .u32("QFL_MODE", qfl_mode)
        .bool("USES_QUALITY", uses_quality);
    Ok((spec, neg_sc, neg_gm, qfl_beta))
}

/// Single-dispatch non-grad softmax DFL decode: `box_logits [N, 4*R]` + `anchors [4, N]` -> `pd_boxes [N, 4]`.
pub fn sparse_cdn_decode_fwd(
    ctx: &GpuContext,
    box_logits: BufSlice<'_>,
    anchors: BufSlice<'_>,
    pd_boxes: &wgpu::Buffer,
    n: usize,
    reg_max: usize,
    dfl_margin: u32,
) -> Result<()> {
    const OP: &str = "sparse_cdn_decode_fwd";
    check_storage_slots(ctx, 3, OP)?;
    shape_error_if!(reg_max < 2, format!("{OP}: reg_max must be >= 2, got {reg_max}"));
    let box_elems = prod(&[n, 4, reg_max])?;
    let anc_elems = prod(&[4, n])?;
    let pd_elems = prod(&[n, 4])?;
    check_f32_slice(ctx, box_logits, box_elems, OP, "sparse_cdn_decode_fwd box_logits")?;
    check_f32_slice(ctx, anchors, anc_elems, OP, "sparse_cdn_decode_fwd anchors")?;
    check_f32_out(ctx, pd_boxes, pd_elems, OP, "sparse_cdn_decode_fwd pd_boxes")?;
    check_no_alias(
        OP,
        &[("pd_boxes", pd_boxes)],
        &[("box_logits", box_logits.buf), ("anchors", anchors.buf)],
    )?;
    if n == 0 {
        return Ok(());
    }
    let spec = Spec::new().u32("R", r_spec_for(reg_max)).bool("HAS_MARGIN", dfl_margin > 0);
    let kern = ctx.kernel(&SPARSE_CDN_DECODE_FWD, spec)?;
    let params =
        push_uz(Params::new(), &[n, reg_max, box_logits.offset, anchors.offset])?.f(dfl_margin as f32);
    ctx.dispatch(&kern, &[box_logits.buf, anchors.buf, pd_boxes], &params, ctx.grid_1d(n as u64, 64)?)
}

/// Single-dispatch analytical backward for iterative CDN decoded boxes (`grad_boxes [N, 4]` -> `grad_d_box [N, 4*R]`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_cdn_decode_bwd(
    ctx: &GpuContext,
    box_base: BufSlice<'_>,
    d_box: BufSlice<'_>,
    anchors: BufSlice<'_>,
    grad_boxes: BufSlice<'_>,
    grad_d_box: &wgpu::Buffer,
    n: usize,
    reg_max: usize,
    dfl_margin: u32,
) -> Result<()> {
    const OP: &str = "sparse_cdn_decode_bwd";
    check_storage_slots(ctx, 5, OP)?;
    shape_error_if!(reg_max < 2, format!("{OP}: reg_max must be >= 2, got {reg_max}"));
    let box_elems = prod(&[n, 4, reg_max])?;
    let anc_elems = prod(&[4, n])?;
    let gb_elems = prod(&[n, 4])?;
    check_f32_slice(ctx, box_base, box_elems, OP, "sparse_cdn_decode_bwd box_base")?;
    check_f32_slice(ctx, d_box, box_elems, OP, "sparse_cdn_decode_bwd d_box")?;
    check_f32_slice(ctx, anchors, anc_elems, OP, "sparse_cdn_decode_bwd anchors")?;
    check_f32_slice(ctx, grad_boxes, gb_elems, OP, "sparse_cdn_decode_bwd grad_boxes")?;
    check_f32_out(ctx, grad_d_box, box_elems, OP, "sparse_cdn_decode_bwd grad_d_box")?;
    check_no_alias(
        OP,
        &[("grad_d_box", grad_d_box)],
        &[
            ("box_base", box_base.buf),
            ("d_box", d_box.buf),
            ("anchors", anchors.buf),
            ("grad_boxes", grad_boxes.buf),
        ],
    )?;
    if n == 0 {
        return Ok(());
    }
    let spec = Spec::new().u32("R", r_spec_for(reg_max)).bool("HAS_MARGIN", dfl_margin > 0);
    let kern = ctx.kernel(&SPARSE_CDN_DECODE_BWD, spec)?;
    let params = push_uz(
        Params::new(),
        &[n, reg_max, box_base.offset, d_box.offset, anchors.offset, grad_boxes.offset],
    )?
    .f(dfl_margin as f32);
    ctx.dispatch(
        &kern,
        &[box_base.buf, d_box.buf, anchors.buf, grad_boxes.buf, grad_d_box],
        &params,
        ctx.grid_1d(n as u64, 64)?,
    )
}

/// Fused CDN box DFL decode + CIoU + Charbonnier L1 + optional IoU BCE forward.
/// Writes `pd_boxes [N, 4]`, detached `iou_det [N]`, and scalar `loss_out [1]` (1 dispatch for `N <= 128`,
/// 2 dispatches with deterministic binary-tree reduction for `N > 128`).
#[allow(clippy::too_many_arguments)]
pub fn sparse_cdn_box_fwd(
    ctx: &GpuContext,
    box_base: BufSlice<'_>,
    d_box: BufSlice<'_>,
    anchors: BufSlice<'_>,
    gt_boxes: BufSlice<'_>,
    d_iou: Option<BufSlice<'_>>,
    pd_boxes: &wgpu::Buffer,
    iou_det: &wgpu::Buffer,
    loss_out: &wgpu::Buffer,
    p: &CdnBoxParams,
) -> Result<()> {
    const OP: &str = "sparse_cdn_box_fwd";
    check_storage_slots(ctx, 8, OP)?;
    let box_elems = check_box_params(p, OP)?;
    let anc_elems = prod(&[4, p.n])?;
    let box4_elems = prod(&[p.n, 4])?;
    check_f32_slice(ctx, box_base, box_elems, OP, "sparse_cdn_box_fwd box_base")?;
    check_f32_slice(ctx, d_box, box_elems, OP, "sparse_cdn_box_fwd d_box")?;
    check_f32_slice(ctx, anchors, anc_elems, OP, "sparse_cdn_box_fwd anchors")?;
    check_f32_slice(ctx, gt_boxes, box4_elems, OP, "sparse_cdn_box_fwd gt_boxes")?;
    let has_iou = d_iou.is_some() && p.iou_scale > 0.0;
    if let Some(di) = d_iou {
        check_f32_slice(ctx, di, p.n, OP, "sparse_cdn_box_fwd d_iou")?;
    }
    check_f32_out(ctx, pd_boxes, box4_elems, OP, "sparse_cdn_box_fwd pd_boxes")?;
    check_f32_out(ctx, iou_det, p.n, OP, "sparse_cdn_box_fwd iou_det")?;
    check_f32_out(ctx, loss_out, 1, OP, "sparse_cdn_box_fwd loss_out")?;
    let diou_slice = d_iou.unwrap_or(d_box);
    check_no_alias(
        OP,
        &[("pd_boxes", pd_boxes), ("iou_det", iou_det), ("loss_out", loss_out)],
        &[
            ("box_base", box_base.buf),
            ("d_box", d_box.buf),
            ("anchors", anchors.buf),
            ("gt_boxes", gt_boxes.buf),
            ("d_iou", diou_slice.buf),
        ],
    )?;
    if p.n == 0 {
        fill_words(ctx, loss_out, 1, 0, 0)?;
        return Ok(());
    }

    let num_wgs = box_fwd_wgs(p.n);
    let part_buf = (num_wgs > 1).then(|| ctx.alloc((num_wgs as u64) * 4)).transpose()?;
    let loss_target = part_buf.as_ref().map_or(loss_out, |b| b.raw());

    let spec = Spec::new()
        .u32("R", r_spec_for(p.reg_max))
        .bool("HAS_MARGIN", p.dfl_margin > 0)
        .bool("HAS_IOU", has_iou);
    let kern = ctx.kernel(&SPARSE_CDN_BOX_FWD, spec)?;
    let params = push_uz(
        Params::new(),
        &[
            p.n,
            p.reg_max,
            num_wgs,
            box_base.offset,
            d_box.offset,
            anchors.offset,
            gt_boxes.offset,
            if has_iou { diou_slice.offset } else { 0 },
        ],
    )?
    .f(p.dfl_margin as f32)
    .f(p.img_w)
    .f(p.img_h)
    .f(p.box_scale)
    .f(if has_iou { p.iou_scale } else { 0.0 });
    ctx.dispatch(
        &kern,
        &[box_base.buf, d_box.buf, anchors.buf, gt_boxes.buf, diou_slice.buf, pd_boxes, iou_det, loss_target],
        &params,
        ctx.grid_1d(num_wgs as u64 * BOX_FWD_WG as u64, BOX_FWD_WG)?,
    )?;

    if let Some(part) = &part_buf {
        let rk = ctx.kernel(&SPARSE_CDN_REDUCE_SUM, Spec::new())?;
        let rp = Params::new().uz(num_wgs)?.f(1.0);
        ctx.dispatch(&rk, &[part.raw(), loss_out], &rp, [1, 1, 1])?;
    }
    Ok(())
}

/// Fused CDN box + optional IoU BCE analytical backward (1 dispatch, zero float atomics).
#[allow(clippy::too_many_arguments)]
pub fn sparse_cdn_box_bwd(
    ctx: &GpuContext,
    box_base: BufSlice<'_>,
    d_box: BufSlice<'_>,
    anchors: BufSlice<'_>,
    gt_boxes: BufSlice<'_>,
    d_iou: Option<BufSlice<'_>>,
    grad_out: BufSlice<'_>,
    grad_d_box: Option<&wgpu::Buffer>,
    grad_d_iou: Option<&wgpu::Buffer>,
    p: &CdnBoxParams,
) -> Result<()> {
    const OP: &str = "sparse_cdn_box_bwd";
    check_storage_slots(ctx, 8, OP)?;
    let box_elems = check_box_params(p, OP)?;
    let anc_elems = prod(&[4, p.n])?;
    let box4_elems = prod(&[p.n, 4])?;
    check_f32_slice(ctx, box_base, box_elems, OP, "sparse_cdn_box_bwd box_base")?;
    check_f32_slice(ctx, d_box, box_elems, OP, "sparse_cdn_box_bwd d_box")?;
    check_f32_slice(ctx, anchors, anc_elems, OP, "sparse_cdn_box_bwd anchors")?;
    check_f32_slice(ctx, gt_boxes, box4_elems, OP, "sparse_cdn_box_bwd gt_boxes")?;
    let has_iou = d_iou.is_some() && p.iou_scale > 0.0;
    if let Some(di) = d_iou {
        check_f32_slice(ctx, di, p.n, OP, "sparse_cdn_box_bwd d_iou")?;
    }
    check_f32_slice(ctx, grad_out, 1, OP, "sparse_cdn_box_bwd grad_out")?;
    let mut outputs = Vec::with_capacity(2);
    if let Some(gb) = grad_d_box {
        check_f32_out(ctx, gb, box_elems, OP, "sparse_cdn_box_bwd grad_d_box")?;
        outputs.push(("grad_d_box", gb));
    }
    if let Some(gi) = grad_d_iou {
        check_f32_out(ctx, gi, p.n, OP, "sparse_cdn_box_bwd grad_d_iou")?;
        outputs.push(("grad_d_iou", gi));
    }
    let diou_slice = d_iou.unwrap_or(d_box);
    check_no_alias(
        OP,
        &outputs,
        &[
            ("box_base", box_base.buf),
            ("d_box", d_box.buf),
            ("anchors", anchors.buf),
            ("gt_boxes", gt_boxes.buf),
            ("d_iou", diou_slice.buf),
            ("grad_out", grad_out.buf),
        ],
    )?;

    let need_box = grad_d_box.is_some();
    let need_iou = grad_d_iou.is_some() && has_iou;
    if let Some(gi) = grad_d_iou
        && !has_iou
    {
        fill_words(ctx, gi, p.n, 0, 0)?;
    }
    if !(need_box || need_iou) || p.n == 0 {
        return Ok(());
    }

    let scratch_box = (!need_box).then(|| ctx.alloc(4)).transpose()?;
    let scratch_iou = (!need_iou).then(|| ctx.alloc(4)).transpose()?;
    let out_box = grad_d_box.unwrap_or_else(|| scratch_box.as_ref().expect("scratch_box").raw());
    let out_iou = if need_iou {
        grad_d_iou.expect("grad_d_iou")
    } else {
        scratch_iou.as_ref().expect("scratch_iou").raw()
    };

    let spec = Spec::new()
        .u32("R", r_spec_for(p.reg_max))
        .bool("HAS_MARGIN", p.dfl_margin > 0)
        .bool("HAS_IOU", has_iou)
        .bool("NEED_BOX", need_box)
        .bool("NEED_IOU", need_iou);
    let kern = ctx.kernel(&SPARSE_CDN_BOX_BWD, spec)?;
    let params = push_uz(
        Params::new(),
        &[
            p.n,
            p.reg_max,
            box_base.offset,
            d_box.offset,
            anchors.offset,
            gt_boxes.offset,
            if has_iou { diou_slice.offset } else { 0 },
            grad_out.offset,
        ],
    )?
    .f(p.dfl_margin as f32)
    .f(p.img_w)
    .f(p.img_h)
    .f(p.box_scale)
    .f(if has_iou { p.iou_scale } else { 0.0 });
    ctx.dispatch(
        &kern,
        &[box_base.buf, d_box.buf, anchors.buf, gt_boxes.buf, diou_slice.buf, grad_out.buf, out_box, out_iou],
        &params,
        ctx.grid_1d(p.n as u64, 64)?,
    )
}

/// Fused CDN classification loss forward supporting Plain BCE, MAL, VFL, and QFL (1 dispatch for
/// `N*nc <= 256`, 2 dispatches with deterministic binary-tree reduction otherwise).
#[allow(clippy::too_many_arguments)]
pub fn sparse_cdn_cls_fwd(
    ctx: &GpuContext,
    cls_base: BufSlice<'_>,
    d_cls: BufSlice<'_>,
    pos_onehot: BufSlice<'_>,
    pos_weight: BufSlice<'_>,
    active_mask: BufSlice<'_>,
    iou_det: BufSlice<'_>,
    loss_out: &wgpu::Buffer,
    p: &CdnClsParams,
) -> Result<()> {
    const OP: &str = "sparse_cdn_cls_fwd";
    check_storage_slots(ctx, 7, OP)?;
    let (spec, neg_sc, neg_gm, qfl_beta) = cls_spec_and_scalars(p, OP)?;
    let total = prod(&[p.n, p.nc])?;
    check_f32_slice(ctx, cls_base, total, OP, "sparse_cdn_cls_fwd cls_base")?;
    check_f32_slice(ctx, d_cls, total, OP, "sparse_cdn_cls_fwd d_cls")?;
    check_f32_slice(ctx, pos_onehot, total, OP, "sparse_cdn_cls_fwd pos_onehot")?;
    check_f32_slice(ctx, pos_weight, p.n, OP, "sparse_cdn_cls_fwd pos_weight")?;
    check_f32_slice(ctx, active_mask, p.n, OP, "sparse_cdn_cls_fwd active_mask")?;
    check_f32_slice(ctx, iou_det, p.n, OP, "sparse_cdn_cls_fwd iou_det")?;
    check_f32_out(ctx, loss_out, 1, OP, "sparse_cdn_cls_fwd loss_out")?;
    check_no_alias(
        OP,
        &[("loss_out", loss_out)],
        &[
            ("cls_base", cls_base.buf),
            ("d_cls", d_cls.buf),
            ("pos_onehot", pos_onehot.buf),
            ("pos_weight", pos_weight.buf),
            ("active_mask", active_mask.buf),
            ("iou_det", iou_det.buf),
        ],
    )?;
    if total == 0 {
        fill_words(ctx, loss_out, 1, 0, 0)?;
        return Ok(());
    }

    let num_wgs = cls_fwd_wgs(total);
    let part_buf = (num_wgs > 1).then(|| ctx.alloc((num_wgs as u64) * 4)).transpose()?;
    let loss_target = part_buf.as_ref().map_or(loss_out, |b| b.raw());
    let kern = ctx.kernel(&SPARSE_CDN_CLS_FWD, spec)?;
    let params = push_uz(
        Params::new(),
        &[
            total,
            p.nc,
            num_wgs,
            cls_base.offset,
            d_cls.offset,
            pos_onehot.offset,
            pos_weight.offset,
            active_mask.offset,
            iou_det.offset,
        ],
    )?
    .f(neg_sc)
    .f(neg_gm)
    .f(qfl_beta)
    .f(if num_wgs == 1 { p.cls_scale } else { 1.0 });
    ctx.dispatch(
        &kern,
        &[cls_base.buf, d_cls.buf, pos_onehot.buf, pos_weight.buf, active_mask.buf, iou_det.buf, loss_target],
        &params,
        ctx.grid_1d(num_wgs as u64 * CLS_FWD_WG as u64, CLS_FWD_WG)?,
    )?;

    if let Some(part) = &part_buf {
        let rk = ctx.kernel(&SPARSE_CDN_REDUCE_SUM, Spec::new())?;
        let rp = Params::new().uz(num_wgs)?.f(p.cls_scale);
        ctx.dispatch(&rk, &[part.raw(), loss_out], &rp, [1, 1, 1])?;
    }
    Ok(())
}

/// Fused CDN classification loss analytical backward supporting Plain BCE, MAL, VFL, and QFL (1 dispatch).
#[allow(clippy::too_many_arguments)]
pub fn sparse_cdn_cls_bwd(
    ctx: &GpuContext,
    cls_base: BufSlice<'_>,
    d_cls: BufSlice<'_>,
    pos_onehot: BufSlice<'_>,
    pos_weight: BufSlice<'_>,
    active_mask: BufSlice<'_>,
    iou_det: BufSlice<'_>,
    grad_out: BufSlice<'_>,
    grad_d_cls: &wgpu::Buffer,
    p: &CdnClsParams,
) -> Result<()> {
    const OP: &str = "sparse_cdn_cls_bwd";
    check_storage_slots(ctx, 8, OP)?;
    let (spec, neg_sc, neg_gm, qfl_beta) = cls_spec_and_scalars(p, OP)?;
    let total = prod(&[p.n, p.nc])?;
    check_f32_slice(ctx, cls_base, total, OP, "sparse_cdn_cls_bwd cls_base")?;
    check_f32_slice(ctx, d_cls, total, OP, "sparse_cdn_cls_bwd d_cls")?;
    check_f32_slice(ctx, pos_onehot, total, OP, "sparse_cdn_cls_bwd pos_onehot")?;
    check_f32_slice(ctx, pos_weight, p.n, OP, "sparse_cdn_cls_bwd pos_weight")?;
    check_f32_slice(ctx, active_mask, p.n, OP, "sparse_cdn_cls_bwd active_mask")?;
    check_f32_slice(ctx, iou_det, p.n, OP, "sparse_cdn_cls_bwd iou_det")?;
    check_f32_slice(ctx, grad_out, 1, OP, "sparse_cdn_cls_bwd grad_out")?;
    check_f32_out(ctx, grad_d_cls, total, OP, "sparse_cdn_cls_bwd grad_d_cls")?;
    check_no_alias(
        OP,
        &[("grad_d_cls", grad_d_cls)],
        &[
            ("cls_base", cls_base.buf),
            ("d_cls", d_cls.buf),
            ("pos_onehot", pos_onehot.buf),
            ("pos_weight", pos_weight.buf),
            ("active_mask", active_mask.buf),
            ("iou_det", iou_det.buf),
            ("grad_out", grad_out.buf),
        ],
    )?;
    if total == 0 {
        return Ok(());
    }
    let kern = ctx.kernel(&SPARSE_CDN_CLS_BWD, spec)?;
    let params = push_uz(
        Params::new(),
        &[
            total,
            p.nc,
            cls_base.offset,
            d_cls.offset,
            pos_onehot.offset,
            pos_weight.offset,
            active_mask.offset,
            iou_det.offset,
            grad_out.offset,
        ],
    )?
    .f(neg_sc)
    .f(neg_gm)
    .f(qfl_beta)
    .f(p.cls_scale);
    ctx.dispatch(
        &kern,
        &[
            cls_base.buf,
            d_cls.buf,
            pos_onehot.buf,
            pos_weight.buf,
            active_mask.buf,
            iou_det.buf,
            grad_out.buf,
            grad_d_cls,
        ],
        &params,
        ctx.grid_1d(total as u64, 256)?,
    )
}
