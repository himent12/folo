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

use super::fdr_mhc::{check_aligned_storage_fit, check_u32_len};
use crate::DType;
use crate::context::GpuContext;
use crate::detect::ClsLossKind;
use crate::error::Result;
use crate::kernels::detect::MAX_REG_MAX;
use crate::kernels::strided::fill_words;
use crate::kernels::{check_no_rw_alias, check_no_rw_alias_opt, check_storage_slots, prod, push_f, push_uz};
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
    let u32_in = |k, lo: u32, hi: u32| matches!(spec.get(k), Some(SpecVal::U32(v)) if (lo..=hi).contains(&v));
    let r_ok = || matches!(spec.get("R"), Some(SpecVal::U32(r)) if r == 0 || (2..=MAX_REG_MAX).contains(&(r as usize)));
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

fn check_f32_slices(ctx: &GpuContext, items: &[(BufSlice<'_>, usize, &str)], op: &'static str) -> Result<()> {
    for &(s, elems, label) in items {
        let end = s
            .offset
            .checked_add(elems)
            .ok_or_else(|| crate::error::GpuError::Limit(format!("{label}: offset + elems overflows")))?;
        check_u32_len(end, op)?;
        check_aligned_storage_fit(ctx, s.buf, end, DType::F32, label)?;
    }
    Ok(())
}

fn check_f32_outs(ctx: &GpuContext, items: &[(&wgpu::Buffer, usize, &str)], op: &'static str) -> Result<()> {
    for &(buf, elems, label) in items {
        check_u32_len(elems, op)?;
        check_aligned_storage_fit(ctx, buf, elems, DType::F32, label)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_box_inputs<'a>(
    ctx: &GpuContext,
    box_base: BufSlice<'a>,
    d_box: BufSlice<'a>,
    anchors: BufSlice<'a>,
    gt_boxes: BufSlice<'a>,
    d_iou: Option<BufSlice<'a>>,
    p: &CdnBoxParams,
    op: &'static str,
) -> Result<(usize, usize, bool, BufSlice<'a>)> {
    shape_error_if!(p.reg_max < 2, format!("{op}: reg_max must be >= 2, got {}", p.reg_max));
    shape_error_if!(
        !p.img_w.is_finite() || p.img_w <= 0.0 || !p.img_h.is_finite() || p.img_h <= 0.0,
        format!("{op}: img_w/img_h must be finite and > 0, got ({}, {})", p.img_w, p.img_h)
    );
    shape_error_if!(
        !p.box_scale.is_finite() || p.box_scale < 0.0 || !p.iou_scale.is_finite() || p.iou_scale < 0.0,
        format!("{op}: box_scale/iou_scale must be finite and >= 0, got ({}, {})", p.box_scale, p.iou_scale)
    );
    let (box_elems, anc_elems, box4_elems) =
        (prod(&[p.n, 4, p.reg_max])?, prod(&[4, p.n])?, prod(&[p.n, 4])?);
    check_f32_slices(
        ctx,
        &[
            (box_base, box_elems, "box_base"),
            (d_box, box_elems, "d_box"),
            (anchors, anc_elems, "anchors"),
            (gt_boxes, box4_elems, "gt_boxes"),
        ],
        op,
    )?;
    if let Some(di) = d_iou {
        check_f32_slices(ctx, &[(di, p.n, "d_iou")], op)?;
    }
    Ok((box_elems, box4_elems, d_iou.is_some() && p.iou_scale > 0.0, d_iou.unwrap_or(d_box)))
}

#[allow(clippy::too_many_arguments)]
fn check_cls_inputs(
    ctx: &GpuContext,
    slices: [BufSlice<'_>; 6],
    p: &CdnClsParams,
    op: &'static str,
) -> Result<usize> {
    let total = prod(&[p.n, p.nc])?;
    check_f32_slices(
        ctx,
        &[
            (slices[0], total, "cls_base"),
            (slices[1], total, "d_cls"),
            (slices[2], total, "pos_onehot"),
            (slices[3], p.n, "pos_weight"),
            (slices[4], p.n, "active_mask"),
            (slices[5], p.n, "iou_det"),
        ],
        op,
    )?;
    Ok(total)
}

fn dispatch_reduce_sum(
    ctx: &GpuContext,
    part_buf: Option<&wgpu::Buffer>,
    loss_out: &wgpu::Buffer,
    num_wgs: usize,
    scale: f32,
) -> Result<()> {
    if let Some(part) = part_buf {
        let rk = ctx.kernel(&SPARSE_CDN_REDUCE_SUM, Spec::new())?;
        ctx.dispatch(&rk, &[part, loss_out], &Params::new().uz(num_wgs)?.f(scale), [1, 1, 1])?;
    }
    Ok(())
}

fn box_uniforms(uz: &[usize], p: &CdnBoxParams, has_iou: bool) -> Result<Params> {
    Ok(push_f(
        push_uz(Params::new(), uz)?,
        &[p.dfl_margin as f32, p.img_w, p.img_h, p.box_scale, if has_iou { p.iou_scale } else { 0.0 }],
    ))
}

fn cls_spec_and_scalars(p: &CdnClsParams, op: &'static str) -> Result<(Spec, f32, f32, f32)> {
    let check_nonneg = |v: f32, name: &str| -> Result<()> {
        shape_error_if!(!v.is_finite() || v < 0.0, format!("{op}: {name} must be finite and >= 0, got {v}"));
        Ok(())
    };
    check_nonneg(p.cls_scale, "cls_scale")?;
    let (cls_kind, neg_sc, neg_gm, qfl_beta, uses_quality) = match p.cls_loss {
        ClsLossKind::Bce => {
            check_nonneg(p.mal_gamma, "mal_gamma")?;
            (0u32, 1.0f32, p.mal_gamma, 0.0f32, p.mal_gamma > 0.0)
        }
        ClsLossKind::Vfl => {
            check_nonneg(p.vfl_alpha, "vfl_alpha")?;
            check_nonneg(p.vfl_gamma, "vfl_gamma")?;
            (1, p.vfl_alpha, p.vfl_gamma, 0.0, true)
        }
        ClsLossKind::Qfl => {
            check_nonneg(p.qfl_beta, "qfl_beta")?;
            (2, 1.0, p.qfl_beta, p.qfl_beta, true)
        }
    };
    let mode_of = |e: f32| {
        if e == 0.0 {
            0u32
        } else if e == 1.0 {
            1
        } else if e == 2.0 {
            2
        } else {
            3
        }
    };
    let spec = Spec::new()
        .u32("CLS_KIND", cls_kind)
        .u32("NEG_MODE", mode_of(neg_gm))
        .u32("QFL_MODE", if cls_kind == 2 { mode_of(qfl_beta) } else { 0 })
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
    let (box_elems, anc_elems, pd_elems) = (prod(&[n, 4, reg_max])?, prod(&[4, n])?, prod(&[n, 4])?);
    check_f32_slices(
        ctx,
        &[(box_logits, box_elems, "decode_fwd box_logits"), (anchors, anc_elems, "decode_fwd anchors")],
        OP,
    )?;
    check_f32_outs(ctx, &[(pd_boxes, pd_elems, "decode_fwd pd_boxes")], OP)?;
    check_no_rw_alias(&[box_logits.buf, anchors.buf], &[pd_boxes], OP)?;
    if n == 0 {
        return Ok(());
    }
    let kern = ctx.kernel(
        &SPARSE_CDN_DECODE_FWD,
        Spec::new().u32("R", r_spec_for(reg_max)).bool("HAS_MARGIN", dfl_margin > 0),
    )?;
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
    let (box_elems, anc_elems, gb_elems) = (prod(&[n, 4, reg_max])?, prod(&[4, n])?, prod(&[n, 4])?);
    check_f32_slices(
        ctx,
        &[
            (box_base, box_elems, "decode_bwd box_base"),
            (d_box, box_elems, "decode_bwd d_box"),
            (anchors, anc_elems, "decode_bwd anchors"),
            (grad_boxes, gb_elems, "decode_bwd grad_boxes"),
        ],
        OP,
    )?;
    check_f32_outs(ctx, &[(grad_d_box, box_elems, "decode_bwd grad_d_box")], OP)?;
    check_no_rw_alias(&[box_base.buf, d_box.buf, anchors.buf, grad_boxes.buf], &[grad_d_box], OP)?;
    if n == 0 {
        return Ok(());
    }
    let kern = ctx.kernel(
        &SPARSE_CDN_DECODE_BWD,
        Spec::new().u32("R", r_spec_for(reg_max)).bool("HAS_MARGIN", dfl_margin > 0),
    )?;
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
    let (_, box4_elems, has_iou, diou_slice) =
        check_box_inputs(ctx, box_base, d_box, anchors, gt_boxes, d_iou, p, OP)?;
    check_f32_outs(
        ctx,
        &[
            (pd_boxes, box4_elems, "box_fwd pd_boxes"),
            (iou_det, p.n, "box_fwd iou_det"),
            (loss_out, 1, "box_fwd loss_out"),
        ],
        OP,
    )?;
    let reads = [box_base.buf, d_box.buf, anchors.buf, gt_boxes.buf, diou_slice.buf];
    check_no_rw_alias(&reads, &[pd_boxes, iou_det, loss_out], OP)?;
    if p.n == 0 {
        return fill_words(ctx, loss_out, 1, 0, 0);
    }
    let num_wgs = p.n.div_ceil(BOX_FWD_WG as usize).clamp(1, MAX_REDUCE_WGS);
    let part_buf = (num_wgs > 1).then(|| ctx.alloc((num_wgs as u64) * 4)).transpose()?;
    let loss_target = part_buf.as_ref().map_or(loss_out, |b| b.raw());
    let spec = Spec::new()
        .u32("R", r_spec_for(p.reg_max))
        .bool("HAS_MARGIN", p.dfl_margin > 0)
        .bool("HAS_IOU", has_iou);
    let kern = ctx.kernel(&SPARSE_CDN_BOX_FWD, spec)?;
    let params = box_uniforms(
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
        p,
        has_iou,
    )?;
    ctx.dispatch(
        &kern,
        &[reads[0], reads[1], reads[2], reads[3], reads[4], pd_boxes, iou_det, loss_target],
        &params,
        ctx.grid_1d(num_wgs as u64 * BOX_FWD_WG as u64, BOX_FWD_WG)?,
    )?;
    dispatch_reduce_sum(ctx, part_buf.as_ref().map(|b| b.raw()), loss_out, num_wgs, 1.0)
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
    let (box_elems, _, has_iou, diou_slice) =
        check_box_inputs(ctx, box_base, d_box, anchors, gt_boxes, d_iou, p, OP)?;
    check_f32_slices(ctx, &[(grad_out, 1, "box_bwd grad_out")], OP)?;
    if let Some(gb) = grad_d_box {
        check_f32_outs(ctx, &[(gb, box_elems, "box_bwd grad_d_box")], OP)?;
    }
    if let Some(gi) = grad_d_iou {
        check_f32_outs(ctx, &[(gi, p.n, "box_bwd grad_d_iou")], OP)?;
    }
    let reads = [box_base.buf, d_box.buf, anchors.buf, gt_boxes.buf, diou_slice.buf, grad_out.buf];
    check_no_rw_alias_opt(&reads.map(Some), &[grad_d_box, grad_d_iou], OP)?;
    let (need_box, need_iou) = (grad_d_box.is_some(), grad_d_iou.is_some() && has_iou);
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
    let params = box_uniforms(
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
        p,
        has_iou,
    )?;
    ctx.dispatch(
        &kern,
        &[reads[0], reads[1], reads[2], reads[3], reads[4], reads[5], out_box, out_iou],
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
    let slices = [cls_base, d_cls, pos_onehot, pos_weight, active_mask, iou_det];
    let total = check_cls_inputs(ctx, slices, p, OP)?;
    check_f32_outs(ctx, &[(loss_out, 1, "cls_fwd loss_out")], OP)?;
    let reads = slices.map(|s| s.buf);
    check_no_rw_alias(&reads, &[loss_out], OP)?;
    if total == 0 {
        return fill_words(ctx, loss_out, 1, 0, 0);
    }
    let num_wgs = total.div_ceil(CLS_FWD_WG as usize).clamp(1, MAX_REDUCE_WGS);
    let part_buf = (num_wgs > 1).then(|| ctx.alloc((num_wgs as u64) * 4)).transpose()?;
    let loss_target = part_buf.as_ref().map_or(loss_out, |b| b.raw());
    let kern = ctx.kernel(&SPARSE_CDN_CLS_FWD, spec)?;
    let params = push_f(
        push_uz(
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
        )?,
        &[neg_sc, neg_gm, qfl_beta, if num_wgs == 1 { p.cls_scale } else { 1.0 }],
    );
    ctx.dispatch(
        &kern,
        &[reads[0], reads[1], reads[2], reads[3], reads[4], reads[5], loss_target],
        &params,
        ctx.grid_1d(num_wgs as u64 * CLS_FWD_WG as u64, CLS_FWD_WG)?,
    )?;
    dispatch_reduce_sum(ctx, part_buf.as_ref().map(|b| b.raw()), loss_out, num_wgs, p.cls_scale)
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
    let slices = [cls_base, d_cls, pos_onehot, pos_weight, active_mask, iou_det];
    let total = check_cls_inputs(ctx, slices, p, OP)?;
    check_f32_slices(ctx, &[(grad_out, 1, "cls_bwd grad_out")], OP)?;
    check_f32_outs(ctx, &[(grad_d_cls, total, "cls_bwd grad_d_cls")], OP)?;
    let reads =
        [cls_base.buf, d_cls.buf, pos_onehot.buf, pos_weight.buf, active_mask.buf, iou_det.buf, grad_out.buf];
    check_no_rw_alias(&reads, &[grad_d_cls], OP)?;
    if total == 0 {
        return Ok(());
    }
    let kern = ctx.kernel(&SPARSE_CDN_CLS_BWD, spec)?;
    let params = push_f(
        push_uz(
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
        )?,
        &[neg_sc, neg_gm, qfl_beta, p.cls_scale],
    );
    ctx.dispatch(
        &kern,
        &[reads[0], reads[1], reads[2], reads[3], reads[4], reads[5], reads[6], grad_d_cls],
        &params,
        ctx.grid_1d(total as u64, 256)?,
    )
}
