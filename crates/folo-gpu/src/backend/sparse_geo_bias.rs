//! Differentiable fused WebGPU-portable pairwise geometric relation bias wrapper
//! ([`try_sparse_geo_bias`]) for `SparseQueryRefiner`.

use folo_core::{DType as CoreDType, Result, Tensor};

use super::bilinear_pts::try_with_views_bounded;
use super::convert::{Core, kdt};
use super::storage::{alloc_poison_min4, alloc_poison_opt, dense_raw_views, wrap_opt};
use super::tensor_from_buffer;
use super::validate::{
    all_storage_fit, check_devices_eq, check_empty_views, check_gens, check_views_dev_dt,
    checked_shape_numel, clear_opt_buf, ctx_ready, is_gpu_float, prep_bwd_grad, work_float_dt,
};
use crate::DType;
use crate::kernels::vision::{
    self, SPARSE_GEO_BIAS_MAX_HEADS, SPARSE_GEO_BIAS_MAX_HIDDEN, sparse_geo_bias_bwd_param_splits,
};
use crate::pool::GpuBuffer;
use crate::profile;

/// Differentiable fused GPU pairwise geometric relation bias for `SparseQueryRefiner`:
/// given `boxes: [B, N, 4]` (`F32`, `[x1, y1, x2, y2]` in input pixels),
/// `w1: [H_geo, 5]` (`F32`/`F16`), `b1: [H_geo]` (`F32`/`F16`), and
/// `w2: [heads, H_geo]` (`F32`/`F16`) with `1 <= H_geo <= 32` and `1 <= heads <= 32`,
/// computes the exact 5-D geometric relation features
/// `[log(|cx_i - cx_j|/w_i + 1e-3), log(|cy_i - cy_j|/h_i + 1e-3), log(clamp(w_j/w_i, 1e-4, 1e4)),
/// log(clamp(h_j/h_i, 1e-4, 1e4)), IoU(b_i, b_j)]` (with `bw = max(x2 - x1, 1e-3)`,
/// `bh = max(y2 - y1, 1e-3)`, `|dc| = sqrt(dc² + 1e-6)`) followed by `w2 @ SiLU(w1 @ r + b1)`
/// completely in registers in a single dispatch and writes `out: [B, heads, N, N]` in `F32`.
///
/// Under `!is_grad_enabled()` (or detached inputs), runs in 1 dispatch (`sparse_geo_bias_fwd`) with
/// zero autograd tape overhead (`ForwardPlans`-compatible). Under `is_grad_enabled()`, attaches a
/// [`Tensor::custom_op_only_saved`] node saving **only** the compact `(boxes, w1, b1, w2)` inputs
/// (zero `[B, N, N, *]` intermediate retention) and computes bitwise-deterministic, atomic-free
/// gradients for any requested subset of `(d_boxes, d_w1, d_b1, d_w2)`. When `!shader_f16` and any
/// weight/bias is `F16`, casts to `F32` on-device preserving autograd with zero host syncs.
///
/// Returns `Ok(None)` on CPU or when shapes, dtypes, `H_geo`/`heads` bounds, or storage limits fall
/// outside the kernel contract; returns `Err(DeviceMismatch)` when inputs live on different devices.
pub fn try_sparse_geo_bias(boxes: &Tensor, w1: &Tensor, b1: &Tensor, w2: &Tensor) -> Result<Option<Tensor>> {
    const OP: &str = "sparse_geo_bias";
    const OP_BWD: &str = "sparse_geo_bias_bwd";
    const OP_NODE: &str = "sparse_geo_bias_gpu";

    let dev = boxes.device();
    check_devices_eq(OP, dev, &[w1.device(), b1.device(), w2.device()])?;
    let (w1_dt, b1_dt, w2_dt) = (w1.dtype(), b1.dtype(), w2.dtype());
    if dev.is_cpu() || boxes.dtype() != CoreDType::F32 || ![w1_dt, b1_dt, w2_dt].into_iter().all(is_gpu_float)
    {
        return Ok(None);
    }
    let (Ok((b, n, c4)), Ok((h_geo, c5)), &[h_b1], Ok((heads, h_w2))) =
        (boxes.dims3(), w1.dims2(), b1.dims(), w2.dims2())
    else {
        return Ok(None);
    };
    if c4 != 4
        || c5 != 5
        || h_b1 != h_geo
        || h_w2 != h_geo
        || !(1..=SPARSE_GEO_BIAS_MAX_HIDDEN).contains(&h_geo)
        || !(1..=SPARSE_GEO_BIAS_MAX_HEADS).contains(&heads)
    {
        return Ok(None);
    }

    let (Some(bn), Some(boxes_elems), Some(out_elems), Some(fwd_wgs)) = (
        b.checked_mul(n),
        checked_shape_numel(&[b, n, 4]),
        checked_shape_numel(&[b, heads, n, n]),
        b.checked_mul(n.div_ceil(8)).and_then(|v| v.checked_mul(n.div_ceil(32))),
    ) else {
        return Ok(None);
    };
    let (w1_elems, b1_elems, w2_elems) = (h_geo * 5, h_geo, heads * h_geo);
    if boxes_elems.max(out_elems).max(fwd_wgs).max(bn) > u32::MAX as usize {
        return Ok(None);
    }

    let (need_boxes, need_w1, need_b1, need_w2) = if folo_core::is_grad_enabled() {
        (boxes.requires_grad(), w1.requires_grad(), b1.requires_grad(), w2.requires_grad())
    } else {
        (false, false, false, false)
    };
    let need_params = need_w1 || need_b1 || need_w2;
    let track = need_boxes || need_params;
    let Some(ctx) = ctx_ready(dev, if track { 6 } else { 5 }, false) else { return Ok(None) };

    let has_f16 = ctx.caps().shader_f16;
    let (work_w1_dt, work_b1_dt, work_w2_dt) =
        (work_float_dt(has_f16, w1_dt), work_float_dt(has_f16, b1_dt), work_float_dt(has_f16, w2_dt));
    if !all_storage_fit(
        &ctx,
        &[
            (CoreDType::F32, boxes_elems),
            (work_w1_dt, w1_elems),
            (work_b1_dt, b1_elems),
            (work_w2_dt, w2_elems),
            (CoreDType::F32, out_elems),
        ],
    ) || (need_params
        && out_elems > 0
        && sparse_geo_bias_bwd_param_splits(&ctx, b, n, h_geo, heads).is_none())
    {
        return Ok(None);
    }

    let w1_cast = (work_w1_dt != w1_dt).then(|| w1.to_dtype(work_w1_dt)).transpose()?;
    let b1_cast = (work_b1_dt != b1_dt).then(|| b1.to_dtype(work_b1_dt)).transpose()?;
    let w2_cast = (work_w2_dt != w2_dt).then(|| w2.to_dtype(work_w2_dt)).transpose()?;
    let (w1_ref, b1_ref, w2_ref) =
        (w1_cast.as_ref().unwrap_or(w1), b1_cast.as_ref().unwrap_or(b1), w2_cast.as_ref().unwrap_or(w2));
    let (boxes_saved, w1_saved, b1_saved, w2_saved) =
        (boxes.detach(), w1_ref.detach(), b1_ref.detach(), w2_ref.detach());

    let _p = profile::scope(|| {
        format!(
            "sparse_geo_bias_fwd {b}x{n} h={h_geo} p={heads} {work_w1_dt:?}/{work_b1_dt:?}/{work_w2_dt:?}"
        )
    });
    let out_buf = alloc_poison_min4(&ctx, CoreDType::F32, out_elems)?;
    let (boxes_gen, w1_gen, b1_gen, w2_gen) = try_with_views_bounded(
        OP,
        &[&boxes_saved, &w1_saved, &b1_saved, &w2_saved],
        |views| -> Result<(u64, u64, u64, u64)> {
            check_views_dev_dt(OP, dev, views, &[CoreDType::F32, work_w1_dt, work_b1_dt, work_w2_dt])?;
            let gens = (
                boxes_saved.storage_write_generation(),
                w1_saved.storage_write_generation(),
                b1_saved.storage_write_generation(),
                w2_saved.storage_write_generation(),
            );
            if out_elems == 0 {
                check_empty_views(OP, views)?;
            } else {
                let [bd, w1d, b1d, w2d] = dense_raw_views(&ctx, views, OP)?;
                vision::sparse_geo_bias_fwd(
                    &ctx,
                    bd.raw(),
                    w1d.raw(),
                    b1d.raw(),
                    w2d.raw(),
                    out_buf.raw(),
                    [b, n, h_geo, heads],
                    [kdt(work_w1_dt), kdt(work_b1_dt), kdt(work_w2_dt)],
                )
                .core()?;
            }
            Ok(gens)
        },
    )?;

    let out = tensor_from_buffer(dev, CoreDType::F32, [b, heads, n, n], out_buf)?;
    if !track {
        return Ok(Some(out));
    }

    let ctx_bwd = ctx.clone();
    let inputs = [boxes, w1_ref, b1_ref, w2_ref];
    Tensor::custom_op_only_saved(OP_NODE, &inputs, &inputs, out, move |g| {
        let g_work = prep_bwd_grad(&ctx_bwd, g, dev, &[b, heads, n, n], OP_BWD)?;
        let g_dt = g_work.dtype();
        let dboxes_buf = alloc_poison_opt(&ctx_bwd, need_boxes, CoreDType::F32, boxes_elems)?;
        let dw1_buf = alloc_poison_opt(&ctx_bwd, need_w1, work_w1_dt, w1_elems)?;
        let db1_buf = alloc_poison_opt(&ctx_bwd, need_b1, work_b1_dt, b1_elems)?;
        let dw2_buf = alloc_poison_opt(&ctx_bwd, need_w2, work_w2_dt, w2_elems)?;

        let gen_pairs = [
            (&boxes_saved, boxes_gen), (&w1_saved, w1_gen), (&b1_saved, b1_gen), (&w2_saved, w2_gen),
        ];
        if out_elems == 0 {
            check_gens(OP_NODE, &gen_pairs)?;
            clear_opt_buf(&ctx_bwd, &dboxes_buf, DType::F32, boxes_elems);
            clear_opt_buf(&ctx_bwd, &dw1_buf, kdt(work_w1_dt), w1_elems);
            clear_opt_buf(&ctx_bwd, &db1_buf, kdt(work_b1_dt), b1_elems);
            clear_opt_buf(&ctx_bwd, &dw2_buf, kdt(work_w2_dt), w2_elems);
        } else {
            try_with_views_bounded(
                OP_BWD,
                &[&g_work, &boxes_saved, &w1_saved, &b1_saved, &w2_saved],
                |views| -> Result<()> {
                    check_views_dev_dt(OP_BWD, dev, views, &[g_dt, CoreDType::F32, work_w1_dt, work_b1_dt, work_w2_dt])?;
                    check_gens(OP_NODE, &gen_pairs)?;
                    let [gd, bd, w1d, b1d, w2d] = dense_raw_views(&ctx_bwd, views, OP_BWD)?;
                    let dts = [kdt(work_w1_dt), kdt(work_b1_dt), kdt(work_w2_dt), kdt(g_dt)];
                    let _p = profile::scope(|| {
                        format!(
                            "sparse_geo_bias_bwd {b}x{n} h={h_geo} p={heads} {work_w1_dt:?}/{work_b1_dt:?}/{work_w2_dt:?}<-{g_dt:?}"
                        )
                    });
                    if let Some(db) = &dboxes_buf {
                        vision::sparse_geo_bias_bwd_boxes(
                            &ctx_bwd, bd.raw(), w1d.raw(), b1d.raw(), w2d.raw(), gd.raw(), db.raw(), [b, n, h_geo, heads], dts,
                        )
                        .core()?;
                    }
                    if need_params {
                        vision::sparse_geo_bias_bwd_params(
                            &ctx_bwd, bd.raw(), w1d.raw(), b1d.raw(), w2d.raw(), gd.raw(),
                            dw1_buf.as_ref().map(GpuBuffer::raw), db1_buf.as_ref().map(GpuBuffer::raw),
                            dw2_buf.as_ref().map(GpuBuffer::raw), [b, n, h_geo, heads], dts,
                        )
                        .core()?;
                    }
                    Ok(())
                },
            )?;
        }

        Ok(vec![
            wrap_opt(dev, CoreDType::F32, [b, n, 4], dboxes_buf)?,
            wrap_opt(dev, work_w1_dt, [h_geo, 5], dw1_buf)?,
            wrap_opt(dev, work_b1_dt, [h_geo], db1_buf)?,
            wrap_opt(dev, work_w2_dt, [heads, h_geo], dw2_buf)?,
        ])
    })
    .map(Some)
}
