//! Differentiable fused WebGPU-portable pairwise geometric relation bias wrapper
//! ([`try_sparse_geo_bias`]) for `SparseQueryRefiner`.

use folo_core::{DType as CoreDType, Error, Result, Tensor};

use super::bilinear_pts::try_with_views_bounded;
use super::convert::{Core, kdt};
use super::fdr_mhc::prep_grad_tensor;
use super::storage::{alloc_poison_min4, dense_raw_view};
use super::tensor_from_buffer;
use super::validate::{check_device_eq, check_layout_fits, ctx_ready, not_supported, storage_bytes_fit};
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
    check_device_eq(OP, dev, w1.device())?;
    check_device_eq(OP, dev, b1.device())?;
    check_device_eq(OP, dev, w2.device())?;
    if dev.is_cpu() {
        return Ok(None);
    }

    let (w1_dt, b1_dt, w2_dt) = (w1.dtype(), b1.dtype(), w2.dtype());
    if boxes.dtype() != CoreDType::F32
        || [w1_dt, b1_dt, w2_dt].iter().any(|dt| !matches!(dt, CoreDType::F32 | CoreDType::F16))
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
        || h_geo == 0
        || h_geo > SPARSE_GEO_BIAS_MAX_HIDDEN
        || heads == 0
        || heads > SPARSE_GEO_BIAS_MAX_HEADS
    {
        return Ok(None);
    }

    // Check both left-to-right and right-to-left subproducts so zero-dim shapes cannot overflow.
    let (Some(bn), Some(n4), Some(nn), Some(bh)) =
        (b.checked_mul(n), n.checked_mul(4), n.checked_mul(n), b.checked_mul(heads))
    else {
        return Ok(None);
    };
    let Some(h_nn) = heads.checked_mul(nn) else { return Ok(None) };
    let (Some(boxes_elems), Some(out_elems)) = (
        bn.checked_mul(4).filter(|&e| b.checked_mul(n4) == Some(e)),
        bh.checked_mul(nn).filter(|&e| b.checked_mul(h_nn) == Some(e)),
    ) else {
        return Ok(None);
    };
    let (w1_elems, b1_elems, w2_elems) = (h_geo * 5, h_geo, heads * h_geo);
    let tiles_i_fwd = n.div_ceil(8);
    let tiles_j = n.div_ceil(32);
    let Some(fwd_wgs) = b.checked_mul(tiles_i_fwd).and_then(|v| v.checked_mul(tiles_j)) else {
        return Ok(None);
    };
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
    let min_slots = if track { 6 } else { 5 };
    let Some(ctx) = ctx_ready(dev, min_slots, false) else { return Ok(None) };

    let has_f16 = ctx.caps().shader_f16;
    let work_dt = |dt: CoreDType| if dt == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { dt };
    let (work_w1_dt, work_b1_dt, work_w2_dt) = (work_dt(w1_dt), work_dt(b1_dt), work_dt(w2_dt));

    if storage_bytes_fit(&ctx, CoreDType::F32, boxes_elems).is_none()
        || storage_bytes_fit(&ctx, work_w1_dt, w1_elems).is_none()
        || storage_bytes_fit(&ctx, work_b1_dt, b1_elems).is_none()
        || storage_bytes_fit(&ctx, work_w2_dt, w2_elems).is_none()
        || storage_bytes_fit(&ctx, CoreDType::F32, out_elems).is_none()
    {
        return Ok(None);
    }
    if need_params && out_elems > 0 && sparse_geo_bias_bwd_param_splits(&ctx, b, n, h_geo, heads).is_none() {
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
            let (bv, w1v, b1v, w2v) = (&views[0], &views[1], &views[2], &views[3]);
            for (v, expected_dt) in
                [(bv, CoreDType::F32), (w1v, work_w1_dt), (b1v, work_b1_dt), (w2v, work_w2_dt)]
            {
                check_device_eq(OP, dev, v.storage.device())?;
                if v.storage.dtype() != expected_dt {
                    return Err(Error::UnsupportedDType { op: OP, dtype: v.storage.dtype() });
                }
            }
            let gens = (
                boxes_saved.storage_write_generation(),
                w1_saved.storage_write_generation(),
                b1_saved.storage_write_generation(),
                w2_saved.storage_write_generation(),
            );
            if out_elems == 0 {
                for v in [bv, w1v, b1v, w2v] {
                    check_layout_fits(v.layout, v.storage.len(), OP)?;
                    super::raw_storage_buf(v.storage).ok_or_else(|| not_supported(OP))?;
                }
            } else {
                let bd = dense_raw_view(&ctx, bv, OP)?;
                let w1d = dense_raw_view(&ctx, w1v, OP)?;
                let b1d = dense_raw_view(&ctx, b1v, OP)?;
                let w2d = dense_raw_view(&ctx, w2v, OP)?;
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
    let check_gen = |t: &Tensor, recorded: u64| -> Result<()> {
        let current = t.storage_write_generation();
        if current != recorded {
            return Err(Error::ModifiedInPlace { op: OP_NODE, recorded, current });
        }
        Ok(())
    };
    let inputs = [boxes, w1_ref, b1_ref, w2_ref];
    Tensor::custom_op_only_saved(OP_NODE, &inputs, &inputs, out, move |g| {
        let g_work = prep_grad_tensor(&ctx_bwd, g, dev, &[b, heads, n, n], OP_BWD)?;
        let g_dt = g_work.dtype();

        let dboxes_buf =
            need_boxes.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, boxes_elems)).transpose()?;
        let dw1_buf = need_w1.then(|| alloc_poison_min4(&ctx_bwd, work_w1_dt, w1_elems)).transpose()?;
        let db1_buf = need_b1.then(|| alloc_poison_min4(&ctx_bwd, work_b1_dt, b1_elems)).transpose()?;
        let dw2_buf = need_w2.then(|| alloc_poison_min4(&ctx_bwd, work_w2_dt, w2_elems)).transpose()?;

        if out_elems == 0 {
            check_gen(&boxes_saved, boxes_gen)?;
            check_gen(&w1_saved, w1_gen)?;
            check_gen(&b1_saved, b1_gen)?;
            check_gen(&w2_saved, w2_gen)?;
            if let Some(buf) = &dboxes_buf
                && boxes_elems > 0
            {
                ctx_bwd.clear(buf.raw(), DType::F32.bytes(boxes_elems));
            }
            if let Some(buf) = &dw1_buf {
                ctx_bwd.clear(buf.raw(), kdt(work_w1_dt).bytes(w1_elems));
            }
            if let Some(buf) = &db1_buf {
                ctx_bwd.clear(buf.raw(), kdt(work_b1_dt).bytes(b1_elems));
            }
            if let Some(buf) = &dw2_buf {
                ctx_bwd.clear(buf.raw(), kdt(work_w2_dt).bytes(w2_elems));
            }
        } else {
            try_with_views_bounded(
                OP_BWD,
                &[&g_work, &boxes_saved, &w1_saved, &b1_saved, &w2_saved],
                |views| -> Result<()> {
                    let (gv, bv, w1v, b1v, w2v) = (&views[0], &views[1], &views[2], &views[3], &views[4]);
                    for (v, expected_dt) in [
                        (gv, g_dt),
                        (bv, CoreDType::F32),
                        (w1v, work_w1_dt),
                        (b1v, work_b1_dt),
                        (w2v, work_w2_dt),
                    ] {
                        check_device_eq(OP_BWD, dev, v.storage.device())?;
                        if v.storage.dtype() != expected_dt {
                            return Err(Error::UnsupportedDType { op: OP_BWD, dtype: v.storage.dtype() });
                        }
                    }
                    check_gen(&boxes_saved, boxes_gen)?;
                    check_gen(&w1_saved, w1_gen)?;
                    check_gen(&b1_saved, b1_gen)?;
                    check_gen(&w2_saved, w2_gen)?;

                    let gd = dense_raw_view(&ctx_bwd, gv, OP_BWD)?;
                    let bd = dense_raw_view(&ctx_bwd, bv, OP_BWD)?;
                    let w1d = dense_raw_view(&ctx_bwd, w1v, OP_BWD)?;
                    let b1d = dense_raw_view(&ctx_bwd, b1v, OP_BWD)?;
                    let w2d = dense_raw_view(&ctx_bwd, w2v, OP_BWD)?;
                    let dts = [kdt(work_w1_dt), kdt(work_b1_dt), kdt(work_w2_dt), kdt(g_dt)];

                    let _p = profile::scope(|| {
                        format!(
                            "sparse_geo_bias_bwd {b}x{n} h={h_geo} p={heads} {work_w1_dt:?}/{work_b1_dt:?}/{work_w2_dt:?}<-{g_dt:?}"
                        )
                    });
                    if let Some(db) = &dboxes_buf {
                        vision::sparse_geo_bias_bwd_boxes(
                            &ctx_bwd,
                            bd.raw(),
                            w1d.raw(),
                            b1d.raw(),
                            w2d.raw(),
                            gd.raw(),
                            db.raw(),
                            [b, n, h_geo, heads],
                            dts,
                        )
                        .core()?;
                    }
                    if need_params {
                        vision::sparse_geo_bias_bwd_params(
                            &ctx_bwd,
                            bd.raw(),
                            w1d.raw(),
                            b1d.raw(),
                            w2d.raw(),
                            gd.raw(),
                            dw1_buf.as_ref().map(GpuBuffer::raw),
                            db1_buf.as_ref().map(GpuBuffer::raw),
                            dw2_buf.as_ref().map(GpuBuffer::raw),
                            [b, n, h_geo, heads],
                            dts,
                        )
                        .core()?;
                    }
                    Ok(())
                },
            )?;
        }

        let d_boxes =
            dboxes_buf.map(|buf| tensor_from_buffer(dev, CoreDType::F32, [b, n, 4], buf)).transpose()?;
        let d_w1 =
            dw1_buf.map(|buf| tensor_from_buffer(dev, work_w1_dt, [h_geo, 5], buf)).transpose()?;
        let d_b1 = db1_buf.map(|buf| tensor_from_buffer(dev, work_b1_dt, [h_geo], buf)).transpose()?;
        let d_w2 =
            dw2_buf.map(|buf| tensor_from_buffer(dev, work_w2_dt, [heads, h_geo], buf)).transpose()?;
        Ok(vec![d_boxes, d_w1, d_b1, d_w2])
    })
    .map(Some)
}
