//! Differentiable GPU 4-edge 1-D linear feature sampling wrapper ([`try_fdr_edge_sample`]) for FOLO v2
//! `LoopedFdrHead`.

use folo_core::{DType as CoreDType, Result, Tensor, no_grad};

use super::convert::{Core, kdt};
use super::fdr_mhc::prep_grad_tensor;
use super::storage::{alloc_opt_min4, detached_dense_tensor, require_dense_buf};
use super::tensor_from_buffer;
use super::validate::{check_device_eq, ctx_ready, inv_arg, storage_bytes_fit};
use crate::kernels::vision;
use crate::pool::GpuBuffer;
use crate::profile;

/// Differentiable single-dispatch 4-edge bilinear (axis-aligned 1-D linear) feature sampling on GPU:
/// given `feat [B, C_e, H, W]` (`F32`/`F16`) and `offsets [B, C_off, H, W]` (`F32`/`F16`, `C_off ∈ {4, 8}`,
/// channels `0..4` scaled by `offset_scale`), samples the 4 predicted boundary midpoints
/// `(clamp(x - d_l, 0, W-1), y)`, `(x, clamp(y - d_t, 0, H-1))`, `(clamp(x + d_r, 0, W-1), y)`,
/// `(x, clamp(y + d_b, 0, H-1))` in `F32` arithmetic and returns `[B, 4·C_e, H, W]` in `feat.dtype()`.
///
/// Under `!is_grad_enabled()` (or detached inputs), runs with zero autograd tape overhead
/// (`ForwardPlans`-compatible). Under `is_grad_enabled()`, saves only native-dtype dense `feat` and
/// `offsets` on the tape and computes both `d_feat` (accumulated in `F32` via CAS scatter-add) and
/// `d_offsets` (atomic-free) in a single fused `fdr_edge_sample_bwd` dispatch. When `!shader_f16` and
/// either input is `F16`, casts to `F32` on-device with zero host-device syncs.
///
/// Returns `Ok(None)` on CPU or when shapes/dtypes/limits fall outside the kernel contract; returns
/// `Err(DeviceMismatch)` when `feat` and `offsets` live on different devices.
pub fn try_fdr_edge_sample(feat: &Tensor, offsets: &Tensor, offset_scale: f32) -> Result<Option<Tensor>> {
    const OP: &str = "fdr_edge_sample";
    const OP_BWD: &str = "fdr_edge_sample_bwd";

    let dev = feat.device();
    if dev.is_cpu() {
        return Ok(None);
    }
    check_device_eq(OP, dev, offsets.device())?;
    if !offset_scale.is_finite() {
        return Err(inv_arg(OP, format!("offset_scale must be finite, got {offset_scale}")));
    }
    let (feat_dt, off_dt) = (feat.dtype(), offsets.dtype());
    if !matches!(feat_dt, CoreDType::F32 | CoreDType::F16)
        || !matches!(off_dt, CoreDType::F32 | CoreDType::F16)
    {
        return Ok(None);
    }
    let (Ok((b, c_e, h, w)), Ok((ob, c_off, oh, ow))) = (feat.dims4(), offsets.dims4()) else {
        return Ok(None);
    };
    if ob != b || oh != h || ow != w || (c_off != 4 && c_off != 8) {
        return Ok(None);
    }
    let track = folo_core::is_grad_enabled() && (feat.requires_grad() || offsets.requires_grad());
    let Some(ctx) = ctx_ready(dev, if track { 5 } else { 3 }, false) else { return Ok(None) };

    let has_f16 = ctx.caps().shader_f16;
    let work_feat_dt = if feat_dt == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { feat_dt };
    let work_off_dt = if off_dt == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { off_dt };

    let Some(hw) = h.checked_mul(w) else { return Ok(None) };
    let (Some(pixels4), Some(feat_elems), Some(off_elems), Some(out_elems)) = (
        b.checked_mul(4).and_then(|n| n.checked_mul(hw)),
        b.checked_mul(c_e).and_then(|n| n.checked_mul(hw)),
        b.checked_mul(c_off).and_then(|n| n.checked_mul(hw)),
        b.checked_mul(4).and_then(|n| n.checked_mul(c_e)).and_then(|n| n.checked_mul(hw)),
    ) else {
        return Ok(None);
    };
    if pixels4.max(feat_elems).max(off_elems).max(out_elems) > u32::MAX as usize {
        return Ok(None);
    }
    let (Some(_), Some(_), Some(out_bytes)) = (
        storage_bytes_fit(&ctx, work_feat_dt, feat_elems),
        storage_bytes_fit(&ctx, work_off_dt, off_elems),
        storage_bytes_fit(&ctx, work_feat_dt, out_elems),
    ) else {
        return Ok(None);
    };
    if track && feat.requires_grad() && storage_bytes_fit(&ctx, CoreDType::F32, feat_elems).is_none() {
        return Ok(None);
    }

    let feat_cast = (work_feat_dt != feat_dt).then(|| feat.to_dtype(work_feat_dt)).transpose()?;
    let off_cast = (work_off_dt != off_dt).then(|| offsets.to_dtype(work_off_dt)).transpose()?;
    let feat_ref = feat_cast.as_ref().unwrap_or(feat);
    let off_ref = off_cast.as_ref().unwrap_or(offsets);

    let (feat_saved, feat_buf) = detached_dense_tensor(&ctx, dev, feat_ref, OP)?;
    let (off_saved, off_buf) = detached_dense_tensor(&ctx, dev, off_ref, OP)?;
    let _p = profile::scope(|| {
        format!("fdr_edge_sample_fwd {b}x{c_e}x{h}x{w} c_off={c_off} {work_feat_dt:?}/{work_off_dt:?}")
    });
    let out_buf = ctx.alloc(out_bytes.max(4)).core()?;
    if out_elems > 0 {
        vision::fdr_edge_sample_fwd(
            &ctx,
            &feat_buf,
            &off_buf,
            out_buf.raw(),
            [b, c_e, h, w],
            c_off,
            offset_scale,
            kdt(work_feat_dt),
            kdt(work_off_dt),
        )
        .core()?;
    }
    let mut out = tensor_from_buffer(dev, work_feat_dt, [b, 4 * c_e, h, w], out_buf)?;
    if track {
        let (need_feat, need_off) = (feat_ref.requires_grad(), off_ref.requires_grad());
        let ctx_bwd = ctx.clone();
        out = Tensor::custom_op("fdr_edge_sample_gpu", &[feat_ref, off_ref], out, move |g| {
            let g_work = prep_grad_tensor(&ctx_bwd, g, dev, &[b, 4 * c_e, h, w], OP_BWD)?;
            let g_dt = g_work.dtype();
            let (_g_dense, g_buf) = detached_dense_tensor(&ctx_bwd, dev, &g_work, OP_BWD)?;
            let fb = require_dense_buf(&feat_saved, OP_BWD)?;
            let ob = require_dense_buf(&off_saved, OP_BWD)?;
            let df_f32 = alloc_opt_min4(&ctx_bwd, need_feat, CoreDType::F32, feat_elems)?;
            let do_buf = alloc_opt_min4(&ctx_bwd, need_off, work_off_dt, off_elems)?;
            let _p = profile::scope(|| {
                format!(
                    "fdr_edge_sample_bwd {b}x{c_e}x{h}x{w} c_off={c_off} {work_feat_dt:?}/{work_off_dt:?}<-{g_dt:?}"
                )
            });
            vision::fdr_edge_sample_bwd(
                &ctx_bwd,
                &fb,
                &ob,
                &g_buf,
                df_f32.as_ref().map(GpuBuffer::raw),
                do_buf.as_ref().map(GpuBuffer::raw),
                [b, c_e, h, w],
                c_off,
                offset_scale,
                [kdt(work_feat_dt), kdt(work_off_dt), kdt(g_dt)],
            )
            .core()?;
            let d_feat = df_f32
                .map(|buf| -> Result<Tensor> {
                    let t = tensor_from_buffer(dev, CoreDType::F32, [b, c_e, h, w], buf)?;
                    if work_feat_dt == CoreDType::F32 {
                        Ok(t)
                    } else {
                        let _ng = no_grad();
                        t.to_dtype(work_feat_dt)
                    }
                })
                .transpose()?;
            let d_off =
                do_buf.map(|buf| tensor_from_buffer(dev, work_off_dt, [b, c_off, h, w], buf)).transpose()?;
            Ok(vec![d_feat, d_off])
        })?;
    }
    Ok(Some(if work_feat_dt == feat_dt { out } else { out.to_dtype(feat_dt)? }))
}
