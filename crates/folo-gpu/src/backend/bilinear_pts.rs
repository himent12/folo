//! Differentiable fused WebGPU-portable 2-D bilinear point sampling wrapper
//! ([`try_bilinear_pts_sample`]) for `SparseQueryRefiner` and general point sampling.

use folo_core::backend::View;
use folo_core::{DType as CoreDType, Error, Result, Tensor, no_grad};

use super::convert::{Core, kdt};
use super::fdr_mhc::prep_grad_tensor;
use super::storage::{alloc_poison_min4, dense_raw_view};
use super::tensor_from_buffer;
use super::validate::{
    check_device_eq, check_layout_fits, ctx_ready, inv_arg, not_supported, storage_bytes_fit,
};
use crate::DType;
use crate::kernels::vision;
use crate::pool::GpuBuffer;
use crate::profile;

#[cfg(not(target_arch = "wasm32"))]
const LOCK_SPIN_YIELDS: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const LOCK_RETRY_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

/// Bounded deadlock-free retry helper: yields briefly for transient multi-thread contention, then
/// sleeps in short slices up to `LOCK_RETRY_TIMEOUT` before returning a clean backend error on
/// irrecoverable contention (e.g. a nested same-thread writer/reader cycle).
fn retry_bounded<R>(op: &'static str, mut attempt: impl FnMut() -> Option<R>) -> Result<R> {
    #[cfg(target_arch = "wasm32")]
    {
        attempt().ok_or_else(|| Error::Backend {
            backend: "gpu",
            msg: format!("{op}: tensor storage is write-locked by an active caller on this thread"),
        })
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        for _ in 0..LOCK_SPIN_YIELDS {
            if let Some(res) = attempt() {
                return Ok(res);
            }
            std::thread::yield_now();
        }
        let start = std::time::Instant::now();
        loop {
            if let Some(res) = attempt() {
                return Ok(res);
            }
            if start.elapsed() >= LOCK_RETRY_TIMEOUT {
                return Err(Error::Backend {
                    backend: "gpu",
                    msg: format!(
                        "{op}: timed out waiting for write-locked tensor storage \
                         (possible nested same-thread writer/reader contention)"
                    ),
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Deadlock-free bounded multi-storage read acquisition: acquires every distinct storage cell via
/// non-blocking [`Tensor::try_with_views`], dropping any partial read guards and backing off on
/// contention so concurrent multi-tensor writers (e.g., reverse-order `Tensor::scale_many_`) can
/// never AB-BA deadlock and irrecoverable same-thread contention returns a clean error instead of
/// spinning indefinitely. Never perform re-entrant tensor or Rayon work inside `f`.
pub(super) fn try_with_views_bounded<R>(
    op: &'static str,
    ts: &[&Tensor],
    f: impl FnOnce(&[View<'_>]) -> Result<R>,
) -> Result<R> {
    let mut f = Some(f);
    retry_bounded(op, || Tensor::try_with_views(ts, |views| (f.take().unwrap())(views)))?
}

/// Differentiable fused GPU 2-D bilinear point sampling: given `feat: [B, C, H, W]` (`F32` or `F16`),
/// pixel-space coordinates `px: [B, M]` (`F32`), `py: [B, M]` (`F32`), positive finite `stride`, and
/// group size `pts >= 1` (`M = K · pts`), samples `feat` at
/// `(min_num(max_num(px / stride - 0.5, 0), W - 1), min_num(max_num(py / stride - 0.5, 0), H - 1))`
/// (`NaN -> 0.0`, matching `folo-core::Tensor::clamp`) in `F32` arithmetic and returns `[B, K, C · pts]`
/// in `F32` with exact `[B, K, C, pts]` layout.
///
/// For `pts == 1`, the output is `[B, M, C]`; for `pts == 9`, the output matches
/// `SparseQueryRefiner::sample_9pt_level`'s `[B, K, d_s, 9]` layout and checkpoint weights directly
/// (within FMA tolerance `<= 1e-5` F32 / `<= 1e-2` F16 vs unfused) with zero transpose, zero contiguous
/// copy, and zero 4× intermediate gather allocation.
///
/// **Gradient parity scope:** finite upstream gradients match the unfused per-tap reference within FMA
/// tolerance (`<= 1e-4` F32 / `<= 3e-2` F16), and `NaN` upstream gradients propagate identically to all
/// affected `d_feat`, `d_px`, and `d_py` elements. For `±Inf` upstream gradients on colliding duplicate
/// taps (e.g., singleton `H == 1` / `W == 1` maps or clamped right/bottom boundaries), the `DIRECT`
/// backward path folds colliding tap weights into a single `w_hit = Σ w_tap` before `fma(g, w_hit, acc)`,
/// returning the mathematical `±Inf * 1.0 = ±Inf` rather than the per-tap `0.0 * Inf = NaN` artifact.
///
/// Under `!is_grad_enabled()` (or detached inputs), contiguous `F32` / `shader_f16`-capable `F16`
/// inputs run in a single `bilinear_pts_fwd` dispatch with zero autograd tape overhead
/// (`ForwardPlans`-compatible; non-contiguous views gather first and `!shader_f16` casts `F16` on
/// device). Under `is_grad_enabled()`, attaches a [`Tensor::custom_op_only_saved`] node saving only
/// `(px, py)` when coordinates are frozen (e.g., CDN queries, pinning zero `feat` activations on the
/// tape) or `(feat, px, py)` when coordinates require gradients, computing `d_feat` deterministically
/// with integer `atomicOr` marking and zero floating-point atomics (`bilinear_pts_bwd_mark` and
/// `bilinear_pts_bwd_accum`) and `d_px`/`d_py` via atomic-free per-point reduction
/// (`bilinear_pts_bwd_coords`). When `!shader_f16` and `feat` is `F16`, casts to `F32` on-device with
/// zero host-device syncs.
///
/// Returns `Ok(None)` on CPU or when shapes/dtypes/limits fall outside the kernel contract; returns
/// `Err(DeviceMismatch)` when `feat`, `px`, and `py` live on different devices, or `Err(InvalidArgument)`
/// when `pts == 0` or `stride` is non-finite / `<= 0`.
pub fn try_bilinear_pts_sample(
    feat: &Tensor,
    px: &Tensor,
    py: &Tensor,
    stride: f32,
    pts: usize,
) -> Result<Option<Tensor>> {
    const OP: &str = "bilinear_pts_sample";
    const OP_BWD: &str = "bilinear_pts_sample_bwd";
    const OP_NODE: &str = "bilinear_pts_sample_gpu";

    let dev = feat.device();
    check_device_eq(OP, dev, px.device())?;
    check_device_eq(OP, dev, py.device())?;
    if pts == 0 {
        return Err(inv_arg(OP, "pts must be >= 1, got 0"));
    }
    if !stride.is_finite() || stride <= 0.0 {
        return Err(inv_arg(OP, format!("stride must be finite and > 0, got {stride}")));
    }
    if dev.is_cpu() {
        return Ok(None);
    }
    let feat_dt = feat.dtype();
    if !matches!(feat_dt, CoreDType::F32 | CoreDType::F16)
        || px.dtype() != CoreDType::F32
        || py.dtype() != CoreDType::F32
    {
        return Ok(None);
    }
    let (Ok((b, c, h, w)), Ok((pb, m)), Ok((qb, qm))) = (feat.dims4(), px.dims2(), py.dims2()) else {
        return Ok(None);
    };
    if pb != b || qb != b || qm != m || !m.is_multiple_of(pts) {
        return Ok(None);
    }
    let k = m / pts;

    // Check both left-to-right and right-to-left subproducts so zero-dim shapes cannot overflow stride math.
    let (Some(hw), Some(c_pts), Some(bc), Some(bk)) =
        (h.checked_mul(w), c.checked_mul(pts), b.checked_mul(c), b.checked_mul(k))
    else {
        return Ok(None);
    };
    let (Some(c_hw), Some(k_c_pts)) = (c.checked_mul(hw), k.checked_mul(c_pts)) else {
        return Ok(None);
    };
    let (Some(feat_elems), Some(coord_elems), Some(out_elems)) = (
        bc.checked_mul(hw).filter(|&n| b.checked_mul(c_hw) == Some(n)),
        b.checked_mul(m),
        bk.checked_mul(c_pts).filter(|&n| b.checked_mul(k_c_pts) == Some(n)),
    ) else {
        return Ok(None);
    };
    if out_elems > 0 && hw == 0 {
        return Ok(None);
    }
    if feat_elems.max(coord_elems).max(out_elems) > u32::MAX as usize {
        return Ok(None);
    }

    let (need_feat, need_px, need_py) = if folo_core::is_grad_enabled() {
        (feat.requires_grad(), px.requires_grad(), py.requires_grad())
    } else {
        (false, false, false)
    };
    let need_coords = need_px || need_py;
    let track = need_feat || need_coords;
    let min_slots = if !track {
        4
    } else if need_coords {
        6
    } else {
        5
    };
    let Some(ctx) = ctx_ready(dev, min_slots, false) else { return Ok(None) };

    let has_f16 = ctx.caps().shader_f16;
    let work_feat_dt = if feat_dt == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { feat_dt };

    if storage_bytes_fit(&ctx, work_feat_dt, feat_elems).is_none()
        || storage_bytes_fit(&ctx, CoreDType::F32, coord_elems).is_none()
        || storage_bytes_fit(&ctx, CoreDType::F32, out_elems).is_none()
    {
        return Ok(None);
    }
    if need_feat {
        if storage_bytes_fit(&ctx, CoreDType::F32, feat_elems).is_none() {
            return Ok(None);
        }
        if feat_elems > 0 && m > 0 && vision::bilinear_pts_bwd_default_buckets(&ctx, b, hw, m).is_none() {
            return Ok(None);
        }
    }

    let feat_cast = (work_feat_dt != feat_dt).then(|| feat.to_dtype(work_feat_dt)).transpose()?;
    let feat_ref = feat_cast.as_ref().unwrap_or(feat);
    let px_saved = px.detach();
    let py_saved = py.detach();
    let feat_saved = need_coords.then(|| feat_ref.detach());

    let _p = profile::scope(|| format!("bilinear_pts_fwd {b}x{c}x{h}x{w} k={k} pts={pts} {work_feat_dt:?}"));
    let out_buf = alloc_poison_min4(&ctx, CoreDType::F32, out_elems)?;
    let (feat_gen, px_gen, py_gen) =
        try_with_views_bounded(OP, &[feat_ref, &px_saved, &py_saved], |views| -> Result<(u64, u64, u64)> {
            let (fv, pxv, pyv) = (&views[0], &views[1], &views[2]);
            check_device_eq(OP, dev, fv.storage.device())?;
            check_device_eq(OP, dev, pxv.storage.device())?;
            check_device_eq(OP, dev, pyv.storage.device())?;
            if fv.storage.dtype() != work_feat_dt {
                return Err(Error::UnsupportedDType { op: OP, dtype: fv.storage.dtype() });
            }
            if pxv.storage.dtype() != CoreDType::F32 {
                return Err(Error::UnsupportedDType { op: OP, dtype: pxv.storage.dtype() });
            }
            if pyv.storage.dtype() != CoreDType::F32 {
                return Err(Error::UnsupportedDType { op: OP, dtype: pyv.storage.dtype() });
            }
            let gens = (
                feat_ref.storage_write_generation(),
                px_saved.storage_write_generation(),
                py_saved.storage_write_generation(),
            );
            if out_elems == 0 {
                for v in [fv, pxv, pyv] {
                    check_layout_fits(v.layout, v.storage.len(), OP)?;
                    super::raw_storage_buf(v.storage).ok_or_else(|| not_supported(OP))?;
                }
            } else {
                let fd = dense_raw_view(&ctx, fv, OP)?;
                let pxd = dense_raw_view(&ctx, pxv, OP)?;
                let pyd = dense_raw_view(&ctx, pyv, OP)?;
                vision::bilinear_pts_fwd(
                    &ctx,
                    fd.raw(),
                    pxd.raw(),
                    pyd.raw(),
                    out_buf.raw(),
                    [b, c, h, w],
                    k,
                    pts,
                    stride,
                    kdt(work_feat_dt),
                )
                .core()?;
            }
            Ok(gens)
        })?;

    let out = tensor_from_buffer(dev, CoreDType::F32, [b, k, c_pts], out_buf)?;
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
    let saved_arr_3 = [feat_ref, px, py];
    let saved_arr_2 = [px, py];
    let saved_slice: &[&Tensor] = if need_coords { &saved_arr_3 } else { &saved_arr_2 };

    Tensor::custom_op_only_saved(OP_NODE, &[feat_ref, px, py], saved_slice, out, move |g| {
        let g_work = prep_grad_tensor(&ctx_bwd, g, dev, &[b, k, c_pts], OP_BWD)?;
        let g_dt = g_work.dtype();

        let df_f32 =
            need_feat.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, feat_elems)).transpose()?;
        let dpx_buf =
            need_px.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, coord_elems)).transpose()?;
        let dpy_buf =
            need_py.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, coord_elems)).transpose()?;

        if out_elems == 0 {
            check_gen(&px_saved, px_gen)?;
            check_gen(&py_saved, py_gen)?;
            if let Some(fs) = &feat_saved {
                check_gen(fs, feat_gen)?;
            }
            if let Some(buf) = &df_f32
                && feat_elems > 0
            {
                ctx_bwd.clear(buf.raw(), DType::F32.bytes(feat_elems));
            }
            if let Some(buf) = &dpx_buf
                && coord_elems > 0
            {
                ctx_bwd.clear(buf.raw(), DType::F32.bytes(coord_elems));
            }
            if let Some(buf) = &dpy_buf
                && coord_elems > 0
            {
                ctx_bwd.clear(buf.raw(), DType::F32.bytes(coord_elems));
            }
        } else {
            let mut lock_list = Vec::with_capacity(4);
            lock_list.push(&g_work);
            lock_list.push(&px_saved);
            lock_list.push(&py_saved);
            if let Some(fs) = &feat_saved {
                lock_list.push(fs);
            }
            try_with_views_bounded(OP_BWD, &lock_list, |views| -> Result<()> {
                let (gv, pxv, pyv) = (&views[0], &views[1], &views[2]);
                check_device_eq(OP_BWD, dev, gv.storage.device())?;
                check_device_eq(OP_BWD, dev, pxv.storage.device())?;
                check_device_eq(OP_BWD, dev, pyv.storage.device())?;
                if gv.storage.dtype() != g_dt {
                    return Err(Error::UnsupportedDType { op: OP_BWD, dtype: gv.storage.dtype() });
                }
                if pxv.storage.dtype() != CoreDType::F32 {
                    return Err(Error::UnsupportedDType { op: OP_BWD, dtype: pxv.storage.dtype() });
                }
                if pyv.storage.dtype() != CoreDType::F32 {
                    return Err(Error::UnsupportedDType { op: OP_BWD, dtype: pyv.storage.dtype() });
                }
                check_gen(&px_saved, px_gen)?;
                check_gen(&py_saved, py_gen)?;
                let fd = if let Some(fs) = &feat_saved {
                    let fv = &views[3];
                    check_device_eq(OP_BWD, dev, fv.storage.device())?;
                    if fv.storage.dtype() != work_feat_dt {
                        return Err(Error::UnsupportedDType { op: OP_BWD, dtype: fv.storage.dtype() });
                    }
                    check_gen(fs, feat_gen)?;
                    Some(dense_raw_view(&ctx_bwd, fv, OP_BWD)?)
                } else {
                    None
                };

                let gd = dense_raw_view(&ctx_bwd, gv, OP_BWD)?;
                let pxd = dense_raw_view(&ctx_bwd, pxv, OP_BWD)?;
                let pyd = dense_raw_view(&ctx_bwd, pyv, OP_BWD)?;
                let _p = profile::scope(|| {
                    format!("bilinear_pts_bwd {b}x{c}x{h}x{w} k={k} pts={pts} {work_feat_dt:?}<-{g_dt:?}")
                });
                if let Some(fd) = fd {
                    vision::bilinear_pts_bwd_coords(
                        &ctx_bwd,
                        fd.raw(),
                        pxd.raw(),
                        pyd.raw(),
                        gd.raw(),
                        dpx_buf.as_ref().map(GpuBuffer::raw),
                        dpy_buf.as_ref().map(GpuBuffer::raw),
                        [b, c, h, w],
                        k,
                        pts,
                        stride,
                        [kdt(work_feat_dt), kdt(g_dt)],
                    )
                    .core()?;
                }
                if let Some(df) = &df_f32 {
                    vision::bilinear_pts_bwd_feat(
                        &ctx_bwd,
                        pxd.raw(),
                        pyd.raw(),
                        gd.raw(),
                        df.raw(),
                        [b, c, h, w],
                        k,
                        pts,
                        stride,
                        kdt(g_dt),
                    )
                    .core()?;
                }
                Ok(())
            })?;
        }

        let d_feat = df_f32
            .map(|buf| -> Result<Tensor> {
                let t = tensor_from_buffer(dev, CoreDType::F32, [b, c, h, w], buf)?;
                if work_feat_dt == CoreDType::F32 {
                    Ok(t)
                } else {
                    let _ng = no_grad();
                    t.to_dtype(work_feat_dt)
                }
            })
            .transpose()?;
        let d_px = dpx_buf.map(|buf| tensor_from_buffer(dev, CoreDType::F32, [b, m], buf)).transpose()?;
        let d_py = dpy_buf.map(|buf| tensor_from_buffer(dev, CoreDType::F32, [b, m], buf)).transpose()?;
        Ok(vec![d_feat, d_px, d_py])
    })
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::{Error, retry_bounded};

    #[test]
    fn bilinear_pts_retry_bounded_recovers_or_errors_cleanly() {
        let mut tries = 0usize;
        let ok = retry_bounded("bilinear_pts_test", || {
            tries += 1;
            (tries >= 5).then_some(42usize)
        });
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(ok.unwrap(), 42);
        #[cfg(target_arch = "wasm32")]
        assert!(matches!(ok, Err(Error::Backend { backend: "gpu", .. })));

        let err = retry_bounded::<()>("bilinear_pts_test", || None);
        assert!(matches!(err, Err(Error::Backend { backend: "gpu", .. })), "got {err:?}");
    }
}
