//! Differentiable flow-space, perceptual, JEPA, trajectory-rectification, and gradient-scaling
//! math kernels for [`super::OmniObjective`]:
//! - [`weighted_charbonnier_mean`]: object-weighted zero-anchored smooth Charbonnier L1 loss,
//! - [`weighted_spatial_gradient_mse`]: object-weighted horizontal/vertical finite-diff edge MSE,
//! - [`laplacian_pyramid_flow_loss`]: 2-octave multi-scale spectral Laplacian pyramid Charbonnier
//!   loss weighted by matching downsampled importance maps (`mean_all(W_l) == 1.0`),
//! - [`compute_straight_flow_reference`] & [`straight_flow_loss`]: two-point Straight-Flow
//!   trajectory rectification along the same `(z0, x1)` interpolant ray using ONE detached teacher
//!   forward while reusing the student's main-pass `x1_pred` (and O2M `OmniPerceptionContext` for
//!   self-distillation, or the independent teacher's own perception context when `object_prior` is
//!   enabled),
//! - [`scale_grad`] & [`scale_perception_ctx_grad`]: exact straight-through soft gradient scaling
//!   with bit-identical forward identity and exact `alpha`-scaled backward gradients,
//! - [`self_perceptual_feature_loss`]: multi-scale (`P3 + P4 + P5`) EMA teacher-encoder matching,
//! - [`jepa_future_feat_loss`]: calibrated V-JEPA Pseudo-Huber + cosine feature alignment,
//! - [`compute_omni_shortcut_predictions`]: two-half-step shortcut self-consistency distillation.

use std::cell::RefCell;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, TensorId, autocast_dtype, no_grad, with_autocast};
use folo_nn::Module;
use folo_vision::model::HeadMode;

use super::loss_helpers::{match_dtype, to_device_f32};
use super::temporal::detach_perception_ctx;
use crate::engine::helpers::object_prior_weights_sig;
use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext, OmniVelocityOpts};

#[derive(Clone, Copy, PartialEq, Eq)]
struct TeacherCtxKey {
    teacher_ptr: usize,
    weights_sig: u64,
    head_mode: HeadMode,
    is_training: bool,
    autocast: Option<DType>,
    ctx_id: TensorId,
    ctx_version: u64,
    ctx_shape: [usize; 4],
}

struct CachedTeacherCtx {
    key: TeacherCtxKey,
    rows: usize,
    ctx: OmniPerceptionContext,
}

struct TeacherCtxCacheState {
    active_depth: usize,
    entry: Option<CachedTeacherCtx>,
}

thread_local! {
    static TEACHER_CTX_CACHE: RefCell<TeacherCtxCacheState> = const {
        RefCell::new(TeacherCtxCacheState { active_depth: 0, entry: None })
    };
}

/// Scoped RAII guard enabling per-step deduplication of detached teacher
/// [`OmniPerceptionContext`] between shortcut consistency ([`compute_omni_shortcut_predictions`])
/// and two-point Straight-Flow ([`compute_straight_flow_reference`]) on the same
/// `(teacher, ctx_noisy)`.
///
/// Clears any cached tensors immediately when the outermost guard drops so zero GPU buffers are
/// retained across `backward()` or across training steps.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct TeacherPerceptionCacheGuard;

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
impl TeacherPerceptionCacheGuard {
    pub(crate) fn enter() -> Self {
        TEACHER_CTX_CACHE.with(|cell| {
            cell.borrow_mut().active_depth += 1;
        });
        Self
    }
}

impl Drop for TeacherPerceptionCacheGuard {
    fn drop(&mut self) {
        TEACHER_CTX_CACHE.with(|cell| {
            let mut st = cell.borrow_mut();
            st.active_depth = st.active_depth.saturating_sub(1);
            if st.active_depth == 0 {
                st.entry = None;
            }
        });
    }
}

fn teacher_ctx_key(teacher: &FoloOmniModel, ctx_noisy: &Tensor) -> Option<TeacherCtxKey> {
    let (b, c, h, w) = ctx_noisy.dims4().ok()?;
    Some(TeacherCtxKey {
        teacher_ptr: std::ptr::from_ref(teacher) as usize,
        weights_sig: object_prior_weights_sig(teacher),
        head_mode: teacher.detect_head.head_mode(),
        is_training: teacher.is_training(),
        autocast: autocast_dtype(),
        ctx_id: ctx_noisy.id(),
        ctx_version: ctx_noisy.storage_version(),
        ctx_shape: [b, c, h, w],
    })
}

fn store_cached_teacher_ctx(
    teacher: &FoloOmniModel,
    ctx_noisy: &Tensor,
    rows: usize,
    ctx: &OmniPerceptionContext,
) {
    let active = TEACHER_CTX_CACHE.with(|cell| cell.borrow().active_depth > 0);
    if !active {
        return;
    }
    let Some(key) = teacher_ctx_key(teacher, ctx_noisy) else {
        return;
    };
    TEACHER_CTX_CACHE.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.active_depth > 0 {
            st.entry = Some(CachedTeacherCtx { key, rows, ctx: detach_perception_ctx(ctx) });
        }
    });
}

fn concat_perception_ctx(
    a: &OmniPerceptionContext,
    b: &OmniPerceptionContext,
) -> Result<OmniPerceptionContext> {
    let join = |x: &Tensor, y: &Tensor| -> Result<Tensor> {
        let y_c = match_dtype(y, x.dtype())?;
        Ok(Tensor::cat(&[x.clone(), y_c], 0)?)
    };
    Ok(OmniPerceptionContext {
        n3: join(&a.n3, &b.n3)?,
        n4: join(&a.n4, &b.n4)?,
        n5: join(&a.n5, &b.n5)?,
        s3: join(&a.s3, &b.s3)?,
        s4: join(&a.s4, &b.s4)?,
        s5: join(&a.s5, &b.s5)?,
        delta_n3: join(&a.delta_n3, &b.delta_n3)?,
        scene_vec: join(&a.scene_vec, &b.scene_vec)?,
    })
}

fn take_cached_teacher_ctx(
    teacher: &FoloOmniModel,
    ctx_noisy: &Tensor,
    want_rows: usize,
) -> Result<Option<OmniPerceptionContext>> {
    let cached = TEACHER_CTX_CACHE.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.active_depth == 0 {
            return None;
        }
        st.entry.take()
    });
    let Some(entry) = cached else {
        return Ok(None);
    };
    let Some(key) = teacher_ctx_key(teacher, ctx_noisy) else {
        return Ok(None);
    };
    if entry.key != key {
        return Ok(None);
    }
    if entry.rows == want_rows {
        return Ok(Some(entry.ctx));
    }
    // In `.train()` mode, BatchNorm statistics depend on exact batch size, so only slice/extend
    // when the teacher is in `.eval()` mode (e.g. frozen `ModelEma`).
    if teacher.is_training() {
        return Ok(None);
    }
    if entry.rows > want_rows {
        return Ok(Some(slice_perception_ctx(&entry.ctx, want_rows, entry.rows)?));
    }
    let tail_rows = want_rows - entry.rows;
    let ctx_tail = ctx_noisy.detach().narrow(0, entry.rows, tail_rows)?.contiguous()?;
    let tail_ctx = teacher.extract_perception_context(&ctx_tail)?;
    Ok(Some(concat_perception_ctx(&entry.ctx, &tail_ctx)?))
}

/// Object-weighted zero-anchored smooth Charbonnier L1 loss:
/// `mean(W * (sqrt(err^2 + 1e-4) - 1e-2))`.
pub(super) fn weighted_charbonnier_mean(err: &Tensor, weight_map: &Tensor) -> Result<Tensor> {
    Ok(err.square()?.add_scalar(1e-4)?.sqrt()?.sub_scalar(1e-2)?.mul(weight_map)?.mean_all()?)
}

/// Object-weighted edge-preserving spatial-gradient MSE loss on horizontal & vertical finite diffs.
pub(super) fn weighted_spatial_gradient_mse(
    x1_err: &Tensor,
    weight_map: &Tensor,
    h: usize,
    w: usize,
) -> Result<Tensor> {
    let mut sum: Option<Tensor> = None;
    let mut count = 0.0f32;
    if w > 1 {
        let dx = x1_err.narrow(3, 1, w - 1)?.sub(&x1_err.narrow(3, 0, w - 1)?)?;
        let wx = weight_map.narrow(3, 1, w - 1)?.add(&weight_map.narrow(3, 0, w - 1)?)?.mul_scalar(0.5)?;
        let lx = dx.square()?.mul(&wx)?.mean_all()?;
        sum = Some(lx);
        count += 1.0;
    }
    if h > 1 {
        let dy = x1_err.narrow(2, 1, h - 1)?.sub(&x1_err.narrow(2, 0, h - 1)?)?;
        let wy = weight_map.narrow(2, 1, h - 1)?.add(&weight_map.narrow(2, 0, h - 1)?)?.mul_scalar(0.5)?;
        let ly = dy.square()?.mul(&wy)?.mean_all()?;
        sum = Some(match sum {
            Some(prev) => prev.add(&ly)?,
            None => ly,
        });
        count += 1.0;
    }
    let total = sum.expect("checked h > 1 || w > 1");
    Ok(if count > 1.0 { total.mul_scalar(1.0 / count)? } else { total })
}

/// Normalize a detached `F32` spatial importance weight map on-device so `mean_all(W) == 1.0`
/// (with zero-sync all-zero safety, returning uniform `1.0` if `mean == 0.0`).
pub(super) fn normalize_weight_map_f32(w: &Tensor) -> Result<Tensor> {
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let wf = match_dtype(&w.detach(), DType::F32)?;
        let mean = wf.mean_all()?;
        let zero = Tensor::zeros_with(mean.dims(), DType::F32, mean.device())?;
        let is_zero = mean.eq(&zero)?;
        let safe_denom = mean.add(&is_zero)?;
        Ok(wf.div(&safe_denom)?.add(&is_zero)?)
    })
}

/// Multi-scale 2-octave spectral Laplacian pyramid flow loss strictly in `F32`:
///
/// - **Octave 0 (fine detail, `H >= 2, W >= 2`)**: `d0 = e0 - up(avg_pool2d(e0, 2))`, weighted by `W_0`,
/// - **Octave 1 (mid-scale detail, `H/2 >= 2, W/2 >= 2`)**: `e1 = avg_pool2d(e0, 2)`,
///   `d1 = e1 - up(avg_pool2d(e1, 2))`, weighted by downsampled `W_1 = avg_pool2d(W_0, 2)`
///   (`mean_all(W_l) == 1.0`),
///
/// `weight_map` is expected to be pre-normalized (`mean_all(weight_map) == 1.0`); on even grids,
/// `avg_pool2d(2, 2)` preserves `mean_all == 1.0` directly, while odd-grid trimming re-normalizes
/// the cropped `W_0` / `W_1` via [`normalize_weight_map_f32`] to preserve `mean_all == 1.0`.
///
/// Evaluated with zero-anchored smooth Charbonnier L1 (`sqrt(d^2 + 1e-4) - 1e-2`), guaranteeing
/// exact `0.0` loss and `0.0` gradient at zero residual and strictly `C^infty` derivatives everywhere.
pub fn laplacian_pyramid_flow_loss(x1_err: &Tensor, weight_map: &Tensor) -> Result<Tensor> {
    let (b, _, h, w) = x1_err.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "laplacian_pyramid_flow_loss: expected 4-D x1_err [B, C, H, W], got {:?}",
            x1_err.dims()
        ))
    })?;
    let (wb, _, wh, ww) = weight_map.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "laplacian_pyramid_flow_loss: expected 4-D weight_map [B, 1, H, W], got {:?}",
            weight_map.dims()
        ))
    })?;
    if wb != b || wh != h || ww != w {
        return Err(OmniError::Invalid(format!(
            "laplacian_pyramid_flow_loss: x1_err {:?} spatial/batch mismatch with weight_map {:?}",
            x1_err.dims(),
            weight_map.dims()
        )));
    }
    with_autocast(false, || -> Result<Tensor> {
        let err_f32 = match_dtype(x1_err, DType::F32)?;
        if h < 2 || w < 2 {
            return Ok(err_f32.mul_scalar(0.0)?.mean_all()?);
        }
        let w_f32 = match_dtype(&weight_map.detach(), DType::F32)?;

        let (h0, w0) = ((h / 2) * 2, (w / 2) * 2);
        let trimmed0 = h0 != h || w0 != w;
        let e0 = if trimmed0 { err_f32.narrow(2, 0, h0)?.narrow(3, 0, w0)? } else { err_f32 };
        let wm0 = if trimmed0 {
            normalize_weight_map_f32(&w_f32.narrow(2, 0, h0)?.narrow(3, 0, w0)?)?
        } else {
            w_f32
        };

        let e1 = e0.avg_pool2d(2, 2, 0)?;
        let d0 = e0.sub(&e1.upsample_nearest2d(2)?)?;
        let l0 = weighted_charbonnier_mean(&d0, &wm0)?;

        let (h1, w1) = (h0 / 2, w0 / 2);
        if h1 < 2 || w1 < 2 {
            return Ok(l0);
        }

        let (h1_e, w1_e) = ((h1 / 2) * 2, (w1 / 2) * 2);
        let trimmed1 = h1_e != h1 || w1_e != w1;
        let e1_use = if trimmed1 { e1.narrow(2, 0, h1_e)?.narrow(3, 0, w1_e)? } else { e1 };
        let wm1_raw = {
            let _ng = no_grad();
            wm0.avg_pool2d(2, 2, 0)?
        };
        let wm1 = if trimmed1 {
            normalize_weight_map_f32(&wm1_raw.narrow(2, 0, h1_e)?.narrow(3, 0, w1_e)?)?
        } else {
            wm1_raw
        };

        let e2 = e1_use.avg_pool2d(2, 2, 0)?;
        let d1 = e1_use.sub(&e2.upsample_nearest2d(2)?)?;
        let l1 = weighted_charbonnier_mean(&d1, &wm1)?;
        Ok(l0.add(&l1)?.mul_scalar(0.5)?)
    })
}

/// Exact straight-through soft gradient scaling:
///
/// ```text
/// y = x.detach() + (x - x.detach()) * alpha
/// ```
///
/// Forward output is **bit-identical** to `x` for every finite element in both `F32` and `F16`
/// (`x - x == 0.0`, `0.0 * alpha == 0.0`, `x + 0.0 == x`), while backward gradients with respect to
/// `x` are scaled by exact `alpha in [0.0, 1.0]`.
pub fn scale_grad(x: &Tensor, alpha: f32) -> Result<Tensor> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(OmniError::Invalid(format!(
            "scale_grad: alpha must be finite and in [0.0, 1.0], got {alpha}"
        )));
    }
    if alpha == 0.0 || !folo_core::is_grad_enabled() {
        return Ok(x.detach());
    }
    if alpha == 1.0 || !x.requires_grad() {
        return Ok(x.clone());
    }
    let detached = x.detach();
    Ok(detached.add(&x.sub(&detached)?.mul_scalar(alpha)?)?)
}

/// Apply [`scale_grad`] to every tensor in an [`OmniPerceptionContext`] entering dynamics /
/// `ObjectPriorInjector` so Vision → World forward priors remain bit-identical while flow/dynamics
/// gradients back into `encoder + neck` are scaled by `alpha in [0.0, 1.0]`.
pub fn scale_perception_ctx_grad(ctx: &OmniPerceptionContext, alpha: f32) -> Result<OmniPerceptionContext> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(OmniError::Invalid(format!(
            "scale_perception_ctx_grad: alpha must be finite and in [0.0, 1.0], got {alpha}"
        )));
    }
    if alpha == 0.0 || !folo_core::is_grad_enabled() {
        return Ok(detach_perception_ctx(ctx));
    }
    if alpha == 1.0 {
        return Ok(ctx.clone());
    }
    Ok(OmniPerceptionContext {
        n3: scale_grad(&ctx.n3, alpha)?,
        n4: scale_grad(&ctx.n4, alpha)?,
        n5: scale_grad(&ctx.n5, alpha)?,
        s3: scale_grad(&ctx.s3, alpha)?,
        s4: scale_grad(&ctx.s4, alpha)?,
        s5: scale_grad(&ctx.s5, alpha)?,
        delta_n3: scale_grad(&ctx.delta_n3, alpha)?,
        scene_vec: scale_grad(&ctx.scene_vec, alpha)?,
    })
}

/// Slice the leading `k` rows of an [`OmniPerceptionContext`] (zero-copy when `k == batch`).
fn slice_perception_ctx(
    ctx: &OmniPerceptionContext,
    k: usize,
    batch: usize,
) -> Result<OmniPerceptionContext> {
    if k == batch {
        return Ok(ctx.clone());
    }
    Ok(OmniPerceptionContext {
        n3: ctx.n3.narrow(0, 0, k)?.contiguous()?,
        n4: ctx.n4.narrow(0, 0, k)?.contiguous()?,
        n5: ctx.n5.narrow(0, 0, k)?.contiguous()?,
        s3: ctx.s3.narrow(0, 0, k)?.contiguous()?,
        s4: ctx.s4.narrow(0, 0, k)?.contiguous()?,
        s5: ctx.s5.narrow(0, 0, k)?.contiguous()?,
        delta_n3: ctx.delta_n3.narrow(0, 0, k)?.contiguous()?,
        scene_vec: ctx.scene_vec.narrow(0, 0, k)?.contiguous()?,
    })
}

/// Compute the strictly higher Straight-Flow reference time `t_hi` along the `(z0, x1)` ray:
/// `t_hi = clamp(min(t + 0.25, 0.5 + 0.5 * t), 0.25, 0.99)`.
///
/// For every training time `t in [0.0, 0.95]`, this guarantees `t < t_hi <= 0.975 < 1.0` strictly
/// and chord weight `lambda = (t_hi - t) / (1 - t) in [0.25, 0.50]` strictly positive (never
/// inverting `t_hi < t` or negating velocity supervision at high `t`).
#[inline]
pub(super) fn straight_flow_t_hi(t: f32) -> f32 {
    (t + 0.25).min(0.5 + 0.5 * t).clamp(0.25, 0.99)
}

/// Evaluate the detached higher-time Straight-Flow endpoint target
/// `x1_ref = x_{t_hi} + max(1 - t_hi, 0.05) * v_teacher(x_{t_hi}, t_hi)` along the SAME `(z0, x1)`
/// interpolant ray on the leading `[0..k]` rows (`t_hi = min(t + 0.25, 0.5 + 0.5 * t)`, clamped
/// to `[0.25, 0.99]`), inverting `OmniDynamicsCore::decode_velocity`'s `0.05` denominator floor for
/// `t_hi > 0.95` with ZERO gradient flow into `teacher`.
///
/// When `teacher.config().object_prior` is enabled:
/// - if `cached_ctx` is `Some` (self-distillation with O2M student context), reuses detached
///   `cached_ctx` with zero extra encoder/neck passes;
/// - if `cached_ctx` is `None` (independent / EMA teacher, or eval-mode O2O student context),
///   extracts `teacher.extract_perception_context(&ctx_sub)` inside `no_grad()` so
///   `teacher.object_prior` always sees its own aligned encoder + neck feature space.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_straight_flow_reference(
    teacher: &FoloOmniModel,
    cached_ctx: Option<&OmniPerceptionContext>,
    x1_f32: &Tensor,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    t_vals: &[f32],
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    k: usize,
    batch: usize,
    latent_space: bool,
    device: Device,
) -> Result<Tensor> {
    let _ng = no_grad();
    let slice_b = |t: &Tensor| -> Result<Tensor> {
        if k == batch { Ok(t.detach()) } else { Ok(t.detach().narrow(0, 0, k)?.contiguous()?) }
    };
    let x1_sub = slice_b(x1_f32)?;
    let z0_sub = slice_b(z0)?;
    let ctx_sub = slice_b(ctx_noisy)?;
    let tau_sub = slice_b(tau_dev)?;
    let act_sub = slice_b(action_in)?;
    let mem_sub = memory.map(&slice_b).transpose()?;
    let pctx_sub = if !teacher.config().object_prior {
        None
    } else if let Some(c) = cached_ctx {
        let det = detach_perception_ctx(c);
        Some(slice_perception_ctx(&det, k, batch)?)
    } else if let Some(reused) = take_cached_teacher_ctx(teacher, ctx_noisy, k)? {
        Some(reused)
    } else {
        Some(teacher.extract_perception_context(&ctx_sub)?)
    };

    let (t_hi_dev, one_minus_t_hi, x_t_hi) = with_autocast(false, || -> Result<(Tensor, Tensor, Tensor)> {
        let t_hi_vals: Vec<f32> = t_vals[..k].iter().map(|&tv| straight_flow_t_hi(tv)).collect();
        let t_hi_dev = to_device_f32(&t_hi_vals, [k], device)?;
        let t_hi_4d = t_hi_dev.reshape([k, 1, 1, 1])?;
        let one_minus_hi = t_hi_4d.rsub_scalar(1.0)?;
        let x_t_hi = one_minus_hi.mul(&z0_sub)?.add(&t_hi_4d.mul(&x1_sub)?)?;
        Ok((t_hi_dev, one_minus_hi, x_t_hi))
    })?;

    let pred_ref = teacher.predict_velocity_omni_opts(
        &x_t_hi,
        &ctx_sub,
        &t_hi_dev,
        &tau_sub,
        &act_sub,
        mem_sub.as_ref(),
        pctx_sub.as_ref(),
        OmniVelocityOpts { emit_future: false, compute_reward_done: false },
    )?;

    with_autocast(false, || -> Result<Tensor> {
        let v_ref_f32 = match_dtype(&pred_ref.velocity, DType::F32)?;
        let v_denom = one_minus_t_hi.maximum_scalar(0.05)?;
        let x1_ref = x_t_hi.add(&v_denom.mul(&v_ref_f32)?)?;
        Ok(if latent_space { x1_ref } else { x1_ref.clamp(-1.0, 1.0)? }.detach())
    })
}

/// Weighted two-point Straight-Flow trajectory rectification loss strictly in `F32`:
/// `mean(W * (x1_pred - x1_ref.detach())^2)`.
pub fn straight_flow_loss(x1_pred: &Tensor, x1_ref: &Tensor, weight_map: &Tensor) -> Result<Tensor> {
    with_autocast(false, || -> Result<Tensor> {
        let p = match_dtype(x1_pred, DType::F32)?;
        let r = match_dtype(&x1_ref.detach(), DType::F32)?;
        let w = match_dtype(&weight_map.detach(), DType::F32)?;
        Ok(p.sub(&r)?.square()?.mul(&w)?.mean_all()?)
    })
}

/// Multi-scale (`P3 + P4 + P5`) self-perceptual feature matching loss combining zero-anchored
/// smooth Charbonnier L1 and epsilon-normalized feature-direction distance
/// `0.5 * ||p / sqrt(||p||^2 + eps) - q / sqrt(||q||^2 + eps)||^2`, weighted by per-sample
/// `t_weight` (`[B, 1, 1, 1]`) strictly in `F32`.
///
/// Matches `1 - cos(p, q)` at ordinary feature norms while guaranteeing exact `0.0` loss and
/// `0.0` gradient for identical vectors `p == q` at any norm (including near-zero and exact zero),
/// with strictly finite `C^infty` derivatives everywhere.
pub(super) fn self_perceptual_feature_loss(
    pred_p345: [&Tensor; 3],
    target_p345: [&Tensor; 3],
    t_weight: &Tensor,
) -> Result<Tensor> {
    const CHARB_EPS_SQ: f32 = 1e-4;
    const CHARB_EPS: f32 = 1e-2;
    const COS_EPS: f32 = 1e-6;

    let scale_loss = |p: &Tensor, q: &Tensor| -> Result<Tensor> {
        let p_f32 = match_dtype(p, DType::F32)?;
        let q_f32 = match_dtype(&q.detach(), DType::F32)?;

        let diff = p_f32.sub(&q_f32)?;
        let charb = diff.square()?.add_scalar(CHARB_EPS_SQ)?.sqrt()?.sub_scalar(CHARB_EPS)?;
        let l_charb = charb.mul(t_weight)?.mean_all()?;

        let norm_p = p_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
        let norm_q = q_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
        let p_hat = p_f32.div(&norm_p)?;
        let q_hat = q_f32.div(&norm_q)?;
        let cos_dist = p_hat.sub(&q_hat)?.square()?.sum([1], true)?.mul_scalar(0.5)?;
        let l_cos = cos_dist.mul(t_weight)?.mean_all()?;

        Ok(l_charb.add(&l_cos)?.mul_scalar(0.5)?)
    };

    let l3 = scale_loss(pred_p345[0], target_p345[0])?;
    let l4 = scale_loss(pred_p345[1], target_p345[1])?;
    let l5 = scale_loss(pred_p345[2], target_p345[2])?;
    Ok(l3.add(&l4)?.add(&l5)?.mul_scalar(1.0 / 3.0)?)
}

/// Calibrated V-JEPA future feature pyramid loss aligning `(f3, f4, f5)` with detached clean
/// next-frame `(n3_{t+1}, n4_{t+1}, n5_{t+1})` via Smooth-L1 (Pseudo-Huber) magnitude loss plus
/// optional epsilon-normalized channel cosine direction distance `0.5 * ||p_hat - q_hat||^2`.
///
/// Guarantees exact `0.0` loss and `0.0` gradient when `pred == target` (at any norm, including
/// exact zero), and strictly finite `C^infty` derivatives everywhere.
pub fn jepa_future_feat_loss(
    pred: &FuturePyramid,
    target: &OmniNeckFeatures,
    weight_4d: &Tensor,
    cosine_weight: f32,
) -> Result<Tensor> {
    if !cosine_weight.is_finite() || cosine_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "jepa_future_feat_loss: cosine_weight must be finite and >= 0.0, got {cosine_weight}"
        )));
    }
    const COS_EPS: f32 = 1e-6;
    with_autocast(false, || -> Result<Tensor> {
        let weight_f32 = match_dtype(weight_4d, DType::F32)?;
        let scale_loss = |p: &Tensor, t: &Tensor| -> Result<Tensor> {
            let p_f32 = match_dtype(p, DType::F32)?;
            let t_f32 = match_dtype(&t.detach(), DType::F32)?;
            let diff = p_f32.sub(&t_f32)?;
            // Smooth C-infinity Pseudo-Huber (delta = 1.0): ~0.5 * diff^2 near 0, linear |diff| - 1 at infinity.
            let huber = diff.square()?.add_scalar(1.0)?.sqrt()?.sub_scalar(1.0)?;
            let l_huber = huber.mul(&weight_f32)?.mean_all()?;
            if cosine_weight == 0.0 {
                return Ok(l_huber);
            }
            let norm_p = p_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
            let norm_t = t_f32.square()?.sum([1], true)?.add_scalar(COS_EPS)?.sqrt()?;
            let p_hat = p_f32.div(&norm_p)?;
            let t_hat = t_f32.div(&norm_t)?;
            let cos_dist = p_hat.sub(&t_hat)?.square()?.sum([1], true)?.mul_scalar(0.5)?;
            let l_cos = cos_dist.mul(&weight_f32)?.mean_all()?;
            Ok(l_huber.add(&l_cos.mul_scalar(cosine_weight)?)?)
        };
        let l3 = scale_loss(&pred.f3, &target.n3)?;
        let l4 = scale_loss(&pred.f4, &target.n4)?;
        let l5 = scale_loss(&pred.f5, &target.n5)?;
        Ok(l3.add(&l4)?.add(&l5)?.mul_scalar(1.0 / 3.0)?)
    })
}

/// Evaluate detached 2-half-step shortcut teacher target `0.5 * (v_1 + v_2)` and differentiable
/// student velocity on a deterministic leading `[0..k]` sub-batch, reusing `cached_student_ctx` to
/// avoid redundant encoder/neck passes.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_omni_shortcut_predictions(
    student: &FoloOmniModel,
    teacher: &FoloOmniModel,
    cached_student_ctx: Option<&OmniPerceptionContext>,
    x1_f32: &Tensor,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    batch: usize,
    dt: f32,
    batch_fraction: f32,
    device: Device,
    rng: &mut Rng,
) -> Result<(Tensor, Tensor)> {
    let k = ((batch as f64) * (batch_fraction as f64)).ceil().clamp(1.0, batch as f64) as usize;
    let slice_b = |t: &Tensor| -> Result<Tensor> {
        if k == batch { Ok(t.clone()) } else { Ok(t.narrow(0, 0, k)?.contiguous()?) }
    };

    let x1_sc = slice_b(x1_f32)?;
    let z0_sc = slice_b(z0)?;
    let ctx_sc = slice_b(ctx_noisy)?;
    let tau_sc = slice_b(tau_dev)?;
    let act_sc = slice_b(action_in)?;

    let (t_sc, x_t_sc) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
        let max_t = (1.0f32 - 2.0 * dt).min(0.95 - dt).max(0.0);
        let t_sc = if max_t == 0.0 {
            Tensor::zeros_with([k], DType::F32, device)?
        } else {
            Tensor::rand_uniform_on([k], 0.0, max_t, DType::F32, device, rng)?
        };
        let t_4d = t_sc.reshape([k, 1, 1, 1])?;
        let one_minus = t_4d.rsub_scalar(1.0)?;
        let x_t_sc = one_minus.mul(&z0_sc)?.add(&t_4d.mul(&x1_sc)?)?;
        Ok((t_sc, x_t_sc))
    })?;

    let v_target = {
        let _ng = no_grad();
        let mem_sc_det = memory.map(|m| slice_b(&m.detach())).transpose()?;
        let teacher_ctx = if !teacher.config().object_prior {
            None
        } else if std::ptr::eq(teacher, student)
            && student.detect_head.head_mode() == HeadMode::O2m
            && let Some(c) = cached_student_ctx
        {
            let det = detach_perception_ctx(c);
            Some(slice_perception_ctx(&det, k, batch)?)
        } else {
            let ctx = teacher.extract_perception_context(&ctx_sc)?;
            store_cached_teacher_ctx(teacher, ctx_noisy, k, &ctx);
            Some(ctx)
        };
        // Prepare ObjectPrior ONCE and reuse it across both half-step teacher evaluations.
        let prepared_prior =
            teacher_ctx.as_ref().map(|c| teacher.prepare_object_prior(c, false)).transpose()?.flatten();
        drop(teacher_ctx);
        let out1 = teacher.predict_velocity_omni_prepared(
            &x_t_sc,
            &ctx_sc,
            &t_sc,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
            prepared_prior.as_ref(),
            false,
            false,
        )?;
        let (v1_f32, x_mid, t_mid) = with_autocast(false, || -> Result<(Tensor, Tensor, Tensor)> {
            let v1 = match_dtype(&out1.velocity, DType::F32)?;
            let x_mid = x_t_sc.add(&v1.mul_scalar(dt)?)?;
            let t_mid = t_sc.add_scalar(dt)?;
            Ok((v1, x_mid, t_mid))
        })?;
        let out2 = teacher.predict_velocity_omni_prepared(
            &x_mid,
            &ctx_sc,
            &t_mid,
            &tau_sc,
            &act_sc,
            mem_sc_det.as_ref(),
            prepared_prior.as_ref(),
            false,
            false,
        )?;
        with_autocast(false, || -> Result<Tensor> {
            let v2 = match_dtype(&out2.velocity, DType::F32)?;
            Ok(v1_f32.add(&v2)?.mul_scalar(0.5)?.detach())
        })?
    };

    let mem_sc = memory.map(&slice_b).transpose()?;
    let student_ctx_sc = cached_student_ctx.map(|c| slice_perception_ctx(c, k, batch)).transpose()?;
    let sc_pred = student.predict_velocity_omni_opts(
        &x_t_sc,
        &ctx_sc,
        &t_sc,
        &tau_sc,
        &act_sc,
        mem_sc.as_ref(),
        student_ctx_sc.as_ref(),
        OmniVelocityOpts { emit_future: false, compute_reward_done: false },
    )?;
    Ok((sc_pred.velocity, v_target))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_nn::Module;
    use folo_world::WorldActionConfig;

    use super::{TEACHER_CTX_CACHE, TeacherPerceptionCacheGuard};
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::model::FoloOmniModel;
    use crate::objective::{OmniObjective, OmniObjectiveConfig};

    fn make_test_model(seed: u64) -> FoloOmniModel {
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_object_prior(true)
        .with_predictive_fusion(true);
        let model = FoloOmniModel::new(cfg, &mut Rng::seed(seed)).unwrap();
        let mut rng = Rng::seed(seed ^ 0x1357);
        let _ng = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("spatial_proj.")
                || name.contains("cond_fc2.")
                || name.contains("out_conv.")
                || name.contains("film.proj.")
                || name.contains("fuse_out.")
                || name.ends_with(".gamma")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
        model
    }

    #[test]
    fn teacher_perception_cache_guard_exact_parity_all_fraction_ratios_and_drop_cleanup() {
        let student = make_test_model(7101);
        let teacher = make_test_model(7102);
        teacher.eval();
        for p in teacher.parameters() {
            p.set_requires_grad(false);
        }

        let mut drng = Rng::seed(7103);
        let x1 = Tensor::randn([4, 3, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
        let ctx = Tensor::randn([4, 6, 32, 32], 0.0, 0.5, &mut drng).clamp(-1.0, 1.0).unwrap();
        let act = Tensor::from_vec(vec![0u32, 1, 2, 3, 1, 0, 3, 2], [4, 2]).unwrap();

        // Exercise equal (2 vs 2), extend (1 vs 3), and slice (3 vs 1) row counts.
        for (sc_frac, sf_frac) in [(0.5f32, 0.5f32), (0.25, 0.75), (0.75, 0.25)] {
            let obj = OmniObjective::new(OmniObjectiveConfig {
                t_zero_prob: 0.0,
                context_noise_prob: 0.0,
                cfg_drop_prob: 0.0,
                det_loss_weight: 0.0,
                future_feat_weight: 0.0,
                future_det_weight: 0.0,
                temporal_det_weight: 0.0,
                shortcut_consistency_weight: 0.5,
                shortcut_batch_fraction: sc_frac,
                flow_straightness_weight: 0.25,
                straightness_batch_fraction: sf_frac,
                ..OmniObjectiveConfig::default()
            })
            .unwrap();

            let (uncached, _) = obj
                .compute_joint_step(
                    &student,
                    Some(&teacher),
                    &x1,
                    &ctx,
                    &act,
                    None,
                    None,
                    None,
                    None,
                    None,
                    &mut Rng::seed(7104),
                )
                .unwrap();
            let g_uncached = uncached.total.backward().unwrap();

            let cached = {
                let _guard = TeacherPerceptionCacheGuard::enter();
                obj.compute_joint_step(
                    &student,
                    Some(&teacher),
                    &x1,
                    &ctx,
                    &act,
                    None,
                    None,
                    None,
                    None,
                    None,
                    &mut Rng::seed(7104),
                )
                .unwrap()
                .0
            };
            // Verify guard drop leaves zero retained cached tensors.
            TEACHER_CTX_CACHE.with(|cell| {
                let st = cell.borrow();
                assert_eq!(st.active_depth, 0);
                assert!(st.entry.is_none());
            });
            let g_cached = cached.total.backward().unwrap();

            assert!(
                (uncached.shortcut - cached.shortcut).abs() < 1e-6
                    && (uncached.straightness - cached.straightness).abs() < 1e-6
                    && (uncached.total_value - cached.total_value).abs() < 1e-6,
                "sc={sc_frac} sf={sf_frac}: cached vs uncached loss drift: u={uncached:?} c={cached:?}"
            );
            for (name, p) in student.named_parameters() {
                match (g_uncached.get(&p), g_cached.get(&p)) {
                    (Some(a), Some(b)) => {
                        let va = a.to_vec::<f32>().unwrap();
                        let vb = b.to_vec::<f32>().unwrap();
                        let max_diff = va.iter().zip(&vb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-5,
                            "sc={sc_frac} sf={sf_frac}: grad `{name}` drifted by {max_diff}"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("sc={sc_frac} sf={sf_frac}: grad presence mismatch for `{name}`"),
                }
            }
        }
    }
}
