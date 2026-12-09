//! Object- and memory-aware RL state feature extraction directly from [`FoloOmniModel`]'s shared
//! perception pyramid (`OmniPerceptionContext`, `OmniRolloutState`, `BatchedOmniState`, or
//! `FuturePyramid`), requiring **zero** duplicate CNN pixel encoders.
//!
//! Layout of `[B, feature_dim]`:
//! `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), scene_vec]`
//! plus `[GAP(memory), GMP(memory)]` when `memory_channels > 0`.

use folo_core::Tensor;

use crate::engine::{BatchedOmniState, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::model::ops::{match_dtype, spatial_max_safe};
use crate::model::{FoloOmniModel, FuturePyramid, OmniPerceptionContext};

/// Compact, object- and memory-aware RL state feature vector `[B, feature_dim]` extracted from
/// [`FoloOmniModel`]'s shared perception pyramid.
#[derive(Debug, Clone)]
pub struct OmniRlFeatures {
    /// Batched state feature tensor `[B, feature_dim]`.
    pub tensor: Tensor,
}

impl OmniRlFeatures {
    /// Wrap a validated 2-D `[B, feature_dim]` feature tensor.
    pub fn new(tensor: Tensor) -> Result<Self> {
        let (b, f) = tensor.dims2().map_err(|_| {
            OmniError::Invalid(format!("OmniRlFeatures: expected [B, feature_dim], got {:?}", tensor.dims()))
        })?;
        if b == 0 || f == 0 {
            return Err(OmniError::Invalid(format!("OmniRlFeatures: dims must be non-zero, got [{b}, {f}]")));
        }
        Ok(Self { tensor })
    }

    /// Borrow the underlying `[B, feature_dim]` tensor.
    #[inline]
    pub fn as_tensor(&self) -> &Tensor {
        &self.tensor
    }

    /// Batch size `B`.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.tensor.dims()[0]
    }

    /// Feature width `feature_dim`.
    #[inline]
    pub fn feature_dim(&self) -> usize {
        self.tensor.dims()[1]
    }
}

/// Extract compact `[B, feature_dim]` object- and memory-aware RL state features directly from an
/// [`OmniPerceptionContext`] and optional recurrent spatial `memory` (`[B, C_mem, H/8, W/8]`).
///
/// Produces `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), scene_vec]` plus
/// `[GAP(memory), GMP(memory)]` when `memory` is `Some`.
pub fn extract_rl_features_from_ctx(
    ctx: &OmniPerceptionContext,
    memory: Option<&Tensor>,
) -> Result<OmniRlFeatures> {
    let (b, cn3, h3, w3) = ctx.n3.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_ctx: n3 must be 4-D, got {:?}", ctx.n3.dims()))
    })?;
    let (bs3, _, hs3, ws3) = ctx.s3.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_ctx: s3 must be 4-D, got {:?}", ctx.s3.dims()))
    })?;
    let (bd3, cd3, hd3, wd3) = ctx.delta_n3.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "extract_rl_features_from_ctx: delta_n3 must be 4-D, got {:?}",
            ctx.delta_n3.dims()
        ))
    })?;
    let (bsv, _) = ctx.scene_vec.dims2().map_err(|_| {
        OmniError::Invalid(format!(
            "extract_rl_features_from_ctx: scene_vec must be 2-D, got {:?}",
            ctx.scene_vec.dims()
        ))
    })?;
    if bs3 != b || hs3 != h3 || ws3 != w3 || bd3 != b || cd3 != cn3 || hd3 != h3 || wd3 != w3 || bsv != b {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_ctx: mismatched shapes (n3={:?}, s3={:?}, delta_n3={:?}, scene_vec={:?})",
            ctx.n3.dims(),
            ctx.s3.dims(),
            ctx.delta_n3.dims(),
            ctx.scene_vec.dims()
        )));
    }

    let gap_n3 = ctx.n3.mean([2, 3], false)?;
    let dt = gap_n3.dtype();
    let gmp_n3 = spatial_max_safe(&ctx.n3, dt)?;
    let gap_s3 = match_dtype(&ctx.s3.mean([2, 3], false)?, dt)?;
    let gmp_s3 = spatial_max_safe(&ctx.s3, dt)?;
    let gap_dn3 = match_dtype(&ctx.delta_n3.abs()?.mean([2, 3], false)?, dt)?;
    let scene = match_dtype(&ctx.scene_vec, dt)?;

    let tensor = if let Some(mem) = memory {
        let (bm, cm, _, _) = mem.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "extract_rl_features_from_ctx: memory must be 4-D [B, C_mem, H, W], got {:?}",
                mem.dims()
            ))
        })?;
        if bm != b || cm == 0 {
            return Err(OmniError::Invalid(format!(
                "extract_rl_features_from_ctx: memory shape {:?} incompatible with batch {b}",
                mem.dims()
            )));
        }
        let gap_mem = match_dtype(&mem.mean([2, 3], false)?, dt)?;
        let gmp_mem = spatial_max_safe(mem, dt)?;
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, scene, gap_mem, gmp_mem], 1)?
    } else {
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, scene], 1)?
    };
    OmniRlFeatures::new(tensor)
}

/// Extract `[1, feature_dim]` RL state features from a single-stream [`OmniRolloutState`],
/// reusing `state.prev_n3` when present to halve perception compute.
pub fn extract_rl_features_from_state(
    omni: &FoloOmniModel,
    state: &OmniRolloutState,
) -> Result<OmniRlFeatures> {
    let want_mem = omni.config().memory_channels > 0;
    if want_mem != state.memory.is_some() {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_state: state.memory presence ({}) != model memory_channels ({})",
            state.memory.is_some(),
            omni.config().memory_channels
        )));
    }
    let valid_prev_n3 = state.prev_n3.as_ref().filter(|p| {
        p.device() == state.context.device()
            && p.dims().first().copied() == state.context.dims().first().copied()
    });
    let ctx = omni.extract_perception_context_with_prev_n3(&state.context, valid_prev_n3)?;
    extract_rl_features_from_ctx(&ctx, state.memory.as_ref())
}

/// Extract `[active_branches, feature_dim]` RL state features from a [`BatchedOmniState`],
/// reusing cached `prev_n3` and skipping padded trailing slots when `active_branches < batch_size`.
pub fn extract_rl_features_from_batched_state(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    active_branches: Option<usize>,
) -> Result<OmniRlFeatures> {
    let want_mem = omni.config().memory_channels > 0;
    if want_mem != state.memory.is_some() {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_batched_state: state.memory presence ({}) != model memory_channels ({})",
            state.memory.is_some(),
            omni.config().memory_channels
        )));
    }
    let b = state.context.dims().first().copied().unwrap_or(0);
    let active = active_branches.unwrap_or(b);
    if active == 0 || active > b {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_batched_state: active_branches ({active}) out of range 1..={b}"
        )));
    }
    let ctx_in = if active == b { state.context.clone() } else { state.context.narrow(0, 0, active)? };
    let mem_in = match &state.memory {
        Some(m) if active == b => Some(m.clone()),
        Some(m) => Some(m.narrow(0, 0, active)?),
        None => None,
    };
    let prev_n3_in = match &state.prev_n3 {
        Some(p) if p.device() == state.context.device() && p.dims().first().copied() == Some(b) => {
            Some(if active == b { p.clone() } else { p.narrow(0, 0, active)? })
        }
        _ => None,
    };
    let ctx = omni.extract_perception_context_with_prev_n3(&ctx_in, prev_n3_in.as_ref())?;
    extract_rl_features_from_ctx(&ctx, mem_in.as_ref())
}

/// Fast zero-re-encode RL state feature extraction directly from a world-predicted [`FuturePyramid`],
/// optional `prev_n3` (for `delta_n3 = f3 - prev_n3`), and optional recurrent spatial `memory`.
///
/// Produces the exact same `[B, feature_dim]` layout as [`extract_rl_features_from_ctx`] without
/// re-running `omni.encoder` or `omni.neck`:
/// `[GAP(f3), GMP(f3), GAP(s3), GMP(s3), GAP(|f3 - prev_n3|), GAP(f5), GMP(f5), (opt) GAP(mem), GMP(mem)]`.
pub fn extract_rl_features_from_future(
    omni: &FoloOmniModel,
    future: &FuturePyramid,
    prev_n3: Option<&Tensor>,
    memory: Option<&Tensor>,
) -> Result<OmniRlFeatures> {
    let want_mem = omni.config().memory_channels > 0;
    if want_mem != memory.is_some() {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_future: memory presence ({}) != model memory_channels ({})",
            memory.is_some(),
            omni.config().memory_channels
        )));
    }
    let f3 = match_dtype(&future.f3, omni.weight_dtype())?;
    let f5 = match_dtype(&future.f5, omni.weight_dtype())?;
    let (b, cn3, h3, w3) = f3.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_future: f3 must be 4-D, got {:?}", f3.dims()))
    })?;
    let (b5, _, _, _) = f5.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_future: f5 must be 4-D, got {:?}", f5.dims()))
    })?;
    if b5 != b {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_future: f5 batch ({b5}) != f3 batch ({b})"
        )));
    }

    let cls3 = omni.detect_head.forward_p3_cls_map(&f3)?;
    let s3 = cls3.sigmoid()?;
    let delta_n3 = if omni.config().context_len >= 2
        && let Some(p) = prev_n3
    {
        let p_cast = match_dtype(p, f3.dtype())?;
        if p_cast.dims() != [b, cn3, h3, w3] {
            return Err(OmniError::Invalid(format!(
                "extract_rl_features_from_future: prev_n3 shape {:?} != f3 shape [{b}, {cn3}, {h3}, {w3}]",
                p_cast.dims()
            )));
        }
        f3.sub(&p_cast)?
    } else {
        Tensor::zeros_with([b, cn3, h3, w3], f3.dtype(), f3.device())?
    };

    let gap_n3 = f3.mean([2, 3], false)?;
    let dt = gap_n3.dtype();
    let gmp_n3 = spatial_max_safe(&f3, dt)?;
    let gap_s3 = match_dtype(&s3.mean([2, 3], false)?, dt)?;
    let gmp_s3 = spatial_max_safe(&s3, dt)?;
    let gap_dn3 = match_dtype(&delta_n3.abs()?.mean([2, 3], false)?, dt)?;
    let gap_f5 = match_dtype(&f5.mean([2, 3], false)?, dt)?;
    let gmp_f5 = spatial_max_safe(&f5, dt)?;

    let tensor = if let Some(mem) = memory {
        let (bm, cm, _, _) = mem.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "extract_rl_features_from_future: memory must be 4-D, got {:?}",
                mem.dims()
            ))
        })?;
        if bm != b || cm == 0 {
            return Err(OmniError::Invalid(format!(
                "extract_rl_features_from_future: memory shape {:?} incompatible with batch {b}",
                mem.dims()
            )));
        }
        let gap_mem = match_dtype(&mem.mean([2, 3], false)?, dt)?;
        let gmp_mem = spatial_max_safe(mem, dt)?;
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, gap_f5, gmp_f5, gap_mem, gmp_mem], 1)?
    } else {
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, gap_f5, gmp_f5], 1)?
    };
    OmniRlFeatures::new(tensor)
}
