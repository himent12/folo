//! Object- and memory-aware RL state feature extraction directly from [`FoloOmniModel`]'s shared
//! perception pyramid (`OmniPerceptionContext`, `OmniRolloutState`, `BatchedOmniState`, or
//! `FuturePyramid`), requiring **zero** duplicate CNN pixel encoders.
//!
//! Layout of `[B, feature_dim]`:
//! `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]`
//! plus `[GAP(memory), GMP(memory)]` when `memory_channels > 0`.

use folo_core::Tensor;

use crate::engine::helpers::{PrevN3Tag, perception_weights_sig};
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
/// Produces `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]` plus
/// `[GAP(memory), GMP(memory)]` when `memory` is `Some` — living in the exact same PAN-FPN neck
/// feature space as [`extract_rl_features_from_future`].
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
    let (bn5, cn5, _, _) = ctx.n5.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_ctx: n5 must be 4-D, got {:?}", ctx.n5.dims()))
    })?;
    if bs3 != b
        || hs3 != h3
        || ws3 != w3
        || bd3 != b
        || cd3 != cn3
        || hd3 != h3
        || wd3 != w3
        || bn5 != b
        || cn5 == 0
    {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_ctx: mismatched shapes (n3={:?}, s3={:?}, delta_n3={:?}, n5={:?})",
            ctx.n3.dims(),
            ctx.s3.dims(),
            ctx.delta_n3.dims(),
            ctx.n5.dims()
        )));
    }

    let gap_n3 = ctx.n3.mean([2, 3], false)?;
    let dt = gap_n3.dtype();
    let gmp_n3 = spatial_max_safe(&ctx.n3, dt)?;
    let gap_s3 = match_dtype(&ctx.s3.mean([2, 3], false)?, dt)?;
    let gmp_s3 = spatial_max_safe(&ctx.s3, dt)?;
    let gap_dn3 = match_dtype(&ctx.delta_n3.abs()?.mean([2, 3], false)?, dt)?;
    let gap_n5 = match_dtype(&ctx.n5.mean([2, 3], false)?, dt)?;
    let gmp_n5 = spatial_max_safe(&ctx.n5, dt)?;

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
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, gap_n5, gmp_n5, gap_mem, gmp_mem], 1)?
    } else {
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, gap_n5, gmp_n5], 1)?
    };
    OmniRlFeatures::new(tensor)
}

fn validate_memory_for_model(
    omni: &FoloOmniModel,
    memory: Option<&Tensor>,
    expected_b: usize,
    caller: &str,
) -> Result<()> {
    let want_ch = omni.config().memory_channels;
    match (want_ch > 0, memory) {
        (false, None) => Ok(()),
        (true, Some(mem)) => {
            let (bm, cm, _, _) = mem.dims4().map_err(|_| {
                OmniError::Invalid(format!(
                    "{caller}: memory must be 4-D [B, {want_ch}, H, W], got {:?}",
                    mem.dims()
                ))
            })?;
            if bm != expected_b || cm != want_ch {
                return Err(OmniError::Invalid(format!(
                    "{caller}: memory shape {:?} incompatible with batch {expected_b} and memory_channels {want_ch}",
                    mem.dims()
                )));
            }
            Ok(())
        }
        _ => Err(OmniError::Invalid(format!(
            "{caller}: memory presence ({}) != model memory_channels ({want_ch})",
            memory.is_some()
        ))),
    }
}

fn reusable_prev_n3<'a>(
    omni: &FoloOmniModel,
    context: &Tensor,
    prev_n3: &'a Option<Tensor>,
    prev_n3_tag: Option<PrevN3Tag>,
) -> Option<&'a Tensor> {
    if omni.config().context_len < 2 {
        return None;
    }
    let (b, _, h, w) = context.dims4().ok()?;
    let p = prev_n3.as_ref()?;
    let tag = prev_n3_tag?;
    if tag.context_id != context.id()
        || tag.context_version != context.storage_version()
        || tag.weights_sig != perception_weights_sig(omni)
    {
        return None;
    }
    let exp_dims = [b, omni.config().scale.spec().neck[0], h / 8, w / 8];
    if p.device() != context.device() || p.dims() != exp_dims {
        return None;
    }
    Some(p)
}

/// Extract `[1, feature_dim]` RL state features from a single-stream [`OmniRolloutState`],
/// reusing `state.prev_n3` only when its provenance tag and shape match `(state.context, omni)`.
pub fn extract_rl_features_from_state(
    omni: &FoloOmniModel,
    state: &OmniRolloutState,
) -> Result<OmniRlFeatures> {
    let (b, _, _, _) = state.context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "extract_rl_features_from_state: context must be 4-D, got {:?}",
            state.context.dims()
        ))
    })?;
    validate_memory_for_model(omni, state.memory.as_ref(), b, "extract_rl_features_from_state")?;
    let valid_prev_n3 = reusable_prev_n3(omni, &state.context, &state.prev_n3, state.prev_n3_tag);
    let ctx = omni.extract_perception_context_with_prev_n3(&state.context, valid_prev_n3)?;
    extract_rl_features_from_ctx(&ctx, state.memory.as_ref())
}

/// Extract `[active_branches, feature_dim]` RL state features from a [`BatchedOmniState`],
/// reusing validated `prev_n3` and skipping padded trailing slots when `active_branches < batch_size`.
pub fn extract_rl_features_from_batched_state(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    active_branches: Option<usize>,
) -> Result<OmniRlFeatures> {
    let (b, _, _, _) = state.context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "extract_rl_features_from_batched_state: context must be 4-D, got {:?}",
            state.context.dims()
        ))
    })?;
    validate_memory_for_model(omni, state.memory.as_ref(), b, "extract_rl_features_from_batched_state")?;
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
    let prev_n3_in = reusable_prev_n3(omni, &state.context, &state.prev_n3, state.prev_n3_tag)
        .map(|p| if active == b { Ok(p.clone()) } else { p.narrow(0, 0, active) })
        .transpose()?;
    let ctx = omni.extract_perception_context_with_prev_n3(&ctx_in, prev_n3_in.as_ref())?;
    extract_rl_features_from_ctx(&ctx, mem_in.as_ref())
}

/// Extract `[slots.len(), feature_dim]` RL state features for a subset of unique parent slots in
/// `state` (used by Policy-Guided `BeamSearch` before `select_branches` replicates parents `k` times).
pub(crate) fn extract_rl_features_for_batched_slots(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    slots: &[usize],
) -> Result<OmniRlFeatures> {
    if slots.is_empty() {
        return Err(OmniError::Invalid(
            "extract_rl_features_for_batched_slots: slots cannot be empty".into(),
        ));
    }
    if slots.iter().enumerate().all(|(i, &s)| s == i) {
        return extract_rl_features_from_batched_state(omni, state, Some(slots.len()));
    }
    let (b, _, _, _) = state.context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "extract_rl_features_for_batched_slots: context must be 4-D, got {:?}",
            state.context.dims()
        ))
    })?;
    validate_memory_for_model(omni, state.memory.as_ref(), b, "extract_rl_features_for_batched_slots")?;
    let mut ids = Vec::with_capacity(slots.len());
    for &s in slots {
        if s >= b {
            return Err(OmniError::Invalid(format!(
                "extract_rl_features_for_batched_slots: slot {s} out of range 0..{b}"
            )));
        }
        ids.push(s as u32);
    }
    let dev = state.context.device();
    let mut idx = Tensor::from_vec(ids, [slots.len()])?;
    if !dev.is_cpu() {
        idx = idx.to_device(dev)?;
    }
    let ctx_in = state.context.index_select(0, &idx)?;
    let mem_in = state.memory.as_ref().map(|m| m.index_select(0, &idx)).transpose()?;
    let prev_n3_in = reusable_prev_n3(omni, &state.context, &state.prev_n3, state.prev_n3_tag)
        .map(|p| p.index_select(0, &idx))
        .transpose()?;
    let ctx = omni.extract_perception_context_with_prev_n3(&ctx_in, prev_n3_in.as_ref())?;
    extract_rl_features_from_ctx(&ctx, mem_in.as_ref())
}

/// Extract `[states.len(), feature_dim]` RL state features across a slice of single-stream
/// [`OmniRolloutState`]s in one batched perception pass (used by chunked `BeamSearch`).
pub(crate) fn extract_rl_features_from_states(
    omni: &FoloOmniModel,
    states: &[&OmniRolloutState],
) -> Result<OmniRlFeatures> {
    if states.is_empty() {
        return Err(OmniError::Invalid("extract_rl_features_from_states: states cannot be empty".into()));
    }
    if states.len() == 1 {
        return extract_rl_features_from_state(omni, states[0]);
    }
    let mut ctxs = Vec::with_capacity(states.len());
    let mut mems = Vec::with_capacity(states.len());
    let mut prevs = Vec::with_capacity(states.len());
    let mut all_prev_valid = omni.config().context_len >= 2;
    for st in states {
        let (b, _, _, _) = st.context.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "extract_rl_features_from_states: context must be 4-D, got {:?}",
                st.context.dims()
            ))
        })?;
        validate_memory_for_model(omni, st.memory.as_ref(), b, "extract_rl_features_from_states")?;
        ctxs.push(st.context.clone());
        if let Some(m) = &st.memory {
            mems.push(m.clone());
        }
        if all_prev_valid {
            if let Some(p) = reusable_prev_n3(omni, &st.context, &st.prev_n3, st.prev_n3_tag) {
                prevs.push(p.clone());
            } else {
                all_prev_valid = false;
            }
        }
    }
    let ctx_batch = Tensor::cat(&ctxs, 0)?;
    let mem_batch = if mems.is_empty() { None } else { Some(Tensor::cat(&mems, 0)?) };
    let prev_batch = if all_prev_valid { Some(Tensor::cat(&prevs, 0)?) } else { None };
    let ctx = omni.extract_perception_context_with_prev_n3(&ctx_batch, prev_batch.as_ref())?;
    extract_rl_features_from_ctx(&ctx, mem_batch.as_ref())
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
    let spec = omni.config().scale.spec();
    let f3 = match_dtype(&future.f3, omni.weight_dtype())?;
    let f5 = match_dtype(&future.f5, omni.weight_dtype())?;
    let (b, cn3, h3, w3) = f3.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_future: f3 must be 4-D, got {:?}", f3.dims()))
    })?;
    let (b5, c5, _, _) = f5.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_future: f5 must be 4-D, got {:?}", f5.dims()))
    })?;
    if cn3 != spec.neck[0] {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_future: f3 channels ({cn3}) != model neck[0] ({})",
            spec.neck[0]
        )));
    }
    if b5 != b || c5 != spec.neck[2] {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_future: f5 shape {:?} incompatible with batch {b} and neck[2] ({})",
            f5.dims(),
            spec.neck[2]
        )));
    }
    validate_memory_for_model(omni, memory, b, "extract_rl_features_from_future")?;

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
        let gap_mem = match_dtype(&mem.mean([2, 3], false)?, dt)?;
        let gmp_mem = spatial_max_safe(mem, dt)?;
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, gap_f5, gmp_f5, gap_mem, gmp_mem], 1)?
    } else {
        Tensor::cat(&[gap_n3, gmp_n3, gap_s3, gmp_s3, gap_dn3, gap_f5, gmp_f5], 1)?
    };
    OmniRlFeatures::new(tensor)
}
