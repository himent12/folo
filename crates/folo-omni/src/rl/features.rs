//! Object- and memory-aware RL state feature extraction directly from [`FoloOmniModel`]'s shared
//! perception pyramid (`OmniPerceptionContext`, `OmniRolloutState`, `BatchedOmniState`, or
//! `FuturePyramid`), requiring **zero** duplicate CNN pixel encoders.
//!
//! Supports two [`OmniRlFeatureMode`] layouts:
//! - [`OmniRlFeatureMode::LegacyPool`] (`v1` default):
//!   `[GAP(n3), GMP(n3), GAP(s3), GMP(s3), GAP(|delta_n3|), GAP(n5), GMP(n5)]`
//!   plus `[GAP(memory), GMP(memory)]` when `memory_channels > 0`.
//! - [`OmniRlFeatureMode::GeoSpatial`]:
//!   all `LegacyPool` features plus:
//!   1. Mass-gated differentiable class spatial moments `(mu_x, mu_y, sigma_x, sigma_y)` on `s3`
//!      over normalized `[-1, 1]` `(u, v)` coordinate grids (`4 * nc`),
//!   2. Signed spatial motion dipole moments `[GAP(delta_n3), mean(u * delta_n3), mean(v * delta_n3)]`
//!      (`3 * neck_c3`),
//!   3. 2×2 spatial quadrant pooling (`TL, TR, BL, BR`) on `s3` (`4 * nc`) and `n5` (`4 * neck_c5`),
//!      gracefully broadcasting `1×1` grids so `feature_dim` is resolution-independent,
//!   4. Mass-gated pairwise relational geometry
//!      `(m_i * m_j * (mu_x_j - mu_x_i), m_i * m_j * (mu_y_j - mu_y_i), m_i * m_j * sqrt(dx^2 + dy^2 + eps))`
//!      for all class pairs `0 <= i < j < min(nc, 12)` (`3 * K * (K - 1) / 2`).

use std::cell::RefCell;
use std::collections::HashMap;

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};

use crate::engine::helpers::{PrevN3Tag, perception_weights_sig};
use crate::engine::{BatchedOmniState, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::model::ops::{match_dtype, spatial_max_safe};
use crate::model::{FoloOmniModel, FuturePyramid, OmniPerceptionContext};

use super::config::{MAX_GEOSPATIAL_PAIRWISE_CLASSES, OmniRlFeatureMode};

/// Denominator stabilizer for sharpened class spatial mass `w_c = s3_c^2 / (sum(s3_c^2) + eps)`.
const GEOSPATIAL_MOMENT_EPS: f32 = 1e-6;

/// Variance stabilizer for differentiable spatial spread `sqrt(var + eps)`.
const GEOSPATIAL_VAR_EPS: f32 = 1e-6;

/// Distance stabilizer for differentiable pairwise Euclidean distance `sqrt(dx^2 + dy^2 + eps)`.
const GEOSPATIAL_DIST_EPS: f32 = 1e-6;

/// `folo_gpu::GpuContext` static cache namespaces for constant `GeoSpatial` coordinate grids
/// and pairwise index tensors (distinct from `folo-vision` 1..=3 and `OMNI_ANCHORS_NS` = 11;
/// automatically reclaimed on `GpuContext::release_memory()`).
const OMNI_RL_COORD_GRID_NS: u8 = 12;
const OMNI_RL_PAIRWISE_IDX_NS: u8 = 13;
const OMNI_RL_GEO_CACHE_CAP: usize = 64;

thread_local! {
    static CPU_COORD_GRID_CACHE: RefCell<HashMap<(usize, [usize; 4]), Tensor>> = RefCell::new(HashMap::new());
    static CPU_PAIRWISE_IDX_CACHE: RefCell<HashMap<usize, (Tensor, Tensor)>> = RefCell::new(HashMap::new());
}

#[inline]
fn device_cache_key(dev: Device) -> u64 {
    match dev {
        Device::Cpu => 0,
        Device::Gpu(id) => (id as u64) + 1,
    }
}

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

/// Return a cached 1-D normalized coordinate ramp spanning `[-1, 1]` (or `[0.0]` when `len == 1`)
/// with the requested 4-D broadcast shape on `device` (avoiding repeated host→GPU uploads).
fn cached_coord_grid_1d(len: usize, shape: [usize; 4], device: Device) -> Result<Tensor> {
    let build = || -> Result<Tensor> {
        let _ng = no_grad();
        let vals: Vec<f32> = if len <= 1 {
            vec![0.0f32; len]
        } else {
            let denom = (len - 1) as f64;
            (0..len).map(|i| (-1.0 + 2.0 * (i as f64) / denom) as f32).collect()
        };
        let mut t = Tensor::from_vec(vals, shape)?;
        if !device.is_cpu() {
            t = t.to_device(device)?;
        }
        Ok(t.detach())
    };

    if device.is_cpu() {
        return CPU_COORD_GRID_CACHE.with(|cell| {
            let key = (len, shape);
            if let Some(hit) = cell.borrow().get(&key) {
                return Ok(hit.clone());
            }
            let t = build()?;
            let mut map = cell.borrow_mut();
            if map.len() >= OMNI_RL_GEO_CACHE_CAP {
                map.clear();
            }
            map.insert(key, t.clone());
            Ok(t)
        });
    }

    if let Some(ctx) = folo_gpu::context_for(device) {
        let key = [
            device_cache_key(device),
            len as u64,
            shape[0] as u64,
            shape[1] as u64,
            shape[2] as u64,
            shape[3] as u64,
        ];
        let cached = ctx.cached_static_value(OMNI_RL_COORD_GRID_NS, &key, OMNI_RL_GEO_CACHE_CAP, build)?;
        return Ok((*cached).clone());
    }
    build()
}

/// Return cached pairwise index tensors `(ti, tj)` (`U32`, `[k * (k - 1) / 2]`) on `device` for
/// all ordered pairs `0 <= i < j < k` (avoiding repeated host→GPU uploads).
fn cached_pairwise_indices(k: usize, device: Device) -> Result<(Tensor, Tensor)> {
    let build = || -> Result<(Tensor, Tensor)> {
        let _ng = no_grad();
        let num_pairs = k * (k - 1) / 2;
        let mut idx_i = Vec::with_capacity(num_pairs);
        let mut idx_j = Vec::with_capacity(num_pairs);
        for i in 0..k {
            for j in (i + 1)..k {
                idx_i.push(i as u32);
                idx_j.push(j as u32);
            }
        }
        let mut ti = Tensor::from_vec(idx_i, [num_pairs])?;
        let mut tj = Tensor::from_vec(idx_j, [num_pairs])?;
        if !device.is_cpu() {
            ti = ti.to_device(device)?;
            tj = tj.to_device(device)?;
        }
        Ok((ti.detach(), tj.detach()))
    };

    if device.is_cpu() {
        return CPU_PAIRWISE_IDX_CACHE.with(|cell| {
            if let Some((ti, tj)) = cell.borrow().get(&k) {
                return Ok((ti.clone(), tj.clone()));
            }
            let pair = build()?;
            let mut map = cell.borrow_mut();
            if map.len() >= OMNI_RL_GEO_CACHE_CAP {
                map.clear();
            }
            map.insert(k, (pair.0.clone(), pair.1.clone()));
            Ok(pair)
        });
    }

    if let Some(ctx) = folo_gpu::context_for(device) {
        let key = [device_cache_key(device), k as u64];
        let cached = ctx.cached_static_value(OMNI_RL_PAIRWISE_IDX_NS, &key, OMNI_RL_GEO_CACHE_CAP, build)?;
        return Ok((cached.0.clone(), cached.1.clone()));
    }
    build()
}

/// 2×2 Spatial Quadrant Average Pooling (`[TL, TR, BL, BR]`) mapping `[B, C, H, W]` -> `[B, 4 * C]`.
///
/// Handles `1×1` grids (such as `n5` on `32×32` `TinyTest`) by repeating the single cell across all
/// four quadrants, and handles odd dimensions symmetrically (`top = 0..ceil(H/2)`, `bot = H/2..H`),
/// ensuring `feature_dim` is strictly resolution-independent.
fn quadrant_pool_2x2(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    if h == 1 && w == 1 {
        let v = x.reshape([b, c])?;
        return Ok(Tensor::cat(&[v.clone(), v.clone(), v.clone(), v], 1)?);
    }
    let h_half = h.div_ceil(2);
    let h_bot = h / 2;
    let w_half = w.div_ceil(2);
    let w_right = w / 2;

    let top = x.narrow(2, 0, h_half)?;
    let bot = x.narrow(2, h_bot, h_half)?;
    let tl = top.narrow(3, 0, w_half)?.mean([2, 3], false)?;
    let tr = top.narrow(3, w_right, w_half)?.mean([2, 3], false)?;
    let bl = bot.narrow(3, 0, w_half)?.mean([2, 3], false)?;
    let br = bot.narrow(3, w_right, w_half)?.mean([2, 3], false)?;
    Ok(Tensor::cat(&[tl, tr, bl, br], 1)?)
}

/// Compute the [`OmniRlFeatureMode::GeoSpatial`] extension feature chunks in strict `F32` (preventing
/// `F16` underflow on `s3^2` / `eps = 1e-6`), then cast back to `target_dt`.
fn geospatial_extension_parts(
    s3: &Tensor,
    delta_n3: &Tensor,
    n5: &Tensor,
    target_dt: DType,
) -> Result<Vec<Tensor>> {
    let (b, nc, h3, w3) = s3.dims4()?;
    let dev = s3.device();

    with_autocast(false, || -> Result<Vec<Tensor>> {
        let s3_f = match_dtype(s3, DType::F32)?;
        let dn3_f = match_dtype(delta_n3, DType::F32)?;
        let n5_f = match_dtype(n5, DType::F32)?;

        let u_grid = cached_coord_grid_1d(w3, [1, 1, 1, w3], dev)?;
        let v_grid = cached_coord_grid_1d(h3, [1, 1, h3, 1], dev)?;

        // (a) Mass-gated differentiable spatial moments per class on `s3`:
        // w_c = s3_c^2 / (sum_{y,x} s3_c^2 + eps), gated by m_c = max_{y,x}(s3_c).
        let s3_sq = s3_f.square()?;
        let mass_sum = s3_sq.sum([2, 3], true)?.add_scalar(GEOSPATIAL_MOMENT_EPS)?;
        let w = s3_sq.div(&mass_sum)?;
        let raw_mu_x = w.mul(&u_grid)?.sum([2, 3], false)?;
        let raw_mu_y = w.mul(&v_grid)?.sum([2, 3], false)?;

        let du = u_grid.sub(&raw_mu_x.reshape([b, nc, 1, 1])?)?;
        let dv = v_grid.sub(&raw_mu_y.reshape([b, nc, 1, 1])?)?;
        let var_x = w.mul(&du.square()?)?.sum([2, 3], false)?;
        let var_y = w.mul(&dv.square()?)?.sum([2, 3], false)?;
        let raw_sigma_x = var_x.add_scalar(GEOSPATIAL_VAR_EPS)?.sqrt()?;
        let raw_sigma_y = var_y.add_scalar(GEOSPATIAL_VAR_EPS)?.sqrt()?;

        let m = spatial_max_safe(&s3_f, DType::F32)?.maximum_scalar(0.0)?;
        let mu_x = m.mul(&raw_mu_x)?;
        let mu_y = m.mul(&raw_mu_y)?;
        let sigma_x = m.mul(&raw_sigma_x)?;
        let sigma_y = m.mul(&raw_sigma_y)?;

        // (b) Signed spatial motion dipole moments on `delta_n3`.
        let mean_dn3 = dn3_f.mean([2, 3], false)?;
        let dipole_x = dn3_f.mul(&u_grid)?.mean([2, 3], false)?;
        let dipole_y = dn3_f.mul(&v_grid)?.mean([2, 3], false)?;

        // (c) 2×2 Spatial Quadrant Pooling (`TL, TR, BL, BR`) on `s3` and `n5`.
        let quad_s3 = quadrant_pool_2x2(&s3_f)?;
        let quad_n5 = quadrant_pool_2x2(&n5_f)?;

        let mut parts = Vec::with_capacity(12);
        parts.push(match_dtype(&mu_x, target_dt)?);
        parts.push(match_dtype(&mu_y, target_dt)?);
        parts.push(match_dtype(&sigma_x, target_dt)?);
        parts.push(match_dtype(&sigma_y, target_dt)?);
        parts.push(match_dtype(&mean_dn3, target_dt)?);
        parts.push(match_dtype(&dipole_x, target_dt)?);
        parts.push(match_dtype(&dipole_y, target_dt)?);
        parts.push(match_dtype(&quad_s3, target_dt)?);
        parts.push(match_dtype(&quad_n5, target_dt)?);

        // (d) Pairwise relational geometry for 0 <= i < j < min(nc, 12).
        let k = nc.min(MAX_GEOSPATIAL_PAIRWISE_CLASSES);
        if k >= 2 {
            let (ti, tj) = cached_pairwise_indices(k, dev)?;
            let mx_i = raw_mu_x.index_select(1, &ti)?;
            let mx_j = raw_mu_x.index_select(1, &tj)?;
            let my_i = raw_mu_y.index_select(1, &ti)?;
            let my_j = raw_mu_y.index_select(1, &tj)?;
            let m_i = m.index_select(1, &ti)?;
            let m_j = m.index_select(1, &tj)?;

            let gate = m_i.mul(&m_j)?;
            let dx = mx_j.sub(&mx_i)?;
            let dy = my_j.sub(&my_i)?;
            let dist = dx.square()?.add(&dy.square()?)?.add_scalar(GEOSPATIAL_DIST_EPS)?.sqrt()?;
            parts.push(match_dtype(&gate.mul(&dx)?, target_dt)?);
            parts.push(match_dtype(&gate.mul(&dy)?, target_dt)?);
            parts.push(match_dtype(&gate.mul(&dist)?, target_dt)?);
        }

        Ok(parts)
    })
}

/// Unified pooling kernel shared by `extract_rl_features_from_ctx_mode` and
/// `extract_rl_features_from_future_mode` so both paths stay bit-for-bit aligned.
fn pool_rl_features(
    n3: &Tensor,
    s3: &Tensor,
    delta_n3: &Tensor,
    n5: &Tensor,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    let gap_n3 = n3.mean([2, 3], false)?;
    let dt = gap_n3.dtype();
    let gmp_n3 = spatial_max_safe(n3, dt)?;
    let gap_s3 = match_dtype(&s3.mean([2, 3], false)?, dt)?;
    let gmp_s3 = spatial_max_safe(s3, dt)?;
    let gap_dn3 = match_dtype(&delta_n3.abs()?.mean([2, 3], false)?, dt)?;
    let gap_n5 = match_dtype(&n5.mean([2, 3], false)?, dt)?;
    let gmp_n5 = spatial_max_safe(n5, dt)?;

    let mut parts = Vec::with_capacity(21);
    parts.push(gap_n3);
    parts.push(gmp_n3);
    parts.push(gap_s3);
    parts.push(gmp_s3);
    parts.push(gap_dn3);
    parts.push(gap_n5);
    parts.push(gmp_n5);
    if let Some(mem) = memory {
        let gap_mem = match_dtype(&mem.mean([2, 3], false)?, dt)?;
        let gmp_mem = spatial_max_safe(mem, dt)?;
        parts.push(gap_mem);
        parts.push(gmp_mem);
    }
    if mode == OmniRlFeatureMode::GeoSpatial {
        parts.extend(geospatial_extension_parts(s3, delta_n3, n5, dt)?);
    }
    let tensor = Tensor::cat(&parts, 1)?;
    OmniRlFeatures::new(tensor)
}

/// Return all cached GPU/CPU static tensors read by [`geospatial_extension_parts`] so
/// `folo_gpu::ForwardPlans::run_many` can declare them in `list_ext` cleanly.
pub(crate) fn geospatial_static_externals(
    h3: usize,
    w3: usize,
    nc: usize,
    device: Device,
) -> Result<Vec<Tensor>> {
    let mut out = Vec::with_capacity(4);
    out.push(cached_coord_grid_1d(w3, [1, 1, 1, w3], device)?);
    out.push(cached_coord_grid_1d(h3, [1, 1, h3, 1], device)?);
    let k = nc.min(MAX_GEOSPATIAL_PAIRWISE_CLASSES);
    if k >= 2 {
        let (ti, tj) = cached_pairwise_indices(k, device)?;
        out.push(ti);
        out.push(tj);
    }
    Ok(out)
}

/// Extract compact `[B, feature_dim]` RL state features directly from pre-computed pyramid parts
/// without allocating a temporary [`OmniPerceptionContext`] wrapper.
pub(crate) fn extract_rl_features_from_parts(
    n3: &Tensor,
    s3: &Tensor,
    delta_n3: &Tensor,
    n5: &Tensor,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    pool_rl_features(n3, s3, delta_n3, n5, memory, mode)
}

/// Extract compact `[B, feature_dim]` object- and memory-aware RL state features directly from an
/// [`OmniPerceptionContext`] and optional recurrent spatial `memory` (`[B, C_mem, H/8, W/8]`) using
/// [`OmniRlFeatureMode::LegacyPool`].
pub fn extract_rl_features_from_ctx(
    ctx: &OmniPerceptionContext,
    memory: Option<&Tensor>,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_ctx_mode(ctx, memory, OmniRlFeatureMode::LegacyPool)
}

/// Extract compact `[B, feature_dim]` object- and memory-aware RL state features directly from an
/// [`OmniPerceptionContext`] and optional recurrent spatial `memory` under an explicit
/// [`OmniRlFeatureMode`] (`LegacyPool` or `GeoSpatial`).
pub fn extract_rl_features_from_ctx_mode(
    ctx: &OmniPerceptionContext,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    let (b, cn3, h3, w3) = ctx.n3.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_ctx: n3 must be 4-D, got {:?}", ctx.n3.dims()))
    })?;
    let (bs3, nc, hs3, ws3) = ctx.s3.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_ctx: s3 must be 4-D, got {:?}", ctx.s3.dims()))
    })?;
    let (bd3, cd3, hd3, wd3) = ctx.delta_n3.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "extract_rl_features_from_ctx: delta_n3 must be 4-D, got {:?}",
            ctx.delta_n3.dims()
        ))
    })?;
    let (bn5, cn5, h5, w5) = ctx.n5.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_ctx: n5 must be 4-D, got {:?}", ctx.n5.dims()))
    })?;
    if b == 0
        || cn3 == 0
        || h3 == 0
        || w3 == 0
        || bs3 != b
        || nc == 0
        || hs3 != h3
        || ws3 != w3
        || bd3 != b
        || cd3 != cn3
        || hd3 != h3
        || wd3 != w3
        || bn5 != b
        || cn5 == 0
        || h5 == 0
        || w5 == 0
    {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_ctx: mismatched shapes (n3={:?}, s3={:?}, delta_n3={:?}, n5={:?})",
            ctx.n3.dims(),
            ctx.s3.dims(),
            ctx.delta_n3.dims(),
            ctx.n5.dims()
        )));
    }
    if let Some(mem) = memory {
        let (bm, cm, hm, wm) = mem.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "extract_rl_features_from_ctx: memory must be 4-D [B, C_mem, H, W], got {:?}",
                mem.dims()
            ))
        })?;
        if bm != b || cm == 0 || hm == 0 || wm == 0 {
            return Err(OmniError::Invalid(format!(
                "extract_rl_features_from_ctx: memory shape {:?} incompatible with batch {b}",
                mem.dims()
            )));
        }
    }

    pool_rl_features(&ctx.n3, &ctx.s3, &ctx.delta_n3, &ctx.n5, memory, mode)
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

/// Extract `[1, feature_dim]` legacy (`LegacyPool`) RL state features from a single-stream
/// [`OmniRolloutState`], reusing `state.prev_n3` only when its provenance tag and shape match.
pub fn extract_rl_features_from_state(
    omni: &FoloOmniModel,
    state: &OmniRolloutState,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_state_mode(omni, state, OmniRlFeatureMode::LegacyPool)
}

/// Extract `[1, feature_dim]` RL state features from a single-stream [`OmniRolloutState`] under an
/// explicit [`OmniRlFeatureMode`], reusing validated `state.prev_n3`.
pub fn extract_rl_features_from_state_mode(
    omni: &FoloOmniModel,
    state: &OmniRolloutState,
    mode: OmniRlFeatureMode,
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
    extract_rl_features_from_ctx_mode(&ctx, state.memory.as_ref(), mode)
}

/// Extract `[active_branches, feature_dim]` legacy (`LegacyPool`) RL state features from a
/// [`BatchedOmniState`], reusing validated `prev_n3` and skipping padded trailing slots.
pub fn extract_rl_features_from_batched_state(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    active_branches: Option<usize>,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_batched_state_mode(omni, state, active_branches, OmniRlFeatureMode::LegacyPool)
}

/// Extract `[active_branches, feature_dim]` RL state features from a [`BatchedOmniState`] under an
/// explicit [`OmniRlFeatureMode`], reusing validated `prev_n3` and skipping padded trailing slots.
pub fn extract_rl_features_from_batched_state_mode(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    active_branches: Option<usize>,
    mode: OmniRlFeatureMode,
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
    extract_rl_features_from_ctx_mode(&ctx, mem_in.as_ref(), mode)
}

/// Extract `[slots.len(), feature_dim]` RL state features for a subset of unique parent slots in
/// `state` (used by Policy-Guided `BeamSearch` before `select_branches` replicates parents `k` times).
pub(crate) fn extract_rl_features_for_batched_slots(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    slots: &[usize],
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    if slots.is_empty() {
        return Err(OmniError::Invalid(
            "extract_rl_features_for_batched_slots: slots cannot be empty".into(),
        ));
    }
    if slots.iter().enumerate().all(|(i, &s)| s == i) {
        return extract_rl_features_from_batched_state_mode(omni, state, Some(slots.len()), mode);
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
    extract_rl_features_from_ctx_mode(&ctx, mem_in.as_ref(), mode)
}

/// Extract `[states.len(), feature_dim]` RL state features across a slice of single-stream
/// [`OmniRolloutState`]s in one batched perception pass (used by chunked `BeamSearch`).
pub(crate) fn extract_rl_features_from_states(
    omni: &FoloOmniModel,
    states: &[&OmniRolloutState],
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    if states.is_empty() {
        return Err(OmniError::Invalid("extract_rl_features_from_states: states cannot be empty".into()));
    }
    if states.len() == 1 {
        return extract_rl_features_from_state_mode(omni, states[0], mode);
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
    extract_rl_features_from_ctx_mode(&ctx, mem_batch.as_ref(), mode)
}

/// Fast zero-re-encode legacy (`LegacyPool`) RL state feature extraction directly from a
/// world-predicted [`FuturePyramid`], optional `prev_n3` (`delta_n3 = f3 - prev_n3`), and optional
/// recurrent spatial `memory`.
pub fn extract_rl_features_from_future(
    omni: &FoloOmniModel,
    future: &FuturePyramid,
    prev_n3: Option<&Tensor>,
    memory: Option<&Tensor>,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_future_mode(omni, future, prev_n3, memory, OmniRlFeatureMode::LegacyPool)
}

/// Fast zero-re-encode RL state feature extraction directly from a world-predicted
/// [`FuturePyramid`], optional `prev_n3` (for `delta_n3 = f3 - prev_n3`), and optional recurrent
/// spatial `memory` under an explicit [`OmniRlFeatureMode`] (`LegacyPool` or `GeoSpatial`).
///
/// Produces the exact same `[B, feature_dim]` layout as [`extract_rl_features_from_ctx_mode`]
/// without re-running `omni.encoder` or `omni.neck`.
pub fn extract_rl_features_from_future_mode(
    omni: &FoloOmniModel,
    future: &FuturePyramid,
    prev_n3: Option<&Tensor>,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    let spec = omni.config().scale.spec();
    let f3 = match_dtype(&future.f3, omni.weight_dtype())?;
    let f5 = match_dtype(&future.f5, omni.weight_dtype())?;
    let (b, cn3, h3, w3) = f3.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_future: f3 must be 4-D, got {:?}", f3.dims()))
    })?;
    let (b5, c5, h5, w5) = f5.dims4().map_err(|_| {
        OmniError::Invalid(format!("extract_rl_features_from_future: f5 must be 4-D, got {:?}", f5.dims()))
    })?;
    if b == 0 || h3 == 0 || w3 == 0 || cn3 != spec.neck[0] {
        return Err(OmniError::Invalid(format!(
            "extract_rl_features_from_future: f3 shape {:?} incompatible with model neck[0] ({})",
            f3.dims(),
            spec.neck[0]
        )));
    }
    if b5 != b || h5 == 0 || w5 == 0 || c5 != spec.neck[2] {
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

    pool_rl_features(&f3, &s3, &delta_n3, &f5, memory, mode)
}
