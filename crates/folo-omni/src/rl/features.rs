//! Object- and memory-aware RL state feature extraction directly from [`FoloOmniModel`]'s shared
//! perception pyramid (`OmniPerceptionContext`, `OmniRolloutState`, `BatchedOmniState`, or
//! `FuturePyramid`), requiring **zero** duplicate CNN pixel encoders.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::Hash;

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};

use crate::engine::helpers::{PrevN3Tag, perception_weights_sig};
use crate::engine::{BatchedOmniState, OmniRolloutState};
use crate::error::{OmniError, Result, bail_omni, ensure_omni};
use crate::model::ops::{match_dtype, spatial_max_safe, upsample_to};
use crate::model::{FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext};

use super::config::{MAX_GEOSPATIAL_PAIRWISE_CLASSES, OmniRlFeatureMode};

const GEOSPATIAL_EPS: f32 = 1e-6;
const OMNI_RL_COORD_GRID_NS: u8 = 12;
const OMNI_RL_PAIRWISE_IDX_NS: u8 = 13;
const OMNI_RL_GEO_CACHE_CAP: usize = 64;

thread_local! {
    static CPU_COORD_GRID_CACHE: RefCell<HashMap<(usize, [usize; 4]), Tensor>> = RefCell::new(HashMap::new());
    static CPU_PAIRWISE_IDX_CACHE: RefCell<HashMap<(usize, bool), (Tensor, Tensor)>> = RefCell::new(HashMap::new());
}

#[inline]
fn device_cache_key(dev: Device) -> u64 {
    match dev {
        Device::Cpu => 0,
        Device::Gpu(id) => (id as u64) + 1,
    }
}

fn cached_cpu_or_gpu<K, V>(
    device: Device,
    cpu_cache: &'static std::thread::LocalKey<RefCell<HashMap<K, V>>>,
    cpu_key: K,
    gpu_ns: u8,
    gpu_key: &[u64],
    build: impl FnOnce() -> Result<V>,
) -> Result<V>
where
    K: Eq + Hash,
    V: Clone + Send + Sync + 'static,
{
    if device.is_cpu() {
        return cpu_cache.with(|cell| {
            if let Some(hit) = cell.borrow().get(&cpu_key) {
                return Ok(hit.clone());
            }
            let val = build()?;
            let mut map = cell.borrow_mut();
            if map.len() >= OMNI_RL_GEO_CACHE_CAP {
                map.clear();
            }
            map.insert(cpu_key, val.clone());
            Ok(val)
        });
    }
    if let Some(ctx) = folo_gpu::context_for(device) {
        return Ok((*ctx.cached_static_value(gpu_ns, gpu_key, OMNI_RL_GEO_CACHE_CAP, build)?).clone());
    }
    build()
}

/// Compact, object- and memory-aware RL state feature vector `[B, feature_dim]`.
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
        ensure_omni!(b > 0 && f > 0, "OmniRlFeatures: dims must be non-zero, got [{b}, {f}]");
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

fn cached_coord_grid_1d(len: usize, shape: [usize; 4], device: Device) -> Result<Tensor> {
    let gpu_key = [
        device_cache_key(device),
        len as u64,
        shape[0] as u64,
        shape[1] as u64,
        shape[2] as u64,
        shape[3] as u64,
    ];
    cached_cpu_or_gpu(device, &CPU_COORD_GRID_CACHE, (len, shape), OMNI_RL_COORD_GRID_NS, &gpu_key, || {
        let _ng = no_grad();
        let vals: Vec<f32> = if len <= 1 {
            vec![0.0f32; len]
        } else {
            let denom = (len - 1) as f64;
            (0..len).map(|i| (-1.0 + 2.0 * (i as f64) / denom) as f32).collect()
        };
        let t = Tensor::from_vec(vals, shape)?;
        Ok(if device.is_cpu() { t } else { t.to_device(device)? }.detach())
    })
}

fn cached_pairwise_indices(k: usize, device: Device, flat: bool) -> Result<(Tensor, Tensor)> {
    let gpu_key = [device_cache_key(device), k as u64, u64::from(flat)];
    cached_cpu_or_gpu(device, &CPU_PAIRWISE_IDX_CACHE, (k, flat), OMNI_RL_PAIRWISE_IDX_NS, &gpu_key, || {
        let _ng = no_grad();
        let num_pairs = k * (k - 1) / 2;
        let (mut idx_i, mut idx_j) = (Vec::with_capacity(num_pairs), Vec::with_capacity(num_pairs));
        for i in 0..k {
            for j in (i + 1)..k {
                // Class indices for centroids, flattened ordered pairs for local displacements.
                idx_i.push(if flat { i * k + j } else { i } as u32);
                idx_j.push(if flat { j * k + i } else { j } as u32);
            }
        }
        let mut ti = Tensor::from_vec(idx_i, [num_pairs])?;
        let mut tj = Tensor::from_vec(idx_j, [num_pairs])?;
        if !device.is_cpu() {
            ti = ti.to_device(device)?;
            tj = tj.to_device(device)?;
        }
        Ok((ti.detach(), tj.detach()))
    })
}

fn quadrant_pool_2x2(x: &Tensor) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    if h == 1 && w == 1 {
        let v = x.reshape([b, c])?;
        return Ok(Tensor::cat(&[v.clone(), v.clone(), v.clone(), v], 1)?);
    }
    let (h_half, h_bot, w_half, w_right) = (h.div_ceil(2), h / 2, w.div_ceil(2), w / 2);
    let top = x.narrow(2, 0, h_half)?;
    let bot = x.narrow(2, h_bot, h_half)?;
    Ok(Tensor::cat(
        &[
            top.narrow(3, 0, w_half)?.mean([2, 3], false)?,
            top.narrow(3, w_right, w_half)?.mean([2, 3], false)?,
            bot.narrow(3, 0, w_half)?.mean([2, 3], false)?,
            bot.narrow(3, w_right, w_half)?.mean([2, 3], false)?,
        ],
        1,
    )?)
}

/// Reduce each class heatmap relative to every other class. Factor the kernel by
/// anchor class so the largest spatial tensor has 3K channels, independent of
/// the number of pairs. The destination class enters only in the matrix product.
fn local_displacements(
    mass: &Tensor,
    x: &Tensor,
    y: &Tensor,
    spread: &Tensor,
    k: usize,
    forward: &Tensor,
    reverse: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let (b, _, h, w) = mass.dims4()?;
    let dx = x.narrow(1, 0, k)?;
    let dy = y.narrow(1, 0, k)?;
    let kernel = dx.square()?.add(&dy.square()?)?.add_scalar(0.08)?.square()?.recip()?;
    let rows =
        Tensor::cat(&[&kernel, &kernel.mul(&dx)?, &kernel.mul(&dy)?], 1)?.reshape([b, 3 * k, h * w])?;
    let cols = mass.narrow(1, 0, k)?.reshape([b, k, h * w])?.transpose(1, 2)?;
    let all = rows.matmul(&cols)?.reshape([b, 3, k * k])?;
    let directed = |indices: &Tensor| -> Result<(Tensor, Tensor)> {
        let selected = all.index_select(2, indices)?;
        let row = |i| selected.narrow(1, i, 1)?.squeeze(1);
        let z = row(0)?.add_scalar(GEOSPATIAL_EPS)?;
        Ok((row(1)?.div(&z)?, row(2)?.div(&z)?))
    };
    let (ax, ay) = directed(forward)?;
    let (bx, by) = directed(reverse)?;
    // A diffuse class may span multiple objects. Trust the direction measured
    // from the more localized anchor, in proportion to inverse spatial variance.
    let variance = spread.narrow(1, 0, k)?.add_scalar(0.02)?;
    let vi = variance.unsqueeze(2)?;
    let vj = variance.unsqueeze(1)?;
    let alpha = vj.div(&vi.add(&vj)?)?.reshape([b, k * k])?.index_select(1, forward)?;
    let blend = |a: &Tensor, b: &Tensor| a.add(b)?.mul(&alpha)?.sub(b);
    Ok((blend(&ax, &bx)?, blend(&ay, &by)?))
}

fn geospatial_extension_parts(
    s3: &Tensor,
    target_dt: DType,
    motion_and_neck: Option<(&Tensor, &Tensor)>,
) -> Result<Vec<Tensor>> {
    let local = motion_and_neck.is_none();
    let (b, nc, h3, w3) = s3.dims4()?;
    let dev = s3.device();

    with_autocast(false, || -> Result<Vec<Tensor>> {
        let s3_f = match_dtype(s3, DType::F32)?;
        let u_grid = cached_coord_grid_1d(w3, [1, 1, 1, w3], dev)?;
        let v_grid = cached_coord_grid_1d(h3, [1, 1, h3, 1], dev)?;

        let s3_sq = s3_f.square()?;
        let w = s3_sq.div(&s3_sq.sum([2, 3], true)?.add_scalar(GEOSPATIAL_EPS)?)?;
        let raw_mu_x = w.mul(&u_grid)?.sum([2, 3], false)?;
        let raw_mu_y = w.mul(&v_grid)?.sum([2, 3], false)?;
        let x = u_grid.sub(&raw_mu_x.reshape([b, nc, 1, 1])?)?;
        let y = v_grid.sub(&raw_mu_y.reshape([b, nc, 1, 1])?)?;
        let raw_sigma_x = w.mul(&x.square()?)?.sum([2, 3], false)?.add_scalar(GEOSPATIAL_EPS)?.sqrt()?;
        let raw_sigma_y = w.mul(&y.square()?)?.sum([2, 3], false)?.add_scalar(GEOSPATIAL_EPS)?.sqrt()?;

        let m = spatial_max_safe(&s3_f, DType::F32)?.maximum_scalar(0.0)?;
        // Saturate the confidence of a reliably detected class. Missing classes
        // still contribute zero to the moments and every relation they take part in.
        let m = if local { m.div(&m.add_scalar(0.1)?)? } else { m };
        let mut parts = Vec::with_capacity(if local { 8 } else { 12 });
        for t in [&raw_mu_x, &raw_mu_y, &raw_sigma_x, &raw_sigma_y] {
            parts.push(match_dtype(&m.mul(t)?, target_dt)?);
        }
        if let Some((delta_n3, _)) = motion_and_neck {
            let dn3_f = match_dtype(delta_n3, DType::F32)?;
            for t in [
                dn3_f.mean([2, 3], false)?,
                dn3_f.mul(&u_grid)?.mean([2, 3], false)?,
                dn3_f.mul(&v_grid)?.mean([2, 3], false)?,
            ] {
                parts.push(match_dtype(&t, target_dt)?);
            }
        }
        parts.push(match_dtype(&quadrant_pool_2x2(&s3_f)?, target_dt)?);
        if let Some((_, n5)) = motion_and_neck {
            parts.push(match_dtype(&quadrant_pool_2x2(&match_dtype(n5, DType::F32)?)?, target_dt)?);
        }
        let k = nc.min(MAX_GEOSPATIAL_PAIRWISE_CLASSES);
        if k >= 2 {
            let (ti, tj) = cached_pairwise_indices(k, dev, local)?;
            let (gate, dx, dy) = if local {
                let spread = raw_sigma_x.square()?.add(&raw_sigma_y.square()?)?;
                let (dx, dy) = local_displacements(&w, &x, &y, &spread, k, &ti, &tj)?;
                let g = m.narrow(1, 0, k)?;
                let gates = g.unsqueeze(2)?.mul(&g.unsqueeze(1)?)?.reshape([b, k * k])?;
                (gates.index_select(1, &ti)?, dx, dy)
            } else {
                let gate = m.index_select(1, &ti)?.mul(&m.index_select(1, &tj)?)?;
                let dx = raw_mu_x.index_select(1, &tj)?.sub(&raw_mu_x.index_select(1, &ti)?)?;
                let dy = raw_mu_y.index_select(1, &tj)?.sub(&raw_mu_y.index_select(1, &ti)?)?;
                (gate, dx, dy)
            };
            let dist = dx.square()?.add(&dy.square()?)?.add_scalar(GEOSPATIAL_EPS)?.sqrt()?;
            let gate = if local { gate.mul_scalar(3.0)?.div(&dist.add_scalar(0.1)?)? } else { gate };
            for t in [gate.mul(&dx)?, gate.mul(&dy)?, gate.mul(&dist)?] {
                parts.push(match_dtype(&t, target_dt)?);
            }
        }
        Ok(parts)
    })
}

pub(super) fn object_relations(s3: &Tensor, dtype: DType) -> Result<OmniRlFeatures> {
    let parts = geospatial_extension_parts(s3, dtype, None)?;
    OmniRlFeatures::new(Tensor::cat(&parts, 1)?)
}

fn pool_rl_features(
    n3: &Tensor,
    s3: &Tensor,
    delta_n3: &Tensor,
    n5: &Tensor,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    if mode == OmniRlFeatureMode::ObjectRelations {
        return object_relations(s3, n3.dtype());
    }
    let gap_n3 = n3.mean([2, 3], false)?;
    let dt = gap_n3.dtype();
    let mut parts = Vec::with_capacity(21);
    parts.extend([
        gap_n3,
        spatial_max_safe(n3, dt)?,
        match_dtype(&s3.mean([2, 3], false)?, dt)?,
        spatial_max_safe(s3, dt)?,
        match_dtype(&delta_n3.abs()?.mean([2, 3], false)?, dt)?,
        match_dtype(&n5.mean([2, 3], false)?, dt)?,
        spatial_max_safe(n5, dt)?,
    ]);
    if let Some(mem) = memory {
        parts.push(match_dtype(&mem.mean([2, 3], false)?, dt)?);
        parts.push(spatial_max_safe(mem, dt)?);
    }
    if mode == OmniRlFeatureMode::GeoSpatial {
        parts.extend(geospatial_extension_parts(s3, dt, Some((delta_n3, n5)))?);
    }
    OmniRlFeatures::new(Tensor::cat(&parts, 1)?)
}

pub(crate) fn geospatial_static_externals(
    h3: usize,
    w3: usize,
    nc: usize,
    device: Device,
    mode: OmniRlFeatureMode,
) -> Result<Vec<Tensor>> {
    let mut out = vec![
        cached_coord_grid_1d(w3, [1, 1, 1, w3], device)?,
        cached_coord_grid_1d(h3, [1, 1, h3, 1], device)?,
    ];
    let k = nc.min(MAX_GEOSPATIAL_PAIRWISE_CLASSES);
    if k >= 2 {
        let (ti, tj) = cached_pairwise_indices(k, device, mode == OmniRlFeatureMode::ObjectRelations)?;
        out.extend([ti, tj]);
    }
    Ok(out)
}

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

/// Extract compact `[B, feature_dim]` RL state features from [`OmniPerceptionContext`] (`LegacyPool`).
pub fn extract_rl_features_from_ctx(
    ctx: &OmniPerceptionContext,
    memory: Option<&Tensor>,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_ctx_mode(ctx, memory, OmniRlFeatureMode::LegacyPool)
}

/// A large object can be present only at a coarse level. Project its scores onto
/// the finer grid. Halving the amplitude compensates for four copies per cell in
/// squared-mass pooling. Trust that fallback less as finer evidence grows.
fn relation_map(s3: &Tensor, s4: &Tensor, s5: &Tensor) -> Result<Tensor> {
    fn merge(fine: &Tensor, coarse: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = fine.dims4()?;
        ensure_omni!(
            coarse.dims4()? == (b, c, h.div_ceil(2), w.div_ceil(2)),
            "object relation maps have incompatible shapes {:?} and {:?}",
            fine.dims(),
            coarse.dims()
        );
        let peak = spatial_max_safe(fine, DType::F32)?.reshape([b, c, 1, 1])?;
        let weight = peak.add_scalar(0.01)?.recip()?.mul_scalar(0.005)?;
        let scores = coarse.mul(&match_dtype(&weight, coarse.dtype())?)?;
        Ok(fine.maximum(&upsample_to(&scores, [h, w])?)?)
    }
    merge(s3, &merge(s4, s5)?)
}

/// Policies use the raw one-to-many head, even when detection uses a fused neck or O2O.
pub(crate) fn policy_class_map(
    omni: &FoloOmniModel,
    neck: &OmniNeckFeatures,
    reusable: Option<&[Tensor; 3]>,
    mode: OmniRlFeatureMode,
) -> Result<Tensor> {
    if mode != OmniRlFeatureMode::ObjectRelations {
        return match reusable {
            Some(maps) => Ok(maps[0].sigmoid()?),
            None => Ok(omni.detect_head.forward_p3_cls_map(&neck.n3)?.sigmoid()?),
        };
    }
    let computed;
    let [p3, p4, p5] = match reusable {
        Some(maps) => maps,
        None => {
            computed = omni.detect_head.forward_cls_maps_only(neck)?;
            &computed
        }
    };
    relation_map(&p3.sigmoid()?, &p4.sigmoid()?, &p5.sigmoid()?)
}

fn dims4_labeled(t: &Tensor, name: &str, caller: &str) -> Result<(usize, usize, usize, usize)> {
    t.dims4().map_err(|_| OmniError::Invalid(format!("{caller}: {name} must be 4-D, got {:?}", t.dims())))
}

/// Extract compact `[B, feature_dim]` RL state features from [`OmniPerceptionContext`] under `mode`.
pub fn extract_rl_features_from_ctx_mode(
    ctx: &OmniPerceptionContext,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    const C: &str = "extract_rl_features_from_ctx";
    let (b, cn3, h3, w3) = dims4_labeled(&ctx.n3, "n3", C)?;
    let (bs3, nc, hs3, ws3) = dims4_labeled(&ctx.s3, "s3", C)?;
    let (bd3, cd3, hd3, wd3) = dims4_labeled(&ctx.delta_n3, "delta_n3", C)?;
    let (bn5, cn5, h5, w5) = dims4_labeled(&ctx.n5, "n5", C)?;
    ensure_omni!(
        b > 0
            && cn3 > 0
            && h3 > 0
            && w3 > 0
            && bs3 == b
            && nc > 0
            && (hs3, ws3) == (h3, w3)
            && (bd3, cd3, hd3, wd3) == (b, cn3, h3, w3)
            && bn5 == b
            && cn5 > 0
            && h5 > 0
            && w5 > 0,
        "{C}: mismatched shapes (n3={:?}, s3={:?}, delta_n3={:?}, n5={:?})",
        ctx.n3.dims(),
        ctx.s3.dims(),
        ctx.delta_n3.dims(),
        ctx.n5.dims()
    );
    if let Some(mem) = memory {
        let (bm, cm, hm, wm) = dims4_labeled(mem, "memory", C)?;
        ensure_omni!(
            bm == b && cm > 0 && hm > 0 && wm > 0,
            "{C}: memory shape {:?} incompatible with batch {b}",
            mem.dims()
        );
    }
    let s3 = if mode == OmniRlFeatureMode::ObjectRelations {
        relation_map(&ctx.s3, &ctx.s4, &ctx.s5)?
    } else {
        ctx.s3.clone()
    };
    pool_rl_features(&ctx.n3, &s3, &ctx.delta_n3, &ctx.n5, memory, mode)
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
            let (bm, cm, _, _) = dims4_labeled(mem, "memory", caller)?;
            ensure_omni!(
                bm == expected_b && cm == want_ch,
                "{caller}: memory shape {:?} incompatible with batch {expected_b} and memory_channels {want_ch}",
                mem.dims()
            );
            Ok(())
        }
        _ => bail_omni!(
            "{caller}: memory presence ({}) != model memory_channels ({want_ch})",
            memory.is_some()
        ),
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
    let (p, tag) = (prev_n3.as_ref()?, prev_n3_tag?);
    if tag.context_id != context.id()
        || tag.context_version != context.storage_version()
        || tag.weights_sig != perception_weights_sig(omni)
    {
        return None;
    }
    let ds = omni.config().effective_downsample();
    let exp_dims = if omni.config().pixel_perception {
        [b, omni.config().scale.spec().neck[0], (h * ds) / 8, (w * ds) / 8]
    } else {
        [b, omni.config().scale.spec().neck[0], h / 8, w / 8]
    };
    (p.device() == context.device() && p.dims() == exp_dims).then_some(p)
}

fn extract_from_context_and_mem(
    omni: &FoloOmniModel,
    context: &Tensor,
    prev_n3: Option<&Tensor>,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    ensure_omni!(
        !omni.config().pixel_perception,
        "folo_omni::rl: extracting RL features directly from latent rollout context is unsupported when pixel_perception=true; pass a precomputed OmniPerceptionContext via extract_rl_features_from_ctx_mode"
    );
    let ctx = omni.extract_perception_context_with_prev_n3(context, prev_n3)?;
    extract_rl_features_from_ctx_mode(&ctx, memory, mode)
}

/// Extract `[1, feature_dim]` legacy (`LegacyPool`) RL state features from [`OmniRolloutState`].
pub fn extract_rl_features_from_state(
    omni: &FoloOmniModel,
    state: &OmniRolloutState,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_state_mode(omni, state, OmniRlFeatureMode::LegacyPool)
}

/// Extract `[1, feature_dim]` RL state features from [`OmniRolloutState`] under `mode`.
pub fn extract_rl_features_from_state_mode(
    omni: &FoloOmniModel,
    state: &OmniRolloutState,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    let (b, _, _, _) = dims4_labeled(&state.context, "context", "extract_rl_features_from_state")?;
    validate_memory_for_model(omni, state.memory.as_ref(), b, "extract_rl_features_from_state")?;
    let valid_prev_n3 = reusable_prev_n3(omni, &state.context, &state.prev_n3, state.prev_n3_tag);
    extract_from_context_and_mem(omni, &state.context, valid_prev_n3, state.memory.as_ref(), mode)
}

/// Extract `[active_branches, feature_dim]` legacy (`LegacyPool`) RL state features from [`BatchedOmniState`].
pub fn extract_rl_features_from_batched_state(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    active_branches: Option<usize>,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_batched_state_mode(omni, state, active_branches, OmniRlFeatureMode::LegacyPool)
}

/// Extract `[active_branches, feature_dim]` RL state features from [`BatchedOmniState`] under `mode`.
pub fn extract_rl_features_from_batched_state_mode(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    active_branches: Option<usize>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    const CALLER: &str = "extract_rl_features_from_batched_state";
    let (b, _, _, _) = dims4_labeled(&state.context, "context", CALLER)?;
    validate_memory_for_model(omni, state.memory.as_ref(), b, CALLER)?;
    let active = active_branches.unwrap_or(b);
    ensure_omni!(active > 0 && active <= b, "{CALLER}: active_branches ({active}) out of range 1..={b}");
    let slice =
        |t: &Tensor| -> Result<Tensor> { Ok(if active == b { t.clone() } else { t.narrow(0, 0, active)? }) };
    let ctx_in = slice(&state.context)?;
    let mem_in = state.memory.as_ref().map(slice).transpose()?;
    let prev_n3_in =
        reusable_prev_n3(omni, &state.context, &state.prev_n3, state.prev_n3_tag).map(slice).transpose()?;
    extract_from_context_and_mem(omni, &ctx_in, prev_n3_in.as_ref(), mem_in.as_ref(), mode)
}

pub(crate) fn extract_rl_features_for_batched_slots(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    slots: &[usize],
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    const CALLER: &str = "extract_rl_features_for_batched_slots";
    ensure_omni!(!slots.is_empty(), "{CALLER}: slots cannot be empty");
    if slots.iter().enumerate().all(|(i, &s)| s == i) {
        return extract_rl_features_from_batched_state_mode(omni, state, Some(slots.len()), mode);
    }
    let (b, _, _, _) = dims4_labeled(&state.context, "context", CALLER)?;
    validate_memory_for_model(omni, state.memory.as_ref(), b, CALLER)?;
    let ids: Vec<u32> = slots
        .iter()
        .map(|&s| {
            ensure_omni!(s < b, "{CALLER}: slot {s} out of range 0..{b}");
            Ok(s as u32)
        })
        .collect::<Result<_>>()?;
    let dev = state.context.device();
    let idx = Tensor::from_vec(ids, [slots.len()])?;
    let idx = if dev.is_cpu() { idx } else { idx.to_device(dev)? };
    let ctx_in = state.context.index_select(0, &idx)?;
    let mem_in = state.memory.as_ref().map(|m| m.index_select(0, &idx)).transpose()?;
    let prev_n3_in = reusable_prev_n3(omni, &state.context, &state.prev_n3, state.prev_n3_tag)
        .map(|p| p.index_select(0, &idx))
        .transpose()?;
    extract_from_context_and_mem(omni, &ctx_in, prev_n3_in.as_ref(), mem_in.as_ref(), mode)
}

pub(crate) fn extract_rl_features_from_states(
    omni: &FoloOmniModel,
    states: &[&OmniRolloutState],
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    const CALLER: &str = "extract_rl_features_from_states";
    ensure_omni!(!states.is_empty(), "{CALLER}: states cannot be empty");
    if states.len() == 1 {
        return extract_rl_features_from_state_mode(omni, states[0], mode);
    }
    let (mut ctxs, mut mems, mut prevs) = (
        Vec::with_capacity(states.len()),
        Vec::with_capacity(states.len()),
        Vec::with_capacity(states.len()),
    );
    let mut all_prev_valid = omni.config().context_len >= 2;
    for st in states {
        let (b, _, _, _) = dims4_labeled(&st.context, "context", CALLER)?;
        validate_memory_for_model(omni, st.memory.as_ref(), b, CALLER)?;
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
    let mem_batch = (!mems.is_empty()).then(|| Tensor::cat(&mems, 0)).transpose()?;
    let prev_batch = all_prev_valid.then(|| Tensor::cat(&prevs, 0)).transpose()?;
    extract_from_context_and_mem(omni, &ctx_batch, prev_batch.as_ref(), mem_batch.as_ref(), mode)
}

/// Fast zero-re-encode legacy (`LegacyPool`) RL state feature extraction directly from [`FuturePyramid`].
pub fn extract_rl_features_from_future(
    omni: &FoloOmniModel,
    future: &FuturePyramid,
    prev_n3: Option<&Tensor>,
    memory: Option<&Tensor>,
) -> Result<OmniRlFeatures> {
    extract_rl_features_from_future_mode(omni, future, prev_n3, memory, OmniRlFeatureMode::LegacyPool)
}

/// Fast zero-re-encode RL state feature extraction directly from [`FuturePyramid`] under `mode`.
pub fn extract_rl_features_from_future_mode(
    omni: &FoloOmniModel,
    future: &FuturePyramid,
    prev_n3: Option<&Tensor>,
    memory: Option<&Tensor>,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    const CALLER: &str = "extract_rl_features_from_future";
    let spec = omni.config().scale.spec();
    let f3 = match_dtype(&future.f3, omni.weight_dtype())?;
    let f5 = match_dtype(&future.f5, omni.weight_dtype())?;
    let (b, cn3, h3, w3) = dims4_labeled(&f3, "f3", CALLER)?;
    let (b5, c5, h5, w5) = dims4_labeled(&f5, "f5", CALLER)?;
    ensure_omni!(
        b > 0 && h3 > 0 && w3 > 0 && cn3 == spec.neck[0],
        "{CALLER}: f3 shape {:?} incompatible with model neck[0] ({})",
        f3.dims(),
        spec.neck[0]
    );
    ensure_omni!(
        b5 == b && h5 > 0 && w5 > 0 && c5 == spec.neck[2],
        "{CALLER}: f5 shape {:?} incompatible with batch {b} and neck[2] ({})",
        f5.dims(),
        spec.neck[2]
    );
    validate_memory_for_model(omni, memory, b, CALLER)?;

    let s3 = if mode == OmniRlFeatureMode::ObjectRelations {
        let neck = OmniNeckFeatures {
            n2: None,
            n3: f3.clone(),
            n4: match_dtype(&future.f4, omni.weight_dtype())?,
            n5: f5.clone(),
        };
        policy_class_map(omni, &neck, None, mode)?
    } else {
        omni.detect_head.forward_p3_cls_map(&f3)?.sigmoid()?
    };
    let delta_n3 = if omni.config().context_len >= 2
        && let Some(p) = prev_n3
    {
        let p_cast = match_dtype(p, f3.dtype())?;
        ensure_omni!(
            p_cast.dims() == [b, cn3, h3, w3],
            "{CALLER}: prev_n3 shape {:?} != f3 shape [{b}, {cn3}, {h3}, {w3}]",
            p_cast.dims()
        );
        f3.sub(&p_cast)?
    } else {
        Tensor::zeros_with([b, cn3, h3, w3], f3.dtype(), f3.device())?
    };
    pool_rl_features(&f3, &s3, &delta_n3, &f5, memory, mode)
}
