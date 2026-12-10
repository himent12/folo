//! Pre-encoded episode storage ([`OmniRlEpisode`]), dataset encoding, reset-safe context/action
//! packing, and cached real-state RL feature extraction for [`super::OmniRlTrainer`].
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`).

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, DoneFlag, ResizeMode, WorldDataset, resize_frame};
use folo_vision::nms::NmsConfig;
use folo_world::{SpatialCodec, WorldActionConfig, compute_lambda_returns};

use crate::engine::OmniModel;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;
use crate::planner::ObjectAwareBranchScorer;

use super::config::OmniRlFeatureMode;
use super::features::extract_rl_features_from_ctx_mode;
use super::model::OmniActorCritic;

/// One pre-encoded episode in model operating space (`[-1, 1]` pixels or VAE latents) with actions,
/// optional rewards, termination flags, and optional pre-extracted RL state features.
#[derive(Debug, Clone)]
pub struct OmniRlEpisode {
    /// Number of frames `N >= 2` in this episode.
    pub num_frames: usize,
    /// Per-frame shape `[C_z, H_op, W_op]`.
    pub frame_shape: [usize; 3],
    /// Contiguous `[N, C_z, H_op, W_op]` `f32` frames in model operating space.
    pub frames: Vec<f32>,
    /// Discrete actions (`N - 1` entries), empty when continuous.
    pub actions_discrete: Vec<u32>,
    /// Continuous actions (`(N - 1) * dim` entries), empty when discrete.
    pub actions_continuous: Vec<f32>,
    /// Optional per-transition scalar rewards (`N - 1` entries).
    pub rewards: Option<Vec<f32>>,
    /// Per-transition termination flags (`N - 1` entries).
    pub dones: Vec<DoneFlag>,
}

impl OmniRlEpisode {
    /// Validate shapes, action alignment, and finiteness against `action_cfg`.
    pub fn validate(&self, action_cfg: &WorldActionConfig) -> Result<()> {
        if self.num_frames < 2 {
            return Err(OmniError::Invalid(format!(
                "OmniRlEpisode: num_frames must be >= 2, got {}",
                self.num_frames
            )));
        }
        let [c, h, w] = self.frame_shape;
        if c == 0 || h == 0 || w == 0 {
            return Err(OmniError::Invalid(format!(
                "OmniRlEpisode: frame_shape {:?} must be non-zero",
                self.frame_shape
            )));
        }
        let expected_elems = self
            .num_frames
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| OmniError::Invalid("OmniRlEpisode: frame buffer size overflow".into()))?;
        if self.frames.len() != expected_elems {
            return Err(OmniError::Invalid(format!(
                "OmniRlEpisode: frames len {} != expected {expected_elems}",
                self.frames.len()
            )));
        }
        let t_len = self.num_frames - 1;
        if self.dones.len() != t_len {
            return Err(OmniError::Invalid(format!(
                "OmniRlEpisode: dones len ({}) != num_frames - 1 ({t_len})",
                self.dones.len()
            )));
        }
        match action_cfg {
            WorldActionConfig::Discrete { num_actions } => {
                if self.actions_discrete.len() != t_len {
                    return Err(OmniError::Invalid(format!(
                        "OmniRlEpisode: actions_discrete len ({}) != {t_len}",
                        self.actions_discrete.len()
                    )));
                }
                for (i, &a) in self.actions_discrete.iter().enumerate() {
                    if (a as usize) >= *num_actions {
                        return Err(OmniError::Invalid(format!(
                            "OmniRlEpisode: actions_discrete[{i}] = {a} >= num_actions ({num_actions})"
                        )));
                    }
                }
            }
            WorldActionConfig::Continuous { dim } => {
                if self.actions_continuous.len() != t_len * dim {
                    return Err(OmniError::Invalid(format!(
                        "OmniRlEpisode: actions_continuous len ({}) != {t_len} * {dim}",
                        self.actions_continuous.len()
                    )));
                }
                for (i, &v) in self.actions_continuous.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(OmniError::Invalid(format!(
                            "OmniRlEpisode: actions_continuous[{i}] is non-finite ({v})"
                        )));
                    }
                }
            }
        }
        if let Some(ref rews) = self.rewards {
            if rews.len() != t_len {
                return Err(OmniError::Invalid(format!(
                    "OmniRlEpisode: rewards len ({}) != {t_len}",
                    rews.len()
                )));
            }
            for (i, &r) in rews.iter().enumerate() {
                if !r.is_finite() {
                    return Err(OmniError::Invalid(format!(
                        "OmniRlEpisode: rewards[{i}] is non-finite ({r})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validate that every recorded continuous action lies within `action_space` bounds `[low, high]`.
    pub(crate) fn validate_action_bounds(&self, action_space: &ActionSpace) -> Result<()> {
        if let ActionSpace::Continuous { dim, low, high, .. } = action_space {
            let t_len = self.num_frames.saturating_sub(1);
            for t in 0..t_len {
                let base = t * dim;
                for d in 0..*dim {
                    let v = self.actions_continuous[base + d];
                    let lo = low[d];
                    let hi = high[d];
                    if !v.is_finite() || v < lo || v > hi {
                        return Err(OmniError::Invalid(format!(
                            "OmniRlEpisode: transition {t} continuous action dim {d} value {v} is out of bounds [{lo}, {hi}]"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn frame_elems(&self) -> usize {
        self.frame_shape[0] * self.frame_shape[1] * self.frame_shape[2]
    }

    #[inline]
    pub(crate) fn frame_slice(&self, frame_idx: usize) -> &[f32] {
        let elems = self.frame_elems();
        let off = frame_idx * elems;
        &self.frames[off..off + elems]
    }
}

/// Minimum TD-error floor added to replay priorities so zero-error transitions retain nonzero mass.
const PRIORITY_EPS: f32 = 1e-3;

/// EMA blend factor when updating an episode's summary priority from a newly measured root TD error.
const PRIORITY_EMA_ALPHA: f32 = 0.5;

/// Cached real-episode entry holding the encoded [`OmniRlEpisode`], its pre-extracted
/// `[num_frames, feature_dim]` perception feature vectors on CPU, optional per-transition
/// `ObjectAwareBranchScorer`-aligned rewards for offline TD(λ) critic grounding & BC updates,
/// and per-episode / per-transition TD-error priorities for prioritized start-state sampling.
#[derive(Debug, Clone)]
pub(crate) struct CachedRlEpisode {
    pub episode: OmniRlEpisode,
    /// Flat `[num_frames * feature_dim]` `f32` features extracted from the frozen perception encoder.
    pub features: Vec<f32>,
    pub feature_dim: usize,
    /// Feature pooling layout used to pre-extract `features`.
    pub feature_mode: OmniRlFeatureMode,
    /// Per-transition (`num_frames - 1`) offline rewards aligned to the active [`ObjectAwareBranchScorer`].
    pub scored_rewards: Option<Vec<f32>>,
    /// Episode-level priority weight updated from root TD-error magnitudes.
    pub priority: f32,
    /// Per-transition (`num_frames - 1`) priority weights updated from root TD-error magnitudes.
    pub transition_priorities: Vec<f32>,
}

impl CachedRlEpisode {
    pub(crate) fn new(
        episode: OmniRlEpisode,
        features: Vec<f32>,
        feature_dim: usize,
        feature_mode: OmniRlFeatureMode,
        scored_rewards: Option<Vec<f32>>,
        initial_priority: f32,
    ) -> Self {
        let p = initial_priority.max(1.0);
        let t_len = episode.num_frames.saturating_sub(1);
        Self {
            episode,
            features,
            feature_dim,
            feature_mode,
            scored_rewards,
            priority: p,
            transition_priorities: vec![p; t_len],
        }
    }

    #[inline]
    pub(crate) fn feature_slice(&self, frame_idx: usize) -> &[f32] {
        let off = frame_idx * self.feature_dim;
        &self.features[off..off + self.feature_dim]
    }

    /// Update both episode-level EMA priority and transition `t`'s priority from a root TD-error.
    #[inline]
    pub(crate) fn update_priority(&mut self, t: usize, td_error_abs: f32) {
        if !td_error_abs.is_finite() {
            return;
        }
        let target = td_error_abs.abs() + PRIORITY_EPS;
        self.priority = (1.0 - PRIORITY_EMA_ALPHA) * self.priority + PRIORITY_EMA_ALPHA * target;
        if let Some(slot) = self.transition_priorities.get_mut(t) {
            *slot = target;
        }
    }
}

/// Encode every episode of a [`WorldDataset`] into model operating space via `model.codec()`.
pub(crate) fn encode_world_dataset_episodes<M: OmniModel>(
    ds: &dyn WorldDataset,
    model: &M,
    device: Device,
) -> Result<Vec<OmniRlEpisode>> {
    if ds.is_empty() {
        return Err(OmniError::Invalid("OmniRlTrainer: dataset has zero episodes".into()));
    }
    let mcfg = model.omni_model().config();
    let codec = model.codec();
    let image_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
    let [op_w, op_h] = mcfg.operating_size();
    let c_z = codec.latent_channels();
    let frame_elems = c_z * op_h * op_w;
    let rgb_frame_bytes = (image_size[0] as usize) * (image_size[1] as usize) * 3;
    let encode_chunk = 32usize;

    let _ng = no_grad();
    let mut episodes = Vec::with_capacity(ds.len());
    for ep in 0..ds.len() {
        let n = ds.episode_len(ep);
        if n < 2 {
            return Err(OmniError::Invalid(format!(
                "OmniRlTrainer: episode `{}` has length {n} (< 2)",
                ds.episode_id(ep)
            )));
        }
        let orig_size = ds.episode_resolution(ep);
        let trans = ds.get_transitions(ep)?;
        let dones = trans.dones.unwrap_or_else(|| vec![DoneFlag::Running; n - 1]);

        let mut encoded = Vec::with_capacity(n * frame_elems);
        let mut start = 0usize;
        while start < n {
            let end = (start + encode_chunk).min(n);
            let chunk_len = end - start;
            let mut rgb_buf = vec![0.0f32; chunk_len * rgb_frame_bytes];
            for (bi, fi) in (start..end).enumerate() {
                let owned_resized;
                let rgb: &[u8] = if orig_size == image_size
                    && let Some(raw) = ds.get_raw_rgb24(ep, fi)
                    && raw.len() == rgb_frame_bytes
                {
                    raw
                } else {
                    let img = ds.get_frame(ep, fi)?;
                    owned_resized = resize_frame(&img, image_size, ResizeMode::default());
                    &owned_resized.data
                };
                pack_rgb_01(
                    rgb,
                    image_size[0] as usize,
                    image_size[1] as usize,
                    &mut rgb_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes],
                );
            }
            let z_vals = encode_rgb_chunk(
                codec,
                rgb_buf,
                chunk_len,
                image_size[1] as usize,
                image_size[0] as usize,
                device,
            )?;
            encoded.extend_from_slice(&z_vals);
            start = end;
        }
        let episode = OmniRlEpisode {
            num_frames: n,
            frame_shape: [c_z, op_h, op_w],
            frames: encoded,
            actions_discrete: trans.actions_discrete,
            actions_continuous: trans.actions_continuous,
            rewards: trans.rewards,
            dones,
        };
        episode.validate(&mcfg.action)?;
        episodes.push(episode);
    }
    Ok(episodes)
}

/// Encode a single RGB [`Image`] into flat `[C_z, H_op, W_op]` `f32` values in model operating space.
pub(crate) fn encode_single_image(
    img: &Image,
    codec: &dyn SpatialCodec,
    target_size: [u32; 2],
    device: Device,
) -> Result<Vec<f32>> {
    let owned;
    let src = if [img.width, img.height] == target_size {
        img
    } else {
        owned = resize_frame(img, target_size, ResizeMode::default());
        &owned
    };
    let (w, h) = (target_size[0] as usize, target_size[1] as usize);
    let mut rgb_buf = vec![0.0f32; w * h * 3];
    pack_rgb_01(&src.data, w, h, &mut rgb_buf);
    encode_rgb_chunk(codec, rgb_buf, 1, h, w, device)
}

/// Pre-extract compact `[num_frames, feature_dim]` RL state features for one episode using the
/// frozen perception encoder under `feature_mode` (with zero memory when `memory_channels > 0`,
/// matching reset states).
pub(crate) fn extract_episode_features(
    omni: &FoloOmniModel,
    episode: &OmniRlEpisode,
    feature_dim: usize,
    feature_mode: OmniRlFeatureMode,
    device: Device,
) -> Result<Vec<f32>> {
    let _ng = no_grad();
    let cfg = omni.config();
    let [c_z, hz, wz] = episode.frame_shape;
    let l = cfg.context_len;
    let n = episode.num_frames;
    let chunk_bs = 32usize;
    let mut out = Vec::with_capacity(n * feature_dim);

    with_autocast(false, || -> Result<()> {
        let mut start = 0usize;
        while start < n {
            let end = (start + chunk_bs).min(n);
            let coords: Vec<(usize, usize)> = (start..end).map(|t| (0usize, t)).collect();
            let ctx_t = pack_context_tensors(&[episode], &coords, l, device, omni.weight_dtype())?;
            let mem = if cfg.memory_channels > 0 {
                Some(Tensor::zeros_with(
                    [end - start, cfg.memory_channels, hz / 8, wz / 8],
                    omni.weight_dtype(),
                    device,
                )?)
            } else {
                None
            };
            let pctx = omni.extract_perception_context(&ctx_t)?;
            let feats = extract_rl_features_from_ctx_mode(&pctx, mem.as_ref(), feature_mode)?;
            let f_f32 = if feats.as_tensor().dtype() == DType::F32 {
                feats.as_tensor().clone()
            } else {
                feats.as_tensor().to_dtype(DType::F32)?
            };
            let f_cpu = if f_f32.device().is_cpu() { f_f32 } else { f_f32.to_device(Device::Cpu)? };
            out.extend(f_cpu.to_vec::<f32>()?);
            start = end;
        }
        Ok(())
    })?;
    debug_assert_eq!(out.len(), n * feature_dim);
    let _ = c_z;
    Ok(out)
}

/// Score every transition (`0..episode.num_frames - 1`) of a real [`OmniRlEpisode`] through the
/// exact same [`ObjectAwareBranchScorer`] used during imagination rollouts so offline TD(λ) critic
/// grounding matches imagination reward scales and object objectives identically.
///
/// Returns `Ok(None)` if `scorer.uses_neural_reward()` is `true` and `episode.rewards` is `None`.
pub(crate) fn score_episode_rewards(
    omni: &FoloOmniModel,
    episode: &OmniRlEpisode,
    scorer: &ObjectAwareBranchScorer,
    nms: &NmsConfig,
    iou_alpha: f32,
    device: Device,
) -> Result<Option<Vec<f32>>> {
    let t_len = episode.num_frames - 1;
    if scorer.uses_neural_reward() && episode.rewards.is_none() {
        return Ok(None);
    }
    if !scorer.needs_detections() {
        let zeros;
        let raw: &[f32] = match &episode.rewards {
            Some(r) => r.as_slice(),
            None => {
                zeros = vec![0.0f32; t_len];
                &zeros
            }
        };
        let scored_f64 = scorer.score_batch(None, [0, 0], raw)?;
        return Ok(Some(checked_scores_to_f32(&scored_f64)?));
    }

    let _ng = no_grad();
    let mcfg = omni.config();
    let [c_z, hz, wz] = episode.frame_shape;
    let img_hw = [mcfg.image_size[1], mcfg.image_size[0]];
    let frame_elems = episode.frame_elems();
    let chunk_bs = 32usize;
    let zero_buf = vec![0.0f32; chunk_bs];
    let mut scored = Vec::with_capacity(t_len);

    with_autocast(false, || -> Result<()> {
        let mut start = 0usize;
        while start < t_len {
            let end = (start + chunk_bs).min(t_len);
            let chunk_len = end - start;
            // Transition `t` ends in next-state frame `t + 1`.
            let mut buf = Vec::with_capacity(chunk_len * frame_elems);
            for t in start..end {
                buf.extend_from_slice(episode.frame_slice(t + 1));
            }
            let mut x = Tensor::from_vec(buf, [chunk_len, c_z, hz, wz])?;
            if omni.weight_dtype() != DType::F32 {
                x = x.to_dtype(omni.weight_dtype())?;
            }
            if !device.is_cpu() {
                x = x.to_device(device)?;
            }
            let (head, _, _) = omni.forward_vision_inner(&x, None, true)?;
            let dets = head.detections(nms, iou_alpha)?;
            let raw_slice = match &episode.rewards {
                Some(r) => &r[start..end],
                None => &zero_buf[..chunk_len],
            };
            let chunk_f64 = scorer.score_batch(Some(&dets), img_hw, raw_slice)?;
            scored.extend(checked_scores_to_f32(&chunk_f64)?);
            start = end;
        }
        Ok(())
    })?;
    Ok(Some(scored))
}

fn checked_scores_to_f32(vals: &[f64]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(vals.len());
    for (i, &v) in vals.iter().enumerate() {
        let f = v as f32;
        if !f.is_finite() {
            return Err(OmniError::Invalid(format!(
                "score_episode_rewards: scored transition[{i}] ({v}) overflowed f32"
            )));
        }
        out.push(f);
    }
    Ok(out)
}

/// Sample `(ep_idx, t)` transition coordinates uniformly across `episodes`.
pub(crate) fn sample_transition_coords(
    episodes: &[CachedRlEpisode],
    count: usize,
    rng: &mut Rng,
) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let ep_idx = (rng.next_u64() as usize) % episodes.len();
        let t_len = episodes[ep_idx].episode.num_frames - 1;
        let t = (rng.next_u64() as usize) % t_len;
        out.push((ep_idx, t));
    }
    out
}

/// Sample `(ep_idx, t)` transition coordinates with exact global proportional priority
/// `P(e, t) = p_{e,t}^alpha / sum_{e',t'} p_{e',t'}^alpha` regardless of episode length
/// (delegating identically to uniform [`sample_transition_coords`] when `alpha == 0.0`).
///
/// Note: Dyna imagination root sampling intentionally omits importance-sampling (IS) reweighting
/// so rollout compute focuses on high-TD states while on-policy imagination generates unbiased
/// multi-step targets from those roots.
pub(crate) fn sample_prioritized_transition_coords(
    episodes: &[CachedRlEpisode],
    count: usize,
    alpha: f32,
    rng: &mut Rng,
) -> Vec<(usize, usize)> {
    if alpha <= 0.0 {
        return sample_transition_coords(episodes, count, rng);
    }
    let alpha_f64 = f64::from(alpha);
    let mut ep_t_cdfs: Vec<Vec<f64>> = Vec::with_capacity(episodes.len());
    let mut ep_cdf: Vec<f64> = Vec::with_capacity(episodes.len());
    let mut total_global_w = 0.0f64;

    for ep in episodes {
        let t_prios = &ep.transition_priorities;
        let mut t_cdf = Vec::with_capacity(t_prios.len());
        let mut ep_total_w = 0.0f64;
        for &p in t_prios {
            let w = f64::from(p.max(PRIORITY_EPS)).powf(alpha_f64);
            if !w.is_finite() {
                return sample_transition_coords(episodes, count, rng);
            }
            ep_total_w += w;
            t_cdf.push(ep_total_w);
        }
        if !ep_total_w.is_finite() {
            return sample_transition_coords(episodes, count, rng);
        }
        total_global_w += ep_total_w;
        ep_t_cdfs.push(t_cdf);
        ep_cdf.push(total_global_w);
    }
    if !(total_global_w.is_finite() && total_global_w > 0.0) {
        return sample_transition_coords(episodes, count, rng);
    }

    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let u_ep = f64::from(rng.uniform(0.0, 1.0)) * total_global_w;
        let ep_idx = ep_cdf.partition_point(|&c| c <= u_ep).min(episodes.len() - 1);
        let t_cdf = &ep_t_cdfs[ep_idx];
        let ep_total_w = t_cdf.last().copied().unwrap_or(0.0);
        let t = if ep_total_w > 0.0 {
            let u_t = f64::from(rng.uniform(0.0, 1.0)) * ep_total_w;
            t_cdf.partition_point(|&c| c <= u_t).min(t_cdf.len() - 1)
        } else {
            let t_len = episodes[ep_idx].episode.num_frames.saturating_sub(1).max(1);
            (rng.next_u64() as usize) % t_len
        };
        out.push((ep_idx, t));
    }
    out
}

/// Pack cached `[coords.len(), feature_dim]` root state features directly from `episodes` onto
/// `device`, verifying `feature_mode` and `feature_dim` match and eliminating redundant
/// `encoder + neck + cls` perception at imagination step `h == 0`.
pub(crate) fn pack_cached_features_tensor(
    episodes: &[CachedRlEpisode],
    coords: &[(usize, usize)],
    feature_dim: usize,
    feature_mode: OmniRlFeatureMode,
    device: Device,
) -> Result<Tensor> {
    let b = coords.len();
    let mut buf = Vec::with_capacity(b * feature_dim);
    for &(ep_idx, t) in coords {
        let ep = &episodes[ep_idx];
        if ep.feature_mode != feature_mode || ep.feature_dim != feature_dim {
            return Err(OmniError::Invalid(format!(
                "pack_cached_features_tensor: episode {ep_idx} cached features ({:?}, dim={}) != expected ({feature_mode:?}, dim={feature_dim})",
                ep.feature_mode, ep.feature_dim
            )));
        }
        buf.extend_from_slice(ep.feature_slice(t));
    }
    let mut t = Tensor::from_vec(buf, [b, feature_dim])?;
    if !device.is_cpu() {
        t = t.to_device(device)?;
    }
    Ok(t)
}

/// Offline real-dataset TD(λ) critic grounding batch (`feats [B, F]`, `targets [B]`, plus taken
/// `discrete_actions [B, 1]` when `actor_critic.config().use_q_critic == true`).
pub(crate) struct OfflineCriticBatch {
    pub feats: Tensor,
    pub targets: Tensor,
    pub discrete_actions: Option<Tensor>,
}

/// Build an offline real-dataset TD(λ) critic grounding batch using the cached scorer-aligned
/// per-transition rewards and slow-EMA target critic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_offline_critic_batch(
    episodes: &[CachedRlEpisode],
    actor_critic: &OmniActorCritic,
    batch_size: usize,
    gamma: f32,
    lambda: f32,
    dev: Device,
    rng: &mut Rng,
) -> Result<Option<OfflineCriticBatch>> {
    let rewarded_eps: Vec<usize> =
        episodes.iter().enumerate().filter_map(|(i, c)| c.scored_rewards.is_some().then_some(i)).collect();
    if rewarded_eps.is_empty() {
        return Ok(None);
    }
    let fdim = actor_critic.config().feature_dim;
    let fmode = actor_critic.config().feature_mode;
    let use_q = actor_critic.config().use_q_critic;
    // For off-policy discrete Q-critics, use exact 1-step Expected SARSA (`lambda = 0.0`):
    // `r_t + gamma * (1 - d_t) * sum_{a'} pi(a'|s_{t+1}) * Q_target(s_{t+1}, a')` so behavior-policy
    // offline trajectories never bias `Q^pi(s, a)` toward `Q^mu(s, a)`.
    let off_lambda = if use_q { 0.0 } else { lambda };

    let mut chosen_coords = Vec::with_capacity(batch_size);
    let mut unique_eps = Vec::new();
    for _ in 0..batch_size {
        let ep_idx = rewarded_eps[(rng.next_u64() as usize) % rewarded_eps.len()];
        let t_len = episodes[ep_idx].episode.num_frames - 1;
        let t = (rng.next_u64() as usize) % t_len;
        chosen_coords.push((ep_idx, t));
        if !unique_eps.contains(&ep_idx) {
            unique_eps.push(ep_idx);
        }
    }

    let mut ep_returns: Vec<(usize, Vec<f32>)> = Vec::with_capacity(unique_eps.len());
    {
        let _ng = no_grad();
        for &ep_idx in &unique_eps {
            let cached = &episodes[ep_idx];
            if cached.feature_mode != fmode || cached.feature_dim != fdim {
                return Err(OmniError::Invalid(format!(
                    "sample_offline_critic_batch: episode {ep_idx} cached features ({:?}, dim={}) != actor_critic ({fmode:?}, dim={fdim})",
                    cached.feature_mode, cached.feature_dim
                )));
            }
            let n = cached.episode.num_frames;
            let mut f_t = Tensor::from_vec(cached.features.clone(), [n, fdim])?;
            if !dev.is_cpu() {
                f_t = f_t.to_device(dev)?;
            }
            let v = actor_critic.predict_target_value(&f_t)?;
            let v_cpu = if v.device().is_cpu() { v } else { v.to_device(Device::Cpu)? };
            let boot = v_cpu.to_vec::<f32>()?;
            let rews = cached.scored_rewards.as_ref().expect("scored rewarded episode");
            let rets = compute_lambda_returns(rews, &cached.episode.dones, &boot, gamma, off_lambda)?;
            ep_returns.push((ep_idx, rets));
        }
    }

    let mut feat_buf = Vec::with_capacity(batch_size * fdim);
    let mut tgt_buf = Vec::with_capacity(batch_size);
    let mut disc_buf = if use_q { Vec::with_capacity(batch_size) } else { Vec::new() };
    for &(ep_idx, t) in &chosen_coords {
        feat_buf.extend_from_slice(episodes[ep_idx].feature_slice(t));
        let rets = &ep_returns.iter().find(|(id, _)| *id == ep_idx).expect("cached ep returns").1;
        tgt_buf.push(rets[t]);
        if use_q {
            disc_buf.push(episodes[ep_idx].episode.actions_discrete[t]);
        }
    }

    let mut feats_t = Tensor::from_vec(feat_buf, [batch_size, fdim])?;
    let mut tgts_t = Tensor::from_vec(tgt_buf, [batch_size])?;
    let mut acts_t = if use_q { Some(Tensor::from_vec(disc_buf, [batch_size, 1])?) } else { None };
    if !dev.is_cpu() {
        feats_t = feats_t.to_device(dev)?;
        tgts_t = tgts_t.to_device(dev)?;
        if let Some(a) = acts_t {
            acts_t = Some(a.to_device(dev)?);
        }
    }
    Ok(Some(OfflineCriticBatch { feats: feats_t, targets: tgts_t, discrete_actions: acts_t }))
}

/// Build an offline behavior-cloning anchor batch `(feats [B, F], actions)` from `episodes`.
pub(crate) fn sample_offline_bc_batch(
    episodes: &[CachedRlEpisode],
    actor_critic: &OmniActorCritic,
    batch_size: usize,
    dev: Device,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<Action>)> {
    let fdim = actor_critic.config().feature_dim;
    let fmode = actor_critic.config().feature_mode;
    let action_cfg = actor_critic.config().action.clone();
    let coords = sample_transition_coords(episodes, batch_size, rng);
    let mut feat_buf = Vec::with_capacity(batch_size * fdim);
    let mut actions = Vec::with_capacity(batch_size);
    for &(ep_idx, t) in &coords {
        let cached = &episodes[ep_idx];
        if cached.feature_mode != fmode || cached.feature_dim != fdim {
            return Err(OmniError::Invalid(format!(
                "sample_offline_bc_batch: episode {ep_idx} cached features ({:?}, dim={}) != actor_critic ({fmode:?}, dim={fdim})",
                cached.feature_mode, cached.feature_dim
            )));
        }
        feat_buf.extend_from_slice(cached.feature_slice(t));
        let act = match action_cfg {
            WorldActionConfig::Discrete { .. } => Action::Discrete(cached.episode.actions_discrete[t]),
            WorldActionConfig::Continuous { dim } => {
                let off = t * dim;
                Action::Continuous(cached.episode.actions_continuous[off..off + dim].to_vec())
            }
        };
        actions.push(act);
    }
    let mut feats_t = Tensor::from_vec(feat_buf, [batch_size, fdim])?;
    if !dev.is_cpu() {
        feats_t = feats_t.to_device(dev)?;
    }
    Ok((feats_t, actions))
}

/// Pack `[B, C_z * L, H_op, W_op]` context windows for `(ep_idx, t)` coordinates, clamping at
/// interior episode reset boundaries (`DoneFlag != Running`) so history never leaks across resets.
pub(crate) fn pack_context_tensors(
    episodes: &[&OmniRlEpisode],
    coords: &[(usize, usize)],
    context_len: usize,
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let b = coords.len();
    let [c_z, hz, wz] = episodes[coords[0].0].frame_shape;
    let frame_elems = c_z * hz * wz;
    let mut buf = Vec::with_capacity(b * context_len * frame_elems);

    for &(ep_idx, t) in coords {
        let ep = episodes[ep_idx];
        if context_len == 1 {
            buf.extend_from_slice(ep.frame_slice(t));
        } else {
            let ep_start = reset_clamped_start(ep, t, context_len);
            for slot in 0..context_len {
                let back = (context_len - 1) - slot;
                let fi = t.saturating_sub(back).max(ep_start);
                buf.extend_from_slice(ep.frame_slice(fi));
            }
        }
    }
    let mut x = Tensor::from_vec(buf, [b, c_z * context_len, hz, wz])?;
    if dtype != DType::F32 {
        x = x.to_dtype(dtype)?;
    }
    if !device.is_cpu() {
        x = x.to_device(device)?;
    }
    Ok(x)
}

/// Pack right-aligned rolling action history tensors matching `pack_context_tensors` coordinates.
pub(crate) fn pack_action_history_tensors(
    episodes: &[&OmniRlEpisode],
    coords: &[(usize, usize)],
    action_cfg: &WorldActionConfig,
    context_len: usize,
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let b = coords.len();
    match action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let null_id = *num_actions as u32;
            let mut buf = vec![null_id; b * context_len];
            for (bi, &(ep_idx, t)) in coords.iter().enumerate() {
                let ep = episodes[ep_idx];
                let ep_start = reset_clamped_start(ep, t, context_len);
                let avail = t.saturating_sub(ep_start).min(context_len.saturating_sub(1));
                let row_off = bi * context_len;
                for k in 0..avail {
                    let act_idx = t - avail + k;
                    let slot = context_len - avail + k;
                    buf[row_off + slot] = ep.actions_discrete[act_idx];
                }
            }
            let mut t_out = Tensor::from_vec(buf, [b, context_len])?;
            if !device.is_cpu() {
                t_out = t_out.to_device(device)?;
            }
            Ok(t_out)
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim + 1;
            let mut buf = vec![0.0f32; b * context_len * stride];
            for (bi, &(ep_idx, t)) in coords.iter().enumerate() {
                let ep = episodes[ep_idx];
                let ep_start = reset_clamped_start(ep, t, context_len);
                let avail = t.saturating_sub(ep_start).min(context_len.saturating_sub(1));
                for k in 0..avail {
                    let act_idx = t - avail + k;
                    let slot = context_len - avail + k;
                    let dst_off = (bi * context_len + slot) * stride;
                    let src_off = act_idx * dim;
                    buf[dst_off..dst_off + dim]
                        .copy_from_slice(&ep.actions_continuous[src_off..src_off + dim]);
                    buf[dst_off + dim] = 1.0;
                }
            }
            let mut t_out = Tensor::from_vec(buf, [b, context_len, stride])?;
            if dtype != DType::F32 {
                t_out = t_out.to_dtype(dtype)?;
            }
            if !device.is_cpu() {
                t_out = t_out.to_device(device)?;
            }
            Ok(t_out)
        }
    }
}

/// Convert a host [`Action`] sequence into flat action arrays for an [`OmniRlEpisode`].
pub(crate) fn pack_collected_actions(
    actions: &[Action],
    action_cfg: &WorldActionConfig,
) -> Result<(Vec<u32>, Vec<f32>)> {
    match action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut out = Vec::with_capacity(actions.len());
            for (i, a) in actions.iter().enumerate() {
                let Action::Discrete(idx) = *a else {
                    return Err(OmniError::Invalid(format!(
                        "collect_env_episodes: action[{i}] is continuous for discrete model"
                    )));
                };
                if (idx as usize) >= *num_actions {
                    return Err(OmniError::Invalid(format!(
                        "collect_env_episodes: action[{i}] = {idx} >= num_actions ({num_actions})"
                    )));
                }
                out.push(idx);
            }
            Ok((out, Vec::new()))
        }
        WorldActionConfig::Continuous { dim } => {
            let mut out = Vec::with_capacity(actions.len() * dim);
            for (i, a) in actions.iter().enumerate() {
                let Action::Continuous(vals) = a else {
                    return Err(OmniError::Invalid(format!(
                        "collect_env_episodes: action[{i}] is discrete for continuous model"
                    )));
                };
                if vals.len() != *dim {
                    return Err(OmniError::Invalid(format!(
                        "collect_env_episodes: action[{i}] dim {} != {dim}",
                        vals.len()
                    )));
                }
                out.extend_from_slice(vals);
            }
            Ok((Vec::new(), out))
        }
    }
}

fn reset_clamped_start(ep: &OmniRlEpisode, t: usize, context_len: usize) -> usize {
    let window_start = t.saturating_sub(context_len.saturating_sub(1));
    let scan_end = if t + 1 == ep.num_frames { t.saturating_sub(1) } else { t };
    let mut ep_start = window_start;
    for k in (window_start..scan_end).rev() {
        if ep.dones[k] != DoneFlag::Running {
            ep_start = k + 1;
            break;
        }
    }
    ep_start
}

fn encode_rgb_chunk(
    codec: &dyn SpatialCodec,
    rgb_buf: Vec<f32>,
    chunk_len: usize,
    h: usize,
    w: usize,
    device: Device,
) -> Result<Vec<f32>> {
    let cpu_rgb = Tensor::from_vec(rgb_buf, [chunk_len, 3, h, w])?;
    let inp =
        if codec.is_pixel_identity() || device.is_cpu() { cpu_rgb } else { cpu_rgb.to_device(device)? };
    let z = with_autocast(false, || codec.encode(&inp))?;
    let z_f32 = if z.dtype() == DType::F32 { z } else { z.to_dtype(DType::F32)? };
    let z_cpu = if z_f32.device().is_cpu() { z_f32 } else { z_f32.to_device(Device::Cpu)? };
    Ok(z_cpu.to_vec::<f32>()?)
}

#[inline]
fn pack_rgb_01(rgb: &[u8], w: usize, h: usize, dst: &mut [f32]) {
    let plane = w * h;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let inv = 1.0f32 / 255.0;
    for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = f32::from(px[0]) * inv;
        g[idx] = f32::from(px[1]) * inv;
        b[idx] = f32::from(px[2]) * inv;
    }
}

#[cfg(test)]
mod tests;
