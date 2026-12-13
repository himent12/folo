//! Pre-encoded episode storage ([`OmniRlEpisode`]), dataset encoding, reset-safe context/action
//! packing, and cached real-state RL feature extraction for [`super::OmniRlTrainer`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Shape, Tensor, no_grad, with_autocast};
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

const PRIORITY_EPS: f32 = 1e-3;
const PRIORITY_EMA_ALPHA: f32 = 0.5;

#[inline]
fn move_to(t: Tensor, dev: Device) -> Result<Tensor> {
    Ok(if t.device() == dev { t } else { t.to_device(dev)? })
}

fn upload_f32(buf: Vec<f32>, shape: impl Into<Shape>, dtype: DType, dev: Device) -> Result<Tensor> {
    let mut t = Tensor::from_vec(buf, shape)?;
    if dtype != DType::F32 {
        t = t.to_dtype(dtype)?;
    }
    move_to(t, dev)
}

fn download_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    let f32_t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32)? };
    Ok(move_to(f32_t, Device::Cpu)?.to_vec::<f32>()?)
}

/// One pre-encoded episode in model operating space (`[-1, 1]` pixels or VAE latents).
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
                if let Some((i, &a)) =
                    self.actions_discrete.iter().enumerate().find(|&(_, &a)| (a as usize) >= *num_actions)
                {
                    return Err(OmniError::Invalid(format!(
                        "OmniRlEpisode: actions_discrete[{i}] = {a} >= num_actions ({num_actions})"
                    )));
                }
            }
            WorldActionConfig::Continuous { dim } => {
                if self.actions_continuous.len() != t_len * dim {
                    return Err(OmniError::Invalid(format!(
                        "OmniRlEpisode: actions_continuous len ({}) != {t_len} * {dim}",
                        self.actions_continuous.len()
                    )));
                }
                if let Some((i, &v)) =
                    self.actions_continuous.iter().enumerate().find(|&(_, &v)| !v.is_finite())
                {
                    return Err(OmniError::Invalid(format!(
                        "OmniRlEpisode: actions_continuous[{i}] is non-finite ({v})"
                    )));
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
            if let Some((i, &r)) = rews.iter().enumerate().find(|&(_, &r)| !r.is_finite()) {
                return Err(OmniError::Invalid(format!("OmniRlEpisode: rewards[{i}] is non-finite ({r})")));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_action_bounds(&self, action_space: &ActionSpace) -> Result<()> {
        if let ActionSpace::Continuous { dim, low, high, .. } = action_space {
            for t in 0..self.num_frames.saturating_sub(1) {
                for d in 0..*dim {
                    let v = self.actions_continuous[t * dim + d];
                    if !v.is_finite() || v < low[d] || v > high[d] {
                        return Err(OmniError::Invalid(format!(
                            "OmniRlEpisode: transition {t} continuous action dim {d} value {v} is out of bounds [{}, {}]",
                            low[d], high[d]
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
        &self.frames[frame_idx * elems..(frame_idx + 1) * elems]
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CachedRlEpisode {
    pub episode: OmniRlEpisode,
    pub features: Vec<f32>,
    pub feature_dim: usize,
    pub feature_mode: OmniRlFeatureMode,
    pub scored_rewards: Option<Vec<f32>>,
    pub priority: f32,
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

    fn check_features_match(
        &self,
        ep_idx: usize,
        mode: OmniRlFeatureMode,
        dim: usize,
        caller: &str,
    ) -> Result<()> {
        if self.feature_mode != mode || self.feature_dim != dim {
            return Err(OmniError::Invalid(format!(
                "{caller}: episode {ep_idx} cached features ({:?}, dim={}) != expected ({mode:?}, dim={dim})",
                self.feature_mode, self.feature_dim
            )));
        }
        Ok(())
    }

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
    let rgb_frame_bytes = (image_size[0] as usize) * (image_size[1] as usize) * 3;
    let _ng = no_grad();

    (0..ds.len())
        .map(|ep| {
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
            let mut encoded = Vec::with_capacity(n * c_z * op_h * op_w);
            for start in (0..n).step_by(32) {
                let end = (start + 32).min(n);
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
                        owned_resized =
                            resize_frame(&ds.get_frame(ep, fi)?, image_size, ResizeMode::default());
                        &owned_resized.data
                    };
                    pack_rgb_01(
                        rgb,
                        image_size[0] as usize,
                        image_size[1] as usize,
                        &mut rgb_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes],
                    );
                }
                encoded.extend_from_slice(&encode_rgb_chunk(
                    codec,
                    rgb_buf,
                    chunk_len,
                    image_size[1] as usize,
                    image_size[0] as usize,
                    device,
                )?);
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
            Ok(episode)
        })
        .collect()
}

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

pub(crate) fn extract_episode_features(
    omni: &FoloOmniModel,
    episode: &OmniRlEpisode,
    feature_dim: usize,
    feature_mode: OmniRlFeatureMode,
    device: Device,
) -> Result<Vec<f32>> {
    let _ng = no_grad();
    let cfg = omni.config();
    let [_, hz, wz] = episode.frame_shape;
    let n = episode.num_frames;
    let mut out = Vec::with_capacity(n * feature_dim);

    with_autocast(false, || -> Result<()> {
        for start in (0..n).step_by(32) {
            let end = (start + 32).min(n);
            let coords: Vec<(usize, usize)> = (start..end).map(|t| (0usize, t)).collect();
            let ctx_t =
                pack_context_tensors(&[episode], &coords, cfg.context_len, device, omni.weight_dtype())?;
            let mem = (cfg.memory_channels > 0)
                .then(|| {
                    Tensor::zeros_with(
                        [end - start, cfg.memory_channels, hz / 8, wz / 8],
                        omni.weight_dtype(),
                        device,
                    )
                })
                .transpose()?;
            let pctx = omni.extract_perception_context(&ctx_t)?;
            let feats = extract_rl_features_from_ctx_mode(&pctx, mem.as_ref(), feature_mode)?;
            out.extend(download_f32_vec(feats.as_tensor())?);
        }
        Ok(())
    })?;
    debug_assert_eq!(out.len(), n * feature_dim);
    Ok(out)
}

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
        return Ok(Some(checked_scores_to_f32(&scorer.score_batch(None, [0, 0], raw)?)?));
    }

    let _ng = no_grad();
    let mcfg = omni.config();
    let [c_z, hz, wz] = episode.frame_shape;
    let img_hw = [mcfg.image_size[1], mcfg.image_size[0]];
    let zero_buf = [0.0f32; 32];
    let mut scored = Vec::with_capacity(t_len);

    with_autocast(false, || -> Result<()> {
        for start in (0..t_len).step_by(32) {
            let end = (start + 32).min(t_len);
            let chunk_len = end - start;
            let mut buf = Vec::with_capacity(chunk_len * episode.frame_elems());
            for t in start..end {
                buf.extend_from_slice(episode.frame_slice(t + 1));
            }
            let x = upload_f32(buf, [chunk_len, c_z, hz, wz], omni.weight_dtype(), device)?;
            let (head, _, _) = omni.forward_vision_inner(&x, None, true)?;
            let dets = head.detections(nms, iou_alpha)?;
            let raw_slice = episode.rewards.as_ref().map_or(&zero_buf[..chunk_len], |r| &r[start..end]);
            scored.extend(checked_scores_to_f32(&scorer.score_batch(Some(&dets), img_hw, raw_slice)?)?);
        }
        Ok(())
    })?;
    Ok(Some(scored))
}

fn checked_scores_to_f32(vals: &[f64]) -> Result<Vec<f32>> {
    vals.iter()
        .enumerate()
        .map(|(i, &v)| {
            let f = v as f32;
            if !f.is_finite() {
                Err(OmniError::Invalid(format!(
                    "score_episode_rewards: scored transition[{i}] ({v}) overflowed f32"
                )))
            } else {
                Ok(f)
            }
        })
        .collect()
}

pub(crate) fn sample_transition_coords(
    episodes: &[CachedRlEpisode],
    count: usize,
    rng: &mut Rng,
) -> Vec<(usize, usize)> {
    (0..count)
        .map(|_| {
            let ep_idx = (rng.next_u64() as usize) % episodes.len();
            let t = (rng.next_u64() as usize) % (episodes[ep_idx].episode.num_frames - 1);
            (ep_idx, t)
        })
        .collect()
}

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
    let mut ep_t_cdfs = Vec::with_capacity(episodes.len());
    let mut ep_cdf = Vec::with_capacity(episodes.len());
    let mut total_global_w = 0.0f64;

    for ep in episodes {
        let mut t_cdf = Vec::with_capacity(ep.transition_priorities.len());
        let mut ep_total_w = 0.0f64;
        for &p in &ep.transition_priorities {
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

    (0..count)
        .map(|_| {
            let u_ep = f64::from(rng.uniform(0.0, 1.0)) * total_global_w;
            let ep_idx = ep_cdf.partition_point(|&c| c <= u_ep).min(episodes.len() - 1);
            let t_cdf = &ep_t_cdfs[ep_idx];
            let ep_total_w = t_cdf.last().copied().unwrap_or(0.0);
            let t = if ep_total_w > 0.0 {
                let u_t = f64::from(rng.uniform(0.0, 1.0)) * ep_total_w;
                t_cdf.partition_point(|&c| c <= u_t).min(t_cdf.len() - 1)
            } else {
                (rng.next_u64() as usize) % episodes[ep_idx].episode.num_frames.saturating_sub(1).max(1)
            };
            (ep_idx, t)
        })
        .collect()
}

pub(crate) fn pack_cached_features_tensor(
    episodes: &[CachedRlEpisode],
    coords: &[(usize, usize)],
    feature_dim: usize,
    feature_mode: OmniRlFeatureMode,
    device: Device,
) -> Result<Tensor> {
    let mut buf = Vec::with_capacity(coords.len() * feature_dim);
    for &(ep_idx, t) in coords {
        let ep = &episodes[ep_idx];
        ep.check_features_match(ep_idx, feature_mode, feature_dim, "pack_cached_features_tensor")?;
        buf.extend_from_slice(ep.feature_slice(t));
    }
    upload_f32(buf, [coords.len(), feature_dim], DType::F32, device)
}

pub(crate) struct OfflineCriticBatch {
    pub feats: Tensor,
    pub targets: Tensor,
    pub discrete_actions: Option<Tensor>,
}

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
    let (fdim, fmode, use_q) = (
        actor_critic.config().feature_dim,
        actor_critic.config().feature_mode,
        actor_critic.config().use_q_critic,
    );
    let off_lambda = if use_q { 0.0 } else { lambda };

    let mut chosen_coords = Vec::with_capacity(batch_size);
    let mut unique_eps = Vec::new();
    for _ in 0..batch_size {
        let ep_idx = rewarded_eps[(rng.next_u64() as usize) % rewarded_eps.len()];
        let t = (rng.next_u64() as usize) % (episodes[ep_idx].episode.num_frames - 1);
        chosen_coords.push((ep_idx, t));
        if !unique_eps.contains(&ep_idx) {
            unique_eps.push(ep_idx);
        }
    }

    let ep_returns: Vec<(usize, Vec<f32>)> = {
        let _ng = no_grad();
        unique_eps
            .iter()
            .map(|&ep_idx| {
                let cached = &episodes[ep_idx];
                cached.check_features_match(ep_idx, fmode, fdim, "sample_offline_critic_batch")?;
                let f_t =
                    upload_f32(cached.features.clone(), [cached.episode.num_frames, fdim], DType::F32, dev)?;
                let boot = download_f32_vec(&actor_critic.predict_target_value(&f_t)?)?;
                let rews = cached.scored_rewards.as_ref().expect("scored rewarded episode");
                Ok((ep_idx, compute_lambda_returns(rews, &cached.episode.dones, &boot, gamma, off_lambda)?))
            })
            .collect::<Result<_>>()?
    };

    let mut feat_buf = Vec::with_capacity(batch_size * fdim);
    let mut tgt_buf = Vec::with_capacity(batch_size);
    let mut disc_buf = if use_q { Vec::with_capacity(batch_size) } else { Vec::new() };
    for &(ep_idx, t) in &chosen_coords {
        feat_buf.extend_from_slice(episodes[ep_idx].feature_slice(t));
        tgt_buf.push(ep_returns.iter().find(|(id, _)| *id == ep_idx).expect("cached ep returns").1[t]);
        if use_q {
            disc_buf.push(episodes[ep_idx].episode.actions_discrete[t]);
        }
    }
    let discrete_actions =
        use_q.then(|| move_to(Tensor::from_vec(disc_buf, [batch_size, 1])?, dev)).transpose()?;
    Ok(Some(OfflineCriticBatch {
        feats: upload_f32(feat_buf, [batch_size, fdim], DType::F32, dev)?,
        targets: upload_f32(tgt_buf, [batch_size], DType::F32, dev)?,
        discrete_actions,
    }))
}

pub(crate) fn sample_offline_bc_batch(
    episodes: &[CachedRlEpisode],
    actor_critic: &OmniActorCritic,
    batch_size: usize,
    dev: Device,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<Action>)> {
    let (fdim, fmode, action_cfg) = (
        actor_critic.config().feature_dim,
        actor_critic.config().feature_mode,
        actor_critic.config().action.clone(),
    );
    let coords = sample_transition_coords(episodes, batch_size, rng);
    let mut feat_buf = Vec::with_capacity(batch_size * fdim);
    let mut actions = Vec::with_capacity(batch_size);
    for &(ep_idx, t) in &coords {
        let cached = &episodes[ep_idx];
        cached.check_features_match(ep_idx, fmode, fdim, "sample_offline_bc_batch")?;
        feat_buf.extend_from_slice(cached.feature_slice(t));
        actions.push(match action_cfg {
            WorldActionConfig::Discrete { .. } => Action::Discrete(cached.episode.actions_discrete[t]),
            WorldActionConfig::Continuous { dim } => {
                Action::Continuous(cached.episode.actions_continuous[t * dim..(t + 1) * dim].to_vec())
            }
        });
    }
    Ok((upload_f32(feat_buf, [batch_size, fdim], DType::F32, dev)?, actions))
}

pub(crate) fn pack_context_tensors(
    episodes: &[&OmniRlEpisode],
    coords: &[(usize, usize)],
    context_len: usize,
    device: Device,
    dtype: DType,
) -> Result<Tensor> {
    let b = coords.len();
    let [c_z, hz, wz] = episodes[coords[0].0].frame_shape;
    let mut buf = Vec::with_capacity(b * context_len * c_z * hz * wz);
    for &(ep_idx, t) in coords {
        let ep = episodes[ep_idx];
        if context_len == 1 {
            buf.extend_from_slice(ep.frame_slice(t));
        } else {
            let ep_start = reset_clamped_start(ep, t, context_len);
            for slot in 0..context_len {
                let fi = t.saturating_sub((context_len - 1) - slot).max(ep_start);
                buf.extend_from_slice(ep.frame_slice(fi));
            }
        }
    }
    upload_f32(buf, [b, c_z * context_len, hz, wz], dtype, device)
}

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
            let mut buf = vec![*num_actions as u32; b * context_len];
            for (bi, &(ep_idx, t)) in coords.iter().enumerate() {
                let ep = episodes[ep_idx];
                let avail = t
                    .saturating_sub(reset_clamped_start(ep, t, context_len))
                    .min(context_len.saturating_sub(1));
                for k in 0..avail {
                    buf[bi * context_len + context_len - avail + k] = ep.actions_discrete[t - avail + k];
                }
            }
            move_to(Tensor::from_vec(buf, [b, context_len])?, device)
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim + 1;
            let mut buf = vec![0.0f32; b * context_len * stride];
            for (bi, &(ep_idx, t)) in coords.iter().enumerate() {
                let ep = episodes[ep_idx];
                let avail = t
                    .saturating_sub(reset_clamped_start(ep, t, context_len))
                    .min(context_len.saturating_sub(1));
                for k in 0..avail {
                    let dst_off = (bi * context_len + context_len - avail + k) * stride;
                    let src_off = (t - avail + k) * dim;
                    buf[dst_off..dst_off + dim]
                        .copy_from_slice(&ep.actions_continuous[src_off..src_off + dim]);
                    buf[dst_off + dim] = 1.0;
                }
            }
            upload_f32(buf, [b, context_len, stride], dtype, device)
        }
    }
}

pub(crate) fn pack_collected_actions(
    actions: &[Action],
    action_cfg: &WorldActionConfig,
) -> Result<(Vec<u32>, Vec<f32>)> {
    match action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let out: Vec<u32> = actions
                .iter()
                .enumerate()
                .map(|(i, a)| {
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
                    Ok(idx)
                })
                .collect::<Result<_>>()?;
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
    (window_start..scan_end).rev().find(|&k| ep.dones[k] != DoneFlag::Running).map_or(window_start, |k| k + 1)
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
    let inp = if codec.is_pixel_identity() { cpu_rgb } else { move_to(cpu_rgb, device)? };
    let z = with_autocast(false, || codec.encode(&inp))?;
    download_f32_vec(&z)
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
