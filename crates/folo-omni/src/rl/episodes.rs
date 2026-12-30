//! Pre-encoded episode storage ([`OmniRlEpisode`]), dataset encoding, reset-safe context/action
//! packing, and cached real-state RL feature extraction for [`super::OmniRlTrainer`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Shape, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, DoneFlag, ResizeMode, WorldDataset, resize_frame};
use folo_vision::model::HeadMode;
use folo_world::{SpatialCodec, WorldActionConfig, compute_lambda_returns};

use crate::engine::OmniModel;
use crate::error::{OmniError, Result, bail_omni, ensure_omni};
use crate::model::FoloOmniModel;
use crate::planner::ObjectAwareBranchScorer;

use super::config::{OmniRlFeatureMode, OmniRlTrainConfig};
use super::dist::{move_to, to_cpu_f32_vec as download_f32_vec, unpack_actions};
use super::features::{extract_rl_features_from_parts, object_relations, policy_class_map};
use super::model::OmniActorCritic;

const PRIORITY_EPS: f32 = 1e-3;
const PRIORITY_EMA_ALPHA: f32 = 0.5;

fn upload_f32(buf: Vec<f32>, shape: impl Into<Shape>, dtype: DType, dev: Device) -> Result<Tensor> {
    crate::engine::cast_dtype_device(Tensor::from_vec(buf, shape)?, dtype, dev)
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
        ensure_omni!(self.num_frames >= 2, "OmniRlEpisode: num_frames must be >= 2, got {}", self.num_frames);
        let [c, h, w] = self.frame_shape;
        ensure_omni!(
            c > 0 && h > 0 && w > 0,
            "OmniRlEpisode: frame_shape {:?} must be non-zero",
            self.frame_shape
        );
        let expected_elems = [self.num_frames, c, h, w]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| OmniError::Invalid("OmniRlEpisode: frame buffer size overflow".into()))?;
        ensure_omni!(
            self.frames.len() == expected_elems,
            "OmniRlEpisode: frames len {} != expected {expected_elems}",
            self.frames.len()
        );
        let t_len = self.num_frames - 1;
        ensure_omni!(
            self.dones.len() == t_len,
            "OmniRlEpisode: dones len ({}) != num_frames - 1 ({t_len})",
            self.dones.len()
        );
        match action_cfg {
            WorldActionConfig::Discrete { num_actions } => {
                ensure_omni!(
                    self.actions_discrete.len() == t_len,
                    "OmniRlEpisode: actions_discrete len ({}) != {t_len}",
                    self.actions_discrete.len()
                );
                if let Some((i, &a)) =
                    self.actions_discrete.iter().enumerate().find(|&(_, &a)| (a as usize) >= *num_actions)
                {
                    bail_omni!("OmniRlEpisode: actions_discrete[{i}] = {a} >= num_actions ({num_actions})");
                }
            }
            WorldActionConfig::Continuous { dim } => {
                ensure_omni!(
                    self.actions_continuous.len() == t_len * dim,
                    "OmniRlEpisode: actions_continuous len ({}) != {t_len} * {dim}",
                    self.actions_continuous.len()
                );
                if let Some((i, &v)) =
                    self.actions_continuous.iter().enumerate().find(|&(_, &v)| !v.is_finite())
                {
                    bail_omni!("OmniRlEpisode: actions_continuous[{i}] is non-finite ({v})");
                }
            }
        }
        if let Some(ref rews) = self.rewards {
            ensure_omni!(rews.len() == t_len, "OmniRlEpisode: rewards len ({}) != {t_len}", rews.len());
            if let Some((i, &r)) = rews.iter().enumerate().find(|&(_, &r)| !r.is_finite()) {
                bail_omni!("OmniRlEpisode: rewards[{i}] is non-finite ({r})");
            }
        }
        Ok(())
    }

    pub(crate) fn validate_action_bounds(&self, action_space: &ActionSpace) -> Result<()> {
        if let ActionSpace::Continuous { dim, low, high, .. } = action_space {
            for t in 0..self.num_frames.saturating_sub(1) {
                for d in 0..*dim {
                    let v = self.actions_continuous[t * dim + d];
                    ensure_omni!(
                        v.is_finite() && v >= low[d] && v <= high[d],
                        "OmniRlEpisode: transition {t} continuous action dim {d} value {v} is out of bounds [{}, {}]",
                        low[d],
                        high[d]
                    );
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
        ensure_omni!(
            self.feature_mode == mode && self.feature_dim == dim,
            "{caller}: episode {ep_idx} cached features ({:?}, dim={}) != expected ({mode:?}, dim={dim})",
            self.feature_mode,
            self.feature_dim
        );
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

pub(crate) fn map_encoded_episodes<M: OmniModel, T>(
    ds: &dyn WorldDataset,
    model: &M,
    device: Device,
    mut consume: impl FnMut(OmniRlEpisode) -> Result<T>,
) -> Result<Vec<T>> {
    ensure_omni!(!ds.is_empty(), "OmniRlTrainer: dataset has zero episodes");
    let mcfg = model.omni_model().config();
    let codec = model.codec();
    let image_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
    let [op_w, op_h] = mcfg.operating_size();
    let c_z = codec.latent_channels();
    let rgb_frame_bytes = (image_size[0] as usize) * (image_size[1] as usize) * 3;
    let is_pixel_id = codec.is_pixel_identity()
        && c_z == 3
        && op_w == image_size[0] as usize
        && op_h == image_size[1] as usize;
    let _ng = no_grad();

    (0..ds.len())
        .map(|ep| {
            let n = ds.episode_len(ep);
            ensure_omni!(n >= 2, "OmniRlTrainer: episode `{}` has length {n} (< 2)", ds.episode_id(ep));
            let orig_size = ds.episode_resolution(ep);
            let trans = ds.get_transitions(ep)?;
            let dones = trans.dones.unwrap_or_else(|| vec![DoneFlag::Running; n - 1]);
            let pack_frame = |fi: usize, dst: &mut [f32], to_neg_one: bool| -> Result<()> {
                let owned_resized;
                let rgb: &[u8] = if orig_size == image_size
                    && let Some(raw) = ds.get_raw_rgb24(ep, fi)
                    && raw.len() == rgb_frame_bytes
                {
                    raw
                } else {
                    owned_resized = resize_frame(&ds.get_frame(ep, fi)?, image_size, ResizeMode::default());
                    &owned_resized.data
                };
                if to_neg_one {
                    pack_rgb_neg_one(rgb, image_size[0] as usize, image_size[1] as usize, dst);
                } else {
                    pack_rgb_01(rgb, image_size[0] as usize, image_size[1] as usize, dst);
                }
                Ok(())
            };
            let encoded = if is_pixel_id {
                let mut buf = vec![0.0f32; n * rgb_frame_bytes];
                for fi in 0..n {
                    pack_frame(fi, &mut buf[fi * rgb_frame_bytes..(fi + 1) * rgb_frame_bytes], true)?;
                }
                buf
            } else {
                let mut buf = Vec::with_capacity(n * c_z * op_h * op_w);
                for start in (0..n).step_by(32) {
                    let end = (start + 32).min(n);
                    let chunk_len = end - start;
                    let mut rgb_buf = vec![0.0f32; chunk_len * rgb_frame_bytes];
                    for (bi, fi) in (start..end).enumerate() {
                        pack_frame(
                            fi,
                            &mut rgb_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes],
                            false,
                        )?;
                    }
                    buf.extend_from_slice(&encode_rgb_chunk(
                        codec,
                        rgb_buf,
                        chunk_len,
                        image_size[1] as usize,
                        image_size[0] as usize,
                        device,
                    )?);
                }
                buf
            };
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
            consume(episode)
        })
        .collect()
}

pub(crate) fn encode_single_image(
    img: &Image,
    codec: &dyn SpatialCodec,
    target_size: [u32; 2],
    device: Device,
) -> Result<Vec<f32>> {
    let _ng = no_grad();
    let owned;
    let src = if [img.width, img.height] == target_size {
        img
    } else {
        owned = resize_frame(img, target_size, ResizeMode::default());
        &owned
    };
    let (w, h) = (target_size[0] as usize, target_size[1] as usize);
    let mut rgb_buf = vec![0.0f32; w * h * 3];
    if codec.is_pixel_identity() && codec.latent_channels() == 3 && codec.spatial_downsample() == 1 {
        pack_rgb_neg_one(&src.data, w, h, &mut rgb_buf);
        return Ok(rgb_buf);
    }
    pack_rgb_01(&src.data, w, h, &mut rgb_buf);
    encode_rgb_chunk(codec, rgb_buf, 1, h, w, device)
}

/// Encode one already-resized RGB image into both flat CPU `F32` operating-space values (for
/// [`OmniRlEpisode::frames`]) and a device-resident `[1, C_z, op_h, op_w]` tensor in
/// `weight_dtype` in a single codec pass.
pub(crate) fn encode_single_frame_tensor(
    img: &Image,
    codec: &dyn SpatialCodec,
    target_size: [u32; 2],
    op_shape: [usize; 3],
    device: Device,
    weight_dtype: DType,
) -> Result<(Vec<f32>, Tensor)> {
    let _ng = no_grad();
    let (w, h) = (target_size[0] as usize, target_size[1] as usize);
    ensure_omni!(
        [img.width, img.height] == target_size && img.data.len() == w * h * 3,
        "encode_single_frame_tensor: expected {}x{} RGB image, got {}x{} ({} bytes)",
        target_size[0],
        target_size[1],
        img.width,
        img.height,
        img.data.len()
    );
    let [c_z, op_h, op_w] = op_shape;
    if codec.is_pixel_identity() && c_z == 3 && op_w == w && op_h == h {
        let mut neg1 = vec![0.0f32; w * h * 3];
        pack_rgb_neg_one(&img.data, w, h, &mut neg1);
        let dev_t = crate::engine::cast_dtype_device(
            Tensor::from_slice(&neg1, [1, c_z, op_h, op_w])?,
            weight_dtype,
            device,
        )?;
        return Ok((neg1, dev_t));
    }
    let mut rgb_buf = vec![0.0f32; w * h * 3];
    pack_rgb_01(&img.data, w, h, &mut rgb_buf);
    let inp = move_to(Tensor::from_vec(rgb_buf, [1, 3, h, w])?, device)?;
    let z = with_autocast(false, || codec.encode(&inp))?;
    ensure_omni!(
        z.dims() == [1, c_z, op_h, op_w],
        "encode_single_frame_tensor: codec returned {:?}, expected [1, {c_z}, {op_h}, {op_w}]",
        z.dims()
    );
    let host = download_f32_vec(&z)?;
    let dev_t = crate::engine::cast_dtype_device(z, weight_dtype, device)?;
    Ok((host, dev_t))
}

/// Cache one pass over the real frames. Perception is frame-local (GroupNorm), so each
/// P3 map is both the current observation and the previous map for the next transition.
pub(crate) fn build_cached_episode(
    omni: &FoloOmniModel,
    episode: OmniRlEpisode,
    feature_dim: usize,
    feature_mode: OmniRlFeatureMode,
    scorer: &ObjectAwareBranchScorer,
    cfg: &OmniRlTrainConfig,
    init_priority: f32,
) -> Result<CachedRlEpisode> {
    let _ng = no_grad();
    let model = omni.config();
    let [c, h, w] = episode.frame_shape;
    let pixel_hw = [model.image_size[1], model.image_size[0]];
    let n = episode.num_frames;
    let device = cfg.device;
    let score = (cfg.offline_critic_weight > 0.0 || cfg.relation_weight > 0.0)
        && (!scorer.uses_neural_reward() || episode.rewards.is_some());
    let mut rewards = score.then(|| Vec::with_capacity(n - 1));
    let mut features = Vec::with_capacity(n * feature_dim);
    let mut carry = None;
    let frame_size = episode.frame_elems();
    let is_relations = feature_mode == OmniRlFeatureMode::ObjectRelations;
    let max_chunk = n.min(32);
    let zero_mem_pool = (!is_relations && model.memory_channels > 0)
        .then(|| {
            Tensor::zeros_with([max_chunk, model.memory_channels, h / 8, w / 8], omni.weight_dtype(), device)
        })
        .transpose()?;

    with_autocast(false, || -> Result<()> {
        for start in (0..n).step_by(32) {
            let end = (start + 32).min(n);
            let b = end - start;
            let frames = upload_f32(
                episode.frames[start * frame_size..end * frame_size].to_vec(),
                [b, c, h, w],
                omni.weight_dtype(),
                device,
            )?;
            let inputs = omni.encoder.forward_neck_inputs_opt(&frames, false)?;
            let (neck, _) = omni.neck.forward_into_inputs_opt(inputs, score && scorer.needs_detections())?;
            let mut cls_maps = None;
            if let Some(scored) = &mut rewards {
                // A logged transition t is scored on its successor frame t + 1.
                let skip = usize::from(start == 0);
                let range = start.saturating_sub(1)..end - 1;
                let zeros = [0.0; 32];
                let raw = episode.rewards.as_ref().map_or(&zeros[..range.len()], |r| &r[range]);
                let detections = if scorer.needs_detections() {
                    let (head, maps) = omni.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, true)?;
                    // Policies always consume the one-to-many class maps, even when scoring O2O boxes.
                    if omni.detect_head.head_mode() == HeadMode::O2m {
                        cls_maps = Some(maps);
                    }
                    Some(head.detections(&cfg.nms, cfg.iou_alpha)?)
                } else {
                    None
                };
                let dets = detections.as_deref().map(|rows| &rows[skip..]);
                let values = scorer.score_batch(dets, pixel_hw, raw)?;
                scored.extend(checked_scores_to_f32(&values)?);
            }
            let s3 = policy_class_map(omni, &neck, cls_maps.as_ref(), feature_mode)?;
            let row = if is_relations {
                object_relations(&s3, neck.n3.dtype())?
            } else {
                let delta = if model.context_len > 1 {
                    let base = start.saturating_sub(1);
                    let indices: Vec<_> =
                        (start..end).map(|t| (reset_clamped_start(&episode, t, 2) - base) as u32).collect();
                    let indices = move_to(Tensor::from_vec(indices, [b])?, device)?;
                    let src = match carry.take() {
                        Some(prev) => Tensor::cat(&[&prev, &neck.n3], 0)?,
                        None => neck.n3.clone(),
                    };
                    carry = Some(neck.n3.narrow(0, b - 1, 1)?);
                    neck.n3.sub(&src.index_select(0, &indices)?)?
                } else {
                    Tensor::zeros_with(neck.n3.dims(), neck.n3.dtype(), device)?
                };
                let mem = zero_mem_pool
                    .as_ref()
                    .map(|z| if b == max_chunk { Ok(z.clone()) } else { z.narrow(0, 0, b) })
                    .transpose()?;
                extract_rl_features_from_parts(&neck.n3, &s3, &delta, &neck.n5, mem.as_ref(), feature_mode)?
            };
            features.extend(download_f32_vec(row.as_tensor())?);
        }
        Ok(())
    })?;
    debug_assert_eq!(features.len(), n * feature_dim);
    Ok(CachedRlEpisode::new(episode, features, feature_dim, feature_mode, rewards, init_priority))
}

pub(crate) fn checked_scores_to_f32(vals: &[f64]) -> Result<Vec<f32>> {
    vals.iter()
        .enumerate()
        .map(|(i, &v)| {
            let f = v as f32;
            ensure_omni!(f.is_finite(), "build_cached_episode: scored transition[{i}] ({v}) overflowed f32");
            Ok(f)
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

/// Rows of a value trace per target critic pass.
const TRACE_CHUNK: usize = 1024;

/// Logged transitions drawn for the critic. Their bootstrap values are still on the device, so a caller can
/// read them together with other results.
pub(crate) struct OfflineCriticDraw {
    coords: Vec<(usize, usize)>,
    feats: Tensor,
    discrete_actions: Option<Tensor>,
    /// Target critic values. `V(s_{t+1})` per draw for one-step targets, else the rows of [`Self::traces`].
    bootstrap: Vec<Tensor>,
    traces: bool,
}

impl OfflineCriticDraw {
    /// Draw `batch_size` rewarded transitions and queue the target critic values their returns need.
    pub(crate) fn sample(
        episodes: &[CachedRlEpisode],
        actor_critic: &OmniActorCritic,
        batch_size: usize,
        lambda: f32,
        dev: Device,
        rng: &mut Rng,
    ) -> Result<Option<Self>> {
        let rewarded_eps: Vec<usize> = episodes
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.scored_rewards.is_some().then_some(i))
            .collect();
        if rewarded_eps.is_empty() {
            return Ok(None);
        }
        let (fdim, fmode, use_q) = (
            actor_critic.config().feature_dim,
            actor_critic.config().feature_mode,
            actor_critic.config().use_q_critic,
        );
        let mut coords = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            let ep_idx = rewarded_eps[(rng.next_u64() as usize) % rewarded_eps.len()];
            let t = (rng.next_u64() as usize) % (episodes[ep_idx].episode.num_frames - 1);
            coords.push((ep_idx, t));
        }
        let feats = pack_cached_features_tensor(episodes, &coords, fdim, fmode, dev)?;
        let discrete_actions = if use_q {
            let actions: Vec<_> =
                coords.iter().map(|&(i, t)| episodes[i].episode.actions_discrete[t]).collect();
            Some(move_to(Tensor::from_vec(actions, [batch_size, 1])?, dev)?)
        } else {
            None
        };
        // Logged Q actions are off policy. Expected SARSA needs only V(s_{t+1}) per draw,
        // so run one target forward, independent of episode length and count.
        let traces = !use_q && lambda != 0.0;
        let rows: Vec<_> = if traces {
            Self::traces(&coords)
                .into_iter()
                .flat_map(|draws| {
                    let (ep, start) = coords[draws[0]];
                    (start..episodes[ep].episode.num_frames).map(move |t| (ep, t))
                })
                .collect()
        } else {
            coords.iter().map(|&(i, t)| (i, t + 1)).collect()
        };
        let bootstrap = rows
            .chunks(if traces { TRACE_CHUNK } else { rows.len().max(1) })
            .map(|chunk| {
                let x = pack_cached_features_tensor(episodes, chunk, fdim, fmode, dev)?;
                actor_critic.predict_target_value(&x)
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self { coords, feats, discrete_actions, bootstrap, traces }))
    }

    /// Draws grouped by episode and sorted by time. For a state-value trace, the earliest draw in each
    /// episode needs every subsequent value. A later draw in that episode can reuse the same suffix.
    fn traces(coords: &[(usize, usize)]) -> Vec<Vec<usize>> {
        let mut order: Vec<_> = (0..coords.len()).collect();
        order.sort_unstable_by_key(|&i| coords[i]);
        order.chunk_by(|&i, &j| coords[i].0 == coords[j].0).map(<[usize]>::to_vec).collect()
    }

    /// Tensors [`Self::finish`] needs on the host, in order.
    pub(crate) fn bootstrap(&self) -> &[Tensor] {
        &self.bootstrap
    }

    /// Compute the targets from host copies of [`Self::bootstrap`].
    pub(crate) fn finish(
        self,
        episodes: &[CachedRlEpisode],
        bootstrap: &[Tensor],
        gamma: f32,
        lambda: f32,
    ) -> Result<OfflineCriticBatch> {
        let Self { coords, feats, discrete_actions, traces, .. } = self;
        // The TD(0) recurrence never reads V(s_0).
        let mut boot = if traces { Vec::new() } else { vec![0.0] };
        for values in bootstrap {
            boot.extend(download_f32_vec(values)?);
        }
        let targets = if traces {
            let mut targets = vec![0.0; coords.len()];
            let mut offset = 0;
            for draws in Self::traces(&coords) {
                let (ep, start) = coords[draws[0]];
                let cached = &episodes[ep];
                let rewards = cached.scored_rewards.as_ref().expect("scored rewarded episode");
                let end = offset + cached.episode.num_frames - start;
                let returns = compute_lambda_returns(
                    &rewards[start..],
                    &cached.episode.dones[start..],
                    &boot[offset..end],
                    gamma,
                    lambda,
                )?;
                for draw in draws {
                    targets[draw] = returns[coords[draw].1 - start];
                }
                offset = end;
            }
            targets
        } else {
            let (rewards, dones): (Vec<_>, Vec<_>) = coords
                .iter()
                .map(|&(i, t)| {
                    (
                        episodes[i].scored_rewards.as_ref().expect("scored episode")[t],
                        episodes[i].episode.dones[t],
                    )
                })
                .unzip();
            compute_lambda_returns(&rewards, &dones, &boot, gamma, 0.0)?
        };
        let device = feats.device();
        let targets = upload_f32(targets, [coords.len()], DType::F32, device)?;
        Ok(OfflineCriticBatch { feats, targets, discrete_actions })
    }
}

pub(crate) fn sample_offline_bc_batch(
    episodes: &[CachedRlEpisode],
    actor_critic: &OmniActorCritic,
    batch_size: usize,
    dev: Device,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<Action>)> {
    let cfg = actor_critic.config();
    let coords = sample_transition_coords(episodes, batch_size, rng);
    let feats = pack_cached_features_tensor(episodes, &coords, cfg.feature_dim, cfg.feature_mode, dev)?;
    let actions = coords
        .iter()
        .map(|&(ep_idx, t)| {
            let ep = &episodes[ep_idx].episode;
            match cfg.action {
                WorldActionConfig::Discrete { .. } => Action::Discrete(ep.actions_discrete[t]),
                WorldActionConfig::Continuous { dim } => {
                    Action::Continuous(ep.actions_continuous[t * dim..(t + 1) * dim].to_vec())
                }
            }
        })
        .collect();
    Ok((feats, actions))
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
        let ep_start = reset_clamped_start(ep, t, context_len);
        for slot in 0..context_len {
            let fi = t.saturating_sub((context_len - 1) - slot).max(ep_start);
            buf.extend_from_slice(ep.frame_slice(fi));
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
    let avail_len = |ep: &OmniRlEpisode, t: usize| {
        t.saturating_sub(reset_clamped_start(ep, t, context_len)).min(context_len.saturating_sub(1))
    };
    match action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut buf = vec![*num_actions as u32; b * context_len];
            for (bi, &(ep_idx, t)) in coords.iter().enumerate() {
                let ep = episodes[ep_idx];
                let avail = avail_len(ep, t);
                let dst = bi * context_len + context_len - avail;
                buf[dst..dst + avail].copy_from_slice(&ep.actions_discrete[t - avail..t]);
            }
            move_to(Tensor::from_vec(buf, [b, context_len])?, device)
        }
        WorldActionConfig::Continuous { dim } => {
            let stride = dim + 1;
            let mut buf = vec![0.0f32; b * context_len * stride];
            for (bi, &(ep_idx, t)) in coords.iter().enumerate() {
                let ep = episodes[ep_idx];
                let avail = avail_len(ep, t);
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
    unpack_actions(actions, action_cfg, "collect_env_episodes")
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
    let lut = &crate::engine::helpers::U8_TO_ZERO_ONE_LUT;
    let plane = w * h;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = lut[px[0] as usize];
        g[idx] = lut[px[1] as usize];
        b[idx] = lut[px[2] as usize];
    }
}

#[inline]
fn pack_rgb_neg_one(rgb: &[u8], w: usize, h: usize, dst: &mut [f32]) {
    let lut = &crate::engine::helpers::U8_TO_NEG_ONE_LUT;
    let plane = w * h;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = lut[px[0] as usize];
        g[idx] = lut[px[1] as usize];
        b[idx] = lut[px[2] as usize];
    }
}

#[cfg(test)]
mod tests;
