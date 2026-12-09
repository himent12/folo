//! Pre-encoded episode storage ([`OmniRlEpisode`]), dataset encoding, reset-safe context/action
//! packing, and cached real-state RL feature extraction for [`super::OmniRlTrainer`].
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`).

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag, ResizeMode, WorldDataset, resize_frame};
use folo_world::{SpatialCodec, WorldActionConfig};

use crate::engine::OmniModel;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;

use super::features::extract_rl_features_from_ctx;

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

/// Cached real-episode entry holding both the encoded [`OmniRlEpisode`] and its pre-extracted
/// `[num_frames, feature_dim]` perception feature vectors on CPU for fast offline TD(λ) & BC updates.
#[derive(Debug, Clone)]
pub(crate) struct CachedRlEpisode {
    pub episode: OmniRlEpisode,
    /// Flat `[num_frames * feature_dim]` `f32` features extracted from the frozen perception encoder.
    pub features: Vec<f32>,
    pub feature_dim: usize,
}

impl CachedRlEpisode {
    #[inline]
    pub(crate) fn feature_slice(&self, frame_idx: usize) -> &[f32] {
        let off = frame_idx * self.feature_dim;
        &self.features[off..off + self.feature_dim]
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
/// frozen perception encoder (with zero memory when `memory_channels > 0`, matching reset states).
pub(crate) fn extract_episode_features(
    omni: &FoloOmniModel,
    episode: &OmniRlEpisode,
    feature_dim: usize,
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
            let feats = extract_rl_features_from_ctx(&pctx, mem.as_ref())?;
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
