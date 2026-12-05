//! Pre-encoded latent episode cache ([`LatentEpisodeCache`]) and deterministic latent sequence
//! loader for training latent-space [`crate::FlowWorldModel`]s against a frozen [`WorldVae`].
//!
//! All training episodes are encoded once up front in batched `no_grad` passes on the VAE's device
//! (optionally also pre-encoding horizontally flipped frames when `augment.flip_lr > 0`), so epochs
//! slice compact host `f32` latent tensors directly without re-running `WorldVae::encode`.

use std::sync::Arc;

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{
    ActionSpace, EpisodeTransitions, FlipActionMap, ResizeMode, SequenceAugmentConfig, SequenceBatch,
    WindowMeta, WorldDataset, resize_frame,
};

use crate::codec::SpatialCodec;
use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

/// Default minibatch size used when pre-encoding episodes through a frozen [`WorldVae`].
pub const DEFAULT_LATENT_ENCODE_BATCH: usize = 32;

const MAX_ALL_WINDOWS: usize = 16_000_000;

/// One training episode pre-encoded into contiguous host `f32` latents plus transitions.
#[derive(Debug, Clone)]
pub struct CachedLatentEpisode {
    /// Stable episode identifier from the source [`WorldDataset`].
    pub id: String,
    /// Number of frames `N >= 2` in this episode.
    pub num_frames: usize,
    /// Original episode `[width, height]` before resizing to the VAE input resolution.
    pub orig_size: [u32; 2],
    /// Contiguous `[N, C_z, H_z, W_z]` scaled latents produced by [`WorldVae::encode`].
    pub latents: Vec<f32>,
    /// Optional horizontally flipped `[N, C_z, H_z, W_z]` scaled latents pre-encoded when `flip_lr > 0`.
    pub latents_flipped: Option<Vec<f32>>,
    /// Episode transitions (`N - 1` steps: actions, optional rewards, optional dones).
    pub transitions: EpisodeTransitions,
}

impl CachedLatentEpisode {
    /// Borrow the contiguous `[C_z, H_z, W_z]` latent slice for frame `frame_idx`.
    #[inline]
    pub fn frame_slice(&self, frame_idx: usize, frame_elems: usize) -> Option<&[f32]> {
        if frame_idx >= self.num_frames {
            return None;
        }
        let off = frame_idx.checked_mul(frame_elems)?;
        self.latents.get(off..off + frame_elems)
    }

    /// Borrow the contiguous horizontally flipped `[C_z, H_z, W_z]` latent slice for frame `frame_idx`.
    #[inline]
    pub fn flipped_frame_slice(&self, frame_idx: usize, frame_elems: usize) -> Option<&[f32]> {
        if frame_idx >= self.num_frames {
            return None;
        }
        let off = frame_idx.checked_mul(frame_elems)?;
        self.latents_flipped.as_ref()?.get(off..off + frame_elems)
    }
}

/// Pre-encoded latent episode cache storing every training episode encoded once through a frozen
/// [`WorldVae`] in batched `no_grad` passes on `vae.device()`.
#[derive(Debug, Clone)]
pub struct LatentEpisodeCache {
    episodes: Vec<CachedLatentEpisode>,
    action_space: ActionSpace,
    has_rewards: bool,
    has_dones: bool,
    image_size: [u32; 2],
    latent_channels: usize,
    latent_hw: [usize; 2],
    downsample: usize,
}

impl LatentEpisodeCache {
    /// Pre-encode every episode of `ds` at `image_size` (`[width, height]`) through frozen `vae`
    /// using chunks of `encode_batch_size` frames on `vae.device()`.
    pub fn build(
        ds: &dyn WorldDataset,
        vae: &WorldVae,
        image_size: [u32; 2],
        encode_batch_size: usize,
    ) -> Result<Self> {
        Self::build_with_flip(ds, vae, image_size, encode_batch_size, false)
    }

    /// Pre-encode every episode of `ds` at `image_size` through frozen `vae`, optionally also
    /// pre-encoding horizontally flipped frames (`include_flipped = true`) so `augment.flip_lr > 0`
    /// uses exact `WorldVae::encode(flip_lr(rgb))` latents.
    pub fn build_with_flip(
        ds: &dyn WorldDataset,
        vae: &WorldVae,
        image_size: [u32; 2],
        encode_batch_size: usize,
        include_flipped: bool,
    ) -> Result<Self> {
        if ds.is_empty() {
            return Err(WorldError::Invalid("LatentEpisodeCache: dataset has zero episodes".into()));
        }
        if encode_batch_size == 0 {
            return Err(WorldError::Invalid("LatentEpisodeCache: encode_batch_size must be >= 1".into()));
        }
        let down = vae.spatial_downsample();
        let c_z = vae.latent_channels();
        let [w, h] = image_size;
        if (w as usize) < down
            || (h as usize) < down
            || !(w as usize).is_multiple_of(down)
            || !(h as usize).is_multiple_of(down)
        {
            return Err(WorldError::Invalid(format!(
                "LatentEpisodeCache: image_size [{w}, {h}] must be >= {down} and divisible by VAE downsample {down}"
            )));
        }
        let hz = (h as usize) / down;
        let wz = (w as usize) / down;
        let frame_elems = c_z
            .checked_mul(hz)
            .and_then(|v| v.checked_mul(wz))
            .ok_or_else(|| WorldError::Invalid("LatentEpisodeCache: latent frame size overflow".into()))?;
        let rgb_hw = (w as usize)
            .checked_mul(h as usize)
            .ok_or_else(|| WorldError::Invalid("LatentEpisodeCache: image_size overflow".into()))?;
        let rgb_frame_bytes = rgb_hw
            .checked_mul(3)
            .ok_or_else(|| WorldError::Invalid("LatentEpisodeCache: RGB frame size overflow".into()))?;

        let device = vae.device();
        let _ng = no_grad();
        let mut episodes = Vec::with_capacity(ds.len());

        for ep in 0..ds.len() {
            let n = ds.episode_len(ep);
            let orig_size = ds.episode_resolution(ep);
            let transitions = ds.get_transitions(ep)?;
            let total_latents = n.checked_mul(frame_elems).ok_or_else(|| {
                WorldError::Invalid("LatentEpisodeCache: episode latent buffer overflow".into())
            })?;
            let mut latents = Vec::with_capacity(total_latents);
            let mut latents_flipped = include_flipped.then(|| Vec::with_capacity(total_latents));

            let mut start = 0usize;
            while start < n {
                let end = (start + encode_batch_size).min(n);
                let chunk_len = end - start;
                let mut rgb_buf = vec![0.0f32; chunk_len * rgb_frame_bytes];
                let mut rgb_flip_buf =
                    if include_flipped { vec![0.0f32; chunk_len * rgb_frame_bytes] } else { Vec::new() };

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
                        if owned_resized.data.len() != rgb_frame_bytes {
                            return Err(WorldError::Invalid(format!(
                                "LatentEpisodeCache: frame ({ep}, {fi}) RGB length {} != expected {rgb_frame_bytes}",
                                owned_resized.data.len()
                            )));
                        }
                        &owned_resized.data
                    };

                    let dst = &mut rgb_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes];
                    pack_rgb_01(rgb, w as usize, h as usize, false, dst);
                    if include_flipped {
                        let dst_f = &mut rgb_flip_buf[bi * rgb_frame_bytes..(bi + 1) * rgb_frame_bytes];
                        pack_rgb_01(rgb, w as usize, h as usize, true, dst_f);
                    }
                }

                let z_vals = encode_rgb_chunk(vae, rgb_buf, chunk_len, h as usize, w as usize, device)?;
                if z_vals.len() != chunk_len * frame_elems {
                    return Err(WorldError::Invalid(format!(
                        "LatentEpisodeCache: WorldVae::encode returned {} elems, expected {}",
                        z_vals.len(),
                        chunk_len * frame_elems
                    )));
                }
                latents.extend_from_slice(&z_vals);

                if let Some(ref mut flipped_out) = latents_flipped {
                    let zf_vals =
                        encode_rgb_chunk(vae, rgb_flip_buf, chunk_len, h as usize, w as usize, device)?;
                    flipped_out.extend_from_slice(&zf_vals);
                }

                start = end;
            }

            episodes.push(CachedLatentEpisode {
                id: ds.episode_id(ep).to_string(),
                num_frames: n,
                orig_size,
                latents,
                latents_flipped,
                transitions,
            });
        }

        Ok(Self {
            episodes,
            action_space: ds.action_space().clone(),
            has_rewards: ds.has_rewards(),
            has_dones: ds.has_dones(),
            image_size,
            latent_channels: c_z,
            latent_hw: [hz, wz],
            downsample: down,
        })
    }

    /// Number of pre-encoded episodes in the cache.
    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    /// True if the cache holds zero episodes.
    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }

    /// Total number of cached latent frames across all episodes.
    pub fn total_frames(&self) -> usize {
        self.episodes.iter().map(|e| e.num_frames).sum()
    }

    /// Latent channel count `C_z`.
    pub const fn latent_channels(&self) -> usize {
        self.latent_channels
    }

    /// Latent spatial resolution `[H_z, W_z]`.
    pub const fn latent_hw(&self) -> [usize; 2] {
        self.latent_hw
    }

    /// Source RGB `[width, height]` passed to [`WorldVae::encode`].
    pub const fn image_size(&self) -> [u32; 2] {
        self.image_size
    }

    /// Spatial downsampling factor of the [`WorldVae`] used to build this cache.
    pub const fn downsample(&self) -> usize {
        self.downsample
    }

    /// True if horizontally flipped latent frames were also pre-encoded.
    pub fn has_flipped(&self) -> bool {
        self.episodes.first().is_some_and(|e| e.latents_flipped.is_some())
    }

    /// Whether cached episodes include reward targets.
    pub const fn has_rewards(&self) -> bool {
        self.has_rewards
    }

    /// Whether cached episodes include terminal (`done`) flags.
    pub const fn has_dones(&self) -> bool {
        self.has_dones
    }

    /// Action space shared by all cached episodes.
    pub fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    /// Number of `f32` elements per latent frame (`C_z * H_z * W_z`).
    pub const fn frame_elems(&self) -> usize {
        self.latent_channels * self.latent_hw[0] * self.latent_hw[1]
    }

    /// Borrow cached episode `ep`.
    pub fn episode(&self, ep: usize) -> Option<&CachedLatentEpisode> {
        self.episodes.get(ep)
    }

    /// Borrow the contiguous `[C_z, H_z, W_z]` latent slice for `(ep, frame)`.
    pub fn frame_slice(&self, ep: usize, frame: usize) -> Option<&[f32]> {
        self.episodes.get(ep)?.frame_slice(frame, self.frame_elems())
    }

    /// Borrow the contiguous horizontally flipped `[C_z, H_z, W_z]` latent slice for `(ep, frame)`.
    pub fn flipped_frame_slice(&self, ep: usize, frame: usize) -> Option<&[f32]> {
        self.episodes.get(ep)?.flipped_frame_slice(frame, self.frame_elems())
    }

    /// Materialise cached frame `(ep, frame)` as a `[1, C_z, H_z, W_z]` `F32` tensor on `device`.
    pub fn frame_tensor(&self, ep: usize, frame: usize, device: Device) -> Result<Tensor> {
        let slice = self.frame_slice(ep, frame).ok_or_else(|| {
            WorldError::Invalid(format!(
                "LatentEpisodeCache: frame ({ep}, {frame}) out of bounds (episodes={})",
                self.episodes.len()
            ))
        })?;
        let [hz, wz] = self.latent_hw;
        let t = Tensor::from_slice(slice, [1, self.latent_channels, hz, wz])?;
        Ok(if device.is_cpu() { t } else { t.to_device(device)? })
    }

    /// Total host memory (bytes) occupied by the stored `f32` latent buffers.
    pub fn memory_bytes(&self) -> usize {
        self.episodes
            .iter()
            .map(|e| {
                let base = e.latents.len() * size_of::<f32>();
                let flip = e.latents_flipped.as_ref().map_or(0, |v| v.len() * size_of::<f32>());
                base + flip
            })
            .sum()
    }
}

/// Validate that a latent-space [`WorldModelConfig`] and [`WorldVae`] are shape-compatible.
pub(super) fn validate_latent_vae_compat(model_cfg: &WorldModelConfig, vae: &WorldVae) -> Result<()> {
    if !model_cfg.latent_space {
        return Err(WorldError::Invalid(
            "WorldTrainer::new_latent requires model.latent_space = true (use with_latent_channels or with_latent_space(true))".into(),
        ));
    }
    if model_cfg.latent_channels != vae.latent_channels() {
        return Err(WorldError::Invalid(format!(
            "WorldTrainer::new_latent: model.latent_channels ({}) != WorldVae latent_channels ({})",
            model_cfg.latent_channels,
            vae.latent_channels()
        )));
    }
    let ds = vae.spatial_downsample();
    let [w, h] = model_cfg.image_size;
    if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
        return Err(WorldError::Invalid(format!(
            "WorldTrainer::new_latent: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
        )));
    }
    let (lw, lh) = ((w as usize) / ds, (h as usize) / ds);
    if lw < 8 || lh < 8 || !lw.is_multiple_of(8) || !lh.is_multiple_of(8) {
        return Err(WorldError::Invalid(format!(
            "WorldTrainer::new_latent: latent spatial size {lw}x{lh} (from {w}x{h} / {ds}) must be >= 8 and divisible by 8"
        )));
    }
    Ok(())
}

/// Validate that a pre-built [`LatentEpisodeCache`] matches `model_cfg`, `vae`, and flip requirements.
pub(super) fn validate_latent_cache_compat(
    model_cfg: &WorldModelConfig,
    vae: &WorldVae,
    cache: &LatentEpisodeCache,
    need_flipped: bool,
) -> Result<()> {
    if cache.is_empty() {
        return Err(WorldError::Invalid("LatentEpisodeCache has zero episodes".into()));
    }
    if cache.image_size() != model_cfg.image_size {
        return Err(WorldError::Invalid(format!(
            "LatentEpisodeCache image_size {:?} != model.image_size {:?}",
            cache.image_size(),
            model_cfg.image_size
        )));
    }
    if cache.latent_channels() != vae.latent_channels() {
        return Err(WorldError::Invalid(format!(
            "LatentEpisodeCache latent_channels {} != WorldVae latent_channels {}",
            cache.latent_channels(),
            vae.latent_channels()
        )));
    }
    if cache.downsample() != vae.spatial_downsample() {
        return Err(WorldError::Invalid(format!(
            "LatentEpisodeCache downsample {} != WorldVae downsample {}",
            cache.downsample(),
            vae.spatial_downsample()
        )));
    }
    if need_flipped && !cache.has_flipped() {
        return Err(WorldError::Invalid(
            "LatentEpisodeCache was built without flipped latents, but augment.flip_lr > 0".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct WindowSpec {
    ep: usize,
    c_last: usize,
}

/// Deterministic sequence batch loader slicing windows directly out of a [`LatentEpisodeCache`].
pub(super) struct LatentSequenceLoader {
    cache: Arc<LatentEpisodeCache>,
    all_windows: Vec<WindowSpec>,
    batch_size: usize,
    context_len: usize,
    rollout_len: usize,
    seed: u64,
    augment: SequenceAugmentConfig,
    continuous: bool,
    action_dim: usize,
}

impl LatentSequenceLoader {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        cache: Arc<LatentEpisodeCache>,
        batch_size: usize,
        context_len: usize,
        rollout_len: usize,
        terminal_oversample: usize,
        augment: SequenceAugmentConfig,
        seed: u64,
    ) -> Result<Self> {
        if batch_size == 0 || context_len == 0 || rollout_len == 0 {
            return Err(WorldError::Invalid(
                "LatentSequenceLoader: batch_size, context_len, and rollout_len must be >= 1".into(),
            ));
        }
        let t_len = context_len.checked_add(rollout_len).ok_or_else(|| {
            WorldError::Invalid("LatentSequenceLoader: context_len + rollout_len overflow".into())
        })?;
        let batch_bytes = batch_size
            .checked_mul(t_len)
            .and_then(|n| n.checked_mul(cache.frame_elems()))
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                WorldError::Invalid("LatentSequenceLoader: batch frame allocation overflow".into())
            })?;
        if batch_bytes > isize::MAX as usize {
            return Err(WorldError::Invalid(
                "LatentSequenceLoader: batch frame allocation exceeds isize::MAX".into(),
            ));
        }

        let mut all_windows = Vec::new();
        for (ep_idx, ep) in cache.episodes.iter().enumerate() {
            let n = ep.num_frames;
            if n <= rollout_len {
                continue;
            }
            let c_max = n - 1 - rollout_len;
            let dones = if terminal_oversample > 1 && cache.has_dones {
                ep.transitions.dones.as_deref()
            } else {
                None
            };
            for c_last in 0..=c_max {
                let is_term = dones.is_some_and(|d| {
                    (0..rollout_len).any(|s| d.get(c_last + s).is_some_and(|f| f.as_u8() == 1))
                });
                let repeat = if is_term { terminal_oversample } else { 1 };
                if all_windows.len().checked_add(repeat).is_none_or(|tot| tot > MAX_ALL_WINDOWS) {
                    return Err(WorldError::Invalid(format!(
                        "LatentSequenceLoader: expanded window count exceeds maximum {MAX_ALL_WINDOWS}"
                    )));
                }
                for _ in 0..repeat {
                    all_windows.push(WindowSpec { ep: ep_idx, c_last });
                }
            }
        }
        if all_windows.is_empty() {
            return Err(WorldError::Invalid(
                "no episodes are long enough to produce any latent sequence window with the requested context/rollout"
                    .into(),
            ));
        }

        let continuous = cache.action_space.is_continuous();
        let action_dim = if continuous { cache.action_space.size() } else { 0 };
        Ok(Self {
            cache,
            all_windows,
            batch_size,
            context_len,
            rollout_len,
            seed,
            augment,
            continuous,
            action_dim,
        })
    }

    pub(super) fn cache(&self) -> &Arc<LatentEpisodeCache> {
        &self.cache
    }

    pub(super) fn batches_per_epoch(&self) -> usize {
        self.all_windows.len().div_ceil(self.batch_size)
    }

    pub(super) fn epoch(&self, epoch: u32) -> LatentEpochIter {
        let mut specs = self.all_windows.clone();
        folo_data::Rng::derive(&[self.seed, epoch as u64, u64::MAX]).shuffle(&mut specs);
        LatentEpochIter {
            cache: Arc::clone(&self.cache),
            specs,
            batch_size: self.batch_size,
            context_len: self.context_len,
            rollout_len: self.rollout_len,
            seed: self.seed,
            epoch,
            augment: self.augment.clone(),
            continuous: self.continuous,
            action_dim: self.action_dim,
            cursor: 0,
        }
    }
}

/// Deterministic iterator yielding collated latent [`SequenceBatch`]es for one epoch.
pub(super) struct LatentEpochIter {
    cache: Arc<LatentEpisodeCache>,
    specs: Vec<WindowSpec>,
    batch_size: usize,
    context_len: usize,
    rollout_len: usize,
    seed: u64,
    epoch: u32,
    augment: SequenceAugmentConfig,
    continuous: bool,
    action_dim: usize,
    cursor: usize,
}

impl Iterator for LatentEpochIter {
    type Item = Result<SequenceBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.specs.len() {
            return None;
        }
        let start = self.cursor;
        let end = (start + self.batch_size).min(self.specs.len());
        self.cursor = end;
        Some(self.build_batch(start, &self.specs[start..end]))
    }
}

impl LatentEpochIter {
    fn build_batch(&self, batch_start: usize, specs: &[WindowSpec]) -> Result<SequenceBatch> {
        let b = specs.len();
        let t_len = self.context_len + self.rollout_len;
        let steps = t_len - 1;
        let c_z = self.cache.latent_channels;
        let [hz, wz] = self.cache.latent_hw;
        let frame_elems = self.cache.frame_elems();
        let ctx_off = self.context_len - 1;
        let flip_map = self.augment.flip_action_map.as_ref();

        let mut frames = Vec::with_capacity(b * t_len * frame_elems);
        let mut actions_discrete = if self.continuous { Vec::new() } else { vec![0u32; b * steps] };
        let mut actions_continuous =
            if self.continuous { vec![0.0f32; b * steps * self.action_dim] } else { Vec::new() };
        let mut rewards = vec![0.0f32; b * steps];
        let mut dones = vec![0u8; b * steps];
        let mut frame_mask = vec![0u8; b * t_len];
        let mut step_mask = vec![0u8; b * steps];
        let mut meta = Vec::with_capacity(b);
        let mut slot_indices = Vec::with_capacity(t_len);

        for (bi, &spec) in specs.iter().enumerate() {
            let pos = batch_start + bi;
            let flip_lr = if self.augment.flip_lr > 0.0 {
                let mut rng = folo_data::Rng::derive(&[self.seed, self.epoch as u64, pos as u64]);
                rng.chance(self.augment.flip_lr)
            } else {
                false
            };

            let ep = &self.cache.episodes[spec.ep];
            let src_latents: &[f32] = if flip_lr {
                ep.latents_flipped
                    .as_deref()
                    .ok_or_else(|| WorldError::Invalid("missing pre-encoded flipped latents".into()))?
            } else {
                &ep.latents
            };

            slot_indices.clear();
            let mut padded_prefix = 0usize;
            let mut first_real_frame = None;
            let fm_base = bi * t_len;
            for k in 0..t_len {
                let maybe_idx = if k < ctx_off {
                    spec.c_last.checked_sub(ctx_off - k)
                } else {
                    Some(spec.c_last + (k - ctx_off))
                };
                match maybe_idx {
                    None => {
                        padded_prefix += 1;
                        slot_indices.push(None);
                    }
                    Some(idx) => {
                        if first_real_frame.is_none() {
                            first_real_frame = Some(idx);
                        }
                        frame_mask[fm_base + k] = 1;
                        slot_indices.push(Some(idx));
                    }
                }
            }

            // Copy pre-encoded latents with StartPadding::RepeatFirst semantics.
            for &maybe_idx in &slot_indices {
                let fi = maybe_idx.unwrap_or(0);
                let off = fi * frame_elems;
                frames.extend_from_slice(&src_latents[off..off + frame_elems]);
            }

            let step_base = bi * steps;
            for k in 0..steps {
                if let (Some(f_src), Some(_)) = (slot_indices[k], slot_indices[k + 1]) {
                    let out_idx = step_base + k;
                    step_mask[out_idx] = 1;
                    if self.continuous {
                        let a_src = f_src * self.action_dim;
                        let a_dst = out_idx * self.action_dim;
                        let dst = &mut actions_continuous[a_dst..a_dst + self.action_dim];
                        dst.copy_from_slice(
                            &ep.transitions.actions_continuous[a_src..a_src + self.action_dim],
                        );
                        if flip_lr && let Some(FlipActionMap::ContinuousNegate { dims }) = flip_map {
                            for &d in dims {
                                if let Some(v) = dst.get_mut(d) {
                                    *v = -*v;
                                }
                            }
                        }
                    } else {
                        let raw_a = ep.transitions.actions_discrete[f_src];
                        actions_discrete[out_idx] = if flip_lr {
                            match flip_map {
                                Some(FlipActionMap::Discrete { perm }) => {
                                    perm.get(raw_a as usize).copied().unwrap_or(raw_a)
                                }
                                _ => raw_a,
                            }
                        } else {
                            raw_a
                        };
                    }
                    if let Some(ref r) = ep.transitions.rewards {
                        rewards[out_idx] = r[f_src];
                    }
                    if let Some(ref d) = ep.transitions.dones {
                        dones[out_idx] = d[f_src].as_u8();
                    }
                }
            }

            meta.push(WindowMeta {
                episode_index: spec.ep,
                episode_id: ep.id.clone(),
                start_frame: first_real_frame.unwrap_or(0),
                frame_stride: 1,
                padded_prefix,
                valid_frames: t_len - padded_prefix,
                orig_size: ep.orig_size,
            });
        }

        Ok(SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [b, t_len, c_z, hz, wz],
            actions_discrete,
            actions_continuous,
            action_dim: self.action_dim,
            rewards,
            dones,
            frame_mask,
            step_mask,
            meta,
        })
    }
}

fn pack_rgb_01(rgb: &[u8], w: usize, h: usize, flip_lr: bool, dst: &mut [f32]) {
    let plane = w * h;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let inv255 = 1.0f32 / 255.0;
    for y in 0..h {
        let row_src = &rgb[y * w * 3..(y + 1) * w * 3];
        let row_off = y * w;
        for x in 0..w {
            let dx = if flip_lr { w - 1 - x } else { x };
            let px = &row_src[x * 3..x * 3 + 3];
            r[row_off + dx] = px[0] as f32 * inv255;
            g[row_off + dx] = px[1] as f32 * inv255;
            b[row_off + dx] = px[2] as f32 * inv255;
        }
    }
}

fn encode_rgb_chunk(
    vae: &WorldVae,
    rgb_buf: Vec<f32>,
    batch: usize,
    h: usize,
    w: usize,
    device: Device,
) -> Result<Vec<f32>> {
    with_autocast(false, || -> Result<Vec<f32>> {
        let mut t = Tensor::from_vec(rgb_buf, [batch, 3, h, w])?;
        if !device.is_cpu() {
            t = t.to_device(device)?;
        }
        let z = vae.encode(&t)?;
        let z_f32 = if z.dtype() == DType::F32 { z } else { z.to_dtype(DType::F32)? };
        let z_cpu = if z_f32.device().is_cpu() { z_f32 } else { z_f32.to_device(Device::Cpu)? };
        Ok(z_cpu.to_vec::<f32>()?)
    })
}
