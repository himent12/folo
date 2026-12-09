//! First-class latent-space [`super::OmniTrainer`] support (`new_latent`, `new_latent_from_cache`,
//! `resume_latent`, `into_best_latent_model`) reusing [`folo_world::LatentEpisodeCache`] paired
//! with optional [`folo_data::world::WorldBoxSidecar`] bounding boxes.
//!
//! Pre-encodes training episodes once through a frozen [`WorldVae`] so every training epoch slices
//! compact host `f32` latent tensors + synchronized per-frame `FrameBox`es directly without
//! re-running the VAE encoder.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use folo_api::OmniTrainMode;
use folo_core::rng::Rng;
use folo_core::{DType, Device, no_grad};
use folo_data::world::{
    FlipActionMap, FrameBox, SequenceAugmentConfig, SequenceBatch, WindowMeta, WorldBoxSidecar, WorldDataset,
};
use folo_nn::Module;
use folo_world::{DEFAULT_LATENT_ENCODE_BATCH, LatentEpisodeCache, SpatialCodec, WorldVae};

use super::checkpoint::{inspect_omni_checkpoint, inspect_omni_checkpoint_vae_meta};
use super::config::{OmniTrainConfig, validate_dataset_action_compat};
use super::trainer::{OmniTrainer, TrainDataSource, validate_dataset_classes};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, LatentOmniModel};

const MAX_ALL_WINDOWS: usize = 16_000_000;
const GPU_ENCODE_BINDING_BUDGET_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct LatentWindowSpec {
    ep: usize,
    c_last: usize,
}

/// Deterministic sequence batch loader slicing latent windows directly out of a
/// [`LatentEpisodeCache`] with optional synchronized [`WorldBoxSidecar`] bounding boxes
/// (supporting `terminal_oversample`, `rare_class_oversample`, and `flip_lr` action + box mirroring).
pub(super) struct OmniLatentSequenceLoader {
    cache: Arc<LatentEpisodeCache>,
    /// Per-episode frame boxes aligned 1-to-1 with `cache.episode(ep)` (`None` in `WorldSelfSupervised`).
    episode_boxes: Option<Arc<Vec<Vec<Vec<FrameBox>>>>>,
    /// Semantic class names from the training [`WorldBoxSidecar`] (`None` in `WorldSelfSupervised`).
    box_classes: Option<Vec<String>>,
    all_windows: Vec<LatentWindowSpec>,
    batch_size: usize,
    context_len: usize,
    rollout_len: usize,
    seed: u64,
    augment: SequenceAugmentConfig,
    continuous: bool,
    action_dim: usize,
}

impl OmniLatentSequenceLoader {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        cache: Arc<LatentEpisodeCache>,
        box_sidecar: Option<&WorldBoxSidecar>,
        batch_size: usize,
        context_len: usize,
        rollout_len: usize,
        terminal_oversample: usize,
        rare_class_oversample: usize,
        augment: SequenceAugmentConfig,
        seed: u64,
    ) -> Result<Self> {
        if batch_size == 0 || context_len == 0 || rollout_len == 0 {
            return Err(OmniError::Invalid(
                "OmniLatentSequenceLoader: batch_size, context_len, and rollout_len must be >= 1".into(),
            ));
        }
        let t_len = context_len.checked_add(rollout_len).ok_or_else(|| {
            OmniError::Invalid("OmniLatentSequenceLoader: context_len + rollout_len overflow".into())
        })?;
        let batch_bytes = batch_size
            .checked_mul(t_len)
            .and_then(|n| n.checked_mul(cache.frame_elems()))
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                OmniError::Invalid("OmniLatentSequenceLoader: batch frame allocation overflow".into())
            })?;
        if batch_bytes > isize::MAX as usize {
            return Err(OmniError::Invalid(
                "OmniLatentSequenceLoader: batch frame allocation exceeds isize::MAX".into(),
            ));
        }

        // Align sidecar boxes to cache episode indices and strictly validate unique episode IDs,
        // complete episode coverage, and exact per-episode frame counts (matching pixel SequenceLoader).
        let (episode_boxes, box_classes) = if let Some(sidecar) = box_sidecar {
            let mut per_ep = Vec::with_capacity(cache.len());
            let mut seen_ids = HashSet::with_capacity(cache.len());
            for ep_idx in 0..cache.len() {
                let ep = cache.episode(ep_idx).expect("in bounds");
                if !seen_ids.insert(ep.id.as_str()) {
                    return Err(OmniError::Invalid(format!(
                        "latent training cache contains duplicate episode id {:?}",
                        ep.id
                    )));
                }
                let frames = sidecar.episodes.get(&ep.id).ok_or_else(|| {
                    OmniError::Invalid(format!("latent training box sidecar is missing episode {:?}", ep.id))
                })?;
                if frames.len() != ep.num_frames {
                    return Err(OmniError::Invalid(format!(
                        "latent training box sidecar for episode {:?} has {} frames, expected {}",
                        ep.id,
                        frames.len(),
                        ep.num_frames
                    )));
                }
                per_ep.push(frames.clone());
            }
            (Some(Arc::new(per_ep)), Some(sidecar.classes.clone()))
        } else {
            (None, None)
        };

        // Precompute minority-class repeat multipliers when `rare_class_oversample > 1`,
        // matching pixel `SequenceLoader::compute_rare_class_repeats`: count each unique
        // supervised frame once (stride = 1 => 0..ep.num_frames for valid episodes) and use exact
        // integer floor division `max_count / count` clamped to `1..=rare_class_oversample`.
        let class_repeats: Vec<usize> = if rare_class_oversample > 1
            && let (Some(ep_boxes), Some(classes)) = (&episode_boxes, &box_classes)
            && classes.len() > 1
        {
            let nc = classes.len();
            let mut counts = vec![0u64; nc];
            for (ep_idx, frames) in ep_boxes.iter().enumerate() {
                let ep = cache.episode(ep_idx).expect("in bounds");
                if ep.num_frames <= rollout_len {
                    continue;
                }
                for frame_boxes in frames {
                    for b in frame_boxes {
                        if let Some(slot) = counts.get_mut(b.class_id as usize) {
                            *slot = slot.saturating_add(1);
                        }
                    }
                }
            }
            let max_count = counts.iter().copied().max().unwrap_or(0);
            if max_count == 0 {
                Vec::new()
            } else {
                let cap = rare_class_oversample as u64;
                let repeats: Vec<usize> = counts
                    .into_iter()
                    .map(|c| max_count.checked_div(c).map_or(1, |q| q.clamp(1, cap) as usize))
                    .collect();
                if repeats.iter().any(|&r| r > 1) { repeats } else { Vec::new() }
            }
        } else {
            Vec::new()
        };

        let mut all_windows = Vec::new();
        for ep_idx in 0..cache.len() {
            let ep = cache.episode(ep_idx).expect("in bounds");
            let n = ep.num_frames;
            if n <= rollout_len {
                continue;
            }
            let c_max = n - 1 - rollout_len;
            let dones = if terminal_oversample > 1 && cache.has_dones() {
                ep.transitions.dones.as_deref()
            } else {
                None
            };
            for c_last in 0..=c_max {
                let is_term = dones.is_some_and(|d| {
                    (0..rollout_len).any(|s| d.get(c_last + s).is_some_and(|f| f.as_u8() == 1))
                });
                let term_rep = if is_term { terminal_oversample } else { 1 };
                let rare_rep = if !class_repeats.is_empty()
                    && let Some(ref ep_boxes) = episode_boxes
                {
                    let frames = &ep_boxes[ep_idx];
                    let mut best = 1usize;
                    for frame_boxes in &frames[c_last..=(c_last + rollout_len)] {
                        for b in frame_boxes {
                            if let Some(&r) = class_repeats.get(b.class_id as usize) {
                                best = best.max(r);
                            }
                        }
                    }
                    best
                } else {
                    1
                };
                let repeat = term_rep.max(rare_rep);
                if all_windows.len().checked_add(repeat).is_none_or(|tot| tot > MAX_ALL_WINDOWS) {
                    return Err(OmniError::Invalid(format!(
                        "OmniLatentSequenceLoader: expanded window count exceeds maximum {MAX_ALL_WINDOWS}"
                    )));
                }
                for _ in 0..repeat {
                    all_windows.push(LatentWindowSpec { ep: ep_idx, c_last });
                }
            }
        }
        if all_windows.is_empty() {
            return Err(OmniError::Invalid(
                "no episodes are long enough to produce any latent sequence window with the requested context/rollout"
                    .into(),
            ));
        }

        let continuous = cache.action_space().is_continuous();
        let action_dim = if continuous { cache.action_space().size() } else { 0 };
        Ok(Self {
            cache,
            episode_boxes,
            box_classes,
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

    pub(super) fn box_classes(&self) -> Option<&[String]> {
        self.box_classes.as_deref()
    }

    pub(super) fn batches_per_epoch(&self) -> usize {
        self.all_windows.len().div_ceil(self.batch_size)
    }

    pub(super) fn epoch(&self, epoch: u32) -> OmniLatentEpochIter {
        let mut specs = self.all_windows.clone();
        folo_data::Rng::derive(&[self.seed, epoch as u64, u64::MAX]).shuffle(&mut specs);
        OmniLatentEpochIter {
            cache: Arc::clone(&self.cache),
            episode_boxes: self.episode_boxes.as_ref().map(Arc::clone),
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

/// Deterministic iterator yielding collated latent [`SequenceBatch`]es (with optional per-frame
/// bounding boxes) for one epoch.
pub(super) struct OmniLatentEpochIter {
    cache: Arc<LatentEpisodeCache>,
    episode_boxes: Option<Arc<Vec<Vec<Vec<FrameBox>>>>>,
    specs: Vec<LatentWindowSpec>,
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

impl Iterator for OmniLatentEpochIter {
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

impl OmniLatentEpochIter {
    fn build_batch(&self, batch_start: usize, specs: &[LatentWindowSpec]) -> Result<SequenceBatch> {
        let b = specs.len();
        let t_len = self.context_len + self.rollout_len;
        let steps = t_len - 1;
        let c_z = self.cache.latent_channels();
        let [hz, wz] = self.cache.latent_hw();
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
        let mut frame_boxes = self.episode_boxes.as_ref().map(|_| Vec::with_capacity(b));
        let mut slot_indices = Vec::with_capacity(t_len);

        for (bi, &spec) in specs.iter().enumerate() {
            let pos = batch_start + bi;
            let flip_lr = if self.augment.flip_lr > 0.0 {
                let mut rng = folo_data::Rng::derive(&[self.seed, self.epoch as u64, pos as u64]);
                rng.chance(self.augment.flip_lr)
            } else {
                false
            };

            let ep = self.cache.episode(spec.ep).expect("in bounds");
            let src_latents: &[f32] = if flip_lr {
                ep.latents_flipped
                    .as_deref()
                    .ok_or_else(|| OmniError::Invalid("missing pre-encoded flipped latents".into()))?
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

            // Collect synchronized per-frame bounding boxes (mirroring cx when flipped).
            if let (Some(ep_boxes), Some(out_fb)) = (&self.episode_boxes, &mut frame_boxes) {
                let ep_b = &ep_boxes[spec.ep];
                let mut sample_slots = Vec::with_capacity(t_len);
                for &maybe_idx in &slot_indices {
                    let fi = maybe_idx.unwrap_or(0);
                    let mut boxes = ep_b[fi].clone();
                    if flip_lr {
                        for bx in &mut boxes {
                            bx.cx = (1.0 - bx.cx).clamp(0.0, 1.0);
                        }
                    }
                    sample_slots.push(boxes);
                }
                out_fb.push(sample_slots);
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
            frame_boxes,
        })
    }
}

/// Compute the exact 64-bit FNV-1a fingerprint covering a [`WorldVae`]'s configuration
/// (including `latent_scale`, `downsample`, `latent_channels`, `base_channels`, `groups`) and all
/// parameter values — byte-identical to [`folo_world::LatentEpisodeCache::vae_fingerprint`].
pub(super) fn vae_fingerprint(vae: &WorldVae) -> Result<u64> {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    };

    let cfg = vae.config();
    feed(&(cfg.downsample as u64).to_le_bytes());
    feed(&(cfg.latent_channels as u64).to_le_bytes());
    feed(&(cfg.base_channels as u64).to_le_bytes());
    feed(&(cfg.groups as u64).to_le_bytes());
    feed(&cfg.latent_scale.to_bits().to_le_bytes());

    let _ng = no_grad();
    for nt in vae.named_tensors() {
        feed(nt.name.as_bytes());
        feed(&[0xff]);
        let t = if nt.tensor.dtype() == DType::F32 {
            nt.tensor.clone()
        } else {
            nt.tensor.to_dtype(DType::F32)?
        };
        let cpu = if t.device().is_cpu() { t } else { t.to_device(Device::Cpu)? };
        let vals = cpu.to_vec::<f32>()?;
        feed(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            feed(&v.to_bits().to_le_bytes());
        }
    }
    Ok(h)
}

pub(super) fn auto_latent_encode_batch(vae: &WorldVae, image_size: [u32; 2]) -> usize {
    let per_frame_bytes = vae
        .config()
        .base_channels
        .max(1)
        .saturating_mul(image_size[0].max(1) as usize)
        .saturating_mul(image_size[1].max(1) as usize)
        .saturating_mul(size_of::<f32>());
    if per_frame_bytes == 0 {
        return DEFAULT_LATENT_ENCODE_BATCH;
    }
    (GPU_ENCODE_BINDING_BUDGET_BYTES / per_frame_bytes).clamp(1, DEFAULT_LATENT_ENCODE_BATCH)
}

fn prepare_frozen_vae(mut vae: WorldVae, device: Device) -> Result<WorldVae> {
    if vae.weight_dtype() != DType::F32 {
        vae.to_dtype(DType::F32)?;
    }
    if vae.device() != device {
        vae.to_device(device)?;
    }
    vae.eval();
    Ok(vae)
}

fn validate_latent_omni_vae_compat(mcfg: &OmniModelConfig, vae: &WorldVae) -> Result<()> {
    if !mcfg.latent_space {
        return Err(OmniError::Invalid(
            "OmniTrainer::new_latent requires model.latent_space = true (use OmniModelConfig::with_latent)"
                .into(),
        ));
    }
    if mcfg.latent_channels != vae.latent_channels() {
        return Err(OmniError::Invalid(format!(
            "OmniTrainer::new_latent: model.latent_channels ({}) != WorldVae latent_channels ({})",
            mcfg.latent_channels,
            vae.latent_channels()
        )));
    }
    let ds = vae.spatial_downsample();
    if mcfg.latent_downsample != ds {
        return Err(OmniError::Invalid(format!(
            "OmniTrainer::new_latent: model.latent_downsample ({}) != WorldVae spatial_downsample ({ds})",
            mcfg.latent_downsample
        )));
    }
    let [w, h] = mcfg.image_size;
    if !w.is_multiple_of(ds) || !h.is_multiple_of(ds) {
        return Err(OmniError::Invalid(format!(
            "OmniTrainer::new_latent: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
        )));
    }
    let (lw, lh) = (w / ds, h / ds);
    if lw < 32 || lh < 32 || !lw.is_multiple_of(32) || !lh.is_multiple_of(32) {
        return Err(OmniError::Invalid(format!(
            "OmniTrainer::new_latent: latent spatial size {lw}x{lh} (from {w}x{h} / {ds}) must be >= 32 and divisible by 32"
        )));
    }
    Ok(())
}

fn validate_latent_cache_compat(
    mcfg: &OmniModelConfig,
    vae: &WorldVae,
    cache: &LatentEpisodeCache,
    need_flipped: bool,
) -> Result<()> {
    if cache.is_empty() {
        return Err(OmniError::Invalid("LatentEpisodeCache has zero episodes".into()));
    }
    let expected_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
    if cache.image_size() != expected_size {
        return Err(OmniError::Invalid(format!(
            "LatentEpisodeCache image_size {:?} != model.image_size {:?}",
            cache.image_size(),
            expected_size
        )));
    }
    if cache.latent_channels() != vae.latent_channels() {
        return Err(OmniError::Invalid(format!(
            "LatentEpisodeCache latent_channels {} != WorldVae latent_channels {}",
            cache.latent_channels(),
            vae.latent_channels()
        )));
    }
    if cache.downsample() != vae.spatial_downsample() {
        return Err(OmniError::Invalid(format!(
            "LatentEpisodeCache downsample {} != WorldVae downsample {}",
            cache.downsample(),
            vae.spatial_downsample()
        )));
    }
    if cache.latent_scale().to_bits() != vae.config().latent_scale.to_bits() {
        return Err(OmniError::Invalid(format!(
            "LatentEpisodeCache latent_scale {} != WorldVae latent_scale {}",
            cache.latent_scale(),
            vae.config().latent_scale
        )));
    }
    if cache.vae_dtype() != DType::F32 {
        return Err(OmniError::Invalid(format!(
            "LatentEpisodeCache was encoded with {:?} WorldVae weights, but OmniTrainer requires an F32-encoded cache so training, validation, and resume share identical latent coordinates (convert WorldVae to DType::F32 before building LatentEpisodeCache)",
            cache.vae_dtype()
        )));
    }
    let vae_fp = vae_fingerprint(vae)?;
    if cache.vae_fingerprint() != vae_fp {
        return Err(OmniError::Invalid(
            "LatentEpisodeCache was built with a different WorldVae (config or weights fingerprint mismatch)"
                .into(),
        ));
    }
    if need_flipped && !cache.has_flipped() {
        return Err(OmniError::Invalid(
            "LatentEpisodeCache was built without flipped latents, but augment.flip_lr > 0".into(),
        ));
    }
    Ok(())
}

fn validate_val_boxes(
    vds: &dyn WorldDataset,
    mcfg: &OmniModelConfig,
    train_classes: Option<&[String]>,
) -> Result<Option<WorldBoxSidecar>> {
    let Some(val_sidecar) = vds.load_boxes()? else {
        return Ok(None);
    };
    val_sidecar.validate()?;
    validate_dataset_classes("validation world dataset", &val_sidecar.classes, mcfg)?;
    if let Some(tc) = train_classes
        && val_sidecar.classes.as_slice() != tc
    {
        return Err(OmniError::Invalid(format!(
            "validation world dataset classes {:?} do not match training world dataset classes {tc:?}",
            val_sidecar.classes
        )));
    }
    for ep in 0..vds.len() {
        let ep_id = vds.episode_id(ep);
        if let Some(frames) = val_sidecar.episodes.get(ep_id) {
            let ep_len = vds.episode_len(ep);
            if frames.len() != ep_len {
                return Err(OmniError::Invalid(format!(
                    "validation world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                    frames.len()
                )));
            }
        }
    }
    Ok(Some(val_sidecar))
}

impl OmniTrainer {
    /// Construct a fresh latent-space [`OmniTrainer`] for `Joint` (with box sidecars) or
    /// `WorldSelfSupervised` training, pre-encoding `train_ds` once through the frozen `vae`
    /// into a [`LatentEpisodeCache`].
    pub fn new_latent(
        model: FoloOmniModel,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        if !matches!(cfg.mode, OmniTrainMode::Joint | OmniTrainMode::WorldSelfSupervised) {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::new_latent requires Joint or WorldSelfSupervised mode, got {:?}",
                cfg.mode
            )));
        }
        let mcfg = model.config().clone();
        cfg.validate(&mcfg)?;
        validate_latent_omni_vae_compat(&mcfg, &vae)?;
        if cfg.augment.hsv.iter().any(|&g| g > 0.0) {
            return Err(OmniError::Invalid(
                "latent pre-encoded training does not support pixel-space HSV augmentation (set augment.hsv = [0.0, 0.0, 0.0])"
                    .into(),
            ));
        }
        validate_dataset_action_compat(&mcfg.action, train_ds.action_space())?;
        cfg.augment.validate(train_ds.action_space())?;
        if let Some(ref vds) = val_ds {
            validate_dataset_action_compat(&mcfg.action, vds.action_space())?;
            if vds.action_space() != train_ds.action_space() {
                return Err(OmniError::Invalid(format!(
                    "validation action space {:?} does not match training action space {:?}",
                    vds.action_space(),
                    train_ds.action_space()
                )));
            }
        }

        let train_boxes = if cfg.mode == OmniTrainMode::Joint {
            let Some(sidecar) = train_ds.load_boxes()? else {
                return Err(OmniError::Invalid(
                    "OmniTrainer::new_latent in Joint mode requires a bounding-box sidecar (`*_boxes.json`); use WorldSelfSupervised for unboxed datasets"
                        .into(),
                ));
            };
            sidecar.validate()?;
            validate_dataset_classes("training world dataset", &sidecar.classes, &mcfg)?;
            // Fail fast on missing/duplicate episodes or frame-count mismatches before VAE encoding.
            let mut seen_ids = HashSet::with_capacity(train_ds.len());
            for ep in 0..train_ds.len() {
                let ep_id = train_ds.episode_id(ep);
                if !seen_ids.insert(ep_id) {
                    return Err(OmniError::Invalid(format!(
                        "training world dataset contains duplicate episode id {ep_id:?}"
                    )));
                }
                let frames = sidecar.episodes.get(ep_id).ok_or_else(|| {
                    OmniError::Invalid(format!("latent training box sidecar is missing episode {ep_id:?}"))
                })?;
                let ep_len = train_ds.episode_len(ep);
                if frames.len() != ep_len {
                    return Err(OmniError::Invalid(format!(
                        "latent training box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                        frames.len()
                    )));
                }
            }
            Some(sidecar)
        } else {
            None
        };

        // Fail fast on invalid validation sidecar before pre-encoding `train_ds`.
        if cfg.mode == OmniTrainMode::Joint
            && let Some(ref vds) = val_ds
        {
            let _ =
                validate_val_boxes(vds.as_ref(), &mcfg, train_boxes.as_ref().map(|s| s.classes.as_slice()))?;
        }

        let vae = prepare_frozen_vae(vae, cfg.device)?;
        let img_size = [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32];
        let encode_batch = auto_latent_encode_batch(&vae, img_size);
        let include_flipped = cfg.augment.flip_lr > 0.0;
        let cache = Arc::new(LatentEpisodeCache::build_with_flip(
            train_ds.as_ref(),
            &vae,
            img_size,
            encode_batch,
            include_flipped,
        )?);
        Self::new_latent_from_cache(model, vae, cache, train_boxes, val_ds, cfg, run_dir)
    }

    /// Construct a fresh latent-space [`OmniTrainer`] directly from a pre-built
    /// [`LatentEpisodeCache`] and optional [`WorldBoxSidecar`] (required in `Joint` mode).
    #[allow(clippy::too_many_arguments)]
    pub fn new_latent_from_cache(
        model: FoloOmniModel,
        vae: WorldVae,
        cache: Arc<LatentEpisodeCache>,
        train_boxes: Option<WorldBoxSidecar>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        cfg: OmniTrainConfig,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        if !matches!(cfg.mode, OmniTrainMode::Joint | OmniTrainMode::WorldSelfSupervised) {
            return Err(OmniError::Invalid(format!(
                "OmniTrainer::new_latent_from_cache requires Joint or WorldSelfSupervised mode, got {:?}",
                cfg.mode
            )));
        }
        let mcfg = model.config().clone();
        cfg.validate(&mcfg)?;
        validate_latent_omni_vae_compat(&mcfg, &vae)?;
        if cfg.augment.hsv.iter().any(|&g| g > 0.0) {
            return Err(OmniError::Invalid(
                "latent pre-encoded training does not support pixel-space HSV augmentation (set augment.hsv = [0.0, 0.0, 0.0])"
                    .into(),
            ));
        }
        validate_dataset_action_compat(&mcfg.action, cache.action_space())?;
        cfg.augment.validate(cache.action_space())?;
        validate_latent_cache_compat(&mcfg, &vae, &cache, cfg.augment.flip_lr > 0.0)?;

        if let Some(ref vds) = val_ds {
            validate_dataset_action_compat(&mcfg.action, vds.action_space())?;
            if vds.action_space() != cache.action_space() {
                return Err(OmniError::Invalid(format!(
                    "validation action space {:?} does not match training action space {:?}",
                    vds.action_space(),
                    cache.action_space()
                )));
            }
        }

        let train_boxes = if cfg.mode == OmniTrainMode::Joint {
            let Some(sidecar) = train_boxes else {
                return Err(OmniError::Invalid(
                    "OmniTrainer::new_latent_from_cache in Joint mode requires a WorldBoxSidecar".into(),
                ));
            };
            sidecar.validate()?;
            validate_dataset_classes("training world dataset", &sidecar.classes, &mcfg)?;
            Some(sidecar)
        } else {
            None
        };

        let val_boxes = if cfg.mode == OmniTrainMode::Joint
            && let Some(ref vds) = val_ds
        {
            validate_val_boxes(vds.as_ref(), &mcfg, train_boxes.as_ref().map(|s| s.classes.as_slice()))?
        } else {
            None
        };

        let vae = prepare_frozen_vae(vae, cfg.device)?;
        let has_rewards = cache.has_rewards();
        let has_dones = cache.has_dones();
        let action_space = cache.action_space().clone();

        let effective_oversample =
            if mcfg.predict_reward_done && has_dones { cfg.terminal_oversample } else { 1 };
        let effective_rare_oversample =
            if cfg.mode == OmniTrainMode::Joint { cfg.rare_class_oversample } else { 1 };
        let prefix_offset =
            if cfg.bptt_steps == 1 && cfg.self_forcing_prob > 0.0 { cfg.self_forcing_steps } else { 0 };
        let loader_context_len = mcfg.context_len.checked_add(prefix_offset).ok_or_else(|| {
            OmniError::Invalid(format!(
                "context_len ({}) + self_forcing_steps ({prefix_offset}) overflows usize",
                mcfg.context_len
            ))
        })?;
        let loader = OmniLatentSequenceLoader::new(
            cache,
            train_boxes.as_ref(),
            cfg.batch_size,
            loader_context_len,
            cfg.bptt_steps,
            effective_oversample,
            effective_rare_oversample,
            cfg.augment.clone(),
            cfg.seed,
        )?;
        let source = TrainDataSource::LatentWorld {
            loader,
            loader_prefix_offset: prefix_offset,
            has_rewards,
            has_dones,
            val_ds,
            val_boxes,
        };
        Self::finish_construct(model, Some(vae), cfg, Some(action_space), source, run_dir)
    }

    /// Resume a saved latent-space `Joint` or `WorldSelfSupervised` checkpoint using the
    /// [`OmniTrainConfig`] embedded inside the checkpoint.
    pub fn resume_latent(
        checkpoint_path: impl AsRef<Path>,
        vae: WorldVae,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (_meta, saved_cfg) = inspect_omni_checkpoint(&checkpoint_path)?;
        Self::resume_latent_with_config(checkpoint_path, vae, saved_cfg, train_ds, val_ds, run_dir)
    }

    /// Resume a saved latent-space `Joint` or `WorldSelfSupervised` checkpoint with an explicit
    /// [`OmniTrainConfig`] override.
    pub fn resume_latent_with_config(
        checkpoint_path: impl AsRef<Path>,
        vae: WorldVae,
        cfg: OmniTrainConfig,
        train_ds: Arc<dyn WorldDataset>,
        val_ds: Option<Arc<dyn WorldDataset>>,
        run_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (ckpt_meta, _saved_cfg, saved_vae_fp, saved_vae_scale) =
            inspect_omni_checkpoint_vae_meta(&checkpoint_path)?;
        if !ckpt_meta.model.latent_space {
            return Err(OmniError::Invalid(
                "checkpoint is a pixel-space omni model; use OmniTrainer::resume instead of resume_latent"
                    .into(),
            ));
        }
        // Fail fast on missing or mismatched WorldVae metadata before pre-encoding `train_ds`.
        let Some(saved_fp) = saved_vae_fp else {
            return Err(OmniError::Invalid(
                "cannot resume_latent: checkpoint is missing folo.omni.vae_fingerprint metadata".into(),
            ));
        };
        if let Some(saved_scale) = saved_vae_scale
            && vae.config().latent_scale.to_bits() != saved_scale.to_bits()
        {
            return Err(OmniError::Invalid(format!(
                "cannot resume_latent: WorldVae latent_scale {} does not match checkpoint latent_scale {saved_scale}",
                vae.config().latent_scale
            )));
        }
        let cur_fp = vae_fingerprint(&vae)?;
        if cur_fp != saved_fp {
            return Err(OmniError::Invalid(
                "cannot resume_latent: WorldVae config (including latent_scale) or weights do not match checkpoint"
                    .into(),
            ));
        }
        let model = FoloOmniModel::new(ckpt_meta.model.clone(), &mut Rng::seed(0))?;
        let train_space = train_ds.action_space().clone();
        let mut trainer = Self::new_latent(model, vae, train_ds, val_ds, cfg, run_dir)?;
        trainer.restore_from_checkpoint(&checkpoint_path, Some(&train_space))?;
        Ok(trainer)
    }

    /// Consume this latent-space trainer and return an eval-mode [`LatentOmniModel`] carrying the
    /// best-epoch weights paired with the owned frozen [`WorldVae`].
    pub fn into_best_latent_model(mut self) -> Result<LatentOmniModel> {
        let Some(mut vae) = self.vae.take() else {
            return Err(OmniError::Invalid(
                "into_best_latent_model requires a latent-space OmniTrainer constructed via OmniTrainer::new_latent"
                    .into(),
            ));
        };
        let best_omni = self.into_best_model()?;
        if vae.weight_dtype() != best_omni.weight_dtype() {
            vae.to_dtype(best_omni.weight_dtype())?;
        }
        if vae.device() != best_omni.device() {
            vae.to_device(best_omni.device())?;
        }
        vae.eval();
        LatentOmniModel::new(best_omni, vae)
    }

    /// Borrow the pre-encoded [`LatentEpisodeCache`] when training in latent space.
    pub fn latent_cache(&self) -> Option<&Arc<LatentEpisodeCache>> {
        match &self.source {
            TrainDataSource::LatentWorld { loader, .. } => Some(loader.cache()),
            _ => None,
        }
    }

    /// Borrow the frozen [`WorldVae`] codec when training in latent space.
    pub fn vae(&self) -> Option<&WorldVae> {
        self.vae.as_ref()
    }
}
