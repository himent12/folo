//! Deterministic sequence batch loader slicing windows directly out of a [`LatentEpisodeCache`].

use std::collections::HashSet;
use std::sync::Arc;

use folo_data::world::{
    FlipActionMap, FrameBox, SequenceAugmentConfig, SequenceBatch, WindowMeta, WorldBoxSidecar,
};

use super::LatentEpisodeCache;
use crate::error::{Result, WorldError};

const MAX_ALL_WINDOWS: usize = 16_000_000;

#[derive(Clone, Copy, Debug)]
struct WindowSpec {
    ep: usize,
    c_last: usize,
}

/// Sampling options for cached, stride-one latent sequences.
#[derive(Clone)]
pub struct LatentLoaderConfig {
    /// Maximum number of windows per batch.
    pub batch_size: usize,
    /// Context frame count including any self-forcing prefix.
    pub context_len: usize,
    /// Number of supervised transitions.
    pub rollout_len: usize,
    /// Shuffle and horizontal flip seed.
    pub seed: u64,
    /// Flip probability and action remapping.
    pub augment: SequenceAugmentConfig,
    /// Multiplier for a window containing a terminal transition.
    pub terminal_oversample: usize,
    /// Upper bound on the multiplier for a window containing a rare class.
    pub rare_class_oversample: usize,
}

type EpisodeBoxes = Vec<Vec<Vec<FrameBox>>>;

/// Deterministic sequence batch loader slicing windows directly out of a [`LatentEpisodeCache`].
pub struct LatentSequenceLoader {
    episode_boxes: Option<Arc<EpisodeBoxes>>,
    box_classes: Option<Vec<String>>,
    cache: Arc<LatentEpisodeCache>,
    all_windows: Vec<WindowSpec>,
    params: LatentLoaderConfig,
}

/// Align each sidecar entry to one episode and check its frame count.
pub fn validate_sidecar_episodes<'a, I>(
    sidecar: &'a WorldBoxSidecar,
    episodes: I,
    dup_label: &str,
) -> Result<Vec<&'a Vec<Vec<FrameBox>>>>
where
    I: IntoIterator<Item = (&'a str, usize)>,
{
    let mut seen_ids = HashSet::new();
    let mut aligned = Vec::new();
    for (ep_id, ep_len) in episodes {
        invalid_if!(!seen_ids.insert(ep_id), "{dup_label} contains duplicate episode id {ep_id:?}");
        let frames = sidecar.episodes.get(ep_id).ok_or_else(|| {
            WorldError::Invalid(format!("latent training box sidecar is missing episode {ep_id:?}"))
        })?;
        invalid_if!(
            frames.len() != ep_len,
            "latent training box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
            frames.len()
        );
        aligned.push(frames);
    }
    Ok(aligned)
}

// Count each labeled frame once, before expanding terminal or rare-class windows.
fn class_repeats(
    cache: &LatentEpisodeCache,
    boxes: &[Vec<Vec<FrameBox>>],
    classes: usize,
    rollout: usize,
    limit: usize,
) -> Vec<usize> {
    if limit <= 1 || classes <= 1 {
        return Vec::new();
    }
    let mut counts = vec![0u64; classes];
    for (ep, frames) in cache.episodes.iter().zip(boxes) {
        if ep.num_frames <= rollout {
            continue;
        }
        for b in frames.iter().flatten() {
            if let Some(count) = counts.get_mut(b.class_id as usize) {
                *count = count.saturating_add(1);
            }
        }
    }
    let max_count = counts.iter().copied().max().unwrap_or(0);
    if max_count == 0 {
        return Vec::new();
    }
    let repeats: Vec<_> = counts
        .into_iter()
        .map(|n| max_count.checked_div(n).map_or(1, |q| q.clamp(1, limit as u64) as usize))
        .collect();
    if repeats.iter().any(|&r| r > 1) { repeats } else { Vec::new() }
}

impl LatentSequenceLoader {
    /// Prepare a deterministic window table, optionally aligning per-frame labels.
    /// The caller name identifies the training entry point in configuration errors.
    pub fn new(
        cache: Arc<LatentEpisodeCache>,
        params: LatentLoaderConfig,
        sidecar: Option<&WorldBoxSidecar>,
        caller: &'static str,
    ) -> Result<Self> {
        let LatentLoaderConfig {
            batch_size,
            context_len,
            rollout_len,
            terminal_oversample,
            rare_class_oversample,
            ..
        } = params;
        invalid_if!(
            batch_size == 0 || context_len == 0 || rollout_len == 0,
            "{caller}: batch_size, context_len, and rollout_len must be >= 1"
        );
        let t_len = context_len
            .checked_add(rollout_len)
            .ok_or_else(|| WorldError::Invalid(format!("{caller}: context_len + rollout_len overflow")))?;
        let batch_bytes = batch_size
            .checked_mul(t_len)
            .and_then(|n| n.checked_mul(cache.frame_elems()))
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| WorldError::Invalid(format!("{caller}: batch frame allocation overflow")))?;
        invalid_if!(batch_bytes > isize::MAX as usize, "{caller}: batch frame allocation exceeds isize::MAX");

        let (episode_boxes, box_classes, repeats) = if let Some(sidecar) = sidecar {
            let aligned = validate_sidecar_episodes(
                sidecar,
                cache.episodes.iter().map(|ep| (ep.id.as_str(), ep.num_frames)),
                "latent training cache",
            )?;
            let boxes: EpisodeBoxes = aligned.into_iter().cloned().collect();
            let repeats =
                class_repeats(&cache, &boxes, sidecar.classes.len(), rollout_len, rare_class_oversample);
            (Some(Arc::new(boxes)), Some(sidecar.classes.clone()), repeats)
        } else {
            (None, None, Vec::new())
        };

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
                let mut repeat = if is_term { terminal_oversample } else { 1 };
                if !repeats.is_empty()
                    && let Some(boxes) = &episode_boxes
                {
                    for b in boxes[ep_idx][c_last..=c_last + rollout_len].iter().flatten() {
                        if let Some(&n) = repeats.get(b.class_id as usize) {
                            repeat = repeat.max(n);
                        }
                    }
                }
                invalid_if!(
                    all_windows.len().checked_add(repeat).is_none_or(|tot| tot > MAX_ALL_WINDOWS),
                    "{caller}: expanded window count exceeds maximum {MAX_ALL_WINDOWS}"
                );
                for _ in 0..repeat {
                    all_windows.push(WindowSpec { ep: ep_idx, c_last });
                }
            }
        }
        invalid_if!(
            all_windows.is_empty(),
            "no episodes are long enough to produce any latent sequence window with the requested context/rollout"
        );

        Ok(Self { cache, episode_boxes, box_classes, all_windows, params })
    }

    /// Names of the classes in the optional sidecar.
    pub fn box_classes(&self) -> Option<&[String]> {
        self.box_classes.as_deref()
    }

    /// The shared encoded frames and transitions.
    pub fn cache(&self) -> &Arc<LatentEpisodeCache> {
        &self.cache
    }

    /// Number of batches including the final partial batch.
    pub fn batches_per_epoch(&self) -> usize {
        self.all_windows.len().div_ceil(self.params.batch_size)
    }

    /// Shuffle and stream the windows for this epoch.
    pub fn epoch(&self, epoch: u32) -> LatentEpochIter {
        let mut specs = self.all_windows.clone();
        folo_data::Rng::derive(&[self.params.seed, epoch as u64, u64::MAX]).shuffle(&mut specs);
        LatentEpochIter {
            episode_boxes: self.episode_boxes.clone(),
            cache: Arc::clone(&self.cache),
            specs,
            params: self.params.clone(),
            epoch,
            cursor: 0,
        }
    }
}

/// Deterministic iterator yielding collated latent [`SequenceBatch`]es for one epoch.
pub struct LatentEpochIter {
    episode_boxes: Option<Arc<EpisodeBoxes>>,
    cache: Arc<LatentEpisodeCache>,
    specs: Vec<WindowSpec>,
    params: LatentLoaderConfig,
    epoch: u32,
    cursor: usize,
}

impl Iterator for LatentEpochIter {
    type Item = Result<SequenceBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.specs.len() {
            return None;
        }
        let start = self.cursor;
        let end = (start + self.params.batch_size).min(self.specs.len());
        self.cursor = end;
        Some(self.build_batch(start, &self.specs[start..end]))
    }
}

impl LatentEpochIter {
    fn build_batch(&self, batch_start: usize, specs: &[WindowSpec]) -> Result<SequenceBatch> {
        let p = &self.params;
        let continuous = self.cache.action_space.is_continuous();
        let action_dim = if continuous { self.cache.action_space.size() } else { 0 };
        let b = specs.len();
        let t_len = p.context_len + p.rollout_len;
        let steps = t_len - 1;
        let c_z = self.cache.latent_channels;
        let [hz, wz] = self.cache.latent_hw;
        let frame_elems = self.cache.frame_elems();
        let ctx_off = p.context_len - 1;
        let flip_map = p.augment.flip_action_map.as_ref();

        let mut frames = Vec::with_capacity(b * t_len * frame_elems);
        let mut actions_discrete = if continuous { Vec::new() } else { vec![0u32; b * steps] };
        let mut actions_continuous =
            if continuous { vec![0.0f32; b * steps * action_dim] } else { Vec::new() };
        let mut rewards = vec![0.0f32; b * steps];
        let mut dones = vec![0u8; b * steps];
        let mut frame_mask = vec![0u8; b * t_len];
        let mut step_mask = vec![0u8; b * steps];
        let mut meta = Vec::with_capacity(b);
        let mut frame_boxes = self.episode_boxes.as_ref().map(|_| Vec::with_capacity(b));

        for (bi, &spec) in specs.iter().enumerate() {
            let pos = batch_start + bi;
            let flip_lr = p.augment.flip_lr > 0.0
                && folo_data::Rng::derive(&[p.seed, self.epoch as u64, pos as u64]).chance(p.augment.flip_lr);

            let ep = &self.cache.episodes[spec.ep];
            let src_latents: &[f32] = if flip_lr {
                ep.latents_flipped
                    .as_deref()
                    .ok_or_else(|| WorldError::Invalid("missing pre-encoded flipped latents".into()))?
            } else {
                &ep.latents
            };

            // Only the prefix is padded. All remaining frames are contiguous at stride one.
            let padded_prefix = ctx_off.saturating_sub(spec.c_last);
            let start_frame = spec.c_last.saturating_sub(ctx_off);
            let end_frame = spec.c_last + p.rollout_len + 1;
            let fm_base = bi * t_len;
            frame_mask[fm_base + padded_prefix..fm_base + t_len].fill(1);
            for _ in 0..padded_prefix {
                frames.extend_from_slice(&src_latents[..frame_elems]);
            }
            frames.extend_from_slice(&src_latents[start_frame * frame_elems..end_frame * frame_elems]);

            // Collect synchronized per-frame bounding boxes (mirroring cx when flipped).
            if let (Some(ep_boxes), Some(out_fb)) = (&self.episode_boxes, &mut frame_boxes) {
                let ep_b = &ep_boxes[spec.ep];
                let mut sample_slots = Vec::with_capacity(t_len);
                for fi in std::iter::repeat_n(0, padded_prefix).chain(start_frame..end_frame) {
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

            // Padded steps keep zero actions, rewards, done flags and masks.
            let step_base = bi * steps + padded_prefix;
            for (k, f_src) in (start_frame..end_frame - 1).enumerate() {
                let out_idx = step_base + k;
                step_mask[out_idx] = 1;
                if continuous {
                    let a_src = f_src * action_dim;
                    let a_dst = out_idx * action_dim;
                    let dst = &mut actions_continuous[a_dst..a_dst + action_dim];
                    dst.copy_from_slice(&ep.transitions.actions_continuous[a_src..a_src + action_dim]);
                    if flip_lr && let Some(FlipActionMap::ContinuousNegate { dims }) = flip_map {
                        for &d in dims {
                            if let Some(v) = dst.get_mut(d) {
                                *v = -*v;
                            }
                        }
                    }
                } else {
                    let raw_a = ep.transitions.actions_discrete[f_src];
                    actions_discrete[out_idx] = match (flip_lr, flip_map) {
                        (true, Some(FlipActionMap::Discrete { perm })) => {
                            perm.get(raw_a as usize).copied().unwrap_or(raw_a)
                        }
                        _ => raw_a,
                    };
                }
                if let Some(ref r) = ep.transitions.rewards {
                    rewards[out_idx] = r[f_src];
                }
                if let Some(ref d) = ep.transitions.dones {
                    dones[out_idx] = d[f_src].as_u8();
                }
            }

            meta.push(WindowMeta {
                episode_index: spec.ep,
                episode_id: ep.id.clone(),
                start_frame,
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
            action_dim,
            rewards,
            dones,
            frame_mask,
            step_mask,
            meta,
            frame_boxes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_core::rng::Rng;
    use folo_data::dataset::Split;
    use folo_data::world::{
        Action, EnvConfig, EpisodeTransitions, InMemoryEpisode, InMemoryWorldDataset, create_env,
    };

    use crate::vae::{WorldVae, WorldVaeConfig};

    #[test]
    fn latent_loader_flip_lr_one_selects_flipped_latents_and_remaps_actions() {
        let mut env = create_env(
            "drive",
            EnvConfig { resolution: [32, 32], max_steps: 6, continuous: Some(true), ..EnvConfig::default() },
        )
        .unwrap();
        let mut frames = Vec::new();
        let mut actions_continuous = Vec::new();
        let r0 = env.reset(7);
        frames.push(r0.frame);
        for step in 0..5 {
            let a = [0.6f32, 0.25f32 + step as f32 * 0.05];
            let out = env.step(&Action::Continuous(a.to_vec()));
            frames.push(out.frame);
            actions_continuous.extend_from_slice(&a);
        }
        let ds = InMemoryWorldDataset {
            split: Split::Train,
            action_space: env.action_space(),
            fps: env.fps(),
            resolution: [32, 32],
            has_rewards: false,
            has_dones: false,
            episodes: vec![InMemoryEpisode {
                id: "ep0".into(),
                frames,
                transitions: EpisodeTransitions {
                    actions_discrete: Vec::new(),
                    actions_continuous,
                    rewards: None,
                    dones: None,
                },
                meta_json: None,
            }],
        };
        let mut rng = Rng::seed(99);
        let vae =
            WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut rng).unwrap();
        let cache = Arc::new(LatentEpisodeCache::build_with_flip(&ds, &vae, [32, 32], 4, true).unwrap());
        let aug = SequenceAugmentConfig {
            flip_lr: 1.0,
            flip_action_map: Some(FlipActionMap::ContinuousNegate { dims: vec![0] }),
            ..SequenceAugmentConfig::default()
        };
        let cfg = LatentLoaderConfig {
            batch_size: 2,
            context_len: 2,
            rollout_len: 1,
            terminal_oversample: 1,
            rare_class_oversample: 1,
            augment: aug,
            seed: 123,
        };
        let loader =
            LatentSequenceLoader::new(cache.clone(), cfg.clone(), None, "LatentSequenceLoader").unwrap();
        let batch = loader.epoch(0).next().unwrap().unwrap();
        // Verify selected latent slice equals pre-encoded flipped slice (and differs from unflipped),
        // and continuous dim 0 was negated while dim 1 stayed positive.
        let frame_elems = cache.frame_elems();
        let m0 = &batch.meta[0];
        let expected_flipped = cache.flipped_frame_slice(m0.episode_index, m0.start_frame).unwrap();
        let slot_offset = m0.padded_prefix * frame_elems;
        assert_eq!(&batch.frames[slot_offset..slot_offset + frame_elems], expected_flipped);
        let act_base = m0.padded_prefix * 2;
        assert!(batch.actions_continuous[act_base] < 0.0, "steer dim 0 must be negated on flip_lr=1.0");
        assert!(batch.actions_continuous[act_base + 1] > 0.0, "throttle dim 1 must stay unchanged");

        assert!(batch.frame_boxes.is_none());

        // Only frame zero has the rare class. Its window repeats three times. The padded
        // slot must repeat the flipped box as well as the latent, without adding a transition.
        let mut boxes = vec![vec![FrameBox::from_array([0., 0.25, 0.5, 0.1, 0.1])]; 6];
        boxes[0] = vec![FrameBox::from_array([1., 0.125, 0.5, 0.1, 0.1])];
        let labels = WorldBoxSidecar {
            classes: vec!["common".into(), "rare".into()],
            episodes: [("ep0".into(), boxes)].into(),
        };
        let cfg = LatentLoaderConfig { batch_size: 8, rare_class_oversample: 3, ..cfg };
        let labeled =
            LatentSequenceLoader::new(cache, cfg, Some(&labels), "OmniLatentSequenceLoader").unwrap();
        let batch = labeled.epoch(0).next().unwrap().unwrap();
        assert_eq!(batch.shape[0], 7);
        let slots = batch.frame_boxes.unwrap();
        let mut padded = 0;
        for (i, row) in batch.meta.iter().enumerate() {
            if row.padded_prefix == 1 {
                padded += 1;
                assert_eq!(slots[i][0], slots[i][1]);
                assert_eq!((slots[i][0][0].cx, slots[i][2][0].cx), (0.875, 0.75));
                assert_eq!(batch.frame_mask[3 * i..3 * i + 3], [0, 1, 1]);
                assert_eq!(batch.step_mask[2 * i..2 * i + 2], [0, 1]);
            }
        }
        assert_eq!(padded, 3);
    }
}
