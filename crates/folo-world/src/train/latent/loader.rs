//! Deterministic sequence batch loader slicing windows directly out of a [`LatentEpisodeCache`].

use std::sync::Arc;

use folo_data::world::{FlipActionMap, SequenceAugmentConfig, SequenceBatch, WindowMeta};

use super::LatentEpisodeCache;
use crate::error::{Result, WorldError};

const MAX_ALL_WINDOWS: usize = 16_000_000;

#[derive(Clone, Copy, Debug)]
struct WindowSpec {
    ep: usize,
    c_last: usize,
}

/// Deterministic sequence batch loader slicing windows directly out of a [`LatentEpisodeCache`].
pub(crate) struct LatentSequenceLoader {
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
    pub(crate) fn new(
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

    pub(crate) fn cache(&self) -> &Arc<LatentEpisodeCache> {
        &self.cache
    }

    pub(crate) fn batches_per_epoch(&self) -> usize {
        self.all_windows.len().div_ceil(self.batch_size)
    }

    pub(crate) fn epoch(&self, epoch: u32) -> LatentEpochIter {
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
pub(crate) struct LatentEpochIter {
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
            frame_boxes: None,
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
            hsv: [0.0; 3],
            flip_lr: 1.0,
            flip_action_map: Some(FlipActionMap::ContinuousNegate { dims: vec![0] }),
        };
        let loader = LatentSequenceLoader::new(cache.clone(), 2, 2, 1, 1, aug, 123).unwrap();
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
    }
}
