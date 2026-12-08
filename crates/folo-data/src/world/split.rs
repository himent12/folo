//! Deterministic episode-level splitting for world datasets (never splits frames of one episode across splits).

use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::rng::Rng;
use crate::world::boxes::{WorldBoxSidecar, save_world_boxes};
use crate::world::dataset::{LoadedWorldDataset, WorldDataset};
use crate::world::manifest::{FrameCodec, WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage};
use crate::world::shard::{EpisodeWrite, FepHeader, FepWriter, encode_frame};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Configuration for [`split_episode_indices`] and [`split_world_dataset`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldSplitConfig {
    /// Fraction of episodes assigned to `train`.
    pub train_ratio: f32,
    /// Fraction of episodes assigned to `val`.
    pub val_ratio: f32,
    /// Fraction of episodes assigned to `test`.
    pub test_ratio: f32,
    /// Deterministic shuffle seed.
    pub seed: u64,
}

impl Default for WorldSplitConfig {
    fn default() -> Self {
        WorldSplitConfig { train_ratio: 0.8, val_ratio: 0.2, test_ratio: 0.0, seed: 0 }
    }
}

impl WorldSplitConfig {
    /// Validates split ratios.
    pub fn validate(&self) -> Result<()> {
        for (name, r) in [
            ("train_ratio", self.train_ratio),
            ("val_ratio", self.val_ratio),
            ("test_ratio", self.test_ratio),
        ] {
            if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                return Err(DataError::Config(format!("{name} must be in [0, 1], got {r}")));
            }
        }
        let sum = self.train_ratio + self.val_ratio + self.test_ratio;
        if (sum - 1.0).abs() > 1e-4 {
            return Err(DataError::Config(format!("split ratios must sum to 1.0, got {sum}")));
        }
        Ok(())
    }
}

/// Partitioned 0-based episode indices.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldSplitIndices {
    /// Training episode indices.
    pub train: Vec<usize>,
    /// Validation episode indices.
    pub val: Vec<usize>,
    /// Test episode indices.
    pub test: Vec<usize>,
}

/// Deterministically partitions `0..num_episodes` into train / val / test without splitting any episode.
pub fn split_episode_indices(num_episodes: usize, cfg: &WorldSplitConfig) -> Result<WorldSplitIndices> {
    cfg.validate()?;
    let mut order: Vec<usize> = (0..num_episodes).collect();
    Rng::new(cfg.seed).shuffle(&mut order);

    let n_test = if cfg.test_ratio > 0.0 {
        ((num_episodes as f64 * cfg.test_ratio as f64).round() as usize).min(num_episodes)
    } else {
        0
    };
    let rem = num_episodes - n_test;
    let n_val = if cfg.val_ratio > 0.0 {
        ((num_episodes as f64 * cfg.val_ratio as f64).round() as usize).min(rem)
    } else {
        0
    };
    let n_train = num_episodes - n_test - n_val;

    let train = order[..n_train].to_vec();
    let val = order[n_train..n_train + n_val].to_vec();
    let test = order[n_train + n_val..].to_vec();
    Ok(WorldSplitIndices { train, val, test })
}

/// Pools all episodes of `ds`, re-splits them deterministically at the episode level according to `cfg`,
/// and writes a packed `.fep` dataset into `out_dir` using [`crate::unfinished::claim`].
pub fn split_world_dataset(
    ds: &LoadedWorldDataset,
    out_dir: &Path,
    cfg: &WorldSplitConfig,
    codec: FrameCodec,
    jpeg_quality: u8,
    max_shard_bytes: Option<u64>,
) -> Result<WorldManifest> {
    cfg.validate()?;
    let mut pool: Vec<(Split, usize)> = Vec::new();
    for s in Split::ALL {
        for ep in 0..ds.split(s).len() {
            pool.push((s, ep));
        }
    }
    if pool.is_empty() {
        return Err(DataError::Config("cannot split an empty world dataset".into()));
    }

    // Load and validate any existing `<split>_boxes.json` sidecars upfront before claiming `out_dir`.
    let mut src_sidecars: [Option<WorldBoxSidecar>; 3] = [None, None, None];
    let mut any_boxes = false;
    let mut non_empty_splits = Vec::new();
    for s in Split::ALL {
        if !ds.split(s).is_empty() {
            non_empty_splits.push(s);
            if let Some(sc) = ds.split(s).load_boxes()? {
                any_boxes = true;
                src_sidecars[s as usize] = Some(sc);
            }
        }
    }
    let shared_box_classes: Option<Vec<String>> = if any_boxes {
        let mut classes: Option<Vec<String>> = None;
        for &s in &non_empty_splits {
            let sc = src_sidecars[s as usize].as_ref().ok_or_else(|| {
                DataError::Format(format!(
                    "cannot split world dataset with partial box sidecars: split {s:?} is missing {s}_boxes.json"
                ))
            })?;
            match &classes {
                None => classes = Some(sc.classes.clone()),
                Some(cls) if *cls != sc.classes => {
                    return Err(DataError::Format(format!(
                        "world box sidecar classes in split {s:?} ({:?}) do not match {:?}",
                        sc.classes, cls
                    )));
                }
                Some(_) => {}
            }
        }
        let mut seen_ids = HashSet::with_capacity(pool.len());
        for &(src_split, ep) in &pool {
            let src = ds.split(src_split);
            let ep_id = src.episode_id(ep);
            if !seen_ids.insert(ep_id) {
                return Err(DataError::Format(format!(
                    "cannot split box-annotated world dataset with duplicate episode id {ep_id:?}"
                )));
            }
            let sc = src_sidecars[src_split as usize].as_ref().expect("checked");
            let frames = sc.episodes.get(ep_id).ok_or_else(|| {
                DataError::Format(format!(
                    "world box sidecar for split {src_split:?} is missing episode {ep_id:?}"
                ))
            })?;
            let ep_len = src.episode_len(ep);
            if frames.len() != ep_len {
                return Err(DataError::Format(format!(
                    "world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                    frames.len()
                )));
            }
        }
        classes
    } else {
        None
    };

    let indices = split_episode_indices(pool.len(), cfg)?;
    let claim = crate::unfinished::claim(out_dir)?;
    let shards_dir = claim.dir().join("shards");
    std::fs::create_dir_all(&shards_dir).map_err(|e| DataError::io(&shards_dir, e))?;

    let max_bytes = max_shard_bytes.unwrap_or(256 * 1024 * 1024).max(1);
    let mut splits = WorldSplits::default();

    for (split, idxs) in
        [(Split::Train, &indices.train), (Split::Val, &indices.val), (Split::Test, &indices.test)]
    {
        if idxs.is_empty() {
            continue;
        }
        let mut shard_idx = 0usize;
        let mut writer: Option<FepWriter<_>> = None;
        let mut out_boxes = shared_box_classes.as_ref().map(|_| BTreeMap::new());
        for &pool_i in idxs {
            let (src_split, ep) = pool[pool_i];
            let src = ds.split(src_split);
            if writer.as_ref().is_some_and(|w| w.bytes_written() >= max_bytes && w.episode_count() > 0) {
                writer.take().expect("checked").finish()?;
                shard_idx += 1;
            }
            if writer.is_none() {
                let rel = format!("shards/{split}-{shard_idx:04}.fep");
                splits.paths_mut(split).push(rel.clone());
                let hdr = FepHeader {
                    version: 1,
                    has_rewards: ds.manifest.has_rewards,
                    has_dones: ds.manifest.has_dones,
                    continuous_actions: ds.manifest.action_space.is_continuous(),
                    codec,
                    action_dim: ds.manifest.action_space.size() as u32,
                    width: ds.manifest.resolution[0],
                    height: ds.manifest.resolution[1],
                    fps: ds.manifest.fps,
                    episode_count: 0,
                    index_offset: 64,
                    payload_hash: 0,
                };
                writer = Some(FepWriter::create(&claim.dir().join(&rel), hdr)?);
            }
            let n = src.episode_len(ep);
            let res = src.episode_resolution(ep);
            let mut frames = Vec::with_capacity(n);
            for f in 0..n {
                let img = src.get_frame(ep, f)?;
                frames.push(encode_frame(&img, codec, jpeg_quality)?);
            }
            let tr = src.get_transitions(ep)?;
            let meta = src.get_meta_json(ep)?;
            let ep_id = src.episode_id(ep);
            let ep_write = EpisodeWrite {
                id: ep_id,
                width: res[0],
                height: res[1],
                frames: &frames,
                actions_discrete: &tr.actions_discrete,
                actions_continuous: &tr.actions_continuous,
                rewards: tr.rewards.as_deref(),
                dones: tr.dones.as_deref(),
                meta_json: meta.as_deref(),
            };
            writer.as_mut().expect("opened").write_episode(&ep_write)?;
            if let Some(ref mut map) = out_boxes {
                let sc = src_sidecars[src_split as usize].as_ref().expect("validated");
                map.insert(ep_id.to_string(), sc.episodes[ep_id].clone());
            }
        }
        if let Some(w) = writer {
            w.finish()?;
        }
        if let (Some(classes), Some(episodes)) = (&shared_box_classes, out_boxes) {
            let sidecar = WorldBoxSidecar { classes: classes.clone(), episodes };
            save_world_boxes(claim.dir(), split.as_str(), &sidecar)?;
        }
    }

    let manifest = WorldManifest {
        format_version: ds.manifest.format_version,
        storage: WorldStorage::Packed,
        codec,
        fps: ds.manifest.fps,
        resolution: ds.manifest.resolution,
        environment: ds.manifest.environment.clone(),
        seed: ds.manifest.seed,
        action_space: ds.manifest.action_space.clone(),
        has_rewards: ds.manifest.has_rewards,
        has_dones: ds.manifest.has_dones,
        splits,
    };
    manifest.write_to(&claim.dir().join(WORLD_MANIFEST_FILE))?;
    claim.finish()?;
    Ok(manifest)
}
