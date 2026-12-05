//! Shared writer for world dataset importers (supports both `.fep` packed shards and loose `frames/`).

use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::image::{probe_size, read_image};
use crate::world::augment::resize_frame;
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::flip::infer_flip_action_map;
use crate::world::import::{WorldImportConfig, WorldImportReport};
use crate::world::manifest::{
    WORLD_FORMAT_VERSION, WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage,
};
use crate::world::shard::{EpisodeWrite, FepHeader, FepWriter, encode_frame};
use crate::world::split::{WorldSplitConfig, split_episode_indices};
use crate::world::types::ActionSpace;
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// One fully aligned episode ready to be encoded and written into a FOLO world dataset.
#[derive(Clone, Debug)]
pub(crate) struct StagedEpisode {
    pub(crate) id: String,
    pub(crate) frame_paths: Vec<PathBuf>,
    pub(crate) transitions: EpisodeTransitions,
    pub(crate) meta_json: Option<String>,
}

/// Validates that all episode IDs are safe path segments and unique (case-insensitively) across the dataset.
pub(crate) fn validate_episode_ids(episodes: &[StagedEpisode]) -> Result<()> {
    let mut seen: HashMap<String, &str> = HashMap::with_capacity(episodes.len());
    for ep in episodes {
        if ep.id.is_empty()
            || ep.id == "."
            || ep.id == ".."
            || ep.id.contains('/')
            || ep.id.contains('\\')
            || ep.id.contains('\0')
        {
            return Err(DataError::Format(format!("invalid episode id {:?}", ep.id)));
        }
        let key = ep.id.to_ascii_lowercase();
        if let Some(prev) = seen.insert(key, ep.id.as_str()) {
            if prev == ep.id {
                return Err(DataError::Format(format!(
                    "duplicate episode id {:?} in imported dataset",
                    ep.id
                )));
            }
            return Err(DataError::Format(format!(
                "case-colliding episode ids {:?} and {:?} in imported dataset",
                prev, ep.id
            )));
        }
    }
    Ok(())
}

/// Sanitizes an arbitrary string into a safe single-segment episode identifier.
pub(crate) fn sanitize_episode_id(raw: &str, fallback_idx: usize) -> String {
    let trimmed = raw.trim();
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let out = out.trim_matches('.').to_string();
    if out.is_empty() { format!("ep_{fallback_idx:06}") } else { out }
}

fn load_and_encode_episode_frames(
    ep: &StagedEpisode,
    cfg: &WorldImportConfig,
) -> Result<([u32; 2], Vec<Vec<u8>>)> {
    if ep.frame_paths.len() < 2 {
        return Err(DataError::Format(format!(
            "episode {:?} has {} frames (need at least 2)",
            ep.id,
            ep.frame_paths.len()
        )));
    }
    let mut encoded = Vec::with_capacity(ep.frame_paths.len());
    let mut ep_size: Option<[u32; 2]> = cfg.target_size;
    for (fi, path) in ep.frame_paths.iter().enumerate() {
        crate::guard::check(path).map_err(|e| DataError::io(path, e))?;
        let img = read_image(path)?;
        let img = if let Some(target) = cfg.target_size {
            resize_frame(&img, target, cfg.resize_mode)
        } else {
            if let Some([ew, eh]) = ep_size {
                if img.width != ew || img.height != eh {
                    return Err(DataError::Format(format!(
                        "episode {:?} frame {fi} ({}) has resolution {}x{}, expected {ew}x{eh} \
                         (set `target_size` to resize mixed resolutions)",
                        ep.id,
                        crate::paths::shown(path),
                        img.width,
                        img.height
                    )));
                }
            } else {
                ep_size = Some([img.width, img.height]);
            }
            img
        };
        encoded.push(encode_frame(&img, cfg.codec, cfg.jpeg_quality)?);
    }
    Ok((ep_size.expect("non-empty episode"), encoded))
}

fn write_loose_episode(
    split_dir: &Path,
    ep: &StagedEpisode,
    encoded_frames: &[Vec<u8>],
    space: &ActionSpace,
    has_rewards: bool,
    has_dones: bool,
    cfg: &WorldImportConfig,
) -> Result<()> {
    let ep_dir = split_dir.join(&ep.id);
    let frames_dir = ep_dir.join("frames");
    std::fs::create_dir_all(&frames_dir).map_err(|e| DataError::io(&frames_dir, e))?;

    let ext = cfg.codec.extension();
    for (fi, bytes) in encoded_frames.iter().enumerate() {
        let fpath = frames_dir.join(format!("{fi:06}.{ext}"));
        std::fs::write(&fpath, bytes).map_err(|e| DataError::io(&fpath, e))?;
    }

    let steps_path = ep_dir.join("steps.jsonl");
    let file = std::fs::File::create(&steps_path).map_err(|e| DataError::io(&steps_path, e))?;
    let mut writer = BufWriter::new(file);
    let transitions = encoded_frames.len() - 1;
    let dim = space.size();
    for t in 0..transitions {
        let mut obj = serde_json::Map::new();
        if space.is_continuous() {
            let slice = &ep.transitions.actions_continuous[t * dim..(t + 1) * dim];
            obj.insert("action".into(), serde_json::json!(slice));
        } else {
            obj.insert("action".into(), serde_json::json!(ep.transitions.actions_discrete[t]));
        }
        if has_rewards {
            let r = ep.transitions.rewards.as_ref().map_or(0.0, |v| v[t]);
            obj.insert("reward".into(), serde_json::json!(r));
        }
        if has_dones {
            let d = ep.transitions.dones.as_ref().map_or(0u8, |v| v[t].as_u8());
            obj.insert("done".into(), serde_json::json!(d));
        }
        serde_json::to_writer(&mut writer, &obj)
            .map_err(|e| DataError::Format(format!("failed to serialize step JSON: {e}")))?;
        writer.write_all(b"\n").map_err(|e| DataError::io(&steps_path, e))?;
    }
    writer.flush().map_err(|e| DataError::io(&steps_path, e))?;

    if let Some(meta) = &ep.meta_json {
        let meta_path = ep_dir.join("meta.json");
        std::fs::write(&meta_path, meta).map_err(|e| DataError::io(&meta_path, e))?;
    }
    Ok(())
}

/// Writes staged episodes into an already-claimed output directory `dir` (caller calls `Claim::finish`).
pub(crate) fn write_world_dataset_into(
    episodes: &[StagedEpisode],
    space: ActionSpace,
    has_rewards: bool,
    has_dones: bool,
    cfg: &WorldImportConfig,
    dir: &Path,
) -> Result<WorldImportReport> {
    if episodes.is_empty() {
        return Err(DataError::Format("cannot write an empty world dataset".into()));
    }
    validate_episode_ids(episodes)?;
    space.validate()?;

    let nominal_resolution = if let Some(target) = cfg.target_size {
        target
    } else {
        let first_frame = &episodes[0].frame_paths[0];
        crate::guard::check(first_frame).map_err(|e| DataError::io(first_frame, e))?;
        let (w, h) = probe_size(first_frame)?;
        [w, h]
    };

    let split_cfg = WorldSplitConfig {
        train_ratio: (1.0 - cfg.val_fraction - cfg.test_fraction).max(0.0),
        val_ratio: cfg.val_fraction,
        test_ratio: cfg.test_fraction,
        seed: cfg.seed,
    };
    let split_indices = split_episode_indices(episodes.len(), &split_cfg)?;

    let mut splits = WorldSplits::default();
    let mut ep_counts = [0usize; 3];
    let mut frame_counts = [0usize; 3];
    let mut trans_counts = [0usize; 3];

    let max_bytes = cfg.max_shard_bytes.max(1);
    if cfg.storage == WorldStorage::Packed {
        let shards_dir = dir.join("shards");
        std::fs::create_dir_all(&shards_dir).map_err(|e| DataError::io(&shards_dir, e))?;
    }

    for (si, (split, idxs)) in [
        (Split::Train, &split_indices.train),
        (Split::Val, &split_indices.val),
        (Split::Test, &split_indices.test),
    ]
    .into_iter()
    .enumerate()
    {
        if idxs.is_empty() {
            continue;
        }
        ep_counts[si] = idxs.len();
        match cfg.storage {
            WorldStorage::Packed => {
                let mut shard_idx = 0usize;
                let mut writer: Option<FepWriter<_>> = None;
                for &ep_i in idxs {
                    let ep = &episodes[ep_i];
                    let ([w, h], encoded) = load_and_encode_episode_frames(ep, cfg)?;
                    frame_counts[si] += encoded.len();
                    trans_counts[si] += encoded.len() - 1;

                    if writer
                        .as_ref()
                        .is_some_and(|w| w.bytes_written() >= max_bytes && w.episode_count() > 0)
                    {
                        writer.take().expect("checked").finish()?;
                        shard_idx += 1;
                    }
                    if writer.is_none() {
                        let rel = format!("shards/{split}-{shard_idx:04}.fep");
                        splits.paths_mut(split).push(rel.clone());
                        let hdr = FepHeader {
                            version: 1,
                            has_rewards,
                            has_dones,
                            continuous_actions: space.is_continuous(),
                            codec: cfg.codec,
                            action_dim: space.size() as u32,
                            width: nominal_resolution[0],
                            height: nominal_resolution[1],
                            fps: cfg.fps,
                            episode_count: 0,
                            index_offset: 64,
                            payload_hash: 0,
                        };
                        writer = Some(FepWriter::create(&dir.join(&rel), hdr)?);
                    }
                    let ep_write = EpisodeWrite {
                        id: &ep.id,
                        width: w,
                        height: h,
                        frames: &encoded,
                        actions_discrete: &ep.transitions.actions_discrete,
                        actions_continuous: &ep.transitions.actions_continuous,
                        rewards: ep.transitions.rewards.as_deref(),
                        dones: ep.transitions.dones.as_deref(),
                        meta_json: ep.meta_json.as_deref(),
                    };
                    writer.as_mut().expect("opened").write_episode(&ep_write)?;
                }
                if let Some(w) = writer {
                    w.finish()?;
                }
            }
            WorldStorage::Frames => {
                let rel = format!("episodes/{split}");
                let split_dir = dir.join(&rel);
                std::fs::create_dir_all(&split_dir).map_err(|e| DataError::io(&split_dir, e))?;
                splits.paths_mut(split).push(rel);
                for &ep_i in idxs {
                    let ep = &episodes[ep_i];
                    let (_, encoded) = load_and_encode_episode_frames(ep, cfg)?;
                    frame_counts[si] += encoded.len();
                    trans_counts[si] += encoded.len() - 1;
                    write_loose_episode(&split_dir, ep, &encoded, &space, has_rewards, has_dones, cfg)?;
                }
            }
        }
    }

    let inferred_flip_action_map = infer_flip_action_map(&space);
    let manifest = WorldManifest {
        format_version: WORLD_FORMAT_VERSION,
        storage: cfg.storage,
        codec: cfg.codec,
        fps: cfg.fps,
        resolution: nominal_resolution,
        environment: cfg.environment.clone(),
        seed: Some(cfg.seed),
        action_space: space,
        has_rewards,
        has_dones,
        splits,
    };
    let manifest_path = dir.join(WORLD_MANIFEST_FILE);
    manifest.write_to(&manifest_path)?;

    Ok(WorldImportReport {
        root: dir.to_path_buf(),
        manifest_path,
        manifest,
        episodes: ep_counts,
        frames: frame_counts,
        transitions: trans_counts,
        inferred_flip_action_map,
    })
}
