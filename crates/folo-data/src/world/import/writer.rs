//! Shared writer for world dataset importers (supports both `.fep` packed shards and loose `frames/`).

use crate::convert::mkdir;
use crate::dataset::Split;
use crate::error::{DataError, Result, write_io};
use crate::image::{probe_size, read_image};
use crate::world::augment::resize_frame;
use crate::world::check::StepsAfterDone;
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::flip::infer_flip_action_map;
use crate::world::import::{WorldImportConfig, WorldImportReport};
use crate::world::manifest::{
    WORLD_FORMAT_VERSION, WORLD_MANIFEST_FILE, WorldManifest, WorldSplits, WorldStorage,
};
use crate::world::shard::{
    EpisodeWrite, FepHeader, ShardRoller, encode_owned_frame, prepare_shards_dir, try_map_frames,
};
use crate::world::split::{WorldSplitConfig, split_episode_indices};
use crate::world::types::ActionSpace;
use crate::world::{bail_fmt, guard_io};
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
            bail_fmt!("invalid episode id {:?}", ep.id);
        }
        let key = ep.id.to_ascii_lowercase();
        if let Some(prev) = seen.insert(key, ep.id.as_str()) {
            if prev == ep.id {
                bail_fmt!("duplicate episode id {:?} in imported dataset", ep.id);
            }
            bail_fmt!("case-colliding episode ids {:?} and {:?} in imported dataset", prev, ep.id);
        }
    }
    Ok(())
}

/// Sanitizes an arbitrary string into a safe single-segment episode identifier.
pub(crate) fn sanitize_episode_id(raw: &str, fallback_idx: usize) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('.');
    if trimmed.is_empty() { format!("ep_{fallback_idx:06}") } else { trimmed.to_string() }
}

fn load_and_encode_episode_frames(
    ep: &StagedEpisode,
    cfg: &WorldImportConfig,
) -> Result<([u32; 2], Vec<Vec<u8>>)> {
    if ep.frame_paths.len() < 2 {
        bail_fmt!("episode {:?} has {} frames (need at least 2)", ep.id, ep.frame_paths.len());
    }
    // The first frame sets the size unless there is a target.
    let load = |fi: usize, expected: Option<[u32; 2]>| -> Result<([u32; 2], Vec<u8>)> {
        let path = &ep.frame_paths[fi];
        guard_io(path)?;
        let img = read_image(path)?;
        let img = if let Some(target) = cfg.target_size {
            resize_frame(&img, target, cfg.resize_mode)
        } else {
            if let Some([ew, eh]) = expected
                && (img.width != ew || img.height != eh)
            {
                bail_fmt!(
                    "episode {:?} frame {fi} ({}) has resolution {}x{}, expected {ew}x{eh} \
                     (set `target_size` to resize mixed resolutions)",
                    ep.id,
                    crate::paths::shown(path),
                    img.width,
                    img.height
                );
            }
            img
        };
        let size = cfg.target_size.unwrap_or([img.width, img.height]);
        Ok((size, encode_owned_frame(img, cfg.codec, cfg.jpeg_quality)?))
    };
    let (size, first) = load(0, None)?;
    let rest = try_map_frames(ep.frame_paths.len() - 1, |i| Ok(load(i + 1, Some(size))?.1))?;
    Ok((size, std::iter::once(first).chain(rest).collect()))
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
    mkdir(&frames_dir)?;

    let ext = cfg.codec.extension();
    for (fi, bytes) in encoded_frames.iter().enumerate() {
        write_io(&frames_dir.join(format!("{fi:06}.{ext}")), bytes)?;
    }

    let (steps_path, dim) = (ep_dir.join("steps.jsonl"), space.size());
    let mut writer =
        BufWriter::new(std::fs::File::create(&steps_path).map_err(|e| DataError::io(&steps_path, e))?);
    for t in 0..encoded_frames.len() - 1 {
        let mut obj = serde_json::Map::new();
        let action = if space.is_continuous() {
            serde_json::json!(&ep.transitions.actions_continuous[t * dim..(t + 1) * dim])
        } else {
            serde_json::json!(ep.transitions.actions_discrete[t])
        };
        obj.insert("action".into(), action);
        if has_rewards {
            obj.insert(
                "reward".into(),
                serde_json::json!(ep.transitions.rewards.as_ref().map_or(0.0, |v| v[t])),
            );
        }
        if has_dones {
            obj.insert(
                "done".into(),
                serde_json::json!(ep.transitions.dones.as_ref().map_or(0u8, |v| v[t].as_u8())),
            );
        }
        serde_json::to_writer(&mut writer, &obj)
            .map_err(|e| DataError::Format(format!("failed to serialize step JSON: {e}")))?;
        writer.write_all(b"\n").map_err(|e| DataError::io(&steps_path, e))?;
    }
    writer.flush().map_err(|e| DataError::io(&steps_path, e))?;

    if let Some(meta) = &ep.meta_json {
        write_io(&ep_dir.join("meta.json"), meta)?;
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
        bail_fmt!("cannot write an empty world dataset");
    }
    validate_episode_ids(episodes)?;
    space.validate()?;

    let nominal_resolution = if let Some(target) = cfg.target_size {
        target
    } else {
        let first_frame = &episodes[0].frame_paths[0];
        guard_io(first_frame)?;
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

    let (mut splits, mut ep_counts, mut frame_counts, mut trans_counts) =
        (WorldSplits::default(), [0usize; 3], [0usize; 3], [0usize; 3]);
    let max_bytes = cfg.max_shard_bytes.max(1);
    if cfg.storage == WorldStorage::Packed {
        prepare_shards_dir(dir)?;
    }

    let hdr = FepHeader::for_dataset(&space, cfg.codec, nominal_resolution, cfg.fps, has_rewards, has_dones);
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
                let mut roller = ShardRoller::new(dir, split.as_str(), hdr, max_bytes);
                for &ep_i in idxs {
                    let ep = &episodes[ep_i];
                    let ([w, h], encoded) = load_and_encode_episode_frames(ep, cfg)?;
                    frame_counts[si] += encoded.len();
                    trans_counts[si] += encoded.len() - 1;
                    roller.write_episode(&EpisodeWrite {
                        id: &ep.id,
                        width: w,
                        height: h,
                        frames: &encoded,
                        actions_discrete: &ep.transitions.actions_discrete,
                        actions_continuous: &ep.transitions.actions_continuous,
                        rewards: ep.transitions.rewards.as_deref(),
                        dones: ep.transitions.dones.as_deref(),
                        meta_json: ep.meta_json.as_deref(),
                    })?;
                }
                splits.paths_mut(split).extend(roller.finish()?);
            }
            WorldStorage::Frames => {
                let rel = format!("episodes/{split}");
                let split_dir = dir.join(&rel);
                mkdir(&split_dir)?;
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
        steps_after_done: episodes
            .iter()
            .filter_map(|ep| StepsAfterDone::find(&ep.id, ep.transitions.dones.as_deref()?))
            .collect(),
    })
}
