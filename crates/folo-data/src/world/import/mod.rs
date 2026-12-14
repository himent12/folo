//! Custom world dataset importers and automatic horizontal-flip action map inference.

pub mod align;
pub mod episodes;
pub mod flip;
pub mod log;
pub mod video;
pub mod writer;

pub use episodes::import_episodes_jsonl;
pub use flip::infer_flip_action_map;
pub use log::{ActionLogMapping, TimestampAlignMode, TimestampUnit};
pub use video::{VideoImportConfig, chunk_episode_ranges, import_video_passive, import_video_with_log};

use crate::error::{DataError, Result};
use crate::image::is_image_path;
use crate::world::augment::{FlipActionMap, ResizeMode};
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::align::{align_records_to_frames, resolve_action_space_and_transitions};
use crate::world::import::log::{LogRecord, parse_action_log};
use crate::world::import::writer::{StagedEpisode, sanitize_episode_id, write_world_dataset_into};
use crate::world::manifest::{FrameCodec, WorldManifest, WorldStorage};
use crate::world::types::ActionSpace;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::path::{Path, PathBuf};

/// Configuration shared by world dataset importers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldImportConfig {
    /// Output storage layout (`Packed` `.fep` shards or loose `Frames` directories).
    pub storage: WorldStorage,
    /// Output frame codec (`RawRgb24`, `Png`, or `Jpeg`).
    ///
    /// Note: [`WorldStorage::Frames`] requires [`FrameCodec::Png`] or [`FrameCodec::Jpeg`].
    pub codec: FrameCodec,
    /// JPEG quality (`1..=100`) when `codec == FrameCodec::Jpeg`.
    pub jpeg_quality: u8,
    /// Target maximum `.fep` shard size in bytes before rolling over to the next shard.
    pub max_shard_bytes: u64,
    /// Nominal framerate (frames per second) written to `world.yaml` and used for timestamp alignment.
    pub fps: f32,
    /// Optional target `[width, height]` to resize all imported frames to.
    pub target_size: Option<[u32; 2]>,
    /// Resize fitting mode when `target_size` is set.
    pub resize_mode: ResizeMode,
    /// Optional explicit action space; when `None`, inferred automatically from imported action logs.
    pub action_space: Option<ActionSpace>,
    /// Fraction of episodes assigned to `val` (`[0.0, 1.0]`, default `0.2`).
    pub val_fraction: f32,
    /// Fraction of episodes assigned to `test` (`[0.0, 1.0]`, default `0.0`).
    pub test_fraction: f32,
    /// Deterministic seed for episode-level train/val/test splitting.
    pub seed: u64,
    /// Optional environment name recorded in `world.yaml`.
    pub environment: Option<String>,
    /// Optional explicit action log filename (relative to each episode directory, or a direct path).
    pub log_file: Option<PathBuf>,
    /// Column/key mapping and timestamp alignment options for CSV/JSONL action logs.
    pub mapping: ActionLogMapping,
}

impl Default for WorldImportConfig {
    fn default() -> Self {
        WorldImportConfig {
            storage: WorldStorage::Packed,
            codec: FrameCodec::Png,
            jpeg_quality: 90,
            max_shard_bytes: 256 * 1024 * 1024,
            fps: 15.0,
            target_size: None,
            resize_mode: ResizeMode::Stretch,
            action_space: None,
            val_fraction: 0.2,
            test_fraction: 0.0,
            seed: 0,
            environment: None,
            log_file: None,
            mapping: ActionLogMapping::default(),
        }
    }
}

impl WorldImportConfig {
    /// Validates importer settings.
    pub fn validate(&self) -> Result<()> {
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(DataError::Config(format!("fps must be positive and finite, got {}", self.fps)));
        }
        if self.storage == WorldStorage::Frames && self.codec == FrameCodec::RawRgb24 {
            return Err(DataError::Config(
                "loose `frames` storage requires `png` or `jpeg` codec (use `packed` for `raw_rgb24`)".into(),
            ));
        }
        if !(1..=100).contains(&self.jpeg_quality) {
            return Err(DataError::Config(format!(
                "jpeg_quality must be in 1..=100, got {}",
                self.jpeg_quality
            )));
        }
        if self.max_shard_bytes == 0 {
            return Err(DataError::Config("max_shard_bytes must be > 0".into()));
        }
        if let Some([w, h]) = self.target_size
            && (w == 0 || h == 0)
        {
            return Err(DataError::Config(format!("target_size must be non-zero, got [{w}, {h}]")));
        }
        for (name, v) in [("val_fraction", self.val_fraction), ("test_fraction", self.test_fraction)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(DataError::Config(format!("{name} must be in [0, 1], got {v}")));
            }
        }
        if self.val_fraction + self.test_fraction > 1.0 + 1e-5 {
            return Err(DataError::Config(format!(
                "val_fraction ({}) + test_fraction ({}) must be <= 1.0",
                self.val_fraction, self.test_fraction
            )));
        }
        if let Some(space) = &self.action_space {
            space.validate()?;
        }
        Ok(())
    }
}

/// Summary returned by world dataset importers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldImportReport {
    /// Root output directory.
    pub root: PathBuf,
    /// Path to the written `world.yaml`.
    pub manifest_path: PathBuf,
    /// Written manifest.
    pub manifest: WorldManifest,
    /// Episodes written `[train, val, test]`.
    pub episodes: [usize; 3],
    /// Frames written `[train, val, test]`.
    pub frames: [usize; 3],
    /// Transitions written `[train, val, test]`.
    pub transitions: [usize; 3],
    /// Automatically inferred horizontal-flip action map, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferred_flip_action_map: Option<FlipActionMap>,
}

/// Natural numeric-aware comparator for filenames (`frame_2.png` < `frame_10.png`).
pub(crate) fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let i0 = i;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            let j0 = j;
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let a_trim = &ab[i0..i];
            let b_trim = &bb[j0..j];
            let a_nz = a_trim.iter().position(|&c| c != b'0').unwrap_or(a_trim.len());
            let b_nz = b_trim.iter().position(|&c| c != b'0').unwrap_or(b_trim.len());
            let a_sig = &a_trim[a_nz..];
            let b_sig = &b_trim[b_nz..];
            let ord = a_sig.len().cmp(&b_sig.len()).then_with(|| a_sig.cmp(b_sig));
            if ord != Ordering::Equal {
                return ord;
            }
            // Break ties like "01" vs "1" deterministically by raw length.
            let len_ord = a_trim.len().cmp(&b_trim.len());
            if len_ord != Ordering::Equal {
                return len_ord;
            }
        } else {
            let ord = ab[i].cmp(&bb[j]);
            if ord != Ordering::Equal {
                return ord;
            }
            i += 1;
            j += 1;
        }
    }
    ab.len().cmp(&bb.len())
}

fn sort_paths_naturally(paths: &mut [PathBuf]) {
    paths.sort_by(|a, b| {
        let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(an, bn).then_with(|| a.cmp(b))
    });
}

/// Collects all image files directly inside `dir`, sorted naturally by filename.
pub(crate) fn collect_image_files(dir: &Path) -> Result<Vec<PathBuf>> {
    crate::guard::check(dir).map_err(|e| DataError::io(dir, e))?;
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| DataError::io(dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| crate::guard::check(p).is_ok() && p.is_file() && is_image_path(p))
        .collect();
    sort_paths_naturally(&mut paths);
    Ok(paths)
}

fn find_frames_dir_or_self(ep_dir: &Path) -> Result<Option<Vec<PathBuf>>> {
    for sub in ["frames", "images"] {
        let cand = ep_dir.join(sub);
        if crate::guard::check(&cand).is_ok() && cand.is_dir() {
            let imgs = collect_image_files(&cand)?;
            if !imgs.is_empty() {
                return Ok(Some(imgs));
            }
        }
    }
    let direct = collect_image_files(ep_dir)?;
    if !direct.is_empty() { Ok(Some(direct)) } else { Ok(None) }
}

const DEFAULT_LOG_NAMES: &[&str] = &[
    "steps.jsonl",
    "actions.jsonl",
    "actions.csv",
    "log.jsonl",
    "log.csv",
    "steps.csv",
    "transitions.jsonl",
    "transitions.csv",
];

pub(crate) fn find_log_file(ep_dir: &Path, explicit: Option<&Path>) -> Result<Option<PathBuf>> {
    if let Some(p) = explicit {
        let resolved = if p.is_absolute() { p.to_path_buf() } else { ep_dir.join(p) };
        crate::guard::check(&resolved).map_err(|e| DataError::io(&resolved, e))?;
        if resolved.is_file() {
            return Ok(Some(resolved));
        }
        return Err(DataError::io(
            &resolved,
            std::io::Error::new(std::io::ErrorKind::NotFound, "configured action log file not found"),
        ));
    }
    for &name in DEFAULT_LOG_NAMES {
        let cand = ep_dir.join(name);
        if crate::guard::check(&cand).is_ok() && cand.is_file() {
            return Ok(Some(cand));
        }
    }
    // Fallback: a unique .csv / .jsonl / .ndjson / .tsv file in ep_dir (excluding episodes.jsonl).
    crate::guard::check(ep_dir).map_err(|e| DataError::io(ep_dir, e))?;
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(ep_dir)
        .map_err(|e| DataError::io(ep_dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            if crate::guard::check(p).is_err() || !p.is_file() {
                return false;
            }
            let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if fname.eq_ignore_ascii_case("episodes.jsonl") {
                return false;
            }
            p.extension().and_then(|s| s.to_str()).is_some_and(|e| {
                matches!(e.to_ascii_lowercase().as_str(), "csv" | "tsv" | "jsonl" | "ndjson")
            })
        })
        .collect();
    candidates.sort();
    if candidates.len() == 1 { Ok(Some(candidates.remove(0))) } else { Ok(None) }
}

pub(crate) struct RawEpisode {
    pub(crate) id: String,
    pub(crate) frame_paths: Vec<PathBuf>,
    pub(crate) aligned_records: Vec<LogRecord>,
    pub(crate) meta_json: Option<String>,
    pub(crate) dim_names: Option<Vec<String>>,
    pub(crate) has_rewards: bool,
    pub(crate) has_dones: bool,
}

pub(crate) fn load_single_episode_dir(
    ep_dir: &Path,
    cfg: &WorldImportConfig,
    fallback_idx: usize,
) -> Result<RawEpisode> {
    crate::guard::check(ep_dir).map_err(|e| DataError::io(ep_dir, e))?;
    let frames = find_frames_dir_or_self(ep_dir)?.ok_or_else(|| {
        DataError::Format(format!(
            "no image frames found in episode directory {}",
            crate::paths::shown(ep_dir)
        ))
    })?;
    let log_path = find_log_file(ep_dir, cfg.log_file.as_deref())?.ok_or_else(|| {
        DataError::Format(format!(
            "no CSV or JSONL action log found in episode directory {}",
            crate::paths::shown(ep_dir)
        ))
    })?;
    let parsed = parse_action_log(&log_path, &cfg.mapping)?;
    let aligned = align_records_to_frames(
        &parsed.records,
        frames.len(),
        cfg.fps,
        &cfg.mapping,
        &crate::paths::shown(ep_dir),
    )?;
    let raw_id = ep_dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let id = sanitize_episode_id(raw_id, fallback_idx);
    let meta_path = ep_dir.join("meta.json");
    let meta_json = if crate::guard::check(&meta_path).is_ok() && meta_path.is_file() {
        Some(std::fs::read_to_string(&meta_path).map_err(|e| DataError::io(&meta_path, e))?)
    } else {
        None
    };
    Ok(RawEpisode {
        id,
        frame_paths: frames,
        aligned_records: aligned,
        meta_json,
        dim_names: parsed.dim_names,
        has_rewards: parsed.has_rewards,
        has_dones: parsed.has_dones,
    })
}

fn list_sorted_subdirs(dir: &Path) -> Result<Vec<PathBuf>> {
    crate::guard::check(dir).map_err(|e| DataError::io(dir, e))?;
    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| DataError::io(dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            crate::guard::check(p).is_ok()
                && p.is_dir()
                && !p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with('.'))
        })
        .collect();
    sort_paths_naturally(&mut subdirs);
    Ok(subdirs)
}

fn looks_like_episode_dir(dir: &Path, explicit_log: Option<&Path>) -> Result<bool> {
    if crate::guard::check(dir).is_err() || find_frames_dir_or_self(dir)?.is_none() {
        return Ok(false);
    }
    if let Some(p) = explicit_log {
        let resolved = if p.is_absolute() { p.to_path_buf() } else { dir.join(p) };
        return Ok(crate::guard::check(&resolved).is_ok() && resolved.is_file());
    }
    Ok(find_log_file(dir, None)?.is_some())
}

pub(crate) fn finalize_raw_episodes(
    raws: Vec<RawEpisode>,
    out_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<WorldImportReport> {
    if raws.is_empty() {
        return Err(DataError::Format("no episodes found to import".into()));
    }
    let has_rewards = raws.iter().any(|r| r.has_rewards);
    let has_dones = raws.iter().any(|r| r.has_dones);
    let ep_dim_names: Vec<_> = raws.iter().map(|r| r.dim_names.clone()).collect();
    let logs: Vec<_> = raws.iter().map(|r| r.aligned_records.clone()).collect();

    let (space, transitions) = resolve_action_space_and_transitions(
        &logs,
        &ep_dim_names,
        cfg.action_space.as_ref(),
        has_rewards,
        has_dones,
    )?;
    let staged: Vec<_> = raws
        .into_iter()
        .zip(transitions)
        .map(|(r, tr)| StagedEpisode {
            id: r.id,
            frame_paths: r.frame_paths,
            transitions: tr,
            meta_json: r.meta_json,
        })
        .collect();

    let claim = crate::unfinished::claim(out_dir)?;
    let report = write_world_dataset_into(&staged, space, has_rewards, has_dones, cfg, claim.dir())?;
    claim.finish()?;
    Ok(report)
}

/// Imports a single episode directory (`frames/` + action log) or a parent folder of episode directories.
pub fn import_frames_with_log(
    src_dir: &Path,
    out_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<WorldImportReport> {
    cfg.validate()?;
    crate::guard::check(src_dir).map_err(|e| DataError::io(src_dir, e))?;
    if !src_dir.is_dir() {
        return Err(DataError::io(
            src_dir,
            std::io::Error::new(std::io::ErrorKind::NotFound, "source directory does not exist"),
        ));
    }
    if looks_like_episode_dir(src_dir, cfg.log_file.as_deref())? {
        return finalize_raw_episodes(vec![load_single_episode_dir(src_dir, cfg, 0)?], out_dir, cfg);
    }

    let collect_eps = |dir: &Path| -> Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        for d in list_sorted_subdirs(dir)? {
            if looks_like_episode_dir(&d, cfg.log_file.as_deref())? {
                out.push(d);
            }
        }
        Ok(out)
    };
    let mut ep_dirs = collect_eps(src_dir)?;
    let episodes_sub = src_dir.join("episodes");
    if ep_dirs.is_empty() && crate::guard::check(&episodes_sub).is_ok() && episodes_sub.is_dir() {
        ep_dirs = collect_eps(&episodes_sub)?;
    }
    if ep_dirs.is_empty() {
        return Err(DataError::Format(format!(
            "no episode directories (frames + CSV/JSONL action log) found in {}",
            crate::paths::shown(src_dir)
        )));
    }
    let raws = ep_dirs
        .iter()
        .enumerate()
        .map(|(i, d)| load_single_episode_dir(d, cfg, i))
        .collect::<Result<Vec<_>>>()?;
    finalize_raw_episodes(raws, out_dir, cfg)
}

/// Canonical single-action discrete space synthesized by passive (action-free) importers.
pub(crate) fn passive_action_space() -> ActionSpace {
    ActionSpace::Discrete { names: vec!["noop".into()] }
}

/// Passive transitions (`n - 1` `noop` actions, no rewards, no dones) for an `n`-frame episode.
pub(crate) fn passive_transitions(num_frames: usize) -> EpisodeTransitions {
    EpisodeTransitions {
        actions_discrete: vec![0u32; num_frames.saturating_sub(1)],
        actions_continuous: Vec::new(),
        rewards: None,
        dones: None,
    }
}

fn load_single_passive_episode_dir(ep_dir: &Path, fallback_idx: usize) -> Result<StagedEpisode> {
    crate::guard::check(ep_dir).map_err(|e| DataError::io(ep_dir, e))?;
    let frames = find_frames_dir_or_self(ep_dir)?.ok_or_else(|| {
        DataError::Format(format!(
            "no image frames found in episode directory {}",
            crate::paths::shown(ep_dir)
        ))
    })?;
    if frames.len() < 2 {
        return Err(DataError::Format(format!(
            "episode directory {} has {} frame(s) (need at least 2)",
            crate::paths::shown(ep_dir),
            frames.len()
        )));
    }
    let raw_id = ep_dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let id = sanitize_episode_id(raw_id, fallback_idx);
    let meta_path = ep_dir.join("meta.json");
    let meta_json = if crate::guard::check(&meta_path).is_ok() && meta_path.is_file() {
        Some(std::fs::read_to_string(&meta_path).map_err(|e| DataError::io(&meta_path, e))?)
    } else {
        None
    };
    let transitions = passive_transitions(frames.len());
    Ok(StagedEpisode { id, frame_paths: frames, transitions, meta_json })
}

/// Imports an unlabeled frame folder (or parent directory of episode frame folders) without an action log.
///
/// Synthesizes canonical passive `ActionSpace::Discrete { names: vec!["noop".into()] }` transitions with
/// `actions_discrete = vec![0; n - 1]`, `has_rewards = false`, and `has_dones = false`, enabling direct
/// `WorldSelfSupervised` / pseudo-labeled `Joint` training and automatic 2× horizontal-flip symmetry.
pub fn import_frames_passive(
    src_dir: &Path,
    out_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<WorldImportReport> {
    cfg.validate()?;
    crate::guard::check(src_dir).map_err(|e| DataError::io(src_dir, e))?;
    if !src_dir.is_dir() {
        return Err(DataError::io(
            src_dir,
            std::io::Error::new(std::io::ErrorKind::NotFound, "source directory does not exist"),
        ));
    }

    let staged = if find_frames_dir_or_self(src_dir)?.is_some() {
        vec![load_single_passive_episode_dir(src_dir, 0)?]
    } else {
        let collect_passive_eps = |dir: &Path| -> Result<Vec<PathBuf>> {
            let mut out = Vec::new();
            for d in list_sorted_subdirs(dir)? {
                if find_frames_dir_or_self(&d)?.is_some() {
                    out.push(d);
                }
            }
            Ok(out)
        };
        let mut ep_dirs = collect_passive_eps(src_dir)?;
        let episodes_sub = src_dir.join("episodes");
        if ep_dirs.is_empty() && crate::guard::check(&episodes_sub).is_ok() && episodes_sub.is_dir() {
            ep_dirs = collect_passive_eps(&episodes_sub)?;
        }
        if ep_dirs.is_empty() {
            return Err(DataError::Format(format!(
                "no image frame directories found in {}",
                crate::paths::shown(src_dir)
            )));
        }
        ep_dirs
            .iter()
            .enumerate()
            .map(|(i, d)| load_single_passive_episode_dir(d, i))
            .collect::<Result<Vec<_>>>()?
    };

    let claim = crate::unfinished::claim(out_dir)?;
    let report = write_world_dataset_into(&staged, passive_action_space(), false, false, cfg, claim.dir())?;
    claim.finish()?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{Image, ImageFormat, write_image};
    use crate::world::augment::SequenceAugmentConfig;
    use crate::world::dataset::{WorldDataset, open_world};
    use crate::world::loader::{SequenceLoader, SequenceLoaderConfig};
    use std::sync::Arc;

    fn write_test_frame(path: &Path, seed: u8) {
        let mut data = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32u8 {
            for x in 0..32u8 {
                data.push(x.wrapping_mul(7).wrapping_add(seed));
                data.push(y.wrapping_mul(11).wrapping_add(seed));
                data.push(x.wrapping_add(y).wrapping_mul(5));
            }
        }
        let img = Image { width: 32, height: 32, data };
        write_image(&img, path, ImageFormat::Png).unwrap();
    }

    #[test]
    fn infer_flip_action_map_supports_passive_noop_variants() {
        for name in ["noop", "NOOP", "passive", "Passive", "none", " none "] {
            let space = ActionSpace::Discrete { names: vec![name.into()] };
            assert_eq!(
                infer_flip_action_map(&space),
                Some(FlipActionMap::Discrete { perm: vec![0] }),
                "expected identity flip map for passive action {name:?}"
            );
        }
        // Single non-passive discrete action must NOT assume horizontal flip symmetry.
        let non_passive = ActionSpace::Discrete { names: vec!["steer_left".into()] };
        assert_eq!(infer_flip_action_map(&non_passive), None);
    }

    #[test]
    fn import_frames_passive_round_trips_into_sequence_loader_with_flip_symmetry() {
        let src = folo_test_support::TestDir::new("passive-frames-src");
        let out = folo_test_support::TestDir::new("passive-frames-out");

        for ep in 0..2 {
            let ep_dir = src.path().join(format!("clip_{ep}"));
            std::fs::create_dir_all(&ep_dir).unwrap();
            for fi in 0..5u8 {
                write_test_frame(&ep_dir.join(format!("frame_{fi:03}.png")), ep as u8 * 37 + fi * 13);
            }
        }

        let cfg = WorldImportConfig {
            val_fraction: 0.0,
            test_fraction: 0.0,
            fps: 10.0,
            ..WorldImportConfig::default()
        };
        let report = import_frames_passive(src.path(), out.path(), &cfg).unwrap();
        assert_eq!(report.episodes, [2, 0, 0]);
        assert_eq!(report.frames, [10, 0, 0]);
        assert_eq!(report.transitions, [8, 0, 0]);
        assert_eq!(report.manifest.action_space, ActionSpace::Discrete { names: vec!["noop".into()] });
        assert!(!report.manifest.has_rewards);
        assert!(!report.manifest.has_dones);
        assert_eq!(report.inferred_flip_action_map, Some(FlipActionMap::Discrete { perm: vec![0] }));

        let loaded = open_world(out.path()).unwrap();
        assert_eq!(loaded.train.len(), 2);
        let tr0 = loaded.train.get_transitions(0).unwrap();
        assert_eq!(tr0.actions_discrete, vec![0u32; 4]);
        assert!(tr0.rewards.is_none());
        assert!(tr0.dones.is_none());

        let loader = SequenceLoader::new(
            Arc::new(loaded.train),
            SequenceLoaderConfig {
                batch_size: 2,
                context_len: 2,
                rollout_len: 1,
                size: [32, 32],
                workers: 0,
                augment: Some(SequenceAugmentConfig {
                    hsv: [0.0; 3],
                    flip_lr: 0.5,
                    flip_action_map: report.inferred_flip_action_map,
                    ..SequenceAugmentConfig::default()
                }),
                ..SequenceLoaderConfig::default()
            },
        )
        .unwrap();
        let batches: Vec<_> = loader.epoch(0).collect::<Result<Vec<_>>>().unwrap();
        assert!(!batches.is_empty());
        assert!(batches.iter().all(|b| b.actions_discrete.iter().all(|&a| a == 0)));
    }
}
