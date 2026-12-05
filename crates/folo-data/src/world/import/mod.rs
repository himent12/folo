//! Custom world dataset importers and automatic horizontal-flip action map inference.
//!
//! Supports importing:
//! - [`import_frames_with_log`]: single episode directories (`frames/` + CSV/JSONL action log) or parent folders of
//!   multiple episode subdirectories.
//! - [`import_video_with_log`]: MP4/MKV/WebM/AVI videos extracted via system `ffmpeg` paired with a CSV/JSONL action
//!   log, with optional fixed-length episode chunking.
//! - [`import_episodes_jsonl`]: standard RL/robotics episode exports (`episodes.jsonl`, Gymnasium/Atari/LeRobot flat
//!   or per-episode `frames/` + `actions.csv`/`steps.jsonl` exports).
//! - [`infer_flip_action_map`]: automatic horizontal-flip action remapping for discrete and continuous action spaces.

pub mod align;
pub mod episodes;
pub mod flip;
pub mod log;
pub mod video;
pub mod writer;

pub use episodes::import_episodes_jsonl;
pub use flip::infer_flip_action_map;
pub use log::{ActionLogMapping, TimestampAlignMode, TimestampUnit};
pub use video::{VideoImportConfig, chunk_episode_ranges, import_video_with_log};

use crate::error::{DataError, Result};
use crate::image::is_image_path;
use crate::world::augment::{FlipActionMap, ResizeMode};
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

/// Collects all image files directly inside `dir`, sorted naturally by filename.
pub(crate) fn collect_image_files(dir: &Path) -> Result<Vec<PathBuf>> {
    crate::guard::check(dir).map_err(|e| DataError::io(dir, e))?;
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| DataError::io(dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| crate::guard::check(p).is_ok() && p.is_file() && is_image_path(p))
        .collect();
    paths.sort_by(|a, b| {
        let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(an, bn).then_with(|| a.cmp(b))
    });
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
    subdirs.sort_by(|a, b| {
        let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(an, bn).then_with(|| a.cmp(b))
    });
    Ok(subdirs)
}

fn looks_like_episode_dir(dir: &Path, explicit_log: Option<&Path>) -> Result<bool> {
    if crate::guard::check(dir).is_err() {
        return Ok(false);
    }
    let has_frames = find_frames_dir_or_self(dir)?.is_some();
    if !has_frames {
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
    let ep_dim_names: Vec<Option<Vec<String>>> = raws.iter().map(|r| r.dim_names.clone()).collect();
    let logs: Vec<Vec<LogRecord>> = raws.iter().map(|r| r.aligned_records.clone()).collect();

    let (space, transitions) = resolve_action_space_and_transitions(
        &logs,
        &ep_dim_names,
        cfg.action_space.as_ref(),
        has_rewards,
        has_dones,
    )?;

    let staged: Vec<StagedEpisode> = raws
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

/// Imports either a single episode directory (`frames/` + CSV/JSONL action log) or a parent folder of
/// multiple episode subdirectories into a valid FOLO world dataset (`Packed` `.fep` shards or loose `Frames`).
///
/// Supports discrete actions (integer IDs or string names mapped automatically to `ActionSpace::Discrete`),
/// continuous action vectors, optional `reward`/`done` columns, optional timestamp alignment at `cfg.fps`,
/// optional frame resizing (`cfg.target_size`, `cfg.resize_mode`), deterministic episode-level train/val/test
/// splitting, and atomic staging via [`crate::unfinished::claim`].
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
        let ep = load_single_episode_dir(src_dir, cfg, 0)?;
        return finalize_raw_episodes(vec![ep], out_dir, cfg);
    }

    let mut subdirs = list_sorted_subdirs(src_dir)?;
    let mut ep_dirs: Vec<PathBuf> = Vec::new();
    for d in &subdirs {
        if looks_like_episode_dir(d, cfg.log_file.as_deref())? {
            ep_dirs.push(d.clone());
        }
    }
    let episodes_sub = src_dir.join("episodes");
    if ep_dirs.is_empty() && crate::guard::check(&episodes_sub).is_ok() && episodes_sub.is_dir() {
        subdirs = list_sorted_subdirs(&episodes_sub)?;
        for d in &subdirs {
            if looks_like_episode_dir(d, cfg.log_file.as_deref())? {
                ep_dirs.push(d.clone());
            }
        }
    }
    if ep_dirs.is_empty() {
        return Err(DataError::Format(format!(
            "no episode directories (frames + CSV/JSONL action log) found in {}",
            crate::paths::shown(src_dir)
        )));
    }

    let mut raws = Vec::with_capacity(ep_dirs.len());
    for (idx, ep_dir) in ep_dirs.iter().enumerate() {
        raws.push(load_single_episode_dir(ep_dir, cfg, idx)?);
    }
    finalize_raw_episodes(raws, out_dir, cfg)
}
