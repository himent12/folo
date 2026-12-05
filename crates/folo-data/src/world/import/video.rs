//! Video-to-world-dataset importer backed by external `ffmpeg` frame extraction and episode chunking.

use crate::error::{DataError, Result};
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::align::{align_records_to_frames, resolve_action_space_and_transitions};
use crate::world::import::log::parse_action_log;
use crate::world::import::writer::{StagedEpisode, sanitize_episode_id, write_world_dataset_into};
use crate::world::import::{WorldImportConfig, WorldImportReport, collect_image_files};
use serde::{Deserialize, Serialize};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Configuration for [`import_video_with_log`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoImportConfig {
    /// Shared world import configuration (storage, codec, `fps`, `target_size`, `resize_mode`, splits, log mapping).
    pub import: WorldImportConfig,
    /// Optional explicit path to the `ffmpeg` executable (defaults to `"ffmpeg"` on `PATH`).
    pub ffmpeg_bin: Option<PathBuf>,
    /// Optional fixed episode length in frames (`>= 2`) used to split a long recording into chunks.
    ///
    /// Trailing remainders shorter than 2 frames are dropped.
    pub episode_len: Option<usize>,
    /// Frame overlap between consecutive chunks when `episode_len` is `Some(n)` (default `0`, must be `< n - 1`).
    pub chunk_overlap: usize,
    /// Optional prefix for generated episode IDs (defaults to the video file stem).
    pub episode_prefix: Option<String>,
}

impl VideoImportConfig {
    /// Validates video import parameters.
    pub fn validate(&self) -> Result<()> {
        self.import.validate()?;
        if let Some(len) = self.episode_len {
            if len < 2 {
                return Err(DataError::Config(format!("episode_len must be >= 2 frames, got {len}")));
            }
            if self.chunk_overlap >= len - 1 {
                return Err(DataError::Config(format!(
                    "chunk_overlap ({}) must be < episode_len - 1 ({})",
                    self.chunk_overlap,
                    len - 1
                )));
            }
        } else if self.chunk_overlap > 0 {
            return Err(DataError::Config("chunk_overlap requires episode_len to be set".into()));
        }
        Ok(())
    }
}

/// Computes half-open `(start_frame, end_frame)` chunk ranges splitting `num_frames` frames into episodes
/// of at most `episode_len` frames with `overlap` shared boundary frames.
///
/// Any trailing remainder with fewer than 2 frames is dropped because every FOLO episode needs at least 2 frames.
pub fn chunk_episode_ranges(
    num_frames: usize,
    episode_len: usize,
    overlap: usize,
) -> Result<Vec<(usize, usize)>> {
    if num_frames < 2 {
        return Err(DataError::Config(format!("cannot chunk {num_frames} frames (need >= 2)")));
    }
    if episode_len < 2 {
        return Err(DataError::Config(format!("episode_len must be >= 2, got {episode_len}")));
    }
    if overlap >= episode_len - 1 {
        return Err(DataError::Config(format!(
            "chunk_overlap ({overlap}) must be < episode_len - 1 ({})",
            episode_len - 1
        )));
    }
    if num_frames <= episode_len {
        return Ok(vec![(0, num_frames)]);
    }
    let step = episode_len - overlap;
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < num_frames {
        let end = (start + episode_len).min(num_frames);
        if end - start >= 2 {
            ranges.push((start, end));
        }
        if end == num_frames {
            break;
        }
        start += step;
    }
    Ok(ranges)
}

/// RAII cleanup guard for the temporary frame-extraction subfolder inside a claimed output directory.
struct ScratchDirGuard(PathBuf);

impl ScratchDirGuard {
    fn create(path: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&path).map_err(|e| DataError::io(&path, e))?;
        Ok(ScratchDirGuard(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_ffmpeg_extract(ffmpeg_bin: &Path, video_path: &Path, scratch_dir: &Path, fps: f32) -> Result<()> {
    let out_pattern = scratch_dir.join("frame_%06d.png");
    let vf = format!("fps={fps}");
    let output = Command::new(ffmpeg_bin)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i"])
        .arg(video_path)
        .args(["-vf", &vf])
        .arg(&out_pattern)
        .output()
        .map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                DataError::Config(format!(
                    "ffmpeg binary `{}` was not found: install ffmpeg (https://ffmpeg.org) and ensure it is on PATH, \
                     or set `VideoImportConfig::ffmpeg_bin` to its full path",
                    ffmpeg_bin.display()
                ))
            } else {
                DataError::io(ffmpeg_bin, e)
            }
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        let suffix = if detail.is_empty() { String::new() } else { format!(": {detail}") };
        return Err(DataError::Format(format!(
            "ffmpeg exited with {} while extracting frames from {}{suffix}",
            output.status,
            crate::paths::shown(video_path)
        )));
    }
    Ok(())
}

fn slice_transitions(
    tr: &EpisodeTransitions,
    start: usize,
    end_frame: usize,
    dim: usize,
) -> EpisodeTransitions {
    let t_start = start;
    let t_end = end_frame - 1;
    let actions_discrete = if tr.actions_discrete.is_empty() {
        Vec::new()
    } else {
        tr.actions_discrete[t_start..t_end].to_vec()
    };
    let actions_continuous = if tr.actions_continuous.is_empty() {
        Vec::new()
    } else {
        tr.actions_continuous[t_start * dim..t_end * dim].to_vec()
    };
    let rewards = tr.rewards.as_ref().map(|r| r[t_start..t_end].to_vec());
    let dones = tr.dones.as_ref().map(|d| d[t_start..t_end].to_vec());
    EpisodeTransitions { actions_discrete, actions_continuous, rewards, dones }
}

/// Imports a video recording (MP4, MKV, WebM, AVI, ...) plus a CSV or JSONL action log into a FOLO world dataset.
///
/// Frames are extracted at `cfg.import.fps` using external `ffmpeg` (configurable via `cfg.ffmpeg_bin`),
/// optionally resized to `cfg.import.target_size`, aligned to the action log, optionally split into
/// fixed-length chunks (`cfg.episode_len`), and written atomically to `out_dir` using [`crate::unfinished::claim`].
pub fn import_video_with_log(
    video_path: &Path,
    log_path: &Path,
    out_dir: &Path,
    cfg: &VideoImportConfig,
) -> Result<WorldImportReport> {
    cfg.validate()?;
    crate::guard::check(video_path).map_err(|e| DataError::io(video_path, e))?;
    if !video_path.is_file() {
        return Err(DataError::io(
            video_path,
            std::io::Error::new(ErrorKind::NotFound, "video file does not exist"),
        ));
    }
    let parsed_log = parse_action_log(log_path, &cfg.import.mapping)?;

    let claim = crate::unfinished::claim(out_dir)?;
    let scratch = ScratchDirGuard::create(claim.dir().join(".folo-ffmpeg-frames"))?;

    let ffmpeg_bin = cfg.ffmpeg_bin.as_deref().unwrap_or_else(|| Path::new("ffmpeg"));
    run_ffmpeg_extract(ffmpeg_bin, video_path, scratch.path(), cfg.import.fps)?;

    let frame_paths = collect_image_files(scratch.path())?;
    if frame_paths.len() < 2 {
        return Err(DataError::Format(format!(
            "ffmpeg extracted {} frames from {} (need at least 2)",
            frame_paths.len(),
            crate::paths::shown(video_path)
        )));
    }

    let aligned = align_records_to_frames(
        &parsed_log.records,
        frame_paths.len(),
        cfg.import.fps,
        &cfg.import.mapping,
        &crate::paths::shown(video_path),
    )?;

    let (space, mut all_transitions) = resolve_action_space_and_transitions(
        &[aligned],
        parsed_log.dim_names.as_deref(),
        cfg.import.action_space.as_ref(),
        parsed_log.has_rewards,
        parsed_log.has_dones,
    )?;
    let full_transitions = all_transitions.pop().expect("single aligned sequence");

    let prefix_raw = cfg
        .episode_prefix
        .as_deref()
        .or_else(|| video_path.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("video");
    let prefix = sanitize_episode_id(prefix_raw, 0);

    let ranges = match cfg.episode_len {
        Some(len) => chunk_episode_ranges(frame_paths.len(), len, cfg.chunk_overlap)?,
        None => vec![(0, frame_paths.len())],
    };

    let dim = space.size();
    let multi = ranges.len() > 1;
    let source_name = video_path.file_name().and_then(|s| s.to_str()).unwrap_or("video");
    let mut staged = Vec::with_capacity(ranges.len());
    for (ci, &(start, end)) in ranges.iter().enumerate() {
        let id = if multi { format!("{prefix}_{ci:04}") } else { prefix.clone() };
        let tr = slice_transitions(&full_transitions, start, end, dim);
        let meta = serde_json::json!({
            "source_video": source_name,
            "chunk_index": ci,
            "start_frame": start,
            "end_frame": end,
            "fps": cfg.import.fps,
        })
        .to_string();
        staged.push(StagedEpisode {
            id,
            frame_paths: frame_paths[start..end].to_vec(),
            transitions: tr,
            meta_json: Some(meta),
        });
    }

    let report = write_world_dataset_into(
        &staged,
        space,
        parsed_log.has_rewards,
        parsed_log.has_dones,
        &cfg.import,
        claim.dir(),
    )?;
    // Remove extracted scratch frames before removing `.folo-unfinished`.
    drop(scratch);
    claim.finish()?;
    Ok(report)
}
