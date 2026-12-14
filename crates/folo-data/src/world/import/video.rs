//! Video-to-world-dataset importer backed by external `ffmpeg` frame extraction and episode chunking.

use crate::error::{DataError, Result};
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::align::{align_records_to_frames, resolve_action_space_and_transitions};
use crate::world::import::log::parse_action_log;
use crate::world::import::writer::{StagedEpisode, sanitize_episode_id, write_world_dataset_into};
use crate::world::import::{
    WorldImportConfig, WorldImportReport, collect_image_files, passive_action_space, passive_transitions,
};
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
        if self.chunk_overlap > 0 && (self.import.val_fraction > 0.0 || self.import.test_fraction > 0.0) {
            return Err(DataError::Config(format!(
                "chunk_overlap ({}) cannot be combined with val_fraction ({}) or test_fraction ({}) \
                 because overlapping chunks would leak shared frames across splits (set val_fraction = 0.0 \
                 and test_fraction = 0.0, or chunk_overlap = 0)",
                self.chunk_overlap, self.import.val_fraction, self.import.test_fraction
            )));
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
struct ScratchDirGuard {
    path: PathBuf,
    cleaned: bool,
}

impl ScratchDirGuard {
    fn create(path: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&path).map_err(|e| DataError::io(&path, e))?;
        Ok(ScratchDirGuard { path, cleaned: false })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    /// Removes the scratch directory, retrying briefly on Windows if another process transiently holds a handle.
    fn finish(mut self) -> Result<()> {
        let mut tries = 0;
        let removed = loop {
            match std::fs::remove_dir_all(&self.path) {
                Ok(()) => break Ok(()),
                Err(e) if e.kind() == ErrorKind::NotFound => break Ok(()),
                Err(e)
                    if tries < 10
                        && (e.kind() == ErrorKind::PermissionDenied
                            || (cfg!(windows) && matches!(e.raw_os_error(), Some(32 | 145)))) =>
                {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                Err(e) => break Err(e),
            }
        };
        if removed.is_ok() {
            self.cleaned = true;
        }
        removed.map_err(|e| DataError::io(&self.path, e))
    }
}

impl Drop for ScratchDirGuard {
    fn drop(&mut self) {
        if !self.cleaned {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

fn run_ffmpeg(
    ffmpeg_bin: &Path,
    mut cmd: Command,
    on_fail: impl FnOnce(std::process::ExitStatus, &str) -> DataError,
) -> Result<()> {
    let output = cmd.output().map_err(|e| {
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
        return Err(on_fail(output.status, &suffix));
    }
    Ok(())
}

fn probe_ffmpeg(ffmpeg_bin: &Path) -> Result<()> {
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-version"]);
    run_ffmpeg(ffmpeg_bin, cmd, |st, suf| {
        DataError::Config(format!(
            "ffmpeg binary `{}` failed `-version` check with {st}{suf}",
            ffmpeg_bin.display()
        ))
    })
}

fn run_ffmpeg_extract(ffmpeg_bin: &Path, video_path: &Path, scratch_dir: &Path, fps: f32) -> Result<()> {
    let norm_scratch = crate::paths::normalize(scratch_dir);
    let out_pattern = match norm_scratch.to_str() {
        Some(s) if s.contains('%') => PathBuf::from(s.replace('%', "%%")).join("frame_%06d.png"),
        _ => norm_scratch.join("frame_%06d.png"),
    };
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-protocol_whitelist", "file", "-i"])
        .arg(crate::paths::normalize(video_path))
        .args(["-vf", &format!("fps={fps}")])
        .arg(&out_pattern);
    run_ffmpeg(ffmpeg_bin, cmd, |st, suf| {
        DataError::Format(format!(
            "ffmpeg exited with {st} while extracting frames from {}{suf}",
            crate::paths::shown(video_path)
        ))
    })
}

fn slice_transitions(
    tr: &EpisodeTransitions,
    start: usize,
    end_frame: usize,
    dim: usize,
) -> EpisodeTransitions {
    let end = end_frame - 1;
    EpisodeTransitions {
        actions_discrete: if tr.actions_discrete.is_empty() {
            Vec::new()
        } else {
            tr.actions_discrete[start..end].to_vec()
        },
        actions_continuous: if tr.actions_continuous.is_empty() {
            Vec::new()
        } else {
            tr.actions_continuous[start * dim..end * dim].to_vec()
        },
        rewards: tr.rewards.as_ref().map(|r| r[start..end].to_vec()),
        dones: tr.dones.as_ref().map(|d| d[start..end].to_vec()),
    }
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
    let ffmpeg_bin = cfg.ffmpeg_bin.as_deref().unwrap_or_else(|| Path::new("ffmpeg"));
    probe_ffmpeg(ffmpeg_bin)?;

    let claim = crate::unfinished::claim(out_dir)?;
    let scratch = ScratchDirGuard::create(claim.dir().join(".folo-ffmpeg-frames"))?;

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
        std::slice::from_ref(&parsed_log.dim_names),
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
    scratch.finish()?;
    claim.finish()?;
    Ok(report)
}

/// Imports an unlabeled video recording (MP4, MKV, WebM, AVI, ...) without an action log into a
/// passive FOLO world dataset.
///
/// Frames are extracted at `cfg.import.fps` using external `ffmpeg`, optionally resized and split
/// into fixed-length chunks (`cfg.episode_len`), and written with canonical passive
/// `ActionSpace::Discrete { names: vec!["noop".into()] }` transitions (`actions_discrete = 0`,
/// `has_rewards = false`, `has_dones = false`) plus automatic horizontal-flip action symmetry.
pub fn import_video_passive(
    video_path: &Path,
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
    let ffmpeg_bin = cfg.ffmpeg_bin.as_deref().unwrap_or_else(|| Path::new("ffmpeg"));
    probe_ffmpeg(ffmpeg_bin)?;

    let claim = crate::unfinished::claim(out_dir)?;
    let scratch = ScratchDirGuard::create(claim.dir().join(".folo-ffmpeg-frames"))?;

    run_ffmpeg_extract(ffmpeg_bin, video_path, scratch.path(), cfg.import.fps)?;

    let frame_paths = collect_image_files(scratch.path())?;
    if frame_paths.len() < 2 {
        return Err(DataError::Format(format!(
            "ffmpeg extracted {} frames from {} (need at least 2)",
            frame_paths.len(),
            crate::paths::shown(video_path)
        )));
    }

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

    let multi = ranges.len() > 1;
    let source_name = video_path.file_name().and_then(|s| s.to_str()).unwrap_or("video");
    let mut staged = Vec::with_capacity(ranges.len());
    for (ci, &(start, end)) in ranges.iter().enumerate() {
        let id = if multi { format!("{prefix}_{ci:04}") } else { prefix.clone() };
        let meta = serde_json::json!({
            "source_video": source_name,
            "chunk_index": ci,
            "start_frame": start,
            "end_frame": end,
            "fps": cfg.import.fps,
            "passive": true,
        })
        .to_string();
        staged.push(StagedEpisode {
            id,
            frame_paths: frame_paths[start..end].to_vec(),
            transitions: passive_transitions(end - start),
            meta_json: Some(meta),
        });
    }

    let report =
        write_world_dataset_into(&staged, passive_action_space(), false, false, &cfg.import, claim.dir())?;
    scratch.finish()?;
    claim.finish()?;
    Ok(report)
}
