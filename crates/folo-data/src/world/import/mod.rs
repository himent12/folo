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

use crate::dataset::{guarded_is_dir, guarded_is_file};
use crate::error::{DataError, Result};
use crate::image::is_image_path;
use crate::world::augment::{FlipActionMap, ResizeMode};
use crate::world::dataset::EpisodeTransitions;
use crate::world::import::align::{align_records_to_frames, resolve_action_space_and_transitions};
use crate::world::import::log::{ParsedLog, parse_action_log};
use crate::world::import::writer::{StagedEpisode, sanitize_episode_id, write_world_dataset_into};
use crate::world::manifest::{FrameCodec, WorldManifest, WorldStorage};
use crate::world::types::ActionSpace;
use crate::world::{bail_cfg, bail_fmt, guard_io};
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
            bail_cfg!("fps must be positive and finite, got {}", self.fps);
        }
        if self.storage == WorldStorage::Frames && self.codec == FrameCodec::RawRgb24 {
            bail_cfg!("loose `frames` storage requires `png` or `jpeg` codec (use `packed` for `raw_rgb24`)");
        }
        if !(1..=100).contains(&self.jpeg_quality) {
            bail_cfg!("jpeg_quality must be in 1..=100, got {}", self.jpeg_quality);
        }
        if self.max_shard_bytes == 0 {
            bail_cfg!("max_shard_bytes must be > 0");
        }
        if let Some([w, h]) = self.target_size
            && (w == 0 || h == 0)
        {
            bail_cfg!("target_size must be non-zero, got [{w}, {h}]");
        }
        for (name, v) in [("val_fraction", self.val_fraction), ("test_fraction", self.test_fraction)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                bail_cfg!("{name} must be in [0, 1], got {v}");
            }
        }
        if self.val_fraction + self.test_fraction > 1.0 + 1e-5 {
            bail_cfg!(
                "val_fraction ({}) + test_fraction ({}) must be <= 1.0",
                self.val_fraction,
                self.test_fraction
            );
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
    let ((ab, bb), (mut i, mut j)) = ((a.as_bytes(), b.as_bytes()), (0usize, 0usize));
    fn digits<'a>(s: &'a [u8], idx: &mut usize) -> (&'a [u8], &'a [u8]) {
        let start = *idx;
        while *idx < s.len() && s[*idx].is_ascii_digit() {
            *idx += 1;
        }
        let raw = &s[start..*idx];
        (raw, &raw[raw.iter().position(|&c| c != b'0').unwrap_or(raw.len())..])
    }
    while i < ab.len() && j < bb.len() {
        let ord = if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let ((ar, asig), (br, bsig)) = (digits(ab, &mut i), digits(bb, &mut j));
            asig.len().cmp(&bsig.len()).then_with(|| asig.cmp(bsig)).then_with(|| ar.len().cmp(&br.len()))
        } else {
            let o = ab[i].cmp(&bb[j]);
            i += 1;
            j += 1;
            o
        };
        if ord != Ordering::Equal {
            return ord;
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
    let mut paths = matching_paths(dir, |p| p.is_file() && is_image_path(p))?;
    sort_paths_naturally(&mut paths);
    Ok(paths)
}

fn matching_paths(dir: &Path, include: impl Fn(&Path) -> bool) -> Result<Vec<PathBuf>> {
    guard_io(dir)?;
    Ok(std::fs::read_dir(dir)
        .map_err(|e| DataError::io(dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| crate::guard::check(p).is_ok() && include(p))
        .collect())
}

fn find_frames_dir_or_self(ep_dir: &Path) -> Result<Option<Vec<PathBuf>>> {
    for sub in ["frames", "images"] {
        let cand = ep_dir.join(sub);
        if guarded_is_dir(&cand) {
            let imgs = collect_image_files(&cand)?;
            if !imgs.is_empty() {
                return Ok(Some(imgs));
            }
        }
    }
    let direct = collect_image_files(ep_dir)?;
    Ok((!direct.is_empty()).then_some(direct))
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
        guard_io(&resolved)?;
        if resolved.is_file() {
            return Ok(Some(resolved));
        }
        return Err(DataError::io(
            &resolved,
            std::io::Error::new(std::io::ErrorKind::NotFound, "configured action log file not found"),
        ));
    }
    if let Some(found) = DEFAULT_LOG_NAMES.iter().map(|n| ep_dir.join(n)).find(|p| guarded_is_file(p)) {
        return Ok(Some(found));
    }
    // Fallback: a unique .csv / .jsonl / .ndjson / .tsv file in ep_dir (excluding episodes.jsonl).
    let mut candidates = matching_paths(ep_dir, |p| {
        p.is_file()
            && !p
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("episodes.jsonl"))
            && p.extension().and_then(|s| s.to_str()).is_some_and(|e| {
                matches!(e.to_ascii_lowercase().as_str(), "csv" | "tsv" | "jsonl" | "ndjson")
            })
    })?;
    Ok(if candidates.len() == 1 { candidates.pop() } else { None })
}

pub(crate) struct RawEpisode {
    pub(crate) id: String,
    pub(crate) frame_paths: Vec<PathBuf>,
    pub(crate) log: ParsedLog,
    pub(crate) meta_json: Option<String>,
}

fn episode_frames(ep_dir: &Path) -> Result<Vec<PathBuf>> {
    guard_io(ep_dir)?;
    find_frames_dir_or_self(ep_dir)?.ok_or_else(|| {
        DataError::Format(format!(
            "no image frames found in episode directory {}",
            crate::paths::shown(ep_dir)
        ))
    })
}

fn episode_metadata(ep_dir: &Path, fallback_idx: usize) -> Result<(String, Option<String>)> {
    let raw_id = ep_dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let id = sanitize_episode_id(raw_id, fallback_idx);
    let meta_path = ep_dir.join("meta.json");
    let meta_json = guarded_is_file(&meta_path)
        .then(|| std::fs::read_to_string(&meta_path).map_err(|e| DataError::io(&meta_path, e)))
        .transpose()?;
    Ok((id, meta_json))
}

pub(crate) fn load_single_episode_dir(
    ep_dir: &Path,
    cfg: &WorldImportConfig,
    fallback_idx: usize,
) -> Result<RawEpisode> {
    let frames = episode_frames(ep_dir)?;
    let log_path = find_log_file(ep_dir, cfg.log_file.as_deref())?.ok_or_else(|| {
        DataError::Format(format!(
            "no CSV or JSONL action log found in episode directory {}",
            crate::paths::shown(ep_dir)
        ))
    })?;
    let parsed = parse_action_log(&log_path, &cfg.mapping)?;
    let log = align_records_to_frames(parsed, frames.len(), cfg, &crate::paths::shown(ep_dir))?;
    let (id, meta_json) = episode_metadata(ep_dir, fallback_idx)?;
    Ok(RawEpisode { id, frame_paths: frames, log, meta_json })
}

fn list_sorted_subdirs(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut subdirs = matching_paths(dir, |p| {
        p.is_dir() && !p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with('.'))
    })?;
    sort_paths_naturally(&mut subdirs);
    Ok(subdirs)
}

fn looks_like_episode_dir(dir: &Path, explicit_log: Option<&Path>) -> Result<bool> {
    if crate::guard::check(dir).is_err() || find_frames_dir_or_self(dir)?.is_none() {
        return Ok(false);
    }
    if let Some(p) = explicit_log {
        return Ok(guarded_is_file(&if p.is_absolute() { p.to_path_buf() } else { dir.join(p) }));
    }
    Ok(find_log_file(dir, None)?.is_some())
}

fn write_claimed(
    staged: &[StagedEpisode],
    space: ActionSpace,
    has_rewards: bool,
    has_dones: bool,
    cfg: &WorldImportConfig,
    out_dir: &Path,
) -> Result<WorldImportReport> {
    let claim = crate::unfinished::claim(out_dir)?;
    let report = write_world_dataset_into(staged, space, has_rewards, has_dones, cfg, claim.dir())?;
    claim.finish()?;
    Ok(report)
}

pub(crate) fn finalize_raw_episodes(
    raws: Vec<RawEpisode>,
    out_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<WorldImportReport> {
    if raws.is_empty() {
        bail_fmt!("no episodes found to import");
    }
    let logs: Vec<_> = raws.iter().map(|r| &r.log).collect();
    let (has_rewards, has_dones) = (logs.iter().any(|l| l.has_rewards), logs.iter().any(|l| l.has_dones));
    let (space, transitions) =
        resolve_action_space_and_transitions(&logs, cfg.action_space.as_ref(), has_rewards, has_dones)?;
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
    write_claimed(&staged, space, has_rewards, has_dones, cfg, out_dir)
}

/// Imports a single episode directory (`frames/` + action log) or a parent folder of episode directories.
pub fn import_frames_with_log(
    src_dir: &Path,
    out_dir: &Path,
    cfg: &WorldImportConfig,
) -> Result<WorldImportReport> {
    let raws = load_episodes(
        src_dir,
        cfg,
        |d| looks_like_episode_dir(d, cfg.log_file.as_deref()),
        |d, i| load_single_episode_dir(d, cfg, i),
        "episode directories (frames + CSV/JSONL action log)",
    )?;
    finalize_raw_episodes(raws, out_dir, cfg)
}

// Prefer a single episode, then immediate children, then the episodes/ subfolder.
fn load_episodes<T>(
    src_dir: &Path,
    cfg: &WorldImportConfig,
    matches: impl Fn(&Path) -> Result<bool>,
    load: impl Fn(&Path, usize) -> Result<T>,
    description: &str,
) -> Result<Vec<T>> {
    cfg.validate()?;
    guard_io(src_dir)?;
    if !src_dir.is_dir() {
        return Err(DataError::io(
            src_dir,
            std::io::Error::new(std::io::ErrorKind::NotFound, "source directory does not exist"),
        ));
    }
    if matches(src_dir)? {
        return Ok(vec![load(src_dir, 0)?]);
    }

    let collect_eps = |dir: &Path| -> Result<Vec<PathBuf>> {
        let mut out = Vec::new();
        for d in list_sorted_subdirs(dir)? {
            if matches(&d)? {
                out.push(d);
            }
        }
        Ok(out)
    };
    let mut ep_dirs = collect_eps(src_dir)?;
    let episodes_sub = src_dir.join("episodes");
    if ep_dirs.is_empty() && guarded_is_dir(&episodes_sub) {
        ep_dirs = collect_eps(&episodes_sub)?;
    }
    if ep_dirs.is_empty() {
        bail_fmt!("no {description} found in {}", crate::paths::shown(src_dir));
    }
    ep_dirs.iter().enumerate().map(|(i, d)| load(d, i)).collect()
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
    let frames = episode_frames(ep_dir)?;
    if frames.len() < 2 {
        bail_fmt!(
            "episode directory {} has {} frame(s) (need at least 2)",
            crate::paths::shown(ep_dir),
            frames.len()
        );
    }
    let (id, meta_json) = episode_metadata(ep_dir, fallback_idx)?;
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
    let staged = load_episodes(
        src_dir,
        cfg,
        |d| Ok(find_frames_dir_or_self(d)?.is_some()),
        load_single_passive_episode_dir,
        "image frame directories",
    )?;
    write_claimed(&staged, passive_action_space(), false, false, cfg, out_dir)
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

        let cfg =
            WorldImportConfig { val_fraction: 0.0, test_fraction: 0.0, fps: 10.0, ..Default::default() };
        let report = import_frames_passive(src.path(), out.path(), &cfg).unwrap();
        assert_eq!(
            (
                report.episodes,
                report.frames,
                report.transitions,
                &report.manifest.action_space,
                report.manifest.has_rewards,
                report.manifest.has_dones,
                &report.inferred_flip_action_map,
            ),
            (
                [2, 0, 0],
                [10, 0, 0],
                [8, 0, 0],
                &ActionSpace::Discrete { names: vec!["noop".into()] },
                false,
                false,
                &Some(FlipActionMap::Discrete { perm: vec![0] }),
            )
        );

        let loaded = open_world(out.path()).unwrap();
        let tr0 = loaded.train.get_transitions(0).unwrap();
        assert_eq!(
            (loaded.train.len(), tr0.actions_discrete, tr0.rewards, tr0.dones),
            (2, vec![0u32; 4], None, None)
        );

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
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
        let batches: Vec<_> = loader.epoch(0).collect::<Result<Vec<_>>>().unwrap();
        assert!(!batches.is_empty() && batches.iter().all(|b| b.actions_discrete.iter().all(|&a| a == 0)));
    }
}
