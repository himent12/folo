//! Comprehensive integrity validation for world episode datasets (`check_world`).

use crate::check::Severity;
use crate::dataset::Split;
use crate::error::Result;
use crate::image::is_image_path;
use crate::world::dataset::parse_steps_jsonl;
use crate::world::manifest::{FrameCodec, WORLD_MANIFEST_FILE, WorldManifest, WorldStorage};
use crate::world::scene_cut::{SceneCutConfig, SceneCutDetector};
use crate::world::shard::{FepShard, fnv1a_update};
use crate::world::types::ActionSpace;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// Category of issue discovered by [`check_world`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorldCheckKind {
    /// Directory contains a `.folo-unfinished` marker.
    Unfinished,
    /// `world.yaml` is missing, unreadable, or invalid.
    CorruptManifest,
    /// A `.fep` shard header, index, or FNV-1a digest is invalid.
    CorruptShard,
    /// A `.fep` shard is truncated before its expected end.
    TruncatedShard,
    /// An episode block or `steps.jsonl` is malformed.
    CorruptEpisode,
    /// A frame cannot be decoded or has mismatched byte size.
    CorruptFrame,
    /// An episode has fewer than 2 frames.
    TooFewFrames,
    /// Transition count does not equal `num_frames - 1`.
    TransitionCountMismatch,
    /// A discrete action index or continuous action value is out of range or non-finite.
    OutOfRangeAction,
    /// A reward is NaN or infinite.
    NonFiniteReward,
    /// A done flag byte is outside `0..=2`.
    InvalidDoneFlag,
    /// Two episodes within the same split share an episode ID.
    DuplicateEpisodeId,
    /// Identical episode ID or identical episode payload content appears in multiple splits.
    CrossSplitLeakage,
    /// A split's actions are degenerate (all identical / zero variance).
    DegenerateActions,
    /// A referenced shard or split directory is missing.
    MissingFile,
    /// Other diagnostic issue.
    Other,
    /// An episode contains one or more suspected hard scene cuts (camera/shot switches).
    SceneCut,
}

impl WorldCheckKind {
    /// Severity level of this issue category.
    pub fn severity(self) -> Severity {
        match self {
            WorldCheckKind::DuplicateEpisodeId
            | WorldCheckKind::CrossSplitLeakage
            | WorldCheckKind::DegenerateActions
            | WorldCheckKind::SceneCut
            | WorldCheckKind::Other => Severity::Warning,
            _ => Severity::Error,
        }
    }
}

/// One problem reported by [`check_world`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldCheckIssue {
    /// Problem category.
    pub kind: WorldCheckKind,
    /// Severity level.
    pub severity: Severity,
    /// Split where the problem occurred, if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<Split>,
    /// Episode ID involved, if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episode_id: Option<String>,
    /// File or directory involved.
    pub file: PathBuf,
    /// Human-readable description.
    pub message: String,
    /// Suggested remediation, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

impl WorldCheckIssue {
    fn new(
        kind: WorldCheckKind,
        split: Option<Split>,
        episode_id: Option<&str>,
        file: &Path,
        message: impl Into<String>,
        fix: Option<&str>,
    ) -> Self {
        WorldCheckIssue {
            kind,
            severity: kind.severity(),
            split,
            episode_id: episode_id.map(str::to_string),
            file: file.to_path_buf(),
            message: message.into(),
            fix: fix.map(str::to_string),
        }
    }
}

/// Options controlling [`check_world`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldCheckOptions {
    /// Fully decode every frame to verify image integrity (default `true`).
    pub verify_frames: bool,
    /// Verify the 64-bit FNV-1a payload digest of every `.fep` shard (default `true`).
    pub verify_digests: bool,
    /// Optional shot-boundary / scene-cut check streamed per episode (default `None`).
    pub check_scene_cuts: Option<SceneCutConfig>,
}

impl Default for WorldCheckOptions {
    fn default() -> Self {
        WorldCheckOptions { verify_frames: true, verify_digests: true, check_scene_cuts: None }
    }
}

/// Summary report returned by [`check_world`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldCheckReport {
    /// Dataset root directory.
    pub root: PathBuf,
    /// All detected issues.
    pub issues: Vec<WorldCheckIssue>,
    /// Number of episodes inspected.
    pub episodes_checked: usize,
    /// Number of frames inspected.
    pub frames_checked: usize,
    /// Number of transitions inspected.
    pub transitions_checked: usize,
}

impl WorldCheckReport {
    /// True if any [`Severity::Error`] issue was found.
    pub fn has_errors(&self) -> bool {
        self.issues.iter().any(|i| i.severity == Severity::Error)
    }
    /// Count of [`Severity::Error`] issues.
    pub fn error_count(&self) -> usize {
        self.issues.iter().filter(|i| i.severity == Severity::Error).count()
    }
    /// Count of [`Severity::Warning`] issues.
    pub fn warning_count(&self) -> usize {
        self.issues.iter().filter(|i| i.severity == Severity::Warning).count()
    }
    /// True if zero issues of any severity were reported.
    pub fn is_clean(&self) -> bool {
        self.issues.is_empty()
    }
}

struct CheckCtx<'a> {
    manifest: &'a WorldManifest,
    opts: &'a WorldCheckOptions,
    cut_detector: Option<SceneCutDetector>,
    report: WorldCheckReport,
    id_splits: HashMap<String, Split>,
    hash_splits: HashMap<u64, (Split, String)>,
    split: Split,
    seen_in_split: HashSet<String>,
    discrete_seen: HashSet<u32>,
    cont_min: Vec<f32>,
    cont_max: Vec<f32>,
    split_transitions: usize,
}

impl<'a> CheckCtx<'a> {
    fn push(
        &mut self,
        kind: WorldCheckKind,
        ep: Option<&str>,
        file: &Path,
        msg: impl Into<String>,
        fix: Option<&str>,
    ) {
        self.report.issues.push(WorldCheckIssue::new(kind, Some(self.split), ep, file, msg, fix));
    }

    fn report_scene_cuts(&mut self, ep_id: &str, file: &Path, cut_frames: &[usize]) {
        if cut_frames.is_empty() {
            return;
        }
        let list = cut_frames.iter().map(usize::to_string).collect::<Vec<_>>().join(", ");
        let plural = if cut_frames.len() == 1 { "" } else { "s" };
        self.push(
            WorldCheckKind::SceneCut,
            Some(ep_id),
            file,
            format!(
                "episode `{ep_id}` contains {} suspected scene cut{plural} at frame{plural} [{list}]",
                cut_frames.len()
            ),
            Some("split the episode at scene boundaries before training"),
        );
    }

    fn record_id_dupes(&mut self, ep_id: &str, file: &Path) {
        if !self.seen_in_split.insert(ep_id.to_string()) {
            self.push(
                WorldCheckKind::DuplicateEpisodeId,
                Some(ep_id),
                file,
                format!("duplicate episode id `{ep_id}` in split `{}`", self.split),
                Some("assign unique episode ids"),
            );
        }
        if let Some(&prev) = self.id_splits.get(ep_id) {
            if prev != self.split {
                self.push(
                    WorldCheckKind::CrossSplitLeakage,
                    Some(ep_id),
                    file,
                    format!("episode id `{ep_id}` appears in both `{prev}` and `{}`", self.split),
                    Some("remove the duplicate episode from one split"),
                );
            }
        } else {
            self.id_splits.insert(ep_id.to_string(), self.split);
        }
    }

    fn record_content_leak(&mut self, hash: u64, ep_id: &str, file: &Path) {
        if let Some((prev_split, prev_id)) = self.hash_splits.get(&hash) {
            if *prev_split != self.split {
                let msg = format!(
                    "episode `{ep_id}` in `{}` has identical frames and actions to `{prev_id}` in `{prev_split}`",
                    self.split
                );
                self.push(
                    WorldCheckKind::CrossSplitLeakage,
                    Some(ep_id),
                    file,
                    msg,
                    Some("deduplicate episodes across splits"),
                );
            }
        } else {
            self.hash_splits.insert(hash, (self.split, ep_id.to_string()));
        }
    }

    fn validate_transitions(
        &mut self,
        ep_id: &str,
        file: &Path,
        disc: &[u32],
        cont: &[f32],
        rewards: Option<&[f32]>,
        content_hash: &mut u64,
    ) {
        match &self.manifest.action_space {
            ActionSpace::Discrete { names } => {
                self.report.transitions_checked += disc.len();
                self.split_transitions += disc.len();
                for (t, &a) in disc.iter().enumerate() {
                    *content_hash = fnv1a_update(*content_hash, &a.to_le_bytes());
                    if (a as usize) >= names.len() {
                        self.push(
                            WorldCheckKind::OutOfRangeAction,
                            Some(ep_id),
                            file,
                            format!("episode `{ep_id}` step {t}: discrete action {a} >= {}", names.len()),
                            None,
                        );
                    } else {
                        self.discrete_seen.insert(a);
                    }
                }
            }
            ActionSpace::Continuous { dim, low, high, .. } => {
                let steps = cont.len() / *dim;
                self.report.transitions_checked += steps;
                self.split_transitions += steps;
                for t in 0..steps {
                    for d in 0..*dim {
                        let v = cont[t * *dim + d];
                        *content_hash = fnv1a_update(*content_hash, &v.to_bits().to_le_bytes());
                        if !v.is_finite() || v < low[d] || v > high[d] {
                            self.push(
                                WorldCheckKind::OutOfRangeAction,
                                Some(ep_id),
                                file,
                                format!(
                                    "episode `{ep_id}` step {t} dim {d}: action {v} outside [{}, {}]",
                                    low[d], high[d]
                                ),
                                None,
                            );
                        } else {
                            self.cont_min[d] = self.cont_min[d].min(v);
                            self.cont_max[d] = self.cont_max[d].max(v);
                        }
                    }
                }
            }
        }
        if let Some(rews) = rewards {
            for (t, &r) in rews.iter().enumerate() {
                if !r.is_finite() {
                    self.push(
                        WorldCheckKind::NonFiniteReward,
                        Some(ep_id),
                        file,
                        format!("episode `{ep_id}` step {t}: non-finite reward {r}"),
                        None,
                    );
                }
            }
        }
    }

    fn check_packed_shard(&mut self, path: &Path) {
        let shard = match FepShard::open(path) {
            Ok(s) => s,
            Err(e) => {
                let msg = e.to_string();
                let kind = if msg.contains("truncated") {
                    WorldCheckKind::TruncatedShard
                } else {
                    WorldCheckKind::CorruptShard
                };
                self.push(kind, None, path, msg, Some("rebuild the .fep shard"));
                return;
            }
        };
        if self.opts.verify_digests
            && let Err(e) = shard.verify_digest()
        {
            self.push(
                WorldCheckKind::CorruptShard,
                None,
                path,
                e.to_string(),
                Some("rebuild the .fep shard"),
            );
        }
        if let Err(e) = crate::world::dataset::validate_shard_header(&shard.header(), self.manifest, path) {
            self.push(WorldCheckKind::CorruptShard, None, path, e.to_string(), None);
        }

        for ep in 0..shard.len() {
            let block = match shard.episode(ep) {
                Ok(b) => b,
                Err(e) => {
                    self.push(
                        WorldCheckKind::CorruptEpisode,
                        None,
                        path,
                        format!("episode #{ep}: {e}"),
                        None,
                    );
                    continue;
                }
            };
            let ep_id = block.id.to_string();
            self.report.episodes_checked += 1;
            self.record_id_dupes(&ep_id, path);

            if let Some(det) = self.cut_detector.as_mut() {
                det.reset();
            }
            let codec = shard.header().codec;
            let mut ep_cuts = Vec::new();
            let mut content_hash = 0xcbf2_9ce4_8422_2325u64;
            for f in 0..block.num_frames {
                self.report.frames_checked += 1;
                match block.frame_bytes(f) {
                    Ok(raw) => {
                        content_hash = fnv1a_update(content_hash, raw);
                        let need_cut = self.cut_detector.is_some();
                        if self.opts.verify_frames || need_cut {
                            if codec == FrameCodec::RawRgb24 {
                                let expected = (block.width as usize)
                                    .checked_mul(block.height as usize)
                                    .and_then(|n| n.checked_mul(3));
                                let raw_err = match expected {
                                    None => Some("raw frame dimensions overflow".to_string()),
                                    Some(exp) if raw.len() != exp => Some(format!(
                                        "raw rgb24 frame has {} bytes, expected {exp} ({}x{}x3)",
                                        raw.len(),
                                        block.width,
                                        block.height
                                    )),
                                    Some(_) => None,
                                };
                                if let Some(err_msg) = raw_err {
                                    if self.opts.verify_frames {
                                        self.push(
                                            WorldCheckKind::CorruptFrame,
                                            Some(&ep_id),
                                            path,
                                            format!("episode `{ep_id}` frame {f}: {err_msg}"),
                                            None,
                                        );
                                    }
                                    if let Some(det) = self.cut_detector.as_mut() {
                                        det.reset();
                                        self.push(
                                            WorldCheckKind::Other,
                                            Some(&ep_id),
                                            path,
                                            format!(
                                                "episode `{ep_id}` frame {f}: scene-cut check skipped malformed frame ({err_msg})"
                                            ),
                                            None,
                                        );
                                    }
                                } else {
                                    let cut_err = if let Some(det) = self.cut_detector.as_mut() {
                                        match det.push_rgb24(block.width, block.height, raw) {
                                            Ok(Some(_)) => {
                                                ep_cuts.push(f);
                                                None
                                            }
                                            Ok(None) => None,
                                            Err(e) => {
                                                det.reset();
                                                let _ = det.push_rgb24(block.width, block.height, raw);
                                                Some(e.to_string())
                                            }
                                        }
                                    } else {
                                        None
                                    };
                                    if let Some(err_msg) = cut_err {
                                        self.push(
                                            WorldCheckKind::Other,
                                            Some(&ep_id),
                                            path,
                                            format!(
                                                "episode `{ep_id}` frame {f}: scene-cut check reset ({err_msg})"
                                            ),
                                            None,
                                        );
                                    }
                                }
                            } else {
                                match crate::world::shard::decode_frame_bytes(
                                    raw,
                                    codec,
                                    block.width,
                                    block.height,
                                ) {
                                    Ok(img) => {
                                        let cut_err = if let Some(det) = self.cut_detector.as_mut() {
                                            match det.push(&img) {
                                                Ok(Some(_)) => {
                                                    ep_cuts.push(f);
                                                    None
                                                }
                                                Ok(None) => None,
                                                Err(e) => {
                                                    det.reset();
                                                    let _ = det.push(&img);
                                                    Some(e.to_string())
                                                }
                                            }
                                        } else {
                                            None
                                        };
                                        if let Some(err_msg) = cut_err {
                                            self.push(
                                                WorldCheckKind::Other,
                                                Some(&ep_id),
                                                path,
                                                format!(
                                                    "episode `{ep_id}` frame {f}: scene-cut check reset ({err_msg})"
                                                ),
                                                None,
                                            );
                                        }
                                    }
                                    Err(e) => {
                                        if self.opts.verify_frames {
                                            self.push(
                                                WorldCheckKind::CorruptFrame,
                                                Some(&ep_id),
                                                path,
                                                format!("episode `{ep_id}` frame {f}: {e}"),
                                                None,
                                            );
                                        }
                                        if let Some(det) = self.cut_detector.as_mut() {
                                            det.reset();
                                            self.push(
                                                WorldCheckKind::Other,
                                                Some(&ep_id),
                                                path,
                                                format!(
                                                    "episode `{ep_id}` frame {f}: scene-cut check skipped unreadable frame ({e})"
                                                ),
                                                None,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        self.push(
                            WorldCheckKind::CorruptFrame,
                            Some(&ep_id),
                            path,
                            format!("episode `{ep_id}` frame {f}: {e}"),
                            None,
                        );
                        if let Some(det) = self.cut_detector.as_mut() {
                            det.reset();
                            self.push(
                                WorldCheckKind::Other,
                                Some(&ep_id),
                                path,
                                format!(
                                    "episode `{ep_id}` frame {f}: scene-cut check skipped unreadable frame ({e})"
                                ),
                                None,
                            );
                        }
                    }
                }
            }
            self.report_scene_cuts(&ep_id, path, &ep_cuts);

            let disc = block.discrete_actions().unwrap_or_else(|e| {
                self.push(
                    WorldCheckKind::CorruptEpisode,
                    Some(&ep_id),
                    path,
                    format!("episode `{ep_id}` discrete actions: {e}"),
                    None,
                );
                Vec::new()
            });
            let cont = block.continuous_actions().unwrap_or_else(|e| {
                self.push(
                    WorldCheckKind::CorruptEpisode,
                    Some(&ep_id),
                    path,
                    format!("episode `{ep_id}` continuous actions: {e}"),
                    None,
                );
                Vec::new()
            });
            let rewards = block.rewards().unwrap_or_else(|e| {
                self.push(
                    WorldCheckKind::CorruptEpisode,
                    Some(&ep_id),
                    path,
                    format!("episode `{ep_id}` rewards: {e}"),
                    None,
                );
                None
            });
            if let Err(e) = block.dones() {
                self.push(WorldCheckKind::InvalidDoneFlag, Some(&ep_id), path, e.to_string(), None);
            }
            self.validate_transitions(&ep_id, path, &disc, &cont, rewards.as_deref(), &mut content_hash);
            self.record_content_leak(content_hash, &ep_id, path);
        }
    }

    fn check_frames_path(&mut self, dir: &Path) {
        if let Err(e) = crate::guard::check(dir) {
            self.push(WorldCheckKind::CorruptEpisode, None, dir, e.to_string(), None);
            return;
        }
        if !dir.is_dir() {
            self.push(
                WorldCheckKind::CorruptEpisode,
                None,
                dir,
                format!(
                    "expected frames split directory at {}, found non-directory",
                    crate::paths::shown(dir)
                ),
                None,
            );
            return;
        }
        let ep_dirs: Vec<PathBuf> = if dir.join("frames").is_dir() || dir.join("steps.jsonl").is_file() {
            vec![dir.to_path_buf()]
        } else {
            let rd = match std::fs::read_dir(dir) {
                Ok(rd) => rd,
                Err(e) => {
                    self.push(
                        WorldCheckKind::CorruptEpisode,
                        None,
                        dir,
                        format!("failed to read frames split directory: {e}"),
                        None,
                    );
                    return;
                }
            };
            let mut subs = Vec::new();
            for entry in rd {
                match entry {
                    Ok(e) => {
                        let p = e.path();
                        if p.is_dir() {
                            subs.push(p);
                        }
                    }
                    Err(e) => self.push(
                        WorldCheckKind::CorruptEpisode,
                        None,
                        dir,
                        format!("failed to read directory entry: {e}"),
                        None,
                    ),
                }
            }
            subs.sort();
            subs
        };

        for ep_dir in ep_dirs {
            let ep_id = ep_dir.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
            if let Err(e) = crate::guard::check(&ep_dir) {
                self.push(WorldCheckKind::CorruptEpisode, Some(&ep_id), &ep_dir, e.to_string(), None);
                continue;
            }
            self.report.episodes_checked += 1;
            self.record_id_dupes(&ep_id, &ep_dir);

            let frames_dir = ep_dir.join("frames");
            if let Err(e) = crate::guard::check(&frames_dir) {
                self.push(WorldCheckKind::CorruptEpisode, Some(&ep_id), &frames_dir, e.to_string(), None);
                continue;
            }
            let mut frames: Vec<PathBuf> = std::fs::read_dir(&frames_dir)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && is_image_path(p))
                .collect();
            frames.sort();
            if frames.len() < 2 {
                self.push(
                    WorldCheckKind::TooFewFrames,
                    Some(&ep_id),
                    &frames_dir,
                    format!("episode `{ep_id}` has {} frames (need >= 2)", frames.len()),
                    None,
                );
                continue;
            }
            if let Some(det) = self.cut_detector.as_mut() {
                det.reset();
            }
            let mut ep_cuts = Vec::new();
            let mut content_hash = 0xcbf2_9ce4_8422_2325u64;
            for (frame_idx, f) in frames.iter().enumerate() {
                self.report.frames_checked += 1;
                if let Err(e) = crate::guard::check(f) {
                    self.push(WorldCheckKind::CorruptFrame, Some(&ep_id), f, e.to_string(), None);
                    if let Some(det) = self.cut_detector.as_mut() {
                        det.reset();
                        self.push(
                            WorldCheckKind::Other,
                            Some(&ep_id),
                            f,
                            format!(
                                "episode `{ep_id}` frame {frame_idx}: scene-cut check skipped unreadable frame ({e})"
                            ),
                            None,
                        );
                    }
                    continue;
                }
                match std::fs::read(f) {
                    Ok(raw) => {
                        content_hash = fnv1a_update(content_hash, &raw);
                        let need_cut = self.cut_detector.is_some();
                        if self.opts.verify_frames || need_cut {
                            match crate::image::decode(&raw) {
                                Ok(img) => {
                                    let cut_err = if let Some(det) = self.cut_detector.as_mut() {
                                        match det.push(&img) {
                                            Ok(Some(_)) => {
                                                ep_cuts.push(frame_idx);
                                                None
                                            }
                                            Ok(None) => None,
                                            Err(e) => {
                                                det.reset();
                                                let _ = det.push(&img);
                                                Some(e.to_string())
                                            }
                                        }
                                    } else {
                                        None
                                    };
                                    if let Some(err_msg) = cut_err {
                                        self.push(
                                            WorldCheckKind::Other,
                                            Some(&ep_id),
                                            f,
                                            format!(
                                                "episode `{ep_id}` frame {frame_idx}: scene-cut check reset ({err_msg})"
                                            ),
                                            None,
                                        );
                                    }
                                }
                                Err(e) => {
                                    if self.opts.verify_frames {
                                        self.push(
                                            WorldCheckKind::CorruptFrame,
                                            Some(&ep_id),
                                            f,
                                            e.to_string(),
                                            None,
                                        );
                                    }
                                    if let Some(det) = self.cut_detector.as_mut() {
                                        det.reset();
                                        self.push(
                                            WorldCheckKind::Other,
                                            Some(&ep_id),
                                            f,
                                            format!(
                                                "episode `{ep_id}` frame {frame_idx}: scene-cut check skipped unreadable frame ({e})"
                                            ),
                                            None,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        self.push(WorldCheckKind::CorruptFrame, Some(&ep_id), f, e.to_string(), None);
                        if let Some(det) = self.cut_detector.as_mut() {
                            det.reset();
                            self.push(
                                WorldCheckKind::Other,
                                Some(&ep_id),
                                f,
                                format!(
                                    "episode `{ep_id}` frame {frame_idx}: scene-cut check skipped unreadable frame ({e})"
                                ),
                                None,
                            );
                        }
                    }
                }
            }
            self.report_scene_cuts(&ep_id, &ep_dir, &ep_cuts);
            let steps_path = ep_dir.join("steps.jsonl");
            match parse_steps_jsonl(
                &steps_path,
                frames.len() - 1,
                &self.manifest.action_space,
                self.manifest.has_rewards,
                self.manifest.has_dones,
            ) {
                Ok(tr) => {
                    self.validate_transitions(
                        &ep_id,
                        &steps_path,
                        &tr.actions_discrete,
                        &tr.actions_continuous,
                        tr.rewards.as_deref(),
                        &mut content_hash,
                    );
                    self.record_content_leak(content_hash, &ep_id, &ep_dir);
                }
                Err(e) => {
                    let msg = e.to_string();
                    let kind = if msg.contains("expected") && msg.contains("transitions") {
                        WorldCheckKind::TransitionCountMismatch
                    } else {
                        WorldCheckKind::CorruptEpisode
                    };
                    self.push(kind, Some(&ep_id), &steps_path, msg, None);
                }
            }
        }
    }
}

/// Validates a world dataset on disk (either a `world.yaml` path or a dataset directory).
///
/// Unlike [`crate::world::dataset::open_world`], this inspects every shard, episode, transition, action range,
/// reward finiteness, duplicate ID, cross-split leakage, and action degeneracy without mutating any files.
pub fn check_world(path: &Path, opts: &WorldCheckOptions) -> Result<WorldCheckReport> {
    let cut_detector = opts.check_scene_cuts.map(SceneCutDetector::new).transpose()?;
    let (root, manifest_path) = if path.is_file() {
        (path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf(), path.to_path_buf())
    } else {
        let yaml = if path.join(WORLD_MANIFEST_FILE).is_file() {
            path.join(WORLD_MANIFEST_FILE)
        } else if path.join("world.yml").is_file() {
            path.join("world.yml")
        } else {
            path.join(WORLD_MANIFEST_FILE)
        };
        (path.to_path_buf(), yaml)
    };

    let mut report = WorldCheckReport {
        root: root.clone(),
        issues: Vec::new(),
        episodes_checked: 0,
        frames_checked: 0,
        transitions_checked: 0,
    };

    if crate::unfinished::check(&root).is_err() {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::Unfinished,
            None,
            None,
            &root.join(crate::unfinished::MARKER),
            format!("{} holds an unfinished dataset marker", crate::paths::shown(&root)),
            Some(crate::unfinished::HINT),
        ));
    }

    if !manifest_path.is_file() {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::CorruptManifest,
            None,
            None,
            &manifest_path,
            format!("missing manifest {}", crate::paths::shown(&manifest_path)),
            Some("create or regenerate world.yaml"),
        ));
        return Ok(report);
    }

    let manifest = match WorldManifest::read_from(&manifest_path) {
        Ok(m) => m,
        Err(e) => {
            report.issues.push(WorldCheckIssue::new(
                WorldCheckKind::CorruptManifest,
                None,
                None,
                &manifest_path,
                e.to_string(),
                Some("fix world.yaml schema and values"),
            ));
            return Ok(report);
        }
    };

    let dim = manifest.action_space.size();
    let mut ctx = CheckCtx {
        manifest: &manifest,
        opts,
        cut_detector,
        report,
        id_splits: HashMap::new(),
        hash_splits: HashMap::new(),
        split: Split::Train,
        seen_in_split: HashSet::new(),
        discrete_seen: HashSet::new(),
        cont_min: Vec::new(),
        cont_max: Vec::new(),
        split_transitions: 0,
    };

    for split in Split::ALL {
        let rels = manifest.splits.paths(split);
        if rels.is_empty() {
            continue;
        }
        ctx.split = split;
        ctx.seen_in_split.clear();
        ctx.discrete_seen.clear();
        ctx.cont_min = vec![f32::INFINITY; dim];
        ctx.cont_max = vec![f32::NEG_INFINITY; dim];
        ctx.split_transitions = 0;

        for rel in rels {
            let full = root.join(rel);
            if !full.exists() {
                ctx.push(
                    WorldCheckKind::MissingFile,
                    None,
                    &full,
                    format!("referenced path {} does not exist", crate::paths::shown(&full)),
                    Some("remove the missing path from world.yaml or restore the file"),
                );
                continue;
            }
            match manifest.storage {
                WorldStorage::Packed => ctx.check_packed_shard(&full),
                WorldStorage::Frames => ctx.check_frames_path(&full),
            }
        }

        if ctx.split_transitions >= 2 {
            let degenerate = match &manifest.action_space {
                ActionSpace::Discrete { names } => names.len() > 1 && ctx.discrete_seen.len() <= 1,
                ActionSpace::Continuous { dim, .. } => (0..*dim).all(|d| {
                    ctx.cont_min[d].is_finite()
                        && ctx.cont_max[d].is_finite()
                        && ctx.cont_min[d] == ctx.cont_max[d]
                }),
            };
            if degenerate {
                ctx.push(
                    WorldCheckKind::DegenerateActions,
                    None,
                    &manifest_path,
                    format!(
                        "split `{split}` has degenerate actions (constant across all {} transitions)",
                        ctx.split_transitions
                    ),
                    Some("verify action recording or policy exploration"),
                );
            }
        }
    }

    Ok(ctx.report)
}
