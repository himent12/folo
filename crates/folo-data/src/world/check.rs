//! Comprehensive integrity validation for world episode datasets (`check_world`).

use crate::check::Severity;
use crate::dataset::Split;
use crate::error::Result;
use crate::image::is_image_path;
use crate::world::dataset::parse_steps_jsonl;
use crate::world::manifest::{WORLD_MANIFEST_FILE, WorldManifest, WorldStorage};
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
}

impl WorldCheckKind {
    /// Severity level of this issue category.
    pub fn severity(self) -> Severity {
        match self {
            WorldCheckKind::Unfinished
            | WorldCheckKind::CorruptManifest
            | WorldCheckKind::CorruptShard
            | WorldCheckKind::TruncatedShard
            | WorldCheckKind::CorruptEpisode
            | WorldCheckKind::CorruptFrame
            | WorldCheckKind::TooFewFrames
            | WorldCheckKind::TransitionCountMismatch
            | WorldCheckKind::OutOfRangeAction
            | WorldCheckKind::NonFiniteReward
            | WorldCheckKind::InvalidDoneFlag
            | WorldCheckKind::MissingFile => Severity::Error,
            WorldCheckKind::DuplicateEpisodeId
            | WorldCheckKind::CrossSplitLeakage
            | WorldCheckKind::DegenerateActions
            | WorldCheckKind::Other => Severity::Warning,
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
        episode_id: Option<String>,
        file: &Path,
        message: String,
        fix: Option<String>,
    ) -> Self {
        WorldCheckIssue {
            kind,
            severity: kind.severity(),
            split,
            episode_id,
            file: file.to_path_buf(),
            message,
            fix,
        }
    }
}

/// Options controlling [`check_world`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldCheckOptions {
    /// Fully decode every frame to verify image integrity (default `true`).
    pub verify_frames: bool,
    /// Verify the 64-bit FNV-1a payload digest of every `.fep` shard (default `true`).
    pub verify_digests: bool,
}

impl Default for WorldCheckOptions {
    fn default() -> Self {
        WorldCheckOptions { verify_frames: true, verify_digests: true }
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

/// Validates a world dataset on disk (either a `world.yaml` path or a dataset directory).
///
/// Unlike [`crate::world::dataset::open_world`], this inspects every shard, episode, transition, action range,
/// reward finiteness, duplicate ID, cross-split leakage, and action degeneracy without mutating any files.
pub fn check_world(path: &Path, opts: &WorldCheckOptions) -> Result<WorldCheckReport> {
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
            Some(crate::unfinished::HINT.into()),
        ));
    }

    if !manifest_path.is_file() {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::CorruptManifest,
            None,
            None,
            &manifest_path,
            format!("missing manifest {}", crate::paths::shown(&manifest_path)),
            Some("create or regenerate world.yaml".into()),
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
                Some("fix world.yaml schema and values".into()),
            ));
            return Ok(report);
        }
    };

    let mut id_splits: HashMap<String, Split> = HashMap::new();
    let mut hash_splits: HashMap<u64, (Split, String)> = HashMap::new();

    for split in Split::ALL {
        let rels = manifest.splits.paths(split);
        if rels.is_empty() {
            continue;
        }
        let mut seen_in_split: HashSet<String> = HashSet::new();
        let mut discrete_seen: HashSet<u32> = HashSet::new();
        let mut cont_min: Vec<f32> = vec![f32::INFINITY; manifest.action_space.size()];
        let mut cont_max: Vec<f32> = vec![f32::NEG_INFINITY; manifest.action_space.size()];
        let mut split_transitions = 0usize;

        for rel in rels {
            let full = root.join(rel);
            if !full.exists() {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::MissingFile,
                    Some(split),
                    None,
                    &full,
                    format!("referenced path {} does not exist", crate::paths::shown(&full)),
                    Some("remove the missing path from world.yaml or restore the file".into()),
                ));
                continue;
            }
            match manifest.storage {
                WorldStorage::Packed => check_packed_shard(
                    &full,
                    split,
                    &manifest,
                    opts,
                    &mut report,
                    &mut seen_in_split,
                    &mut id_splits,
                    &mut hash_splits,
                    &mut discrete_seen,
                    &mut cont_min,
                    &mut cont_max,
                    &mut split_transitions,
                ),
                WorldStorage::Frames => check_frames_path(
                    &full,
                    split,
                    &manifest,
                    opts,
                    &mut report,
                    &mut seen_in_split,
                    &mut id_splits,
                    &mut hash_splits,
                    &mut discrete_seen,
                    &mut cont_min,
                    &mut cont_max,
                    &mut split_transitions,
                ),
            }
        }

        if split_transitions >= 2 {
            let degenerate = match &manifest.action_space {
                ActionSpace::Discrete { names } => names.len() > 1 && discrete_seen.len() <= 1,
                ActionSpace::Continuous { dim, .. } => (0..*dim).all(|d| {
                    cont_min[d].is_finite() && cont_max[d].is_finite() && cont_min[d] == cont_max[d]
                }),
            };
            if degenerate {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::DegenerateActions,
                    Some(split),
                    None,
                    &manifest_path,
                    format!("split `{split}` has degenerate actions (constant across all {split_transitions} transitions)"),
                    Some("verify action recording or policy exploration".into()),
                ));
            }
        }
    }

    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn check_packed_shard(
    path: &Path,
    split: Split,
    manifest: &WorldManifest,
    opts: &WorldCheckOptions,
    report: &mut WorldCheckReport,
    seen_in_split: &mut HashSet<String>,
    id_splits: &mut HashMap<String, Split>,
    hash_splits: &mut HashMap<u64, (Split, String)>,
    discrete_seen: &mut HashSet<u32>,
    cont_min: &mut [f32],
    cont_max: &mut [f32],
    split_transitions: &mut usize,
) {
    let shard = match FepShard::open(path) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let kind = if msg.contains("truncated") {
                WorldCheckKind::TruncatedShard
            } else {
                WorldCheckKind::CorruptShard
            };
            report.issues.push(WorldCheckIssue::new(
                kind,
                Some(split),
                None,
                path,
                msg,
                Some("rebuild the .fep shard".into()),
            ));
            return;
        }
    };
    if opts.verify_digests
        && let Err(e) = shard.verify_digest()
    {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::CorruptShard,
            Some(split),
            None,
            path,
            e.to_string(),
            Some("rebuild the .fep shard".into()),
        ));
    }
    let hdr = shard.header();
    if let Err(e) = crate::world::dataset::validate_shard_header(&hdr, manifest, path) {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::CorruptShard,
            Some(split),
            None,
            path,
            e.to_string(),
            None,
        ));
    }

    for ep in 0..shard.len() {
        let block = match shard.episode(ep) {
            Ok(b) => b,
            Err(e) => {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptEpisode,
                    Some(split),
                    None,
                    path,
                    format!("episode #{ep}: {e}"),
                    None,
                ));
                continue;
            }
        };
        let ep_id = block.id.to_string();
        report.episodes_checked += 1;
        record_id_dupes(&ep_id, split, path, seen_in_split, id_splits, report);

        let mut content_hash = 0xcbf2_9ce4_8422_2325u64;
        for f in 0..block.num_frames {
            report.frames_checked += 1;
            match block.frame_bytes(f) {
                Ok(raw) => {
                    content_hash = fnv1a_update(content_hash, raw);
                    if opts.verify_frames
                        && let Err(e) = shard.decode_frame(ep, f)
                    {
                        report.issues.push(WorldCheckIssue::new(
                            WorldCheckKind::CorruptFrame,
                            Some(split),
                            Some(ep_id.clone()),
                            path,
                            format!("episode `{ep_id}` frame {f}: {e}"),
                            None,
                        ));
                    }
                }
                Err(e) => {
                    report.issues.push(WorldCheckIssue::new(
                        WorldCheckKind::CorruptFrame,
                        Some(split),
                        Some(ep_id.clone()),
                        path,
                        format!("episode `{ep_id}` frame {f}: {e}"),
                        None,
                    ));
                }
            }
        }

        let disc = match block.discrete_actions() {
            Ok(v) => v,
            Err(e) => {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptEpisode,
                    Some(split),
                    Some(ep_id.clone()),
                    path,
                    format!("episode `{ep_id}` discrete actions: {e}"),
                    None,
                ));
                Vec::new()
            }
        };
        let cont = match block.continuous_actions() {
            Ok(v) => v,
            Err(e) => {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptEpisode,
                    Some(split),
                    Some(ep_id.clone()),
                    path,
                    format!("episode `{ep_id}` continuous actions: {e}"),
                    None,
                ));
                Vec::new()
            }
        };
        let rewards = match block.rewards() {
            Ok(v) => v,
            Err(e) => {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptEpisode,
                    Some(split),
                    Some(ep_id.clone()),
                    path,
                    format!("episode `{ep_id}` rewards: {e}"),
                    None,
                ));
                None
            }
        };
        match block.dones() {
            Ok(_) => {}
            Err(e) => report.issues.push(WorldCheckIssue::new(
                WorldCheckKind::InvalidDoneFlag,
                Some(split),
                Some(ep_id.clone()),
                path,
                e.to_string(),
                None,
            )),
        }
        validate_transitions(
            &ep_id,
            split,
            path,
            &manifest.action_space,
            &disc,
            &cont,
            rewards.as_deref(),
            &mut content_hash,
            report,
            discrete_seen,
            cont_min,
            cont_max,
            split_transitions,
        );
        record_content_leak(content_hash, &ep_id, split, path, hash_splits, report);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_frames_path(
    dir: &Path,
    split: Split,
    manifest: &WorldManifest,
    opts: &WorldCheckOptions,
    report: &mut WorldCheckReport,
    seen_in_split: &mut HashSet<String>,
    id_splits: &mut HashMap<String, Split>,
    hash_splits: &mut HashMap<u64, (Split, String)>,
    discrete_seen: &mut HashSet<u32>,
    cont_min: &mut [f32],
    cont_max: &mut [f32],
    split_transitions: &mut usize,
) {
    if let Err(e) = crate::guard::check(dir) {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::CorruptEpisode,
            Some(split),
            None,
            dir,
            e.to_string(),
            None,
        ));
        return;
    }
    if !dir.is_dir() {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::CorruptEpisode,
            Some(split),
            None,
            dir,
            format!("expected frames split directory at {}, found non-directory", crate::paths::shown(dir)),
            None,
        ));
        return;
    }
    let ep_dirs: Vec<PathBuf> = if dir.join("frames").is_dir() || dir.join("steps.jsonl").is_file() {
        vec![dir.to_path_buf()]
    } else {
        let rd = match std::fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(e) => {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptEpisode,
                    Some(split),
                    None,
                    dir,
                    format!("failed to read frames split directory: {e}"),
                    None,
                ));
                return;
            }
        };
        let mut subs: Vec<PathBuf> = Vec::new();
        for entry in rd {
            match entry {
                Ok(e) => {
                    let p = e.path();
                    if p.is_dir() {
                        subs.push(p);
                    }
                }
                Err(e) => report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptEpisode,
                    Some(split),
                    None,
                    dir,
                    format!("failed to read directory entry: {e}"),
                    None,
                )),
            }
        }
        subs.sort();
        subs
    };

    for ep_dir in ep_dirs {
        let ep_id = ep_dir.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
        if let Err(e) = crate::guard::check(&ep_dir) {
            report.issues.push(WorldCheckIssue::new(
                WorldCheckKind::CorruptEpisode,
                Some(split),
                Some(ep_id),
                &ep_dir,
                e.to_string(),
                None,
            ));
            continue;
        }
        report.episodes_checked += 1;
        record_id_dupes(&ep_id, split, &ep_dir, seen_in_split, id_splits, report);

        let frames_dir = ep_dir.join("frames");
        if let Err(e) = crate::guard::check(&frames_dir) {
            report.issues.push(WorldCheckIssue::new(
                WorldCheckKind::CorruptEpisode,
                Some(split),
                Some(ep_id),
                &frames_dir,
                e.to_string(),
                None,
            ));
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
            report.issues.push(WorldCheckIssue::new(
                WorldCheckKind::TooFewFrames,
                Some(split),
                Some(ep_id.clone()),
                &frames_dir,
                format!("episode `{ep_id}` has {} frames (need >= 2)", frames.len()),
                None,
            ));
            continue;
        }
        let mut content_hash = 0xcbf2_9ce4_8422_2325u64;
        for f in &frames {
            report.frames_checked += 1;
            if let Err(e) = crate::guard::check(f) {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptFrame,
                    Some(split),
                    Some(ep_id.clone()),
                    f,
                    e.to_string(),
                    None,
                ));
                continue;
            }
            match std::fs::read(f) {
                Ok(raw) => {
                    content_hash = fnv1a_update(content_hash, &raw);
                    if opts.verify_frames
                        && let Err(e) = crate::image::decode(&raw)
                    {
                        report.issues.push(WorldCheckIssue::new(
                            WorldCheckKind::CorruptFrame,
                            Some(split),
                            Some(ep_id.clone()),
                            f,
                            e.to_string(),
                            None,
                        ));
                    }
                }
                Err(e) => report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::CorruptFrame,
                    Some(split),
                    Some(ep_id.clone()),
                    f,
                    e.to_string(),
                    None,
                )),
            }
        }
        let steps_path = ep_dir.join("steps.jsonl");
        match parse_steps_jsonl(
            &steps_path,
            frames.len() - 1,
            &manifest.action_space,
            manifest.has_rewards,
            manifest.has_dones,
        ) {
            Ok(tr) => {
                validate_transitions(
                    &ep_id,
                    split,
                    &steps_path,
                    &manifest.action_space,
                    &tr.actions_discrete,
                    &tr.actions_continuous,
                    tr.rewards.as_deref(),
                    &mut content_hash,
                    report,
                    discrete_seen,
                    cont_min,
                    cont_max,
                    split_transitions,
                );
                record_content_leak(content_hash, &ep_id, split, &ep_dir, hash_splits, report);
            }
            Err(e) => {
                let msg = e.to_string();
                let kind = if msg.contains("expected") && msg.contains("transitions") {
                    WorldCheckKind::TransitionCountMismatch
                } else {
                    WorldCheckKind::CorruptEpisode
                };
                report.issues.push(WorldCheckIssue::new(
                    kind,
                    Some(split),
                    Some(ep_id),
                    &steps_path,
                    msg,
                    None,
                ));
            }
        }
    }
}

fn record_id_dupes(
    ep_id: &str,
    split: Split,
    file: &Path,
    seen_in_split: &mut HashSet<String>,
    id_splits: &mut HashMap<String, Split>,
    report: &mut WorldCheckReport,
) {
    if !seen_in_split.insert(ep_id.to_string()) {
        report.issues.push(WorldCheckIssue::new(
            WorldCheckKind::DuplicateEpisodeId,
            Some(split),
            Some(ep_id.to_string()),
            file,
            format!("duplicate episode id `{ep_id}` in split `{split}`"),
            Some("assign unique episode ids".into()),
        ));
    }
    if let Some(&prev_split) = id_splits.get(ep_id) {
        if prev_split != split {
            report.issues.push(WorldCheckIssue::new(
                WorldCheckKind::CrossSplitLeakage,
                Some(split),
                Some(ep_id.to_string()),
                file,
                format!("episode id `{ep_id}` appears in both `{prev_split}` and `{split}`"),
                Some("remove the duplicate episode from one split".into()),
            ));
        }
    } else {
        id_splits.insert(ep_id.to_string(), split);
    }
}

fn record_content_leak(
    hash: u64,
    ep_id: &str,
    split: Split,
    file: &Path,
    hash_splits: &mut HashMap<u64, (Split, String)>,
    report: &mut WorldCheckReport,
) {
    if let Some((prev_split, prev_id)) = hash_splits.get(&hash) {
        if *prev_split != split {
            report.issues.push(WorldCheckIssue::new(
                WorldCheckKind::CrossSplitLeakage,
                Some(split),
                Some(ep_id.to_string()),
                file,
                format!(
                    "episode `{ep_id}` in `{split}` has identical frames and actions to `{prev_id}` in `{prev_split}`"
                ),
                Some("deduplicate episodes across splits".into()),
            ));
        }
    } else {
        hash_splits.insert(hash, (split, ep_id.to_string()));
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_transitions(
    ep_id: &str,
    split: Split,
    file: &Path,
    space: &ActionSpace,
    disc: &[u32],
    cont: &[f32],
    rewards: Option<&[f32]>,
    content_hash: &mut u64,
    report: &mut WorldCheckReport,
    discrete_seen: &mut HashSet<u32>,
    cont_min: &mut [f32],
    cont_max: &mut [f32],
    split_transitions: &mut usize,
) {
    match space {
        ActionSpace::Discrete { names } => {
            report.transitions_checked += disc.len();
            *split_transitions += disc.len();
            for (t, &a) in disc.iter().enumerate() {
                *content_hash = fnv1a_update(*content_hash, &a.to_le_bytes());
                if (a as usize) >= names.len() {
                    report.issues.push(WorldCheckIssue::new(
                        WorldCheckKind::OutOfRangeAction,
                        Some(split),
                        Some(ep_id.to_string()),
                        file,
                        format!("episode `{ep_id}` step {t}: discrete action {a} >= {}", names.len()),
                        None,
                    ));
                } else {
                    discrete_seen.insert(a);
                }
            }
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let steps = cont.len() / *dim;
            report.transitions_checked += steps;
            *split_transitions += steps;
            for t in 0..steps {
                for d in 0..*dim {
                    let v = cont[t * *dim + d];
                    *content_hash = fnv1a_update(*content_hash, &v.to_bits().to_le_bytes());
                    if !v.is_finite() || v < low[d] || v > high[d] {
                        report.issues.push(WorldCheckIssue::new(
                            WorldCheckKind::OutOfRangeAction,
                            Some(split),
                            Some(ep_id.to_string()),
                            file,
                            format!(
                                "episode `{ep_id}` step {t} dim {d}: action {v} outside [{}, {}]",
                                low[d], high[d]
                            ),
                            None,
                        ));
                    } else {
                        cont_min[d] = cont_min[d].min(v);
                        cont_max[d] = cont_max[d].max(v);
                    }
                }
            }
        }
    }
    if let Some(rews) = rewards {
        for (t, &r) in rews.iter().enumerate() {
            if !r.is_finite() {
                report.issues.push(WorldCheckIssue::new(
                    WorldCheckKind::NonFiniteReward,
                    Some(split),
                    Some(ep_id.to_string()),
                    file,
                    format!("episode `{ep_id}` step {t}: non-finite reward {r}"),
                    None,
                ));
            }
        }
    }
}
