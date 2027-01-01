//! Comprehensive integrity validation for world episode datasets (`check_world`).

use crate::check::Severity;
use crate::dataset::Split;
use crate::error::Result;
use crate::image::Image;
use crate::world::dataset::{parse_steps_jsonl, sorted_frame_images};
use crate::world::digest::{FNV_OFFSET_BASIS, fnv1a_parts, fnv1a_update};
use crate::world::manifest::{FrameCodec, WORLD_MANIFEST_FILE, WorldManifest, WorldStorage};
use crate::world::scene_cut::{SceneCutConfig, SceneCutDetector};
use crate::world::shard::{self, FepShard};
use crate::world::types::{ActionSpace, DoneFlag};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

crate::data_enums! {
    /// Category of issue discovered by [`check_world`].
    #[serde(rename_all = "snake_case")]
    [Hash, PartialOrd, Ord] WorldCheckKind {
        Unfinished => "Directory contains a `.folo-unfinished` marker.",
        CorruptManifest => "`world.yaml` is missing, unreadable, or invalid.",
        CorruptShard => "A `.fep` shard header, index, or FNV-1a digest is invalid.",
        TruncatedShard => "A `.fep` shard is truncated before its expected end.",
        CorruptEpisode => "An episode block or `steps.jsonl` is malformed.",
        CorruptFrame => "A frame cannot be decoded or has mismatched byte size.",
        TooFewFrames => "An episode has fewer than 2 frames.",
        TransitionCountMismatch => "Transition count does not equal `num_frames - 1`.",
        OutOfRangeAction => "A discrete action index or continuous action value is out of range or non-finite.",
        NonFiniteReward => "A reward is NaN or infinite.",
        InvalidDoneFlag => "A done flag byte is outside `0..=2`.",
        DuplicateEpisodeId => "Two episodes within the same split share an episode ID.",
        CrossSplitLeakage => "Identical episode ID or identical episode payload content appears in multiple splits.",
        DegenerateActions => "A split's actions are degenerate (all identical / zero variance).",
        MissingFile => "A referenced shard or split directory is missing.",
        Other => "Other diagnostic issue.",
        SceneCut => "An episode contains one or more suspected hard scene cuts (camera/shot switches).",
        StepsAfterDone => "An episode goes on after a step with `done`, so it may hold several games.",
    }
}

impl WorldCheckKind {
    /// Severity level of this issue category.
    pub fn severity(self) -> Severity {
        match self {
            WorldCheckKind::DuplicateEpisodeId
            | WorldCheckKind::CrossSplitLeakage
            | WorldCheckKind::DegenerateActions
            | WorldCheckKind::SceneCut
            | WorldCheckKind::StepsAfterDone
            | WorldCheckKind::Other => Severity::Warning,
            _ => Severity::Error,
        }
    }
}

crate::data_structs! {
    /// One problem reported by [`check_world`].
    [Eq] WorldCheckIssue {
        pub kind: WorldCheckKind => "Problem category.",
        pub severity: Severity => "Severity level.",
        @opt pub split: Option<Split> => "Split where the problem occurred, if applicable.",
        @opt pub episode_id: Option<String> => "Episode ID involved, if applicable.",
        pub file: PathBuf => "File or directory involved.",
        pub message: String => "Human-readable description.",
        @opt pub fix: Option<String> => "Suggested remediation, if any.",
    }
    /// An episode with steps after `done`. Training windows there mix what comes before and after.
    [Eq] StepsAfterDone {
        pub episode_id: String => "Episode ID.",
        pub step: usize => "First step with `done` whose next step is not done.",
        pub times: usize => "Number of such steps.",
    }
    /// Options controlling [`check_world`].
    #[serde(default)]
    @default [Copy] WorldCheckOptions {
        pub verify_frames: bool = true => "Fully decode every frame to verify image integrity (default `true`).",
        pub verify_digests: bool = true => "Verify the 64-bit FNV-1a payload digest of every `.fep` shard (default `true`).",
        pub check_scene_cuts: Option<SceneCutConfig> => "Optional shot-boundary / scene-cut check streamed per episode (default `None`).",
    }
    /// Summary report returned by [`check_world`].
    [Eq] WorldCheckReport {
        pub root: PathBuf => "Dataset root directory.",
        pub issues: Vec<WorldCheckIssue> => "All detected issues.",
        pub episodes_checked: usize => "Number of episodes inspected.",
        pub frames_checked: usize => "Number of frames inspected.",
        pub transitions_checked: usize => "Number of transitions inspected.",
    }
}

impl StepsAfterDone {
    /// What to do about it. `done` can also mean a lost life, and then the recording is fine.
    pub const ADVICE: &str = "if these are separate games, import each one from its own folder or video; if done only \
                              means a lost life, nothing has to change";

    /// Looks for a step with `done` whose next step is not done. A `done` that stays on until the end is fine.
    pub fn find(episode_id: &str, dones: &[DoneFlag]) -> Option<Self> {
        let mut steps = (1..dones.len()).filter(|&i| dones[i - 1].is_done() && !dones[i].is_done());
        let step = steps.next()? - 1;
        Some(StepsAfterDone { episode_id: episode_id.to_string(), step, times: 1 + steps.count() })
    }
}

impl std::fmt::Display for StepsAfterDone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let StepsAfterDone { episode_id, step, times } = self;
        write!(f, "episode `{episode_id}` goes on after done at step {step}")?;
        if *times > 1 { write!(f, " ({times} times in all)") } else { Ok(()) }
    }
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

    fn err(&mut self, kind: WorldCheckKind, ep: Option<&str>, file: &Path, msg: impl Into<String>) {
        self.push(kind, ep, file, msg, None);
    }

    fn guard_ep(&mut self, ep: Option<&str>, path: &Path) -> bool {
        match crate::guard::check(path) {
            Ok(()) => true,
            Err(e) => {
                self.err(WorldCheckKind::CorruptEpisode, ep, path, e.to_string());
                false
            }
        }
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

    fn report_steps_after_done(&mut self, ep_id: &str, file: &Path, dones: Option<&[DoneFlag]>) {
        if let Some(found) = StepsAfterDone::find(ep_id, dones.unwrap_or_default()) {
            let (kind, fix) = (WorldCheckKind::StepsAfterDone, Some(StepsAfterDone::ADVICE));
            self.push(kind, Some(ep_id), file, found.to_string(), fix);
        }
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
                        self.err(
                            WorldCheckKind::OutOfRangeAction,
                            Some(ep_id),
                            file,
                            format!("episode `{ep_id}` step {t}: discrete action {a} >= {}", names.len()),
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
                            self.err(
                                WorldCheckKind::OutOfRangeAction,
                                Some(ep_id),
                                file,
                                format!(
                                    "episode `{ep_id}` step {t} dim {d}: action {v} outside [{}, {}]",
                                    low[d], high[d]
                                ),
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
                    self.err(
                        WorldCheckKind::NonFiniteReward,
                        Some(ep_id),
                        file,
                        format!("episode `{ep_id}` step {t}: non-finite reward {r}"),
                    );
                }
            }
        }
    }

    /// Checks frames in order, reading and decoding a few ahead in parallel. `read(i)` gives frame `i` and its file.
    /// Only packed frames have a declared codec and dimensions. Returns `hash`, or the digest of the frames.
    fn check_frames<'p, B: AsRef<[u8]> + Send, E: std::fmt::Display + Send>(
        &mut self,
        ep_id: &str,
        episode_path: &Path,
        packed: Option<(FrameCodec, u32, u32)>,
        (count, read): (usize, impl Fn(usize) -> (&'p Path, Result<B, E>) + Sync),
        hash: Option<u64>,
    ) -> u64 {
        if let Some(det) = &mut self.cut_detector {
            det.reset();
        }
        let mut cuts = Vec::new();
        let verify = self.opts.verify_frames;
        let keep_pixels = self.cut_detector.is_some();
        let need_pixels = verify || keep_pixels;
        // The decoded frame, except for raw ones and when only the check matters; or what is wrong with it.
        let decode = |raw: &[u8]| -> Result<Option<Image>, (String, &'static str)> {
            let decoded = match packed {
                Some((FrameCodec::RawRgb24, w, h)) => {
                    return shard::validate_raw_frame(raw, w, h).map(|()| None).map_err(|e| (e, "malformed"));
                }
                Some((codec, w, h)) => shard::decode_frame_bytes(raw, codec, w, h),
                None => crate::image::decode(raw),
            };
            decoded.map(|img| keep_pixels.then_some(img)).map_err(|e| (e.to_string(), "unreadable"))
        };
        let load = |index: usize| {
            let (file, bytes) = read(index);
            let image = bytes.as_ref().ok().filter(|_| need_pixels).map(|b| decode(b.as_ref()));
            (file, bytes, image)
        };
        let quick = matches!(packed, Some((codec, ..)) if codec == FrameCodec::RawRgb24 || !need_pixels);
        let ahead = match rayon::current_num_threads() {
            _ if quick || crate::par::is_serial() => 1,
            threads if keep_pixels => threads,
            threads => 2 * threads,
        };
        let loaded = (0..count).step_by(ahead).flat_map(|from| {
            let batch = from..(from + ahead).min(count);
            if ahead == 1 {
                batch.map(load).collect::<Vec<_>>()
            } else {
                batch.into_par_iter().map(load).collect()
            }
        });
        let mut digest = hash.unwrap_or(FNV_OFFSET_BASIS);
        for (index, (file, bytes, image)) in loaded.enumerate() {
            self.report.frames_checked += 1;
            // Read failures always count as corruption. Decode failures only do so during verification.
            let mut skip = |error: &dyn std::fmt::Display, reason: &str, corrupt: bool| {
                if corrupt {
                    let message = if packed.is_some() {
                        format!("episode `{ep_id}` frame {index}: {error}")
                    } else {
                        error.to_string()
                    };
                    self.err(WorldCheckKind::CorruptFrame, Some(ep_id), file, message);
                }
                if let Some(det) = &mut self.cut_detector {
                    det.reset();
                    self.err(
                        WorldCheckKind::Other,
                        Some(ep_id),
                        file,
                        format!("episode `{ep_id}` frame {index}: scene-cut check skipped {reason} frame ({error})"),
                    );
                }
            };
            let bytes = match bytes {
                Ok(bytes) => bytes,
                Err(e) => {
                    skip(&e, "unreadable", true);
                    continue;
                }
            };
            let raw = bytes.as_ref();
            if hash.is_none() {
                digest = fnv1a_update(digest, raw);
            }
            let image = match image {
                None => continue,
                Some(Ok(image)) => image,
                Some(Err((e, reason))) => {
                    skip(&e, reason, verify);
                    continue;
                }
            };
            let (width, height, pixels) = match (&image, packed) {
                (Some(img), _) => (img.width, img.height, img.data.as_slice()),
                (None, Some((_, w, h))) => (w, h, raw),
                (None, None) => continue,
            };
            if let Some(det) = &mut self.cut_detector {
                match det.push_rgb24(width, height, pixels) {
                    Ok(Some(_)) => cuts.push(index),
                    Ok(None) => {}
                    Err(e) => {
                        // A size change starts a new sequence at this frame, without renumbering cuts.
                        det.reset();
                        let _ = det.push_rgb24(width, height, pixels);
                        self.err(
                            WorldCheckKind::Other,
                            Some(ep_id),
                            file,
                            format!("episode `{ep_id}` frame {index}: scene-cut check reset ({e})"),
                        );
                    }
                }
            }
        }
        self.report_scene_cuts(ep_id, episode_path, &cuts);
        digest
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
        let frames_hash = |ep: usize| {
            let Ok(block) = shard.episode(ep) else { return FNV_OFFSET_BASIS };
            fnv1a_parts(FNV_OFFSET_BASIS, (0..block.num_frames).filter_map(|i| block.frame_bytes(i).ok()))
        };
        let (verified, hashes) = rayon::join(
            || if self.opts.verify_digests { shard.verify_digest() } else { Ok(()) },
            || (0..shard.len()).into_par_iter().map(frames_hash).collect::<Vec<_>>(),
        );
        if let Err(e) = verified {
            self.push(
                WorldCheckKind::CorruptShard,
                None,
                path,
                e.to_string(),
                Some("rebuild the .fep shard"),
            );
        }
        if let Err(e) = crate::world::dataset::validate_shard_header(&shard.header(), self.manifest, path) {
            self.err(WorldCheckKind::CorruptShard, None, path, e.to_string());
        }

        for (ep, hash) in hashes.into_iter().enumerate() {
            let block = match shard.episode(ep) {
                Ok(b) => b,
                Err(e) => {
                    self.err(WorldCheckKind::CorruptEpisode, None, path, format!("episode #{ep}: {e}"));
                    continue;
                }
            };
            let ep_id = block.id;
            self.report.episodes_checked += 1;
            self.record_id_dupes(ep_id, path);
            let packed = (shard.header().codec, block.width, block.height);
            let frames = (block.num_frames, |i| (path, block.frame_bytes(i)));
            let mut content_hash = self.check_frames(ep_id, path, Some(packed), frames, Some(hash));

            let mut invalid = |field: &str, error: crate::DataError| {
                self.err(
                    WorldCheckKind::CorruptEpisode,
                    Some(ep_id),
                    path,
                    format!("episode `{ep_id}` {field}: {error}"),
                );
            };
            let disc =
                block.discrete_actions().map_err(|e| invalid("discrete actions", e)).unwrap_or_default();
            let cont =
                block.continuous_actions().map_err(|e| invalid("continuous actions", e)).unwrap_or_default();
            let rewards = block.rewards().map_err(|e| invalid("rewards", e)).unwrap_or_default();
            match block.dones() {
                Ok(dones) => self.report_steps_after_done(ep_id, path, dones.as_deref()),
                Err(e) => self.err(WorldCheckKind::InvalidDoneFlag, Some(ep_id), path, e.to_string()),
            }
            self.validate_transitions(ep_id, path, &disc, &cont, rewards.as_deref(), &mut content_hash);
            self.record_content_leak(content_hash, ep_id, path);
        }
    }

    fn check_frames_path(&mut self, dir: &Path) {
        if !self.guard_ep(None, dir) {
            return;
        }
        if !dir.is_dir() {
            let msg = format!(
                "expected frames split directory at {}, found non-directory",
                crate::paths::shown(dir)
            );
            return self.err(WorldCheckKind::CorruptEpisode, None, dir, msg);
        }
        let ep_dirs: Vec<PathBuf> = if dir.join("frames").is_dir() || dir.join("steps.jsonl").is_file() {
            vec![dir.to_path_buf()]
        } else {
            let Ok(rd) = std::fs::read_dir(dir).map_err(|e| {
                self.err(
                    WorldCheckKind::CorruptEpisode,
                    None,
                    dir,
                    format!("failed to read frames split directory: {e}"),
                )
            }) else {
                return;
            };
            let mut subs = Vec::new();
            for entry in rd {
                match entry {
                    Ok(e) if e.path().is_dir() => subs.push(e.path()),
                    Ok(_) => {}
                    Err(e) => self.err(
                        WorldCheckKind::CorruptEpisode,
                        None,
                        dir,
                        format!("failed to read directory entry: {e}"),
                    ),
                }
            }
            subs.sort();
            subs
        };

        for ep_dir in ep_dirs {
            let ep_id = ep_dir.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            let frames_dir = ep_dir.join("frames");
            if !self.guard_ep(Some(ep_id), &ep_dir) {
                continue;
            }
            self.report.episodes_checked += 1;
            self.record_id_dupes(ep_id, &ep_dir);
            if !self.guard_ep(Some(ep_id), &frames_dir) {
                continue;
            }
            let frames = sorted_frame_images(&frames_dir).unwrap_or_default();
            if frames.len() < 2 {
                self.err(
                    WorldCheckKind::TooFewFrames,
                    Some(ep_id),
                    &frames_dir,
                    format!("episode `{ep_id}` has {} frames (need >= 2)", frames.len()),
                );
                continue;
            }
            let read = |i: usize| {
                let f = frames[i].as_path();
                (f, crate::guard::check(f).and_then(|()| std::fs::read(f)))
            };
            let mut content_hash = self.check_frames(ep_id, &ep_dir, None, (frames.len(), read), None);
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
                        ep_id,
                        &steps_path,
                        &tr.actions_discrete,
                        &tr.actions_continuous,
                        tr.rewards.as_deref(),
                        &mut content_hash,
                    );
                    self.report_steps_after_done(ep_id, &steps_path, tr.dones.as_deref());
                    self.record_content_leak(content_hash, ep_id, &ep_dir);
                }
                Err(e) => {
                    let msg = e.to_string();
                    let kind = if msg.contains("expected") && msg.contains("transitions") {
                        WorldCheckKind::TransitionCountMismatch
                    } else {
                        WorldCheckKind::CorruptEpisode
                    };
                    self.err(kind, Some(ep_id), &steps_path, msg);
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
        let yaml = [WORLD_MANIFEST_FILE, "world.yml"]
            .into_iter()
            .map(|n| path.join(n))
            .find(|p| p.is_file())
            .unwrap_or_else(|| path.join(WORLD_MANIFEST_FILE));
        (path.to_path_buf(), yaml)
    };

    let mut report = WorldCheckReport {
        root: root.clone(),
        issues: Vec::new(),
        episodes_checked: 0,
        frames_checked: 0,
        transitions_checked: 0,
    };
    let push_root = |r: &mut WorldCheckReport, kind, file: &Path, msg: String, fix: &str| {
        r.issues.push(WorldCheckIssue::new(kind, None, None, file, msg, Some(fix)));
    };
    if crate::unfinished::check(&root).is_err() {
        push_root(
            &mut report,
            WorldCheckKind::Unfinished,
            &root.join(crate::unfinished::MARKER),
            format!("{} holds an unfinished dataset marker", crate::paths::shown(&root)),
            crate::unfinished::HINT,
        );
    }
    if !manifest_path.is_file() {
        push_root(
            &mut report,
            WorldCheckKind::CorruptManifest,
            &manifest_path,
            format!("missing manifest {}", crate::paths::shown(&manifest_path)),
            "create or regenerate world.yaml",
        );
        return Ok(report);
    }
    let Ok(manifest) = WorldManifest::read_from(&manifest_path).map_err(|e| {
        push_root(
            &mut report,
            WorldCheckKind::CorruptManifest,
            &manifest_path,
            e.to_string(),
            "fix world.yaml schema and values",
        );
    }) else {
        return Ok(report);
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
