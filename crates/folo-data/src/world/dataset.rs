//! World episode dataset abstraction supporting packed `.fep` shards and loose `frames/` layouts.

use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::image::{Image, is_image_path, probe_size, read_image};
use crate::world::boxes::{WorldBoxSidecar, load_world_boxes};
use crate::world::manifest::{FrameCodec, WorldManifest, WorldStorage, locate_world};
use crate::world::shard::FepShard;
use crate::world::types::{Action, ActionSpace, DoneFlag};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// All transitions (`N - 1` steps) for one episode of length `N >= 2`.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeTransitions {
    /// Discrete actions (`N - 1` values), empty when continuous.
    pub actions_discrete: Vec<u32>,
    /// Continuous actions (`(N - 1) * dim` values), empty when discrete.
    pub actions_continuous: Vec<f32>,
    /// Optional per-step scalar rewards (`N - 1` values).
    pub rewards: Option<Vec<f32>>,
    /// Optional per-step [`DoneFlag`] values (`N - 1` values).
    pub dones: Option<Vec<DoneFlag>>,
}

/// Abstract read-only collection of world episodes for a single split.
pub trait WorldDataset: Send + Sync {
    /// Number of episodes in this split.
    fn len(&self) -> usize;

    /// True if this split has zero episodes.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Dataset split (`train`, `val`, or `test`).
    fn split(&self) -> Split;

    /// Action space shared by every episode.
    fn action_space(&self) -> &ActionSpace;

    /// Nominal simulation framerate in frames per second.
    fn fps(&self) -> f32;

    /// Nominal `[width, height]` resolution.
    fn resolution(&self) -> [u32; 2];

    /// Whether rewards are available.
    fn has_rewards(&self) -> bool;

    /// Whether done flags are available.
    fn has_dones(&self) -> bool;

    /// Number of frames `N >= 2` in episode `ep`.
    fn episode_len(&self, ep: usize) -> usize;

    /// Stable identifier of episode `ep`.
    fn episode_id(&self, ep: usize) -> &str;

    /// Frame `[width, height]` of episode `ep`.
    fn episode_resolution(&self, ep: usize) -> [u32; 2];

    /// Decodes frame `frame` (`0..episode_len(ep)`) of episode `ep`.
    fn get_frame(&self, ep: usize, frame: usize) -> Result<Image>;

    /// Zero-copy contiguous RGB24 slice for frame `frame` of episode `ep`, when stored uncompressed
    /// at [`Self::episode_resolution`]`(ep)`.
    fn get_raw_rgb24(&self, _ep: usize, _frame: usize) -> Option<&[u8]> {
        None
    }

    /// Reads all `N - 1` transitions for episode `ep`.
    fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions>;

    /// Optional UTF-8 JSON metadata for episode `ep`.
    fn get_meta_json(&self, ep: usize) -> Result<Option<String>>;

    /// Loads optional additive per-frame entity bounding boxes (`<split>_boxes.json`) for this split.
    ///
    /// Returns `Ok(None)` when no sidecar exists or the dataset does not carry boxes.
    fn load_boxes(&self) -> Result<Option<WorldBoxSidecar>> {
        Ok(None)
    }
}

/// One episode entry backed by a `.fep` shard.
#[derive(Clone, Debug)]
struct PackedEpisodeEntry {
    shard_idx: usize,
    local_idx: usize,
    id: String,
    num_frames: usize,
    resolution: [u32; 2],
}

/// One episode entry backed by a loose directory (`frames/` + `steps.jsonl` + optional `meta.json`).
#[derive(Clone, Debug)]
pub(crate) struct FramesEpisodeEntry {
    pub(crate) id: String,
    pub(crate) frame_paths: Vec<PathBuf>,
    pub(crate) steps_path: PathBuf,
    pub(crate) meta_path: Option<PathBuf>,
    pub(crate) resolution: [u32; 2],
    pub(crate) total_bytes: u64,
}

#[derive(Clone)]
enum SplitBacking {
    Packed { shards: Vec<Arc<FepShard>>, shard_paths: Vec<PathBuf>, episodes: Vec<PackedEpisodeEntry> },
    Frames { episodes: Vec<FramesEpisodeEntry> },
}

/// Concrete split of a [`LoadedWorldDataset`], backed by `.fep` shards or loose frame folders.
#[derive(Clone)]
pub struct WorldSplitDataset {
    root: Option<PathBuf>,
    split: Split,
    action_space: ActionSpace,
    fps: f32,
    resolution: [u32; 2],
    has_rewards: bool,
    has_dones: bool,
    codec: FrameCodec,
    backing: SplitBacking,
}

impl WorldSplitDataset {
    /// Creates an empty split matching `manifest`.
    pub(crate) fn empty(root: Option<PathBuf>, split: Split, manifest: &WorldManifest) -> Self {
        let backing = match manifest.storage {
            WorldStorage::Packed => {
                SplitBacking::Packed { shards: Vec::new(), shard_paths: Vec::new(), episodes: Vec::new() }
            }
            WorldStorage::Frames => SplitBacking::Frames { episodes: Vec::new() },
        };
        WorldSplitDataset {
            root,
            split,
            action_space: manifest.action_space.clone(),
            fps: manifest.fps,
            resolution: manifest.resolution,
            has_rewards: manifest.has_rewards,
            has_dones: manifest.has_dones,
            codec: manifest.codec,
            backing,
        }
    }

    /// Loads the optional additive entity bounding-box sidecar (`<split>_boxes.json`) for this split.
    ///
    /// Returns `Ok(None)` when no sidecar file is present alongside this dataset.
    pub fn load_boxes(&self) -> Result<Option<WorldBoxSidecar>> {
        let Some(root) = &self.root else { return Ok(None) };
        load_world_boxes(root, self.split.as_str())
    }

    /// Frame codec configured for this split.
    pub fn codec(&self) -> FrameCodec {
        self.codec
    }

    /// Total on-disk byte size of the shards or files in this split.
    pub fn storage_bytes(&self) -> u64 {
        match &self.backing {
            SplitBacking::Packed { shards, .. } => shards.iter().map(|s| s.file_len()).sum(),
            SplitBacking::Frames { episodes } => episodes.iter().map(|e| e.total_bytes).sum(),
        }
    }

    /// Backing `.fep` shard paths (empty for loose `frames` layout).
    pub fn shard_paths(&self) -> &[PathBuf] {
        match &self.backing {
            SplitBacking::Packed { shard_paths, .. } => shard_paths,
            SplitBacking::Frames { .. } => &[],
        }
    }

    /// Backing loose episode descriptors (empty for `packed` layout).
    pub(crate) fn frame_episodes(&self) -> &[FramesEpisodeEntry] {
        match &self.backing {
            SplitBacking::Frames { episodes } => episodes,
            SplitBacking::Packed { .. } => &[],
        }
    }
}

impl WorldDataset for WorldSplitDataset {
    fn len(&self) -> usize {
        match &self.backing {
            SplitBacking::Packed { episodes, .. } => episodes.len(),
            SplitBacking::Frames { episodes } => episodes.len(),
        }
    }

    fn split(&self) -> Split {
        self.split
    }

    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }

    fn fps(&self) -> f32 {
        self.fps
    }

    fn resolution(&self) -> [u32; 2] {
        self.resolution
    }

    fn has_rewards(&self) -> bool {
        self.has_rewards
    }

    fn has_dones(&self) -> bool {
        self.has_dones
    }

    fn episode_len(&self, ep: usize) -> usize {
        match &self.backing {
            SplitBacking::Packed { episodes, .. } => episodes[ep].num_frames,
            SplitBacking::Frames { episodes } => episodes[ep].frame_paths.len(),
        }
    }

    fn episode_id(&self, ep: usize) -> &str {
        match &self.backing {
            SplitBacking::Packed { episodes, .. } => &episodes[ep].id,
            SplitBacking::Frames { episodes } => &episodes[ep].id,
        }
    }

    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        match &self.backing {
            SplitBacking::Packed { episodes, .. } => episodes[ep].resolution,
            SplitBacking::Frames { episodes } => episodes[ep].resolution,
        }
    }

    fn get_frame(&self, ep: usize, frame: usize) -> Result<Image> {
        match &self.backing {
            SplitBacking::Packed { shards, episodes, .. } => {
                let e = episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: episodes.len() })?;
                shards[e.shard_idx].decode_frame(e.local_idx, frame)
            }
            SplitBacking::Frames { episodes } => {
                let e = episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: episodes.len() })?;
                let p = e
                    .frame_paths
                    .get(frame)
                    .ok_or(DataError::OutOfRange { index: frame, len: e.frame_paths.len() })?;
                crate::guard::check(p).map_err(|err| DataError::io(p, err))?;
                read_image(p)
            }
        }
    }

    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        if self.codec != FrameCodec::RawRgb24 {
            return None;
        }
        match &self.backing {
            SplitBacking::Packed { shards, episodes, .. } => {
                let e = episodes.get(ep)?;
                shards[e.shard_idx].frame_bytes(e.local_idx, frame).ok()
            }
            SplitBacking::Frames { .. } => None,
        }
    }

    fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions> {
        match &self.backing {
            SplitBacking::Packed { shards, episodes, .. } => {
                let e = episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: episodes.len() })?;
                let block = shards[e.shard_idx].episode(e.local_idx)?;
                Ok(EpisodeTransitions {
                    actions_discrete: block.discrete_actions()?,
                    actions_continuous: block.continuous_actions()?,
                    rewards: block.rewards()?,
                    dones: block.dones()?,
                })
            }
            SplitBacking::Frames { episodes } => {
                let e = episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: episodes.len() })?;
                parse_steps_jsonl(
                    &e.steps_path,
                    e.frame_paths.len() - 1,
                    &self.action_space,
                    self.has_rewards,
                    self.has_dones,
                )
            }
        }
    }

    fn get_meta_json(&self, ep: usize) -> Result<Option<String>> {
        match &self.backing {
            SplitBacking::Packed { shards, episodes, .. } => {
                let e = episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: episodes.len() })?;
                let block = shards[e.shard_idx].episode(e.local_idx)?;
                Ok((!block.meta_json.is_empty()).then(|| block.meta_json.to_string()))
            }
            SplitBacking::Frames { episodes } => {
                let e = episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: episodes.len() })?;
                let Some(p) = &e.meta_path else { return Ok(None) };
                crate::guard::check(p).map_err(|err| DataError::io(p, err))?;
                let text = std::fs::read_to_string(p).map_err(|err| DataError::io(p, err))?;
                Ok(Some(text))
            }
        }
    }

    fn load_boxes(&self) -> Result<Option<WorldBoxSidecar>> {
        WorldSplitDataset::load_boxes(self)
    }
}

/// An opened world dataset across `train`, `val`, and `test` splits.
#[derive(Clone)]
pub struct LoadedWorldDataset {
    /// Dataset root directory.
    pub root: PathBuf,
    /// Parsed `world.yaml` manifest.
    pub manifest: WorldManifest,
    /// Training split.
    pub train: WorldSplitDataset,
    /// Validation split.
    pub val: WorldSplitDataset,
    /// Test split.
    pub test: WorldSplitDataset,
    /// Files and directories read when opening this dataset.
    pub sources: Vec<PathBuf>,
}

impl LoadedWorldDataset {
    /// Returns the split dataset for `split`.
    pub fn split(&self, split: Split) -> &WorldSplitDataset {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
            Split::Test => &self.test,
        }
    }

    /// Episode counts `[train, val, test]`.
    pub fn split_sizes(&self) -> [usize; 3] {
        [self.train.len(), self.val.len(), self.test.len()]
    }

    /// Computes summary statistics across all splits.
    pub fn stats(&self) -> Result<crate::world::stats::WorldDatasetStats> {
        crate::world::stats::compute_world_stats(self)
    }
}

/// Opens a world dataset from either a `world.yaml` file or a dataset directory.
///
/// Enforces [`crate::guard::check`], refuses `.folo-unfinished` folders with [`DataError::Unfinished`],
/// validates `N >= 2` frames and `N - 1` transitions per episode, and supports both `packed` (`.fep`)
/// and loose `frames` layouts.
pub fn open_world(path: &Path) -> Result<LoadedWorldDataset> {
    let loc = locate_world(path)?;
    let manifest = WorldManifest::read_from(&loc.manifest)?;
    let mut sources = vec![loc.manifest.clone()];
    let mut load_split = |split: Split| -> Result<WorldSplitDataset> {
        let rels = manifest.splits.paths(split);
        if rels.is_empty() {
            return Ok(WorldSplitDataset::empty(Some(loc.root.clone()), split, &manifest));
        }
        match manifest.storage {
            WorldStorage::Packed => load_packed_split(&loc.root, split, rels, &manifest, &mut sources),
            WorldStorage::Frames => load_frames_split(&loc.root, split, rels, &manifest, &mut sources),
        }
    };
    let train = load_split(Split::Train)?;
    let val = load_split(Split::Val)?;
    let test = load_split(Split::Test)?;
    Ok(LoadedWorldDataset { root: loc.root, manifest, train, val, test, sources })
}

/// Validates that a `.fep` shard header matches the dataset's `world.yaml` manifest contract.
pub(crate) fn validate_shard_header(
    hdr: &crate::world::shard::FepHeader,
    manifest: &WorldManifest,
    path: &Path,
) -> Result<()> {
    if hdr.codec != manifest.codec {
        return Err(DataError::Format(format!(
            "shard {} codec {:?} disagrees with world.yaml {:?}",
            crate::paths::shown(path),
            hdr.codec,
            manifest.codec
        )));
    }
    if hdr.continuous_actions != manifest.action_space.is_continuous()
        || hdr.action_dim as usize != manifest.action_space.size()
    {
        return Err(DataError::Format(format!(
            "shard {} action space disagrees with world.yaml",
            crate::paths::shown(path)
        )));
    }
    if hdr.has_rewards != manifest.has_rewards {
        return Err(DataError::Format(format!(
            "shard {} has_rewards={} disagrees with world.yaml has_rewards={}",
            crate::paths::shown(path),
            hdr.has_rewards,
            manifest.has_rewards
        )));
    }
    if hdr.has_dones != manifest.has_dones {
        return Err(DataError::Format(format!(
            "shard {} has_dones={} disagrees with world.yaml has_dones={}",
            crate::paths::shown(path),
            hdr.has_dones,
            manifest.has_dones
        )));
    }
    Ok(())
}

fn load_packed_split(
    root: &Path,
    split: Split,
    rels: &[String],
    manifest: &WorldManifest,
    sources: &mut Vec<PathBuf>,
) -> Result<WorldSplitDataset> {
    let mut shards = Vec::with_capacity(rels.len());
    let mut shard_paths = Vec::with_capacity(rels.len());
    let mut episodes = Vec::new();
    for rel in rels {
        let full = root.join(rel);
        sources.push(full.clone());
        let shard = Arc::new(FepShard::open(&full)?);
        let hdr = shard.header();
        validate_shard_header(&hdr, manifest, &full)?;
        let shard_idx = shards.len();
        for local_idx in 0..shard.len() {
            let block = shard.episode(local_idx)?;
            episodes.push(PackedEpisodeEntry {
                shard_idx,
                local_idx,
                id: block.id.to_string(),
                num_frames: block.num_frames,
                resolution: [block.width, block.height],
            });
        }
        shards.push(shard);
        shard_paths.push(full);
    }
    Ok(WorldSplitDataset {
        root: Some(root.to_path_buf()),
        split,
        action_space: manifest.action_space.clone(),
        fps: manifest.fps,
        resolution: manifest.resolution,
        has_rewards: manifest.has_rewards,
        has_dones: manifest.has_dones,
        codec: manifest.codec,
        backing: SplitBacking::Packed { shards, shard_paths, episodes },
    })
}

fn load_frames_split(
    root: &Path,
    split: Split,
    rels: &[String],
    manifest: &WorldManifest,
    sources: &mut Vec<PathBuf>,
) -> Result<WorldSplitDataset> {
    let mut episodes = Vec::new();
    for rel in rels {
        let dir = root.join(rel);
        crate::guard::check(&dir).map_err(|e| DataError::io(&dir, e))?;
        sources.push(dir.clone());
        if !dir.is_dir() {
            return Err(DataError::io(
                &dir,
                std::io::Error::new(std::io::ErrorKind::NotFound, "split directory does not exist"),
            ));
        }
        if dir.join("frames").is_dir() && dir.join("steps.jsonl").is_file() {
            episodes.push(scan_frames_episode(&dir, manifest)?);
        } else {
            let mut subdirs: Vec<PathBuf> = std::fs::read_dir(&dir)
                .map_err(|e| DataError::io(&dir, e))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();
            for ep_dir in subdirs {
                episodes.push(scan_frames_episode(&ep_dir, manifest)?);
            }
        }
    }
    Ok(WorldSplitDataset {
        root: Some(root.to_path_buf()),
        split,
        action_space: manifest.action_space.clone(),
        fps: manifest.fps,
        resolution: manifest.resolution,
        has_rewards: manifest.has_rewards,
        has_dones: manifest.has_dones,
        codec: manifest.codec,
        backing: SplitBacking::Frames { episodes },
    })
}

pub(crate) fn scan_frames_episode(ep_dir: &Path, manifest: &WorldManifest) -> Result<FramesEpisodeEntry> {
    crate::guard::check(ep_dir).map_err(|e| DataError::io(ep_dir, e))?;
    let id = ep_dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            DataError::Format(format!("invalid episode directory name {}", crate::paths::shown(ep_dir)))
        })?
        .to_string();
    let frames_dir = ep_dir.join("frames");
    crate::guard::check(&frames_dir).map_err(|e| DataError::io(&frames_dir, e))?;
    if !frames_dir.is_dir() {
        return Err(DataError::Format(format!(
            "episode {id} is missing frames/ directory at {}",
            crate::paths::shown(&frames_dir)
        )));
    }
    let mut frame_paths: Vec<PathBuf> = std::fs::read_dir(&frames_dir)
        .map_err(|e| DataError::io(&frames_dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_image_path(p))
        .collect();
    frame_paths.sort();
    if frame_paths.len() < 2 {
        return Err(DataError::Format(format!(
            "episode {id} has {} frames (need at least 2)",
            frame_paths.len()
        )));
    }
    let steps_path = ep_dir.join("steps.jsonl");
    crate::guard::check(&steps_path).map_err(|e| DataError::io(&steps_path, e))?;
    if !steps_path.is_file() {
        return Err(DataError::Format(format!(
            "episode {id} is missing steps.jsonl at {}",
            crate::paths::shown(&steps_path)
        )));
    }
    // Validate transitions count and syntax on open.
    let _ = parse_steps_jsonl(
        &steps_path,
        frame_paths.len() - 1,
        &manifest.action_space,
        manifest.has_rewards,
        manifest.has_dones,
    )?;
    for f in &frame_paths {
        crate::guard::check(f).map_err(|e| DataError::io(f, e))?;
    }
    let (w, h) = probe_size(&frame_paths[0])?;
    let mut total_bytes = std::fs::metadata(&steps_path).map_or(0, |m| m.len());
    for f in &frame_paths {
        total_bytes += std::fs::metadata(f).map_or(0, |m| m.len());
    }
    let meta_candidate = ep_dir.join("meta.json");
    let meta_path = if meta_candidate.is_file() {
        crate::guard::check(&meta_candidate).map_err(|e| DataError::io(&meta_candidate, e))?;
        total_bytes += std::fs::metadata(&meta_candidate).map_or(0, |m| m.len());
        Some(meta_candidate)
    } else {
        None
    };
    Ok(FramesEpisodeEntry { id, frame_paths, steps_path, meta_path, resolution: [w, h], total_bytes })
}

#[derive(Deserialize)]
struct StepJsonLine {
    action: Action,
    #[serde(default)]
    reward: Option<f32>,
    #[serde(default)]
    done: Option<DoneFlag>,
}

/// Parses a `steps.jsonl` file and validates line count (`expected_transitions == N - 1`) and action types.
pub(crate) fn parse_steps_jsonl(
    path: &Path,
    expected_transitions: usize,
    space: &ActionSpace,
    has_rewards: bool,
    has_dones: bool,
) -> Result<EpisodeTransitions> {
    crate::guard::check(path).map_err(|e| DataError::io(path, e))?;
    let text = std::fs::read_to_string(path).map_err(|e| DataError::io(path, e))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() != expected_transitions {
        return Err(DataError::Format(format!(
            "{}: expected {expected_transitions} transitions for {} frames, got {}",
            crate::paths::shown(path),
            expected_transitions + 1,
            lines.len()
        )));
    }
    let mut actions_discrete = if space.is_discrete() { Vec::with_capacity(lines.len()) } else { Vec::new() };
    let mut actions_continuous =
        if space.is_continuous() { Vec::with_capacity(lines.len() * space.size()) } else { Vec::new() };
    let mut rewards = has_rewards.then(|| Vec::with_capacity(lines.len()));
    let mut dones = has_dones.then(|| Vec::with_capacity(lines.len()));
    for (idx, line) in lines.iter().enumerate() {
        let parsed: StepJsonLine = serde_json::from_str(line).map_err(|e| DataError::Label {
            path: path.to_path_buf(),
            line: idx + 1,
            message: format!("invalid step JSON: {e}"),
        })?;
        match (space, parsed.action) {
            (ActionSpace::Discrete { .. }, Action::Discrete(a)) => actions_discrete.push(a),
            (ActionSpace::Continuous { dim, .. }, Action::Continuous(vals)) => {
                if vals.len() != *dim {
                    return Err(DataError::Label {
                        path: path.to_path_buf(),
                        line: idx + 1,
                        message: format!("continuous action length {} != expected dim {dim}", vals.len()),
                    });
                }
                actions_continuous.extend_from_slice(&vals);
            }
            _ => {
                return Err(DataError::Label {
                    path: path.to_path_buf(),
                    line: idx + 1,
                    message: "action kind does not match world.yaml action_space".into(),
                });
            }
        }
        if let Some(ref mut rvec) = rewards {
            rvec.push(parsed.reward.unwrap_or(0.0));
        }
        if let Some(ref mut dvec) = dones {
            dvec.push(parsed.done.unwrap_or(DoneFlag::Running));
        }
    }
    Ok(EpisodeTransitions { actions_discrete, actions_continuous, rewards, dones })
}

/// One in-memory episode for [`InMemoryWorldDataset`].
#[derive(Clone, Debug)]
pub struct InMemoryEpisode {
    /// Unique episode identifier.
    pub id: String,
    /// Sequence of `N >= 2` RGB frames.
    pub frames: Vec<Image>,
    /// Transitions (`N - 1` steps).
    pub transitions: EpisodeTransitions,
    /// Optional JSON metadata.
    pub meta_json: Option<String>,
}

/// In-memory [`WorldDataset`] for tests and procedural rollouts.
#[derive(Clone, Debug)]
pub struct InMemoryWorldDataset {
    /// Split label.
    pub split: Split,
    /// Action space.
    pub action_space: ActionSpace,
    /// Nominal FPS.
    pub fps: f32,
    /// Nominal `[width, height]`.
    pub resolution: [u32; 2],
    /// Whether rewards are populated.
    pub has_rewards: bool,
    /// Whether done flags are populated.
    pub has_dones: bool,
    /// Episodes stored in memory.
    pub episodes: Vec<InMemoryEpisode>,
}

impl WorldDataset for InMemoryWorldDataset {
    fn len(&self) -> usize {
        self.episodes.len()
    }
    fn split(&self) -> Split {
        self.split
    }
    fn action_space(&self) -> &ActionSpace {
        &self.action_space
    }
    fn fps(&self) -> f32 {
        self.fps
    }
    fn resolution(&self) -> [u32; 2] {
        self.resolution
    }
    fn has_rewards(&self) -> bool {
        self.has_rewards
    }
    fn has_dones(&self) -> bool {
        self.has_dones
    }
    fn episode_len(&self, ep: usize) -> usize {
        self.episodes[ep].frames.len()
    }
    fn episode_id(&self, ep: usize) -> &str {
        &self.episodes[ep].id
    }
    fn episode_resolution(&self, ep: usize) -> [u32; 2] {
        let f = &self.episodes[ep].frames[0];
        [f.width, f.height]
    }
    fn get_frame(&self, ep: usize, frame: usize) -> Result<Image> {
        let e = self.episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: self.episodes.len() })?;
        e.frames.get(frame).cloned().ok_or(DataError::OutOfRange { index: frame, len: e.frames.len() })
    }
    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        let img = self.episodes.get(ep)?.frames.get(frame)?;
        ([img.width, img.height] == self.episode_resolution(ep)).then_some(img.data.as_slice())
    }
    fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions> {
        let e = self.episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: self.episodes.len() })?;
        Ok(e.transitions.clone())
    }
    fn get_meta_json(&self, ep: usize) -> Result<Option<String>> {
        let e = self.episodes.get(ep).ok_or(DataError::OutOfRange { index: ep, len: self.episodes.len() })?;
        Ok(e.meta_json.clone())
    }
}
