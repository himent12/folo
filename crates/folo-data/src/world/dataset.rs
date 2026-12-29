//! World episode dataset abstraction supporting packed `.fep` shards and loose `frames/` layouts.

use crate::dataset::Split;
use crate::error::{DataError, Result, read_string_guarded};
use crate::image::{Image, is_image_path, probe_size, read_image};
use crate::world::boxes::{WorldBoxSidecar, load_world_boxes};
use crate::world::manifest::{FrameCodec, WorldManifest, WorldStorage, locate_world};
use crate::world::shard::FepShard;
use crate::world::types::{Action, ActionSpace, DoneFlag};
use crate::world::{bail_fmt, guard_io, strip_bom};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

crate::data_structs! {
    /// All transitions (`N - 1` steps) for one episode of length `N >= 2`.
    @plain Clone, Debug, PartialEq EpisodeTransitions {
        pub actions_discrete: Vec<u32> => "Discrete actions (`N - 1` values), empty when continuous.",
        pub actions_continuous: Vec<f32> => "Continuous actions (`(N - 1) * dim` values), empty when discrete.",
        pub rewards: Option<Vec<f32>> => "Optional per-step scalar rewards (`N - 1` values).",
        pub dones: Option<Vec<DoneFlag>> => "Optional per-step [`DoneFlag`] values (`N - 1` values).",
    }
}

impl EpisodeTransitions {
    pub(crate) fn with_capacity(space: &ActionSpace, cap: usize, has_rewards: bool, has_dones: bool) -> Self {
        Self {
            actions_discrete: if space.is_discrete() { Vec::with_capacity(cap) } else { Vec::new() },
            actions_continuous: if space.is_continuous() {
                Vec::with_capacity(cap * space.size())
            } else {
                Vec::new()
            },
            rewards: has_rewards.then(|| Vec::with_capacity(cap)),
            dones: has_dones.then(|| Vec::with_capacity(cap)),
        }
    }

    pub(crate) fn push_rd(&mut self, reward: Option<f32>, done: Option<DoneFlag>) {
        if let Some(r) = &mut self.rewards {
            r.push(reward.unwrap_or(0.0));
        }
        if let Some(d) = &mut self.dones {
            d.push(done.unwrap_or(DoneFlag::Running));
        }
    }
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
    fn from_manifest(root: Option<PathBuf>, split: Split, m: &WorldManifest, backing: SplitBacking) -> Self {
        Self {
            root,
            split,
            action_space: m.action_space.clone(),
            fps: m.fps,
            resolution: m.resolution,
            has_rewards: m.has_rewards,
            has_dones: m.has_dones,
            codec: m.codec,
            backing,
        }
    }

    pub(crate) fn empty(root: Option<PathBuf>, split: Split, manifest: &WorldManifest) -> Self {
        let backing = match manifest.storage {
            WorldStorage::Packed => {
                SplitBacking::Packed { shards: Vec::new(), shard_paths: Vec::new(), episodes: Vec::new() }
            }
            WorldStorage::Frames => SplitBacking::Frames { episodes: Vec::new() },
        };
        Self::from_manifest(root, split, manifest, backing)
    }

    /// Loads the optional entity bounding-box sidecar (`<split>_boxes.json`) for this split.
    pub fn load_boxes(&self) -> Result<Option<WorldBoxSidecar>> {
        self.root.as_deref().map_or(Ok(None), |r| load_world_boxes(r, self.split.as_str()))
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

/// Implements the 6 metadata forwarding getters of [`WorldDataset`].
macro_rules! impl_world_dataset_meta {
    (fields) => {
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
    };
    (delegate |$s:ident| $target:expr) => {
        fn split(&$s) -> Split {
            ($target).split()
        }
        fn action_space(&$s) -> &ActionSpace {
            ($target).action_space()
        }
        fn fps(&$s) -> f32 {
            ($target).fps()
        }
        fn resolution(&$s) -> [u32; 2] {
            ($target).resolution()
        }
        fn has_rewards(&$s) -> bool {
            ($target).has_rewards()
        }
        fn has_dones(&$s) -> bool {
            ($target).has_dones()
        }
    };
}
pub(crate) use impl_world_dataset_meta;

impl WorldDataset for WorldSplitDataset {
    impl_world_dataset_meta!(fields);
    fn len(&self) -> usize {
        match &self.backing {
            SplitBacking::Packed { episodes, .. } => episodes.len(),
            SplitBacking::Frames { episodes } => episodes.len(),
        }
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
                let e = get_checked(episodes, ep)?;
                shards[e.shard_idx].decode_frame(e.local_idx, frame)
            }
            SplitBacking::Frames { episodes } => {
                let p = get_checked(&get_checked(episodes, ep)?.frame_paths, frame)?;
                guard_io(p)?;
                read_image(p)
            }
        }
    }
    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        let SplitBacking::Packed { shards, episodes, .. } = &self.backing else { return None };
        let e = (self.codec == FrameCodec::RawRgb24).then(|| episodes.get(ep)).flatten()?;
        shards[e.shard_idx].frame_bytes(e.local_idx, frame).ok()
    }
    fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions> {
        match &self.backing {
            SplitBacking::Packed { shards, episodes, .. } => {
                let e = get_checked(episodes, ep)?;
                let b = shards[e.shard_idx].episode(e.local_idx)?;
                Ok(EpisodeTransitions {
                    actions_discrete: b.discrete_actions()?,
                    actions_continuous: b.continuous_actions()?,
                    rewards: b.rewards()?,
                    dones: b.dones()?,
                })
            }
            SplitBacking::Frames { episodes } => {
                let e = get_checked(episodes, ep)?;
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
                let e = get_checked(episodes, ep)?;
                let b = shards[e.shard_idx].episode(e.local_idx)?;
                Ok((!b.meta_json.is_empty()).then(|| b.meta_json.to_string()))
            }
            SplitBacking::Frames { episodes } => {
                let Some(p) = &get_checked(episodes, ep)?.meta_path else { return Ok(None) };
                Ok(Some(read_string_guarded(p)?))
            }
        }
    }
    fn load_boxes(&self) -> Result<Option<WorldBoxSidecar>> {
        WorldSplitDataset::load_boxes(self)
    }
}

crate::data_structs! {
    /// An opened world dataset across `train`, `val`, and `test` splits.
    @plain Clone LoadedWorldDataset {
        pub root: PathBuf => "Dataset root directory.",
        pub manifest: WorldManifest => "Parsed `world.yaml` manifest.",
        pub train: WorldSplitDataset => "Training split.",
        pub val: WorldSplitDataset => "Validation split.",
        pub test: WorldSplitDataset => "Test split.",
        pub sources: Vec<PathBuf> => "Files and directories read when opening this dataset.",
    }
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

    /// Frame, step and optional metadata files in all loose splits. For packed
    /// data this is empty. The manifest, split folders and shards are in [`Self::sources`].
    pub fn loose_episode_files(&self) -> impl Iterator<Item = &Path> {
        Split::ALL.into_iter().flat_map(|split| {
            self.split(split).frame_episodes().iter().flat_map(|ep| {
                std::iter::once(&ep.steps_path)
                    .chain(&ep.meta_path)
                    .chain(&ep.frame_paths)
                    .map(PathBuf::as_path)
            })
        })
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
    let shown = crate::paths::shown(path);
    if hdr.codec != manifest.codec {
        bail_fmt!("shard {shown} codec {:?} disagrees with world.yaml {:?}", hdr.codec, manifest.codec);
    }
    if hdr.continuous_actions != manifest.action_space.is_continuous()
        || hdr.action_dim as usize != manifest.action_space.size()
    {
        bail_fmt!("shard {shown} action space disagrees with world.yaml");
    }
    for (name, got, want) in [
        ("has_rewards", hdr.has_rewards, manifest.has_rewards),
        ("has_dones", hdr.has_dones, manifest.has_dones),
    ] {
        if got != want {
            bail_fmt!("shard {shown} {name}={got} disagrees with world.yaml {name}={want}");
        }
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
    Ok(WorldSplitDataset::from_manifest(
        Some(root.to_path_buf()),
        split,
        manifest,
        SplitBacking::Packed { shards, shard_paths, episodes },
    ))
}

fn frame_candidates(frames_dir: &Path) -> Result<impl Iterator<Item = (std::fs::DirEntry, PathBuf)>> {
    let entries = std::fs::read_dir(frames_dir).map_err(|e| DataError::io(frames_dir, e))?;
    Ok(entries.flatten().filter_map(|entry| {
        let path = entry.path();
        is_image_path(&path).then_some((entry, path))
    }))
}

/// The checker needs only paths and reads every file itself. On Windows the listing
/// supplies the file type, but links still need a following lookup.
pub(crate) fn sorted_frame_images(frames_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<_> = frame_candidates(frames_dir)?
        .filter_map(|(entry, path)| {
            if cfg!(windows)
                && let Ok(kind) = entry.file_type()
                && !kind.is_symlink()
            {
                return kind.is_file().then_some(path);
            }
            path.is_file().then_some(path)
        })
        .collect();
    paths.sort();
    Ok(paths)
}

/// Sorted frame paths and their combined size, with one lookup per image candidate.
fn frame_images_with_sizes(frames_dir: &Path) -> Result<(Vec<PathBuf>, u64)> {
    let mut paths: Vec<_> = frame_candidates(frames_dir)?.map(|(_, path)| path).collect();
    // Path metadata follows links and sees updates through other NTFS hard links
    // that can leave the length in the directory listing stale.
    let probe = |path: &mut PathBuf| {
        if let Ok(meta) = path.metadata()
            && meta.is_file()
        {
            return meta.len();
        }
        // Mark failed lookups and non-files in place. A zero-byte file is still a frame.
        path.clear();
        0
    };
    let bytes = if cfg!(windows) && paths.len() >= 16 && !crate::par::is_serial() {
        use rayon::prelude::*;
        paths.par_iter_mut().with_min_len(2).map(probe).sum()
    } else {
        paths.iter_mut().map(probe).sum()
    };
    paths.retain(|p| !p.as_os_str().is_empty());
    paths.sort();
    Ok((paths, bytes))
}

fn discover_episode_dirs(dir: &Path) -> Result<Vec<PathBuf>> {
    if dir.join("frames").is_dir() && dir.join("steps.jsonl").is_file() {
        return Ok(vec![dir.to_path_buf()]);
    }
    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| DataError::io(dir, e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    subdirs.sort();
    Ok(subdirs)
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
        guard_io(&dir)?;
        sources.push(dir.clone());
        if !dir.is_dir() {
            return Err(DataError::io(
                &dir,
                std::io::Error::new(std::io::ErrorKind::NotFound, "split directory does not exist"),
            ));
        }
        for ep_dir in discover_episode_dirs(&dir)? {
            episodes.push(scan_frames_episode(&ep_dir, manifest)?);
        }
    }
    Ok(WorldSplitDataset::from_manifest(
        Some(root.to_path_buf()),
        split,
        manifest,
        SplitBacking::Frames { episodes },
    ))
}

pub(crate) fn scan_frames_episode(ep_dir: &Path, manifest: &WorldManifest) -> Result<FramesEpisodeEntry> {
    guard_io(ep_dir)?;
    let id = ep_dir
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            DataError::Format(format!("invalid episode directory name {}", crate::paths::shown(ep_dir)))
        })?
        .to_string();
    let frames_dir = ep_dir.join("frames");
    guard_io(&frames_dir)?;
    if !frames_dir.is_dir() {
        bail_fmt!("episode {id} is missing frames/ directory at {}", crate::paths::shown(&frames_dir));
    }
    let (frame_paths, frame_bytes) = frame_images_with_sizes(&frames_dir)?;
    if frame_paths.len() < 2 {
        bail_fmt!("episode {id} has {} frames (need at least 2)", frame_paths.len());
    }
    let steps_path = ep_dir.join("steps.jsonl");
    guard_io(&steps_path)?;
    if !steps_path.is_file() {
        bail_fmt!("episode {id} is missing steps.jsonl at {}", crate::paths::shown(&steps_path));
    }
    let _ = parse_steps_jsonl(
        &steps_path,
        frame_paths.len() - 1,
        &manifest.action_space,
        manifest.has_rewards,
        manifest.has_dones,
    )?;
    for f in &frame_paths {
        guard_io(f)?;
    }
    let (w, h) = probe_size(&frame_paths[0])?;
    let file_len = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    let mut total_bytes = file_len(&steps_path) + frame_bytes;
    let meta_candidate = ep_dir.join("meta.json");
    let meta_path = if meta_candidate.is_file() {
        guard_io(&meta_candidate)?;
        total_bytes += file_len(&meta_candidate);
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
    let text = read_string_guarded(path)?;
    let lines: Vec<&str> = strip_bom(&text).lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() != expected_transitions {
        bail_fmt!(
            "{}: expected {expected_transitions} transitions for {} frames, got {}",
            crate::paths::shown(path),
            expected_transitions + 1,
            lines.len()
        );
    }
    let mut out = EpisodeTransitions::with_capacity(space, lines.len(), has_rewards, has_dones);
    let lbl = |line, message: String| DataError::Label { path: path.to_path_buf(), line, message };
    for (idx, line) in lines.iter().enumerate() {
        let ln = idx + 1;
        let parsed: StepJsonLine =
            serde_json::from_str(line).map_err(|e| lbl(ln, format!("invalid step JSON: {e}")))?;
        match (space, parsed.action) {
            (ActionSpace::Discrete { .. }, Action::Discrete(a)) => out.actions_discrete.push(a),
            (ActionSpace::Continuous { dim, .. }, Action::Continuous(vals)) => {
                if vals.len() != *dim {
                    return Err(lbl(
                        ln,
                        format!("continuous action length {} != expected dim {dim}", vals.len()),
                    ));
                }
                out.actions_continuous.extend_from_slice(&vals);
            }
            _ => return Err(lbl(ln, "action kind does not match world.yaml action_space".into())),
        }
        out.push_rd(parsed.reward, parsed.done);
    }
    Ok(out)
}

crate::data_structs! {
    /// One in-memory episode for [`InMemoryWorldDataset`].
    @plain Clone, Debug InMemoryEpisode {
        pub id: String => "Unique episode identifier.",
        pub frames: Vec<Image> => "Sequence of `N >= 2` RGB frames.",
        pub transitions: EpisodeTransitions => "Transitions (`N - 1` steps).",
        pub meta_json: Option<String> => "Optional JSON metadata.",
    }
    /// In-memory [`WorldDataset`] for tests and procedural rollouts.
    @plain Clone, Debug InMemoryWorldDataset {
        pub split: Split => "Split label.",
        pub action_space: ActionSpace => "Action space.",
        pub fps: f32 => "Nominal FPS.",
        pub resolution: [u32; 2] => "Nominal `[width, height]`.",
        pub has_rewards: bool => "Whether rewards are populated.",
        pub has_dones: bool => "Whether done flags are populated.",
        pub episodes: Vec<InMemoryEpisode> => "Episodes stored in memory.",
    }
}

impl WorldDataset for InMemoryWorldDataset {
    impl_world_dataset_meta!(fields);
    fn len(&self) -> usize {
        self.episodes.len()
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
        get_checked(&get_checked(&self.episodes, ep)?.frames, frame).cloned()
    }
    fn get_raw_rgb24(&self, ep: usize, frame: usize) -> Option<&[u8]> {
        let img = self.episodes.get(ep)?.frames.get(frame)?;
        ([img.width, img.height] == self.episode_resolution(ep)).then_some(img.data.as_slice())
    }
    fn get_transitions(&self, ep: usize) -> Result<EpisodeTransitions> {
        Ok(get_checked(&self.episodes, ep)?.transitions.clone())
    }
    fn get_meta_json(&self, ep: usize) -> Result<Option<String>> {
        Ok(get_checked(&self.episodes, ep)?.meta_json.clone())
    }
}

fn get_checked<T>(slice: &[T], index: usize) -> Result<&T> {
    slice.get(index).ok_or(DataError::OutOfRange { index, len: slice.len() })
}
