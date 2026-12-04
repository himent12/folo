//! World episode datasets (`/api/world/datasets`): registration, synthetic generation, persistence
//! under `<data_dir>/world/datasets.json`, episode browsing, and PNG frame rendering.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use axum::http::StatusCode;
use folo_api::{
    RegisterWorldDataset, SyntheticWorldDataset, WorldAction, WorldActionSpace, WorldDataset,
    WorldDatasetFormat, WorldDatasetStats, WorldEpisodeDetail, WorldEpisodePage, WorldEpisodeSummary,
    WorldSplits,
};
use folo_data::world::{
    ActionSpace, ActionStats, DoneFlag, FrameCodec, LoadedWorldDataset, WorldDataset as DataWorldDataset,
    WorldManifest, WorldSplitDataset, WorldStorage, WorldSynthConfig, locate_world, open_world,
    write_world_synth,
};
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::error::{Error, Result};
use crate::index::{data_error, requested_path, write_atomic};
use crate::store::ImageData;
use crate::util::{claim_dir, fnv1a, rfc3339, slug, unique_id, unix_now};

use super::{
    WorldEpisodeQuery, action_space_to_api, encode_png, err_dataset_not_found, err_episode_not_found,
    err_invalid_dataset, err_unknown_format, from_data_split, to_data_split, validate_synthetic_world_req,
};

const REGISTRY_FILE: &str = "datasets.json";
const MAX_CONCURRENT_SYNTH: usize = 2;

struct SynthGate {
    active: Mutex<usize>,
    ready: Condvar,
    limit: usize,
}

impl SynthGate {
    fn new(limit: usize) -> Self {
        Self { active: Mutex::new(0), ready: Condvar::new(), limit }
    }

    fn acquire(&self) -> SynthGateGuard<'_> {
        let mut active = self.active.lock().unwrap_or_else(|p| p.into_inner());
        while *active >= self.limit {
            active = self.ready.wait(active).unwrap_or_else(|p| p.into_inner());
        }
        *active += 1;
        SynthGateGuard { gate: self }
    }
}

struct SynthGateGuard<'a> {
    gate: &'a SynthGate,
}

impl Drop for SynthGateGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.gate.active.lock().unwrap_or_else(|p| p.into_inner());
        *active = active.saturating_sub(1);
        self.gate.ready.notify_one();
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct RegistryFile {
    #[serde(default)]
    datasets: Vec<DatasetRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct DatasetRecord {
    id: String,
    name: String,
    path: String,
    format: WorldDatasetFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    env: Option<String>,
    resolution: u32,
    #[serde(default)]
    fps: f32,
    action_space: WorldActionSpace,
    episodes: u64,
    frames: u64,
    splits: WorldSplits,
    #[serde(default)]
    has_rewards: bool,
    #[serde(default)]
    has_dones: bool,
    created: String,
}

impl DatasetRecord {
    fn to_api(&self, stats: Option<WorldDatasetStats>) -> WorldDataset {
        WorldDataset {
            id: self.id.clone(),
            name: self.name.clone(),
            path: self.path.clone(),
            format: self.format,
            env: self.env.clone(),
            resolution: self.resolution,
            fps: self.fps,
            action_space: self.action_space.clone(),
            episodes: self.episodes,
            frames: self.frames,
            splits: self.splits,
            has_rewards: self.has_rewards,
            has_dones: self.has_dones,
            created: self.created.clone(),
            stats,
        }
    }
}

/// Manages registered world datasets and caches opened handles for fast episode/frame queries.
///
/// Lock order whenever both locks are held: `records` -> `cache`.
pub struct WorldDatasets {
    root: PathBuf,
    records: RwLock<Vec<DatasetRecord>>,
    cache: Mutex<HashMap<String, Arc<LoadedWorldDataset>>>,
    synth_gate: SynthGate,
}

impl WorldDatasets {
    /// Loads `<world_root>/datasets.json` if it exists.
    pub fn open(world_root: PathBuf) -> Self {
        let reg_path = world_root.join(REGISTRY_FILE);
        let records = match std::fs::read(&reg_path) {
            Ok(bytes) => match serde_json::from_slice::<RegistryFile>(&bytes) {
                Ok(file) => file.datasets,
                Err(e) => {
                    tracing::warn!("ignoring unreadable {}: {e}", reg_path.display());
                    Vec::new()
                }
            },
            Err(_) => Vec::new(),
        };
        Self {
            root: world_root,
            records: RwLock::new(records),
            cache: Mutex::new(HashMap::new()),
            synth_gate: SynthGate::new(MAX_CONCURRENT_SYNTH),
        }
    }

    fn persist(&self, records: &[DatasetRecord]) -> Result<()> {
        let path = self.root.join(REGISTRY_FILE);
        let bytes = serde_json::to_vec_pretty(&RegistryFile { datasets: records.to_vec() })
            .map_err(|e| Error::internal(format!("serializing world dataset registry: {e}")))?;
        write_atomic(&path, &bytes).map_err(|e| Error::io(format!("writing {}: {e}", path.display())))
    }

    /// Lists all registered world datasets, oldest first, without `stats`.
    pub fn list(&self) -> Result<Vec<WorldDataset>> {
        let recs = self.records.read().unwrap_or_else(|p| p.into_inner());
        Ok(recs.iter().map(|r| r.to_api(None)).collect())
    }

    /// Registers an existing world dataset directory (or `world.yaml` file) on disk.
    pub fn register(&self, req: RegisterWorldDataset) -> Result<WorldDataset> {
        if req.format == WorldDatasetFormat::Unknown {
            return Err(err_unknown_format(
                "unknown world dataset format (expected `auto`, `packed`, or `frames`)",
            ));
        }
        let path_str = requested_path(&req.path)?;
        let loaded = open_world_checked(Path::new(&path_str), req.format)?;
        let stats = build_api_stats(&loaded)?;
        let default_name = loaded
            .root
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("world-dataset")
            .to_string();
        let name = req
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or(default_name);
        let env = loaded.manifest.environment.clone();
        self.insert_record(name, &loaded, env, stats)
    }

    /// Generates a synthetic world episode dataset atomically under `<data_dir>/world/datasets/` and registers it.
    pub fn create_synthetic(&self, req: SyntheticWorldDataset) -> Result<WorldDataset> {
        let env_id = validate_synthetic_world_req(&req)?;
        let _slot = self.synth_gate.acquire();
        let dir_base = slug(&req.name, env_id);
        let dir = claim_dir(&self.root.join("datasets"), &dir_base)
            .map_err(|e| Error::io(format!("creating world dataset dir: {e}")))?;
        let synth_cfg = WorldSynthConfig {
            environment: env_id.to_string(),
            episodes: req.episodes as usize,
            val_fraction: req.val_fraction,
            resolution: [req.resolution, req.resolution],
            max_steps: req.steps,
            codec: FrameCodec::RawRgb24,
            seed: req.seed,
            ..WorldSynthConfig::default()
        };
        let res = (|| {
            write_world_synth(&synth_cfg, &dir).map_err(|e| data_error(e, &dir.to_string_lossy()))?;
            let loaded = open_world_checked(&dir, WorldDatasetFormat::Packed)?;
            let stats = build_api_stats(&loaded)?;
            self.insert_record(req.name.trim().to_string(), &loaded, Some(env_id.to_string()), stats)
        })();
        res.inspect_err(|_| {
            let _ = std::fs::remove_dir_all(&dir);
        })
    }

    fn insert_record(
        &self,
        name: String,
        loaded: &LoadedWorldDataset,
        env: Option<String>,
        stats: WorldDatasetStats,
    ) -> Result<WorldDataset> {
        let canon = folo_api::json::path(&loaded.root);
        let format = match loaded.manifest.storage {
            WorldStorage::Packed => WorldDatasetFormat::Packed,
            WorldStorage::Frames => WorldDatasetFormat::Frames,
        };
        let [tr, va, te] = loaded.split_sizes();
        let res = loaded.manifest.resolution[0].max(loaded.manifest.resolution[1]);
        let mut recs = self.records.write().unwrap_or_else(|p| p.into_inner());
        let seed = fnv1a(canon.as_bytes()) ^ unix_now().to_bits();
        let id = unique_id("wds", seed, |cand| recs.iter().any(|r| r.id == cand));
        let rec = DatasetRecord {
            id: id.clone(),
            name,
            path: canon,
            format,
            env,
            resolution: res,
            fps: loaded.manifest.fps,
            action_space: action_space_to_api(&loaded.manifest.action_space),
            episodes: stats.episodes,
            frames: stats.frames,
            splits: WorldSplits { train: tr as u64, val: va as u64, test: te as u64 },
            has_rewards: loaded.manifest.has_rewards,
            has_dones: loaded.manifest.has_dones,
            created: rfc3339(unix_now()),
        };
        recs.push(rec.clone());
        if let Err(e) = self.persist(&recs) {
            recs.pop();
            return Err(e);
        }
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).insert(id, Arc::new(loaded.clone()));
        Ok(rec.to_api(Some(stats)))
    }

    /// Returns one world dataset with freshly computed stats.
    pub fn get(&self, id: &str) -> Result<WorldDataset> {
        let (rec, loaded) = self.open_loaded(id)?;
        let stats = build_api_stats(&loaded)?;
        Ok(rec.to_api(Some(stats)))
    }

    /// Unregisters a world dataset (does not delete external user folders).
    pub fn delete(&self, id: &str) -> Result<()> {
        let mut recs = self.records.write().unwrap_or_else(|p| p.into_inner());
        let Some(pos) = recs.iter().position(|r| r.id == id) else {
            return Err(err_dataset_not_found(id));
        };
        let removed = recs.remove(pos);
        if let Err(e) = self.persist(&recs) {
            recs.insert(pos, removed);
            return Err(e);
        }
        self.cache.lock().unwrap_or_else(|p| p.into_inner()).remove(id);
        Ok(())
    }

    /// Returns a paginated list of episodes across the requested split (or all splits).
    pub fn list_episodes(&self, id: &str, q: &WorldEpisodeQuery) -> Result<WorldEpisodePage> {
        let (_, loaded) = self.open_loaded(id)?;
        let splits: &[folo_data::Split] = match q.split {
            Some(s) => match to_data_split(s) {
                folo_data::Split::Train => &[folo_data::Split::Train],
                folo_data::Split::Val => &[folo_data::Split::Val],
                folo_data::Split::Test => &[folo_data::Split::Test],
            },
            None => &[folo_data::Split::Train, folo_data::Split::Val, folo_data::Split::Test],
        };
        let mut total = 0u64;
        let mut episodes = Vec::new();
        for &sp in splits {
            let ds = loaded.split(sp);
            let n = ds.len() as u64;
            let split_start = total;
            total += n;
            let page_start = q.offset.max(split_start);
            let page_end = q.offset.saturating_add(q.limit).min(split_start + n);
            if page_start >= page_end {
                continue;
            }
            for idx in (page_start - split_start) as usize..(page_end - split_start) as usize {
                episodes.push(summarize_episode(id, ds, idx)?);
            }
        }
        Ok(WorldEpisodePage { total, episodes })
    }

    /// Returns full metadata, actions, rewards/dones, and frame URLs for one episode.
    pub fn get_episode(&self, id: &str, episode_id: &str) -> Result<WorldEpisodeDetail> {
        let (_, loaded) = self.open_loaded(id)?;
        let (ds, ep_idx) = find_episode(&loaded, id, episode_id)?;
        let frames = ds.episode_len(ep_idx) as u32;
        let res = ds.episode_resolution(ep_idx);
        let trans = ds.get_transitions(ep_idx).map_err(|e| data_error(e, id))?;
        let actions = extract_api_actions(ds.action_space(), &trans);
        let dones = trans.dones.map(|v| v.into_iter().map(|d| d.is_done()).collect());
        let enc_ep = folo_client::encode(episode_id);
        let frame_urls =
            (0..frames).map(|i| format!("/api/world/datasets/{id}/episodes/{enc_ep}/frames/{i}")).collect();
        Ok(WorldEpisodeDetail {
            id: episode_id.to_string(),
            dataset_id: id.to_string(),
            split: from_data_split(ds.split()),
            frames,
            resolution: res[0].max(res[1]),
            actions,
            rewards: trans.rewards,
            dones,
            frame_urls,
        })
    }

    /// Decodes frame `frame` of `episode_id` and returns PNG bytes.
    pub fn episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> Result<ImageData> {
        let (_, loaded) = self.open_loaded(id)?;
        let (ds, ep_idx) = find_episode(&loaded, id, episode_id)?;
        let len = ds.episode_len(ep_idx);
        if (frame as usize) >= len {
            return Err(err_episode_not_found(id, episode_id));
        }
        let img = ds.get_frame(ep_idx, frame as usize).map_err(|e| data_error(e, id))?;
        let bytes = encode_png(&img)?;
        Ok(ImageData { content_type: "image/png", bytes, immutable: true })
    }

    /// Opens (or fetches from cache) the dataset metadata and backing [`LoadedWorldDataset`].
    pub(crate) fn open_dataset(&self, id: &str) -> Result<(WorldDataset, Arc<LoadedWorldDataset>)> {
        let (rec, loaded) = self.open_loaded(id)?;
        Ok((rec.to_api(None), loaded))
    }

    /// Finds the first registered dataset whose action space matches `target`.
    pub(crate) fn find_matching_action_space(
        &self,
        target: &folo_world::WorldActionConfig,
    ) -> Result<Option<(WorldDataset, Arc<LoadedWorldDataset>)>> {
        let ids: Vec<String> =
            self.records.read().unwrap_or_else(|p| p.into_inner()).iter().map(|r| r.id.clone()).collect();
        for id in ids {
            if let Ok((ds, loaded)) = self.open_dataset(&id)
                && let Ok(cfg) =
                    folo_world::WorldActionConfig::from_action_space(&loaded.manifest.action_space)
                && &cfg == target
            {
                return Ok(Some((ds, loaded)));
            }
        }
        Ok(None)
    }

    fn open_loaded(&self, id: &str) -> Result<(DatasetRecord, Arc<LoadedWorldDataset>)> {
        let rec = {
            let recs = self.records.read().unwrap_or_else(|p| p.into_inner());
            let rec = recs.iter().find(|r| r.id == id).cloned().ok_or_else(|| err_dataset_not_found(id))?;
            if let Some(cached) = self.cache.lock().unwrap_or_else(|p| p.into_inner()).get(id).cloned() {
                return Ok((rec, cached));
            }
            rec
        };
        let loaded = Arc::new(open_world_checked(Path::new(&rec.path), WorldDatasetFormat::Auto)?);
        let recs = self.records.read().unwrap_or_else(|p| p.into_inner());
        if recs.iter().any(|r| r.id == id) {
            self.cache.lock().unwrap_or_else(|p| p.into_inner()).insert(id.to_string(), loaded.clone());
        }
        Ok((rec, loaded))
    }
}

/// Validates manifest split-path containment, storage format, and episode ID uniqueness, then opens the dataset.
pub(crate) fn open_world_checked(path: &Path, expected: WorldDatasetFormat) -> Result<LoadedWorldDataset> {
    let map_open_err = |e: folo_data::DataError| match &e {
        folo_data::DataError::Format(m) if m.starts_with("UNDETECTED:") => err_unknown_format(m.clone()),
        _ => data_error(e, &path.to_string_lossy()),
    };
    let loc = locate_world(path).map_err(map_open_err)?;
    let manifest = WorldManifest::read_from(&loc.manifest).map_err(map_open_err)?;
    validate_manifest_containment(&loc.root, &loc.manifest, &manifest)?;

    let loaded = open_world(path).map_err(map_open_err)?;
    match (expected, loaded.manifest.storage) {
        (WorldDatasetFormat::Packed, WorldStorage::Frames) => {
            return Err(err_unknown_format(format!(
                "{} is a `frames` world dataset, not `packed`",
                path.display()
            )));
        }
        (WorldDatasetFormat::Frames, WorldStorage::Packed) => {
            return Err(err_unknown_format(format!(
                "{} is a `packed` world dataset, not `frames`",
                path.display()
            )));
        }
        (WorldDatasetFormat::Unknown, _) => {
            return Err(err_unknown_format("unknown world dataset format"));
        }
        _ => {}
    }

    let mut seen_eps = HashSet::new();
    for sp in [&loaded.train, &loaded.val, &loaded.test] {
        for i in 0..sp.len() {
            let ep_id = sp.episode_id(i);
            if ep_id.is_empty() {
                return Err(err_invalid_dataset("world dataset contains an empty episode id"));
            }
            if !seen_eps.insert(ep_id) {
                return Err(err_invalid_dataset(format!(
                    "world dataset contains duplicate episode id '{ep_id}'"
                )));
            }
        }
    }
    Ok(loaded)
}

fn validate_manifest_containment(root: &Path, manifest_path: &Path, manifest: &WorldManifest) -> Result<()> {
    let canon_root = std::fs::canonicalize(root)
        .map_err(|e| err_invalid_dataset(format!("resolving dataset root {}: {e}", root.display())))?;
    let canon_manifest = std::fs::canonicalize(manifest_path)
        .map_err(|e| err_invalid_dataset(format!("resolving manifest {}: {e}", manifest_path.display())))?;
    if !canon_manifest.starts_with(&canon_root) {
        return Err(err_invalid_dataset("world.yaml escapes the dataset root directory"));
    }
    for raw in manifest.splits.train.iter().chain(&manifest.splits.val).chain(&manifest.splits.test) {
        validate_split_path(&canon_root, root, raw)?;
    }
    Ok(())
}

fn validate_split_path(canon_root: &Path, root: &Path, raw: &str) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(err_invalid_dataset("world.yaml split entry must not be empty"));
    }
    let p = Path::new(trimmed);
    if p.is_absolute()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':')
    {
        return Err(err_invalid_dataset(format!(
            "world.yaml split path '{raw}' must be relative to the dataset root"
        )));
    }
    if trimmed.split(['/', '\\']).any(|seg| seg == "..")
        || p.components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err(err_invalid_dataset(format!("world.yaml split path '{raw}' escapes the dataset root")));
    }
    let joined = root.join(p);
    if joined.exists() || joined.symlink_metadata().is_ok() {
        let canon_target = std::fs::canonicalize(&joined).map_err(|e| {
            err_invalid_dataset(format!("world.yaml split path '{raw}' cannot be resolved: {e}"))
        })?;
        if !canon_target.starts_with(canon_root) {
            return Err(err_invalid_dataset(format!(
                "world.yaml split path '{raw}' escapes the dataset root"
            )));
        }
        if canon_target.is_dir() {
            for entry in WalkDir::new(&canon_target).max_depth(3) {
                let entry =
                    entry.map_err(|e| err_invalid_dataset(format!("inspecting split path '{raw}': {e}")))?;
                let canon_entry = std::fs::canonicalize(entry.path())
                    .map_err(|e| err_invalid_dataset(format!("resolving {}: {e}", entry.path().display())))?;
                if !canon_entry.starts_with(canon_root) {
                    return Err(err_invalid_dataset(format!(
                        "world.yaml split path '{raw}' contains a link escaping the dataset root"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn build_api_stats(loaded: &LoadedWorldDataset) -> Result<WorldDatasetStats> {
    let raw =
        loaded.stats().map_err(|e| Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", e.to_string()))?;
    let mut min_len = u64::MAX;
    let mut max_len = 0u64;
    for sp in [&loaded.train, &loaded.val, &loaded.test] {
        for i in 0..sp.len() {
            let l = sp.episode_len(i) as u64;
            min_len = min_len.min(l);
            max_len = max_len.max(l);
        }
    }
    if raw.total_episodes == 0 {
        min_len = 0;
    }
    let mean_episode_len =
        if raw.total_episodes > 0 { raw.total_frames as f64 / raw.total_episodes as f64 } else { 0.0 };
    let action_counts = match &loaded.manifest.action_space {
        ActionSpace::Discrete { names } => {
            let mut totals = vec![0u64; names.len()];
            for sp in [&raw.train, &raw.val, &raw.test] {
                if let ActionStats::Discrete { counts, .. } = &sp.actions {
                    for (dst, &c) in totals.iter_mut().zip(counts) {
                        *dst += c;
                    }
                }
            }
            totals
        }
        ActionSpace::Continuous { .. } => Vec::new(),
    };
    Ok(WorldDatasetStats {
        episodes: raw.total_episodes,
        frames: raw.total_frames,
        min_episode_len: min_len,
        max_episode_len: max_len,
        mean_episode_len,
        action_counts,
        bytes: raw.total_bytes,
    })
}

fn find_episode<'a>(
    loaded: &'a LoadedWorldDataset,
    dataset_id: &str,
    episode_id: &str,
) -> Result<(&'a WorldSplitDataset, usize)> {
    for sp in [&loaded.train, &loaded.val, &loaded.test] {
        for i in 0..sp.len() {
            if sp.episode_id(i) == episode_id {
                return Ok((sp, i));
            }
        }
    }
    Err(err_episode_not_found(dataset_id, episode_id))
}

fn summarize_episode(dataset_id: &str, ds: &WorldSplitDataset, ep_idx: usize) -> Result<WorldEpisodeSummary> {
    let ep_id = ds.episode_id(ep_idx).to_string();
    let enc_ep = folo_client::encode(&ep_id);
    let frames = ds.episode_len(ep_idx) as u32;
    let trans = ds.get_transitions(ep_idx).map_err(|e| data_error(e, dataset_id))?;
    let total_reward = trans.rewards.as_ref().map(|r| r.iter().copied().sum());
    let terminated =
        trans.dones.as_ref().is_some_and(|d| d.iter().any(|f| matches!(f, DoneFlag::Terminated)));
    Ok(WorldEpisodeSummary {
        thumb_url: Some(format!("/api/world/datasets/{dataset_id}/episodes/{enc_ep}/frames/0")),
        id: ep_id,
        split: from_data_split(ds.split()),
        frames,
        total_reward,
        terminated,
    })
}

fn extract_api_actions(
    space: &ActionSpace,
    trans: &folo_data::world::EpisodeTransitions,
) -> Vec<WorldAction> {
    match space {
        ActionSpace::Discrete { .. } => {
            trans.actions_discrete.iter().copied().map(WorldAction::Discrete).collect()
        }
        ActionSpace::Continuous { dim, .. } => {
            trans.actions_continuous.chunks_exact(*dim).map(|c| WorldAction::Continuous(c.to_vec())).collect()
        }
    }
}
