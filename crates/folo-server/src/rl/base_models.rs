//! Unified RL base-model catalog across Vision detectors (`detect:*`), World models (`world:*`),
//! Omni models (`omni:*`), and trained RL policies (`omni-rl:*`), plus local `.folo` registration.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::RwLock;

use folo_api::{RegisterRlBaseModel, RlBaseModel, RlBaseModelKind};
use folo_nn::io::FoloFile;
use folo_omni::{OMNI_RL_TASK, OMNI_TASK, inspect_omni_actor_critic_meta, inspect_omni_meta};
use folo_world::{inspect_world_meta, inspect_world_vae_meta};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::index::{requested_path, write_atomic};
use crate::label::{agent_jpeg, agent_jpeg_of};
use crate::models::read_meta;
use crate::store::{ImageQuery, Store, check_run_name};
use crate::util::{fnv1a, rfc3339, unique_id, unix_now};
use crate::world::{
    WorldEpisodeQuery, check_guard, fallback_action_space, invalid_weights_err, open_regular_file,
};

use super::policies::RlPolicies;
use super::{err_base_model_not_found, err_invalid_config, from_data_action_space};

const MAX_SAMPLE_IMAGES: usize = 4;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RegisteredBaseModel {
    model: RlBaseModel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vae_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent_omni_path: Option<String>,
}

#[derive(Default, Serialize, Deserialize)]
struct BaseModelsFile {
    #[serde(default)]
    models: Vec<RegisteredBaseModel>,
}

/// Resolved RL base model with its local weights path, optional paired VAE/Omni paths, and metadata.
#[derive(Clone, Debug)]
pub struct ResolvedBaseModel {
    /// Wire descriptor of the base model.
    pub model: RlBaseModel,
    /// Path to the backing `.folo` file on disk.
    pub path: PathBuf,
    /// Optional spatial VAE weights path for latent-space models.
    pub vae_path: Option<PathBuf>,
    /// Optional parent `FoloOmniModel` weights path for resuming `omni-rl` policies.
    pub parent_omni_path: Option<PathBuf>,
    /// Policy id in [`RlPolicies`] when this base model resolved from a server-managed saved policy.
    pub(crate) source_policy_id: Option<String>,
    /// Optional vision run id or world dataset id for finding sample reference images.
    pub(crate) sample_dataset_id: Option<String>,
    /// Optional world dataset id for finding sample episode frames.
    pub(crate) sample_world_dataset_id: Option<String>,
}

/// Manages manually registered base models in `<data_dir>/rl/base_models.json` and merges them with
/// live Vision models, World models, and saved RL policies.
pub struct RlBaseModels {
    index_path: PathBuf,
    registered: RwLock<Vec<RegisteredBaseModel>>,
}

impl RlBaseModels {
    /// Opens or initializes `<data_dir>/rl/base_models.json`.
    pub fn open(index_path: PathBuf) -> Self {
        let registered = std::fs::read(&index_path)
            .ok()
            .and_then(|b| match serde_json::from_slice::<BaseModelsFile>(&b) {
                Ok(f) => Some(f.models),
                Err(e) => {
                    tracing::warn!("ignoring unreadable {}: {e}", index_path.display());
                    None
                }
            })
            .unwrap_or_default();
        Self { index_path, registered: RwLock::new(registered) }
    }

    /// Lists all base models across Vision detectors, World models, registered `.folo` checkpoints,
    /// and trained RL policies, newest first.
    pub fn list(&self, store: &dyn Store, policies: &RlPolicies) -> Result<Vec<RlBaseModel>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        // 1. Registered base models (`omni:*`, `detect:*`, `world:*`, `omni-rl:*`).
        for reg in self.registered.read().unwrap_or_else(|p| p.into_inner()).iter() {
            if seen.insert(reg.model.id.clone()) {
                let mut m = reg.model.clone();
                if m.kind == RlBaseModelKind::OmniRl && reg.parent_omni_path.is_none() {
                    m.ready_for_direct_rl = false;
                }
                out.push(m);
            }
        }

        // 2. Vision detectors from Store::list_models_with_arch.
        if let Ok(models) = store.list_models_with_arch() {
            for (m, arch) in models {
                let id = format!("detect:{}", m.id);
                if seen.insert(id.clone()) {
                    out.push(RlBaseModel {
                        id,
                        source_id: m.id,
                        kind: RlBaseModelKind::Detect,
                        name: m.name,
                        arch,
                        classes: m.classes,
                        resolution: [m.imgsz, m.imgsz],
                        action_space: None,
                        predict_reward_done: false,
                        size_bytes: m.bytes,
                        created: m.created,
                        path: m.path,
                        ready_for_direct_rl: false,
                    });
                }
            }
        }

        // 3. World models from Store::worlds() (skipping `world-vae` spatial codecs).
        if let Ok(worlds) = store.worlds()
            && let Ok(wmodels) = worlds.list_models()
        {
            for m in wmodels {
                if m.imgsz == 0 || m.context_frames == 0 {
                    continue;
                }
                let id = format!("world:{}", m.id);
                if seen.insert(id.clone()) {
                    let res = [m.width.unwrap_or(m.imgsz), m.height.unwrap_or(m.imgsz)];
                    out.push(RlBaseModel {
                        id,
                        source_id: m.id,
                        kind: RlBaseModelKind::World,
                        name: m.name,
                        arch: m.arch.as_str().to_string(),
                        classes: Vec::new(),
                        resolution: res,
                        action_space: Some(m.action_space),
                        predict_reward_done: m.predict_reward || m.predict_done,
                        size_bytes: m.bytes,
                        created: m.created,
                        path: m.path,
                        ready_for_direct_rl: false,
                    });
                }
            }
        }

        // 4. Trained RL policies (`omni-rl:*`).
        for rec in policies.records() {
            let id = format!("omni-rl:{}", rec.policy.id);
            if seen.insert(id.clone()) {
                out.push(RlBaseModel {
                    id,
                    source_id: rec.policy.id,
                    kind: RlBaseModelKind::OmniRl,
                    name: rec.policy.name,
                    arch: "folo-omni-rl".into(),
                    classes: rec.classes,
                    resolution: rec.resolution,
                    action_space: Some(rec.policy.action_space),
                    predict_reward_done: true,
                    size_bytes: rec.policy.size_bytes,
                    created: rec.policy.created,
                    path: Some(rec.weights_path),
                    ready_for_direct_rl: rec.parent_omni_path.is_some(),
                });
            }
        }

        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        Ok(out)
    }

    /// Inspects a local `.folo` weights file (`detect`, `world`, `omni`, or `omni-rl`), persists its
    /// registration in `<data_dir>/rl/base_models.json`, and returns the [`RlBaseModel`].
    pub fn register(&self, req: RegisterRlBaseModel) -> Result<RlBaseModel> {
        let path_str = requested_path(&req.path)?;
        let src = PathBuf::from(&path_str);
        check_guard(&src)?;
        let _ = open_regular_file(&src)?;

        let display_name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => {
                check_run_name(n)?;
                n.to_string()
            }
            None => src.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string(),
        };

        let vae_path = match req.vae_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(vp) => {
                let vp_clean = requested_path(vp)?;
                let vp_buf = PathBuf::from(&vp_clean);
                check_guard(&vp_buf)?;
                let _ = open_regular_file(&vp_buf)?;
                inspect_world_vae_meta(&vp_buf)
                    .map_err(|e| invalid_weights_err(format!("invalid vae_path weights: {e}")))?;
                Some(folo_api::json::path(&vp_buf))
            }
            None => None,
        };

        let file = FoloFile::open(&src)
            .map_err(|e| invalid_weights_err(format!("not a readable .folo weights file: {e}")))?;
        let fs = std::fs::metadata(&src).map_err(|e| Error::io(format!("stat {}: {e}", src.display())))?;
        let size_bytes = fs.len();
        let created = rfc3339(unix_now());
        let canonical_path = folo_api::json::path(&src);

        let task = file.task();
        let (kind, arch, classes, resolution, action_space, predict_reward_done, ready_for_direct_rl) =
            if task.is_detect() {
                let meta = read_meta(&src)?;
                (
                    RlBaseModelKind::Detect,
                    meta.arch_name,
                    meta.classes,
                    [meta.imgsz, meta.imgsz],
                    None,
                    false,
                    false,
                )
            } else if task.as_str() == "world" {
                let meta = inspect_world_meta(&src)
                    .map_err(|e| invalid_weights_err(format!("invalid world weights: {e}")))?;
                if meta.model.latent_space {
                    return Err(err_invalid_config(
                        "latent world models require an Omni checkpoint + VAE; register a pixel world model or an Omni model + VAE",
                    ));
                }
                let space = match &meta.action_space {
                    Some(sp) => from_data_action_space(sp),
                    None => fallback_action_space(&meta.model.action),
                };
                (
                    RlBaseModelKind::World,
                    meta.model.scale.as_str().to_string(),
                    Vec::new(),
                    meta.model.image_size,
                    Some(space),
                    meta.model.predict_reward_done,
                    false,
                )
            } else if task.as_str() == OMNI_TASK {
                let meta = inspect_omni_meta(&src)
                    .map_err(|e| invalid_weights_err(format!("invalid omni weights: {e}")))?;
                let space = match &meta.action_space {
                    Some(sp) => from_data_action_space(sp),
                    None => fallback_action_space(&meta.model.action),
                };
                let ready = !meta.model.latent_space || vae_path.is_some();
                let classes = if !meta.model.class_names.is_empty() {
                    meta.model.class_names.clone()
                } else {
                    (0..meta.model.num_classes).map(|i| format!("class_{i}")).collect()
                };
                (
                    RlBaseModelKind::Omni,
                    meta.model.scale.as_str().to_string(),
                    classes,
                    [meta.model.image_size[0] as u32, meta.model.image_size[1] as u32],
                    Some(space),
                    meta.model.predict_reward_done,
                    ready,
                )
            } else if task.as_str() == OMNI_RL_TASK {
                let meta = inspect_omni_actor_critic_meta(&src)
                    .map_err(|e| invalid_weights_err(format!("invalid omni-rl policy weights: {e}")))?;
                (
                    RlBaseModelKind::OmniRl,
                    meta.config.arch_name(),
                    Vec::new(),
                    [64, 64],
                    Some(from_data_action_space(&meta.action_space)),
                    true,
                    false,
                )
            } else {
                return Err(invalid_weights_err(format!(
                    "unsupported folo.task `{}` for RL base model (expected `detect`, `world`, `omni`, or `omni-rl`)",
                    task.as_str()
                )));
            };

        if kind != RlBaseModelKind::Omni && vae_path.is_some() {
            return Err(err_invalid_config(
                "vae_path is only valid when registering a latent-space `omni` base model",
            ));
        }

        let mut guard = self.registered.write().unwrap_or_else(|p| p.into_inner());
        // If the exact same path & kind is already registered, stage the update before persisting.
        if let Some(pos) = guard
            .iter()
            .position(|r| r.model.kind == kind && r.model.path.as_deref() == Some(canonical_path.as_str()))
        {
            let mut staged = guard.clone();
            let existing = &mut staged[pos];
            existing.model.name = display_name;
            existing.model.arch = arch;
            existing.model.classes = classes;
            existing.model.resolution = resolution;
            existing.model.action_space = action_space;
            existing.model.predict_reward_done = predict_reward_done;
            existing.model.size_bytes = size_bytes;
            existing.model.ready_for_direct_rl = ready_for_direct_rl;
            existing.vae_path = vae_path;
            let updated = existing.model.clone();
            self.persist_locked(&staged)?;
            *guard = staged;
            return Ok(updated);
        }

        let prefix = match kind {
            RlBaseModelKind::Detect => "det",
            RlBaseModelKind::World => "wm",
            RlBaseModelKind::Omni => "om",
            RlBaseModelKind::OmniRl => "rlp",
        };
        let seed = fnv1a(canonical_path.as_bytes()) ^ fnv1a(display_name.as_bytes()) ^ unix_now().to_bits();
        let source_id = unique_id(prefix, seed, |cand| {
            let full = format!("{}:{cand}", kind.as_str());
            guard.iter().any(|r| r.model.id == full)
        });
        let id = format!("{}:{source_id}", kind.as_str());
        let model = RlBaseModel {
            id,
            source_id,
            kind,
            name: display_name,
            arch,
            classes,
            resolution,
            action_space,
            predict_reward_done,
            size_bytes,
            created,
            path: Some(canonical_path),
            ready_for_direct_rl,
        };
        guard.push(RegisteredBaseModel { model: model.clone(), vae_path, parent_omni_path: None });
        if let Err(e) = self.persist_locked(&guard) {
            guard.pop();
            return Err(e);
        }
        Ok(model)
    }

    /// Resolves a composite `base_model_id` (`detect:*`, `world:*`, `omni:*`, `omni-rl:*`) to its
    /// backing `.folo` path, metadata, optional VAE / parent omni path, and sample dataset links.
    pub fn resolve(&self, store: &dyn Store, policies: &RlPolicies, id: &str) -> Result<ResolvedBaseModel> {
        let id = id.trim();
        if let Some(reg) =
            self.registered.read().unwrap_or_else(|p| p.into_inner()).iter().find(|r| r.model.id == id)
        {
            let path =
                reg.model.path.as_deref().map(PathBuf::from).ok_or_else(|| err_base_model_not_found(id))?;
            return Ok(ResolvedBaseModel {
                model: {
                    let mut m = reg.model.clone();
                    if m.kind == RlBaseModelKind::OmniRl && reg.parent_omni_path.is_none() {
                        m.ready_for_direct_rl = false;
                    }
                    m
                },
                path,
                vae_path: reg.vae_path.as_deref().map(PathBuf::from),
                parent_omni_path: reg.parent_omni_path.as_deref().map(PathBuf::from),
                source_policy_id: None,
                sample_dataset_id: None,
                sample_world_dataset_id: None,
            });
        }

        if let Some(pol_id) = id.strip_prefix("omni-rl:")
            && let Some(rec) = policies.find_record(pol_id)
        {
            let ready = rec.parent_omni_path.is_some();
            return Ok(ResolvedBaseModel {
                model: RlBaseModel {
                    id: id.to_string(),
                    source_id: rec.policy.id.clone(),
                    kind: RlBaseModelKind::OmniRl,
                    name: rec.policy.name,
                    arch: "folo-omni-rl".into(),
                    classes: rec.classes,
                    resolution: rec.resolution,
                    action_space: Some(rec.policy.action_space),
                    predict_reward_done: true,
                    size_bytes: rec.policy.size_bytes,
                    created: rec.policy.created,
                    path: Some(rec.weights_path.clone()),
                    ready_for_direct_rl: ready,
                },
                path: PathBuf::from(&rec.weights_path),
                vae_path: rec.vae_path.as_deref().map(PathBuf::from),
                parent_omni_path: rec.parent_omni_path.as_deref().map(PathBuf::from),
                source_policy_id: Some(rec.policy.id),
                sample_dataset_id: None,
                sample_world_dataset_id: None,
            });
        }

        if let Some(mid) = id.strip_prefix("detect:")
            && let Ok((m, arch)) = store.get_model_with_arch(mid)
            && let Some(ref p) = m.path
        {
            let sample_dataset_id = m
                .run_id
                .as_deref()
                .and_then(|rid| store.get_run(rid).ok())
                .map(|r| r.config.dataset_id)
                .or_else(|| {
                    store.list_datasets().ok()?.into_iter().find(|ds| ds.classes == m.classes).map(|ds| ds.id)
                });
            return Ok(ResolvedBaseModel {
                model: RlBaseModel {
                    id: id.to_string(),
                    source_id: m.id,
                    kind: RlBaseModelKind::Detect,
                    name: m.name,
                    arch,
                    classes: m.classes,
                    resolution: [m.imgsz, m.imgsz],
                    action_space: None,
                    predict_reward_done: false,
                    size_bytes: m.bytes,
                    created: m.created,
                    path: Some(p.clone()),
                    ready_for_direct_rl: false,
                },
                path: PathBuf::from(p),
                vae_path: None,
                parent_omni_path: None,
                source_policy_id: None,
                sample_dataset_id,
                sample_world_dataset_id: None,
            });
        }

        if let Some(wid) = id.strip_prefix("world:")
            && let Ok(worlds) = store.worlds()
            && let Ok(m) = worlds.get_model(wid)
            && m.imgsz > 0
            && m.context_frames > 0
            && let Some(ref p) = m.path
        {
            let res = [m.width.unwrap_or(m.imgsz), m.height.unwrap_or(m.imgsz)];
            return Ok(ResolvedBaseModel {
                model: RlBaseModel {
                    id: id.to_string(),
                    source_id: m.id,
                    kind: RlBaseModelKind::World,
                    name: m.name,
                    arch: m.arch.as_str().to_string(),
                    classes: Vec::new(),
                    resolution: res,
                    action_space: Some(m.action_space),
                    predict_reward_done: m.predict_reward || m.predict_done,
                    size_bytes: m.bytes,
                    created: m.created,
                    path: Some(p.clone()),
                    ready_for_direct_rl: false,
                },
                path: PathBuf::from(p),
                vae_path: None,
                parent_omni_path: None,
                source_policy_id: None,
                sample_dataset_id: None,
                sample_world_dataset_id: m.dataset_id,
            });
        }

        Err(err_base_model_not_found(id))
    }

    fn persist_locked(&self, models: &[RegisteredBaseModel]) -> Result<()> {
        let bytes = serde_json::to_vec_pretty(&BaseModelsFile { models: models.to_vec() })
            .map_err(|e| Error::internal(format!("serializing {}: {e}", self.index_path.display())))?;
        write_atomic(&self.index_path, &bytes)
            .map_err(|e| Error::io(format!("writing {}: {e}", self.index_path.display())))
    }
}

/// Collects up to 4 JPEG-encoded sample images from a base model's dataset or world dataset so the
/// environment-designing coding agent can inspect the visual domain.
pub(crate) fn collect_sample_jpegs(
    store: &dyn Store,
    resolved: &ResolvedBaseModel,
    image_side: u32,
) -> Vec<Vec<u8>> {
    let mut jpegs = Vec::new();
    if let Some(ref ds_id) = resolved.sample_dataset_id
        && let Ok(page) = store.list_images(
            ds_id,
            &ImageQuery { split: None, offset: 0, limit: MAX_SAMPLE_IMAGES as u64, class: None },
        )
    {
        for im in page.images.iter().take(MAX_SAMPLE_IMAGES) {
            if let Ok(path) = store.dataset_image_path(ds_id, &im.id)
                && let Ok(img) = agent_jpeg(&path, image_side)
            {
                jpegs.push(img.jpeg);
            }
        }
    }
    if jpegs.is_empty()
        && let Some(ref wds_id) = resolved.sample_world_dataset_id
        && let Ok(worlds) = store.worlds()
        && let Ok(page) = worlds.list_episodes(
            wds_id,
            &WorldEpisodeQuery { split: None, offset: 0, limit: MAX_SAMPLE_IMAGES as u64 },
        )
    {
        for ep in page.episodes.iter().take(MAX_SAMPLE_IMAGES) {
            if let Ok(frame) = worlds.episode_frame(wds_id, &ep.id, 0)
                && let Ok(decoded) = folo_data::decode(&frame.bytes)
                && let Ok(img) = agent_jpeg_of(decoded, image_side)
            {
                jpegs.push(img.jpeg);
            }
        }
    }
    jpegs
}
