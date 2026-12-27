//! Trained world models (`/api/world/models`): discovery across completed runs and
//! `<data_dir>/world/models/`, evaluation with `(bytes, mtime)`-validated cached reports,
//! collision-free F16/F32 export, raw `.folo` weight streaming downloads, and atomic deletion.

use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use folo_api::{
    ModelPrecision, Split, WorldActionSpace, WorldArch, WorldEvalReport, WorldEvalRequest, WorldExportFormat,
    WorldExportResult, WorldExportSpec, WorldModel, WorldOdeSolver, WorldRun,
};
use folo_data::world::{ENV_NAMES, EnvConfig, WorldDataset as DataWorldDataset, create_env};
use folo_nn::Module;
use folo_nn::io::Namespace;
use folo_nn::io::safetensors::Container;
use folo_world::{
    LatentFlowWorldModel, RolloutEngine, SampleConfig, WORLD_VAE_TASK, WorldActionConfig, WorldEvalConfig,
    WorldEvaluator, WorldModel as _, WorldVaeMeta, WorldWeightsMeta, export_world_f16, export_world_vae_f16,
    inspect_world_meta, inspect_world_vae_meta, load_world_vae, load_world_vae_from_bytes,
    load_world_weights_from_bytes, save_world_vae, save_world_weights,
};
use serde::{Deserialize, Serialize};

use crate::engine;
use crate::error::{Error, Result};
use crate::index::{requested_path, write_atomic};
use crate::store::{Weights, WeightsFormat, check_run_name, weights_file_name};
use crate::util::{fnv1a, lock_m, remove_file_if_exists, rfc3339, short_id, slug};

use super::datasets::WorldDatasets;
use super::runs::{WorldRuns, world_run_model_id};
use super::{
    RegisterWorldModel, action_space_to_api, err_invalid_config, err_model_not_found, err_run_active,
    parse_solver, scale_to_arch, to_data_split, validate_latent_size, world_error,
};

pub(crate) const MAX_EVAL_EPISODES: u32 = 1000;
const VAE_LINKS_FILE: &str = "vae_links.json";

#[derive(Serialize, Deserialize)]
struct CachedEval {
    bytes: u64,
    mtime_ns: u128,
    report: WorldEvalReport,
}

/// Kind of `.folo` weights stored in a [`WorldModelRef`].
#[derive(Clone, Debug)]
pub(crate) enum WorldWeightsKind {
    Flow(WorldWeightsMeta),
    Vae,
}

/// Resolved world model descriptor with its backing `.folo` file on disk.
#[derive(Clone, Debug)]
pub(crate) struct WorldModelRef {
    pub(crate) model: WorldModel,
    pub(crate) path: PathBuf,
    pub(crate) kind: WorldWeightsKind,
    pub(crate) vae_id: Option<String>,
    pub(crate) vae_path: Option<PathBuf>,
}

/// Manages world model discovery, evaluation caching, export, weights streaming, and deletion.
pub struct WorldModels {
    models_dir: PathBuf,
    eval_dir: PathBuf,
    vae_dir: PathBuf,
    vae_links_lock: Mutex<()>,
    datasets: Arc<WorldDatasets>,
    runs: Arc<WorldRuns>,
}

impl WorldModels {
    /// Creates a model index rooted at `<data_dir>/world/models`.
    pub fn open(models_dir: PathBuf, datasets: Arc<WorldDatasets>, runs: Arc<WorldRuns>) -> Self {
        let eval_dir = models_dir.join(".eval");
        let vae_dir = models_dir.join(".vae");
        Self { models_dir, eval_dir, vae_dir, vae_links_lock: Mutex::new(()), datasets, runs }
    }

    /// Lists all world models (from finished runs and `<data_dir>/world/models/`), newest first.
    pub fn list(&self) -> Vec<WorldModel> {
        let mut all = self.all_refs();
        all.sort_by(|a, b| b.model.created.cmp(&a.model.created).then_with(|| a.model.id.cmp(&b.model.id)));
        all.into_iter().map(|r| r.model).collect()
    }

    /// Returns one world model by id.
    pub fn get(&self, id: &str) -> Result<WorldModel> {
        Ok(self.resolve(id)?.model)
    }

    /// Registers/imports an existing `.folo` world model (`world`) or spatial VAE (`world-vae`)
    /// file into `<data_dir>/world/models/` atomically without mutating the source file.
    pub fn register(&self, req: RegisterWorldModel) -> Result<WorldModel> {
        let path_str = requested_path(&req.path)?;
        let src = PathBuf::from(&path_str);
        check_guard(&src)?;

        let stem = slug(&resolve_display_name(req.name.as_deref(), &src, "world-model")?, "world-model");
        let req_vae_id = parse_vae_id_opt(req.vae_id.as_deref())?;
        let mut src_file = open_regular_file(&src)?;
        std::fs::create_dir_all(&self.models_dir)
            .map_err(|e| Error::io(format!("creating {}: {e}", self.models_dir.display())))?;
        let name = |n: u32| {
            let tag = if n == 1 { String::new() } else { format!("-{n}") };
            self.models_dir.join(format!("{stem}{tag}.folo"))
        };
        let creating = |e: std::io::Error| Error::io(format!("creating {}: {e}", name(1).display()));
        let tmp = folo_nn::io::temp_path(&self.models_dir).map_err(creating)?;

        type StagedVae = (String, Vec<u8>);
        let (out_path, vae_link) = (|| -> Result<(PathBuf, Option<StagedVae>)> {
            {
                let mut dst = std::fs::File::create(&tmp)
                    .map_err(|e| Error::io(format!("creating {}: {e}", tmp.display())))?;
                std::io::copy(&mut src_file, &mut dst)
                    .map_err(|e| Error::io(format!("copying {} to {}: {e}", src.display(), tmp.display())))?;
            }
            let header = Container::read_header(&tmp)
                .map_err(|e| invalid_weights_err(format!("not a readable .folo weights file: {e}")))?;
            let (validated, _, _) = validate_registered_world_header(
                &header,
                req_vae_id.as_deref(),
                || {
                    load_world_vae(&tmp)
                        .map(|_| ())
                        .map_err(|e| invalid_weights_err(format!("invalid world-vae weights: {e}")))
                },
                || {
                    inspect_world_meta(&tmp)
                        .map_err(|e| invalid_weights_err(format!("invalid world weights: {e}")))
                },
                |meta, vid| {
                    let (vpath, vmeta) = self.resolve_vae(vid)?;
                    check_vae_compat(meta, vid, &vmeta.vae)?;
                    Ok((vid.to_string(), read_model_bytes(&vpath, vid)?))
                },
            )?;
            let vae_link = match validated {
                ValidatedWorldWeights::Flow(_, link) => link,
                ValidatedWorldWeights::Vae(()) => None,
            };
            let out_path = folo_nn::io::publish_free(&tmp, name).map_err(creating)?;
            Ok((out_path, vae_link))
        })()
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;

        if let Some((vid, vbytes)) = vae_link
            && let Err(err) = self.save_standalone_vae(&out_path, Some(&vid), Some(&vbytes))
        {
            let _ = std::fs::remove_file(&out_path);
            return Err(err);
        }

        self.all_refs().into_iter().find(|r| r.path == out_path).map(|r| r.model).ok_or_else(|| {
            Error::internal(format!("registered model '{}' could not be inspected", out_path.display()))
        })
    }

    /// Resolves `id` to a registered `.folo` file path and verifies it is a valid `world-vae` codec.
    pub fn resolve_vae_path(&self, id: &str) -> Result<PathBuf> {
        Ok(self.resolve_vae(id)?.0)
    }

    pub(crate) fn resolve_vae(&self, id: &str) -> Result<(PathBuf, WorldVaeMeta)> {
        let mref = self.resolve(id)?;
        match mref.kind {
            WorldWeightsKind::Vae => {
                let meta = inspect_world_vae_meta(&mref.path).map_err(world_error)?;
                Ok((mref.path, meta))
            }
            WorldWeightsKind::Flow(_) => Err(err_invalid_config(format!(
                "vae_id '{id}' refers to a world flow model, not a `{WORLD_VAE_TASK}` spatial VAE"
            ))),
        }
    }

    /// Resolve the optional VAE reference associated with a world model.
    pub(crate) fn resolve_vae_for(
        &self,
        model_id: &str,
        vae_id: Option<&str>,
        vae_path: Option<&Path>,
    ) -> Result<PathBuf> {
        if let Some(p) = vae_path
            && is_regular_file(p)
        {
            return Ok(p.to_path_buf());
        }
        let vae_id = vae_id.ok_or_else(|| {
            err_invalid_config(format!("latent world model '{model_id}' has no associated `vae_id`"))
        })?;
        self.resolve_vae_path(vae_id)
    }

    /// Find the codec file required by a stored latent model reference.
    pub(crate) fn resolve_model_vae_path(&self, mref: &WorldModelRef) -> Result<PathBuf> {
        self.resolve_vae_for(&mref.model.id, mref.vae_id.as_deref(), mref.vae_path.as_deref())
    }

    pub(crate) fn resolve(&self, id: &str) -> Result<WorldModelRef> {
        if let Some(rest) = id.strip_prefix("wm_") {
            let (suffix, is_last) = rest.strip_suffix("-last").map_or((rest, false), |s| (s, true));
            if let Ok(entry) = self.runs.get_entry(&format!("wrun_{suffix}"))
                && !entry.is_deleted()
            {
                let (run, wdir) = (entry.run(), entry.dir().join("weights"));
                let path = wdir.join(if is_last { "last.folo" } else { "best.folo" });
                let name = if is_last { format!("{} (last)", run.name) } else { run.name.clone() };
                if is_regular_file(&path)
                    && let Some(r) = self.inspect_run_file(&path, id.to_string(), name, &run, &wdir)
                {
                    return Ok(r);
                }
            }
        }
        self.all_refs().into_iter().find(|r| r.model.id == id).ok_or_else(|| err_model_not_found(id))
    }

    /// Evaluates model `id` on a dataset split (default `val`, full split up to `1000` episodes)
    /// or matching built-in environment and caches the report keyed to `(bytes, mtime)`.
    pub fn eval(&self, id: &str, req: WorldEvalRequest, device_str: &str) -> Result<WorldEvalReport> {
        let mref = self.resolve(id)?;
        let WorldWeightsKind::Flow(meta) = &mref.kind else {
            return Err(err_invalid_config(format!(
                "model '{id}' is a `{WORLD_VAE_TASK}` spatial VAE, not an interactive world model"
            )));
        };
        let (solver, denoise_steps) =
            validate_eval_params(&req, meta.default_solver, meta.default_denoise_steps)?;
        let (bytes, stamp) = read_weights_with_stamp(&mref.path, id)?;
        let (mut model, _meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
        let device = engine::resolve(device_str)?;
        let sample_cfg = SampleConfig::new(solver, denoise_steps);

        let ds_pair = if let Some(ref ds_id) = req.dataset_id {
            Some(self.datasets.open_dataset(ds_id)?)
        } else if let Some(ref ds_id) = mref.model.dataset_id {
            self.datasets.open_dataset(ds_id).ok()
        } else {
            self.datasets.find_matching_action_space(&meta.model.action)?
        };

        let result = if meta.model.latent_space {
            let latent = load_latent_world_model(model, &self.resolve_model_vae_path(&mref)?, device)?;
            let mut rollout = RolloutEngine::new(latent, sample_cfg, req.seed).map_err(world_error)?;
            eval_with_engine(id, meta, &req, sample_cfg, ds_pair, &mut rollout)?
        } else {
            if !device.is_cpu() {
                model.to_device(device).map_err(engine::nn_error)?;
            }
            let mut rollout = RolloutEngine::new(model, sample_cfg, req.seed).map_err(world_error)?;
            eval_with_engine(id, meta, &req, sample_cfg, ds_pair, &mut rollout)?
        };

        if !device.is_cpu() {
            engine::release_gpu_memory(device);
        }
        self.write_cached_eval(id, stamp, &result.report);
        Ok(result.report)
    }

    /// Exports model `id` as `folo-f16` or `folo-f32` into `<data_dir>/world/models/` (`onnx` is `501`),
    /// embedding the source model id and publishing atomically without overwriting existing files.
    pub fn export(&self, id: &str, spec: WorldExportSpec) -> Result<WorldExportResult> {
        if spec.format == WorldExportFormat::Onnx {
            return Err(Error::not_implemented("ONNX export for world models")
                .hint("export `folo-f16` or `folo-f32` instead"));
        }
        let mref = self.resolve(id)?;
        std::fs::create_dir_all(&self.models_dir)
            .map_err(|e| Error::io(format!("creating {}: {e}", self.models_dir.display())))?;
        let suffix = match spec.format {
            WorldExportFormat::FoloF16 => "f16",
            WorldExportFormat::FoloF32 => "f32",
            WorldExportFormat::Onnx => unreachable!(),
        };
        let stem = slug(&mref.model.name, "world-model");
        let id_slug = slug(&mref.model.id, "model");
        let name = |n: u32| {
            let tag = if n == 1 { String::new() } else { format!("-{n}") };
            self.models_dir.join(format!("{stem}-{id_slug}-{suffix}{tag}.folo"))
        };
        let is_latent = matches!(&mref.kind, WorldWeightsKind::Flow(meta) if meta.model.latent_space);
        let vae_bytes_for_export = is_latent
            .then(|| self.resolve_model_vae_path(&mref).ok().and_then(|vp| std::fs::read(vp).ok()))
            .flatten();
        let creating = |e: std::io::Error| Error::io(format!("creating {}: {e}", name(1).display()));
        let tmp = folo_nn::io::temp_path(&self.models_dir).map_err(creating)?;
        let out_path = (|| -> Result<PathBuf> {
            let bytes = read_model_bytes(&mref.path, id)?;
            match (&mref.kind, spec.format) {
                (WorldWeightsKind::Flow(_), WorldExportFormat::FoloF16) => {
                    let (m, meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
                    export_world_f16(&tmp, &m, &meta, None).map_err(world_error)?;
                }
                (WorldWeightsKind::Flow(_), WorldExportFormat::FoloF32) => {
                    let (m, meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
                    save_world_weights(&tmp, &m, &meta, None).map_err(world_error)?;
                }
                (WorldWeightsKind::Vae, WorldExportFormat::FoloF16) => {
                    let (v, meta) = load_world_vae_from_bytes(bytes).map_err(world_error)?;
                    export_world_vae_f16(&tmp, &v, &meta, None).map_err(world_error)?;
                }
                (WorldWeightsKind::Vae, WorldExportFormat::FoloF32) => {
                    let (v, meta) = load_world_vae_from_bytes(bytes).map_err(world_error)?;
                    save_world_vae(&tmp, &v, &meta, None).map_err(world_error)?;
                }
                (_, WorldExportFormat::Onnx) => unreachable!(),
            }
            folo_nn::io::publish_free(&tmp, name).map_err(creating)
        })()
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        if is_latent
            && (mref.vae_id.is_some() || vae_bytes_for_export.is_some())
            && let Err(err) =
                self.save_standalone_vae(&out_path, mref.vae_id.as_deref(), vae_bytes_for_export.as_deref())
        {
            let _ = std::fs::remove_file(&out_path);
            return Err(err);
        }
        let written_bytes = std::fs::metadata(&out_path)
            .map_err(|e| Error::io(format!("stat {}: {e}", out_path.display())))?
            .len();
        Ok(WorldExportResult {
            path: folo_api::json::path(&out_path),
            bytes: written_bytes,
            format: spec.format,
        })
    }

    /// Opens the `.folo` weights file of `id` for raw `application/octet-stream` streaming.
    pub fn weights(&self, id: &str) -> Result<Weights> {
        let mref = self.resolve(id)?;
        let file_name = weights_file_name(&mref.model.name, WeightsFormat::Stored);
        Weights::open(&mref.path, id, file_name)
            .map_err(|e| if e.status == StatusCode::NOT_FOUND { err_model_not_found(id) } else { e })
    }

    /// Deletes a world model (`409 world_run_active` if its owning run is active).
    ///
    /// Removes weight files from disk before clearing `run.model_id` so a failed delete leaves
    /// disk state and `run.json` consistent.
    pub fn delete(&self, id: &str) -> Result<()> {
        for entry in self.runs.entries() {
            let run = entry.run();
            if run_owns_model_id(&run, id) {
                return Err(err_run_active(&run.id));
            }
        }
        let mref = self.resolve(id)?;
        let owning_entry = match mref.model.run_id.as_ref() {
            Some(run_id) => match self.runs.get_entry(run_id) {
                Ok(entry) => {
                    if entry.run().status.is_active() {
                        return Err(err_run_active(run_id));
                    }
                    Some((run_id.clone(), entry))
                }
                Err(_) => None,
            },
            None => None,
        };

        if let Some((run_id, entry)) = owning_entry {
            let wdir = entry.dir().join("weights");
            let best_id = world_run_model_id(&run_id, false);
            let last_id = world_run_model_id(&run_id, true);
            if id == last_id && is_regular_file(&wdir.join("best.folo")) {
                remove_file_if_exists(&wdir.join("last.folo"))?;
                let _ = std::fs::remove_file(self.eval_dir.join(format!("{last_id}.json")));
                entry.replace_model_id_if(&last_id, Some(best_id));
            } else {
                for name in ["best.folo", "last.folo", "vae.folo"] {
                    remove_file_if_exists(&wdir.join(name))?;
                }
                entry.clear_model_id();
                let _ = std::fs::remove_file(self.eval_dir.join(format!("{best_id}.json")));
                let _ = std::fs::remove_file(self.eval_dir.join(format!("{last_id}.json")));
            }
        } else {
            remove_file_if_exists(&mref.path)?;
            let _ = std::fs::remove_file(self.eval_dir.join(format!("{id}.json")));
            if let Some(fname) = mref.path.file_name().and_then(|s| s.to_str()) {
                let _ = std::fs::remove_file(self.vae_dir.join(fname));
                self.remove_vae_link(fname);
            }
        }
        Ok(())
    }

    fn all_refs(&self) -> Vec<WorldModelRef> {
        let mut out = Vec::new();
        let mut used_ids = HashSet::new();

        for entry in self.runs.entries() {
            let run = entry.run();
            if run.status.is_active() {
                continue;
            }
            let wdir = entry.dir().join("weights");
            let (best, last) = (wdir.join("best.folo"), wdir.join("last.folo"));
            let chosen = if is_regular_file(&best) {
                Some((best, world_run_model_id(&run.id, false), run.name.clone()))
            } else if is_regular_file(&last) {
                Some((last, world_run_model_id(&run.id, true), format!("{} (last)", run.name)))
            } else {
                None
            };
            if let Some((path, id, name)) = chosen
                && let Some(r) = self.inspect_run_file(&path, id.clone(), name, &run, &wdir)
            {
                used_ids.insert(id);
                out.push(r);
            }
        }

        let vae_links = self.read_vae_links();
        if let Ok(rd) = std::fs::read_dir(&self.models_dir) {
            let mut paths: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| is_regular_file(p) && p.extension().and_then(|s| s.to_str()) == Some("folo"))
                .collect();
            paths.sort();
            for path in paths {
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("world.folo");
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("world");
                let mut h = fnv1a(fname.as_bytes());
                let id = loop {
                    let cand = short_id("wm", h);
                    if !used_ids.contains(&cand) {
                        break cand;
                    }
                    h = crate::util::mix64(h);
                };
                let vae_snap = self.vae_dir.join(fname);
                let vae_path = is_regular_file(&vae_snap).then_some(vae_snap);
                if let Some(r) = self.inspect_file(
                    &path,
                    id.clone(),
                    stem.to_string(),
                    None,
                    None,
                    false,
                    false,
                    vae_links.get(fname).cloned(),
                    vae_path,
                ) {
                    used_ids.insert(id);
                    out.push(r);
                }
            }
        }
        out
    }

    fn inspect_run_file(
        &self,
        path: &Path,
        id: String,
        name: String,
        run: &WorldRun,
        wdir: &Path,
    ) -> Option<WorldModelRef> {
        let vae_snap = wdir.join("vae.folo");
        let vae_path = is_regular_file(&vae_snap).then_some(vae_snap);
        self.inspect_file(
            path,
            id,
            name,
            Some(run.id.clone()),
            Some(run.config.dataset_id.clone()),
            run.config.predict_reward,
            run.config.predict_done,
            run.config.vae_id.clone(),
            vae_path,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inspect_file(
        &self,
        path: &Path,
        id: String,
        name: String,
        run_id: Option<String>,
        dataset_id: Option<String>,
        run_predict_reward: bool,
        run_predict_done: bool,
        vae_id: Option<String>,
        vae_path: Option<PathBuf>,
    ) -> Option<WorldModelRef> {
        let header = Container::read_header(path).ok()?;
        let map = header.metadata.as_ref()?;
        let (task, params, precision) = parse_header_meta(&header);
        let task = task?;
        if task != "world" && task != WORLD_VAE_TASK {
            return None;
        }
        let cfg_str = map.get("folo.config")?;
        let fs = std::fs::metadata(path).ok()?;
        let stamp = file_stamp(&fs);
        let created = rfc3339(
            fs.modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0.0, |d| d.as_secs_f64()),
        );
        let path_str = Some(folo_api::json::path(path));

        if task == WORLD_VAE_TASK {
            let vae_meta: WorldVaeMeta = serde_json::from_str(cfg_str).ok()?;
            vae_meta.validate().ok()?;
            return Some(WorldModelRef {
                model: build_vae_model(id, name, params, fs.len(), created, precision, path_str),
                path: path.to_path_buf(),
                kind: WorldWeightsKind::Vae,
                vae_id: None,
                vae_path: None,
            });
        }

        let meta: WorldWeightsMeta = serde_json::from_str(cfg_str).ok()?;
        meta.validate().ok()?;
        let predict_reward = meta.model.predict_reward_done && (run_id.is_none() || run_predict_reward);
        let predict_done = meta.model.predict_reward_done && (run_id.is_none() || run_predict_done);
        let eval = self.read_cached_eval(&id, stamp);
        let model = build_flow_model(
            &meta,
            id,
            name,
            predict_reward,
            predict_done,
            params,
            fs.len(),
            created,
            run_id,
            dataset_id,
            eval,
            precision,
            path_str,
        );
        Some(WorldModelRef {
            model,
            path: path.to_path_buf(),
            kind: WorldWeightsKind::Flow(meta),
            vae_id,
            vae_path,
        })
    }

    fn read_cached_eval(&self, id: &str, stamp: (u64, u128)) -> Option<WorldEvalReport> {
        let bytes = std::fs::read(self.eval_dir.join(format!("{id}.json"))).ok()?;
        let cached: CachedEval = serde_json::from_slice(&bytes).ok()?;
        ((cached.bytes, cached.mtime_ns) == stamp).then_some(cached.report)
    }

    fn write_cached_eval(&self, id: &str, stamp: (u64, u128), report: &WorldEvalReport) {
        let cached = CachedEval { bytes: stamp.0, mtime_ns: stamp.1, report: report.clone() };
        if let Ok(bytes) = serde_json::to_vec_pretty(&cached) {
            let _ = write_atomic(&self.eval_dir.join(format!("{id}.json")), &bytes);
        }
    }

    fn vae_links_path(&self) -> PathBuf {
        self.models_dir.join(VAE_LINKS_FILE)
    }

    fn read_vae_links(&self) -> BTreeMap<String, String> {
        std::fs::read(self.vae_links_path())
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    fn set_vae_link(&self, fname: &str, vae_id: &str) -> Result<()> {
        let _guard = lock_m(&self.vae_links_lock);
        let mut links = self.read_vae_links();
        links.insert(fname.to_string(), vae_id.to_string());
        let path = self.vae_links_path();
        crate::util::write_pretty(&path, &links)
    }

    fn remove_vae_link(&self, fname: &str) {
        let _guard = lock_m(&self.vae_links_lock);
        let mut links = self.read_vae_links();
        if links.remove(fname).is_some()
            && let Ok(bytes) = serde_json::to_vec_pretty(&links)
        {
            let _ = write_atomic(&self.vae_links_path(), &bytes);
        }
    }

    fn save_standalone_vae(
        &self,
        out_path: &Path,
        vae_id: Option<&str>,
        vae_bytes: Option<&[u8]>,
    ) -> Result<()> {
        let Some(fname) = out_path.file_name().and_then(|s| s.to_str()) else {
            return Ok(());
        };
        let snap_path = self.vae_dir.join(fname);
        let res = (|| -> Result<()> {
            if let Some(bytes) = vae_bytes {
                write_atomic(&snap_path, bytes)
                    .map_err(|e| Error::io(format!("writing {}: {e}", snap_path.display())))?;
            }
            if let Some(vid) = vae_id {
                self.set_vae_link(fname, vid)?;
            }
            Ok(())
        })();
        if res.is_err() {
            let _ = std::fs::remove_file(&snap_path);
            self.remove_vae_link(fname);
        }
        res
    }
}

pub(crate) fn is_regular_file(p: &Path) -> bool {
    std::fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_file())
}

pub(crate) use super::{
    check_guard, empty_split_eval_err, fallback_action_space, invalid_weights_err, open_regular_file,
    parse_vae_id_opt, read_model_bytes,
};

/// Choose a validated model name from the supplied name, file path or fallback.
pub(crate) fn resolve_display_name(given: Option<&str>, path: &Path, fallback: &str) -> Result<String> {
    match given.map(str::trim).filter(|s| !s.is_empty()) {
        Some(n) => {
            check_run_name(n)?;
            Ok(n.to_string())
        }
        None => Ok(path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback)
            .to_string()),
    }
}

/// Validated codec weights or flow metadata with an optional latent codec.
pub(crate) enum ValidatedWorldWeights<V, L> {
    Vae(V),
    Flow(WorldWeightsMeta, Option<L>),
}

/// Validates a `.folo` container header for world model or spatial VAE registration.
pub(crate) fn validate_registered_world_header<V, L>(
    header: &Container,
    req_vae_id: Option<&str>,
    load_vae: impl FnOnce() -> Result<V>,
    load_world: impl FnOnce() -> Result<WorldWeightsMeta>,
    check_vae: impl FnOnce(&WorldWeightsMeta, &str) -> Result<L>,
) -> Result<(ValidatedWorldWeights<V, L>, u64, Option<ModelPrecision>)> {
    let (task, params, precision) = parse_header_meta(header);
    let validated = match task {
        Some(WORLD_VAE_TASK) => {
            if req_vae_id.is_some() {
                return Err(err_invalid_config(
                    "vae_id is only valid when registering a latent `world` model",
                ));
            }
            ValidatedWorldWeights::Vae(load_vae()?)
        }
        Some("world") => {
            let meta = load_world()?;
            if params == 0 {
                return Err(invalid_weights_err("world weights file contains no model tensors"));
            }
            let link = match req_vae_id {
                Some(vid) => {
                    if !meta.model.latent_space {
                        return Err(err_invalid_config(
                            "vae_id is only valid when registering a latent-space world model",
                        ));
                    }
                    Some(check_vae(&meta, vid)?)
                }
                None => None,
            };
            ValidatedWorldWeights::Flow(meta, link)
        }
        other => {
            return Err(invalid_weights_err(format!(
                "expected a `world` or `{WORLD_VAE_TASK}` .folo file, got folo.task = {}",
                other.unwrap_or("<missing>")
            )));
        }
    };
    Ok((validated, params, precision))
}

pub(crate) fn parse_header_meta(header: &Container) -> (Option<&str>, u64, Option<ModelPrecision>) {
    let map = header.metadata.as_ref();
    let task = map.and_then(|m| m.get("folo.task")).map(String::as_str);
    let params = header
        .tensors
        .iter()
        .filter(|t| Namespace::of(&t.name) == Namespace::Model)
        .map(|t| t.shape.iter().product::<usize>() as u64)
        .sum();
    let precision = match map.and_then(|m| m.get("folo.dtype")).map(String::as_str) {
        None | Some("F32") => Some(ModelPrecision::F32),
        Some("F16") => Some(ModelPrecision::F16),
        Some(_) => None,
    };
    (task, params, precision)
}

pub(crate) fn check_vae_compat(
    world_meta: &WorldWeightsMeta,
    vid: &str,
    vcfg: &folo_world::WorldVaeConfig,
) -> Result<()> {
    if world_meta.model.latent_channels != vcfg.latent_channels {
        return Err(err_invalid_config(format!(
            "latent world model latent_channels ({}) does not match VAE '{vid}' latent_channels ({})",
            world_meta.model.latent_channels, vcfg.latent_channels
        )));
    }
    validate_latent_size(world_meta.model.image_size, vcfg)
}

pub(crate) fn validate_eval_params(
    req: &WorldEvalRequest,
    default_solver: folo_world::OdeSolver,
    default_denoise_steps: usize,
) -> Result<(folo_world::OdeSolver, usize)> {
    let solver = match req.solver {
        Some(s) => parse_solver(s)?,
        None => default_solver,
    };
    let denoise_steps = match req.denoise_steps {
        Some(n) if (1..=128).contains(&n) => n as usize,
        Some(_) => return Err(err_invalid_config("denoise_steps must be in 1..=128")),
        None => default_denoise_steps,
    };
    if let Some(h) = req.rollout_horizon
        && !(1..=64).contains(&h)
    {
        return Err(err_invalid_config("rollout_horizon must be in 1..=64"));
    }
    if let Some(ep) = req.episodes
        && !(1..=MAX_EVAL_EPISODES).contains(&ep)
    {
        return Err(err_invalid_config(format!("episodes must be in 1..={MAX_EVAL_EPISODES}")));
    }
    Ok((solver, denoise_steps))
}

pub(crate) fn run_owns_model_id(run: &WorldRun, id: &str) -> bool {
    run.status.is_active()
        && (world_run_model_id(&run.id, false) == id
            || world_run_model_id(&run.id, true) == id
            || run.model_id.as_deref() == Some(id)
            || run.config.vae_id.as_deref() == Some(id))
}

pub(crate) fn build_vae_model(
    id: String,
    name: String,
    params: u64,
    bytes: u64,
    created: String,
    precision: Option<ModelPrecision>,
    path: Option<String>,
) -> WorldModel {
    WorldModel {
        id,
        name,
        arch: WorldArch::FoloWorldN,
        imgsz: 0,
        context_frames: 0,
        denoise_steps: 0,
        solver: WorldOdeSolver::Euler,
        action_space: WorldActionSpace::Discrete { names: Vec::new() },
        predict_reward: false,
        predict_done: false,
        params,
        bytes,
        created,
        run_id: None,
        dataset_id: None,
        eval: None,
        precision,
        path,
        width: None,
        height: None,
        memory_channels: 0,
        latent_space: true,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_flow_model(
    meta: &WorldWeightsMeta,
    id: String,
    name: String,
    predict_reward: bool,
    predict_done: bool,
    params: u64,
    bytes: u64,
    created: String,
    run_id: Option<String>,
    dataset_id: Option<String>,
    eval: Option<WorldEvalReport>,
    precision: Option<ModelPrecision>,
    path: Option<String>,
) -> WorldModel {
    let action_space = match &meta.action_space {
        Some(sp) => action_space_to_api(sp),
        None => fallback_action_space(&meta.model.action),
    };
    WorldModel {
        id,
        name,
        arch: scale_to_arch(meta.model.scale),
        imgsz: meta.model.image_size[0].max(meta.model.image_size[1]),
        context_frames: meta.model.context_len as u32,
        denoise_steps: meta.default_denoise_steps as u32,
        solver: meta.default_solver.to_api(),
        action_space,
        predict_reward,
        predict_done,
        params,
        bytes,
        created,
        run_id,
        dataset_id,
        eval,
        precision,
        path,
        width: Some(meta.model.image_size[0]),
        height: Some(meta.model.image_size[1]),
        memory_channels: meta.model.memory_channels as u32,
        latent_space: meta.model.latent_space,
    }
}

pub(crate) fn load_latent_world_model(
    mut model: folo_world::FlowWorldModel,
    vae_path: &Path,
    device: folo_core::Device,
) -> Result<LatentFlowWorldModel> {
    let (mut vae, _) = load_world_vae(vae_path).map_err(world_error)?;
    if vae.weight_dtype() != model.weight_dtype() {
        vae.to_dtype(model.weight_dtype()).map_err(engine::nn_error)?;
    }
    if !device.is_cpu() {
        model.to_device(device).map_err(engine::nn_error)?;
        vae.to_device(device).map_err(engine::nn_error)?;
    }
    LatentFlowWorldModel::new(model, vae).map_err(world_error)
}

fn eval_with_engine<W: folo_world::WorldModel>(
    id: &str,
    meta: &WorldWeightsMeta,
    req: &WorldEvalRequest,
    sample_cfg: SampleConfig,
    ds_pair: Option<(folo_api::WorldDataset, Arc<folo_data::world::LoadedWorldDataset>)>,
    engine: &mut RolloutEngine<W>,
) -> Result<folo_world::WorldEvalResult> {
    let ctx_len = meta.model.context_len;
    let make_cfg = |horizon: usize, max_episodes: usize| WorldEvalConfig {
        sample: sample_cfg,
        horizon,
        max_episodes,
        counterfactual_pairs: max_episodes.clamp(1, 4),
        counterfactual_horizon: horizon.min(4),
        entity_color_tol: 36,
        seed: req.seed,
        ..WorldEvalConfig::default()
    };
    if let Some((_, loaded)) = ds_pair {
        let target_split = req.split.unwrap_or(Split::Val);
        let split_ds = loaded.split(to_data_split(target_split));
        if split_ds.is_empty() {
            return Err(empty_split_eval_err(target_split, !loaded.train.is_empty()));
        }
        let max_ep_len = (0..split_ds.len()).map(|i| split_ds.episode_len(i)).max().unwrap_or(0);
        let horizon = req
            .rollout_horizon
            .map_or_else(|| max_ep_len.saturating_sub(ctx_len).clamp(1, 8), |h| h as usize);
        let max_episodes =
            req.episodes.map_or_else(|| split_ds.len().min(MAX_EVAL_EPISODES as usize), |e| e as usize);
        WorldEvaluator::evaluate_dataset(engine, split_ds, &make_cfg(horizon, max_episodes.max(1)))
            .map_err(world_error)
    } else if let Some(env_name) = matching_builtin_env(&meta.model.action) {
        let (horizon, max_episodes) =
            (req.rollout_horizon.unwrap_or(4) as usize, req.episodes.unwrap_or(2) as usize);
        let env_cfg = EnvConfig {
            resolution: meta.model.image_size,
            max_steps: (ctx_len + horizon + 4) as u32,
            ..EnvConfig::default()
        };
        WorldEvaluator::evaluate_env(engine, env_name, env_cfg, &make_cfg(horizon, max_episodes))
            .map_err(world_error)
    } else {
        Err(Error::new(
            StatusCode::NOT_FOUND,
            "no_matching_dataset",
            format!("no registered world dataset matches model '{id}' action space"),
        )
        .hint("pass `dataset_id` in the eval request body or register a compatible dataset"))
    }
}

fn file_stamp(meta: &std::fs::Metadata) -> (u64, u128) {
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    (meta.len(), mtime_ns)
}

fn read_weights_with_stamp(path: &Path, id: &str) -> Result<(Vec<u8>, (u64, u128))> {
    let mut f = std::fs::File::open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            err_model_not_found(id)
        } else {
            Error::io(format!("reading {}: {e}", path.display()))
        }
    })?;
    let meta = f.metadata().map_err(|e| Error::io(format!("stat {}: {e}", path.display())))?;
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    f.read_to_end(&mut bytes).map_err(|e| Error::io(format!("reading {}: {e}", path.display())))?;
    Ok((bytes, file_stamp(&meta)))
}

fn matching_builtin_env(action_cfg: &WorldActionConfig) -> Option<&'static str> {
    ENV_NAMES.iter().copied().find(|&name| {
        create_env(name, EnvConfig::default())
            .ok()
            .and_then(|env| WorldActionConfig::from_action_space(&env.action_space()).ok())
            .is_some_and(|cfg| &cfg == action_cfg)
    })
}
