//! Trained world models (`/api/world/models`): discovery across completed runs and
//! `<data_dir>/world/models/`, evaluation with cached reports, F16/F32 export, raw `.folo` weight
//! streaming downloads, and deletion.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::http::StatusCode;
use folo_api::{
    ModelPrecision, WorldActionSpace, WorldEvalReport, WorldEvalRequest, WorldExportFormat,
    WorldExportResult, WorldExportSpec, WorldModel,
};
use folo_data::world::{ENV_NAMES, EnvConfig, WorldDataset as DataWorldDataset, create_env};
use folo_nn::Module;
use folo_nn::io::Namespace;
use folo_nn::io::safetensors::Container;
use folo_world::{
    RolloutEngine, SampleConfig, WorldActionConfig, WorldEvalConfig, WorldEvaluator, WorldWeightsMeta,
    export_world_f16, load_world_weights_from_bytes, save_world_weights,
};

use crate::engine;
use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::store::{Weights, WeightsFormat, weights_file_name};
use crate::util::{fnv1a, rfc3339, short_id, slug};

use super::datasets::WorldDatasets;
use super::runs::{WorldRuns, world_run_model_id};
use super::{
    action_space_to_api, err_invalid_config, err_invalid_dataset, err_model_not_found, err_run_active,
    parse_solver, scale_to_arch, to_data_split, world_error,
};

/// Resolved world model descriptor with its backing `.folo` file on disk.
#[derive(Clone, Debug)]
pub(crate) struct WorldModelRef {
    pub(crate) model: WorldModel,
    pub(crate) path: PathBuf,
    pub(crate) meta: WorldWeightsMeta,
}

/// Manages world model discovery, evaluation caching, export, weights streaming, and deletion.
pub struct WorldModels {
    models_dir: PathBuf,
    eval_dir: PathBuf,
    datasets: Arc<WorldDatasets>,
    runs: Arc<WorldRuns>,
}

impl WorldModels {
    /// Creates a model index rooted at `<data_dir>/world/models`.
    pub fn open(models_dir: PathBuf, datasets: Arc<WorldDatasets>, runs: Arc<WorldRuns>) -> Self {
        let eval_dir = models_dir.join(".eval");
        Self { models_dir, eval_dir, datasets, runs }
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

    pub(crate) fn resolve(&self, id: &str) -> Result<WorldModelRef> {
        self.all_refs().into_iter().find(|r| r.model.id == id).ok_or_else(|| err_model_not_found(id))
    }

    /// Evaluates model `id` on a dataset split (or matching built-in environment) and caches the report.
    pub fn eval(&self, id: &str, req: WorldEvalRequest, device_str: &str) -> Result<WorldEvalReport> {
        let mref = self.resolve(id)?;
        let solver = match req.solver {
            Some(s) => parse_solver(s)?,
            None => mref.meta.default_solver,
        };
        let denoise_steps = match req.denoise_steps {
            Some(n) if (1..=128).contains(&n) => n as usize,
            Some(_) => return Err(err_invalid_config("denoise_steps must be in 1..=128")),
            None => mref.meta.default_denoise_steps,
        };
        if let Some(h) = req.rollout_horizon
            && !(1..=64).contains(&h)
        {
            return Err(err_invalid_config("rollout_horizon must be in 1..=64"));
        }
        if let Some(ep) = req.episodes
            && !(1..=1000).contains(&ep)
        {
            return Err(err_invalid_config("episodes must be in 1..=1000"));
        }

        let bytes = std::fs::read(&mref.path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                err_model_not_found(id)
            } else {
                Error::io(format!("reading {}: {e}", mref.path.display()))
            }
        })?;
        let (mut model, _meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
        let device = engine::resolve(device_str)?;
        if !device.is_cpu() {
            model.to_device(device).map_err(engine::nn_error)?;
        }
        let sample_cfg = SampleConfig::new(solver, denoise_steps);
        let mut engine = RolloutEngine::new(model, sample_cfg, req.seed).map_err(world_error)?;

        let ds_pair = if let Some(ref ds_id) = req.dataset_id {
            Some(self.datasets.open_dataset(ds_id)?)
        } else if let Some(ref ds_id) = mref.model.dataset_id {
            self.datasets.open_dataset(ds_id).ok()
        } else {
            self.datasets.find_matching_action_space(&mref.meta.model.action)?
        };

        let ctx_len = mref.meta.model.context_len;
        let result = if let Some((_, loaded)) = ds_pair {
            let split_ds = match req.split {
                Some(s) => {
                    let sp = loaded.split(to_data_split(s));
                    if sp.is_empty() {
                        return Err(err_invalid_dataset("requested split has no episodes"));
                    }
                    sp
                }
                None => {
                    if !loaded.val.is_empty() {
                        &loaded.val
                    } else if !loaded.train.is_empty() {
                        &loaded.train
                    } else {
                        return Err(err_invalid_dataset("dataset has no episodes to evaluate"));
                    }
                }
            };
            let max_ep_len = (0..split_ds.len()).map(|i| split_ds.episode_len(i)).max().unwrap_or(0);
            let horizon = match req.rollout_horizon {
                Some(h) => h as usize,
                None => max_ep_len.saturating_sub(ctx_len).clamp(1, 8),
            };
            let max_episodes = req.episodes.map(|e| e as usize).unwrap_or(split_ds.len().min(8));
            let eval_cfg = WorldEvalConfig {
                sample: sample_cfg,
                horizon,
                max_episodes: max_episodes.max(1),
                counterfactual_pairs: max_episodes.clamp(1, 4),
                counterfactual_horizon: horizon.min(4),
                entity_color_tol: 36,
                seed: req.seed,
            };
            WorldEvaluator::evaluate_dataset(&mut engine, split_ds, &eval_cfg).map_err(world_error)?
        } else if let Some(env_name) = matching_builtin_env(&mref.meta.model.action) {
            let horizon = req.rollout_horizon.unwrap_or(4) as usize;
            let max_episodes = req.episodes.unwrap_or(2) as usize;
            let eval_cfg = WorldEvalConfig {
                sample: sample_cfg,
                horizon,
                max_episodes,
                counterfactual_pairs: max_episodes.min(4),
                counterfactual_horizon: horizon.min(4),
                entity_color_tol: 36,
                seed: req.seed,
            };
            let env_cfg = EnvConfig {
                resolution: mref.meta.model.image_size,
                max_steps: (ctx_len + horizon + 4) as u32,
                ..EnvConfig::default()
            };
            WorldEvaluator::evaluate_env(&mut engine, env_name, env_cfg, &eval_cfg).map_err(world_error)?
        } else {
            return Err(Error::new(
                StatusCode::NOT_FOUND,
                "no_matching_dataset",
                format!("no registered world dataset matches model '{id}' action space"),
            )
            .hint("pass `dataset_id` in the eval request body or register a compatible dataset"));
        };

        if !device.is_cpu() {
            engine::release_gpu_memory(device);
        }
        self.write_cached_eval(id, &result.report);
        Ok(result.report)
    }

    /// Exports model `id` as `folo-f16` or `folo-f32` into `<data_dir>/world/models/` (`onnx` is `501`).
    pub fn export(&self, id: &str, spec: WorldExportSpec) -> Result<WorldExportResult> {
        if spec.format == WorldExportFormat::Onnx {
            return Err(Error::not_implemented("ONNX export for world models")
                .hint("export `folo-f16` or `folo-f32` instead"));
        }
        let mref = self.resolve(id)?;
        let bytes = std::fs::read(&mref.path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                err_model_not_found(id)
            } else {
                Error::io(format!("reading {}: {e}", mref.path.display()))
            }
        })?;
        let (model, meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
        std::fs::create_dir_all(&self.models_dir)
            .map_err(|e| Error::io(format!("creating {}: {e}", self.models_dir.display())))?;
        let suffix = match spec.format {
            WorldExportFormat::FoloF16 => "f16",
            WorldExportFormat::FoloF32 => "f32",
            WorldExportFormat::Onnx => unreachable!(),
        };
        let stem = slug(&mref.model.name, "world-model");
        let out_path = self.models_dir.join(format!("{stem}-{suffix}.folo"));
        match spec.format {
            WorldExportFormat::FoloF16 => {
                export_world_f16(&out_path, &model, &meta, None).map_err(world_error)?;
            }
            WorldExportFormat::FoloF32 => {
                save_world_weights(&out_path, &model, &meta, None).map_err(world_error)?;
            }
            WorldExportFormat::Onnx => unreachable!(),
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
    pub fn delete(&self, id: &str) -> Result<()> {
        let mref = self.resolve(id)?;
        if let Some(ref run_id) = mref.model.run_id
            && let Ok(entry) = self.runs.get_entry(run_id)
        {
            if entry.run().status.is_active() {
                return Err(err_run_active(run_id));
            }
            entry.clear_model_id_if(id);
        }
        if mref.path.is_file() {
            std::fs::remove_file(&mref.path)
                .map_err(|e| Error::io(format!("removing {}: {e}", mref.path.display())))?;
        }
        let _ = std::fs::remove_file(self.eval_dir.join(format!("{id}.json")));
        Ok(())
    }

    fn all_refs(&self) -> Vec<WorldModelRef> {
        let mut out = Vec::new();
        let mut used_ids = HashSet::new();

        // 1. Run-produced models (best.folo, or last.folo when best.folo is absent).
        for entry in self.runs.entries() {
            let run = entry.run();
            if run.status.is_active() {
                continue;
            }
            let wdir = entry.dir().join("weights");
            let best = wdir.join("best.folo");
            let last = wdir.join("last.folo");
            let chosen = if best.is_file() {
                Some((best, world_run_model_id(&run.id, false), run.name.clone()))
            } else if last.is_file() {
                Some((last, world_run_model_id(&run.id, true), format!("{} (last)", run.name)))
            } else {
                None
            };
            if let Some((path, id, name)) = chosen
                && let Some(r) = self.inspect_file(
                    &path,
                    id.clone(),
                    name,
                    Some(run.id.clone()),
                    Some(run.config.dataset_id.clone()),
                    run.config.predict_reward,
                    run.config.predict_done,
                )
            {
                used_ids.insert(id);
                out.push(r);
            }
        }

        // 2. Standalone `.folo` files under `<data_dir>/world/models/`.
        if let Ok(rd) = std::fs::read_dir(&self.models_dir) {
            let mut paths: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("folo"))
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
                if let Some(r) =
                    self.inspect_file(&path, id.clone(), stem.to_string(), None, None, false, false)
                {
                    used_ids.insert(id);
                    out.push(r);
                }
            }
        }
        out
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
    ) -> Option<WorldModelRef> {
        let header = Container::read_header(path).ok()?;
        let map = header.metadata.as_ref()?;
        if map.get("folo.task").map(String::as_str) != Some("world") {
            return None;
        }
        let cfg_str = map.get("folo.config")?;
        let meta: WorldWeightsMeta = serde_json::from_str(cfg_str).ok()?;
        meta.validate().ok()?;

        let params: u64 = header
            .tensors
            .iter()
            .filter(|t| Namespace::of(&t.name) == Namespace::Model)
            .map(|t| t.shape.iter().product::<usize>() as u64)
            .sum();
        let precision = match map.get("folo.dtype").map(String::as_str) {
            Some("F16") => Some(ModelPrecision::F16),
            Some("F32") => Some(ModelPrecision::F32),
            _ => Some(ModelPrecision::F32),
        };
        let fs = std::fs::metadata(path).ok()?;
        let mtime = fs
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0.0, |d| d.as_secs_f64());

        let action_space = match &meta.action_space {
            Some(sp) => action_space_to_api(sp),
            None => fallback_action_space(&meta.model.action),
        };
        let predict_reward = meta.model.predict_reward_done && (run_id.is_none() || run_predict_reward);
        let predict_done = meta.model.predict_reward_done && (run_id.is_none() || run_predict_done);
        let eval = self.read_cached_eval(&id);

        let model = WorldModel {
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
            bytes: fs.len(),
            created: rfc3339(mtime),
            run_id,
            dataset_id,
            eval,
            precision,
            path: Some(folo_api::json::path(path)),
        };
        Some(WorldModelRef { model, path: path.to_path_buf(), meta })
    }

    fn read_cached_eval(&self, id: &str) -> Option<WorldEvalReport> {
        let bytes = std::fs::read(self.eval_dir.join(format!("{id}.json"))).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    fn write_cached_eval(&self, id: &str, report: &WorldEvalReport) {
        if let Ok(bytes) = serde_json::to_vec_pretty(report) {
            let _ = write_atomic(&self.eval_dir.join(format!("{id}.json")), &bytes);
        }
    }
}

fn fallback_action_space(cfg: &WorldActionConfig) -> WorldActionSpace {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            WorldActionSpace::Discrete { names: (0..num_actions).map(|i| format!("action_{i}")).collect() }
        }
        WorldActionConfig::Continuous { dim } => WorldActionSpace::Continuous {
            dim: dim as u32,
            names: (0..dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
    }
}

fn matching_builtin_env(action_cfg: &WorldActionConfig) -> Option<&'static str> {
    for &name in &ENV_NAMES {
        if let Ok(env) = create_env(name, EnvConfig::default())
            && let Ok(cfg) = WorldActionConfig::from_action_space(&env.action_space())
            && &cfg == action_cfg
        {
            return Some(name);
        }
    }
    None
}
