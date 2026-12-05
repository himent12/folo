//! Mock world model catalog methods (`list`, `register`, `get`, `eval`, `export`, `weights`, `delete`).

use std::io::Read as _;
use std::path::Path;
use std::time::{Duration, SystemTime};

use axum::http::StatusCode;
use folo_api::{
    ModelPrecision, Split, WorldActionSpace, WorldArch, WorldEvalReport, WorldEvalRequest, WorldExportFormat,
    WorldExportResult, WorldExportSpec, WorldModel, WorldOdeSolver,
};
use folo_core::rng::Rng as CoreRng;
use folo_nn::io::Namespace;
use folo_nn::io::safetensors::Container;
use folo_world::{
    FlowWorldModel, OdeSolver, WORLD_VAE_TASK, WorldActionConfig, WorldModelConfig, WorldScale, WorldVae,
    WorldVaeConfig, WorldVaeMeta, WorldWeightsMeta, load_world_vae_from_bytes, write_world_vae_to_bytes,
    write_world_weights_to_bytes,
};

use crate::error::{Error, Result};
use crate::index::requested_path;
use crate::store::{Weights, WeightsBody, WeightsFormat, check_run_name, weights_file_name};
use crate::util::{fnv1a, rfc3339, slug, unique_id, unix_now};
use crate::world::models::{check_guard, fallback_action_space, open_regular_file};
use crate::world::runs::world_run_model_id;
use crate::world::{
    RegisterWorldModel, action_space_to_api, action_space_to_data, err_invalid_config, err_invalid_dataset,
    err_run_active, parse_solver, scale_to_arch, validate_latent_size, world_error,
};

use super::runs::{MockEvalCurve, mock_eval_report};
use super::{MockModelEntry, MockWorlds};

impl MockWorlds {
    pub(super) fn list_models_impl(&self) -> Result<Vec<WorldModel>> {
        let mut out: Vec<WorldModel> =
            self.models.read().unwrap_or_else(|p| p.into_inner()).iter().map(|m| m.model.clone()).collect();
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| a.id.cmp(&b.id)));
        Ok(out)
    }

    pub(super) fn register_model_impl(&self, req: RegisterWorldModel) -> Result<WorldModel> {
        let path_str = requested_path(&req.path)?;
        let src = Path::new(&path_str);
        check_guard(src)?;
        let name = match req.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => {
                check_run_name(n)?;
                n.to_string()
            }
            None => src
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("world-model")
                .to_string(),
        };
        let req_vae_id = match req.vae_id.as_deref() {
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(err_invalid_config("vae_id: must not be empty when specified"));
                }
                Some(trimmed.to_string())
            }
            None => None,
        };
        let mut src_file = open_regular_file(src)?;
        let mut bytes = Vec::new();
        src_file.read_to_end(&mut bytes).map_err(|e| Error::io(format!("reading {}: {e}", src.display())))?;
        let byte_len = bytes.len() as u64;
        let header = Container::parse(&bytes).map_err(|e| {
            Error::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_weights",
                format!("not a readable .folo weights file: {e}"),
            )
        })?;
        let map = header.metadata.as_ref();
        let task = map.and_then(|m| m.get("folo.task")).map(String::as_str);
        let params: u64 = header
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
        let (is_vae, vae_config, world_meta) = match task {
            Some(WORLD_VAE_TASK) => {
                if req_vae_id.is_some() {
                    return Err(err_invalid_config(
                        "vae_id is only valid when registering a latent `world` model",
                    ));
                }
                let (_, vae_meta) = load_world_vae_from_bytes(bytes).map_err(|e| {
                    Error::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_weights",
                        format!("invalid world-vae weights: {e}"),
                    )
                })?;
                (true, Some(vae_meta.vae), None)
            }
            Some("world") => {
                let cfg_str = map.and_then(|m| m.get("folo.config")).ok_or_else(|| {
                    Error::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_weights",
                        "world weights file is missing folo.config",
                    )
                })?;
                let meta: WorldWeightsMeta = serde_json::from_str(cfg_str).map_err(|e| {
                    Error::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_weights",
                        format!("invalid world weights: {e}"),
                    )
                })?;
                meta.validate().map_err(|e| {
                    Error::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_weights",
                        format!("invalid world weights: {e}"),
                    )
                })?;
                if params == 0 {
                    return Err(Error::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_weights",
                        "world weights file contains no model tensors",
                    ));
                }
                if let Some(ref vid) = req_vae_id {
                    if !meta.model.latent_space {
                        return Err(err_invalid_config(
                            "vae_id is only valid when registering a latent-space world model",
                        ));
                    }
                    let vae = self.find_model(vid)?;
                    if !vae.is_vae {
                        return Err(err_invalid_config(format!(
                            "vae_id '{vid}' refers to a world flow model, not a `{WORLD_VAE_TASK}` spatial VAE"
                        )));
                    }
                    if let Some(ref vcfg) = vae.vae_config {
                        if meta.model.latent_channels != vcfg.latent_channels {
                            return Err(err_invalid_config(format!(
                                "latent world model latent_channels ({}) does not match VAE '{vid}' latent_channels ({})",
                                meta.model.latent_channels, vcfg.latent_channels
                            )));
                        }
                        validate_latent_size(meta.model.image_size, vcfg)?;
                    }
                }
                (false, None, Some(meta))
            }
            other => {
                return Err(Error::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "invalid_weights",
                    format!(
                        "expected a `world` or `{WORLD_VAE_TASK}` .folo file, got folo.task = {}",
                        other.unwrap_or("<missing>")
                    ),
                ));
            }
        };
        let mut list = self.models.write().unwrap_or_else(|p| p.into_inner());
        let id = unique_id("wm", fnv1a(path_str.as_bytes()) ^ unix_now().to_bits(), |c| {
            list.iter().any(|m| m.model.id == c)
        });
        let model = if let Some(meta) = world_meta {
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
                predict_reward: meta.model.predict_reward_done,
                predict_done: meta.model.predict_reward_done,
                params,
                bytes: byte_len,
                created: rfc3339(unix_now()),
                run_id: None,
                dataset_id: None,
                eval: None,
                precision,
                path: Some(folo_api::json::path(src)),
                width: Some(meta.model.image_size[0]),
                height: Some(meta.model.image_size[1]),
                memory_channels: meta.model.memory_channels as u32,
                latent_space: meta.model.latent_space,
            }
        } else {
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
                bytes: byte_len,
                created: rfc3339(unix_now()),
                run_id: None,
                dataset_id: None,
                eval: None,
                precision,
                path: Some(folo_api::json::path(src)),
                width: None,
                height: None,
                memory_channels: 0,
                latent_space: true,
            }
        };
        list.push(MockModelEntry { model: model.clone(), env_name: "arena".into(), is_vae, vae_config });
        Ok(model)
    }

    pub(super) fn eval_model_impl(&self, id: &str, req: WorldEvalRequest) -> Result<WorldEvalReport> {
        let entry = self.find_model(id)?;
        if entry.is_vae {
            return Err(err_invalid_config(format!(
                "model '{id}' is a `{WORLD_VAE_TASK}` spatial VAE, not an interactive world model"
            )));
        }
        if let Some(s) = req.solver {
            parse_solver(s)?;
        }
        if let Some(n) = req.denoise_steps
            && !(1..=128).contains(&n)
        {
            return Err(err_invalid_config("denoise_steps must be in 1..=128"));
        }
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
        let ds_opt = if let Some(ref ds_id) = req.dataset_id {
            Some(self.find_dataset(ds_id)?)
        } else if let Some(ref ds_id) = entry.model.dataset_id {
            self.find_dataset(ds_id).ok()
        } else {
            None
        };
        if let Some(ref ds) = ds_opt {
            let target_split = req.split.unwrap_or(Split::Val);
            if ds.episode_count(Some(target_split)) == 0 {
                let err = err_invalid_dataset(format!(
                    "split '{}' has no episodes to evaluate",
                    match target_split {
                        Split::Train => "train",
                        Split::Val => "val",
                        Split::Test => "test",
                    }
                ));
                return Err(if target_split == Split::Val && ds.meta.splits.train > 0 {
                    err.hint("pass `\"split\": \"train\"` to evaluate on the training split")
                } else {
                    err
                });
            }
        }
        let horizon = req.rollout_horizon.unwrap_or(4) as usize;
        let report = mock_eval_report(MockEvalCurve {
            psnr_1: 27.8,
            ssim_1: 0.90,
            delta_psnr: 4.2,
            acs_acc: 0.92,
            acs_div: 0.078,
            has_reward: entry.model.predict_reward,
            has_done: entry.model.predict_done,
            horizon,
        });
        let mut models = self.models.write().unwrap_or_else(|p| p.into_inner());
        if let Some(m) = models.iter_mut().find(|m| m.model.id == id) {
            m.model.eval = Some(report.clone());
        }
        Ok(report)
    }

    pub(super) fn export_model_impl(&self, id: &str, spec: WorldExportSpec) -> Result<WorldExportResult> {
        if spec.format == WorldExportFormat::Onnx {
            return Err(Error::not_implemented("ONNX export for world models")
                .hint("export `folo-f16` or `folo-f32` instead"));
        }
        let entry = self.find_model(id)?;
        let (suffix, precision, factor) = match spec.format {
            WorldExportFormat::FoloF16 => ("f16", ModelPrecision::F16, 2u64),
            WorldExportFormat::FoloF32 => ("f32", ModelPrecision::F32, 4u64),
            WorldExportFormat::Onnx => unreachable!(),
        };
        let bytes = entry.model.params * factor + 18_432;
        let stem = slug(&entry.model.name, "world-model");
        let id_slug = slug(&entry.model.id, "model");
        let path = format!("mock://world/models/{stem}-{id_slug}-{suffix}.folo");
        let mut models = self.models.write().unwrap_or_else(|p| p.into_inner());
        let new_id = unique_id("wm", fnv1a(path.as_bytes()) ^ unix_now().to_bits(), |c| {
            models.iter().any(|m| m.model.id == c)
        });
        let mut exported = entry.model.clone();
        exported.id = new_id;
        exported.name = format!("{}-{suffix}", entry.model.name);
        exported.bytes = bytes;
        exported.precision = Some(precision);
        exported.run_id = None;
        exported.created = rfc3339(unix_now());
        models.push(MockModelEntry {
            model: exported,
            env_name: entry.env_name,
            is_vae: entry.is_vae,
            vae_config: entry.vae_config,
        });
        Ok(WorldExportResult { path, bytes, format: spec.format })
    }

    pub(super) fn model_weights_impl(&self, id: &str) -> Result<Weights> {
        let entry = self.find_model(id)?;
        let bytes = {
            let mut cache = self.weights_cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(b) = cache.get(id) {
                b.clone()
            } else if entry.is_vae {
                let vcfg = entry
                    .vae_config
                    .clone()
                    .unwrap_or_else(|| WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4));
                let vae = WorldVae::new(vcfg.clone(), &mut CoreRng::seed(0)).map_err(world_error)?;
                let vmeta = WorldVaeMeta::new(vcfg).map_err(world_error)?;
                let raw = write_world_vae_to_bytes(&vae, &vmeta, None).map_err(world_error)?;
                let b = axum::body::Bytes::from(raw);
                cache.insert(id.to_string(), b.clone());
                b
            } else {
                let action_space = action_space_to_data(&entry.model.action_space)?;
                let action_cfg = WorldActionConfig::from_action_space(&action_space).map_err(world_error)?;
                let cfg = WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, action_cfg)
                    .with_reward_done(entry.model.predict_reward || entry.model.predict_done);
                let model = FlowWorldModel::new(cfg.clone(), &mut CoreRng::seed(0)).map_err(world_error)?;
                let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 2, Some(action_space))
                    .map_err(world_error)?;
                let raw = write_world_weights_to_bytes(&model, &meta, None).map_err(world_error)?;
                let b = axum::body::Bytes::from(raw);
                cache.insert(id.to_string(), b.clone());
                b
            }
        };
        let len = bytes.len() as u64;
        let etag = format!("\"{:016x}-{len:x}\"", fnv1a(&bytes));
        Ok(Weights {
            body: WeightsBody::Bytes(bytes),
            len,
            modified: SystemTime::UNIX_EPOCH + Duration::from_secs(1_762_416_000),
            etag,
            file_name: weights_file_name(&entry.model.name, WeightsFormat::Stored),
        })
    }

    pub(super) fn delete_model_impl(&self, id: &str) -> Result<()> {
        for r in self.runs.read().unwrap_or_else(|p| p.into_inner()).iter() {
            let st = r.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.run.status.is_active()
                && (world_run_model_id(&st.run.id, false) == id
                    || world_run_model_id(&st.run.id, true) == id
                    || st.run.model_id.as_deref() == Some(id)
                    || st.run.config.vae_id.as_deref() == Some(id))
            {
                return Err(err_run_active(&st.run.id));
            }
        }
        let entry = self.find_model(id)?;
        if let Some(ref run_id) = entry.model.run_id
            && let Ok(r) = self.find_run(run_id)
        {
            let mut st = r.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.run.status.is_active() {
                return Err(err_run_active(run_id));
            }
            if st.run.model_id.as_deref() == Some(id) {
                st.run.model_id = None;
            }
        }
        self.models.write().unwrap_or_else(|p| p.into_inner()).retain(|m| m.model.id != id);
        self.weights_cache.lock().unwrap_or_else(|p| p.into_inner()).remove(id);
        Ok(())
    }
}
