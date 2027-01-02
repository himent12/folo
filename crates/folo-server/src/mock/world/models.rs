//! Mock world model catalog methods (`list`, `register`, `get`, `eval`, `export`, `weights`, `delete`).

use std::io::Read as _;
use std::path::Path;
use std::time::{Duration, SystemTime};

use folo_api::{
    ModelPrecision, Split, WorldEvalReport, WorldEvalRequest, WorldExportFormat, WorldExportResult,
    WorldExportSpec, WorldModel,
};
use folo_core::rng::Rng as CoreRng;
use folo_nn::io::safetensors::Container;
use folo_world::{
    FlowWorldModel, OdeSolver, WORLD_VAE_TASK, WorldActionConfig, WorldModelConfig, WorldScale, WorldVae,
    WorldVaeConfig, WorldVaeMeta, WorldWeightsMeta, load_world_vae_from_bytes, write_world_vae_to_bytes,
    write_world_weights_to_bytes,
};

use crate::error::{Error, Result};
use crate::index::requested_path;
use crate::store::{Weights, WeightsBody, WeightsFormat, weights_file_name};
use crate::util::{fnv1a, lock_m, read_rw, rfc3339, slug, unique_id, unix_now, write_rw};
use crate::world::models::{
    ValidatedWorldWeights, build_flow_model, build_vae_model, check_guard, check_vae_compat,
    empty_split_eval_err, invalid_weights_err, open_regular_file, parse_vae_id_opt, resolve_display_name,
    run_owns_model_id, validate_eval_params, validate_registered_world_header,
};
use crate::world::{
    RegisterWorldModel, action_space_to_data, err_invalid_config, err_run_active, world_error,
};

use super::runs::{MockEvalCurve, mock_eval_report};
use super::{MockModelEntry, MockWorlds};

impl MockWorlds {
    pub(super) fn list_models_impl(&self) -> Result<Vec<WorldModel>> {
        let mut out: Vec<WorldModel> = read_rw(&self.models).iter().map(|m| m.model.clone()).collect();
        out.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| a.id.cmp(&b.id)));
        Ok(out)
    }

    pub(super) fn register_model_impl(&self, req: RegisterWorldModel) -> Result<WorldModel> {
        let path_str = requested_path(&req.path)?;
        let src = Path::new(&path_str);
        check_guard(src)?;
        let name = resolve_display_name(req.name.as_deref(), src, "world-model")?;
        let req_vae_id = parse_vae_id_opt(req.vae_id.as_deref())?;
        let mut bytes = Vec::new();
        open_regular_file(src)?
            .read_to_end(&mut bytes)
            .map_err(|e| Error::io(format!("reading {}: {e}", src.display())))?;
        let byte_len = bytes.len() as u64;
        let header = Container::parse(&bytes)
            .map_err(|e| invalid_weights_err(format!("not a readable .folo weights file: {e}")))?;
        let (validated, params, precision) = validate_registered_world_header(
            &header,
            req_vae_id.as_deref(),
            || {
                let (_, vae_meta) = load_world_vae_from_bytes(bytes)
                    .map_err(|e| invalid_weights_err(format!("invalid world-vae weights: {e}")))?;
                Ok(vae_meta.vae)
            },
            || {
                let cfg_str = header
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get("folo.config"))
                    .ok_or_else(|| invalid_weights_err("world weights file is missing folo.config"))?;
                let meta: WorldWeightsMeta = serde_json::from_str(cfg_str)
                    .map_err(|e| invalid_weights_err(format!("invalid world weights: {e}")))?;
                meta.validate().map_err(|e| invalid_weights_err(format!("invalid world weights: {e}")))?;
                Ok(meta)
            },
            |meta, vid| {
                if let Some(ref vcfg) = self.find_vae(vid)?.vae_config {
                    check_vae_compat(meta, vid, vcfg)?;
                }
                Ok(())
            },
        )?;
        let (is_vae, vae_config, world_meta) = match validated {
            ValidatedWorldWeights::Vae(cfg) => (true, Some(cfg), None),
            ValidatedWorldWeights::Flow(meta, _) => (false, None, Some(meta)),
        };
        let mut list = write_rw(&self.models);
        let id = unique_id("wm", fnv1a(path_str.as_bytes()) ^ unix_now().to_bits(), |c| {
            list.iter().any(|m| m.model.id == c)
        });
        let created = rfc3339(unix_now());
        let path_out = Some(folo_api::json::path(src));
        let model = match world_meta {
            Some(meta) => build_flow_model(
                &meta,
                id,
                name,
                meta.model.predict_reward_done,
                meta.model.predict_reward_done,
                params,
                byte_len,
                created,
                None,
                None,
                None,
                precision,
                path_out,
            ),
            None => build_vae_model(id, name, params, byte_len, created, precision, path_out),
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
        validate_eval_params(&req, OdeSolver::Euler, 4)?;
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
                return Err(empty_split_eval_err(target_split, ds.meta.splits.train > 0));
            }
        }
        let report = mock_eval_report(MockEvalCurve {
            psnr_1: 27.8,
            ssim_1: 0.90,
            delta_psnr: 4.2,
            acs_acc: 0.92,
            acs_div: 0.078,
            has_reward: entry.model.predict_reward,
            has_done: entry.model.predict_done,
            horizon: req.rollout_horizon.unwrap_or(4) as usize,
        });
        if let Some(m) = write_rw(&self.models).iter_mut().find(|m| m.model.id == id) {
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
        let path = format!(
            "mock://world/models/{}-{}-{suffix}.folo",
            slug(&entry.model.name, "world-model"),
            slug(&entry.model.id, "model")
        );
        let mut models = write_rw(&self.models);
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
        models.push(MockModelEntry { model: exported, ..entry });
        Ok(WorldExportResult { path, bytes, format: spec.format })
    }

    pub(super) fn model_weights_impl(&self, id: &str) -> Result<Weights> {
        let entry = self.find_model(id)?;
        let bytes = {
            let mut cache = lock_m(&self.weights_cache);
            if let Some(b) = cache.get(id) {
                b.clone()
            } else {
                let raw = if entry.is_vae {
                    let vcfg = entry
                        .vae_config
                        .clone()
                        .unwrap_or_else(|| WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4));
                    let vae = WorldVae::new(vcfg.clone(), &mut CoreRng::seed(0)).map_err(world_error)?;
                    write_world_vae_to_bytes(&vae, &WorldVaeMeta::new(vcfg).map_err(world_error)?, None)
                        .map_err(world_error)?
                } else {
                    let action_space = action_space_to_data(&entry.model.action_space)?;
                    let action_cfg =
                        WorldActionConfig::from_action_space(&action_space).map_err(world_error)?;
                    let cfg = WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, action_cfg)
                        .with_reward_done(entry.model.predict_reward || entry.model.predict_done);
                    let model =
                        FlowWorldModel::new(cfg.clone(), &mut CoreRng::seed(0)).map_err(world_error)?;
                    let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 2, Some(action_space))
                        .map_err(world_error)?;
                    write_world_weights_to_bytes(&model, &meta, None).map_err(world_error)?
                };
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
        for r in read_rw(&self.runs).iter() {
            if run_owns_model_id(&lock_m(&r.state).run, id) {
                return Err(err_run_active(&r.id));
            }
        }
        let entry = self.find_model(id)?;
        if let Some(ref run_id) = entry.model.run_id
            && let Ok(r) = self.find_run(run_id)
        {
            let mut st = lock_m(&r.state);
            if st.run.status.is_active() {
                return Err(err_run_active(run_id));
            }
            if st.run.model_id.as_deref() == Some(id) {
                st.run.model_id = None;
            }
        }
        write_rw(&self.models).retain(|m| m.model.id != id);
        lock_m(&self.weights_cache).remove(id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_models_breaks_equal_created_timestamps_by_id_ascending() {
        let worlds = MockWorlds::new();
        {
            let mut models = write_rw(&worlds.models);
            models.clear();
            for (id, created) in [
                ("wm_z", "2026-11-15T12:00:00Z"),
                ("wm_a", "2026-11-15T12:00:00Z"),
                ("wm_m", "2026-11-15T12:00:00Z"),
                ("wm_old", "2026-11-14T12:00:00Z"),
            ] {
                models.push(MockModelEntry {
                    model: build_vae_model(id.into(), id.into(), 1, 1, created.into(), None, None),
                    env_name: "arena".into(),
                    is_vae: true,
                    vae_config: None,
                });
            }
        }
        let ids: Vec<String> = worlds.list_models_impl().unwrap().into_iter().map(|m| m.id).collect();
        assert_eq!(ids, ["wm_a", "wm_m", "wm_z", "wm_old"]);
    }
}
