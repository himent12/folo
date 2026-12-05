//! `WorldStore` implementation for [`HttpStore`], forwarding `/api/world/*` over [`folo_client::Client`].

use std::fmt::Write as _;

use folo_api::{
    CreateWorldSession, RegisterWorldDataset, SyntheticWorldDataset, WorldDataset, WorldDatasetList,
    WorldEnvInfo, WorldEnvList, WorldEpisodeDetail, WorldEpisodePage, WorldEvalReport, WorldEvalRequest,
    WorldExportResult, WorldExportSpec, WorldModel, WorldModelList, WorldResetRequest, WorldRolloutRequest,
    WorldRolloutResponse, WorldRun, WorldRunList, WorldRunMetrics, WorldRunSamples, WorldSession,
    WorldStepRequest, WorldStepResponse, WorldTrainConfig,
};
use folo_client::encode;
use folo_server::store::{ImageData, Weights};
use folo_server::world::{RegisterWorldModel, WorldEpisodeQuery, WorldRunSseSubscription, WorldStore};

use crate::errors::{Error, not_implemented};
use crate::proxy::{HttpStore, check_segment, header_str, push_opt, seg, store_error, wire};

/// Maximum byte size of a world image/frame read through the MCP proxy or served as a `folo://world/*` blob.
pub(crate) const MAX_WORLD_FRAME_RESOURCE_BYTES: usize = 4 * 1024 * 1024;

impl HttpStore {
    fn get_world_image(&self, path: &str) -> Result<ImageData, Error> {
        let (headers, bytes) = self
            .client()
            .get_bytes_limited(path, MAX_WORLD_FRAME_RESOURCE_BYTES as u64)
            .map_err(store_error)?;
        Ok(ImageData {
            content_type: wire::static_content_type(
                header_str(&headers, http::header::CONTENT_TYPE).unwrap_or("image/png"),
            ),
            bytes,
            immutable: true,
        })
    }
}

impl WorldStore for HttpStore {
    fn list_envs(&self) -> Result<Vec<WorldEnvInfo>, Error> {
        Ok(self.get::<WorldEnvList>("/world/envs")?.envs)
    }

    fn list_datasets(&self) -> Result<Vec<WorldDataset>, Error> {
        Ok(self.get::<WorldDatasetList>("/world/datasets")?.datasets)
    }

    fn register_dataset(&self, req: RegisterWorldDataset) -> Result<WorldDataset, Error> {
        self.post("/world/datasets", &req)
    }

    fn create_synthetic_dataset(&self, req: SyntheticWorldDataset) -> Result<WorldDataset, Error> {
        self.post("/world/datasets/synthetic", &req)
    }

    fn get_dataset(&self, id: &str) -> Result<WorldDataset, Error> {
        self.get(&seg("world_dataset", "/world/datasets", id, "")?)
    }

    fn delete_dataset(&self, id: &str) -> Result<(), Error> {
        self.delete_req(&seg("world_dataset", "/world/datasets", id, "")?)
    }

    fn list_episodes(&self, id: &str, q: &WorldEpisodeQuery) -> Result<WorldEpisodePage, Error> {
        let mut path = seg(
            "world_dataset",
            "/world/datasets",
            id,
            &format!("/episodes?offset={}&limit={}", q.offset, q.limit.min(1000)),
        )?;
        push_opt(&mut path, "split", q.split.map(folo_api::Split::as_str));
        self.get(&path)
    }

    fn get_episode(&self, id: &str, episode_id: &str) -> Result<WorldEpisodeDetail, Error> {
        check_segment("world_dataset", id)?;
        check_segment("world_episode", episode_id)?;
        self.get(&format!("/world/datasets/{}/episodes/{}", encode(id), encode(episode_id)))
    }

    fn episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> Result<ImageData, Error> {
        check_segment("world_dataset", id)?;
        check_segment("world_episode", episode_id)?;
        self.get_world_image(&format!(
            "/world/datasets/{}/episodes/{}/frames/{frame}",
            encode(id),
            encode(episode_id)
        ))
    }

    fn list_runs(&self) -> Result<Vec<WorldRun>, Error> {
        Ok(self.get::<WorldRunList>("/world/runs")?.runs)
    }

    fn create_run(&self, config: WorldTrainConfig) -> Result<WorldRun, Error> {
        self.post("/world/runs", &config)
    }

    fn get_run(&self, id: &str) -> Result<WorldRun, Error> {
        self.get(&seg("world_run", "/world/runs", id, "")?)
    }

    fn stop_run(&self, id: &str) -> Result<WorldRun, Error> {
        self.post_empty(&seg("world_run", "/world/runs", id, "/stop")?)
    }

    fn delete_run(&self, id: &str) -> Result<(), Error> {
        self.delete_req(&seg("world_run", "/world/runs", id, "")?)
    }

    fn run_metrics(&self, id: &str) -> Result<WorldRunMetrics, Error> {
        self.get(&seg("world_run", "/world/runs", id, "/metrics")?)
    }

    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples, Error> {
        let mut path = seg("world_run", "/world/runs", id, "/samples")?;
        if let Some(ep) = epoch {
            let _ = write!(path, "?epoch={ep}");
        }
        self.get(&path)
    }

    fn run_sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData, Error> {
        check_segment("world_run", id)?;
        check_segment("world_run", sample_id)?;
        self.get_world_image(&format!("/world/runs/{}/samples/{}.png", encode(id), encode(sample_id)))
    }

    fn subscribe_run_sse(&self, _id: &str) -> Result<WorldRunSseSubscription, Error> {
        Err(not_implemented(
            "world run event streams through the MCP proxy",
            "poll `world_runs` or read `folo://world/runs/{id}` instead",
        ))
    }

    fn list_models(&self) -> Result<Vec<WorldModel>, Error> {
        Ok(self.get::<WorldModelList>("/world/models")?.models)
    }

    fn register_model(&self, req: RegisterWorldModel) -> Result<WorldModel, Error> {
        self.post("/world/models", &req)
    }

    fn get_model(&self, id: &str) -> Result<WorldModel, Error> {
        self.get(&seg("world_model", "/world/models", id, "")?)
    }

    fn eval_model(&self, id: &str, req: WorldEvalRequest) -> Result<WorldEvalReport, Error> {
        self.post(&seg("world_model", "/world/models", id, "/eval")?, &req)
    }

    fn export_model(&self, id: &str, spec: WorldExportSpec) -> Result<WorldExportResult, Error> {
        self.post(&seg("world_model", "/world/models", id, "/export")?, &spec)
    }

    fn model_weights(&self, id: &str) -> Result<Weights, Error> {
        self.get_model(id)?;
        Err(not_implemented(
            "downloading world model weights through the MCP proxy",
            "download weights directly from GET /api/world/models/{id}/weights",
        ))
    }

    fn delete_model(&self, id: &str) -> Result<(), Error> {
        self.delete_req(&seg("world_model", "/world/models", id, "")?)
    }

    fn create_session(&self, req: CreateWorldSession) -> Result<WorldSession, Error> {
        self.post("/world/sessions", &req)
    }

    fn get_session(&self, id: &str) -> Result<WorldSession, Error> {
        self.get(&seg("world_session", "/world/sessions", id, "")?)
    }

    fn step_session(&self, id: &str, req: WorldStepRequest) -> Result<WorldStepResponse, Error> {
        self.post(&seg("world_session", "/world/sessions", id, "/step")?, &req)
    }

    fn reset_session(&self, id: &str, req: WorldResetRequest) -> Result<WorldSession, Error> {
        self.post(&seg("world_session", "/world/sessions", id, "/reset")?, &req)
    }

    fn rollout_session(&self, id: &str, req: WorldRolloutRequest) -> Result<WorldRolloutResponse, Error> {
        self.post(&seg("world_session", "/world/sessions", id, "/rollout")?, &req)
    }

    fn session_frame(&self, id: &str, key: &str) -> Result<ImageData, Error> {
        check_segment("world_session", id)?;
        check_segment("image", key)?;
        self.get_world_image(&format!("/world/sessions/{}/frames/{}", encode(id), encode(key)))
    }

    fn delete_session(&self, id: &str) -> Result<(), Error> {
        self.delete_req(&seg("world_session", "/world/sessions", id, "")?)
    }
}
