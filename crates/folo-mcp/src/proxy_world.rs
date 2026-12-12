//! `WorldStore` implementation for [`HttpStore`], forwarding `/api/world/*` over [`folo_client::Client`].

use folo_api::{
    CreateWorldSession, RegisterWorldDataset, SyntheticWorldDataset, WorldDataset, WorldDatasetList,
    WorldEnvInfo, WorldEnvList, WorldEpisodeDetail, WorldEpisodePage, WorldEvalReport, WorldEvalRequest,
    WorldExportResult, WorldExportSpec, WorldModel, WorldModelList, WorldResetRequest, WorldRolloutRequest,
    WorldRolloutResponse, WorldRun, WorldRunList, WorldRunMetrics, WorldRunSamples, WorldSession,
    WorldStepRequest, WorldStepResponse, WorldTrainConfig,
};
use folo_server::store::{ImageData, Weights};
use folo_server::world::{RegisterWorldModel, WorldEpisodeQuery, WorldRunSseSubscription, WorldStore};

use crate::errors::{Error, not_implemented};
use crate::proxy::{HttpStore, header_str, push_opt, seg, seg2, store_error, wire};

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
    forward_store! {
        get_field list_envs() -> Vec<WorldEnvInfo> => WorldEnvList("/world/envs").envs;
        get_field list_datasets() -> Vec<WorldDataset> => WorldDatasetList("/world/datasets").datasets;
        post register_dataset(RegisterWorldDataset) -> WorldDataset => "/world/datasets";
        post create_synthetic_dataset(SyntheticWorldDataset) -> WorldDataset => "/world/datasets/synthetic";
        get_seg get_dataset("world_dataset", "/world/datasets", "") -> WorldDataset;
        delete_seg delete_dataset("world_dataset", "/world/datasets", "");
        get_field list_runs() -> Vec<WorldRun> => WorldRunList("/world/runs").runs;
        post create_run(WorldTrainConfig) -> WorldRun => "/world/runs";
        get_seg get_run("world_run", "/world/runs", "") -> WorldRun;
        post_empty_seg stop_run("world_run", "/world/runs", "/stop") -> WorldRun;
        delete_seg delete_run("world_run", "/world/runs", "");
        get_seg run_metrics("world_run", "/world/runs", "/metrics") -> WorldRunMetrics;
        get_field list_models() -> Vec<WorldModel> => WorldModelList("/world/models").models;
        post register_model(RegisterWorldModel) -> WorldModel => "/world/models";
        get_seg get_model("world_model", "/world/models", "") -> WorldModel;
        post_seg eval_model("world_model", "/world/models", "/eval", WorldEvalRequest) -> WorldEvalReport;
        post_seg export_model("world_model", "/world/models", "/export", WorldExportSpec) -> WorldExportResult;
        delete_seg delete_model("world_model", "/world/models", "");
        post create_session(CreateWorldSession) -> WorldSession => "/world/sessions";
        get_seg get_session("world_session", "/world/sessions", "") -> WorldSession;
        post_seg step_session("world_session", "/world/sessions", "/step", WorldStepRequest) -> WorldStepResponse;
        post_seg reset_session("world_session", "/world/sessions", "/reset", WorldResetRequest) -> WorldSession;
        post_seg rollout_session("world_session", "/world/sessions", "/rollout", WorldRolloutRequest) -> WorldRolloutResponse;
        delete_seg delete_session("world_session", "/world/sessions", "");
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

    fn get_episode(&self, id: &str, ep: &str) -> Result<WorldEpisodeDetail, Error> {
        self.get(&seg2("world_dataset", "/world/datasets", id, "/episodes", "world_episode", ep, "")?)
    }

    fn episode_frame(&self, id: &str, ep: &str, frame: u32) -> Result<ImageData, Error> {
        self.get_world_image(&seg2(
            "world_dataset",
            "/world/datasets",
            id,
            "/episodes",
            "world_episode",
            ep,
            &format!("/frames/{frame}"),
        )?)
    }

    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples, Error> {
        let q = epoch.map_or(String::new(), |ep| format!("?epoch={ep}"));
        self.get(&seg("world_run", "/world/runs", id, &format!("/samples{q}"))?)
    }

    fn run_sample_png(&self, id: &str, sample_id: &str) -> Result<ImageData, Error> {
        self.get_world_image(&seg2(
            "world_run",
            "/world/runs",
            id,
            "/samples",
            "world_run",
            sample_id,
            ".png",
        )?)
    }

    fn subscribe_run_sse(&self, _id: &str) -> Result<WorldRunSseSubscription, Error> {
        Err(not_implemented(
            "world run event streams through the MCP proxy",
            "poll `world_runs` or read `folo://world/runs/{id}` instead",
        ))
    }

    fn model_weights(&self, id: &str) -> Result<Weights, Error> {
        self.get_model(id)?;
        Err(not_implemented(
            "downloading world model weights through the MCP proxy",
            "download weights directly from GET /api/world/models/{id}/weights",
        ))
    }

    fn session_frame(&self, id: &str, key: &str) -> Result<ImageData, Error> {
        self.get_world_image(&seg2("world_session", "/world/sessions", id, "/frames", "image", key, "")?)
    }
}
