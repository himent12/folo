//! HTTP client methods for `/api/world/*` (world environments, episode datasets, training runs,
//! models, and interactive rollout sessions).

use crate::api::*;

use super::{HttpBackend, IMAGE_LIMIT, seg};

impl HttpBackend {
    pub(super) fn world_envs_impl(&self) -> ApiResult<WorldEnvList> {
        self.get("/world/envs")
    }

    pub(super) fn world_datasets_impl(&self) -> ApiResult<WorldDatasetList> {
        self.get("/world/datasets")
    }

    #[allow(dead_code)]
    pub(super) fn world_dataset_impl(&self, id: &str) -> ApiResult<WorldDataset> {
        self.get(&format!("/world/datasets/{}", seg(id)))
    }

    pub(super) fn world_create_synthetic_dataset_impl(
        &self,
        req: &SyntheticWorldDataset,
    ) -> ApiResult<WorldDataset> {
        self.post_slow("/world/datasets/synthetic", req)
    }

    pub(super) fn world_delete_dataset_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/world/datasets/{}", seg(id)))
    }

    pub(super) fn world_episodes_impl(
        &self,
        id: &str,
        split: Option<Split>,
        offset: u64,
        limit: u64,
    ) -> ApiResult<WorldEpisodePage> {
        let mut path = format!("/world/datasets/{}/episodes?offset={offset}&limit={limit}", seg(id));
        if let Some(s) = split {
            path.push_str(&format!("&split={}", s.as_str()));
        }
        self.get(&path)
    }

    #[allow(dead_code)]
    pub(super) fn world_episode_impl(&self, id: &str, episode_id: &str) -> ApiResult<WorldEpisodeDetail> {
        self.get(&format!("/world/datasets/{}/episodes/{}", seg(id), seg(episode_id)))
    }

    #[allow(dead_code)]
    pub(super) fn world_episode_frame_impl(
        &self,
        id: &str,
        episode_id: &str,
        frame: u32,
    ) -> ApiResult<ImageData> {
        let path = format!("/world/datasets/{}/episodes/{}/frames/{frame}", seg(id), seg(episode_id));
        Ok(ImageData::Encoded(self.get_bytes(&path, IMAGE_LIMIT)?))
    }

    pub(super) fn world_runs_impl(&self) -> ApiResult<WorldRunList> {
        self.get("/world/runs")
    }

    #[allow(dead_code)]
    pub(super) fn world_run_impl(&self, id: &str) -> ApiResult<WorldRun> {
        self.get(&format!("/world/runs/{}", seg(id)))
    }

    pub(super) fn world_create_run_impl(&self, req: &WorldTrainConfig) -> ApiResult<WorldRun> {
        self.post("/world/runs", req)
    }

    pub(super) fn world_stop_run_impl(&self, id: &str) -> ApiResult<WorldRun> {
        self.post_empty(&format!("/world/runs/{}/stop", seg(id)))
    }

    pub(super) fn world_delete_run_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/world/runs/{}", seg(id)))
    }

    pub(super) fn world_run_metrics_impl(&self, id: &str) -> ApiResult<WorldRunMetrics> {
        self.get(&format!("/world/runs/{}/metrics", seg(id)))
    }

    pub(super) fn world_models_impl(&self) -> ApiResult<WorldModelList> {
        self.get("/world/models")
    }

    #[allow(dead_code)]
    pub(super) fn world_model_impl(&self, id: &str) -> ApiResult<WorldModel> {
        self.get(&format!("/world/models/{}", seg(id)))
    }

    pub(super) fn world_eval_model_impl(
        &self,
        id: &str,
        req: &WorldEvalRequest,
    ) -> ApiResult<WorldEvalReport> {
        self.post_slow(&format!("/world/models/{}/eval", seg(id)), req)
    }

    pub(super) fn world_export_model_impl(
        &self,
        id: &str,
        req: &WorldExportSpec,
    ) -> ApiResult<WorldExportResult> {
        self.post_slow(&format!("/world/models/{}/export", seg(id)), req)
    }

    pub(super) fn world_create_session_impl(&self, req: &CreateWorldSession) -> ApiResult<WorldSession> {
        self.post("/world/sessions", req)
    }

    pub(super) fn world_step_session_impl(
        &self,
        id: &str,
        req: &WorldStepRequest,
    ) -> ApiResult<WorldStepResponse> {
        self.post(&format!("/world/sessions/{}/step", seg(id)), req)
    }

    pub(super) fn world_reset_session_impl(
        &self,
        id: &str,
        req: &WorldResetRequest,
    ) -> ApiResult<WorldSession> {
        self.post(&format!("/world/sessions/{}/reset", seg(id)), req)
    }

    pub(super) fn world_rollout_session_impl(
        &self,
        id: &str,
        req: &WorldRolloutRequest,
    ) -> ApiResult<WorldRolloutResponse> {
        self.post_slow(&format!("/world/sessions/{}/rollout", seg(id)), req)
    }

    pub(super) fn world_session_frame_impl(&self, id: &str, key: &str) -> ApiResult<ImageData> {
        let path = format!("/world/sessions/{}/frames/{}", seg(id), seg(key));
        Ok(ImageData::Encoded(self.get_bytes(&path, IMAGE_LIMIT)?))
    }

    pub(super) fn world_delete_session_impl(&self, id: &str) -> ApiResult<()> {
        self.delete(&format!("/world/sessions/{}", seg(id)))
    }
}
