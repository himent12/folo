//! World-model remote orchestration helpers on [`Client`]: world-dataset tar uploads, remote world
//! runs, SSE event streaming, filmstrip sample fetches, and weight downloads.

use std::io::Write;
use std::ops::ControlFlow;
use std::path::Path;
use std::time::Duration;

use folo_api::{
    CreateUpload, DatasetFormat, UploadKind, WorldDataset, WorldEvent, WorldRun, WorldRunList,
    WorldRunMetrics, WorldRunSamples, WorldTrainConfig,
};

use crate::sse::SseEnd;
use crate::transfer::{self, Control, Downloaded, TransferError};
use crate::{Client, Result, encode};

impl Client {
    /// Streams a tar archive of a world dataset into `/api/uploads` (`kind: world_dataset`) and returns
    /// the registered remote [`WorldDataset`].
    pub fn upload_world_dataset(
        &self,
        name: &str,
        fingerprint: Option<String>,
        bytes: Option<u64>,
        write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
        ctl: &mut Control<'_>,
    ) -> std::result::Result<WorldDataset, TransferError> {
        let req = CreateUpload {
            kind: UploadKind::WorldDataset,
            name: name.to_string(),
            format: DatasetFormat::Auto,
            fingerprint,
            bytes,
        };
        let uploaded = transfer::upload(self, &req, write, ctl)?;
        uploaded.world_dataset.ok_or_else(|| {
            TransferError::Failed(
                self.bad_gateway("POST /api/uploads complete for world_dataset returned no world_dataset"),
            )
        })
    }

    /// `POST /api/world/runs`: starts a world training run on the remote server.
    pub fn create_world_run(&self, cfg: &WorldTrainConfig) -> Result<WorldRun> {
        self.post("/world/runs", cfg)
    }

    /// `GET /api/world/runs`: lists world training runs on the remote server.
    pub fn list_world_runs(&self) -> Result<WorldRunList> {
        self.get("/world/runs")
    }

    /// `GET /api/world/runs/{id}`: fetches one world training run.
    pub fn get_world_run(&self, id: &str) -> Result<WorldRun> {
        self.get(&format!("/world/runs/{}", encode(id)))
    }

    /// `POST /api/world/runs/{id}/stop`: requests a stop on an active remote world run.
    pub fn stop_world_run(&self, id: &str) -> Result<WorldRun> {
        self.post_empty(&format!("/world/runs/{}/stop", encode(id)))
    }

    /// `GET /api/world/runs/{id}/metrics`: fetches step and epoch history of a remote world run.
    pub fn world_run_metrics(&self, id: &str) -> Result<WorldRunMetrics> {
        self.get(&format!("/world/runs/{}/metrics", encode(id)))
    }

    /// `GET /api/world/runs/{id}/samples`: fetches rollout filmstrip sample metadata for `epoch` (or latest).
    pub fn world_run_samples(&self, id: &str, epoch: Option<u32>) -> Result<WorldRunSamples> {
        let path = match epoch {
            Some(ep) => format!("/world/runs/{}/samples?epoch={ep}", encode(id)),
            None => format!("/world/runs/{}/samples", encode(id)),
        };
        self.get(&path)
    }

    /// `GET /api/world/runs/{id}/samples/{sample_id}.png`: downloads a rendered rollout filmstrip PNG.
    pub fn world_run_sample_png(&self, id: &str, sample_id: &str) -> Result<Vec<u8>> {
        let (_, bytes) =
            self.get_bytes(&format!("/world/runs/{}/samples/{}.png", encode(id), encode(sample_id)))?;
        Ok(bytes)
    }

    /// Subscribes to `GET /api/world/runs/{id}/events` and decodes each known [`WorldEvent`] (skipping
    /// unknown future event types) until `on_event` returns [`ControlFlow::Break`], EOF, or `window` elapses.
    pub fn stream_world_events(
        &self,
        id: &str,
        window: Option<Duration>,
        mut on_event: impl FnMut(WorldEvent) -> ControlFlow<()>,
    ) -> Result<SseEnd> {
        let path = format!("/world/runs/{}/events", encode(id));
        self.stream_sse(&path, window, |msg| match WorldEvent::from_sse(&msg.event, &msg.data) {
            Some(Ok(ev)) => on_event(ev),
            Some(Err(_)) | None => ControlFlow::Continue(()),
        })
    }

    /// Downloads `GET /api/world/models/{model_id}/weights` into `dest` using resumable `Range` transfers.
    pub fn download_world_model_weights(
        &self,
        model_id: &str,
        dest: &Path,
        ctl: &mut Control<'_>,
    ) -> std::result::Result<Downloaded, TransferError> {
        let path = format!("/world/models/{}/weights", encode(model_id));
        transfer::download(self, &path, dest, ctl)
    }
}
