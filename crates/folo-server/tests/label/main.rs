//! Agent labeling end to end over HTTP (docs/API.md, Agent labeling), with scripted agents in place of the
//! Claude Code and Codex CLIs: jobs, uploads and folder imports, runs and failures, stopping, hand edits,
//! events, and the dataset a job becomes.

#[path = "../common/mod.rs"]
mod common;
mod jobs;
mod runs;
mod video_holdout_guards;
mod video_splits;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::Request;
use folo_server::RealStore;
use folo_server::api::*;
use serde_json::{Value, json};

pub(crate) use common::{Http, Scripted, Step, boxes_reply, paid, png_bytes as png, wait_async};

pub(crate) struct Fixture {
    pub(crate) app: Http,
    pub(crate) store: Arc<RealStore>,
    pub(crate) agent: Arc<Scripted>,
}

impl Fixture {
    pub(crate) async fn job_with_images(&self, n: u8) -> LabelJob {
        let body =
            json!({ "name": "street", "classes": ["car", "person"], "instructions": "Only parked cars." });
        let job: LabelJob = self.app.post("/api/label/jobs", body).await;
        if n == 0 {
            return job;
        }
        let files: Vec<(String, Vec<u8>)> =
            (0..n).map(|i| (format!("img{i}.png"), png(i, 200, 100))).collect();
        let added = self.upload_images(&job.id, &files).await;
        assert_eq!((added.added.len(), added.skipped.len()), (n as usize, 0));
        added.job
    }
    async fn upload_images(&self, id: &str, files: &[(impl AsRef<str>, Vec<u8>)]) -> LabelImagesAdded {
        self.app.ok(upload(&format!("/api/label/jobs/{id}/images"), files)).await
    }
    test_fns! {
        /// Creates a new labeling job.
        pub(crate) async fn new_job(&self, body: Value) -> LabelJob => self.app.post("/api/label/jobs", body).await;
        /// Lists all labeling jobs.
        pub(crate) async fn jobs(&self) -> Vec<LabelJob> => self.app.get::<LabelJobList>("/api/label/jobs").await.jobs;
        pub(crate) async fn start(&self, id: &str, body: Value) -> LabelJob => self.app.post(&format!("/api/label/jobs/{id}/start"), body).await;
        /// Requests stop for labeling job `id`.
        pub(crate) async fn stop(&self, id: &str) -> LabelJob => self.app.post(&format!("/api/label/jobs/{id}/stop"), json!({})).await;
        pub(crate) async fn run_idle(&self, id: &str, body: Value) -> LabelJob => { self.start(id, body).await; self.idle(id).await };
        pub(crate) async fn claude(&self, id: &str) -> LabelJob => self.run_idle(id, json!({ "agent": "claude" })).await;
        pub(crate) async fn job(&self, id: &str) -> LabelJob => self.app.get(&format!("/api/label/jobs/{id}")).await;
        /// Updates labeling job `id`.
        pub(crate) async fn put_job(&self, id: &str, body: Value) -> LabelJob => self.app.put(&format!("/api/label/jobs/{id}"), body).await;
        /// Deletes labeling job `id`.
        pub(crate) async fn del_job(&self, id: &str) => self.app.del(&format!("/api/label/jobs/{id}")).await;
        pub(crate) async fn images(&self, id: &str, q: &str) -> LabelImagePage => self.app.get(&format!("/api/label/jobs/{id}/images{q}")).await;
        /// Adds local paths to labeling job `id`.
        pub(crate) async fn add_path(&self, id: &str, body: Value) -> LabelImagesAdded => self.app.post(&format!("/api/label/jobs/{id}/images"), body).await;
        pub(crate) async fn logs(&self, id: &str) -> RunLogs => self.app.get(&format!("/api/label/jobs/{id}/logs")).await;
        pub(crate) async fn put_img(&self, job: &str, img: &str, body: Value) -> LabelImage => self.app.put(&format!("/api/label/jobs/{job}/images/{img}"), body).await;
        /// Deletes image `img` from labeling job `job`.
        pub(crate) async fn del_img(&self, job: &str, img: &str) => self.app.del(&format!("/api/label/jobs/{job}/images/{img}")).await;
        pub(crate) async fn review(&self, job: &str, body: Value) -> LabelReviewResult => self.app.post(&format!("/api/label/jobs/{job}/review"), body).await;
        /// Exports labeling job `id` into a registered dataset.
        pub(crate) async fn mk_dataset(&self, id: &str, body: Value) -> Dataset => self.app.created(&format!("/api/label/jobs/{id}/dataset"), body).await;
    }
    pub(crate) async fn idle(&self, id: &str) -> LabelJob {
        wait_async(&format!("job {id} idle"), Duration::from_secs(20), || async {
            let j = self.job(id).await;
            (j.status == LabelJobStatus::Idle).then_some(j)
        })
        .await
    }
}

test_fns! {
    pub(crate) fn fixture(home: &Path, steps: Vec<Step>) -> Fixture => fixture_with(home, steps, |s| s);
}

pub(crate) fn fixture_with(
    home: &Path,
    steps: Vec<Step>,
    tune: impl FnOnce(RealStore) -> RealStore,
) -> Fixture {
    let agent = Scripted::new(LabelAgentId::Claude, true, steps);
    let missing = Scripted::new(LabelAgentId::Codex, false, vec![]);
    let store = Arc::new(tune(
        RealStore::open(home.to_path_buf())
            .recheck_every(Duration::ZERO)
            .label_transient_backoff(Duration::from_millis(20))
            .label_agents(vec![agent.clone(), missing]),
    ));
    Fixture { app: Http::from_store(store.clone()), store, agent }
}

fn upload(uri: &str, files: &[(impl AsRef<str>, Vec<u8>)]) -> Request<Body> {
    image_upload(uri, files, "application/octet-stream", &[])
}

fn image_upload(
    uri: &str,
    files: &[(impl AsRef<str>, Vec<u8>)],
    content_type: &str,
    fields: &[(&str, &str)],
) -> Request<Body> {
    let parts: Vec<(&str, &str, Option<&str>, &[u8])> =
        files.iter().map(|(n, b)| ("image", n.as_ref(), Some(content_type), b.as_slice())).collect();
    common::multipart(uri, fields, &parts)
}
