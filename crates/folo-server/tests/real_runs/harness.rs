//! Shared helpers for `real_runs` tests over `crate::common`.

use std::time::Duration;

use folo_server::api::*;
use serde_json::{Value, json};

pub(super) use crate::common::{Http, SseStream};

pub(super) const TIMEOUT: Duration = Duration::from_secs(300);

pub(super) async fn dataset(app: &Http, name: &str, images: u32) -> Dataset {
    app.post(
        "/api/datasets/synthetic",
        json!({ "name": name, "images": images, "imgsz": 64, "classes": ["circle", "square"], "seed": 5 }),
    )
    .await
}

pub(super) fn tiny(ds: &Dataset, epochs: u32) -> Value {
    json!({ "dataset_id": ds.id, "epochs": epochs, "batch": 4, "imgsz": 64, "device": "cpu", "augment": { "close_mosaic": 1 } })
}

pub(super) async fn open_sse(app: &Http, run: &str) -> SseStream {
    app.sse(&format!("/api/runs/{run}/events")).await
}

pub(super) async fn get_run(app: &Http, id: &str) -> Run {
    app.get(&format!("/api/runs/{id}")).await
}

pub(super) async fn stop_run(app: &Http, id: &str) -> Run {
    app.post_empty(&format!("/api/runs/{id}/stop")).await
}

pub(super) async fn run_logs(app: &Http, id: &str) -> RunLogs {
    app.get(&format!("/api/runs/{id}/logs")).await
}

pub(super) async fn run_metrics(app: &Http, id: &str) -> RunMetrics {
    app.get(&format!("/api/runs/{id}/metrics")).await
}

pub(super) async fn wait_status(app: &Http, id: &str, statuses: &[&str]) -> String {
    let mut sse = open_sse(app, id).await;
    sse.until_status(TIMEOUT, statuses).await.last().unwrap().1["status"].as_str().unwrap().to_string()
}

pub(super) fn count(events: &[(String, Value)], name: &str) -> usize {
    events.iter().filter(|(n, _)| n == name).count()
}
