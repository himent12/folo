//! Real-store integration tests: datasets, issues, uploads, transfer, weights, models of other tasks, worker
//! cursors/checkpoints, runs, queue, CLI reproduction, published weights, and hardware/throughput.

#[path = "../common/mod.rs"]
mod common;
mod datasets;
mod predict_images;
mod predict_tasks;
mod queue_hw;
mod runs;
mod tasks;
mod uploads;
mod weights_worker;

use std::time::Duration;

use serde_json::{Value, json};

pub(crate) const TIMEOUT: Duration = Duration::from_secs(300);

test_fns! {
    pub(crate) fn tiny_b(ds: &str, epochs: u32, batch: u32) -> Value => json!({ "dataset_id": ds, "epochs": epochs, "batch": batch, "imgsz": 64, "device": "cpu", "augment": { "close_mosaic": 1 } });
    pub(crate) fn tiny(ds: &str, epochs: u32) -> Value => tiny_b(ds, epochs, 4);
}
