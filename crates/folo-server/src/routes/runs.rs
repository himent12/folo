//! `/api/runs`: creating, resuming, stopping and deleting runs, their history, logs and live events.

use std::convert::Infallible;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use folo_api::{
    LogLevel, LogLine, QueueRequest, Run, RunEstimate, RunEvent, RunList, RunLogs, RunMetrics, RunSamples,
    TrainConfig,
};
use futures_util::{Stream, StreamExt, stream};
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::wrappers::errors::BroadcastStreamRecvError;

use crate::AppState;
use crate::error::{ApiJson, ApiPath, ApiQuery, Error, Result};
use crate::store::{
    AutoBatchOptions, CloudPreemptionStatus, LogsQuery, MetricsQuery, QueueMove, RunOptions, RunSseStream,
    RunSseSubscription, SseFrame,
};
use crate::util::{rfc3339, unix_now};

use super::{
    DEFAULT_LOG_LINES, LogsParams, MAX_LOG_LINES, Path1, St, blocking, created, deserialize_err,
    invalid_body, json, resync_sse_frames, sse_response,
};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/runs", get(handler!(sync | s | Ok(RunList { runs: s.list_runs()? }))).post(create_run))
        .route("/runs/estimate", post(estimate_run))
        .route(
            "/runs/{id}",
            get(handler!(
                json | s,
                id | {
                    let (run, cloud_preemption) = s.get_run_with_preemption(id)?;
                    Ok(RunWithPreemption { run, cloud_preemption })
                }
            ))
            .delete(handler!(no_content | s, id | s.delete_run(id))),
        )
        .route("/runs/{id}/cli", get(handler!(json | s, id | s.run_cli(id))))
        .route("/runs/{id}/stop", post(handler!(json | s, id | s.stop_run(id))))
        .route("/runs/{id}/queue", post(move_run))
        .route("/runs/{id}/metrics", get(run_metrics))
        .route("/runs/{id}/samples", get(run_samples))
        .route("/runs/{id}/logs", get(run_logs))
        .route("/runs/{id}/events", get(run_events))
}

fn string_field(fields: &Map<String, Value>, key: &str) -> Result<Option<String>> {
    fields
        .get(key)
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_str().map(String::from).ok_or_else(|| deserialize_err(format!("{key}: expected a string")))
        })
        .transpose()
}

fn take_field<T>(
    fields: &mut Map<String, Value>,
    key: &str,
    expected: &str,
    parse: impl FnOnce(&Value) -> Option<T>,
) -> Result<Option<T>> {
    fields
        .remove(key)
        .filter(|v| !v.is_null())
        .map(|v| parse(&v).ok_or_else(|| deserialize_err(format!("{key}: expected {expected}"))))
        .transpose()
}

const TRAIN_CONFIG_FIELDS: &[&str] = &[
    "name",
    "dataset_id",
    "arch",
    "epochs",
    "batch",
    "imgsz",
    "device",
    "optimizer",
    "lr0",
    "weights",
    "augment",
    "seed",
    "amp",
    "head",
    "compute",
];
const ESTIMATE_EXTRA_FIELDS: &[&str] = &["auto_batch", "auto_batch_target"];
const RUN_CONTROL_FIELDS: &[&str] =
    &["checkpoint", "resume_run_id", "auto_batch", "auto_batch_target", "max_preempt_retries"];
const AUGMENT_FIELDS: &[&str] = &["mosaic", "mixup", "hsv", "fliplr", "scale", "translate", "close_mosaic"];
const COMPUTE_FIELDS: &[&str] = &["connection_id", "offer_id", "max_hours", "disk_gb"];

fn check_known_keys(prefix: &str, obj: &Map<String, Value>, allowed: &[&str], extra: &[&str]) -> Result<()> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) && !extra.contains(&key.as_str()) {
            let expected: Vec<_> = allowed.iter().chain(extra).map(|f| format!("`{f}`")).collect();
            let qual = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
            return Err(deserialize_err(format!(
                "unknown field `{qual}`, expected one of {}",
                expected.join(", ")
            )));
        }
    }
    Ok(())
}

fn run_fields(body: Value, allow_run_controls: bool) -> Result<Map<String, Value>> {
    let Value::Object(fields) = body else { return Err(deserialize_err("expected a JSON object")) };
    if fields.contains_key("distill") {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            "distill (distillation from a teacher, docs/MODEL.md §8.9) is not a setting of the HTTP API",
        )
        .hint("train with a teacher from the CLI: folo train --teacher <weights> (docs/CLI.md)"));
    }
    let extra = if allow_run_controls { RUN_CONTROL_FIELDS } else { ESTIMATE_EXTRA_FIELDS };
    check_known_keys("", &fields, TRAIN_CONFIG_FIELDS, extra)?;
    if let Some(Value::Object(aug)) = fields.get("augment") {
        check_known_keys("augment", aug, AUGMENT_FIELDS, &[])?;
    }
    if let Some(Value::Object(comp)) = fields.get("compute") {
        check_known_keys("compute", comp, COMPUTE_FIELDS, &[])?;
    }
    Ok(fields)
}

fn extract_auto_batch(fields: &mut Map<String, Value>) -> Result<AutoBatchOptions> {
    let mut batch_auto = false;
    if let Some(s) = fields.get("batch").and_then(Value::as_str) {
        if s.eq_ignore_ascii_case("auto") {
            batch_auto = true;
            fields.remove("batch");
        } else {
            return Err(deserialize_err(format!(
                "batch: expected a positive integer in 1..=1024 or \"auto\", got {s:?}"
            )));
        }
    }
    let auto_flag = take_field(fields, "auto_batch", "a boolean", Value::as_bool)?;
    let target = take_field(fields, "auto_batch_target", "a number", Value::as_f64)?;
    if batch_auto && auto_flag == Some(false) {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            "`batch: \"auto\"` conflicts with `auto_batch: false`",
        ));
    }
    let opts =
        AutoBatchOptions { enabled: batch_auto || auto_flag.unwrap_or(false), target_utilization: target };
    crate::store::check_auto_batch_options(&opts)?;
    Ok(opts)
}

fn parse_train_options(
    mut fields: Map<String, Value>,
    with_preempt: bool,
) -> Result<(TrainConfig, RunOptions)> {
    let auto_batch = extract_auto_batch(&mut fields)?;
    let arch = match fields.get("arch").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or_else(|| deserialize_err("arch: expected a string"))?;
            let (api_arch, ov) = crate::store::parse_arch_override(s)?;
            if ov.is_some() {
                fields.insert("arch".into(), serde_json::json!(api_arch.as_str()));
            }
            ov
        }
    };
    let max_preempt_retries = if with_preempt {
        take_field(&mut fields, "max_preempt_retries", "a non-negative integer", |v| {
            v.as_u64().and_then(|n| u32::try_from(n).ok())
        })?
    } else {
        None
    };
    let config: TrainConfig = serde_json::from_value(Value::Object(fields)).map_err(deserialize_err)?;
    Ok((config, RunOptions { auto_batch, arch, max_preempt_retries }))
}

async fn create_run(State(st): St, ApiJson(body): ApiJson<Value>) -> Result<Response> {
    let mut fields = run_fields(body, true)?;
    let (checkpoint, resume) =
        (string_field(&fields, "checkpoint")?, string_field(&fields, "resume_run_id")?);
    if checkpoint.is_some() {
        let with =
            resume.as_ref().map(|_| "resume_run_id").or(string_field(&fields, "weights")?.map(|_| "weights"));
        if let Some(with) = with {
            return Err(invalid_body(format!("checkpoint cannot be combined with {with}")).hint(
                "checkpoint starts a new run from a checkpoint's training state; leave the other field out",
            ));
        }
    }
    fields.remove("checkpoint");
    if let Some(rid) = resume {
        return Ok(Json(blocking(&st, move |s| s.resume_run(&rid, &fields)).await?).into_response());
    }
    let (config, options) = parse_train_options(fields, true)?;
    if checkpoint.is_some() && options.auto_batch.enabled {
        return Err(Error::new(
            StatusCode::BAD_REQUEST,
            "invalid_config",
            "auto_batch cannot be combined with `checkpoint` (a continued checkpoint keeps its batch and schedule)",
        ));
    }
    crate::store::check_max_preempt_retries(options.max_preempt_retries, config.compute.is_some())?;
    created(&st, move |s| match checkpoint {
        Some(model) if !options.is_default() => s.continue_run_with_options(&model, config, options),
        Some(model) => s.continue_run(&model, config),
        None if !options.is_default() => s.create_run_with_options(config, options),
        None => s.create_run(config),
    })
    .await
}

async fn estimate_run(State(st): St, ApiJson(body): ApiJson<Value>) -> Result<Json<RunEstimate>> {
    let (config, options) = parse_train_options(run_fields(body, false)?, false)?;
    json(&st, move |s| s.estimate_run_with_options(config, options)).await
}

#[derive(serde::Serialize)]
struct RunWithPreemption {
    #[serde(flatten)]
    run: Run,
    #[serde(skip_serializing_if = "Option::is_none")]
    cloud_preemption: Option<CloudPreemptionStatus>,
}

async fn move_run(
    State(st): St,
    ApiPath(id): Path1,
    ApiJson(req): ApiJson<QueueRequest>,
) -> Result<Json<Run>> {
    let mv = QueueMove::parse(req)?;
    json(&st, move |s| s.move_run(&id, mv)).await
}

#[derive(Deserialize)]
struct MetricsParams {
    every: Option<u64>,
    after_step: Option<u64>,
    after_epoch: Option<u32>,
}

async fn run_metrics(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<MetricsParams>,
) -> Result<Json<RunMetrics>> {
    let q = MetricsQuery {
        every: p.every.unwrap_or(1).max(1),
        after_step: p.after_step,
        after_epoch: p.after_epoch,
    };
    json(&st, move |s| s.run_metrics(&id, &q)).await
}

#[derive(Deserialize)]
struct SamplesParams {
    epoch: Option<u32>,
}

async fn run_samples(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<SamplesParams>,
) -> Result<Json<RunSamples>> {
    json(&st, move |s| s.run_samples(&id, p.epoch)).await
}

async fn run_logs(
    State(st): St,
    ApiPath(id): Path1,
    ApiQuery(p): ApiQuery<LogsParams>,
) -> Result<Json<RunLogs>> {
    let q = LogsQuery { limit: p.limit.unwrap_or(DEFAULT_LOG_LINES).clamp(1, MAX_LOG_LINES), after: p.after };
    json(&st, move |s| s.run_logs(&id, &q)).await
}

fn lag_warning_frame(dropped: u64) -> SseFrame {
    SseFrame::run(&RunEvent::Log(LogLine {
        t: rfc3339(unix_now()),
        level: LogLevel::Warn,
        message: format!(
            "client fell behind; {dropped} events dropped (reload /metrics for the full history)"
        ),
    }))
}

fn run_sse_frames(sub: RunSseSubscription) -> std::pin::Pin<Box<dyn Stream<Item = SseFrame> + Send>> {
    match sub.stream {
        RunSseStream::Frames(rx) => {
            let resync = sub.resync;
            Box::pin(resync_sse_frames(sub.initial, rx, move |dropped, rx, pending| {
                let Some(resync_fn) = resync.as_ref() else {
                    pending.push_back(lag_warning_frame(dropped));
                    return Some(None);
                };
                let (status, new_rx) = resync_fn()?;
                pending.push_back(lag_warning_frame(dropped.saturating_add(rx.len() as u64)));
                pending.push_back(SseFrame::run(&RunEvent::Status(status)));
                Some(Some(new_rx))
            }))
        }
        RunSseStream::Events(rx) => {
            Box::pin(stream::once(std::future::ready(sub.initial)).chain(BroadcastStream::new(rx).map(|r| {
                match r {
                    Ok(ev) => SseFrame::run(&ev),
                    Err(BroadcastStreamRecvError::Lagged(dropped)) => lag_warning_frame(dropped),
                }
            })))
        }
    }
}

async fn run_events(
    State(st): St,
    ApiPath(id): Path1,
) -> Result<Sse<impl Stream<Item = std::result::Result<Event, Infallible>>>> {
    Ok(sse_response(&st, run_sse_frames(st.store.subscribe_sse(&id)?)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::routes::test_util::{assert_closed, assert_shared_sse, verify_sse_lag_resync};
    use crate::store::RunSseResync;
    use folo_api::{Loss, RunStatus, StatusEvent, Step};

    use super::*;

    fn step_frame(step: u64, l: f32) -> SseFrame {
        SseFrame::run(&RunEvent::Step(Step {
            step,
            epoch: 1,
            epochs: 5,
            steps_per_epoch: 10,
            loss: Loss { box_: l, cls: l, dfl: l, total: l * 3.0 },
            lr: 0.01,
            imgs_per_s: 10.0,
            eta_s: (6 - step) as f64,
        }))
    }

    #[tokio::test]
    async fn run_sse_lag_resyncs_to_live_tail_without_stale_status_transitions() {
        let status = |s| SseFrame::run(&RunEvent::Status(StatusEvent::new(s, None)));
        let log = |m: &str| {
            SseFrame::run(&RunEvent::Log(LogLine {
                t: "2026-01-01T00:00:00Z".into(),
                level: LogLevel::Info,
                message: m.into(),
            }))
        };
        let frames = verify_sse_lag_resync(
            4,
            status(RunStatus::Running),
            vec![
                step_frame(1, 1.0),
                step_frame(2, 0.9),
                status(RunStatus::Stopping),
                log("final"),
                status(RunStatus::Stopped),
            ],
            log("post-resync"),
            |initial, rx, sub| {
                let resync: RunSseResync =
                    Arc::new(move || Some((StatusEvent::new(RunStatus::Stopped, None), sub.as_ref()?()?)));
                run_sse_frames(RunSseSubscription {
                    initial,
                    stream: RunSseStream::Frames(rx),
                    resync: Some(resync),
                })
            },
        )
        .await;
        assert_eq!(frames.iter().map(|f| f.event).collect::<Vec<_>>(), ["status", "log", "status", "log"]);
        assert!(frames[1].data.contains("5 events dropped"), "{}", frames[1].data);
        assert_eq!(serde_json::from_str::<StatusEvent>(&frames[2].data).unwrap().status, RunStatus::Stopped);
        assert!(frames[3].data.contains("post-resync"));
    }

    #[tokio::test]
    async fn real_runs_subscribe_sse_shares_frames_and_closes_on_delete() {
        let dir = folo_test_support::TestDir::new("runs-sse-shared");
        let runs = crate::runs::Runs::open(
            dir.to_path_buf(),
            Arc::new(crate::throughput::Throughput::in_memory(Default::default())),
        );
        let config: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1","name":"s"}"#).unwrap();
        let dataset = crate::runs::DatasetRef {
            id: "ds_1".into(),
            name: "d".into(),
            path: "nowhere".into(),
            format: folo_api::DatasetFormat::Yolo,
            classes: vec![],
        };
        let entry = runs.register(config, dataset, None, None, 0, "cpu".into(), None).unwrap();
        let id = entry.id().to_string();
        let (sub1, sub2) = (runs.subscribe_sse(&id).unwrap(), runs.subscribe_sse(&id).unwrap());
        let (RunSseStream::Frames(rx1), RunSseStream::Frames(rx2)) = (sub1.stream, sub2.stream) else {
            panic!()
        };
        let resync = sub1.resync.expect("resync");
        let (snap, rx3) = resync().expect("alive");
        assert_eq!(snap.status, RunStatus::Queued);
        let mut rxs = [rx1, rx2, rx3];
        entry.log(LogLevel::Info, "shared payload");
        assert_shared_sse(&mut rxs, "log", "shared payload").await;
        drop(entry);
        runs.delete(&id).unwrap();
        assert!(resync().is_none());
        assert_closed(rxs).await;
        runs.shutdown(None);
    }

    #[test]
    fn run_field_allowlists_match_api_structs() {
        let mut cfg: TrainConfig = serde_json::from_str(r#"{"dataset_id":"ds_1"}"#).unwrap();
        cfg.compute = Some(folo_api::Compute {
            connection_id: "cc_1".into(),
            offer_id: "off_1".into(),
            max_hours: 1.0,
            disk_gb: Some(50),
        });
        let val = serde_json::to_value(&cfg).unwrap();
        let top = val.as_object().unwrap();
        for (obj, list, label) in [
            (top, TRAIN_CONFIG_FIELDS, "TrainConfig"),
            (top["augment"].as_object().unwrap(), AUGMENT_FIELDS, "Augment"),
            (top["compute"].as_object().unwrap(), COMPUTE_FIELDS, "Compute"),
        ] {
            assert_eq!(obj.len(), list.len(), "{label} fields drifted: {obj:?}");
            for k in obj.keys() {
                assert!(list.contains(&k.as_str()), "missing {label} field `{k}`");
            }
        }
    }

    #[test]
    fn extract_auto_batch_handles_batch_auto_flags_and_conflicts() {
        let mut obj = serde_json::json!({ "dataset_id": "ds_1", "batch": "auto", "auto_batch_target": 0.75 })
            .as_object()
            .unwrap()
            .clone();
        let ab = extract_auto_batch(&mut obj).unwrap();
        assert!(
            ab.enabled
                && ab.target_utilization == Some(0.75)
                && !obj.contains_key("batch")
                && !obj.contains_key("auto_batch_target")
        );
        for (body, code) in [
            (
                serde_json::json!({ "dataset_id": "ds_1", "batch": "auto", "auto_batch": false }),
                "invalid_config",
            ),
            (serde_json::json!({ "dataset_id": "ds_1", "batch": "huge" }), "invalid_body"),
            (serde_json::json!({ "dataset_id": "ds_1", "auto_batch_target": 0.75 }), "invalid_config"),
            (
                serde_json::json!({ "dataset_id": "ds_1", "auto_batch": true, "auto_batch_target": 0.99 }),
                "invalid_config",
            ),
        ] {
            assert_eq!(
                extract_auto_batch(&mut body.as_object().unwrap().clone()).unwrap_err().body.code,
                code
            );
        }
        let mut est_ok = run_fields(serde_json::json!({ "dataset_id": "ds_1", "batch": 24, "auto_batch": true, "auto_batch_target": 0.75 }), false).unwrap();
        let est_ab = extract_auto_batch(&mut est_ok).unwrap();
        assert!(
            est_ab.enabled
                && est_ab.target_utilization == Some(0.75)
                && est_ok.get("batch") == Some(&serde_json::json!(24))
        );
        let mut est_auto =
            run_fields(serde_json::json!({ "dataset_id": "ds_1", "batch": "auto" }), false).unwrap();
        assert!(extract_auto_batch(&mut est_auto).unwrap().enabled);
        let typo = run_fields(serde_json::json!({ "dataset_id": "ds_1", "auto_batch_targte": 0.75 }), false)
            .unwrap_err();
        assert_eq!(
            (typo.status, typo.body.code.as_str()),
            (StatusCode::UNPROCESSABLE_ENTITY, "invalid_body")
        );
    }
}
