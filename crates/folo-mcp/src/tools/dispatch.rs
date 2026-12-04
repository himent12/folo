//! A tool call from the request to its handler: read-only/argument checks, progress notifications, and errors.

use std::time::{Duration, Instant};

use rmcp::model::{JsonObject, ProgressNotificationParam, ProgressToken};
use rmcp::service::{Peer, RoleServer};
use serde_json::Value;

use super::ToolDef;
use super::arguments::{closest_named, parse_args, unknown_argument, within_suggest_limit};
use super::results::{Output, short};
use crate::errors::{Error, read_only};
use crate::server::Inner;

const MAX_COMPARE_RUNS: usize = 8;

/// Candidate identifier(s) for fuzzy `"did you mean ...?"` enrichment on `*_not_found` errors.
pub(crate) enum NotFoundTarget {
    Dataset(String),
    Model(String),
    Run(String),
    /// Positional slots of `compare_runs.run_ids`; `None` marks an empty/overlong/non-string slot.
    Runs(Vec<Option<String>>),
    WorldDataset(String),
    WorldModel(String),
    WorldRun(String),
}

struct CallIds {
    dataset_id: Option<String>,
    model_id: Option<String>,
    run_id: Option<String>,
    run_ids: Vec<Option<String>>,
}

impl CallIds {
    fn from_args(tool: &str, args: &JsonObject) -> Self {
        let take =
            |k| args.get(k).and_then(Value::as_str).filter(|s| within_suggest_limit(s)).map(str::to_string);
        let run_ids = args
            .get("run_ids")
            .and_then(Value::as_array)
            .filter(|a| a.len() <= MAX_COMPARE_RUNS)
            .map(|a| {
                a.iter().map(|v| v.as_str().filter(|s| within_suggest_limit(s)).map(str::to_string)).collect()
            })
            .unwrap_or_default();
        Self {
            dataset_id: take("dataset_id"),
            model_id: take("model_id").or_else(|| (tool == "train").then(|| take("weights")).flatten()),
            run_id: take("run_id")
                .or_else(|| (tool == "train").then(|| take("resume_run_id")).flatten())
                .or_else(|| (tool == "world_train").then(|| take("stop_run_id")).flatten()),
            run_ids,
        }
    }

    fn target_for(&self, code: &str) -> Option<NotFoundTarget> {
        match code {
            "dataset_not_found" => self.dataset_id.clone().map(NotFoundTarget::Dataset),
            "model_not_found" => self.model_id.clone().map(NotFoundTarget::Model),
            "run_not_found" => {
                self.run_id.clone().map(NotFoundTarget::Run).or_else(|| {
                    (!self.run_ids.is_empty()).then(|| NotFoundTarget::Runs(self.run_ids.clone()))
                })
            }
            "world_dataset_not_found" => self.dataset_id.clone().map(NotFoundTarget::WorldDataset),
            "world_model_not_found" => self.model_id.clone().map(NotFoundTarget::WorldModel),
            "world_run_not_found" => self.run_id.clone().map(NotFoundTarget::WorldRun),
            _ => None,
        }
    }
}

fn format_suggestion(id: &str, name: &str) -> String {
    if name.is_empty() || name == id {
        format!("did you mean `{id}`?")
    } else {
        format!("did you mean `{id}` ({})?", short(name, 48))
    }
}

/// Sends `notifications/progress` for one request at most ~4/s (the final value is always sent).
pub struct Progress {
    target: Option<(Peer<RoleServer>, ProgressToken)>,
    last_sent: Option<Instant>,
    last_value: f64,
}

impl Progress {
    /// Progress for a request with `token` (none without one).
    pub fn new(peer: Peer<RoleServer>, token: Option<ProgressToken>) -> Progress {
        Progress { target: token.map(|t| (peer, t)), last_sent: None, last_value: f64::NEG_INFINITY }
    }

    /// No progress (tests call tools without a peer).
    #[cfg(test)]
    pub fn none() -> Progress {
        Progress { target: None, last_sent: None, last_value: f64::NEG_INFINITY }
    }

    /// Reports `done` of `total`. `last` forces the send.
    pub async fn report(&mut self, done: f64, total: Option<f64>, last: bool) {
        let Some((peer, token)) = &self.target else { return };
        if done <= self.last_value
            || (!last && self.last_sent.is_some_and(|t| t.elapsed() < Duration::from_millis(250)))
        {
            return;
        }
        let mut p = ProgressNotificationParam::new(token.clone(), done);
        if let Some(t) = total {
            p = p.with_total(t);
        }
        if peer.notify_progress(p).await.is_ok() {
            (self.last_sent, self.last_value) = (Some(Instant::now()), done);
        }
    }
}

macro_rules! dispatch_tools {
    ($self:expr, $name:expr, $args:expr, $progress:expr;
     plain { $($plain:ident),* $(,)? }
     progress { $($p_name:literal => $p_fn:ident),* $(,)? }
     raw { $($r_name:literal => $r_fn:ident),* $(,)? }) => {
        match $name {
            $(stringify!($plain) => $self.$plain(parse_args($args)?).await,)*
            $($p_name => $self.$p_fn(parse_args($args)?, $progress).await,)*
            $($r_name => $self.$r_fn($args).await,)*
            other => Err(Error::internal(format!("tool `{other}` has no handler"))),
        }
    };
}

impl Inner {
    /// Dispatches a tool call. `Err` is a tool error (an `isError` result), never a protocol error.
    pub async fn call(
        &self,
        def: &ToolDef,
        args: JsonObject,
        progress: &mut Progress,
    ) -> Result<Output, Error> {
        if self.opts.read_only && def.mutating {
            return Err(read_only(def.name));
        }
        if let Some(e) = unknown_argument(def.name, def.input_schema(), &args) {
            return Err(e);
        }
        super::bench::refuse_confined(def.name, self.opts.confine)?;
        let call_ids = CallIds::from_args(def.name, &args);
        let res = dispatch_tools! { self, def.name, args, progress;
            plain {
                folo_info, list_datasets, get_dataset, list_dataset_issues, list_dataset_images,
                register_dataset, audit_dataset, merge_datasets, filter_dataset, dataset_export,
                list_models, run_status, list_runs, stop_run, reorder_run, predict, export,
                compare_runs, cloud_connections, cloud_offers, cloud_instances, cloud_terminate,
                list_label_jobs, create_label_job, start_labeling, stop_labeling, label_status,
                list_label_images, view_label_image, set_label_boxes, review_label_images,
                export_label_dataset, bench_catalog, list_benchmarks, get_benchmark,
                create_benchmark, delete_benchmark, start_bench_entry, bench_entry,
                stop_bench_entry, compare_bench_entries, world_synth, world_datasets, world_train,
                world_runs, world_eval, world_models, world_session_open, world_step, world_rollout,
            }
            progress { "create_synthetic_dataset" => create_synthetic, "val" => val, "predict_batch" => predict_batch }
            raw { "train" => train }
        };
        match res {
            Ok(out) => Ok(out),
            Err(e) => {
                let e = mcp_code(crate::confine::map_denied(e));
                match call_ids.target_for(&e.body.code) {
                    Some(t) => Err(self.enrich_not_found(e, t).await),
                    None => Err(e),
                }
            }
        }
    }

    /// Appends a fuzzy `"did you mean ...?"` suggestion to `e.body.hint` on matching `*_not_found` errors.
    pub(crate) async fn enrich_not_found(&self, mut e: Error, target: NotFoundTarget) -> Error {
        let fetched = match (e.body.code.as_str(), &target) {
            ("dataset_not_found", NotFoundTarget::Dataset(id)) if within_suggest_limit(id) => {
                let c = self.confinement.clone();
                self.blocking(move |s| {
                    Ok(s.list_datasets()?
                        .into_iter()
                        .filter(|d| c.dataset_fresh(s, &d.id).is_ok())
                        .map(|d| (d.id, d.name))
                        .collect())
                })
                .await
            }
            ("model_not_found", NotFoundTarget::Model(id)) if within_suggest_limit(id) => {
                self.blocking(|s| Ok(s.list_models()?.into_iter().map(|m| (m.id, m.name)).collect())).await
            }
            ("run_not_found", NotFoundTarget::Run(id)) if within_suggest_limit(id) => {
                self.blocking(|s| Ok(s.list_runs()?.into_iter().map(|r| (r.id, r.name)).collect())).await
            }
            ("run_not_found", NotFoundTarget::Runs(ids)) if ids.first().is_some_and(Option::is_some) => {
                self.blocking(|s| Ok(s.list_runs()?.into_iter().map(|r| (r.id, r.name)).collect())).await
            }
            ("world_dataset_not_found", NotFoundTarget::WorldDataset(id)) if within_suggest_limit(id) => {
                let confine = self.confinement.active() && self.proxy.is_none();
                let paths = self.paths.clone();
                self.blocking(move |s| {
                    Ok(s.worlds()?
                        .list_datasets()?
                        .into_iter()
                        .filter(|d| {
                            !confine
                                || d.path.starts_with("mock://")
                                || paths.check_existing_inside(std::path::Path::new(&d.path)).is_ok()
                        })
                        .map(|d| (d.id, d.name))
                        .collect())
                })
                .await
            }
            ("world_model_not_found", NotFoundTarget::WorldModel(id)) if within_suggest_limit(id) => {
                self.blocking(|s| {
                    Ok(s.worlds()?.list_models()?.into_iter().map(|m| (m.id, m.name)).collect())
                })
                .await
            }
            ("world_run_not_found", NotFoundTarget::WorldRun(id)) if within_suggest_limit(id) => {
                self.blocking(|s| Ok(s.worlds()?.list_runs()?.into_iter().map(|r| (r.id, r.name)).collect()))
                    .await
            }
            _ => return e,
        };
        let Ok(items): Result<Vec<(String, String)>, _> = fetched else { return e };
        let needle = match &target {
            NotFoundTarget::Dataset(id)
            | NotFoundTarget::Model(id)
            | NotFoundTarget::Run(id)
            | NotFoundTarget::WorldDataset(id)
            | NotFoundTarget::WorldModel(id)
            | NotFoundTarget::WorldRun(id) => Some(id.as_str()),
            NotFoundTarget::Runs(ids) => ids
                .iter()
                .find(|slot| slot.as_deref().is_none_or(|id| !items.iter().any(|(ex, _)| ex == id)))
                .and_then(Option::as_deref),
        };
        if let Some((cid, name)) = needle.and_then(|n| closest_named(n, &items)) {
            let extra = format_suggestion(cid, name);
            match &mut e.body.hint {
                Some(h) if !h.is_empty() => {
                    h.push_str("; ");
                    h.push_str(&extra);
                }
                slot => *slot = Some(extra),
            }
        }
        e
    }

    /// With `--confine`, fails unless dataset `id` reads only files inside the data dir.
    pub(super) async fn ensure_dataset(&self, id: &str) -> Result<(), Error> {
        if !self.confinement.active() {
            return Ok(());
        }
        let (c, id) = (self.confinement.clone(), id.to_string());
        self.blocking(move |s| c.dataset(s, &id)).await
    }

    /// Resolves an input path on the blocking pool (canonicalisation touches the disk).
    pub(super) async fn resolve(&self, input: String) -> Result<std::path::PathBuf, Error> {
        let paths = self.paths.clone();
        tokio::task::spawn_blocking(move || paths.resolve(&input)).await.map_err(join)?
    }
}

fn mcp_code(mut e: Error) -> Error {
    if matches!(e.body.code.as_str(), "invalid_body" | "invalid_query" | "invalid_path" | "bad_request") {
        e.body.code = "invalid_arguments".into();
        e.body.hint.get_or_insert_with(|| "check the tool's inputSchema (tools/list)".into());
    }
    e
}

pub(crate) fn join(e: tokio::task::JoinError) -> Error {
    Error::internal(format!("task failed: {e}"))
}
