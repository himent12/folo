//! `folo bench` (docs/CLI.md, Vision benchmarks): benchmarks from the command line, on `folo_mcp::bench::Benchmarks`.

mod compare;
mod print;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_api::{
    BenchEntry, BenchEntryStatus, BenchPlan, BenchSource, CreateBench, DatasetFormat, RegisterDataset,
};
use folo_mcp::bench::hints::{self, Front};
use folo_mcp::bench::{Benchmarks, Contestant};
use folo_mcp::proxy::HttpStore;
use folo_mcp::types::BenchEntryState;
use folo_server::{RealStore, Store};
use serde::Serialize;
use serde_json::json;

use crate::cli::*;
use crate::output::{CliError, ExitCode, Out};
use crate::serve::{data_dir_in_use, data_dir_lock_failed};
use crate::serve_lock::{self, Acquire, ServeLock};

const POLL_HERE: Duration = Duration::from_millis(100);
const POLL_SERVER: Duration = Duration::from_millis(500);

/// Resolved connection endpoint before constructing an HTTP client/store or local `RealStore`.
pub(crate) enum ResolvedStore {
    Http { url: String, data_dir: PathBuf, tls_ca: Option<folo_client::TlsCa> },
    Local { data_dir: PathBuf, lock: ServeLock },
}

/// Use the explicit server, reuse the server serving the directory, or acquire the local store lock.
pub(crate) fn resolve_store(
    server: Option<&str>,
    data_dir: Option<PathBuf>,
    token: Option<&str>,
    tls_ca: Option<&Path>,
    help_hint: Option<&str>,
) -> Result<ResolvedStore, CliError> {
    let tls_ca = serve_lock::load_tls_ca(tls_ca)?;
    if let Some(url) = server {
        folo_client::check_base_url(url).map_err(|why| {
            let message = "--server (or FOLO_SERVER) must be a valid http:// or https:// URL";
            match help_hint {
                Some(h) => usage_err(format!("{message} of a `folo serve` ({why})")).hint(h),
                None => usage_err(format!("{message} ({why})")),
            }
        })?;
        return Ok(ResolvedStore::Http {
            url: url.into(),
            data_dir: data_dir.unwrap_or_else(crate::default_data_dir),
            tls_ca,
        });
    }
    let dir = crate::data_dir(data_dir)?;
    match serve_lock::acquire(&dir) {
        Ok(Acquire::Held(lock)) => Ok(ResolvedStore::Local { data_dir: dir, lock }),
        Ok(Acquire::InUse { url: Some(url) }) if serve_lock::serves(&url, &dir, token, tls_ca.as_ref()) => {
            Ok(ResolvedStore::Http { url, data_dir: dir, tls_ca })
        }
        Ok(Acquire::InUse { url }) => Err(data_dir_in_use(&dir, url.as_deref())),
        Err(e) => Err(data_dir_lock_failed(&dir, e)),
    }
}

/// Shared connection resolution for commands backed by `folo serve` or an in-process data dir.
pub(crate) enum StoreTarget {
    Http { store: Arc<HttpStore>, data_dir: PathBuf },
    Local { data_dir: PathBuf, lock: ServeLock },
}

/// Build the resolved HTTP store or return the locked directory for an in-process store.
pub(crate) fn connect_store(
    server: Option<&str>,
    data_dir: Option<PathBuf>,
    token: Option<&str>,
    tls_ca: Option<&Path>,
    help_hint: Option<&str>,
) -> Result<StoreTarget, CliError> {
    Ok(match resolve_store(server, data_dir, token, tls_ca, help_hint)? {
        ResolvedStore::Http { url, data_dir, tls_ca } => StoreTarget::Http {
            store: Arc::new(HttpStore::with_tls_ca(&url, token, tls_ca.as_ref())),
            data_dir,
        },
        ResolvedStore::Local { data_dir, lock } => StoreTarget::Local { data_dir, lock },
    })
}

/// Opens a local [`RealStore`] configured with `device` (or `FOLO_DEVICE`, defaulting to `"auto"`)
/// and the published weights cache.
pub(crate) fn open_local_store(data_dir: PathBuf, device: Option<&str>) -> RealStore {
    let dev = device
        .map(str::to_string)
        .or_else(|| std::env::var("FOLO_DEVICE").ok())
        .unwrap_or_else(|| "auto".into());
    RealStore::open(data_dir).device(dev).published_weights(folo_api::weights::cache_dir())
}

/// Owned connection to either a remote `folo serve` or an in-process [`RealStore`], shutting down
/// the local store when dropped.
pub(crate) struct StoreSession {
    pub(crate) store: Arc<dyn Store>,
    pub(crate) local: Option<ServeLock>,
}

impl Drop for StoreSession {
    fn drop(&mut self) {
        if self.local.is_some() {
            self.store.shutdown();
        }
    }
}

impl StoreSession {
    /// Connects to a server or opens a locked in-process [`RealStore`] with published weights.
    pub(crate) fn open(
        server: Option<&str>,
        data_dir: Option<PathBuf>,
        token: Option<&str>,
        tls_ca: Option<&Path>,
        device: Option<&str>,
        use_env_device: bool,
        help_hint: Option<&str>,
    ) -> Result<(Self, Option<Arc<HttpStore>>), CliError> {
        match connect_store(server, data_dir, token, tls_ca, help_hint)? {
            StoreTarget::Http { store, .. } => Ok((Self { store: store.clone(), local: None }, Some(store))),
            StoreTarget::Local { data_dir, lock } => {
                let real = if use_env_device {
                    open_local_store(data_dir, device)
                } else {
                    RealStore::open(data_dir).published_weights(folo_api::weights::cache_dir())
                };
                Ok((Self { store: Arc::new(real), local: Some(lock) }, None))
            }
        }
    }
}

/// Converts an API error body into a [`CliError`], mapping bad-input API codes to `usage`.
pub(crate) fn map_api_body_error(
    mut code: String,
    message: String,
    mut hint: Option<String>,
    help_hint: &str,
) -> CliError {
    if matches!(
        code.as_str(),
        "invalid_arguments" | "invalid_body" | "invalid_query" | "invalid_path" | "bad_request"
    ) {
        code = "usage".into();
        hint.get_or_insert_with(|| help_hint.into());
    }
    let err = CliError::new(ExitCode::of(&code), &code, message);
    match hint {
        Some(h) => err.hint(h),
        None => err,
    }
}

delegate_methods! {
    /// Converts a store/server error to a [`CliError`], mapping bad-input API codes to `usage`.
    pub(crate) fn cli_store_error(e: folo_server::error::Error, help_hint: &str) -> CliError => map_api_body_error(e.body.code, e.body.message, e.body.hint, help_hint);
    pub(crate) fn io_err(msg: impl Into<String>) -> CliError => CliError::new(ExitCode::Runtime, "io_error", msg);
    fn default_weight() -> f32 => 1.0;
    fn api_error(e: folo_server::error::Error) -> CliError => cli_store_error(hints::decorate(e, Front::Cli), "see `folo bench <command> --help`");
    fn usage(message: impl Into<String>) -> CliError => usage_err(message).hint("see `folo bench --help`");
}

/// Emits `value` as a JSON record with `"event": event` added.
pub(crate) fn record_event(value: &impl Serialize, event: &str, out: Out) {
    let mut rec = folo_api::json::to_value(value).unwrap_or_default();
    if let Some(obj) = rec.as_object_mut() {
        obj.insert("event".into(), json!(event));
    }
    out.record(&rec);
}

pub(crate) use crate::output::usage_err;

pub(crate) fn rt_err(code: &str, msg: impl Into<String>) -> CliError {
    CliError::new(ExitCode::Runtime, code, msg)
}

pub(crate) fn not_found_err(code: &str, msg: impl Into<String>) -> CliError {
    CliError::new(ExitCode::NotFound, code, msg)
}

pub fn run(cmd: BenchCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        BenchCommand::Catalog(conn) => {
            let r = open(&conn, None)?.benchmarks.catalog_result().map_err(api_error)?;
            out.record(&r);
            print::catalog(&r, out);
        }
        BenchCommand::List(conn) => {
            let list = open(&conn, None)?.benchmarks.summaries().map_err(api_error)?;
            out.record(&json!({ "benchmarks": list }));
            print::list(&list, out);
        }
        BenchCommand::Create(a) => create(a, out)?,
        BenchCommand::Show(a) => {
            let r = open(&a.conn, None)?.benchmarks.detail(&a.bench).map_err(api_error)?;
            out.record(&r);
            print::detail(&r, out);
        }
        BenchCommand::Delete(a) => {
            open(&a.conn, None)?.benchmarks.delete(&a.bench).map_err(api_error)?;
            out.record(&json!({ "benchmark_id": a.bench, "deleted": true }));
            out.human(format!("deleted benchmark {}", a.bench));
        }
        BenchCommand::Run(a) => run_entry(a, out)?,
        BenchCommand::Status(a) => {
            let s = open(&a.conn, None)?;
            if !a.wait {
                let r = s.benchmarks.state(&a.bench, &a.entry).map_err(api_error)?;
                out.record(&r);
                print::state(&r, out);
                return Ok(());
            }
            let first = s.benchmarks.entry(&a.bench, &a.entry).map_err(api_error)?;
            follow(&s, first, None, out)?;
        }
        BenchCommand::Stop(a) => {
            let r = open(&a.conn, None)?.benchmarks.stop(&a.bench, &a.entry).map_err(api_error)?;
            out.record(&r);
            print::state(&r, out);
        }
        BenchCommand::Compare(a) => compare::compare(a, out)?,
    }
    Ok(())
}

struct Session {
    benchmarks: Benchmarks,
    inner: StoreSession,
}

fn open(conn: &BenchServerArgs, device: Option<&str>) -> Result<Session, CliError> {
    let (inner, http) = StoreSession::open(
        conn.server.as_deref(),
        conn.data_dir.clone(),
        conn.token.as_deref(),
        conn.tls_ca.as_deref(),
        device,
        true,
        Some("see `folo bench --help`"),
    )?;
    let benchmarks = match http {
        Some(h) => Benchmarks::Http(h),
        None => Benchmarks::Store(inner.store.clone()),
    };
    Ok(Session { benchmarks, inner })
}

fn create(a: BenchCreateArgs, out: Out) -> Result<(), CliError> {
    if a.split.is_some() && (a.label_job.is_some() || a.generated) {
        let what = if a.generated { "--generated" } else { "--label-job" };
        return Err(usage(format!("--split is for a dataset (--dataset or --data), not for {what}")));
    }
    let plan = a.plan.as_deref().map(plan).transpose()?;
    let r = if a.generated {
        let images = match (a.images, a.max_images) {
            (Some(i), Some(m)) if i != m => {
                return Err(usage(format!(
                    "--images ({i}) and --max-images ({m}) disagree: pass one or the same count"
                )));
            }
            (Some(n), _) | (_, Some(n)) => n,
            (None, None) => folo_server::bench::GENERATED_DEFAULT_IMAGES,
        };
        let spec = folo_server::bench::GeneratedSourceSpec {
            images,
            classes: a.classes.unwrap_or_else(|| {
                folo_server::bench::GENERATED_DEFAULT_CLASSES.iter().map(|s| (*s).into()).collect()
            }),
            imgsz: a.imgsz.unwrap_or(folo_server::bench::GENERATED_DEFAULT_IMGSZ),
            seed: a.seed,
            vary_aspect: a.vary_aspect,
        };
        spec.to_synthetic_config().map_err(usage)?;
        folo_server::bench::check_create(&a.name, &a.description, Some(images), a.seed, plan.as_ref())
            .map_err(api_error)?;
        let req = folo_server::bench::CreateGeneratedBench {
            name: a.name,
            description: a.description,
            source: spec,
            plan,
        };
        open(&a.conn, None)?.benchmarks.create_generated_bench(req).map_err(api_error)?
    } else {
        folo_server::bench::check_create(&a.name, &a.description, a.max_images, a.seed, plan.as_ref())
            .map_err(api_error)?;
        let s = open(&a.conn, None)?;
        let split = a.split.map(Into::into);
        let mut registered_ds = None;
        let source = match (a.dataset, a.data, a.label_job) {
            (Some(dataset_id), _, _) => BenchSource::Dataset { dataset_id, split },
            (_, Some(path), _) => {
                let path = crate::label::paths(&[path], a.conn.server.is_some())?.remove(0);
                s.benchmarks.check().map_err(api_error)?;
                let (ds, rollback) = s
                    .inner
                    .store
                    .register_dataset_tracked(RegisterDataset {
                        name: None,
                        path,
                        format: DatasetFormat::Auto,
                    })
                    .map_err(api_error)?;
                let id = ds.id.clone();
                registered_ds = Some((ds, rollback));
                BenchSource::Dataset { dataset_id: id, split }
            }
            (_, _, Some(job_id)) => BenchSource::LabelJob { job_id },
            _ => unreachable!("clap requires a source"),
        };
        let req = CreateBench {
            name: a.name,
            description: a.description,
            source,
            max_images: a.max_images,
            seed: a.seed,
            plan,
        };
        let r = s.benchmarks.create_bench(req).map_err(|e| {
            if e.status.is_client_error()
                && let Some((ds, Some(token))) = &registered_ds
            {
                let _ = s.inner.store.delete_dataset_if_unused(&ds.id, token);
            }
            api_error(e)
        })?;
        if let Some((ds, _)) = &registered_ds {
            out.human(format!("dataset {} '{}' ({})", ds.id, ds.name, ds.path));
        }
        r
    };
    out.record(&r);
    print::detail(&r, out);
    Ok(())
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchPlanInput {
    conditions: Vec<BenchPlanConditionInput>,
    #[serde(default)]
    rationale: Option<String>,
    #[serde(default)]
    designed_by: Option<BenchDesignerInput>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchPlanConditionInput {
    condition: String,
    severities: Vec<u8>,
    #[serde(default = "default_weight")]
    weight: f32,
    #[serde(default)]
    why: Option<String>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchDesignerInput {
    agent: folo_api::LabelAgentId,
    #[serde(default)]
    model: Option<String>,
}

fn plan(arg: &str) -> Result<BenchPlan, CliError> {
    let text = if arg.trim_start().starts_with('{') {
        arg.to_string()
    } else {
        std::fs::read_to_string(arg).map_err(|e| usage(format!("--plan {arg}: {e}")))?
    };
    let p: BenchPlanInput =
        serde_json::from_str(&text).map_err(|e| usage(format!("--plan is not a plan: {e}")))?;
    Ok(BenchPlan {
        conditions: p
            .conditions
            .into_iter()
            .map(|c| folo_api::BenchPlanCondition {
                condition: c.condition,
                severities: c.severities,
                weight: c.weight,
                why: c.why,
            })
            .collect(),
        rationale: p.rationale,
        designed_by: p.designed_by.map(|d| folo_api::BenchDesigner { agent: d.agent, model: d.model }),
    })
}

fn run_entry(a: BenchRunArgs, out: Out) -> Result<(), CliError> {
    let remote = a.conn.server.is_some();
    let who = match (a.model, a.predictions) {
        (Some(model_id), _) => {
            if a.unscored {
                return Err(usage("--unscored is for --predictions: a model gives its confidences"));
            }
            if a.max_images.is_some_and(|n| !crate::cli::bounds::POSITIVE_INT.contains_u64(u64::from(n))) {
                return Err(usage("--max-images must be at least 1"));
            }
            Contestant::Model {
                model_id,
                max_images: a.max_images,
                conditions: a.no_conditions.then_some(false),
            }
        }
        (_, Some(path)) => {
            if a.max_images.is_some() || a.no_conditions || a.device.is_some() {
                return Err(usage(
                    "--max-images, --no-conditions and --device are for --model: predictions say what they ran",
                ));
            }
            Contestant::Predictions { path, scored: !a.unscored }
        }
        _ => unreachable!("clap requires a contestant"),
    };
    let model = matches!(who, Contestant::Model { .. });
    let s = open(&a.conn, a.device.as_deref())?;
    let in_process = s.inner.local.is_some();
    if a.device.is_some() && !in_process {
        let why = if remote { "--server / FOLO_SERVER" } else { "the `folo serve` that owns the data dir" };
        return Err(usage(format!(
            "--device is for an entry run in this process; {why} runs it on its own device"
        )));
    }
    let stop = Arc::new(AtomicBool::new(false));
    if model && in_process {
        crate::train::watch_interrupt(
            stop.clone(),
            "stopping the benchmark entry (interrupt again to abort)…",
        );
    } else if !model {
        crate::train::watch_interrupt(stop.clone(), "stopping the upload (interrupt again to abort)…");
    }
    let who = match who {
        Contestant::Model { model_id, max_images, conditions } => {
            Contestant::Model { model_id: model_id_of(&*s.inner.store, &model_id)?, max_images, conditions }
        }
        other => other,
    };
    let state = s.benchmarks.start_unless(&a.bench, who, a.name, &stop).map_err(api_error)?;
    if !model || !(a.wait || in_process) {
        out.record(&state);
        print::state(&state, out);
        return failure(state.status, state.error.clone(), state.hint.clone());
    }
    record_event(&state, "started", out);
    print::state(&state, out);
    if in_process {
        out.human(
            "no folo serve owns the data dir: the entry runs in this process until it ends (Ctrl+C stops it)",
        );
    }
    let first = s.benchmarks.entry(&state.benchmark_id, &state.entry_id).map_err(api_error)?;
    follow(&s, first, Some(&stop), out)
}

fn model_id_of(store: &dyn Store, arg: &str) -> Result<String, CliError> {
    let models = store.list_models().map_err(api_error)?;
    if models.iter().any(|m| m.id == arg) {
        return Ok(arg.to_string());
    }
    let named: Vec<&folo_api::Model> = models.iter().filter(|m| m.name == arg).collect();
    match named[..] {
        [m] => Ok(m.id.clone()),
        [] => {
            let names: Vec<&str> = models.iter().take(20).map(|m| m.name.as_str()).collect();
            let hint = match names.len() {
                0 => {
                    "there are no models: train one, or `folo weights pull NAME` for published weights".into()
                }
                n if n < models.len() => format!("models: {}, …", names.join(", ")),
                _ => format!("models: {}", names.join(", ")),
            };
            Err(not_found_err("model_not_found", format!("no model has the id or name '{arg}'")).hint(hint))
        }
        _ => {
            let ids: Vec<&str> = named.iter().map(|m| m.id.as_str()).collect();
            Err(usage(format!("{} models are named '{arg}': pass one's id ({})", ids.len(), ids.join(", "))))
        }
    }
}

fn follow(s: &Session, first: BenchEntry, stop: Option<&AtomicBool>, out: Out) -> Result<(), CliError> {
    let poll = if s.inner.local.is_some() { POLL_HERE } else { POLL_SERVER };
    let (id, entry_id, mut last, mut asked_stop) = (first.bench_id.clone(), first.id.clone(), None, false);
    let mut progress = |e: &BenchEntry| {
        let p = (e.progress.done, e.progress.total, e.progress.condition.clone(), e.progress.severity);
        if last.as_ref() != Some(&p) {
            out.record(
                &json!({ "event": "progress", "done": p.0, "total": p.1, "condition": p.2, "severity": p.3 }),
            );
            out.human(print::progress(e));
            last = Some(p);
        }
        if stop.is_some_and(|f| f.load(Ordering::Relaxed)) && !asked_stop {
            asked_stop = true;
            let _ = s.benchmarks.stop_entry(&id, &entry_id);
        }
        true
    };
    let end = if first.status.is_active() {
        progress(&first);
        s.benchmarks.follow(&first.bench_id, &first.id, poll, progress).map_err(api_error)?
    } else {
        first
    };
    let (status, error, hint) = (end.status, end.error.clone(), end.hint.clone());
    let state: BenchEntryState = s.benchmarks.state_of(end).map_err(api_error)?;
    record_event(&state, "finished", out);
    print::state(&state, out);
    failure(status, error, hint)
}

fn failure(status: BenchEntryStatus, error: Option<String>, hint: Option<String>) -> Result<(), CliError> {
    if status != BenchEntryStatus::Failed {
        return Ok(());
    }
    Err(rt_err("bench_entry_failed", error.unwrap_or_else(|| "the benchmark entry failed".into()))
        .hint(hint.unwrap_or_else(|| "see `folo bench status BENCH ENTRY`".into())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn a_plan_is_json_or_a_file_of_it() {
        let p = plan(r#"{"conditions":[{"condition":"haze","severities":[1,3]}]}"#).unwrap();
        assert_eq!((p.conditions[0].condition.as_str(), p.conditions[0].weight), ("haze", 1.0));
        let f = folo_test_support::TestFile::new("bench-plan", "plan.json");
        std::fs::write(&f, r#"{"conditions":[]}"#).unwrap();
        assert!(plan(f.to_str().unwrap()).unwrap().conditions.is_empty());
        assert_eq!(plan("{oops").unwrap_err().code, "usage");
        assert_eq!(plan(&Path::new("no").join("plan.json").to_string_lossy()).unwrap_err().code, "usage");
        for (raw, needle) in [
            (r#"{"conditions":[{"condition":"haze","severities":[2],"wieght":3}]}"#, "wieght"),
            (r#"{"condtions":[]}"#, "condtions"),
            (r#"{"conditions":[],"designed_by":{"agent":"claude","modle":"opus"}}"#, "modle"),
        ] {
            let err = plan(raw).unwrap_err();
            assert_eq!(err.code, "usage");
            assert!(err.message.contains(needle), "{}", err.message);
        }
    }

    #[test]
    fn run_entry_rejects_zero_max_images_before_opening_store_or_network() {
        let Command::Bench(cmd) = Cli::try_parse_from(
            "folo bench run bn_1 --model mdl_1 --max-images 0 --server http://127.0.0.1:9".split_whitespace(),
        )
        .unwrap()
        .command
        else {
            panic!()
        };
        let err = run(cmd, Out { json: true }).unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::Usage, "usage"));
        assert!(err.message.contains("--max-images"), "{}", err.message);
    }
}
