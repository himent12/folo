//! The MCP `ServerHandler`: tools, resources (with subscriptions), prompts, and logging on top of a [`Store`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use folo_server::Store;
use folo_server::store::MetricsQuery;
use rmcp::ErrorData as McpError;
use rmcp::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, GetPromptRequestParams,
    GetPromptResponse, Implementation, ListPromptsResult, ListResourceTemplatesResult, ListResourcesResult,
    ListToolsResult, PaginatedRequestParams, ProtocolVersion, ReadResourceRequestParams,
    ReadResourceResponse, ReadResourceResult, ResourceContents, ResourceUpdatedNotificationParam,
    ServerCapabilities, ServerConfig, SubscribeRequestParams, SubscriptionFilter, ToolsCapability,
    UnsubscribeRequestParams,
};
use rmcp::service::{RequestContext, RoleServer, SubscriptionContext};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::task::AbortHandle;

use crate::batch_cache::{BatchCache, BatchLookup, MAX_BATCH_BYTES, MAX_BATCHES};
use crate::confine::Confinement;
use crate::errors::Error;
use crate::paths::PathPolicy;
use crate::proxy::HttpStore;
use crate::resources::{self, FoloUri};
use crate::tools::{self, NotFoundTarget, Progress};
use crate::{Options, prompts};

/// The revisions this server implements and tests (docs/MCP.md).
pub static VERSIONS: [ProtocolVersion; 2] = [ProtocolVersion::V_2026_07_28, ProtocolVersion::V_2025_11_25];
/// The most often a subscribed resource is checked for changes, and poll period without live events.
pub const WATCH_INTERVAL: Duration = Duration::from_secs(1);
const SAFETY_POLL: u64 = 10;
const WORLD_RUN_RESOURCE_MAX_STEPS: usize = 200;
const WORLD_RUN_RESOURCE_MAX_EPOCHS: usize = 200;
const MAX_WORLD_RUN_RESOURCE_BYTES: usize = 256 * 1024;

/// Coordinates interactive world sessions opened by this MCP connection with shutdown cleanup.
#[derive(Default)]
pub(crate) struct WorldSessionTracker {
    pub(crate) shutting_down: bool,
    pub(crate) sessions: Vec<String>,
}

/// State shared by every request of the connection.
pub struct Inner {
    pub(crate) store: Arc<dyn Store>,
    pub(crate) proxy: Option<Arc<HttpStore>>,
    pub(crate) labels: crate::label::Labels,
    pub(crate) benchmarks: crate::bench::Benchmarks,
    pub(crate) mock: bool,
    pub(crate) opts: Options,
    pub(crate) paths: PathPolicy,
    pub(crate) confinement: Confinement,
    pub(crate) created_runs: Mutex<Vec<String>>,
    pub(crate) created_world_runs: Mutex<Vec<String>>,
    pub(crate) world_sessions: Arc<Mutex<WorldSessionTracker>>,
    pub(crate) batches: Mutex<BatchCache>,
    revisions: Mutex<HashMap<String, (u64, u64)>>,
    pub(crate) legacy_subs: Mutex<HashMap<String, AbortHandle>>,
}

impl Inner {
    /// Runs a store call on the blocking pool.
    pub async fn blocking<T: Send + 'static>(
        &self,
        f: impl FnOnce(&dyn Store) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || f(&*store)).await.map_err(tools::join)?
    }

    /// Records the fingerprint of a resource snapshot and returns its revision (bumped on every change).
    pub(crate) fn revision(&self, uri: &str, fingerprint: u64) -> u64 {
        let mut map = self.revisions.lock().unwrap();
        let entry = map.entry(uri.to_string()).or_insert((fingerprint, 1));
        if entry.0 != fingerprint {
            *entry = (fingerprint, entry.1 + 1);
        }
        entry.1
    }

    async fn fingerprint(&self, uri: &FoloUri) -> Option<u64> {
        let res = match uri.clone() {
            FoloUri::Run(id) => self
                .blocking(move |s| resources::run_snapshot(s, &id))
                .await
                .map(|snap| hash(&snap.to_string())),
            FoloUri::Metrics(id) | FoloUri::Epochs(id) => {
                self.blocking(move |s| {
                    let run = s.get_run(&id)?;
                    let m = s.run_metrics(&id, &MetricsQuery::every(u64::MAX))?;
                    Ok(hash(&(m.epochs.len(), format!("{:?}", run.status))))
                })
                .await
            }
            _ => return None,
        };
        let fp = res.ok()?;
        if matches!(uri, FoloUri::Run(_)) {
            self.revision(&uri.to_string(), fp);
        }
        Some(fp)
    }

    async fn watch<F, Fut>(self: Arc<Self>, uris: Vec<FoloUri>, mut notify: F)
    where
        F: FnMut(String) -> Fut,
        Fut: std::future::Future<Output = bool>,
    {
        let follow = follow_with(&uris, |id| self.blocking(move |s| s.subscribe(&id))).await;
        let (mut last, mut dirty) = (vec![None::<Option<u64>>; uris.len()], vec![true; uris.len()]);
        let mut tick = tokio::time::interval(WATCH_INTERVAL);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let (mut ticks, mut last_check) = (0u64, None::<tokio::time::Instant>);
        loop {
            if !dirty.contains(&true) {
                tokio::select! {
                    _ = tick.tick() => {
                        ticks += 1;
                        for (i, d) in dirty.iter_mut().enumerate() {
                            *d = !follow.streamed[i].load(Ordering::Relaxed) || ticks.is_multiple_of(SAFETY_POLL);
                        }
                    }
                    _ = follow.wake.notified() => {}
                }
            }
            if let Some(t) = last_check {
                tokio::time::sleep_until(t + WATCH_INTERVAL).await;
            }
            for (i, d) in dirty.iter_mut().enumerate() {
                *d |= follow.changed[i].swap(false, Ordering::Relaxed);
            }
            if !dirty.contains(&true) {
                continue;
            }
            last_check = Some(tokio::time::Instant::now());
            for (i, uri) in uris.iter().enumerate() {
                if !std::mem::take(&mut dirty[i]) || last[i] == Some(None) {
                    continue;
                }
                let fp = self.fingerprint(uri).await;
                let changed = last[i].is_some_and(|prev| prev != fp);
                last[i] = Some(fp);
                if changed && !notify(uri.to_string()).await {
                    return;
                }
            }
            if last.iter().all(|l| *l == Some(None)) {
                return;
            }
        }
    }
}

async fn follow_with<F, Fut>(uris: &[FoloUri], mut subscribe: F) -> Follow
where
    F: FnMut(String) -> Fut,
    Fut: std::future::Future<Output = Result<folo_server::store::Subscription, Error>>,
{
    let flags = || Arc::new(uris.iter().map(|_| AtomicBool::new(false)).collect::<Vec<_>>());
    let mut follow = Follow {
        wake: Arc::new(tokio::sync::Notify::new()),
        changed: flags(),
        streamed: flags(),
        tasks: Vec::new(),
    };
    for (i, uri) in uris.iter().enumerate() {
        let (FoloUri::Run(id) | FoloUri::Metrics(id) | FoloUri::Epochs(id)) = uri else { continue };
        let Ok(sub) = subscribe(id.clone()).await else { continue };
        follow.streamed[i].store(true, Ordering::Relaxed);
        let (wake, changed, streamed, mut events) =
            (follow.wake.clone(), follow.changed.clone(), follow.streamed.clone(), sub.events);
        follow.tasks.push(
            tokio::spawn(async move {
                loop {
                    let closed =
                        matches!(events.recv().await, Err(tokio::sync::broadcast::error::RecvError::Closed));
                    if closed {
                        streamed[i].store(false, Ordering::Relaxed);
                    }
                    changed[i].store(true, Ordering::Relaxed);
                    wake.notify_one();
                    if closed {
                        return;
                    }
                }
            })
            .abort_handle(),
        );
    }
    follow
}

struct Follow {
    wake: Arc<tokio::sync::Notify>,
    changed: Arc<Vec<AtomicBool>>,
    streamed: Arc<Vec<AtomicBool>>,
    tasks: Vec<AbortHandle>,
}
impl Drop for Follow {
    fn drop(&mut self) {
        self.tasks.iter().for_each(AbortHandle::abort);
    }
}

fn hash<T: Hash + ?Sized>(v: &T) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}

/// The FOLO MCP server. Cheap to clone.
#[derive(Clone)]
pub struct FoloMcp {
    pub(crate) inner: Arc<Inner>,
}

impl FoloMcp {
    /// A server over `store` (`proxy` is the same store when it forwards to `folo serve`).
    pub fn new(store: Arc<dyn Store>, proxy: Option<Arc<HttpStore>>, opts: Options) -> FoloMcp {
        let mock = proxy.is_none() && store.is_mock();
        let paths = PathPolicy { data_dir: opts.data_dir.clone(), confine: opts.confine };
        let (labels, benchmarks) = match &proxy {
            Some(http) => {
                (crate::label::Labels::Http(http.clone()), crate::bench::Benchmarks::Http(http.clone()))
            }
            None => {
                (crate::label::Labels::Store(store.clone()), crate::bench::Benchmarks::Store(store.clone()))
            }
        };
        FoloMcp {
            inner: Arc::new(Inner {
                store,
                confinement: Confinement::new(paths.clone(), proxy.clone()),
                proxy,
                labels,
                benchmarks,
                mock,
                opts,
                paths,
                created_runs: Mutex::new(Vec::new()),
                created_world_runs: Mutex::new(Vec::new()),
                world_sessions: Arc::new(Mutex::new(WorldSessionTracker::default())),
                batches: Mutex::new(BatchCache::new()),
                revisions: Mutex::new(HashMap::new()),
                legacy_subs: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// Stops active runs and closes interactive world sessions started by this session, and aborts any legacy subscriptions.
    pub async fn stop_session_runs(&self) {
        let ids = std::mem::take(&mut *self.inner.created_runs.lock().unwrap());
        if !ids.is_empty() {
            let _ = self
                .inner
                .blocking(move |s| {
                    for id in ids {
                        if s.get_run(&id).is_ok_and(|r| r.status.is_active()) {
                            match s.stop_run(&id) {
                                Ok(_) => tracing::info!(run = %id, "stopped run on disconnect"),
                                Err(e) => tracing::warn!(run = %id, "could not stop run: {e}"),
                            }
                        }
                    }
                    Ok(())
                })
                .await;
        }
        let world_runs =
            std::mem::take(&mut *self.inner.created_world_runs.lock().unwrap_or_else(|e| e.into_inner()));
        let world_sessions = {
            let mut tracker = self.inner.world_sessions.lock().unwrap_or_else(|e| e.into_inner());
            tracker.shutting_down = true;
            std::mem::take(&mut tracker.sessions)
        };
        if !world_runs.is_empty() || !world_sessions.is_empty() {
            let _ = self
                .inner
                .blocking(move |s| {
                    if let Ok(w) = s.worlds() {
                        for id in world_runs {
                            if w.get_run(&id).is_ok_and(|r| r.status.is_active()) {
                                match w.stop_run(&id) {
                                    Ok(_) => {
                                        tracing::info!(world_run = %id, "stopped world run on disconnect")
                                    }
                                    Err(e) => {
                                        tracing::warn!(world_run = %id, "could not stop world run: {e}")
                                    }
                                }
                            }
                        }
                        for id in world_sessions {
                            match w.delete_session(&id) {
                                Ok(()) => {
                                    tracing::info!(world_session = %id, "closed world session on disconnect")
                                }
                                Err(e) if e.body.code == "world_session_not_found" => {}
                                Err(e) => {
                                    tracing::warn!(world_session = %id, "could not close world session: {e}")
                                }
                            }
                        }
                    }
                    Ok(())
                })
                .await;
        }
        for (_, h) in self.inner.legacy_subs.lock().unwrap().drain() {
            h.abort();
        }
    }

    /// Embedded mode: [`Store::shutdown`]. Proxy mode leaves `folo serve` alone.
    pub async fn shutdown_store(&self) {
        if self.inner.proxy.is_none() {
            let store = self.inner.store.clone();
            let _ = tokio::task::spawn_blocking(move || store.shutdown()).await;
        }
    }

    async fn read_blocking<T: Send + 'static>(
        &self,
        uri: &str,
        target: Option<NotFoundTarget>,
        f: impl FnOnce(&dyn Store) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, McpError> {
        match self.inner.blocking(f).await {
            Ok(v) => Ok(v),
            Err(e) => {
                let e = crate::confine::map_denied(e);
                let e = match target {
                    Some(t) => self.inner.enrich_not_found(e, t).await,
                    None => e,
                };
                Err(resource_error(uri, e))
            }
        }
    }

    async fn read_json<T: Serialize + Send + 'static>(
        &self,
        uri: String,
        target: Option<NotFoundTarget>,
        f: impl FnOnce(&dyn Store) -> Result<T, Error> + Send + 'static,
    ) -> Result<ResourceContents, McpError> {
        let v = self.read_blocking(&uri, target, f).await?;
        Ok(json_resource(uri, serde_json::to_value(v).unwrap_or_default()))
    }

    async fn read_confined_ds<T: Send + 'static>(
        &self,
        uri: &str,
        id: String,
        f: impl FnOnce(&dyn Store, &str) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, McpError> {
        let c = self.inner.confinement.clone();
        self.read_blocking(uri, Some(NotFoundTarget::Dataset(id.clone())), move |s| {
            c.dataset(s, &id)?;
            f(s, &id)
        })
        .await
    }
}

fn tool_error(e: &Error) -> CallToolResult {
    let mut body = e.body.clone();
    body.message = tools::short(&body.message, 1000);
    body.hint = body.hint.map(|h| tools::short(&h, 500));
    CallToolResult::error(vec![ContentBlock::text(serde_json::to_string(&body).expect("errors serialize"))])
}

fn resource_error(uri: &str, e: Error) -> McpError {
    let e = crate::confine::map_denied(e);
    let data = Some(json!({ "uri": uri, "error": e.body }));
    if e.status == http::StatusCode::NOT_FOUND {
        let mut msg = format!("resource not found: {uri} ({})", e.body.message);
        if let Some(hint) = e.body.hint.as_deref()
            && let Some(idx) = hint.find("did you mean ")
        {
            msg.push_str("; ");
            msg.push_str(&hint[idx..]);
        }
        McpError::resource_not_found(msg, data)
    } else if e.status.is_client_error() {
        McpError::invalid_params(format!("reading {uri}: {}", e.body.message), data)
    } else {
        McpError::internal_error(format!("reading {uri}: {}", e.body.message), data)
    }
}

fn not_found(uri: &str) -> McpError {
    McpError::resource_not_found(format!("resource not found: {uri}"), Some(json!({ "uri": uri })))
}
fn json_resource(uri: String, mut v: Value) -> ResourceContents {
    folo_api::json::clean_floats(&mut v);
    ResourceContents::text(v.to_string(), uri).with_mime_type("application/json")
}
fn blob_resource(uri: String, bytes: &[u8], mime: &str) -> ResourceContents {
    ResourceContents::blob(base64::engine::general_purpose::STANDARD.encode(bytes), uri).with_mime_type(mime)
}

/// Tail-caps `metrics.steps` and `metrics.epochs` for `folo://world/runs/{id}` so long runs
/// stay within the MCP resource byte budget while reporting totals and truncation status.
pub(crate) fn capped_world_run_resource(
    run: folo_api::WorldRun,
    mut metrics: folo_api::WorldRunMetrics,
) -> Value {
    let steps_total = metrics.steps.len();
    let epochs_total = metrics.epochs.len();
    if metrics.steps.len() > WORLD_RUN_RESOURCE_MAX_STEPS {
        let drop = metrics.steps.len() - WORLD_RUN_RESOURCE_MAX_STEPS;
        metrics.steps.drain(..drop);
    }
    if metrics.epochs.len() > WORLD_RUN_RESOURCE_MAX_EPOCHS {
        let drop = metrics.epochs.len() - WORLD_RUN_RESOURCE_MAX_EPOCHS;
        metrics.epochs.drain(..drop);
    }
    let build = |r: &folo_api::WorldRun, m: &folo_api::WorldRunMetrics| {
        let truncated = m.steps.len() < steps_total || m.epochs.len() < epochs_total;
        json!({
            "run": r,
            "metrics": m,
            "metrics_total": { "steps": steps_total, "epochs": epochs_total },
            "metrics_truncated": truncated,
        })
    };
    let mut val = build(&run, &metrics);
    while serde_json::to_vec(&val).map_or(usize::MAX, |b| b.len()) > MAX_WORLD_RUN_RESOURCE_BYTES {
        if metrics.steps.len() > 1 {
            let cut = (metrics.steps.len() / 2).max(1);
            metrics.steps.drain(..cut);
        } else if metrics.epochs.len() > 1 {
            let cut = (metrics.epochs.len() / 2).max(1);
            metrics.epochs.drain(..cut);
        } else {
            break;
        }
        val = build(&run, &metrics);
    }
    val
}

fn instructions(read_only: bool) -> &'static str {
    if read_only {
        "FOLO (read-only mode): a fast YOLO-style object detector; mutating tools and mutating prompts are \
         disabled. Call folo_info first, then list_datasets / get_dataset, list_models, list_runs / \
         run_status (or subscribe to folo://runs/{run_id}), compare_runs, val and predict. Labeling jobs \
         can be inspected with list_label_jobs, label_status, list_label_images and view_label_image; use \
         the diagnose_run prompt to inspect a run. Errors are isError results whose text is \
         {code, message, hint}. Recipes: the folo://docs/AGENT_COOKBOOK resource."
    } else {
        "FOLO: a fast YOLO-style object detector. Call folo_info first, then list_datasets / \
         create_synthetic_dataset / register_dataset, train, run_status (or subscribe to \
         folo://runs/{run_id}), val and predict. Unlabeled images: create_label_job, start_labeling, \
         view_label_image to check the boxes, export_label_dataset (the label_folder prompt walks \
         through it). Errors are isError results whose text is \
         {code, message, hint}. Recipes: the folo://docs/AGENT_COOKBOOK resource."
    }
}

impl ServerHandler for FoloMcp {
    #[allow(deprecated)]
    fn get_info(&self) -> ServerConfig {
        let mut caps = ServerCapabilities::builder()
            .enable_logging()
            .enable_prompts()
            .enable_resources()
            .enable_resources_subscribe()
            .enable_tools()
            .build();
        let mut tools = ToolsCapability::default();
        tools.list_changed = Some(false);
        caps.tools = Some(tools);
        ServerConfig::new(caps)
            .with_protocol_version(ProtocolVersion::V_2025_11_25)
            .with_server_info(Implementation::new("folo", env!("CARGO_PKG_VERSION")))
            .with_instructions(instructions(self.inner.opts.read_only))
    }

    fn supported_protocol_versions(&self) -> Cow<'static, [ProtocolVersion]> {
        Cow::Borrowed(&VERSIONS)
    }

    #[allow(deprecated)]
    async fn set_level(
        &self,
        _: rmcp::model::SetLevelRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<(), McpError> {
        Ok(())
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(
            tools::listed(self.inner.opts.read_only).map(tools::ToolDef::tool).collect(),
        ))
    }

    fn get_tool(&self, name: &str) -> Option<rmcp::model::Tool> {
        tools::listed(self.inner.opts.read_only).find(|t| t.name == name).map(tools::ToolDef::tool)
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let Some(def) = tools::find(&request.name) else {
            let listed: Vec<&str> = tools::listed(self.inner.opts.read_only).map(|t| t.name).collect();
            let mut msg = format!("unknown tool: {}", tools::short(&request.name, 64));
            if let Some(s) = tools::closest_match(&request.name, &listed) {
                msg.push_str(&format!("; did you mean `{s}`?"));
            }
            return Err(McpError::invalid_params(msg, None));
        };
        let mut progress = Progress::new(context.peer.clone(), context.meta.get_progress_token());
        let result = match self.inner.call(def, request.arguments.unwrap_or_default(), &mut progress).await {
            Ok(o) => {
                let mut content = vec![ContentBlock::text(o.summary)];
                content.extend(o.links);
                let mut r = CallToolResult::success(content);
                r.structured_content = Some(o.value);
                r
            }
            Err(e) => {
                tracing::debug!(tool = def.name, code = %e.body.code, "tool error: {}", e.body.message);
                tool_error(&e)
            }
        };
        Ok(result.into())
    }

    async fn list_resources(
        &self,
        request: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        let c = self.inner.confinement.clone();
        let all = self
            .inner
            .blocking(move |s| resources::list(s, &|id| c.dataset(s, id).is_ok()))
            .await
            .map_err(|e| McpError::internal_error(e.body.message, None))?;
        let offset = match request.and_then(|r| r.cursor).as_deref() {
            None => 0,
            Some(c) => c
                .strip_prefix('o')
                .and_then(|n| n.parse::<usize>().ok())
                .ok_or_else(|| McpError::invalid_params(format!("invalid cursor `{c}`"), None))?,
        };
        let end = offset.saturating_add(resources::PAGE).min(all.len());
        let mut res = ListResourcesResult::with_all_items(all.get(offset..end).unwrap_or_default().to_vec());
        res.next_cursor = (end < all.len()).then(|| format!("o{end}"));
        Ok(res)
    }

    async fn list_resource_templates(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListResourceTemplatesResult, McpError> {
        Ok(ListResourceTemplatesResult::with_all_items(resources::templates()))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        let uri = request.uri;
        let parsed = FoloUri::parse(&uri).ok_or_else(|| not_found(&uri))?;
        let c = self.inner.confinement.clone();
        let contents = match parsed {
            FoloUri::Dataset(id) => {
                let d = self.read_confined_ds(&uri, id, |s, id| s.get_dataset(id)).await?;
                json_resource(uri, serde_json::to_value(d).unwrap_or_default())
            }
            FoloUri::Image(id, image_id, size) => {
                let img = self
                    .read_confined_ds(&uri, id, move |s, id| s.image(id, &image_id, size.thumb()))
                    .await?;
                blob_resource(uri, &img.bytes, img.content_type)
            }
            FoloUri::Estimate(id, fields) => {
                let est = self
                    .read_confined_ds(&uri, id, move |s, id| {
                        s.estimate_run(resources::estimate_config(id, &fields)?)
                    })
                    .await?;
                json_resource(uri, serde_json::to_value(est).unwrap_or_default())
            }
            FoloUri::Run(id) => {
                let mut snap = self
                    .read_blocking(&uri, Some(NotFoundTarget::Run(id.clone())), move |s| {
                        resources::run_snapshot(s, &id)
                    })
                    .await?;
                snap["revision"] = json!(self.inner.revision(&uri, hash(&snap.to_string())));
                json_resource(uri, snap)
            }
            FoloUri::Metrics(id) => {
                self.read_json(uri, Some(NotFoundTarget::Run(id.clone())), move |s| {
                    s.run_metrics(&id, &MetricsQuery::default())
                })
                .await?
            }
            FoloUri::Epochs(id) => {
                let m = self
                    .read_blocking(&uri, Some(NotFoundTarget::Run(id.clone())), move |s| {
                        s.run_metrics(&id, &MetricsQuery::every(u64::MAX))
                    })
                    .await?;
                json_resource(uri, json!({ "epochs": m.epochs, "last_step": m.steps.last() }))
            }
            FoloUri::Samples(id, epoch, tile) => {
                let jpeg = self
                    .read_blocking(&uri, Some(NotFoundTarget::Run(id.clone())), move |s| {
                        c.dataset(s, &s.get_run(&id)?.config.dataset_id)?;
                        crate::render::sample_grid(s, &id, epoch, tile)
                    })
                    .await?;
                blob_resource(uri, &jpeg, "image/jpeg")
            }
            FoloUri::Predictions(batch) => {
                match self.inner.batches.lock().unwrap_or_else(|e| e.into_inner()).lookup(&batch) {
                    BatchLookup::Found(v) => json_resource(uri, (*v).clone()),
                    BatchLookup::Evicted => {
                        return Err(McpError::resource_not_found(
                            format!(
                                "resource not found: {uri} (evicted from cache; at most {MAX_BATCHES} recent predict_batch results / {} MiB are kept)",
                                MAX_BATCH_BYTES / (1024 * 1024)
                            ),
                            Some(json!({ "uri": uri, "evicted": true })),
                        ));
                    }
                    BatchLookup::NotFound => return Err(not_found(&uri)),
                }
            }
            FoloUri::Doc(name) => {
                let text = resources::doc(&name).ok_or_else(|| {
                    let docs: Vec<&str> = resources::doc_names().collect();
                    match tools::closest_match(&name, &docs) {
                        Some(s) => McpError::resource_not_found(
                            format!("resource not found: {uri}; did you mean `folo://docs/{s}`?"),
                            Some(json!({ "uri": uri, "suggestion": format!("folo://docs/{s}") })),
                        ),
                        None => not_found(&uri),
                    }
                })?;
                ResourceContents::text(text, uri).with_mime_type("text/markdown")
            }
            FoloUri::Throughput => self.read_json(uri, None, |s| s.throughput()).await?,
            FoloUri::WorldEnvs => {
                self.read_json(uri, None, |s| Ok(folo_api::WorldEnvList { envs: s.worlds()?.list_envs()? }))
                    .await?
            }
            FoloUri::WorldDatasets => {
                let c = self.inner.confinement.clone();
                self.read_json(uri, None, move |s| {
                    let datasets = c.filter_world_datasets(s.worlds()?.list_datasets()?)?;
                    Ok(folo_api::WorldDatasetList { datasets })
                })
                .await?
            }
            FoloUri::WorldRuns => {
                self.read_json(uri, None, |s| Ok(folo_api::WorldRunList { runs: s.worlds()?.list_runs()? }))
                    .await?
            }
            FoloUri::WorldRun(id) => {
                self.read_json(uri, Some(NotFoundTarget::WorldRun(id.clone())), move |s| {
                    let w = s.worlds()?;
                    let run = w.get_run(&id)?;
                    let metrics = w.run_metrics(&id)?;
                    Ok(capped_world_run_resource(run, metrics))
                })
                .await?
            }
            FoloUri::WorldModels => {
                self.read_json(uri, None, |s| {
                    Ok(folo_api::WorldModelList { models: s.worlds()?.list_models()? })
                })
                .await?
            }
            FoloUri::WorldSessionFrame(id, key) => {
                let img =
                    self.read_blocking(&uri, None, move |s| s.worlds()?.session_frame(&id, &key)).await?;
                if img.bytes.len() > crate::proxy::MAX_WORLD_FRAME_RESOURCE_BYTES {
                    return Err(resource_error(
                        &uri,
                        Error::new(
                            http::StatusCode::PAYLOAD_TOO_LARGE,
                            "payload_too_large",
                            format!(
                                "world session frame is {} bytes, over the {}-byte MCP resource limit",
                                img.bytes.len(),
                                crate::proxy::MAX_WORLD_FRAME_RESOURCE_BYTES
                            ),
                        ),
                    ));
                }
                blob_resource(uri, &img.bytes, img.content_type)
            }
        };
        Ok(ReadResourceResult::new(vec![contents]).into())
    }

    async fn subscribe(
        &self,
        request: SubscribeRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<(), McpError> {
        let uri = request.uri;
        let parsed = FoloUri::parse(&uri).filter(FoloUri::subscribable).ok_or_else(|| {
            McpError::invalid_params(
                format!("{uri} is not subscribable (folo://runs/{{id}} and its /metrics are)"),
                None,
            )
        })?;
        if self.inner.fingerprint(&parsed).await.is_none() {
            return Err(not_found(&uri));
        }
        let peer = context.peer.clone();
        let task =
            tokio::spawn(self.inner.clone().watch(vec![parsed], move |uri| {
                let peer = peer.clone();
                async move {
                    peer.notify_resource_updated(ResourceUpdatedNotificationParam::new(uri)).await.is_ok()
                }
            }));
        if let Some(old) = self.inner.legacy_subs.lock().unwrap().insert(uri, task.abort_handle()) {
            old.abort();
        }
        Ok(())
    }

    async fn unsubscribe(
        &self,
        request: UnsubscribeRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<(), McpError> {
        if let Some(h) = self.inner.legacy_subs.lock().unwrap().remove(&request.uri) {
            h.abort();
        }
        Ok(())
    }

    fn accepted_subscription_filter(&self, requested: &SubscriptionFilter) -> Option<SubscriptionFilter> {
        let uris: Vec<String> = requested
            .resource_subscriptions
            .iter()
            .flatten()
            .filter(|u| FoloUri::parse(u).is_some_and(|p| p.subscribable()))
            .cloned()
            .collect();
        Some(SubscriptionFilter::builder().resource_subscriptions(uris).build())
    }

    async fn listen(&self, context: SubscriptionContext) -> Result<(), McpError> {
        let uris = context
            .accepted()
            .resource_subscriptions
            .iter()
            .flatten()
            .filter_map(|u| FoloUri::parse(u))
            .collect();
        let sink = context.sink().clone();
        let watch = self.inner.clone().watch(uris, move |uri| {
            let sink = sink.clone();
            async move { sink.notify_resource_updated(uri).await.is_ok() }
        });
        tokio::select! { _ = watch => context.cancelled().await, _ = context.cancelled() => {} }
        Ok(())
    }

    async fn list_prompts(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListPromptsResult, McpError> {
        Ok(ListPromptsResult::with_all_items(prompts::list(self.inner.opts.read_only)))
    }

    async fn get_prompt(
        &self,
        request: GetPromptRequestParams,
        _: RequestContext<RoleServer>,
    ) -> Result<GetPromptResponse, McpError> {
        prompts::get(&self.inner, request).await.map(Into::into)
    }

    async fn on_custom_request(
        &self,
        request: rmcp::model::CustomRequest,
        context: RequestContext<RoleServer>,
    ) -> Result<rmcp::model::CustomResult, McpError> {
        let v2026 = ProtocolVersion::V_2026_07_28.as_str();
        let legacy = context.protocol_version().as_ref().is_some_and(|v| v.as_str() < v2026)
            && !context.meta.protocol_version().as_ref().is_some_and(|v| v.as_str() >= v2026);
        let m = request.method.as_str();
        let known = matches!(
            m,
            "logging/setLevel"
                | "tools/list"
                | "tools/call"
                | "resources/list"
                | "resources/templates/list"
                | "resources/read"
                | "prompts/list"
                | "prompts/get"
        ) || (legacy
            && matches!(m, "initialize" | "ping" | "resources/subscribe" | "resources/unsubscribe"))
            || (!legacy && matches!(m, "server/discover" | "subscriptions/listen"));
        if known {
            Err(McpError::invalid_params(format!("invalid params for {m}"), None))
        } else {
            Err(McpError::new(rmcp::model::ErrorCode::METHOD_NOT_FOUND, request.method, None))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_server::MockStore;
    use folo_test_support::TestDir;

    fn test_server(store: Arc<dyn Store>, home: &TestDir, read_only: bool) -> FoloMcp {
        FoloMcp::new(
            store,
            None,
            Options {
                data_dir: home.to_path_buf(),
                read_only,
                confine: false,
                device: "cpu".into(),
                published_weights: None,
            },
        )
    }

    async fn wait_until(cond: impl Fn() -> bool, msg: &str) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !cond() {
            assert!(tokio::time::Instant::now() < deadline, "{msg}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn cancelled_setup_releases_its_event_streams() {
        let (tx, _) = tokio::sync::broadcast::channel::<folo_api::RunEvent>(4);
        let tx2 = tx.clone();
        let uris = vec![FoloUri::Run("a".into()), FoloUri::Run("b".into())];
        let setup = tokio::spawn(async move {
            follow_with(&uris, |id| {
                let events = tx2.subscribe();
                async move {
                    if id == "b" {
                        std::future::pending::<()>().await;
                    }
                    Ok(folo_server::store::Subscription {
                        initial: folo_api::StatusEvent::new(folo_api::RunStatus::Running, None),
                        events,
                    })
                }
            })
            .await
        });
        wait_until(|| tx.receiver_count() >= 2, "setup never subscribed").await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        setup.abort();
        assert!(setup.await.is_err_and(|e| e.is_cancelled()));
        wait_until(|| tx.receiver_count() == 0, "the first forwarder leaked").await;
    }

    #[tokio::test]
    async fn folo_info_reports_capabilities() {
        use folo_server::mock::MockTensorCores;
        for (tc, amp) in [(MockTensorCores::On, true), (MockTensorCores::None, false)] {
            let store = Arc::new(MockStore::new().with_tensor_cores(tc));
            let want = store.capabilities();
            let home = TestDir::new("mcp-info");
            let info = test_server(store, &home, false).inner.info().await.unwrap();
            assert_eq!((&info.capabilities, info.capabilities.as_ref().unwrap().amp.available), (&want, amp));
            assert!(serde_json::to_value(&info).unwrap()["capabilities"]["amp"].get("reason").is_some());
        }
    }

    #[tokio::test]
    async fn dropped_watchers_release_their_event_streams() {
        let (store, home) = (Arc::new(MockStore::new()), TestDir::new("mcp-watch"));
        let server = test_server(store.clone(), &home, false);
        let watch =
            tokio::spawn(server.inner.clone().watch(
                vec![FoloUri::Run("run_3c02".into()), FoloUri::Metrics("run_3c02".into())],
                |_| async { true },
            ));
        wait_until(|| store.hub_state("run_3c02").0 >= 2, "the watcher never subscribed").await;
        watch.abort();
        let _ = watch.await;
        wait_until(|| store.hub_state("run_3c02").0 == 0, "event streams leaked").await;
    }

    #[test]
    fn get_info_instructions_only_advertise_available_tools_and_prompts() {
        use std::collections::HashSet;
        let all_tools: HashSet<&str> = tools::TOOLS.iter().map(|t| t.name).collect();
        let all_prompts: Vec<String> = prompts::list(false).into_iter().map(|p| p.name).collect();
        let all_prompts_set: HashSet<&str> = all_prompts.iter().map(String::as_str).collect();
        let home = TestDir::new("mcp-info-instructions");
        for read_only in [false, true] {
            let text = test_server(Arc::new(MockStore::new()), &home, read_only)
                .get_info()
                .instructions
                .expect("instructions");
            let listed_tools: HashSet<&str> = tools::listed(read_only).map(|t| t.name).collect();
            let listed_prompts: Vec<String> = prompts::list(read_only).into_iter().map(|p| p.name).collect();
            let listed_prompts_set: HashSet<&str> = listed_prompts.iter().map(String::as_str).collect();
            let (mut n_tools, mut n_prompts) = (0usize, 0usize);
            for tok in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                if all_tools.contains(tok) {
                    assert!(listed_tools.contains(tok));
                    n_tools += 1;
                }
                if all_prompts_set.contains(tok) {
                    assert!(listed_prompts_set.contains(tok));
                    n_prompts += 1;
                }
            }
            let (a, b) = if read_only { ("read-only", "diagnose_run") } else { ("train", "label_folder") };
            assert!(n_tools > 0 && n_prompts > 0 && text.contains(a) && text.contains(b), "{text}");
        }
    }
}
