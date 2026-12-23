//! Proxy mode (`folo mcp --server http://127.0.0.1:7878`): a [`Store`] forwarding to a running `folo serve`
//! over docs/API.md via [`folo_client::Client`].

use std::fmt::{Display, Write as _};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use folo_api::{
    CloudConnection, CloudConnectionList, CloudInstance, CloudInstanceList, CloudOfferList, CloudProvider,
    CloudProviderList, ConnectCloud, Dataset, DatasetList, ExportResult, ExportSpec,
    FEATURE_EXPORT_ONNX_SWITCHES, FEATURE_INFERENCE_PRESETS, FEATURE_INFERENCE_PROFILE, FEATURE_WORLD_MODELS,
    GpuInfo, Health, ImagePage, InferenceProfileReport, InferenceProfileRequest, IssuePage, Model, ModelEval,
    ModelList, PredictRequest, PredictResponse, QueueAction, QueueRequest, RegisterDataset, Run, RunEstimate,
    RunList, RunLogs, RunMetrics, RunSamples, SyntheticDataset, SystemInfo, SystemResponse, ThroughputTable,
    TrainConfig, ValReport, ValRequest,
};
use folo_client::{Client, encode};
use folo_server::store::{
    AutoBatchOptions, CloudPreemptionStatus, DynamicAxes, FEATURE_CLOUD_SPOT_RESUME,
    FEATURE_EXPORT_DYNAMIC_AXES, FEATURE_FOLO2_ARCH, FEATURE_PREDICT_OPTIONS, FEATURE_THRESHOLD_CALIBRATION,
    FEATURE_TRAIN_AUTO_BATCH, FEATURE_VAL_DIAGNOSTICS, ImageData, ImageQuery, InferenceSpec, IssueQuery,
    LogsQuery, MetricsQuery, PredictInput, PredictSource, QueueMove, RunOptions, Store, Subscription,
    ThresholdCalibration, ValDiagConfig, ValDiagnostics, ValExtended, check_arch_override,
    check_auto_batch_options, check_export_axes, check_inference_spec, check_max_preempt_retries,
    check_profile_request, check_val_diag_config, check_val_inference_spec,
};
use http::{HeaderMap, StatusCode};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::errors::{Error, not_implemented};

#[path = "proxy_wire.rs"]
pub(super) mod wire;
use wire::{multipart, static_content_type};

macro_rules! forward_store {
    () => {};
    (get_field $fn:ident() -> $ret:ty => $wrap:ident ($path:literal).$field:ident; $($rest:tt)*) => {
        fn $fn(&self) -> Result<$ret, Error> { Ok(self.get::<$wrap>($path)?.$field) }
        forward_store! { $($rest)* }
    };
    (get $fn:ident() -> $ret:ty => $path:literal; $($rest:tt)*) => {
        fn $fn(&self) -> Result<$ret, Error> { self.get($path) }
        forward_store! { $($rest)* }
    };
    (post $fn:ident($arg:ty) -> $ret:ty => $path:literal; $($rest:tt)*) => {
        fn $fn(&self, req: $arg) -> Result<$ret, Error> { self.post($path, &req) }
        forward_store! { $($rest)* }
    };
    (get_seg $fn:ident($kind:literal, $pre:literal, $suf:literal) -> $ret:ty; $($rest:tt)*) => {
        fn $fn(&self, id: &str) -> Result<$ret, Error> { self.get(&seg($kind, $pre, id, $suf)?) }
        forward_store! { $($rest)* }
    };
    (post_seg $fn:ident($kind:literal, $pre:literal, $suf:literal, $arg:ty) -> $ret:ty; $($rest:tt)*) => {
        fn $fn(&self, id: &str, req: $arg) -> Result<$ret, Error> { self.post(&seg($kind, $pre, id, $suf)?, &req) }
        forward_store! { $($rest)* }
    };
    (post_empty_seg $fn:ident($kind:literal, $pre:literal, $suf:literal) -> $ret:ty; $($rest:tt)*) => {
        fn $fn(&self, id: &str) -> Result<$ret, Error> { self.post_empty(&seg($kind, $pre, id, $suf)?) }
        forward_store! { $($rest)* }
    };
    (delete_seg $fn:ident($kind:literal, $pre:literal, $suf:literal); $($rest:tt)*) => {
        fn $fn(&self, id: &str) -> Result<(), Error> { self.delete_req(&seg($kind, $pre, id, $suf)?) }
        forward_store! { $($rest)* }
    };
    (delete_json_seg $fn:ident($kind:literal, $pre:literal, $suf:literal) -> $ret:ty; $($rest:tt)*) => {
        fn $fn(&self, id: &str) -> Result<$ret, Error> { self.client.delete_json(&seg($kind, $pre, id, $suf)?).map_err(store_error) }
        forward_store! { $($rest)* }
    };
}

#[path = "proxy_world.rs"]
mod world;
pub(crate) use world::MAX_WORLD_FRAME_RESOURCE_BYTES;

const UNREACHABLE_HINT: &str = "is `folo serve` running there? start it, or run `folo mcp` without --server";

type Feat = (&'static str, &'static str, &'static str);
macro_rules! feats { ($($name:ident = ($feat:expr, $what:expr, $hint:expr);)*) => { $(const $name: Feat = ($feat, $what, $hint);)* }; }
feats! {
    F_SWARM = (folo_api::FEATURE_COLAB_SWARM, "distributed Colab training (`compute.swarm_size`)", "update folo serve to a version with Colab swarm support");
    F_ONNX = (FEATURE_EXPORT_ONNX_SWITCHES, "the ONNX switches (decode, dynamic, half)", "update folo serve, or export without the switches and use `folo export --format onnx`");
    F_AXES = (FEATURE_EXPORT_DYNAMIC_AXES, "independent ONNX dynamic axes (`dynamic_batch` / `dynamic_hw`)", "update folo serve, or export with `dynamic: true` / `folo export --format onnx`");
    F_AUTO_BATCH = (FEATURE_TRAIN_AUTO_BATCH, "GPU VRAM auto-batch (`batch: \"auto\"` / `auto_batch`)", "update folo serve, or pass an explicit integer `batch`");
    F_AUTO_BATCH_RESUME = (FEATURE_TRAIN_AUTO_BATCH, F_AUTO_BATCH.1, "update folo serve, or omit auto-batch fields when resuming");
    F_FOLO2 = (FEATURE_FOLO2_ARCH, "FOLO v2-Iso architectures (`folo2-*`)", "update folo serve, or use a `folo-n..folo-x` architecture");
    F_FOLO2_RESUME = (FEATURE_FOLO2_ARCH, F_FOLO2.1, "update folo serve, or omit `arch` when resuming");
    F_SPOT = (FEATURE_CLOUD_SPOT_RESUME, "per-run spot-preemption retries (`max_preempt_retries`)", "update folo serve, or omit `max_preempt_retries`");
    F_SPOT_RESUME = (FEATURE_CLOUD_SPOT_RESUME, F_SPOT.1, "update folo serve, or omit `max_preempt_retries` when resuming");
    F_PREDICT_OPTS = (FEATURE_PREDICT_OPTIONS, "SAHI tiling (`tile`) or TTA (`tta`)", "update folo serve, or run without `tile` / `tta`");
    F_THRESHOLDS = (FEATURE_THRESHOLD_CALIBRATION, "per-class threshold calibration (`per_class_conf` / `thresholds_path`)", "update folo serve, or run without `thresholds_path` / `per_class_conf`");
    F_VAL_DIAG = (FEATURE_VAL_DIAGNOSTICS, "validation error diagnostics (`diagnostics` / `worst`)", "update folo serve, or run `val` without `diagnostics` / `worst`");
    F_INFERENCE_PRESETS = (FEATURE_INFERENCE_PRESETS, "inference presets and post-processing overrides (`preset`, `rect`, `refine_edges`, `fusion`, `score`, `nms_kind`, `iou_alpha`)", "update folo serve, or omit preset and post-processing override fields");
    F_INFERENCE_PROFILE = (FEATURE_INFERENCE_PROFILE, "model preset profiling (`profile_model`)", "update folo serve to a build that advertises `inference_profile`");
}

#[derive(Default)]
struct ProbeState {
    generation: u64,
    mock: Option<bool>,
    features: Option<Vec<String>>,
    data_dir: Option<Option<String>>,
    features_in_flight: bool,
    #[cfg(test)]
    waiters: usize,
}

#[derive(Default)]
struct SharedProbe {
    state: Mutex<ProbeState>,
    ready: Condvar,
}

impl SharedProbe {
    fn lock(&self) -> MutexGuard<'_, ProbeState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn commit(&self, start_gen: u64, f: impl FnOnce(&mut ProbeState)) {
        let mut s = self.lock();
        if s.generation == start_gen {
            f(&mut s);
        }
    }
}

struct InFlightGuard<'a>(&'a SharedProbe);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.lock().features_in_flight = false;
        self.0.ready.notify_all();
    }
}

#[derive(serde::Deserialize)]
struct WireModel {
    #[serde(flatten)]
    model: Model,
    #[serde(default)]
    arch_name: Option<String>,
}

/// A [`Store`] backed by a `folo serve` HTTP API.
pub struct HttpStore {
    client: Client,
    deadline: Option<Instant>,
    probe: Arc<SharedProbe>,
}

/// Maps a client error to a tool error; unreachable servers report `502 server_unreachable`.
pub(crate) fn store_error(e: folo_client::Error) -> Error {
    match e.status {
        Some(status) => Error { status, body: e.error },
        None => {
            Error::new(StatusCode::BAD_GATEWAY, "server_unreachable", e.error.message).hint(UNREACHABLE_HINT)
        }
    }
}

/// Rejects an empty or dot-only (`"."` / `".."`) URL path segment with `<kind>_not_found`.
pub(crate) fn check_segment(kind: &str, id: &str) -> Result<(), Error> {
    if id.is_empty() || matches!(id, "." | "..") { Err(Error::not_found(kind, id)) } else { Ok(()) }
}

pub(super) fn seg(kind: &str, prefix: &str, id: &str, suffix: &str) -> Result<String, Error> {
    check_segment(kind, id)?;
    Ok(format!("{prefix}/{}{suffix}", encode(id)))
}

pub(super) fn seg2(
    k1: &str,
    pre: &str,
    id1: &str,
    mid: &str,
    k2: &str,
    id2: &str,
    suf: &str,
) -> Result<String, Error> {
    check_segment(k1, id1)?;
    check_segment(k2, id2)?;
    Ok(format!("{pre}/{}{mid}/{}{suf}", encode(id1), encode(id2)))
}

pub(super) fn push_opt(path: &mut String, key: &str, val: Option<impl Display>) {
    if let Some(v) = val {
        let _ = write!(path, "&{key}={v}");
    }
}

pub(super) fn header_str(headers: &HeaderMap, name: impl http::header::AsHeaderName) -> Option<&str> {
    headers.get(name).and_then(|v| v.to_str().ok()).filter(|v| !v.is_empty())
}

fn to_json<T: Serialize>(v: &T) -> Result<Value, Error> {
    serde_json::to_value(v).map_err(|e| Error::internal(e.to_string()))
}

impl HttpStore {
    /// A store forwarding to `base`, sending `token` when set.
    pub fn new(base: &str, token: Option<&str>) -> HttpStore {
        Self::with_tls_ca(base, token, None)
    }

    /// [`HttpStore::new`] optionally trusting the validated CA bundle `tls_ca`.
    pub fn with_tls_ca(base: &str, token: Option<&str>, tls_ca: Option<&folo_client::TlsCa>) -> HttpStore {
        let client = match tls_ca {
            Some(ca) => Client::with_tls_ca(base, Duration::from_secs(5), Duration::from_secs(600), ca),
            None => Client::new(base),
        };
        HttpStore {
            client: client.token(token.unwrap_or_default()),
            deadline: None,
            probe: Arc::new(SharedProbe::default()),
        }
    }

    /// The server's base URL.
    pub fn base(&self) -> &str {
        self.client.base()
    }

    /// This store with every request ending by `deadline`, sharing the cached capability probe.
    pub fn until(&self, deadline: Instant) -> HttpStore {
        let effective = self.deadline.map_or(deadline, |d| d.min(deadline));
        HttpStore {
            client: self.client.until(effective),
            deadline: Some(effective),
            probe: Arc::clone(&self.probe),
        }
    }

    /// The underlying HTTP client (used by `crate::label` and `crate::bench`).
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Clears the cached `/api/health` and feature probe; in-flight probes will not repopulate it.
    pub fn clear_probe_cache(&self) {
        let mut s = self.probe.lock();
        s.generation = s.generation.wrapping_add(1);
        (s.mock, s.features, s.data_dir) = (None, None, None);
        self.probe.ready.notify_all();
    }

    #[cfg(test)]
    pub(crate) fn assume_features(self, features: Vec<String>) -> HttpStore {
        self.probe.lock().features = Some(features);
        self
    }

    #[cfg(test)]
    pub(crate) fn assume_data_dir(self, data_dir: Option<String>) -> HttpStore {
        self.probe.lock().data_dir = Some(data_dir);
        self
    }

    /// The server's `data_dir` from `GET /api/system`, cached once on success.
    pub(crate) fn remote_data_dir(&self) -> Result<Option<String>, Error> {
        let start_gen = {
            let s = self.probe.lock();
            if let Some(dir) = &s.data_dir {
                return Ok(dir.clone());
            }
            s.generation
        };
        let dir = self.system()?.data_dir;
        self.probe.commit(start_gen, |s| s.data_dir = Some(dir.clone()));
        Ok(dir)
    }

    fn probe_health(&self) -> Result<Health, Error> {
        let start_gen = self.probe.lock().generation;
        let health: Health = self.get("/health")?;
        self.probe.commit(start_gen, |s| {
            s.mock = Some(health.mock);
            if !health.features.is_empty() && s.features.is_none() {
                s.features = Some(health.features.clone());
            }
        });
        Ok(health)
    }

    /// Whether the server lists `feature` (single-flight cached across [`Self::until`] clones).
    pub fn has_feature(&self, feature: &str) -> Result<bool, Error> {
        let start_gen = {
            let mut s = self.probe.lock();
            loop {
                if let Some(features) = &s.features {
                    return Ok(features.iter().any(|f| f == feature));
                }
                if !s.features_in_flight {
                    s.features_in_flight = true;
                    break s.generation;
                }
                let timeout = self
                    .deadline
                    .map(|d| {
                        d.checked_duration_since(Instant::now()).ok_or_else(|| {
                            Error::new(
                                StatusCode::BAD_GATEWAY,
                                "server_unreachable",
                                format!("timed out waiting for capability probe of {}", self.base()),
                            )
                            .hint(UNREACHABLE_HINT)
                        })
                    })
                    .transpose()?;
                #[cfg(test)]
                {
                    s.waiters += 1;
                }
                s = match timeout {
                    Some(rem) => self.probe.ready.wait_timeout(s, rem).unwrap_or_else(|e| e.into_inner()).0,
                    None => self.probe.ready.wait(s).unwrap_or_else(|e| e.into_inner()),
                };
                #[cfg(test)]
                {
                    s.waiters -= 1;
                }
            }
        };
        let _in_flight = InFlightGuard(&self.probe);
        let health: Health = self.get("/health")?;
        let features = if !health.features.is_empty() {
            health.features
        } else {
            self.probe.commit(start_gen, |s| s.mock = Some(health.mock));
            self.system()?.features
        };
        self.probe.commit(start_gen, |s| {
            s.mock = Some(health.mock);
            s.features.get_or_insert_with(|| features.clone());
        });
        Ok(features.iter().any(|f| f == feature))
    }

    /// `GET /api/system` of the server.
    pub fn system(&self) -> Result<SystemResponse, Error> {
        self.get("/system")
    }

    /// `GET /api/system` of the server, including additive `cpu_simd` when present.
    pub fn system_with_simd(&self) -> Result<(SystemResponse, Option<folo_server::system::CpuSimd>), Error> {
        wire::get_with_additive(&self.client, "/system", "cpu_simd")
    }

    fn need(&self, (feature, what, hint): Feat) -> Result<(), Error> {
        if self.has_feature(feature)? {
            return Ok(());
        }
        Err(Error::new(
            StatusCode::NOT_IMPLEMENTED,
            "not_implemented",
            format!("the folo serve at {} is too old for {what}", self.base()),
        )
        .hint(hint))
    }

    pub(crate) fn get<T: DeserializeOwned>(&self, path: &str) -> Result<T, Error> {
        self.client.get(path).map_err(store_error)
    }
    pub(crate) fn post<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> Result<T, Error> {
        self.client.post(path, body).map_err(store_error)
    }
    pub(crate) fn post_empty<T: DeserializeOwned>(&self, path: &str) -> Result<T, Error> {
        self.client.post_empty(path).map_err(store_error)
    }
    pub(crate) fn delete_req(&self, path: &str) -> Result<(), Error> {
        self.client.delete(path).map_err(store_error)
    }
    pub(crate) fn put_json<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T, Error> {
        self.client.put_json(path, body).map_err(store_error)
    }

    fn post_run_with_options<T: DeserializeOwned>(
        &self,
        path: &str,
        mut config: TrainConfig,
        mut options: RunOptions,
        with_spot: bool,
    ) -> Result<T, Error> {
        check_auto_batch_options(&options.auto_batch)?;
        if config.compute.as_ref().is_some_and(|c| c.swarm_size > 1) {
            self.need(F_SWARM)?;
        }
        if with_spot {
            check_max_preempt_retries(options.max_preempt_retries, config.compute.is_some())?;
        }
        if let Some(parsed) = check_arch_override(options.arch.as_deref())? {
            config.arch = parsed;
            if !options.arch.as_deref().is_some_and(|a| a.starts_with("folo2-")) {
                options.arch = None;
            }
        }
        if options.is_default() {
            return self.post(path, &config);
        }
        if options.auto_batch.enabled {
            self.need(F_AUTO_BATCH)?;
        }
        if options.arch.is_some() {
            self.need(F_FOLO2)?;
        }
        if with_spot && options.max_preempt_retries.is_some() {
            self.need(F_SPOT)?;
        }
        let mut body = to_json(&config)?;
        if let Some(arch) = options.arch {
            body["arch"] = json!(arch);
        }
        if options.auto_batch.enabled {
            body["auto_batch"] = json!(true);
            if let Some(target) = options.auto_batch.target_utilization {
                body["auto_batch_target"] = json!(target);
            }
        }
        if with_spot && let Some(retries) = options.max_preempt_retries {
            body["max_preempt_retries"] = json!(retries);
        }
        self.post(path, &body)
    }
}

impl Store for HttpStore {
    forward_store! {
        get_field list_datasets() -> Vec<Dataset> => DatasetList("/datasets").datasets;
        get_field list_models() -> Vec<Model> => ModelList("/models").models;
        get_field list_runs() -> Vec<Run> => RunList("/runs").runs;
        get_field cloud_providers() -> Vec<CloudProvider> => CloudProviderList("/cloud/providers").providers;
        get_field cloud_connections() -> Vec<CloudConnection> => CloudConnectionList("/cloud/connections").connections;
        get_field cloud_instances() -> Vec<CloudInstance> => CloudInstanceList("/cloud/instances").instances;
        get throughput() -> ThroughputTable => "/system/throughput";
        post register_dataset(RegisterDataset) -> Dataset => "/datasets";
        post create_synthetic(SyntheticDataset) -> Dataset => "/datasets/synthetic";
        post val(ValRequest) -> ValReport => "/val";
        post connect_cloud(ConnectCloud) -> CloudConnection => "/cloud/connections";
        get_seg get_dataset("dataset", "/datasets", "") -> Dataset;
        get_seg get_model("model", "/models", "") -> Model;
        get_seg model_eval("model", "/models", "/eval") -> ModelEval;
        get_seg get_run("run", "/runs", "") -> Run;
        post_empty_seg stop_run("run", "/runs", "/stop") -> Run;
        post_empty_seg check_cloud("connection", "/cloud/connections", "/check") -> CloudConnection;
        delete_seg delete_dataset("dataset", "/datasets", "");
        delete_seg delete_dataset_files("dataset", "/datasets", "?files=true");
        delete_seg delete_run("run", "/runs", "");
        delete_seg disconnect_cloud("connection", "/cloud/connections", "");
        delete_json_seg terminate_instance("instance", "/cloud/instances", "") -> CloudInstance;
    }

    fn is_mock(&self) -> bool {
        let cached = self.probe.lock().mock;
        cached.unwrap_or_else(|| self.probe_health().map(|h| h.mock).unwrap_or(false))
    }

    fn gpus(&self) -> Vec<GpuInfo> {
        self.get::<SystemInfo>("/system").map(|s| s.gpus).unwrap_or_default()
    }

    fn register_dataset_tracked(&self, req: RegisterDataset) -> Result<(Dataset, Option<String>), Error> {
        let (headers, ds) = self.client.post_with_headers("/datasets", &req).map_err(store_error)?;
        Ok((ds, header_str(&headers, "x-folo-dataset-rollback").map(str::to_string)))
    }

    fn list_images(&self, id: &str, q: &ImageQuery) -> Result<ImagePage, Error> {
        let mut path = seg(
            "dataset",
            "/datasets",
            id,
            &format!("/images?offset={}&limit={}", q.offset, q.limit.min(1000)),
        )?;
        push_opt(&mut path, "split", q.split.map(folo_api::Split::as_str));
        push_opt(&mut path, "class", q.class);
        self.get(&path)
    }

    fn list_issues(&self, id: &str, q: &IssueQuery) -> Result<IssuePage, Error> {
        let mut path = seg(
            "dataset",
            "/datasets",
            id,
            &format!("/issues?offset={}&limit={}", q.offset, q.limit.min(1000)),
        )?;
        push_opt(&mut path, "kind", q.kind.as_deref().map(encode));
        push_opt(&mut path, "severity", q.severity.map(folo_api::IssueSeverity::as_str));
        self.get(&path)
    }

    fn image(&self, id: &str, image_id: &str, thumb: Option<u32>) -> Result<ImageData, Error> {
        let q = thumb.map_or(String::new(), |t| format!("?thumb={t}"));
        let path = seg2("dataset", "/datasets", id, "/images", "image", image_id, &q)?;
        let (headers, bytes) = self.client.get_bytes(&path).map_err(store_error)?;
        Ok(ImageData {
            content_type: static_content_type(header_str(&headers, http::header::CONTENT_TYPE).unwrap_or("")),
            bytes,
            immutable: false,
        })
    }

    fn delete_dataset_if_unused(&self, id: &str, token: &str) -> Result<(), Error> {
        self.delete_req(&seg("dataset", "/datasets", id, &format!("?rollback={}", encode(token)))?)
    }

    fn list_models_with_arch(&self) -> Result<Vec<(Model, String)>, Error> {
        #[derive(serde::Deserialize)]
        struct WireModelList {
            models: Vec<WireModel>,
        }
        Ok(self
            .get::<WireModelList>("/models")?
            .models
            .into_iter()
            .map(|m| {
                let arch =
                    m.arch_name.filter(|s| !s.is_empty()).unwrap_or_else(|| m.model.arch.as_str().into());
                (m.model, arch)
            })
            .collect())
    }

    fn model_arch(&self, id: &str) -> Result<String, Error> {
        let (headers, wire) = self
            .client
            .get_with_headers::<WireModel>(&seg("model", "/models", id, "")?)
            .map_err(store_error)?;
        if let Some(arch) = header_str(&headers, "x-folo-arch") {
            return Ok(arch.to_string());
        }
        if let Some(arch) = wire.arch_name.filter(|s| !s.is_empty()) {
            return Ok(arch);
        }
        if self.has_feature(FEATURE_FOLO2_ARCH)? || self.is_mock() {
            return Ok(wire.model.arch.as_str().to_string());
        }
        wire::probe_weights_arch(&self.client, self.base(), id)
    }

    fn export_model(&self, id: &str, spec: ExportSpec) -> Result<ExportResult, Error> {
        folo_server::store::check_export(&spec)?;
        let path = seg("model", "/models", id, "/export")?;
        if spec.onnx.any() {
            self.need(F_ONNX)?;
        }
        self.post(&path, &spec)
    }

    fn export_model_with_axes(
        &self,
        id: &str,
        mut spec: ExportSpec,
        axes: DynamicAxes,
    ) -> Result<ExportResult, Error> {
        check_export_axes(&spec, axes)?;
        let path = seg("model", "/models", id, "/export")?;
        if axes.batch == axes.hw {
            spec.onnx.dynamic = axes.batch;
            return self.export_model(id, spec);
        }
        self.need(F_AXES)?;
        if spec.onnx.decode || spec.onnx.half {
            self.need(F_ONNX)?;
        }
        let mut body = to_json(&spec)?;
        (body["dynamic_batch"], body["dynamic_hw"]) = (json!(axes.batch), json!(axes.hw));
        self.post(&path, &body)
    }

    fn create_run_with_auto_batch(
        &self,
        config: TrainConfig,
        auto_batch: AutoBatchOptions,
    ) -> Result<Run, Error> {
        self.create_run_with_options(config, RunOptions { auto_batch, arch: None, max_preempt_retries: None })
    }

    fn create_run(&self, config: TrainConfig) -> Result<Run, Error> {
        self.create_run_with_options(config, RunOptions::default())
    }

    fn estimate_run(&self, config: TrainConfig) -> Result<RunEstimate, Error> {
        self.estimate_run_with_options(config, RunOptions::default())
    }

    fn create_run_with_options(&self, config: TrainConfig, options: RunOptions) -> Result<Run, Error> {
        self.post_run_with_options("/runs", config, options, true)
    }

    fn resume_run(&self, id: &str, fields: &serde_json::Map<String, Value>) -> Result<Run, Error> {
        if fields.get("compute").and_then(|c| c.get("swarm_size")).is_some_and(|v| v.as_u64() != Some(1)) {
            self.need(F_SWARM)?;
        }
        let wants_ab =
            fields.get("batch").and_then(Value::as_str).is_some_and(|s| s.eq_ignore_ascii_case("auto"))
                || ["auto_batch", "auto_batch_target"]
                    .iter()
                    .any(|k| fields.get(*k).is_some_and(|v| !v.is_null()));
        if wants_ab {
            self.need(F_AUTO_BATCH_RESUME)?;
        }
        let strip_null_spot = match fields.get("max_preempt_retries") {
            Some(v) if v.is_null() => !self.has_feature(FEATURE_CLOUD_SPOT_RESUME)?,
            Some(_) => {
                self.need(F_SPOT_RESUME)?;
                false
            }
            None => false,
        };
        if let Some(s) = fields.get("arch").and_then(Value::as_str) {
            check_arch_override(Some(s))?;
            if s.starts_with("folo2-") {
                self.need(F_FOLO2_RESUME)?;
            }
        }
        let mut body = fields.clone();
        for key in ["auto_batch", "auto_batch_target"] {
            if body.get(key).is_some_and(Value::is_null) {
                body.remove(key);
            }
        }
        if strip_null_spot {
            body.remove("max_preempt_retries");
        }
        body.insert("resume_run_id".into(), id.into());
        self.post("/runs", &Value::Object(body))
    }

    fn get_run_with_preemption(&self, id: &str) -> Result<(Run, Option<CloudPreemptionStatus>), Error> {
        wire::get_with_additive(&self.client, &seg("run", "/runs", id, "")?, "cloud_preemption")
    }

    fn move_run(&self, id: &str, mv: QueueMove) -> Result<Run, Error> {
        let body = match mv {
            QueueMove::To(p) => QueueRequest { action: None, position: Some(p) },
            QueueMove::Top => QueueRequest { action: Some(QueueAction::Top), position: None },
            QueueMove::Up => QueueRequest { action: Some(QueueAction::Up), position: None },
            QueueMove::Down => QueueRequest { action: Some(QueueAction::Down), position: None },
            QueueMove::Bottom => QueueRequest { action: Some(QueueAction::Bottom), position: None },
            QueueMove::Start => QueueRequest { action: Some(QueueAction::Start), position: None },
        };
        self.post(&seg("run", "/runs", id, "/queue")?, &body)
    }

    fn run_metrics(&self, id: &str, q: &MetricsQuery) -> Result<RunMetrics, Error> {
        let mut path = seg("run", "/runs", id, &format!("/metrics?every={}", q.every.max(1)))?;
        push_opt(&mut path, "after_step", q.after_step);
        push_opt(&mut path, "after_epoch", q.after_epoch);
        self.get(&path)
    }

    fn run_samples(&self, id: &str, epoch: Option<u32>) -> Result<RunSamples, Error> {
        let q = epoch.map_or(String::new(), |e| format!("?epoch={e}"));
        self.get(&seg("run", "/runs", id, &format!("/samples{q}"))?)
    }

    fn run_logs(&self, id: &str, q: &LogsQuery) -> Result<RunLogs, Error> {
        let mut path = seg("run", "/runs", id, &format!("/logs?limit={}", q.limit.clamp(1, 5000)))?;
        push_opt(&mut path, "after", q.after);
        self.get(&path)
    }

    fn subscribe(&self, _id: &str) -> Result<Subscription, Error> {
        Err(not_implemented(
            "run event streams through the MCP proxy",
            "subscribe to the run resource instead",
        ))
    }

    fn predict(&self, input: PredictInput) -> Result<PredictResponse, Error> {
        let spec = InferenceSpec::legacy_predict(&input, Default::default());
        self.predict_with_spec(input, spec)
    }

    fn predict_with_spec(&self, input: PredictInput, spec: InferenceSpec) -> Result<PredictResponse, Error> {
        check_inference_spec(&spec, &input.options)?;
        if input.options.tile.is_some() || input.options.tta.is_some() {
            self.need(F_PREDICT_OPTS)?;
        }
        if input.per_class_conf.is_some() || input.conf_inclusive {
            self.need(F_THRESHOLDS)?;
        }
        if spec.needs_preset_feature() {
            self.need(F_INFERENCE_PRESETS)?;
        }
        let supports_presets = spec.needs_preset_feature() || self.has_feature(FEATURE_INFERENCE_PRESETS)?;
        let mut extras: Vec<(&str, Value)> = Vec::new();
        if let Some(tile) = &input.options.tile {
            extras.push(("tile", to_json(tile)?));
        }
        if let Some(tta) = &input.options.tta {
            extras.push(("tta", to_json(tta)?));
        }
        if let Some(map) = &input.per_class_conf {
            extras.push(("per_class_conf", to_json(map)?));
        }
        if input.conf_inclusive {
            extras.push(("conf_inclusive", json!(true)));
        }
        if supports_presets {
            if let Some(p) = spec.preset {
                extras.push(("preset", json!(p.as_str())));
            }
            if let Some(r) = spec.rect {
                extras.push(("rect", json!(r)));
            }
            if let Some(f) = spec.fusion {
                extras.push(("fusion", json!(f.as_str())));
            }
            if let Some(fi) = spec.fusion_iou {
                extras.push(("fusion_iou", json!(fi)));
            }
            if let Some(sc) = spec.score {
                extras.push(("score", json!(sc.as_str())));
            }
            if let Some(nk) = spec.nms_kind {
                extras.push(("nms_kind", to_json(&nk)?));
            }
            if let Some(ia) = spec.iou_alpha {
                extras.push(("iou_alpha", json!(ia)));
            }
            if let Some(re) = spec.refine_edges {
                extras.push(("refine_edges", json!(re)));
            }
        }
        match input.source {
            PredictSource::Dataset { dataset_id, image_id } => {
                let mut body = if supports_presets {
                    let mut m = serde_json::Map::new();
                    m.insert("model_id".into(), json!(input.model_id));
                    m.insert("dataset_id".into(), json!(dataset_id));
                    m.insert("image_id".into(), json!(image_id));
                    if let Some(c) = spec.conf {
                        m.insert("conf".into(), json!(c));
                    }
                    if let Some(i) = spec.iou {
                        m.insert("iou".into(), json!(i));
                    }
                    if let Some(md) = spec.max_det {
                        m.insert("max_det".into(), json!(md));
                    }
                    Value::Object(m)
                } else {
                    to_json(&PredictRequest {
                        model_id: input.model_id,
                        dataset_id,
                        image_id,
                        conf: input.conf,
                        iou: input.iou,
                        max_det: input.max_det,
                    })?
                };
                for (k, v) in extras {
                    body[k] = v;
                }
                self.post("/predict", &body)
            }
            PredictSource::Upload(bytes) => {
                let mut fields = if supports_presets {
                    let mut f = vec![("model_id", input.model_id)];
                    if let Some(c) = spec.conf {
                        f.push(("conf", c.to_string()));
                    }
                    if let Some(i) = spec.iou {
                        f.push(("iou", i.to_string()));
                    }
                    if let Some(md) = spec.max_det {
                        f.push(("max_det", md.to_string()));
                    }
                    f
                } else {
                    vec![
                        ("model_id", input.model_id),
                        ("conf", input.conf.to_string()),
                        ("iou", input.iou.to_string()),
                        ("max_det", input.max_det.to_string()),
                    ]
                };
                for (k, v) in extras {
                    let encoded = match v {
                        Value::String(s) => s,
                        Value::Bool(b) => b.to_string(),
                        Value::Number(n) => n.to_string(),
                        other => serde_json::to_string(&other).map_err(|e| Error::internal(e.to_string()))?,
                    };
                    fields.push((k, encoded));
                }
                let (ct, body) = multipart(&fields, &bytes)?;
                self.client.send("/predict", &ct, &body).map_err(store_error)
            }
        }
    }

    fn profile_model(&self, id: &str, req: InferenceProfileRequest) -> Result<InferenceProfileReport, Error> {
        check_profile_request(&req)?;
        let path = seg("model", "/models", id, "/profile")?;
        self.need(F_INFERENCE_PROFILE)?;
        self.post(&path, &req)
    }

    fn val_with_diagnostics(
        &self,
        req: ValRequest,
        diag: Option<ValDiagConfig>,
    ) -> Result<(ValReport, Option<ValDiagnostics>), Error> {
        self.val_extended(req, diag).map(|v| (v.report, v.diagnostics))
    }

    fn val_extended(&self, req: ValRequest, diag: Option<ValDiagConfig>) -> Result<ValExtended, Error> {
        let spec = InferenceSpec::legacy_val(&req);
        self.val_with_spec(req, diag, spec)
    }

    fn val_with_spec(
        &self,
        req: ValRequest,
        diag: Option<ValDiagConfig>,
        spec: InferenceSpec,
    ) -> Result<ValExtended, Error> {
        check_val_inference_spec(&spec)?;
        if spec.needs_preset_feature() {
            self.need(F_INFERENCE_PRESETS)?;
        }
        let supports_presets = spec.needs_preset_feature() || self.has_feature(FEATURE_INFERENCE_PRESETS)?;
        let mut body = if supports_presets {
            let mut m = serde_json::Map::new();
            m.insert("model_id".into(), json!(req.model_id));
            m.insert("dataset_id".into(), json!(req.dataset_id));
            m.insert("split".into(), to_json(&req.split)?);
            if let Some(imgsz) = req.imgsz {
                m.insert("imgsz".into(), json!(imgsz));
            }
            if let Some(p) = spec.preset {
                m.insert("preset".into(), json!(p.as_str()));
            }
            if let Some(c) = spec.conf {
                m.insert("conf".into(), json!(c));
            }
            if let Some(i) = spec.iou {
                m.insert("iou".into(), json!(i));
            }
            if let Some(md) = spec.max_det {
                m.insert("max_det".into(), json!(md));
            }
            if let Some(r) = spec.rect {
                m.insert("rect".into(), json!(r));
            }
            if let Some(f) = spec.fusion {
                m.insert("fusion".into(), json!(f.as_str()));
            }
            if let Some(fi) = spec.fusion_iou {
                m.insert("fusion_iou".into(), json!(fi));
            }
            if let Some(sc) = spec.score {
                m.insert("score".into(), json!(sc.as_str()));
            }
            if let Some(nk) = spec.nms_kind {
                m.insert("nms_kind".into(), to_json(&nk)?);
            }
            if let Some(ia) = spec.iou_alpha {
                m.insert("iou_alpha".into(), json!(ia));
            }
            if let Some(re) = spec.refine_edges {
                m.insert("refine_edges".into(), json!(re));
            }
            Value::Object(m)
        } else {
            to_json(&req)?
        };
        if let Some(cfg) = diag {
            check_val_diag_config(&cfg)?;
            self.need(F_VAL_DIAG)?;
            for (k, v) in [
                ("diagnostics", json!(true)),
                ("worst", json!(cfg.worst)),
                ("diag_conf", json!(cfg.conf)),
                ("diag_tp_iou", json!(cfg.tp_iou)),
                ("diag_bg_iou", json!(cfg.bg_iou)),
            ] {
                body[k] = v;
            }
        }
        #[derive(serde::Deserialize)]
        struct WireVal {
            #[serde(flatten)]
            report: ValReport,
            #[serde(default)]
            diagnostics: Option<ValDiagnostics>,
            #[serde(default)]
            thresholds: Option<ThresholdCalibration>,
        }
        let w: WireVal = self.post("/val", &body)?;
        Ok(ValExtended { report: w.report, diagnostics: w.diagnostics, thresholds: w.thresholds })
    }

    fn estimate_run_with_options(
        &self,
        config: TrainConfig,
        options: RunOptions,
    ) -> Result<RunEstimate, Error> {
        self.post_run_with_options("/runs/estimate", config, options, false)
    }

    fn cloud_offers(&self, id: &str, refresh: bool) -> Result<CloudOfferList, Error> {
        self.get(&seg("connection", "/cloud/connections", id, &format!("/offers?refresh={refresh}"))?)
    }

    fn worlds(&self) -> Result<&dyn folo_server::world::WorldStore, Error> {
        if !self.has_feature(FEATURE_WORLD_MODELS)? {
            return Err(Error::new(
                StatusCode::NOT_IMPLEMENTED,
                "not_implemented",
                format!("the folo serve at {} does not support world models", self.base()),
            )
            .hint("update folo serve to a build that advertises `world_models` in /api/health"));
        }
        Ok(self)
    }
}

#[cfg(test)]
#[path = "proxy_tests.rs"]
mod tests;
