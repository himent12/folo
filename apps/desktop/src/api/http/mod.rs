//! [`Backend`] over HTTP + SSE against `folo serve` (docs/API.md), and a local server launcher.

mod images;
mod inference;
mod refused;
mod server;
mod streams;
mod transport;

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use serde::Serialize;

use super::*;

pub use server::{Probe, ServerProcess, Spawned, is_loopback, probe, runs_now, spawn_server};
pub(crate) use transport::address_ok;
#[cfg(test)]
pub(crate) use transport::needs_token;
use transport::{BODY_LIMIT, agent, json, seg, server_error, status_error, stream_agent};

const STREAM_HANDSHAKE: Duration = Duration::from_secs(5);
const STREAM_SILENCE: Duration = Duration::from_secs(45);

#[derive(Default)]
struct ArchCache {
    generation: u64,
    runs: HashMap<String, String>,
    models: HashMap<String, String>,
}

pub struct HttpBackend {
    base: String,
    agent: ureq::Agent,
    stream_agent: ureq::Agent,
    not_an_address: Option<String>,
    arch_cache: Mutex<ArchCache>,
}

impl HttpBackend {
    /// `base` like `http://127.0.0.1:7878` (no trailing `/api`).
    pub fn new(base: &str) -> Self {
        Self::with_stream_limits(base, STREAM_HANDSHAKE, STREAM_SILENCE)
    }

    fn with_stream_limits(base: &str, handshake: Duration, silence: Duration) -> Self {
        let typed = base.trim();
        let not_an_address = (!transport::address_ok(typed)).then(|| typed.to_string());
        let base = match &not_an_address {
            Some(typed) => typed.clone(),
            None if typed.contains("://") => typed.trim_end_matches('/').to_string(),
            None => format!("http://{}", typed.trim_end_matches('/')),
        };
        Self {
            base,
            agent: agent(Some(Duration::from_secs(30))),
            stream_agent: stream_agent(handshake, silence),
            not_an_address,
            arch_cache: Mutex::new(ArchCache::default()),
        }
    }

    /// Server base address with scheme added and no trailing `/`.
    pub fn base(&self) -> &str {
        &self.base
    }

    fn with_arch_body(config: &TrainConfig, arch: &str) -> ApiResult<serde_json::Value> {
        let mut body = serde_json::to_value(config)
            .map_err(|e| ApiError::new("bad_request", format!("Could not encode run config: {e}")))?;
        if let Some(obj) = body.as_object_mut() {
            obj.insert("arch".into(), serde_json::Value::String(arch.into()));
        }
        Ok(body)
    }

    fn cache_arch(&self, cache_gen: u64, run_id: Option<String>, model_id: Option<String>, arch: String) {
        let mut cache = self.arch_cache.lock().unwrap();
        if cache.generation == cache_gen {
            if let Some(rid) = run_id {
                cache.runs.insert(rid, arch.clone());
            }
            if let Some(mid) = model_id {
                cache.models.insert(mid, arch);
            }
        }
    }
}

macro_rules! http_routes {
    (@body $self:ident, get($path:expr)) => { $self.get($path) };
    (@body $self:ident, get_field($path:expr, $wrap:ty, $field:ident)) => {
        $self.get::<$wrap>($path).map(|l| l.$field)
    };
    (@body $self:ident, post($path:expr, $body:expr)) => { $self.post($path, $body) };
    (@body $self:ident, post_slow($path:expr, $body:expr)) => { $self.post_slow($path, $body) };
    (@body $self:ident, post_empty($path:expr)) => { $self.post_empty($path) };
    (@body $self:ident, put($path:expr, $body:expr)) => { $self.put($path, $body) };
    (@body $self:ident, delete($path:expr)) => { $self.delete($path) };
    ($( fn $name:ident(&$self:ident $(, $arg:ident : $ty:ty)* ) -> $ret:ty => $kind:ident ( $($args:tt)+ ); )+) => {
        $(
            fn $name(&$self $(, $arg : $ty)*) -> ApiResult<$ret> {
                http_routes!(@body $self, $kind($($args)+))
            }
        )+
    };
}

impl Backend for HttpBackend {
    fn describe(&self) -> String {
        self.host()
    }

    fn now(&self) -> i64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
    }

    fn local_inference(&self) -> bool {
        true
    }

    fn is_remote(&self) -> bool {
        self.not_an_address.is_none() && !is_loopback(&self.base)
    }

    fn health(&self) -> ApiResult<Health> {
        let mut resp = self.agent.get(&self.url("/health")).call().map_err(|e| self.unreachable(&e))?;
        let status = resp.status().as_u16();
        let body = if resp.status().is_success() {
            json::<Health>(resp.body_mut(), BODY_LIMIT).map(Ok)
        } else {
            json::<folo_api::ErrorBody>(resp.body_mut(), BODY_LIMIT).map(Err)
        };
        match body {
            Ok(Ok(h)) if h.status == "ok" => Ok(h),
            Ok(Ok(_)) => Err(self.not_folo(status)),
            Ok(Err(b)) => Err(server_error(b, status)),
            Err(ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::ConnectionFailed)
                if status >= 400 =>
            {
                Err(status_error(status))
            }
            Err(e @ (ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::ConnectionFailed)) => {
                Err(self.body_failed(e, ""))
            }
            Err(_) => Err(self.not_folo(status)),
        }
    }

    http_routes! {
        fn system(&self) -> SystemResponse => get("/system");
        fn datasets(&self) -> Vec<Dataset> => get_field("/datasets", folo_api::DatasetList, datasets);
        fn dataset(&self, id: &str) -> Dataset => get(&format!("/datasets/{}", seg(id)));
        fn models(&self) -> Vec<Model> => get_field("/models", folo_api::ModelList, models);
        fn model_eval(&self, id: &str) -> ModelEval => get(&format!("/models/{}/eval", seg(id)));
        fn runs(&self) -> Vec<Run> => get_field("/runs", folo_api::RunList, runs);
        fn run(&self, id: &str) -> Run => get(&format!("/runs/{}", seg(id)));
        fn create_run(&self, config: TrainConfig) -> Run => post("/runs", &config);
        fn stop_run(&self, id: &str) -> Run => post_empty(&format!("/runs/{}/stop", seg(id)));
        fn delete_run(&self, id: &str) -> () => delete(&format!("/runs/{}", seg(id)));
        fn delete_dataset(&self, id: &str, files: bool) -> () => delete(&format!("/datasets/{}{}", seg(id), if files { "?files=true" } else { "" }));
        fn estimate_run(&self, config: &TrainConfig) -> RunEstimate => post("/runs/estimate", config);
        fn throughput(&self) -> ThroughputTable => get("/system/throughput");
        fn benchmark(&self, req: &BenchmarkRequest) -> BenchmarkReport => post("/system/benchmark", req);
        fn queue_run(&self, id: &str, req: QueueRequest) -> Run => post(&format!("/runs/{}/queue", seg(id)), &req);
        fn register_dataset(&self, req: &RegisterDataset) -> Dataset => post_slow("/datasets", req);
        fn synth_dataset(&self, req: &SyntheticDataset) -> Dataset => post_slow("/datasets/synthetic", req);
        fn dataset_issues(&self, id: &str) -> IssuePage => get(&format!("/datasets/{}/issues?limit=1", seg(id)));
        fn metrics(&self, id: &str) -> RunMetrics => get(&format!("/runs/{}/metrics", seg(id)));
        fn logs(&self, id: &str) -> RunLogs => get(&format!("/runs/{}/logs?limit=1000", seg(id)));

        fn cloud_providers(&self) -> Vec<CloudProvider> => get_field("/cloud/providers", folo_api::CloudProviderList, providers);
        fn cloud_connections(&self) -> Vec<CloudConnection> => get_field("/cloud/connections", folo_api::CloudConnectionList, connections);
        fn connect_cloud(&self, req: &ConnectCloud) -> CloudConnection => post("/cloud/connections", req);
        fn check_cloud(&self, id: &str) -> CloudConnection => post_empty(&format!("/cloud/connections/{}/check", seg(id)));
        fn disconnect_cloud(&self, id: &str) -> () => delete(&format!("/cloud/connections/{}", seg(id)));
        fn cloud_offers(&self, connection: &str, refresh: bool) -> CloudOfferList => get(&format!("/cloud/connections/{}/offers{}", seg(connection), if refresh { "?refresh=true" } else { "" }));
        fn cloud_instances(&self) -> Vec<CloudInstance> => get_field("/cloud/instances", folo_api::CloudInstanceList, instances);
        fn terminate_instance(&self, id: &str) -> CloudInstance => delete(&format!("/cloud/instances/{}", seg(id)));

        fn bench_catalog(&self) -> BenchCatalog => get("/bench/catalog");
        fn benches(&self) -> Vec<Bench> => get_field("/bench/benchmarks", BenchList, benchmarks);
        fn create_bench(&self, req: &CreateBench) -> Bench => post_slow("/bench/benchmarks", req);
        fn create_generated_bench(&self, req: &CreateGeneratedBench) -> Bench => post_slow("/bench/benchmarks", req);
        fn update_bench(&self, id: &str, req: &UpdateBench) -> Bench => put(&format!("/bench/benchmarks/{}", seg(id)), req);
        fn delete_bench(&self, id: &str) -> () => delete(&format!("/bench/benchmarks/{}", seg(id)));
        fn design_bench(&self, id: &str, req: &DesignBench) -> BenchDesign => post_slow(&format!("/bench/benchmarks/{}/design", seg(id)), req);
        fn bench_entries(&self, id: &str) -> Vec<BenchEntry> => get_field(&format!("/bench/benchmarks/{}/entries", seg(id)), BenchEntryList, entries);
        fn bench_entry(&self, id: &str, entry_id: &str) -> BenchEntry => get(&format!("/bench/benchmarks/{}/entries/{}", seg(id), seg(entry_id)));
        fn start_bench_entry(&self, id: &str, req: &StartBenchEntry) -> BenchEntry => post_slow(&format!("/bench/benchmarks/{}/entries", seg(id)), req);
        fn send_bench_predictions(&self, id: &str, entry_id: &str, req: &BenchPredictions) -> BenchEntry => post_slow(&format!("/bench/benchmarks/{}/entries/{}/predictions", seg(id), seg(entry_id)), req);
        fn finish_bench_entry(&self, id: &str, entry_id: &str) -> BenchEntry => post_slow(&format!("/bench/benchmarks/{}/entries/{}/finish", seg(id), seg(entry_id)), &serde_json::json!({}));
        fn bench_result(&self, id: &str, entry_id: &str) -> BenchResult => get(&format!("/bench/benchmarks/{}/entries/{}/result", seg(id), seg(entry_id)));
        fn bench_entry_images(&self, id: &str, entry_id: &str, sort: &str, offset: u32, limit: u32) -> BenchEntryImagePage => get(&format!("/bench/benchmarks/{}/entries/{}/images?sort={}&offset={offset}&limit={limit}", seg(id), seg(entry_id), seg(sort)));
        fn stop_bench_entry(&self, id: &str, entry_id: &str) -> BenchEntry => post_empty(&format!("/bench/benchmarks/{}/entries/{}/stop", seg(id), seg(entry_id)));
        fn delete_bench_entry(&self, id: &str, entry_id: &str) -> () => delete(&format!("/bench/benchmarks/{}/entries/{}", seg(id), seg(entry_id)));
        fn bench_loops(&self, id: &str) -> Vec<BenchLoop> => get_field(&format!("/bench/benchmarks/{}/loops", seg(id)), BenchLoopList, loops);
        fn start_bench_loop(&self, id: &str, req: &StartBenchLoop) -> BenchLoop => post(&format!("/bench/benchmarks/{}/loops", seg(id)), req);
        fn stop_bench_loop(&self, id: &str, loop_id: &str) -> BenchLoop => post_empty(&format!("/bench/benchmarks/{}/loops/{}/stop", seg(id), seg(loop_id)));
        fn delete_bench_loop(&self, id: &str, loop_id: &str) -> () => delete(&format!("/bench/benchmarks/{}/loops/{}", seg(id), seg(loop_id)));

        fn label_agents(&self) -> Vec<LabelAgent> => get_field("/label/agents", LabelAgentList, agents);
        fn label_jobs(&self) -> Vec<LabelJob> => get_field("/label/jobs", LabelJobList, jobs);
        fn delete_label_job(&self, id: &str) -> () => delete(&format!("/label/jobs/{}", seg(id)));
        fn import_label_images(&self, id: &str, req: &ImportLabelImages) -> LabelImagesAdded => post_slow(&format!("/label/jobs/{}/images", seg(id)), req);
        fn update_label_image(&self, job_id: &str, image_id: &str, req: &UpdateLabelImage) -> LabelImage => put(&format!("/label/jobs/{}/images/{}", seg(job_id), seg(image_id)), req);
        fn delete_label_image(&self, job_id: &str, image_id: &str) -> () => delete(&format!("/label/jobs/{}/images/{}", seg(job_id), seg(image_id)));
        fn start_labeling(&self, id: &str, req: &StartLabeling) -> LabelJob => post(&format!("/label/jobs/{}/start", seg(id)), req);
        fn stop_labeling(&self, id: &str) -> LabelJob => post_empty(&format!("/label/jobs/{}/stop", seg(id)));
        fn label_logs(&self, id: &str) -> RunLogs => get(&format!("/label/jobs/{}/logs?limit=500", seg(id)));
        fn create_label_dataset(&self, id: &str, req: &LabelDatasetRequest) -> Dataset => post_slow(&format!("/label/jobs/{}/dataset", seg(id)), req);
    }

    fn val_thresholds(
        &self,
        model_id: &str,
        dataset_id: &str,
        split: Split,
    ) -> ApiResult<Option<folo_vision::ThresholdCalibration>> {
        #[derive(Serialize)]
        struct Body<'a> {
            model_id: &'a str,
            dataset_id: &'a str,
            split: Split,
        }
        #[derive(serde::Deserialize)]
        struct Resp {
            #[serde(default)]
            thresholds: Option<folo_vision::ThresholdCalibration>,
        }
        Ok(self.post_slow::<_, Resp>("/val", &Body { model_id, dataset_id, split })?.thresholds)
    }

    fn export_model(&self, id: &str, format: &str) -> ApiResult<ExportResult> {
        let format =
            if format == "onnx" { folo_api::ExportFormat::Onnx } else { folo_api::ExportFormat::FoloF16 };
        self.post(&format!("/models/{}/export", seg(id)), &folo_api::ExportRequest { format })
    }

    fn export_model_with_options(&self, id: &str, opts: ModelExportOptions) -> ApiResult<ExportResult> {
        if opts.format != "onnx" {
            return self.export_model(id, opts.format);
        }
        #[derive(Serialize)]
        struct OnnxExportBody {
            format: folo_api::ExportFormat,
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            decode: bool,
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            dynamic: bool,
            #[serde(skip_serializing_if = "Option::is_none")]
            dynamic_batch: Option<bool>,
            #[serde(skip_serializing_if = "Option::is_none")]
            dynamic_hw: Option<bool>,
            #[serde(skip_serializing_if = "std::ops::Not::not")]
            half: bool,
        }
        let both = opts.dynamic_batch && opts.dynamic_hw;
        self.post(
            &format!("/models/{}/export", seg(id)),
            &OnnxExportBody {
                format: folo_api::ExportFormat::Onnx,
                decode: opts.decode,
                dynamic: both,
                dynamic_batch: (!both && opts.dynamic_batch).then_some(true),
                dynamic_hw: (!both && opts.dynamic_hw).then_some(true),
                half: opts.half,
            },
        )
    }

    fn export_download_url(&self, id: &str, format: &str) -> Option<String> {
        let q = if format == "onnx" { "onnx" } else { "f16" };
        self.not_an_address.is_none().then(|| self.url(&format!("/models/{}/weights?format={q}", seg(id))))
    }

    fn export_download_url_with_options(&self, id: &str, opts: ModelExportOptions) -> Option<String> {
        if self.not_an_address.is_some() {
            return None;
        }
        if opts.format != "onnx" {
            return self.export_download_url(id, opts.format);
        }
        if opts.dynamic_batch != opts.dynamic_hw {
            return None;
        }
        let mut url = self.url(&format!("/models/{}/weights?format=onnx", seg(id)));
        for (flag, q) in
            [(opts.decode, "&decode=true"), (opts.dynamic_batch, "&dynamic=true"), (opts.half, "&half=true")]
        {
            if flag {
                url.push_str(q);
            }
        }
        Some(url)
    }

    fn model_arch(&self, id: &str) -> ApiResult<Option<String>> {
        let cache_gen = {
            let cache = self.arch_cache.lock().unwrap();
            if let Some(cached) = cache.models.get(id).cloned() {
                return Ok(Some(cached));
            }
            cache.generation
        };
        let (model, header) =
            self.get_with_header::<Model>(&format!("/models/{}", seg(id)), "x-folo-arch")?;
        if let Some(arch) = header.as_deref().and_then(crate::arch::ModelArch::parse) {
            let s = arch.as_str().to_string();
            self.cache_arch(cache_gen, model.run_id, Some(id.to_string()), s.clone());
            return Ok(Some(s));
        }
        Ok(None)
    }

    fn known_archs(&self) -> (HashMap<String, String>, HashMap<String, String>) {
        let cache = self.arch_cache.lock().unwrap();
        (cache.runs.clone(), cache.models.clone())
    }

    fn clear_arch_cache(&self) {
        let mut cache = self.arch_cache.lock().unwrap();
        cache.generation = cache.generation.wrapping_add(1);
        cache.runs.clear();
        cache.models.clear();
    }

    fn create_run_with_arch(&self, config: TrainConfig, arch_override: Option<&str>) -> ApiResult<Run> {
        let Some(arch) = arch_override else { return self.create_run(config) };
        let cache_gen = self.arch_cache.lock().unwrap().generation;
        let run: Run = self.post("/runs", &Self::with_arch_body(&config, arch)?)?;
        self.cache_arch(cache_gen, Some(run.id.clone()), run.model_id.clone(), arch.into());
        Ok(run)
    }

    fn estimate_run_with_arch(
        &self,
        config: &TrainConfig,
        arch_override: Option<&str>,
    ) -> ApiResult<RunEstimate> {
        match arch_override {
            None => self.estimate_run(config),
            Some(arch) => self.post("/runs/estimate", &Self::with_arch_body(config, arch)?),
        }
    }

    fn run_cli(&self, id: &str) -> ApiResult<CliCommand> {
        let cache_gen = self.arch_cache.lock().unwrap().generation;
        let cmd: CliCommand = self.get(&format!("/runs/{}/cli", seg(id)))?;
        if let Some(arch) = crate::arch::ModelArch::from_cli_argv(&cmd.argv) {
            self.cache_arch(cache_gen, Some(id.to_string()), None, arch.as_str().to_string());
        }
        Ok(cmd)
    }

    fn resume_run(&self, id: &str) -> ApiResult<Run> {
        #[derive(Serialize)]
        struct Resume<'a> {
            resume_run_id: &'a str,
        }
        self.post("/runs", &Resume { resume_run_id: id })
    }

    fn images(&self, id: &str, q: &ImageQuery) -> ApiResult<ImagePage> {
        self.images_for(id, q)
    }

    fn image(&self, dataset_id: &str, image_id: &str, thumb: Option<u32>) -> ApiResult<ImageData> {
        self.image_for(dataset_id, image_id, thumb)
    }

    fn bench_images(
        &self,
        id: &str,
        offset: u32,
        limit: u32,
        condition: Option<(&str, u8)>,
    ) -> ApiResult<BenchImagePage> {
        let mut path = format!("/bench/benchmarks/{}/images?offset={offset}&limit={limit}", seg(id));
        if let Some((c, s)) = condition {
            path.push_str(&format!("&condition={}&severity={s}", seg(c)));
        }
        self.get(&path)
    }

    fn bench_image(
        &self,
        id: &str,
        image_id: &str,
        condition: Option<(&str, u8)>,
        thumb: Option<u32>,
    ) -> ApiResult<ImageData> {
        self.bench_image_for(id, image_id, condition, thumb)
    }

    fn bench_events(&self, id: &str) -> ApiResult<BenchSubscription> {
        self.sse_stream(&format!("/bench/benchmarks/{}/events", seg(id)), BenchEvent::from_sse, |_| false)
    }

    fn create_label_job(&self, req: &CreateLabelJob) -> ApiResult<LabelJob> {
        if req.path.is_some() { self.post_slow("/label/jobs", req) } else { self.post("/label/jobs", req) }
    }

    fn label_images(&self, id: &str, offset: u32, limit: u32) -> ApiResult<LabelImagePage> {
        let base = format!("/label/jobs/{}/images", seg(id));
        let (total, images) = self.paged(
            offset,
            limit,
            |cur, chunk| format!("{base}?offset={cur}&limit={chunk}"),
            |p: LabelImagePage| (p.total, p.images),
        )?;
        Ok(LabelImagePage { total, images })
    }

    fn label_image(&self, job_id: &str, image_id: &str, thumb: Option<u32>) -> ApiResult<ImageData> {
        let q = thumb.map_or(String::new(), |t| format!("?thumb={t}"));
        Ok(ImageData::Encoded(self.get_bytes(
            &format!("/label/jobs/{}/images/{}{q}", seg(job_id), seg(image_id)),
            images::IMAGE_LIMIT,
        )?))
    }

    fn label_events(&self, id: &str) -> ApiResult<LabelSubscription> {
        self.sse_stream(&format!("/label/jobs/{}/events", seg(id)), LabelEvent::from_sse, |_| false)
    }

    fn model_weights(&self, id: &str, etag: Option<&str>) -> ApiResult<Option<Weights>> {
        self.model_weights_for(id, etag)
    }

    fn samples(&self, id: &str, epoch: Option<u32>) -> ApiResult<RunSamples> {
        let q = epoch.map_or(String::new(), |e| format!("?epoch={e}"));
        self.get(&format!("/runs/{}/samples{q}", seg(id)))
    }

    fn events(&self, id: &str) -> ApiResult<Subscription> {
        self.sse_stream(
            &format!("/runs/{}/events", seg(id)),
            RunEvent::from_sse,
            |ev| matches!(ev, RunEvent::Status(s) if !s.status.is_active()),
        )
    }

    fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse> {
        self.predict_for(req)
    }
}

#[cfg(test)]
mod tests;
