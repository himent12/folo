//! [`Backend`] over HTTP + SSE against `folo serve` (docs/API.md), and a local server launcher.

mod refused;
mod rl;
mod server;
mod world;

use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::sync::{Arc, Mutex, OnceLock, atomic::Ordering, mpsc::channel};
use std::time::Duration;

use serde::{Serialize, de::DeserializeOwned};

use super::*;

pub use server::{Probe, ServerProcess, Spawned, is_loopback, probe, runs_now, spawn_server};

const STREAM_HANDSHAKE: Duration = Duration::from_secs(5);
const STREAM_SILENCE: Duration = Duration::from_secs(45);
/// Unroutable scheme for invalid addresses so ureq rejects them before DNS or connect.
const NOT_SENT: &str = "folo-not-sent";
const BODY_LIMIT: u64 = 10 << 20;
const IMAGE_LIMIT: u64 = 64 << 20;

fn json<T: DeserializeOwned>(body: &mut ureq::Body, limit: u64) -> Result<T, ureq::Error> {
    serde_json::from_slice(&body.with_config().limit(limit).read_to_vec()?).map_err(ureq::Error::Json)
}

pub(super) fn tls_config() -> ureq::tls::TlsConfig {
    static PROVIDER: OnceLock<Arc<rustls::crypto::CryptoProvider>> = OnceLock::new();
    let provider =
        Arc::clone(PROVIDER.get_or_init(|| Arc::new(rustls::crypto::aws_lc_rs::default_provider())));
    ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::Rustls)
        .unversioned_rustls_crypto_provider(provider)
        .build()
}

fn build_agent(global: Option<Duration>, recv: Option<Duration>, per_read: Option<Duration>) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(2)))
        .timeout_global(global)
        .timeout_recv_response(recv)
        .timeout_per_read(per_read)
        .tls_config(tls_config())
        .build()
        .into()
}

fn agent(timeout: Option<Duration>) -> ureq::Agent {
    build_agent(timeout, None, None)
}

/// Format a server message/hint as a sentence (capitalized, ending in punctuation; backtick names preserved).
fn sentence(s: &str) -> String {
    let t = s.trim();
    let mut chars = t.chars();
    let mut out: String = match chars.next() {
        None => return String::new(),
        Some('`') => t.to_string(),
        Some(first) => first.to_uppercase().chain(chars).collect(),
    };
    if !out.ends_with(['.', '!', '?']) {
        out.push('.');
    }
    out
}

pub(crate) fn needs_token() -> ApiError {
    ApiError::new("unauthorized", "This server needs a token").with_hint(
        "It was started with `folo serve --token`, and FOLO Desktop can't send one. Start it without `--token`, or connect to another server.",
    )
}

fn status_error(status: u16) -> ApiError {
    if status == 401 {
        needs_token()
    } else {
        ApiError::new("http_error", format!("folo serve answered HTTP {status}")).with_status(status)
    }
}

fn server_error(b: folo_api::ErrorBody, status: u16) -> ApiError {
    if b.error.code == "unauthorized" {
        return needs_token();
    }
    ApiError {
        code: b.error.code,
        message: sentence(&b.error.message),
        hint: b.error.hint.as_deref().map(sentence),
        status: Some(status),
    }
}

/// Percent-encode one path segment.
fn seg(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Whether `typed` names a valid `http`/`https` server (valid host/IPv6 and optional port 1..=65535).
pub(crate) fn address_ok(typed: &str) -> bool {
    let typed = typed.trim();
    let url = if typed.contains("://") { typed.to_string() } else { format!("http://{typed}") };
    url.parse::<ureq::http::Uri>().is_ok_and(|u| {
        matches!(u.scheme_str(), Some("http" | "https"))
            && u.host().is_some_and(|h| match h.strip_prefix('[') {
                Some(v6) => v6.strip_suffix(']').is_some_and(|a| a.parse::<std::net::Ipv6Addr>().is_ok()),
                None => !h.is_empty(),
            })
            && u.authority().is_some_and(|a| port_ok(a.as_str()))
    })
}

fn port_ok(authority: &str) -> bool {
    let hp = authority.rsplit('@').next().unwrap_or(authority);
    let after = match hp.strip_prefix('[') {
        Some(v6) => v6.split_once(']').map_or("", |(_, rest)| rest),
        None => hp.find(':').map_or("", |i| &hp[i..]),
    };
    match after.strip_prefix(':') {
        None => after.is_empty(),
        Some(p) => {
            !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok_and(|n| n > 0)
        }
    }
}

/// Split an SSE stream into `(event, data)` pairs until EOF, `go` returns false, or `on_event` returns false.
pub fn parse_sse_while(
    reader: impl BufRead,
    go: impl Fn() -> bool,
    mut on_event: impl FnMut(&str, &str) -> bool,
) {
    let (mut event, mut data) = (String::new(), String::new());
    for line in reader.lines() {
        let Ok(line) = line else { return };
        if !go() {
            return;
        }
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            if !data.is_empty() && !on_event(if event.is_empty() { "message" } else { event.as_str() }, &data)
            {
                return;
            }
            event.clear();
            data.clear();
        } else if let Some(v) = line.strip_prefix("event:") {
            event = v.trim_start().to_string();
        } else if let Some(v) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(v.strip_prefix(' ').unwrap_or(v));
        }
    }
}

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
        let not_an_address = (!address_ok(typed)).then(|| typed.to_string());
        let base = match &not_an_address {
            Some(typed) => typed.clone(),
            None if typed.contains("://") => typed.trim_end_matches('/').to_string(),
            None => format!("http://{}", typed.trim_end_matches('/')),
        };
        Self {
            base,
            agent: agent(Some(Duration::from_secs(30))),
            stream_agent: build_agent(None, Some(handshake), Some(silence)),
            not_an_address,
            arch_cache: Mutex::new(ArchCache::default()),
        }
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        if self.not_an_address.is_some() {
            format!("{NOT_SENT}:///api{path}")
        } else {
            format!("{}/api{path}", self.base)
        }
    }

    fn host(&self) -> String {
        self.base.trim_start_matches("http://").trim_start_matches("https://").to_string()
    }

    /// Scheme + host + port only (never logs path, query, or userinfo, which may contain tokens).
    fn origin(&self) -> String {
        let uri = self.base.parse::<ureq::http::Uri>().ok();
        let (scheme, host) =
            uri.as_ref().map_or(("", ""), |u| (u.scheme_str().unwrap_or(""), u.host().unwrap_or("")));
        let port = uri.as_ref().and_then(|u| u.port_u16()).map(|p| format!(":{p}")).unwrap_or_default();
        format!("{scheme}://{host}{port}")
    }

    fn unreachable(&self, _e: &ureq::Error) -> ApiError {
        if let Some(typed) = &self.not_an_address {
            let what = if typed.is_empty() { "An empty address".to_string() } else { typed.clone() };
            return ApiError::new("server_unreachable", format!("{what} {NOT_AN_ADDRESS}"))
                .with_hint("Type it as http://host:port, like http://127.0.0.1:7878.");
        }
        ApiError::new("server_unreachable", format!("Could not reach folo serve at {}", self.host()))
            .with_hint("Start it with `folo serve`, or switch to the built-in demo in Settings.")
    }

    fn not_folo(&self, status: u16) -> ApiError {
        eprintln!("{}", self.not_folo_log(status));
        let authority = self.base.find("://").map_or(0, |i| i + 3);
        let hint = match self.base[authority..].find('/') {
            Some(path) => format!(
                "Check the address: folo serve answers at its base address. Try {}.",
                &self.base[..authority + path]
            ),
            None => "Check the address: it should be folo serve's base address, like http://127.0.0.1:7878."
                .into(),
        };
        ApiError::new("not_folo", format!("{} answered HTTP {status}, but not as a FOLO server", self.host()))
            .with_hint(hint)
    }

    fn not_folo_log(&self, status: u16) -> String {
        format!("folo-desktop: {} answered HTTP {status}, not as a FOLO server", self.origin())
    }

    fn error_response(&self, mut resp: ureq::http::Response<ureq::Body>) -> ApiError {
        let status = resp.status().as_u16();
        match json::<folo_api::ErrorBody>(resp.body_mut(), BODY_LIMIT).ok() {
            Some(b) => server_error(b, status),
            None => status_error(status),
        }
    }

    fn check_status(
        &self,
        resp: ureq::http::Response<ureq::Body>,
    ) -> ApiResult<ureq::http::Response<ureq::Body>> {
        if resp.status().as_u16() >= 400 { Err(self.error_response(resp)) } else { Ok(resp) }
    }

    fn body_failed(&self, e: ureq::Error, what: &str) -> ApiError {
        match e {
            ureq::Error::Io(_) | ureq::Error::Timeout(_) | ureq::Error::ConnectionFailed => {
                self.unreachable(&e)
            }
            e => ApiError::new("bad_response", format!("{what}{e}")),
        }
    }

    fn decode<T: DeserializeOwned>(&self, mut resp: ureq::http::Response<ureq::Body>) -> ApiResult<T> {
        let status = resp.status().as_u16();
        if status >= 400 {
            return Err(self.error_response(resp));
        }
        if status == 204 {
            return serde_json::from_slice(b"null").map_err(|e| ApiError::new("bad_response", e.to_string()));
        }
        json(resp.body_mut(), 256 << 20)
            .map_err(|e| self.body_failed(e, "Unexpected response from folo serve: "))
    }

    fn finish<T: DeserializeOwned>(
        &self,
        res: Result<ureq::http::Response<ureq::Body>, ureq::Error>,
    ) -> ApiResult<T> {
        self.decode(res.map_err(|e| self.unreachable(&e))?)
    }

    fn get<T: DeserializeOwned>(&self, path: &str) -> ApiResult<T> {
        self.finish(self.agent.get(&self.url(path)).call())
    }
    fn post<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> ApiResult<T> {
        self.finish(self.agent.post(&self.url(path)).send_json(body))
    }
    fn post_slow<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> ApiResult<T> {
        self.finish(agent(Some(Duration::from_secs(600))).post(&self.url(path)).send_json(body))
    }
    fn post_empty<T: DeserializeOwned>(&self, path: &str) -> ApiResult<T> {
        self.finish(self.agent.post(&self.url(path)).header("Content-Type", "application/json").send("{}"))
    }
    fn put<B: Serialize, T: DeserializeOwned>(&self, path: &str, body: &B) -> ApiResult<T> {
        self.finish(self.agent.put(&self.url(path)).send_json(body))
    }
    fn delete<T: DeserializeOwned>(&self, path: &str) -> ApiResult<T> {
        self.finish(self.agent.delete(&self.url(path)).call())
    }

    fn get_image_bytes(&self, path: &str) -> ApiResult<Vec<u8>> {
        let mut resp =
            self.check_status(self.agent.get(&self.url(path)).call().map_err(|e| self.unreachable(&e))?)?;
        resp.body_mut().with_config().limit(IMAGE_LIMIT).read_to_vec().map_err(|e| self.body_failed(e, ""))
    }

    fn get_image(&self, path: &str, thumb: Option<u32>) -> ApiResult<ImageData> {
        let with_thumb = thumb.map(|t| {
            let separator = if path.contains('?') { '&' } else { '?' };
            format!("{path}{separator}thumb={t}")
        });
        self.get_image_bytes(with_thumb.as_deref().unwrap_or(path)).map(ImageData::Encoded)
    }

    fn get_with_header<T: DeserializeOwned>(
        &self,
        path: &str,
        header: &str,
    ) -> ApiResult<(T, Option<String>)> {
        let resp = self.agent.get(&self.url(path)).call().map_err(|e| self.unreachable(&e))?;
        let hdr = resp
            .headers()
            .get(header)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Ok((self.decode(resp)?, hdr))
    }

    /// Fetch up to `limit` (default 100) items across server pages capped at 1000 each.
    fn paged<P: DeserializeOwned, T>(
        &self,
        offset: u32,
        limit: u32,
        mut make_path: impl FnMut(u64, u64) -> String,
        mut split: impl FnMut(P) -> (u64, Vec<T>),
    ) -> ApiResult<(u64, Vec<T>)> {
        let want = if limit == 0 { 100 } else { limit } as u64;
        let (mut items, mut cur) = (Vec::new(), offset as u64);
        let mut total;
        loop {
            let (t, page_items) =
                split(self.get::<P>(&make_path(cur, (want - items.len() as u64).min(1000)))?);
            total = t;
            let n = page_items.len() as u64;
            items.extend(page_items);
            cur += n;
            if n == 0 || items.len() as u64 >= want || cur >= total {
                break;
            }
        }
        Ok((total, items))
    }

    fn sse_stream<E: Send + 'static>(
        &self,
        path: &str,
        parse: fn(&str, &str) -> Option<Result<E, serde_json::Error>>,
        is_final: fn(&E) -> bool,
    ) -> ApiResult<EventStream<E>> {
        let resp = self.check_status(
            self.stream_agent
                .get(&self.url(path))
                .header("Accept", "text/event-stream")
                .call()
                .map_err(|e| self.unreachable(&e))?,
        )?;
        let (tx, rx) = channel();
        let (sub, cancel) = EventStream::new(rx);
        let reader = BufReader::new(resp.into_body().into_reader());
        std::thread::spawn(move || {
            parse_sse_while(
                reader,
                || !cancel.load(Ordering::Relaxed),
                |name, data| match parse(name, data) {
                    Some(Ok(ev)) if is_final(&ev) => {
                        let _ = tx.send(ev);
                        false
                    }
                    Some(Ok(ev)) => tx.send(ev).is_ok(),
                    _ => true,
                },
            );
        });
        Ok(sub)
    }

    fn run_body(
        config: &TrainConfig,
        arch: Option<&str>,
        retries: Option<u32>,
    ) -> ApiResult<serde_json::Value> {
        let mut body = serde_json::to_value(config)
            .map_err(|e| ApiError::new("bad_request", format!("Could not encode run config: {e}")))?;
        if let Some(obj) = body.as_object_mut() {
            if let Some(arch) = arch {
                obj.insert("arch".into(), arch.into());
            }
            if let Some(n) = retries.filter(|_| config.compute.is_some()) {
                obj.insert("max_preempt_retries".into(), n.into());
            }
        }
        Ok(body)
    }

    fn arch_gen(&self) -> u64 {
        self.arch_cache.lock().unwrap().generation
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

// Each signature generates a Backend default and an optional HTTP route.
// The four manual() routes have custom HTTP implementations below.
macro_rules! optional_routes {
    ($emit:ident) => {
        $emit! { @fallback ApiError::new("not_supported", "This server can't train in the cloud");
            fn cloud_providers(&self) -> Vec<CloudProvider> => get_field("/cloud/providers", folo_api::CloudProviderList, providers);
            fn cloud_connections(&self) -> Vec<CloudConnection> => get_field("/cloud/connections", folo_api::CloudConnectionList, connections);
            fn connect_cloud(&self, req: &ConnectCloud) -> CloudConnection => post("/cloud/connections", req);
            fn check_cloud(&self, id: &str) -> CloudConnection => post_empty(&format!("/cloud/connections/{}/check", seg(id)));
            fn disconnect_cloud(&self, id: &str) -> () => delete(&format!("/cloud/connections/{}", seg(id)));
            fn cloud_offers(&self, connection: &str, refresh: bool) -> CloudOfferList => get(&format!("/cloud/connections/{}/offers{}", seg(connection), if refresh { "?refresh=true" } else { "" }));
            fn cloud_instances(&self) -> Vec<CloudInstance> => get_field("/cloud/instances", folo_api::CloudInstanceList, instances);
            fn terminate_instance(&self, id: &str) -> CloudInstance => delete(&format!("/cloud/instances/{}", seg(id)));
        }
        $emit! { @fallback no_bench();
            fn bench_catalog(&self) -> BenchCatalog => get("/bench/catalog");
            fn benches(&self) -> Vec<Bench> => get_field("/bench/benchmarks", BenchList, benchmarks);
            fn create_bench(&self, req: &CreateBench) -> Bench => post_slow("/bench/benchmarks", req);
            fn update_bench(&self, id: &str, req: &UpdateBench) -> Bench => put(&format!("/bench/benchmarks/{}", seg(id)), req);
            fn delete_bench(&self, id: &str) -> () => delete(&format!("/bench/benchmarks/{}", seg(id)));
            fn design_bench(&self, id: &str, req: &DesignBench) -> BenchDesign => post_slow(&format!("/bench/benchmarks/{}/design", seg(id)), req);
            fn bench_images(&self, _id: &str, _offset: u32, _limit: u32, _condition: Option<(&str, u8)>) -> BenchImagePage => manual();
            fn bench_image(&self, _id: &str, _image_id: &str, _condition: Option<(&str, u8)>, _thumb: Option<u32>) -> ImageData => manual();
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
            fn bench_events(&self, id: &str) -> BenchSubscription => sse_stream(&format!("/bench/benchmarks/{}/events", seg(id)), BenchEvent::from_sse, |_| false);
        }
        $emit! { @fallback ApiError::new("not_supported", "This server does not run coding agents");
            fn label_agents(&self) -> Vec<LabelAgent> => get_field("/label/agents", LabelAgentList, agents);
            fn label_jobs(&self) -> Vec<LabelJob> => get_field("/label/jobs", LabelJobList, jobs);
            fn update_label_job(&self, id: &str, req: &UpdateLabelJob) -> LabelJob => put(&format!("/label/jobs/{}", seg(id)), req);
            fn create_label_job(&self, _req: &CreateLabelJob) -> LabelJob => manual();
            fn delete_label_job(&self, id: &str) -> () => delete(&format!("/label/jobs/{}", seg(id)));
            fn import_label_images(&self, id: &str, req: &ImportLabelImages) -> LabelImagesAdded => post_slow(&format!("/label/jobs/{}/images", seg(id)), req);
            fn label_images(&self, _id: &str, _offset: u32, _limit: u32) -> LabelImagePage => manual();
            fn label_image(&self, job_id: &str, image_id: &str, thumb: Option<u32>) -> ImageData => get_image(&format!("/label/jobs/{}/images/{}", seg(job_id), seg(image_id)), thumb);
            fn update_label_image(&self, job_id: &str, image_id: &str, req: &UpdateLabelImage) -> LabelImage => put(&format!("/label/jobs/{}/images/{}", seg(job_id), seg(image_id)), req);
            fn delete_label_image(&self, job_id: &str, image_id: &str) -> () => delete(&format!("/label/jobs/{}/images/{}", seg(job_id), seg(image_id)));
            fn start_labeling(&self, id: &str, req: &StartLabeling) -> LabelJob => post(&format!("/label/jobs/{}/start", seg(id)), req);
            fn stop_labeling(&self, id: &str) -> LabelJob => post_empty(&format!("/label/jobs/{}/stop", seg(id)));
            fn label_logs(&self, id: &str) -> RunLogs => get(&format!("/label/jobs/{}/logs?limit=500", seg(id)));
            fn label_events(&self, id: &str) -> LabelSubscription => sse_stream(&format!("/label/jobs/{}/events", seg(id)), LabelEvent::from_sse, |_| false);
            fn create_label_dataset(&self, id: &str, req: &LabelDatasetRequest) -> Dataset => post_slow(&format!("/label/jobs/{}/dataset", seg(id)), req);
        }
        $emit! { @fallback no_world();
            fn world_envs(&self) -> WorldEnvList => get("/world/envs");
            fn start_world_rl(&self, config: WorldRlConfig, request_id: &str) -> WorldRlExperiment => post(&format!("/world/rl/experiments?request_id={}", seg(request_id)), &config);
            fn world_rl(&self, id: &str) -> WorldRlExperiment => get(&format!("/world/rl/experiments/{}", seg(id)));
            fn cancel_world_rl(&self, id: &str) -> WorldRlExperiment => delete(&format!("/world/rl/experiments/{}", seg(id)));
            fn world_datasets(&self) -> WorldDatasetList => get("/world/datasets");
            #[allow(dead_code)]
            fn world_dataset(&self, id: &str) -> WorldDataset => get(&format!("/world/datasets/{}", seg(id)));
            fn world_create_synthetic_dataset(&self, req: &SyntheticWorldDataset) -> WorldDataset => post_slow("/world/datasets/synthetic", req);
            fn world_delete_dataset(&self, id: &str) -> () => delete(&format!("/world/datasets/{}", seg(id)));
            fn world_episodes(&self, id: &str, split: Option<Split>, offset: u64, limit: u64) -> WorldEpisodePage => get(&world::episodes_path(id, split, offset, limit));
            fn world_episode(&self, id: &str, episode_id: &str) -> WorldEpisodeDetail => get(&format!("/world/datasets/{}/episodes/{}", seg(id), seg(episode_id)));
            fn world_episode_frame(&self, id: &str, episode_id: &str, frame: u32) -> ImageData => get_image(&format!("/world/datasets/{}/episodes/{}/frames/{frame}", seg(id), seg(episode_id)), None);
            fn world_runs(&self) -> WorldRunList => get("/world/runs");
            #[allow(dead_code)]
            fn world_run(&self, id: &str) -> WorldRun => get(&format!("/world/runs/{}", seg(id)));
            fn world_create_run(&self, req: &WorldTrainConfig) -> WorldRun => post("/world/runs", req);
            fn world_stop_run(&self, id: &str) -> WorldRun => post_empty(&format!("/world/runs/{}/stop", seg(id)));
            fn world_delete_run(&self, id: &str) -> () => delete(&format!("/world/runs/{}", seg(id)));
            fn world_run_metrics(&self, id: &str) -> WorldRunMetrics => get(&format!("/world/runs/{}/metrics", seg(id)));
            fn world_models(&self) -> WorldModelList => get("/world/models");
            #[allow(dead_code)]
            fn world_model(&self, id: &str) -> WorldModel => get(&format!("/world/models/{}", seg(id)));
            fn world_eval_model(&self, id: &str, req: &WorldEvalRequest) -> WorldEvalReport => post_slow(&format!("/world/models/{}/eval", seg(id)), req);
            fn world_export_model(&self, id: &str, req: &WorldExportSpec) -> WorldExportResult => post_slow(&format!("/world/models/{}/export", seg(id)), req);
            fn world_create_session(&self, req: &CreateWorldSession) -> WorldSession => post("/world/sessions", req);
            fn world_step_session(&self, id: &str, req: &WorldStepRequest) -> WorldStepResponse => post(&format!("/world/sessions/{}/step", seg(id)), req);
            fn world_reset_session(&self, id: &str, req: &WorldResetRequest) -> WorldSession => post(&format!("/world/sessions/{}/reset", seg(id)), req);
            fn world_rollout_session(&self, id: &str, req: &WorldRolloutRequest) -> WorldRolloutResponse => post_slow(&format!("/world/sessions/{}/rollout", seg(id)), req);
            fn world_session_frame(&self, id: &str, key: &str) -> ImageData => get_image(&format!("/world/sessions/{}/frames/{}", seg(id), seg(key)), None);
            fn world_delete_session(&self, id: &str) -> () => delete(&format!("/world/sessions/{}", seg(id)));
        }
        $emit! { @fallback no_rl();
            fn rl_agents(&self) -> Vec<LabelAgent> => get_field("/rl/agents", LabelAgentList, agents);
            fn rl_base_models(&self) -> Vec<RlBaseModel> => get_field("/rl/base-models", RlBaseModelList, models);
            #[allow(dead_code)]
            fn register_rl_base_model(&self, req: &RegisterRlBaseModel) -> RlBaseModel => post("/rl/base-models", req);
            fn rl_envs(&self) -> Vec<RlEnv> => get_field("/rl/envs", RlEnvList, envs);
            fn generate_rl_envs(&self, req: &GenerateRlEnvsRequest) -> GenerateRlEnvsResponse => post_slow("/rl/envs/generate", req);
            fn delete_rl_env(&self, id: &str) -> () => delete(&format!("/rl/envs/{}", seg(id)));
            fn rl_env_preview(&self, id: &str, seed: u64) -> Vec<u8> => get_image_bytes(&format!("/rl/envs/{}/preview?seed={seed}", seg(id)));
            fn rl_runs(&self) -> Vec<RlRun> => get_field("/rl/runs", RlRunList, runs);
            fn create_rl_run(&self, cfg: &RlRunConfig) -> RlRun => post("/rl/runs", cfg);
            #[allow(dead_code)]
            fn rl_run(&self, id: &str) -> RlRun => get(&format!("/rl/runs/{}", seg(id)));
            fn stop_rl_run(&self, id: &str) -> RlRun => post_empty(&format!("/rl/runs/{}/stop", seg(id)));
            fn delete_rl_run(&self, id: &str) -> () => delete(&format!("/rl/runs/{}", seg(id)));
            fn rl_run_metrics(&self, id: &str) -> RlRunMetrics => get(&format!("/rl/runs/{}/metrics", seg(id)));
            fn rl_run_events(&self, id: &str) -> RlSubscription => sse_stream(&format!("/rl/runs/{}/events", seg(id)), RlEvent::from_sse, rl::is_final);
            fn rl_policies(&self) -> Vec<RlPolicy> => get_field("/rl/policies", RlPolicyList, policies);
            fn delete_rl_policy(&self, id: &str) -> () => delete(&format!("/rl/policies/{}", seg(id)));
        }
    };
}
pub(super) use optional_routes;

macro_rules! http_routes {
    (@body $self:ident, get_field($path:expr, $wrap:ty, $field:ident)) => {
        $self.get::<$wrap>($path).map(|list| list.$field)
    };
    (@body $self:ident, $method:ident($($arg:expr),* $(,)?)) => {
        $self.$method($($arg),*)
    };
    (@route $name:ident($($params:tt)*) -> $ret:ty => manual()) => {};
    (@route $name:ident(&$self:ident $(, $arg:ident : $ty:ty)*) -> $ret:ty => $kind:ident($($args:tt)+)) => {
        fn $name(&$self $(, $arg : $ty)*) -> ApiResult<$ret> { http_routes!(@body $self, $kind($($args)+)) }
    };
    ($(@fallback $err:expr;)? $(
        $(#[$meta:meta])* fn $name:ident($($params:tt)*) -> $ret:ty => $kind:ident $args:tt;
    )+) => {
        $(http_routes!(@route $name($($params)*) -> $ret => $kind $args);)+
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

    optional_routes!(http_routes);

    http_routes! {
        fn system(&self) -> SystemResponse => get("/system");
        fn datasets(&self) -> Vec<Dataset> => get_field("/datasets", folo_api::DatasetList, datasets);
        fn dataset(&self, id: &str) -> Dataset => get(&format!("/datasets/{}", seg(id)));
        fn models(&self) -> Vec<Model> => get_field("/models", folo_api::ModelList, models);
        fn model_eval(&self, id: &str) -> ModelEval => get(&format!("/models/{}/eval", seg(id)));
        fn profile_model(&self, id: &str, req: &InferenceProfileRequest) -> InferenceProfileReport => post_slow(&format!("/models/{}/profile", seg(id)), req);
        fn runs(&self) -> Vec<Run> => get_field("/runs", folo_api::RunList, runs);
        fn run(&self, id: &str) -> Run => get(&format!("/runs/{}", seg(id)));
        fn create_run(&self, config: TrainConfig) -> Run => post("/runs", &config);
        fn resume_run(&self, id: &str) -> Run => post("/runs", &serde_json::json!({ "resume_run_id": id }));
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
        fn image(&self, dataset_id: &str, image_id: &str, thumb: Option<u32>) -> ImageData => get_image(&format!("/datasets/{}/images/{}", seg(dataset_id), seg(image_id)), thumb);
        fn metrics(&self, id: &str) -> RunMetrics => get(&format!("/runs/{}/metrics", seg(id)));
        fn logs(&self, id: &str) -> RunLogs => get(&format!("/runs/{}/logs?limit=1000", seg(id)));
        fn samples(&self, id: &str, epoch: Option<u32>) -> RunSamples => get(&format!("/runs/{}/samples{}", seg(id), epoch.map_or(String::new(), |e| format!("?epoch={e}"))));
        fn events(&self, id: &str) -> Subscription => sse_stream(&format!("/runs/{}/events", seg(id)), RunEvent::from_sse, |ev| matches!(ev, RunEvent::Status(s) if !s.status.is_active()));
        fn create_generated_bench(&self, req: &CreateGeneratedBench) -> Bench => post_slow("/bench/benchmarks", req);
    }

    fn val_thresholds(
        &self,
        model_id: &str,
        dataset_id: &str,
        split: Split,
    ) -> ApiResult<Option<folo_vision::ThresholdCalibration>> {
        #[derive(serde::Deserialize)]
        struct Resp {
            #[serde(default)]
            thresholds: Option<folo_vision::ThresholdCalibration>,
        }
        let body = serde_json::json!({ "model_id": model_id, "dataset_id": dataset_id, "split": split });
        Ok(self.post_slow::<_, Resp>("/val", &body)?.thresholds)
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
        let mut body =
            serde_json::Map::from_iter([("format".into(), serde_json::json!(folo_api::ExportFormat::Onnx))]);
        let both = opts.dynamic_batch && opts.dynamic_hw;
        for (k, on) in [
            ("decode", opts.decode),
            ("dynamic", both),
            ("dynamic_batch", !both && opts.dynamic_batch),
            ("dynamic_hw", !both && opts.dynamic_hw),
            ("half", opts.half),
        ] {
            if on {
                body.insert(k.into(), true.into());
            }
        }
        self.post(&format!("/models/{}/export", seg(id)), &body)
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

    fn forget_model_arch(&self, id: &str, run_id: Option<&str>) {
        let mut cache = self.arch_cache.lock().unwrap();
        cache.generation = cache.generation.wrapping_add(1);
        cache.models.remove(id);
        if let Some(rid) = run_id {
            cache.runs.remove(rid);
        }
    }

    fn run_preemption(&self, id: &str) -> ApiResult<Option<RunPreemption>> {
        #[derive(serde::Deserialize)]
        struct Detail {
            cloud_preemption: Option<RunPreemption>,
        }
        Ok(self.get::<Detail>(&format!("/runs/{}", seg(id)))?.cloud_preemption)
    }

    fn create_run_with_options(
        &self,
        config: TrainConfig,
        arch_override: Option<&str>,
        retries: Option<u32>,
    ) -> ApiResult<Run> {
        if arch_override.is_none() && retries.is_none() {
            return self.create_run(config);
        }
        let cache_gen = self.arch_gen();
        let run: Run = self.post("/runs", &Self::run_body(&config, arch_override, retries)?)?;
        if let Some(arch) = arch_override {
            self.cache_arch(cache_gen, Some(run.id.clone()), run.model_id.clone(), arch.into());
        }
        Ok(run)
    }

    fn estimate_run_with_arch(
        &self,
        config: &TrainConfig,
        arch_override: Option<&str>,
    ) -> ApiResult<RunEstimate> {
        match arch_override {
            None => self.estimate_run(config),
            Some(arch) => self.post("/runs/estimate", &Self::run_body(config, Some(arch), None)?),
        }
    }

    fn run_cli(&self, id: &str) -> ApiResult<CliCommand> {
        let cache_gen = self.arch_gen();
        let cmd: CliCommand = self.get(&format!("/runs/{}/cli", seg(id)))?;
        if let Some(arch) = crate::arch::ModelArch::from_cli_argv(&cmd.argv) {
            self.cache_arch(cache_gen, Some(id.to_string()), None, arch.as_str().to_string());
        }
        Ok(cmd)
    }

    fn images(&self, id: &str, q: &ImageQuery) -> ApiResult<ImagePage> {
        let base = format!("/datasets/{}/images", seg(id));
        let (total, images) = self.paged(
            q.offset,
            q.limit,
            |offset, limit| {
                let mut path = format!("{base}?offset={offset}&limit={limit}");
                if let Some(s) = q.split {
                    path.push_str(&format!("&split={}", s.as_str()));
                }
                if let Some(c) = q.class {
                    path.push_str(&format!("&class={c}"));
                }
                path
            },
            |p: ImagePage| (p.total, p.images),
        )?;
        Ok(ImagePage { total, images })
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
        let mut path = format!("/bench/benchmarks/{}/images/{}", seg(id), seg(image_id));
        if let Some((c, s)) = condition {
            path.push_str(&format!("?condition={}&severity={s}", seg(c)));
        }
        self.get_image(&path, thumb)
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

    fn model_weights(&self, id: &str, etag: Option<&str>) -> ApiResult<Option<Weights>> {
        let url = self.url(&format!("/models/{}/weights?format=f16", seg(id)));
        let headers = Duration::from_secs(if etag.is_some() { 15 } else { 300 });
        let mut req = build_agent(Some(Duration::from_secs(600)), Some(headers), None).get(&url);
        if let Some(e) = etag {
            req = req.header("If-None-Match", e);
        }
        let resp = req.call().map_err(|e| self.unreachable(&e))?;
        if resp.status().as_u16() == 304 {
            return Ok(None);
        }
        let mut resp = self.check_status(resp)?;
        let etag = resp.headers().get("etag").and_then(|v| v.to_str().ok()).unwrap_or_default().to_string();
        let bytes = resp
            .body_mut()
            .with_config()
            .limit(2 << 30)
            .read_to_vec()
            .map_err(|e| self.body_failed(e, ""))?;
        Ok(Some(Weights { bytes, etag }))
    }

    fn predict(&self, req: &PredictRequest) -> ApiResult<PredictResponse> {
        let per_class = req.per_class_conf.as_ref().filter(|m| !m.is_empty());
        let wire_iou = (req.iou_override || req.preset.is_none()).then_some(req.iou);
        match &req.input {
            PredictInput::Dataset { dataset_id, image_id } => {
                #[derive(serde::Serialize)]
                struct Body<'a, P: serde::Serialize> {
                    model_id: &'a str,
                    dataset_id: &'a str,
                    image_id: &'a str,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    preset: Option<InferencePreset>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    tile: Option<&'a folo_vision::TileConfig>,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    tta: Option<&'a folo_vision::TtaConfig>,
                    conf: f32,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    iou: Option<f32>,
                    max_det: u32,
                    #[serde(skip_serializing_if = "Option::is_none")]
                    per_class_conf: Option<&'a P>,
                    #[serde(skip_serializing_if = "std::ops::Not::not")]
                    conf_inclusive: bool,
                }
                self.post(
                    "/predict",
                    &Body {
                        model_id: &req.model_id,
                        dataset_id,
                        image_id,
                        preset: req.preset,
                        tile: req.options.tile.as_ref(),
                        tta: req.options.tta.as_ref(),
                        conf: req.conf,
                        iou: wire_iou,
                        max_det: req.max_det,
                        per_class_conf: per_class,
                        conf_inclusive: req.conf_inclusive,
                    },
                )
            }
            PredictInput::File { name, bytes } => {
                use std::io::Write;
                let boundary = format!("folo-{:016x}", crate::synth::hash(name) ^ bytes.len() as u64);
                let mut body = Vec::with_capacity(bytes.len() + 1024);
                let mut field = |k: &str, v: &str| {
                    let _ = write!(
                        body,
                        "--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
                    );
                };
                for (k, v) in [
                    ("model_id", req.model_id.as_str()),
                    ("conf", &req.conf.to_string()),
                    ("max_det", &req.max_det.to_string()),
                ] {
                    field(k, v);
                }
                if let Some(preset) = req.preset {
                    field("preset", preset.as_str());
                }
                if let Some(iou) = wire_iou {
                    field("iou", &iou.to_string());
                }
                if let Some(encoded) = per_class.and_then(|m| serde_json::to_string(m).ok()) {
                    field("per_class_conf", &encoded);
                }
                if req.conf_inclusive {
                    field("conf_inclusive", "true");
                }
                let encode = |e: serde_json::Error| ApiError::new("invalid_predict_options", e.to_string());
                if let Some(tile) = &req.options.tile {
                    field("tile", &serde_json::to_string(tile).map_err(encode)?);
                }
                if let Some(tta) = &req.options.tta {
                    field("tta", &serde_json::to_string(tta).map_err(encode)?);
                }
                let safe_name = name.replace(['"', '\r', '\n'], "_");
                let _ = write!(
                    body,
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{safe_name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                );
                body.extend_from_slice(bytes);
                let _ = write!(body, "\r\n--{boundary}--\r\n");
                let resp = self
                    .agent
                    .post(&self.url("/predict"))
                    .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
                    .send(&body[..])
                    .map_err(|e| self.unreachable(&e))?;
                self.decode(resp)
            }
        }
    }
}

#[cfg(test)]
mod tests;
