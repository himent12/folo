//! The harness: scripted agents, a server on a home folder, HTTP helpers, images and jobs.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::Request;
use folo_server::RealStore;
use folo_server::api::*;
use folo_server::label::agent::{Failure, fault_hint};
use folo_server::label::{Agent, AgentError, AgentReply, AgentRequest};
use serde_json::{Value, json};

pub(super) use crate::common::{Http, png_bytes as png, wait_async};

pub(super) enum Step {
    Reply(String),
    Fail(&'static str),
    FailPaid(&'static str),
    FailStatus(&'static str, u16),
    Timeout,
    Hold,
    Until(Arc<AtomicBool>),
}

#[derive(Clone, Debug)]
pub(super) struct Asked {
    pub(super) prompt: String,
    pub(super) images: usize,
    pub(super) model: Option<String>,
    pub(super) effort: LabelEffort,
    pub(super) fast: bool,
}

pub(super) struct Scripted {
    id: LabelAgentId,
    available: bool,
    steps: Mutex<VecDeque<Step>>,
    pub(super) asked: Mutex<Vec<Asked>>,
    calls: AtomicUsize,
    pub(super) slow_probe: Mutex<Option<(Arc<AtomicBool>, Arc<AtomicBool>)>>,
}

impl Scripted {
    fn new(id: LabelAgentId, available: bool, steps: Vec<Step>) -> Arc<Self> {
        Arc::new(Self {
            id,
            available,
            steps: Mutex::new(steps.into()),
            asked: Mutex::default(),
            calls: AtomicUsize::new(0),
            slow_probe: Mutex::default(),
        })
    }
    pub(super) fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
    pub(super) async fn wait_calls(&self, n: usize) {
        wait_async(&format!("{n} calls"), Duration::from_secs(20), || async {
            (self.calls() == n).then_some(())
        })
        .await;
    }
}

pub(super) fn boxes_reply(images: usize, label: &str) -> String {
    let entries: Vec<Value> = (1..=images)
        .map(|i| json!({ "image": i, "boxes": [{ "label": label, "box": [50, 10, 150, 60] }] }))
        .collect();
    json!({ "images": entries }).to_string()
}

pub(super) fn paid() -> LabelUsage {
    LabelUsage {
        calls: 1,
        input_tokens: 300,
        cached_input_tokens: 0,
        output_tokens: 0,
        cost_usd: Some(0.002),
    }
}

impl Agent for Scripted {
    fn id(&self) -> LabelAgentId {
        self.id
    }
    fn info(&self) -> LabelAgent {
        if let Some((begun, go)) = self.slow_probe.lock().unwrap().take() {
            begun.store(true, Ordering::SeqCst);
            while !go.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        LabelAgent {
            id: self.id,
            name: self.id.display_name().into(),
            available: self.available,
            version: self.available.then(|| "1.0.0".into()),
            models: vec![LabelModel { id: "small".into(), label: "Small".into(), fast: false }],
            default_model: Some("small".into()),
            default_effort: LabelEffort::Medium,
            fast: false,
            hint: (!self.available).then(|| "install it".into()),
        }
    }
    fn default_batch(&self) -> usize {
        2
    }
    fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert!(req.scratch.is_dir() && req.images.iter().all(|j| j.starts_with(&[0xff, 0xd8])));
        self.asked.lock().unwrap().push(Asked {
            prompt: req.prompt.to_string(),
            images: req.images.len(),
            model: req.model.map(str::to_string),
            effort: req.effort,
            fast: req.fast,
        });
        let step = self.steps.lock().unwrap().pop_front();
        let text = match step {
            Some(Step::Reply(text)) => text,
            Some(Step::Fail(why)) => return Err(AgentError::failed(why)),
            Some(Step::FailPaid(why)) => {
                return Err(AgentError::Failed(Failure { used: paid(), ..Failure::new(why) }));
            }
            Some(Step::FailStatus(why, s)) => {
                return Err(AgentError::Failed(Failure { status: Some(s), ..Failure::new(why) }));
            }
            Some(Step::Timeout) => return Err(AgentError::Timeout(Default::default())),
            Some(Step::Hold) => {
                while !req.cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                return Err(AgentError::Cancelled(Default::default()));
            }
            Some(Step::Until(_)) | None => {
                if let Some(Step::Until(open)) = &step {
                    while !open.load(Ordering::SeqCst) {
                        if req.cancel.load(Ordering::Relaxed) {
                            return Err(AgentError::Cancelled(Default::default()));
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                let first = req.prompt.lines().next().unwrap().trim_start_matches("Classes: ");
                boxes_reply(req.images.len(), first.split(", ").next().unwrap())
            }
        };
        let usage = LabelUsage {
            calls: 1,
            input_tokens: 1000,
            cached_input_tokens: 400,
            output_tokens: 50,
            cost_usd: Some(0.01),
        };
        Ok(AgentReply { text, usage })
    }
    fn hint(&self, message: &str) -> Option<String> {
        message.contains("/login").then(|| "sign in first".into()).or_else(|| fault_hint(message, None))
    }
}

pub(super) struct Fixture {
    pub(super) app: Http,
    pub(super) store: Arc<RealStore>,
    pub(super) agent: Arc<Scripted>,
}

impl Fixture {
    pub(super) async fn job_with_images(&self, n: u8) -> LabelJob {
        let body =
            json!({ "name": "street", "classes": ["car", "person"], "instructions": "Only parked cars." });
        let job: LabelJob = self.app.post("/api/label/jobs", body).await;
        if n == 0 {
            return job;
        }
        let files: Vec<(String, Vec<u8>)> =
            (0..n).map(|i| (format!("img{i}.png"), png(i, 200, 100))).collect();
        let refs: Vec<(&str, Vec<u8>)> = files.iter().map(|(k, b)| (k.as_str(), b.clone())).collect();
        let added: LabelImagesAdded =
            self.app.ok(upload(&format!("/api/label/jobs/{}/images", job.id), &refs)).await;
        assert_eq!((added.added.len(), added.skipped.len()), (n as usize, 0));
        added.job
    }
    pub(super) async fn start(&self, id: &str, body: Value) -> LabelJob {
        self.app.post(&format!("/api/label/jobs/{id}/start"), body).await
    }
    pub(super) async fn run_idle(&self, id: &str, body: Value) -> LabelJob {
        self.start(id, body).await;
        self.idle(id).await
    }
    pub(super) async fn claude(&self, id: &str) -> LabelJob {
        self.run_idle(id, json!({ "agent": "claude" })).await
    }
    pub(super) async fn idle(&self, id: &str) -> LabelJob {
        let uri = format!("/api/label/jobs/{id}");
        wait_async(&format!("job {id} idle"), Duration::from_secs(20), || async {
            let j: LabelJob = self.app.get(&uri).await;
            (j.status == LabelJobStatus::Idle).then_some(j)
        })
        .await
    }
    pub(super) async fn job(&self, id: &str) -> LabelJob {
        self.app.get(&format!("/api/label/jobs/{id}")).await
    }
    pub(super) async fn images(&self, id: &str, q: &str) -> LabelImagePage {
        self.app.get(&format!("/api/label/jobs/{id}/images{q}")).await
    }
    pub(super) async fn logs(&self, id: &str) -> RunLogs {
        self.app.get(&format!("/api/label/jobs/{id}/logs")).await
    }
    pub(super) async fn put_img(&self, job: &str, img: &str, body: Value) -> LabelImage {
        self.app.put(&format!("/api/label/jobs/{job}/images/{img}"), body).await
    }
    pub(super) async fn review(&self, job: &str, body: Value) -> LabelReviewResult {
        self.app.post(&format!("/api/label/jobs/{job}/review"), body).await
    }
}

pub(super) fn fixture(home: &Path, steps: Vec<Step>) -> Fixture {
    fixture_with(home, steps, |s| s)
}

pub(super) fn fixture_with(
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

pub(super) fn upload(uri: &str, files: &[(&str, Vec<u8>)]) -> Request<Body> {
    let parts: Vec<(&str, &str, Option<&str>, &[u8])> =
        files.iter().map(|(n, b)| ("image", *n, Some("application/octet-stream"), b.as_slice())).collect();
    crate::common::multipart(uri, &[], &parts)
}
