//! The benchmark test harness: scripted agents, CPU server fixture, datasets, models, events, and predictions.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use folo_server::api::*;
use folo_server::label::agent::{Failure, fault_hint};
use folo_server::label::{Agent, AgentError, AgentReply, AgentRequest};
use folo_server::{Options, RealStore, Server};
use folo_test_support::TestDir;
use serde_json::{Value, json};

pub(super) use super::common::{Http, SseStream, multipart, patch_json, post_req, wait_async, walk_files};

pub(super) const TIMEOUT: Duration = Duration::from_secs(300);

pub(super) enum Step {
    Reply(String),
    Fail(&'static str),
    FailPaid(&'static str),
    FailStatus(&'static str, u16),
    Hold,
}

pub(super) struct Scripted {
    id: LabelAgentId,
    available: bool,
    steps: Mutex<VecDeque<Step>>,
    pub(super) calls: AtomicUsize,
    pub(super) prompts: Mutex<Vec<(String, usize)>>,
    pub(super) systems: Mutex<Vec<String>>,
    pub(super) schemas: Mutex<Vec<Value>>,
}

impl Scripted {
    fn new(id: LabelAgentId, available: bool) -> Arc<Self> {
        Arc::new(Self {
            id,
            available,
            steps: Mutex::default(),
            calls: AtomicUsize::new(0),
            prompts: Mutex::default(),
            systems: Mutex::default(),
            schemas: Mutex::default(),
        })
    }

    pub(super) fn script(&self, steps: Vec<Step>) {
        *self.steps.lock().unwrap() = steps.into();
    }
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
    fn default_batch(&self) -> usize {
        2
    }

    fn info(&self) -> LabelAgent {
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

    fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert!(req.scratch.is_dir(), "scratch folder exists");
        assert!(req.images.iter().all(|j| j.starts_with(&[0xff, 0xd8])), "images arrive as JPEG");
        self.prompts.lock().unwrap().push((req.prompt.to_string(), req.images.len()));
        self.systems.lock().unwrap().push(req.system.to_string());
        self.schemas.lock().unwrap().push(req.schema.clone());
        let text = match self.steps.lock().unwrap().pop_front() {
            Some(Step::Reply(t)) => t,
            Some(Step::Fail(w)) => return Err(AgentError::failed(w)),
            Some(Step::FailPaid(w)) => {
                return Err(AgentError::Failed(Failure { used: paid(), ..Failure::new(w) }));
            }
            Some(Step::FailStatus(w, s)) => {
                return Err(AgentError::Failed(Failure { status: Some(s), ..Failure::new(w) }));
            }
            Some(Step::Hold) => {
                while !req.cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                return Err(AgentError::Cancelled(Default::default()));
            }
            None => {
                let first = req
                    .prompt
                    .lines()
                    .next()
                    .unwrap()
                    .trim_start_matches("Classes: ")
                    .split(", ")
                    .next()
                    .unwrap();
                let entries: Vec<Value> = (1..=req.images.len())
                    .map(|i| json!({ "image": i, "boxes": [{ "label": first, "box": [50, 10, 150, 60] }] }))
                    .collect();
                json!({ "images": entries }).to_string()
            }
        };
        Ok(AgentReply {
            text,
            usage: LabelUsage {
                calls: 1,
                input_tokens: 1000,
                cached_input_tokens: 400,
                output_tokens: 50,
                cost_usd: Some(0.01),
            },
        })
    }

    fn hint(&self, msg: &str) -> Option<String> {
        msg.contains("/login").then(|| "sign in first".into()).or_else(|| fault_hint(msg, None))
    }
}

pub(super) struct Fixture {
    pub(super) c: Http,
    pub(super) store: Arc<RealStore>,
    pub(super) agent: Arc<Scripted>,
}

impl Fixture {
    pub(super) fn new(home: &Path) -> Self {
        Self::with(home, |s| s)
    }

    pub(super) fn with(home: &Path, change: impl FnOnce(RealStore) -> RealStore) -> Self {
        let agent = Scripted::new(LabelAgentId::Claude, true);
        let store = Arc::new(change(
            RealStore::open(home.to_path_buf())
                .recheck_every(Duration::ZERO)
                .device("cpu")
                .label_agents(vec![agent.clone(), Scripted::new(LabelAgentId::Codex, false)])
                .label_transient_backoff(Duration::from_millis(20)),
        ));
        Self { c: Http(Server::new(store.clone(), Options::default()).router()), store, agent }
    }

    pub(super) async fn ds(&self, name: &str, images: u32) -> Dataset {
        self.c.post("/api/datasets/synthetic", json!({ "name": name, "images": images, "imgsz": 64, "classes": ["circle", "square"], "seed": 5 })).await
    }

    pub(super) async fn bench(&self, body: Value) -> Bench {
        self.c.post("/api/bench/benchmarks", body).await
    }

    pub(super) async fn model(
        &self,
        home: &Path,
        name: &str,
        classes: &[&str],
        seed: u64,
        conf: bool,
    ) -> String {
        super::common::save_model(home, name, classes, 64, seed, conf);
        self.c.get::<ModelList>("/api/models").await.models.into_iter().find(|m| m.name == name).unwrap().id
    }

    pub(super) async fn ended(&self, b: &str, id: &str) -> BenchEntry {
        wait_async(&format!("entry {id}"), TIMEOUT, || async {
            let e: BenchEntry = self.c.get(&format!("/api/bench/benchmarks/{b}/entries/{id}")).await;
            (!e.status.is_active()).then_some(e)
        })
        .await
    }

    pub(super) async fn loop_ended(&self, b: &str, id: &str) -> BenchLoop {
        wait_async(&format!("loop {id}"), TIMEOUT, || async {
            let l: BenchLoop = self.c.get(&format!("/api/bench/benchmarks/{b}/loops/{id}")).await;
            (!l.status.is_active()).then_some(l)
        })
        .await
    }

    pub(super) async fn held(&self, b: &str, id: &str) {
        wait_async(&format!("entry {id} held"), TIMEOUT, || async {
            let e: BenchEntry = self.c.get(&format!("/api/bench/benchmarks/{b}/entries/{id}")).await;
            (e.status == BenchEntryStatus::Running && e.progress.done == e.progress.total).then_some(())
        })
        .await;
    }

    pub(super) async fn page(&self, b: &str, q: &str) -> BenchImagePage {
        self.c.get(&format!("/api/bench/benchmarks/{b}/images?limit=1000{q}")).await
    }

    pub(super) async fn events(&self, b: &str) -> SseStream {
        self.c.sse(&format!("/api/bench/benchmarks/{b}/events")).await
    }

    pub(super) async fn small_plan_truth(&self, b: &str, clean_s: f32, cond_s: f32) -> Vec<Value> {
        let mut out = truth_predictions(&self.page(b, "").await.images, None, clean_s);
        for (c, s) in [("haze", 1), ("haze", 3), ("distance", 2)] {
            let moved = self.page(b, &format!("&condition={c}&severity={s}")).await;
            out.extend(truth_predictions(&moved.images, Some((c, s)), cond_s));
        }
        out
    }

    pub(super) async fn entry(&self, b: &str, id: &str) -> BenchEntry {
        self.c.get(&format!("/api/bench/benchmarks/{b}/entries/{id}")).await
    }
    pub(super) async fn result(&self, b: &str, id: &str) -> BenchResult {
        self.c.get(&format!("/api/bench/benchmarks/{b}/entries/{id}/result")).await
    }
    pub(super) async fn gallery(&self, b: &str, id: &str, q: &str) -> BenchEntryImagePage {
        self.c.get(&format!("/api/bench/benchmarks/{b}/entries/{id}/images{q}")).await
    }
    pub(super) async fn stop_entry(&self, b: &str, id: &str) -> BenchEntry {
        self.c.post(&format!("/api/bench/benchmarks/{b}/entries/{id}/stop"), json!({})).await
    }
    pub(super) async fn send_parts(&self, b: &str, id: &str, p: &[Value]) -> BenchEntry {
        self.c.post(&format!("/api/bench/benchmarks/{b}/entries/{id}/predictions"), parts(p)).await
    }
    pub(super) async fn finish_entry(&self, b: &str, id: &str) -> BenchEntry {
        self.c.post(&format!("/api/bench/benchmarks/{b}/entries/{id}/finish"), json!({})).await
    }
    pub(super) async fn run_agent(&self, b: &str, body: Value, steps: Vec<Step>) -> BenchEntry {
        if !steps.is_empty() {
            self.agent.script(steps);
        }
        let e: BenchEntry = self.c.post(&format!("/api/bench/benchmarks/{b}/entries"), body).await;
        self.ended(b, &e.id).await
    }
}

pub(super) async fn setup(tag: &str, images: u32, plan: Value) -> (TestDir, Fixture, Dataset, Bench, String) {
    let t = TestDir::new(tag);
    let f = Fixture::new(&t.join("home"));
    let ds = f.ds("shapes", images).await;
    let body = json!({ "name": "b", "description": "Count the shapes.", "source": { "kind": "dataset", "dataset_id": ds.id }, "plan": plan });
    let b = f.bench(body).await;
    let entries = format!("/api/bench/benchmarks/{}/entries", b.id);
    (t, f, ds, b, entries)
}

pub(super) fn small_plan() -> Value {
    json!({ "conditions": [{ "condition": "haze", "severities": [1, 3] }, { "condition": "distance", "severities": [2], "weight": 2 }] })
}

pub(super) fn truth_predictions(
    images: &[BenchImage],
    variant: Option<(&str, u8)>,
    score: f32,
) -> Vec<Value> {
    images
        .iter()
        .map(|im| {
            let boxes: Vec<Value> = im.boxes.iter()
                .map(|b| json!({ "class": b.class, "score": score, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2 }))
                .collect();
            match variant {
                Some((c, s)) => json!({ "image": im.id, "condition": c, "severity": s, "boxes": boxes }),
                None => json!({ "image": im.id, "boxes": boxes }),
            }
        })
        .collect()
}

pub(super) fn external(name: &str, scored: bool, predictions: Vec<Value>) -> Value {
    json!({ "name": name, "contestant": { "kind": "external", "scored": scored, "predictions": predictions } })
}

pub(super) fn open_entry(name: &str, predictions: Vec<Value>) -> Value {
    json!({ "name": name, "contestant": { "kind": "external", "open": true, "predictions": predictions } })
}

pub(super) fn parts(predictions: &[Value]) -> Value {
    json!({ "predictions": predictions })
}
pub(super) fn axis(score: &BenchScore, axis: BenchAxis) -> Option<f32> {
    score.axes.iter().find(|a| a.axis == axis).unwrap().value
}
