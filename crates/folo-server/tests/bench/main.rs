//! Vision benchmarks end to end over HTTP (docs/API.md, Vision benchmarks; docs/BENCH.md), on the CPU with tiny
//! synthetic datasets, untrained folo-n models, and scripted agents in place of Claude Code and Codex CLIs.

mod agents_restarts;
mod benchmarks;
#[path = "../common/mod.rs"]
mod common;
mod external_loops;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use folo_server::RealStore;
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

pub(crate) use common::{
    Http, Scripted, SseStream, Step, dir_names_opt, hdr, multipart, paid, patch_json, post_req, read_json,
    wait_async, walk_files, write_files,
};

pub(crate) const TIMEOUT: Duration = Duration::from_secs(300);

test_fns! {
    pub(crate) fn b_uri(b: &str) -> String => format!("/api/bench/benchmarks/{b}");
    pub(crate) fn e_uri(b: &str, id: &str) -> String => format!("/api/bench/benchmarks/{b}/entries/{id}");
    pub(crate) fn l_uri(b: &str, id: &str) -> String => format!("/api/bench/benchmarks/{b}/loops/{id}");
    pub(crate) fn claude_req() -> Value => json!({ "contestant": { "kind": "agent", "agent": "claude" } });
    pub(crate) fn model_req(id: &str) -> Value => json!({ "contestant": { "kind": "model", "model_id": id } });
    pub(crate) fn ds_src(id: &str, split: Option<&str>) -> Value => match split { Some(s) => json!({ "kind": "dataset", "dataset_id": id, "split": s }), None => json!({ "kind": "dataset", "dataset_id": id }) };
    pub(crate) fn small_plan() -> Value => json!({ "conditions": [{ "condition": "haze", "severities": [1, 3] }, { "condition": "distance", "severities": [2], "weight": 2 }] });
    pub(crate) fn external(name: &str, scored: bool, predictions: Vec<Value>) -> Value => json!({ "name": name, "contestant": { "kind": "external", "scored": scored, "predictions": predictions } });
    pub(crate) fn open_entry(name: &str, predictions: Vec<Value>) -> Value => json!({ "name": name, "contestant": { "kind": "external", "open": true, "predictions": predictions } });
    pub(crate) fn parts(predictions: &[Value]) -> Value => json!({ "predictions": predictions });
    pub(crate) fn axis(score: &BenchScore, axis: BenchAxis) -> Option<f32> => score.axes.iter().find(|a| a.axis == axis).unwrap().value;
}

pub(crate) struct Fixture {
    pub(crate) c: Http,
    pub(crate) store: Arc<RealStore>,
    pub(crate) agent: Arc<Scripted>,
}

impl Fixture {
    test_fns! {
        pub(crate) fn new(home: &Path) -> Self => Self::with(home, |s| s);
        pub(crate) async fn ds(&self, name: &str, images: u32) -> Dataset => self.c.synth_ds(name, images).await;
        pub(crate) async fn bench(&self, body: Value) -> Bench => self.c.post("/api/bench/benchmarks", body).await;
        /// Lists all benchmarks.
        pub(crate) async fn benches(&self) -> Vec<Bench> => self.c.get::<BenchList>("/api/bench/benchmarks").await.benchmarks;
        /// Fetches one benchmark by id.
        pub(crate) async fn bench_get(&self, b: &str) -> Bench => self.c.get(&b_uri(b)).await;
        /// Updates one benchmark by id.
        pub(crate) async fn bench_put(&self, b: &str, body: Value) -> Bench => self.c.put(&b_uri(b), body).await;
        /// Creates a benchmark entry.
        pub(crate) async fn post_entry(&self, b: &str, body: Value) -> BenchEntry => self.c.post(&format!("{}/entries", b_uri(b)), body).await;
        /// Lists all entries of benchmark `b`.
        pub(crate) async fn entries(&self, b: &str) -> Vec<BenchEntry> => self.c.get::<BenchEntryList>(&format!("{}/entries", b_uri(b))).await.entries;
        /// Lists all self-improvement loops of benchmark `b`.
        pub(crate) async fn loops(&self, b: &str) -> Vec<BenchLoop> => self.c.get::<BenchLoopList>(&format!("{}/loops", b_uri(b))).await.loops;
        /// Fetches one self-improvement loop by id.
        pub(crate) async fn loop_get(&self, b: &str, id: &str) -> BenchLoop => self.c.get(&l_uri(b, id)).await;
        /// Starts a self-improvement loop for benchmark `b`.
        pub(crate) async fn post_loop(&self, b: &str, body: Value) -> BenchLoop => self.c.post(&format!("{}/loops", b_uri(b)), body).await;
        /// Requests stop for self-improvement loop `id`.
        pub(crate) async fn stop_loop(&self, b: &str, id: &str) -> BenchLoop => self.c.post(&format!("{}/stop", l_uri(b, id)), json!({})).await;
        pub(crate) async fn ended(&self, b: &str, id: &str) -> BenchEntry => wait_async(&format!("entry {id}"), TIMEOUT, || async { let e = self.entry(b, id).await; (!e.status.is_active()).then_some(e) }).await;
        pub(crate) async fn held(&self, b: &str, id: &str) => wait_async(&format!("entry {id} held"), TIMEOUT, || async { let e = self.entry(b, id).await; (e.status == BenchEntryStatus::Running && e.progress.done == e.progress.total).then_some(()) }).await;
        pub(crate) async fn page(&self, b: &str, q: &str) -> BenchImagePage => self.c.get(&format!("{}/images?limit=1000{q}", b_uri(b))).await;
        pub(crate) async fn events(&self, b: &str) -> SseStream => self.c.sse(&format!("{}/events", b_uri(b))).await;
        pub(crate) async fn entry(&self, b: &str, id: &str) -> BenchEntry => self.c.get(&e_uri(b, id)).await;
        pub(crate) async fn result(&self, b: &str, id: &str) -> BenchResult => self.c.get(&format!("{}/result", e_uri(b, id))).await;
        pub(crate) async fn gallery(&self, b: &str, id: &str, q: &str) -> BenchEntryImagePage => self.c.get(&format!("{}/images{q}", e_uri(b, id))).await;
        pub(crate) async fn stop_entry(&self, b: &str, id: &str) -> BenchEntry => self.c.post(&format!("{}/stop", e_uri(b, id)), json!({})).await;
        pub(crate) async fn send_parts(&self, b: &str, id: &str, p: &[Value]) -> BenchEntry => self.c.post(&format!("{}/predictions", e_uri(b, id)), parts(p)).await;
        pub(crate) async fn finish_entry(&self, b: &str, id: &str) -> BenchEntry => self.c.post(&format!("{}/finish", e_uri(b, id)), json!({})).await;
    }

    /// Waits until self-improvement loop `id` reaches a terminal status.
    pub(crate) async fn loop_ended(&self, b: &str, id: &str) -> BenchLoop {
        wait_async(&format!("loop {id}"), TIMEOUT, || async {
            let l = self.loop_get(b, id).await;
            (!l.status.is_active()).then_some(l)
        })
        .await
    }

    /// Saves a synthetic detector model under `home` and returns its discovered model id.
    pub(crate) async fn model(
        &self,
        home: &Path,
        name: &str,
        classes: &[&str],
        seed: u64,
        conf: bool,
    ) -> String {
        common::save_model(home, name, classes, 64, seed, conf);
        self.c.model_id(name).await
    }

    /// Scripts the mock agent (if `steps` is non-empty), posts a benchmark entry, and waits for it to end.
    pub(crate) async fn run_agent(&self, b: &str, body: Value, steps: Vec<Step>) -> BenchEntry {
        if !steps.is_empty() {
            self.agent.script(steps);
        }
        let e = self.post_entry(b, body).await;
        self.ended(b, &e.id).await
    }
    pub(crate) fn with(home: &Path, change: impl FnOnce(RealStore) -> RealStore) -> Self {
        let agent = Scripted::new(LabelAgentId::Claude, true, vec![]);
        let missing = Scripted::new(LabelAgentId::Codex, false, vec![]);
        let store = Arc::new(change(
            RealStore::open(home.to_path_buf())
                .recheck_every(Duration::ZERO)
                .device("cpu")
                .label_agents(vec![agent.clone(), missing])
                .label_transient_backoff(Duration::from_millis(20)),
        ));
        Self { c: Http::from_store(store.clone()), store, agent }
    }
    pub(crate) async fn small_plan_truth(&self, b: &str, clean_s: f32, cond_s: f32) -> Vec<Value> {
        let mut out = truth_predictions(&self.page(b, "").await.images, None, clean_s);
        for (c, s) in [("haze", 1), ("haze", 3), ("distance", 2)] {
            let moved = self.page(b, &format!("&condition={c}&severity={s}")).await;
            out.extend(truth_predictions(&moved.images, Some((c, s)), cond_s));
        }
        out
    }
}

pub(crate) async fn setup(tag: &str, images: u32, plan: Value) -> (TestDir, Fixture, Dataset, Bench, String) {
    let t = TestDir::new(tag);
    let f = Fixture::new(&t.join("home"));
    let ds = f.ds("shapes", images).await;
    let b = f
        .bench(json!({ "name": "b", "description": "Count the shapes.", "source": ds_src(&ds.id, None), "plan": plan }))
        .await;
    let entries = format!("{}/entries", b_uri(&b.id));
    (t, f, ds, b, entries)
}

pub(crate) fn truth_predictions(
    images: &[BenchImage],
    variant: Option<(&str, u8)>,
    score: f32,
) -> Vec<Value> {
    images
        .iter()
        .map(|im| {
            let boxes: Vec<Value> = im
                .boxes
                .iter()
                .map(|b| json!({ "class": b.class, "score": score, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2 }))
                .collect();
            match variant {
                Some((c, s)) => json!({ "image": im.id, "condition": c, "severity": s, "boxes": boxes }),
                None => json!({ "image": im.id, "boxes": boxes }),
            }
        })
        .collect()
}
