//! A `remote` connection: a FOLO server used as it is, and worker runs whose answer was lost.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use folo_server::api::*;
use folo_server::store::MetricsQuery;
use folo_server::{Options, RealStore, Server, Store, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::harness::{
    Live, dataset, epochs, fast, finished, log_of, logged, no_gpu, phase, resume, run_of, until,
};

async fn remote_gate(
    State((busy, lose, worker)): State<(Arc<AtomicBool>, Arc<AtomicBool>, Arc<RealStore>)>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == axum::http::Method::POST && req.uri().path() == "/api/runs" {
        if busy.swap(false, Ordering::SeqCst) {
            return (StatusCode::SERVICE_UNAVAILABLE, "proxy: busy").into_response();
        }
        if lose.swap(false, Ordering::SeqCst) {
            let _created = next.run(req).await;
            while worker.list_runs().unwrap().iter().any(|r| r.status.is_active()) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            return (StatusCode::BAD_GATEWAY, "proxy: the answer was lost").into_response();
        }
    }
    next.run(req).await
}

struct RemoteEnv {
    store: Arc<RealStore>,
    worker: Arc<RealStore>,
    busy: Arc<AtomicBool>,
    lose: Arc<AtomicBool>,
    ds: Dataset,
    conn: CloudConnection,
    home: PathBuf,
    _live: Live,
    _dir: TestDir,
}

impl RemoteEnv {
    fn new(tag: &str) -> Self {
        no_gpu();
        let dir = TestDir::new(tag);
        let worker =
            Arc::new(RealStore::open(dir.join("worker")).recheck_every(Duration::ZERO).device("cpu"));
        let (busy, lose) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let options = Options { token: Token::new("remote-token-0123456789"), ..Options::default() };
        let router = Server::new(worker.clone(), options).router().layer(
            axum::middleware::from_fn_with_state((busy.clone(), lose.clone(), worker.clone()), remote_gate),
        );
        let live = Live::start(router);
        let home = dir.join("home");
        let store = Arc::new(
            RealStore::open_with_cloud(home.clone(), folo_cloud::providers(), fast())
                .recheck_every(Duration::ZERO),
        );
        let ds = dataset(&store);
        let values = BTreeMap::from([
            ("url".into(), live.url.clone()),
            ("token".into(), "remote-token-0123456789".into()),
        ]);
        let conn = store
            .connect_cloud(ConnectCloud { provider: "remote".into(), name: String::new(), values })
            .unwrap();
        Self { store, worker, busy, lose, ds, conn, home, _live: live, _dir: dir }
    }

    fn config(&self, epochs: u32, batch: u32, weights: Option<&str>) -> TrainConfig {
        serde_json::from_value(json!({
            "dataset_id": self.ds.id, "epochs": epochs, "batch": batch, "imgsz": 64,
            "augment": { "close_mosaic": 1 }, "weights": weights,
            "compute": { "connection_id": self.conn.id, "offer_id": "cpu" }
        }))
        .unwrap()
    }
}

#[test]
fn a_remote_server_is_used_as_it_is_and_keeps_the_dataset() {
    let r = RemoteEnv::new("cloud-remote");
    assert_eq!(r.conn.values["token"], "••••6789");
    let offers = r.store.cloud_offers(&r.conn.id, false).unwrap().offers;
    assert_eq!((offers.len(), offers[0].id.as_str(), offers[0].price_per_hour), (1, "cpu", None));
    let cfg = r.config(1, 4, None);
    for n in 0..2 {
        let run = r.store.create_run(cfg.clone()).unwrap();
        assert_eq!(phase(&run), CloudPhase::Booting);
        let done = finished(&r.store, &run.id);
        assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&r.store, &run.id));
        let c = done.cloud.unwrap();
        assert!(c.instance_id.is_none() && c.cost_usd.is_none());
        assert_eq!(logged(&r.store, &run.id, "the worker already has this dataset"), n == 1);
    }
    assert!(r.store.cloud_instances().unwrap().is_empty());
    assert_eq!((r.worker.list_datasets().unwrap().len(), r.worker.list_runs().unwrap().len()), (1, 2));
}

#[test]
fn a_run_resumed_on_a_remote_server_does_not_take_its_old_worker_run_for_the_new_one() {
    let r = RemoteEnv::new("cloud-remote-resume");
    r.worker.hold_runs_after_epochs(true);
    let run = r.store.create_run(r.config(2, 2, None)).unwrap();
    until("epoch 1 here", || run_of(&r.store, &run.id).best);
    r.store.stop_run(&run.id).unwrap();
    assert_eq!(finished(&r.store, &run.id).status, RunStatus::Stopped);
    r.worker.hold_runs_after_epochs(false);

    r.busy.store(true, Ordering::SeqCst);
    resume(&r.store, &run.id, json!({}));
    assert_eq!(finished(&r.store, &run.id).status, RunStatus::Completed);
    assert!(!r.busy.load(Ordering::SeqCst));
    assert_eq!(r.worker.list_runs().unwrap().len(), 2);
    assert_eq!(epochs(&r.store.run_metrics(&run.id, &MetricsQuery::default()).unwrap()), [1, 2]);
}

#[test]
fn a_worker_run_that_completed_before_its_lost_answer_was_found_is_not_trained_again() {
    let r = RemoteEnv::new("cloud-lost-start");
    r.lose.store(true, Ordering::SeqCst);
    let run = r.store.create_run(r.config(1, 2, None)).unwrap();
    assert_eq!(finished(&r.store, &run.id).status, RunStatus::Completed);
    assert!(!r.lose.load(Ordering::SeqCst));
    assert_eq!(r.worker.list_runs().unwrap().len(), 1);
    assert_eq!(epochs(&r.store.run_metrics(&run.id, &MetricsQuery::default()).unwrap()), [1]);
}

#[test]
fn a_worker_run_that_failed_before_its_lost_answer_was_found_is_not_posted_again() {
    let r = RemoteEnv::new("cloud-lost-failed");
    let run = r.store.create_run(r.config(1, 2, None)).unwrap();
    assert_eq!(finished(&r.store, &run.id).status, RunStatus::Completed);
    let best = std::fs::read(r.home.join("runs").join(&run.id).join("weights/best.folo")).unwrap();
    let n = u64::from_le_bytes(best[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&best[8..8 + n]).unwrap();
    let tensors: Value = serde_json::from_str(header.trim_end()).unwrap();
    let name = tensors.as_object().unwrap().keys().find(|k| k.starts_with("backbone.")).unwrap().clone();
    let renamed = format!("{}~", &name[..name.len() - 1]);
    let header = header.replacen(&format!("\"{name}\""), &format!("\"{renamed}\""), 1);
    std::fs::create_dir_all(r.home.join("models")).unwrap();
    std::fs::write(
        r.home.join("models/broken.folo"),
        [&best[..8], header.as_bytes(), &best[8 + n..]].concat(),
    )
    .unwrap();
    let broken = r.store.list_models().unwrap().into_iter().find(|m| m.name == "broken").unwrap().id;

    r.lose.store(true, Ordering::SeqCst);
    let run = r.store.create_run(r.config(1, 2, Some(&broken))).unwrap();
    let done = finished(&r.store, &run.id);
    assert!(!r.lose.load(Ordering::SeqCst));
    let w = r.worker.list_runs().unwrap();
    let failed: Vec<&Run> = w.iter().filter(|x| x.status == RunStatus::Failed).collect();
    assert_eq!(
        (w.len(), failed.len(), done.status, &done.error_code),
        (2, 1, RunStatus::Failed, &failed[0].error_code)
    );
}

#[test]
fn a_64_char_run_name_succeeds_on_a_remote_worker() {
    let r = RemoteEnv::new("cloud-remote-long-name");
    let mut cfg = r.config(1, 2, None);
    cfg.name = "x".repeat(folo_server::store::MAX_RUN_NAME_CHARS);
    let run = r.store.create_run(cfg).unwrap();
    assert_eq!(finished(&r.store, &run.id).status, RunStatus::Completed);
    let wr = r.worker.list_runs().unwrap();
    assert!(wr.len() == 1 && wr[0].name.chars().count() <= folo_server::store::MAX_RUN_NAME_CHARS);
    assert!(wr[0].name.ends_with(&format!(" ({})", run.id)));
}

#[test]
fn a_modified_worker_dataset_is_reuploaded_instead_of_reused() {
    let r = RemoteEnv::new("cloud-remote-modified-ds");
    let run1 = r.store.create_run(r.config(1, 2, None)).unwrap();
    assert_eq!(finished(&r.store, &run1.id).status, RunStatus::Completed);
    let worker_ds = r.worker.list_datasets().unwrap();
    assert_eq!(worker_ds.len(), 1);
    for entry in std::fs::read_dir(std::path::Path::new(&worker_ds[0].path).join("labels/val")).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            std::fs::write(p, "").unwrap();
        }
    }
    let run2 = r.store.create_run(r.config(1, 2, None)).unwrap();
    assert_eq!(finished(&r.store, &run2.id).status, RunStatus::Completed);
    assert!(!logged(&r.store, &run2.id, "the worker already has this dataset; nothing to send"));
    assert_eq!(r.worker.list_datasets().unwrap().len(), 2);
    let ds_ids: std::collections::HashSet<String> =
        r.worker.list_runs().unwrap().into_iter().map(|x| x.config.dataset_id).collect();
    assert_eq!(ds_ids.len(), 2);
}
