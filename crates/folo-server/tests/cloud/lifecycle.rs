//! `/api/cloud` HTTP routes, whole cloud run lifecycle, resumes, early stops, refused/lost launches, and
//! `remote` FOLO server connections.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use folo_cloud::ErrorKind;
use folo_server::api::*;
use folo_server::store::MetricsQuery;
use folo_server::{Options, RealStore, Server, Store, Token};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{Http, Live, dir_names_opt, empty_req, merge, walk_files};
use super::harness::{
    Call, Env, Fault, SECRET, TestCloud, dataset, epochs, fast, finished, log_of, logged, no_gpu, phase,
    plane, record, resume, run_of, steps, until,
};

#[tokio::test(flavor = "multi_thread")]
async fn the_cloud_routes_check_redact_cache_and_refuse() {
    no_gpu();
    let t = TestDir::new("cloud-routes");
    let home = t.join("home");
    let cloud = TestCloud::new(&t.join("workers"));
    let store = plane(&home, &cloud, fast());
    let c = Http::from_store(store.clone());

    assert!(c.get::<Value>("/api/system").await["features"].as_array().unwrap().iter().any(|f| f == "cloud"));
    assert_eq!(c.get::<Value>("/api/cloud/providers").await["providers"][0]["id"], "test");

    let conn = |values: Value| json!({ "provider": "test", "values": values });
    c.err_posts(
        "/api/cloud/connections",
        &[
            (json!({ "provider": "nope", "values": {} }), 404, "provider_not_found", ""),
            (conn(json!({})), 400, "invalid_body", "api_key"),
            (conn(json!({ "api_key": SECRET, "region": "x" })), 400, "invalid_body", "region"),
            (conn(json!({ "api_key": "bad-key-0123" })), 422, "cloud_auth_failed", ""),
        ],
    )
    .await;
    assert!(!home.join("cloud/connections.json").exists());

    let c1: Value = c.created("/api/cloud/connections", conn(json!({ "api_key": SECRET }))).await;
    assert_eq!(
        (c1["name"].as_str(), c1["values"]["api_key"].as_str()),
        (Some("Test cloud"), Some("••••6789"))
    );
    let id = c1["id"].as_str().unwrap().to_string();
    let c2: Value = c.created("/api/cloud/connections", conn(json!({ "api_key": "short" }))).await;
    assert_eq!((c2["name"].as_str(), c2["values"]["api_key"].as_str()), (Some("Test cloud 2"), Some("••••")));

    cloud.fail(Call::Check, Fault::Fail(ErrorKind::Auth), 1);
    let chk: Value = c.post_empty(&format!("/api/cloud/connections/{id}/check")).await;
    assert!(chk["status"] == "error" && chk["error"].as_str().unwrap().contains("refuses Check"));
    let chk: Value = c.post_empty(&format!("/api/cloud/connections/{id}/check")).await;
    assert_eq!((chk["status"].as_str(), chk["error"].as_str()), (Some("ok"), None));
    c.err(empty_req("POST", "/api/cloud/connections/cc_none/check"), 404, "connection_not_found").await;

    let offers = format!("/api/cloud/connections/{id}/offers");
    let (first, second): (Value, Value) = (c.get(&offers).await, c.get(&offers).await);
    assert_eq!(
        (first["offers"][0]["id"].as_str(), &first["fetched"], cloud.calls(Call::Offers)),
        (Some("cpu@test"), &second["fetched"], 1)
    );
    let _: Value = c.get(&format!("{offers}?refresh=true")).await;
    assert_eq!(cloud.calls(Call::Offers), 2);

    let ds = dataset(&store);
    let run_body = |compute: Value, extra: Value| {
        merge(json!({ "dataset_id": ds.id, "epochs": 1, "batch": 4, "imgsz": 64, "compute": compute }), extra)
    };
    let comp = |o: &str| json!({ "connection_id": id, "offer_id": o });
    for (co, ex, st, code) in [
        (
            json!({ "connection_id": "cc_none", "offer_id": "cpu@test" }),
            json!({}),
            404,
            "connection_not_found",
        ),
        (comp("gone@test"), json!({}), 404, "offer_not_found"),
        (comp("cpu@test"), json!({ "device": "cpu" }), 400, "invalid_config"),
        (
            json!({ "connection_id": id, "offer_id": "cpu@test", "max_hours": 1000 }),
            json!({}),
            400,
            "invalid_config",
        ),
        (
            json!({ "connection_id": id, "offer_id": "cpu@test", "disk_gb": 5 }),
            json!({}),
            400,
            "invalid_config",
        ),
    ] {
        c.err_post("/api/runs", run_body(co, ex), st, code).await;
    }
    assert!(store.list_runs().unwrap().is_empty());

    let est: Value = c.post_ok("/api/runs/estimate", run_body(comp("cpu@test"), json!({}))).await;
    assert_eq!(
        (est["device"].as_str(), est["source"].as_str(), est["confidence"].as_str(), &est["cost"]["max_usd"]),
        (Some("cloud"), Some("reference"), Some("low"), &json!(4.32))
    );
    assert!(est["cost"]["est_usd"].as_f64().unwrap() <= est["cost"]["est_usd_high"].as_f64().unwrap());

    cloud.hold(Call::State);
    let r: Value = c.created("/api/runs", run_body(comp("cpu@test"), json!({}))).await;
    let rid = r["id"].as_str().unwrap().to_string();
    assert!(
        c.err_del(&format!("/api/cloud/connections/{id}"), 409, "connection_in_use")
            .await
            .message
            .contains(&rid)
    );
    let inst =
        until("instance", || store.cloud_instances().unwrap().into_iter().find(|i| i.provider_ref.is_some()));
    cloud.release(Call::State);
    let i: Value = c.ok(empty_req("DELETE", &format!("/api/cloud/instances/{}", inst.id))).await;
    assert_eq!(i["status"], "terminated");
    let again: Value = c.ok(empty_req("DELETE", &format!("/api/cloud/instances/{}", inst.id))).await;
    assert_eq!(again["ended"], i["ended"]);
    c.err_del("/api/cloud/instances/ci_none", 404, "instance_not_found").await;
    assert_eq!(finished(&store, &rid).error_code.as_deref(), Some("cloud_instance_lost"));
    assert_eq!(c.get::<Value>("/api/cloud/instances").await["instances"].as_array().unwrap().len(), 1);
    c.del(&format!("/api/cloud/connections/{}", c2["id"].as_str().unwrap())).await;
    let list: Value = c.get("/api/cloud/connections").await;
    assert_eq!(list["connections"].as_array().unwrap().len(), 1);

    let logs: Value = c.get(&format!("/api/runs/{rid}/logs?limit=5000")).await;
    assert!(!logs.to_string().contains(SECRET) && !list.to_string().contains(SECRET));
    let with_secret: Vec<_> = walk_files(&home)
        .into_iter()
        .filter(|p| std::fs::read(p).is_ok_and(|b| b.windows(SECRET.len()).any(|w| w == SECRET.as_bytes())))
        .collect();
    assert_eq!(with_secret, [home.join("cloud/connections.json")]);
    assert!(!format!("{:?}", store.cloud_connections().unwrap()).contains(SECRET));
}

#[test]
fn a_cloud_run_trains_on_an_instance_mirrors_it_and_releases_it() {
    let e = Env::new("cloud-run");
    assert_eq!((e.conn.account.as_deref(), e.conn.balance_usd), (Some("tester@example.com"), Some(12.5)));

    e.cloud.hold(Call::Launch);
    let run = e.start(2);
    assert_eq!((run.status, run.queue_position), (RunStatus::Queued, None));
    let c = run.cloud.clone().unwrap();
    assert_eq!(
        (c.phase, c.provider.as_str(), c.offer.id.as_str()),
        (CloudPhase::Provisioning, "test", "cpu@test")
    );
    let events = record(&e.store, &run.id);
    e.cloud.release(Call::Launch);
    let done = e.finish(&run.id);
    let events = events.join().unwrap();
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &run.id));

    let (mut phases, mut running_at) = (Vec::new(), None);
    for ev in &events {
        match ev {
            RunEvent::Cloud(c) if phases.last() != Some(&c.phase) => phases.push(c.phase),
            RunEvent::Status(s) if s.status == RunStatus::Running => running_at = Some(phases.clone()),
            _ => {}
        }
    }
    assert_eq!(
        (phases, running_at.unwrap().last().copied()),
        (CloudPhase::ALL.to_vec(), Some(CloudPhase::Training))
    );
    let c = done.cloud.clone().unwrap();
    assert_eq!((c.phase, c.ended_in), (CloudPhase::Released, Some(CloudPhase::Collecting)));
    assert!(c.instance_id.is_some() && c.deadline.is_some() && c.synced.is_some() && c.cost_usd.is_some());

    let worker = e.cloud.worker(0);
    let w = worker.list_runs().unwrap().remove(0);
    assert!(w.config.compute.is_none() && w.config.device == "auto" && w.name.contains(&run.id));
    assert_eq!(
        (done.device.as_str(), done.steps_per_epoch, &done.resolved),
        (w.device.as_str(), w.steps_per_epoch, &w.resolved)
    );
    let (local, remote) = (e.metrics(&run.id), worker.run_metrics(&w.id, &MetricsQuery::default()).unwrap());
    assert_eq!((steps(&local), epochs(&local), &local), ((1..=4).collect::<Vec<_>>(), vec![1, 2], &remote));
    let here = log_of(&e.store, &run.id);
    let mut rest = here.iter();
    for line in log_of(&worker, &w.id) {
        assert!(rest.any(|l| *l == line), "missing worker line: {}", line.message);
    }
    for part in ["launching Test GPU at Test cloud", "uploading the dataset tiny", "copied weights/last.folo"]
    {
        assert!(here.iter().any(|l| l.message.contains(part)), "no `{part}`");
    }
    assert!(here.iter().any(|l| l.message.starts_with("terminated the instance; it cost about $")));
    for ep in [1, 2] {
        let (a, b) =
            (e.store.run_samples(&run.id, Some(ep)).unwrap(), worker.run_samples(&w.id, Some(ep)).unwrap());
        assert_eq!(a.samples.len(), b.samples.len());
        for (x, y) in a.samples.iter().zip(&b.samples) {
            assert_eq!(
                (&x.image_id, &x.truth, &x.pred, &x.dataset_id),
                (&y.image_id, &y.truth, &y.pred, &e.ds.id)
            );
            e.store.image(&e.ds.id, &x.image_id, None).unwrap();
        }
    }

    let model = done.model_id.clone().unwrap();
    for id in [model.clone(), format!("{model}-last")] {
        assert_eq!(e.store.get_model(&id).unwrap().run_id.as_deref(), Some(run.id.as_str()));
    }
    let weights = e.weights(&run.id);
    until("only two weights files", || (dir_names_opt(&weights) == ["best.folo", "last.folo"]).then_some(()));
    assert_eq!((e.cloud.live(), e.cloud.calls(Call::Terminate)), (0, 1));
    let instances = e.instances();
    assert_eq!(instances.len(), 1);
    let i = &instances[0];
    assert_eq!(
        (i.status, i.run_id.as_deref(), i.provider_ref.as_deref()),
        (CloudInstanceStatus::Terminated, Some(run.id.as_str()), Some("pod-1"))
    );
    assert!(i.cost_usd.is_some() && i.ended.is_some() && i.name.starts_with(&format!("folo-{}-", run.id)));
}

#[test]
fn a_lost_or_stopped_run_resumes_on_a_new_instance_and_then_here() {
    let e = Env::tuning("cloud-resume", |t| t.max_preemption_retries = 0);
    let run = e.start_synced(3);
    e.cloud.kill(0);
    let lost = e.finish(&run.id);
    assert_eq!(
        (lost.status, lost.error_code.as_deref(), e.cloud.live()),
        (RunStatus::Failed, Some("cloud_instance_lost"), 0)
    );
    assert!(e.weights(&run.id).join("last.folo").is_file());

    let resumed = resume(&e.store, &run.id, json!({}));
    assert_eq!((resumed.status, phase(&resumed)), (RunStatus::Queued, CloudPhase::Provisioning));
    until("epoch 2 here", || {
        Some(e.run(&run.id))
            .filter(|r| r.best.is_some() && r.epoch >= 2 && e.metrics(&run.id).epochs.len() == 2)
    });
    e.store.stop_run(&run.id).unwrap();
    let again = e.finish(&run.id);
    assert_eq!(
        (again.status, again.epoch, phase(&again), e.instances().len()),
        (RunStatus::Stopped, 2, CloudPhase::Released, 2)
    );
    assert!(e.logged(&run.id, "uploading the checkpoint weights/last.folo"));

    e.cloud.hold_epochs(false);
    let here = resume(&e.store, &run.id, json!({ "compute": null }));
    assert!(here.config.compute.is_none() && here.cloud.is_none());
    let done = e.finish(&run.id);
    assert_eq!((done.status, done.epoch, e.cloud.live()), (RunStatus::Completed, 3, 0));
    let m = e.metrics(&run.id);
    assert_eq!((steps(&m), epochs(&m)), ((1..=6).collect::<Vec<_>>(), vec![1, 2, 3]));
}

#[test]
fn a_stop_before_training_releases_at_once() {
    let e = Env::new("cloud-early-stop");
    let stopped = |phase_now: CloudPhase, hold: &dyn Fn(), go: &dyn Fn()| {
        hold();
        let run = e.start(2);
        until(&format!("{phase_now:?}"), || {
            (phase(&e.run(&run.id)) == phase_now
                && (phase_now != CloudPhase::Provisioning || e.cloud.calls(Call::Launch) > 0))
                .then_some(())
        });
        assert_eq!(e.store.stop_run(&run.id).unwrap().status, RunStatus::Stopping);
        go();
        let done = e.finish(&run.id);
        assert_eq!((done.status, done.model_id.as_deref(), e.cloud.live()), (RunStatus::Stopped, None, 0));
        assert!(e.logged(&run.id, "stopped before the worker trained"));
    };
    stopped(CloudPhase::Provisioning, &|| e.cloud.hold(Call::Launch), &|| e.cloud.release(Call::Launch));
    stopped(CloudPhase::Booting, &|| e.cloud.hold(Call::State), &|| e.cloud.release(Call::State));
    let g = e.cloud.gates.clone();
    stopped(CloudPhase::Syncing, &|| g.uploads.store(true, Ordering::SeqCst), &|| {
        g.uploads.store(false, Ordering::SeqCst)
    });
    let all = e.instances();
    assert!(all.len() == 3 && all.iter().all(|i| i.status == CloudInstanceStatus::Terminated));
}

#[test]
fn refused_and_lost_launches() {
    let e = Env::new("cloud-launch");
    e.cloud.fail(Call::Launch, Fault::Fail(ErrorKind::Refused), 1);
    let done = e.finish(&e.start(1).id);
    assert_eq!((done.status, done.error_code.as_deref()), (RunStatus::Failed, Some("cloud_refused")));
    assert!(done.cloud.unwrap().instance_id.is_none() && e.instances().is_empty());

    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    let r2 = e.start(1);
    let done = e.finish(&r2.id);
    assert_eq!((done.status, e.cloud.calls(Call::Launch), e.cloud.live()), (RunStatus::Completed, 2, 0));
    assert!(e.logged(&r2.id, "but the instance exists; using it"));

    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    e.cloud.fail(Call::Find, Fault::Fail(ErrorKind::Unavailable), 1);
    assert_eq!(e.finish(&e.start(1).id).error_code.as_deref(), Some("cloud_unavailable"));
    until("lost launch released", || (e.cloud.live() == 0).then_some(()));
}

#[test]
fn a_lost_launch_that_the_provider_lists_late_is_still_terminated() {
    let e = Env::new("cloud-late-listing");
    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    e.cloud.fail(Call::Find, Fault::Hidden, usize::MAX);
    assert_eq!(e.finish(&e.start(1).id).error_code.as_deref(), Some("cloud_unavailable"));
    assert_eq!(e.cloud.live(), 1);
    let all = e.instances();
    assert_eq!((all.len(), all[0].status), (1, CloudInstanceStatus::Terminating));
    e.cloud.clear(Call::Find);
    let i = until("instance terminated", || {
        e.instances().into_iter().find(|i| i.status == CloudInstanceStatus::Terminated)
    });
    assert_eq!((e.cloud.live(), i.error), (0, None));
}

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
    for entry in std::fs::read_dir(Path::new(&worker_ds[0].path).join("labels/val")).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            std::fs::write(p, "").unwrap();
        }
    }
    let run2 = r.store.create_run(r.config(1, 2, None)).unwrap();
    assert_eq!(finished(&r.store, &run2.id).status, RunStatus::Completed);
    assert!(!logged(&r.store, &run2.id, "the worker already has this dataset; nothing to send"));
    assert_eq!(r.worker.list_datasets().unwrap().len(), 2);
    let ds_ids: HashSet<String> =
        r.worker.list_runs().unwrap().into_iter().map(|x| x.config.dataset_id).collect();
    assert_eq!(ds_ids.len(), 2);
}

#[test]
fn folo2_and_schedule_overrides_forward_to_cloud_worker() {
    let r = RemoteEnv::new("cloud-remote-folo2");
    let mut cfg = r.config(1, 2, None);
    cfg.cos_lr = Some(true);
    cfg.patience = Some(25);
    cfg.lrf = Some(0.05);
    cfg.warmup_epochs = Some(1.0);
    let opts = folo_server::store::RunOptions { arch: Some("folo2-n".into()), ..Default::default() };
    let run = r.store.create_run_with_options(cfg, opts).unwrap();
    let done = finished(&r.store, &run.id);
    assert_eq!(done.status, RunStatus::Completed, "{done:?}");
    let mid = done.model_id.expect("cloud folo2 model_id");
    assert_eq!(r.store.model_arch(&mid).unwrap(), "folo2-n");
    let res = done.resolved.as_ref().expect("resolved mirrored from worker");
    assert!(res.cos_lr && (res.lrf - 0.05).abs() < 1e-9 && (res.warmup_epochs - 1.0).abs() < 1e-9);
    let wr = r.worker.list_runs().unwrap();
    assert_eq!(wr.len(), 1);
    let wmid = wr[0].model_id.as_ref().expect("worker model_id");
    assert_eq!(r.worker.model_arch(wmid).unwrap(), "folo2-n");
    assert_eq!(
        (wr[0].config.cos_lr, wr[0].config.patience, wr[0].config.lrf, wr[0].config.warmup_epochs),
        (Some(true), Some(25), Some(0.05), Some(1.0))
    );
}
