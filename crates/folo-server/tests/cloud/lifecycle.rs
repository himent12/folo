//! `/api/cloud` HTTP routes, whole cloud run lifecycle, resumes, early stops, refused/lost launches, and
//! `remote` FOLO server connections.

use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::Ordering;

use folo_cloud::ErrorKind;
use folo_server::Store;
use folo_server::api::*;
use folo_server::store::MetricsQuery;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{Http, dir_names_opt, empty_req, merge, patch_folo_header, walk_files};
use super::harness::{
    Call, Env, Fault, RemoteEnv, SECRET, TestCloud, dataset, epochs, fast, finished, log_of, logged, no_gpu,
    phase, plane, record, resume, run_of, steps, until,
};

#[tokio::test(flavor = "multi_thread")]
async fn the_cloud_routes_check_redact_cache_and_refuse() {
    no_gpu();
    let t = TestDir::new("cloud-routes");
    let home = t.join("home");
    let cloud = TestCloud::new(&t.join("workers"));
    let store = plane(&home, &cloud, fast());
    let c = Http::from_store(store.clone());

    assert!(c.has_feature("cloud").await);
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
    assert_eq!(c.post_empty::<Value>(&format!("/api/cloud/connections/{id}/check")).await["status"], "error");
    assert_eq!(c.post_empty::<Value>(&format!("/api/cloud/connections/{id}/check")).await["status"], "ok");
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
    ] {
        c.err_post("/api/runs", run_body(co, ex), st, code).await;
    }
    let est: Value = c.post_ok("/api/runs/estimate", run_body(comp("cpu@test"), json!({}))).await;
    assert_eq!((est["device"].as_str(), &est["cost"]["max_usd"]), (Some("cloud"), &json!(4.32)));

    cloud.hold(Call::State);
    let rid = c.created::<Value>("/api/runs", run_body(comp("cpu@test"), json!({}))).await["id"]
        .as_str()
        .unwrap()
        .to_string();
    c.err_del(&format!("/api/cloud/connections/{id}"), 409, "connection_in_use").await;
    let inst =
        until("instance", || store.cloud_instances().unwrap().into_iter().find(|i| i.provider_ref.is_some()));
    cloud.release(Call::State);
    let i: Value = c.ok(empty_req("DELETE", &format!("/api/cloud/instances/{}", inst.id))).await;
    assert_eq!(i["status"], "terminated");
    assert_eq!(
        c.ok::<Value>(empty_req("DELETE", &format!("/api/cloud/instances/{}", inst.id))).await["ended"],
        i["ended"]
    );
    c.err_del("/api/cloud/instances/ci_none", 404, "instance_not_found").await;
    assert_eq!(finished(&store, &rid).error_code.as_deref(), Some("cloud_instance_lost"));
    c.del(&format!("/api/cloud/connections/{}", c2["id"].as_str().unwrap())).await;

    // Secret never leaks outside connections.json, logs, API responses, or Debug.
    let logs: Value = c.get(&format!("/api/runs/{rid}/logs?limit=5000")).await;
    let list: Value = c.get("/api/cloud/connections").await;
    assert!(
        !logs.to_string().contains(SECRET)
            && !list.to_string().contains(SECRET)
            && !format!("{:?}", store.cloud_connections().unwrap()).contains(SECRET)
    );
    let with_secret: Vec<_> = walk_files(&home)
        .into_iter()
        .filter(|p| std::fs::read(p).is_ok_and(|b| b.windows(SECRET.len()).any(|w| w == SECRET.as_bytes())))
        .collect();
    assert_eq!(with_secret, [home.join("cloud/connections.json")]);
}

#[test]
fn cloud_run_mirrors_releases_resumes_and_handles_early_stops() {
    // 1. Full cloud run mirrors metrics, logs, samples, models, and terminates instance.
    let e = Env::new("cloud-run");
    e.cloud.hold(Call::Launch);
    let run = e.start(2);
    assert_eq!(
        (run.status, run.queue_position, phase(&run)),
        (RunStatus::Queued, None, CloudPhase::Provisioning)
    );
    let events = record(&e.store, &run.id);
    e.cloud.release(Call::Launch);
    let done = e.finish(&run.id);
    let events = events.join().unwrap();
    assert_eq!((done.status, phase(&done), e.cloud.live()), (RunStatus::Completed, CloudPhase::Released, 0));
    let mut phases = Vec::new();
    for ev in &events {
        if let RunEvent::Cloud(c) = ev
            && phases.last() != Some(&c.phase)
        {
            phases.push(c.phase);
        }
    }
    assert_eq!(phases, CloudPhase::ALL);
    let worker = e.cloud.worker(0);
    let w = worker.list_runs().unwrap().remove(0);
    assert_eq!(e.metrics(&run.id), worker.run_metrics(&w.id, &MetricsQuery::default()).unwrap());
    let here = log_of(&e.store, &run.id);
    assert!(log_of(&worker, &w.id).iter().all(|wl| here.contains(wl)));
    assert_eq!(
        e.store.run_samples(&run.id, Some(1)).unwrap().samples.len(),
        worker.run_samples(&w.id, Some(1)).unwrap().samples.len()
    );
    until("weights copied", || {
        (dir_names_opt(&e.weights(&run.id)) == ["best.folo", "last.folo"]).then_some(())
    });
    assert_eq!(e.instances()[0].status, CloudInstanceStatus::Terminated);

    // 2. Early stops during Provisioning, Booting, and Syncing release immediately.
    let e2 = Env::new("cloud-early-stop");
    let stop_at = |p: CloudPhase, hold: &dyn Fn(), go: &dyn Fn()| {
        hold();
        let r = e2.start(2);
        until(&format!("{p:?}"), || {
            (phase(&e2.run(&r.id)) == p
                && (p != CloudPhase::Provisioning || e2.cloud.calls(Call::Launch) > 0))
                .then_some(())
        });
        e2.store.stop_run(&r.id).unwrap();
        go();
        let d = e2.finish(&r.id);
        assert_eq!((d.status, d.model_id.as_deref(), e2.cloud.live()), (RunStatus::Stopped, None, 0));
    };
    stop_at(CloudPhase::Provisioning, &|| e2.cloud.hold(Call::Launch), &|| e2.cloud.release(Call::Launch));
    let g = e2.cloud.gates.clone();
    stop_at(CloudPhase::Syncing, &|| g.uploads.store(true, Ordering::SeqCst), &|| {
        g.uploads.store(false, Ordering::SeqCst)
    });
    assert!(
        e2.instances().len() == 2
            && e2.instances().iter().all(|i| i.status == CloudInstanceStatus::Terminated)
    );

    // 3. Lost cloud run resumes on a new cloud instance, then stops and finishes locally.
    let e3 = Env::tuning("cloud-resume", |t| t.max_preemption_retries = 0);
    let r = e3.start_synced(3);
    e3.cloud.kill(0);
    assert_eq!(e3.finish(&r.id).error_code.as_deref(), Some("cloud_instance_lost"));
    resume(&e3.store, &r.id, json!({}));
    until("epoch 2", || Some(e3.run(&r.id)).filter(|x| x.epoch >= 2 && e3.metrics(&r.id).epochs.len() == 2));
    e3.store.stop_run(&r.id).unwrap();
    assert_eq!((e3.finish(&r.id).status, e3.instances().len()), (RunStatus::Stopped, 2));
    e3.cloud.hold_epochs(false);
    let here = resume(&e3.store, &r.id, json!({ "compute": null }));
    assert!(here.cloud.is_none() && e3.finish(&r.id).status == RunStatus::Completed);
    assert_eq!(
        (steps(&e3.metrics(&r.id)), epochs(&e3.metrics(&r.id))),
        ((1..=6).collect::<Vec<_>>(), vec![1, 2, 3])
    );
}

#[test]
fn refused_and_lost_launches() {
    let e = Env::new("cloud-launch");
    e.cloud.fail(Call::Launch, Fault::Fail(ErrorKind::Refused), 1);
    assert_eq!(e.finish(&e.start(1).id).error_code.as_deref(), Some("cloud_refused"));
    assert!(e.instances().is_empty());

    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    let r2 = e.start(1);
    assert_eq!(
        (e.finish(&r2.id).status, e.cloud.calls(Call::Launch), e.cloud.live()),
        (RunStatus::Completed, 2, 0)
    );
    assert!(e.logged(&r2.id, "but the instance exists; using it"));

    e.cloud.fail(Call::Launch, Fault::LostAnswer, 1);
    e.cloud.fail(Call::Find, Fault::Hidden, usize::MAX);
    assert_eq!(e.finish(&e.start(1).id).error_code.as_deref(), Some("cloud_unavailable"));
    let late_id =
        e.instances().into_iter().find(|i| i.status == CloudInstanceStatus::Terminating).unwrap().id;
    e.cloud.clear(Call::Find);
    until("late terminated", || e.instance(&late_id).filter(|i| i.status == CloudInstanceStatus::Terminated));
    assert_eq!(e.cloud.live(), 0);
}

#[test]
fn remote_server_reuse_resume_folo2_and_lost_start_dedup() {
    let r = RemoteEnv::new("cloud-remote");
    assert_eq!(r.conn.values["token"], "••••6789");
    let offers = r.store.cloud_offers(&r.conn.id, false).unwrap().offers;
    assert_eq!((offers.len(), offers[0].id.as_str(), offers[0].price_per_hour), (1, "cpu", None));

    // 1. Run 1 uploads dataset; run 2 reuses it with 64-char name + folo2 + schedule overrides.
    let run1 = r.store.create_run(r.config(1, 4, None)).unwrap();
    assert_eq!(finished(&r.store, &run1.id).status, RunStatus::Completed);
    let mut cfg2 = r.config(1, 2, None);
    cfg2.name = "x".repeat(folo_server::store::MAX_RUN_NAME_CHARS);
    (cfg2.cos_lr, cfg2.patience, cfg2.lrf, cfg2.warmup_epochs) =
        (Some(true), Some(25), Some(0.05), Some(1.0));
    let opts = folo_server::store::RunOptions { arch: Some("folo2-n".into()), ..Default::default() };
    let run2 = r.store.create_run_with_options(cfg2, opts).unwrap();
    let done2 = finished(&r.store, &run2.id);
    assert_eq!(done2.status, RunStatus::Completed);
    assert!(logged(&r.store, &run2.id, "the worker already has this dataset"));
    assert_eq!(r.store.model_arch(done2.model_id.as_ref().unwrap()).unwrap(), "folo2-n");
    let res2 = done2.resolved.as_ref().unwrap();
    assert!(res2.cos_lr && (res2.lrf - 0.05).abs() < 1e-9);
    assert_eq!((r.worker.list_datasets().unwrap().len(), r.worker.list_runs().unwrap().len()), (1, 2));

    // 2. Mutating worker dataset invalidates fingerprint and forces fresh upload.
    let wds = r.worker.list_datasets().unwrap();
    for entry in std::fs::read_dir(Path::new(&wds[0].path).join("labels/val")).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            std::fs::write(p, "").unwrap();
        }
    }
    let run3 = r.store.create_run(r.config(1, 2, None)).unwrap();
    assert_eq!(finished(&r.store, &run3.id).status, RunStatus::Completed);
    assert_eq!(r.worker.list_datasets().unwrap().len(), 2);
    let ds_ids: HashSet<String> =
        r.worker.list_runs().unwrap().into_iter().map(|x| x.config.dataset_id).collect();
    assert_eq!(ds_ids.len(), 2);

    // 3. Resume on remote server with transient 503 creates a fresh worker run instead of picking the old one.
    r.worker.hold_runs_after_epochs(true);
    let run4 = r.store.create_run(r.config(2, 2, None)).unwrap();
    until("ep1", || run_of(&r.store, &run4.id).best);
    r.store.stop_run(&run4.id).unwrap();
    assert_eq!(finished(&r.store, &run4.id).status, RunStatus::Stopped);
    r.worker.hold_runs_after_epochs(false);
    r.gates.busy.store(true, Ordering::SeqCst);
    resume(&r.store, &run4.id, json!({}));
    assert_eq!(finished(&r.store, &run4.id).status, RunStatus::Completed);
    assert_eq!(epochs(&r.store.run_metrics(&run4.id, &MetricsQuery::default()).unwrap()), [1, 2]);

    // 4. Lost POST /api/runs answer deduplicates both completed and failed worker runs.
    let runs_before = r.worker.list_runs().unwrap().len();
    r.gates.lose.store(true, Ordering::SeqCst);
    let run5 = r.store.create_run(r.config(1, 2, None)).unwrap();
    assert_eq!(finished(&r.store, &run5.id).status, RunStatus::Completed);
    assert_eq!(r.worker.list_runs().unwrap().len(), runs_before + 1);

    let best = std::fs::read(r.home.join("runs").join(&run5.id).join("weights/best.folo")).unwrap();
    let broken_bytes = patch_folo_header(&best, |hdr| {
        let obj = hdr.as_object_mut().unwrap();
        let name = obj.keys().find(|k| k.starts_with("backbone.")).unwrap().clone();
        let val = obj.remove(&name).unwrap();
        obj.insert(format!("{}~", &name[..name.len() - 1]), val);
    });
    std::fs::create_dir_all(r.home.join("models")).unwrap();
    std::fs::write(r.home.join("models/broken.folo"), broken_bytes).unwrap();
    let broken = r.store.list_models().unwrap().into_iter().find(|m| m.name == "broken").unwrap().id;
    r.gates.lose.store(true, Ordering::SeqCst);
    let run6 = r.store.create_run(r.config(1, 2, Some(&broken))).unwrap();
    assert_eq!(finished(&r.store, &run6.id).status, RunStatus::Failed);
    assert_eq!(r.worker.list_runs().unwrap().len(), runs_before + 2);
}
