//! Spot / preemptible worker automatic checkpoint resume tests.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use folo_server::api::*;
use folo_server::store::{MetricsQuery, RunOptions};
use folo_server::{Options, Server, Store};
use serde_json::{Value, json};

use super::common::Http;
use super::harness::{
    Call, Env, Fault, cloud_run, epochs, fast, finished, log_of, logged, phase, plane, record, run_of, steps,
    until,
};

#[test]
fn a_preempted_worker_auto_reprovisions_and_resumes_from_synced_checkpoint() {
    let e = Env::new("cloud-spot-resume");
    e.cloud.hold_epochs(true);
    let run = e.start(3);
    let events = record(&e.store, &run.id);
    e.wait_synced(&run.id);
    let first_inst = run_of(&e.store, &run.id).cloud.and_then(|c| c.instance_id).unwrap();
    e.cloud.kill(0);
    until("replacement launched", || (e.cloud.calls(Call::Launch) >= 2).then_some(()));
    e.cloud.hold_epochs(false);

    let done = finished(&e.store, &run.id);
    let events = events.join().unwrap();
    assert_eq!((done.status, done.epoch, phase(&done)), (RunStatus::Completed, 3, CloudPhase::Released));
    assert_eq!((e.cloud.calls(Call::Launch), e.cloud.live()), (2, 0));
    for needle in ["worker preempted or lost", "attempt 1/3", "uploading the checkpoint weights/last.folo"] {
        assert!(logged(&e.store, &run.id, needle), "missing `{needle}` in {:?}", log_of(&e.store, &run.id));
    }

    let phases: Vec<CloudPhase> = events
        .iter()
        .filter_map(|ev| match ev {
            RunEvent::Cloud(c) => Some(c.phase),
            _ => None,
        })
        .collect();
    assert_eq!(
        phases
            .windows(2)
            .filter(|w| w[0] != CloudPhase::Provisioning && w[1] == CloudPhase::Provisioning)
            .count(),
        1
    );
    let fc = done.cloud.as_ref().unwrap();
    assert!(
        fc.instance_id.as_deref() != Some(&*first_inst)
            && fc.unanswered_since.is_none()
            && fc.cost_usd.is_some()
    );

    let m = e.store.run_metrics(&run.id, &MetricsQuery::default()).unwrap();
    assert_eq!((steps(&m), epochs(&m)), ((1..=6).collect::<Vec<_>>(), vec![1, 2, 3]));
    let insts = e.store.cloud_instances().unwrap();
    assert!(insts.len() == 2 && insts.iter().all(|i| i.status == CloudInstanceStatus::Terminated));
    let model = done.model_id.as_deref().unwrap();
    for id in [model.to_string(), format!("m_{}-last", run.id.trim_start_matches("run_"))] {
        assert_eq!(e.store.get_model(&id).unwrap().run_id.as_deref(), Some(&*run.id));
    }
}

#[test]
fn preemption_auto_resume_exhausts_bounded_retry_budget() {
    let e = Env::tuning("cloud-spot-budget", |t| t.max_preemption_retries = 2);
    let run = e.start_synced(5);
    e.cloud.kill(0);
    for n in 2..=3 {
        e.wait_training(&run.id, n);
        e.cloud.kill(n - 1);
    }
    e.assert_lost(&run.id, 3, "exhausted all 2 attempt(s)");
    assert!(e.weights(&run.id).join("last.folo").is_file());
    let insts = e.store.cloud_instances().unwrap();
    assert!(insts.len() == 3 && insts.iter().all(|i| i.status == CloudInstanceStatus::Terminated));
}

#[test]
fn stop_request_during_preemption_backoff_cancels_recovery_promptly() {
    let e = Env::tuning("cloud-spot-stop", |t| t.preemption_backoff = Duration::from_secs(60));
    let run = e.start_synced(3);
    e.cloud.kill(0);
    until("recovery", || logged(&e.store, &run.id, "auto-resuming from synced checkpoint").then_some(()));
    let t0 = Instant::now();
    e.store.stop_run(&run.id).unwrap();
    let done = finished(&e.store, &run.id);
    assert!(t0.elapsed() < Duration::from_secs(30));
    assert_eq!((done.status, e.cloud.calls(Call::Launch), e.cloud.live()), (RunStatus::Stopped, 1, 0));
    assert!(logged(&e.store, &run.id, "stopped during preemption recovery"));
    assert!(e.weights(&run.id).join("last.folo").is_file());
}

#[test]
fn manual_termination_and_preemption_without_checkpoint_do_not_auto_resume() {
    let e = Env::new("cloud-spot-exclusions");
    let r1 = e.start_synced(3);
    let inst1 = run_of(&e.store, &r1.id).cloud.and_then(|c| c.instance_id).unwrap();
    e.store.terminate_instance(&inst1).unwrap();
    e.assert_lost(&r1.id, 1, "terminated by hand");

    e.cloud.gates.weights.store(true, Ordering::SeqCst);
    let r2 = e.start(3);
    until("weights held", || (e.cloud.gates.weights_held.load(Ordering::SeqCst) > 0).then_some(()));
    e.cloud.kill(1);
    e.cloud.gates.weights.store(false, Ordering::SeqCst);
    e.assert_lost(&r2.id, 2, "no synced checkpoint");
}

#[test]
fn reaper_terminates_superseded_preempted_instance_while_replacement_trains() {
    let e = Env::tuning("cloud-spot-reaper", |t| {
        t.release_wait = Duration::from_millis(80);
        t.reaper_every = Duration::from_millis(50);
    });
    let run = e.start_synced(3);
    let first_id = run_of(&e.store, &run.id).cloud.and_then(|c| c.instance_id).unwrap();

    e.cloud.fail(Call::Terminate, Fault::Fail(folo_cloud::ErrorKind::Unavailable), usize::MAX);
    e.cloud.kill(0);
    e.wait_training(&run.id, 2);
    let st = e.store.cloud_instances().unwrap().into_iter().find(|i| i.id == first_id).unwrap().status;
    assert_eq!(st, CloudInstanceStatus::Terminating);

    e.cloud.clear(Call::Terminate);
    until("reaper confirms pod-1", || {
        e.store
            .cloud_instances()
            .unwrap()
            .into_iter()
            .find(|i| i.id == first_id && i.status == CloudInstanceStatus::Terminated)
    });
    assert!(run_of(&e.store, &run.id).status.is_active());
    e.cloud.hold_epochs(false);
    assert_eq!((finished(&e.store, &run.id).status, e.cloud.live()), (RunStatus::Completed, 0));
}

#[test]
fn preemption_during_replacement_sync_auto_reprovisions_again() {
    let e = Env::new("cloud-spot-sync-preempt");
    let run = e.start_synced(3);
    e.cloud.gates.uploads_held.store(0, Ordering::SeqCst);
    e.cloud.gates.uploads.store(true, Ordering::SeqCst);
    e.cloud.kill(0);
    until("upload held", || {
        (e.cloud.calls(Call::Launch) >= 2 && e.cloud.gates.uploads_held.load(Ordering::SeqCst) > 0)
            .then_some(())
    });
    e.cloud.kill(1);
    e.cloud.gates.uploads.store(false, Ordering::SeqCst);

    until("pod-3 launched", || (e.cloud.calls(Call::Launch) >= 3).then_some(()));
    e.cloud.hold_epochs(false);
    let done = finished(&e.store, &run.id);
    assert_eq!(
        (done.status, done.epoch, e.cloud.calls(Call::Launch), e.cloud.live()),
        (RunStatus::Completed, 3, 3, 0)
    );
    assert!(logged(&e.store, &run.id, "attempt 2/3"));
}

#[test]
fn restart_during_preemption_recovery_continues_auto_resume() {
    let e = Env::tuning("cloud-spot-restart-backoff", |t| t.preemption_backoff = Duration::from_secs(60));
    let (home1, home2, cloud) = (e.home.clone(), e.dir.join("home2"), e.cloud.clone());
    let run = e.start_synced(3);
    cloud.kill(0);
    let cjson = home1.join("runs").join(&run.id).join("cloud.json");
    until("recovering persisted", || {
        (logged(&e.store, &run.id, "auto-resuming from synced checkpoint")
            && std::fs::read_to_string(&cjson)
                .ok()
                .is_some_and(|s| s.contains("\"recovering_preemption\": true")))
        .then_some(())
    });

    copy_dir_without_locks(&home1, &home2);
    e.store.stop_run(&run.id).unwrap();
    let _ = finished(&e.store, &run.id);
    e.store.shutdown();
    drop(e.store);

    cloud.hold_epochs(false);
    let store2 = plane(&home2, &cloud, fast());
    let done = finished(&store2, &run.id);
    assert_eq!(
        (done.status, done.epoch, cloud.calls(Call::Launch), cloud.live()),
        (RunStatus::Completed, 3, 2, 0)
    );
    assert!(logged(&store2, &run.id, "restarted during preemption recovery"));
    store2.shutdown();
}

#[test]
fn per_run_max_preempt_retries_override_and_status_surface() {
    let e = Env::new("cloud-spot-per-run");
    let lcfg: TrainConfig = serde_json::from_value(
        json!({ "dataset_id": e.ds.id, "epochs": 1, "imgsz": 64, "batch": 2, "device": "cpu" }),
    )
    .unwrap();
    let opts = |n| RunOptions { max_preempt_retries: Some(n), ..Default::default() };
    assert_eq!(e.store.create_run_with_options(lcfg, opts(2)).unwrap_err().body.code, "invalid_config");
    assert_eq!(
        e.store.create_run_with_options(cloud_run(&e.ds, &e.conn.id, 3), opts(21)).unwrap_err().body.code,
        "invalid_config"
    );

    e.cloud.hold_epochs(true);
    let r1 = e.start_opts(4, opts(1));
    e.wait_synced(&r1.id);
    let first_inst = run_of(&e.store, &r1.id).cloud.and_then(|c| c.instance_id).unwrap();
    e.cloud.kill(0);
    e.wait_training(&r1.id, 2);
    let pre1 = e.store.get_run_with_preemption(&r1.id).unwrap().1.unwrap();
    assert_eq!(
        (pre1.retries, pre1.max_retries, pre1.recovering, pre1.preempted_instances),
        (1, 1, false, vec![first_inst])
    );
    e.cloud.kill(1);
    e.assert_lost(&r1.id, 2, "exhausted all 1 attempt(s)");

    let r0 = e.start_opts(3, opts(0));
    e.wait_synced(&r0.id);
    e.cloud.kill(2);
    let d0 = e.assert_lost(&r0.id, 3, "the weights copied so far stay");
    assert!(!d0.error.as_deref().unwrap().contains("exhausted"));
    assert_eq!(e.store.get_run_with_preemption(&r0.id).unwrap().1.unwrap().max_retries, 0);

    let mdir = e.home.join("models");
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::copy(e.weights(&r0.id).join("last.folo"), mdir.join("ckpt-spot.folo")).unwrap();
    let ckpt = e.store.list_models().unwrap().into_iter().find(|m| m.name == "ckpt-spot").unwrap().id;

    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let c = Http(Server::new(e.store.clone(), Options::default()).router());
    let req = json!({
        "checkpoint": ckpt, "dataset_id": e.ds.id, "epochs": 3, "imgsz": 64, "batch": 2,
        "device": "auto", "compute": { "connection_id": e.conn.id, "offer_id": "cpu@test" }, "max_preempt_retries": 0
    });
    let cid = rt.block_on(c.created::<Value>("/api/runs", req))["id"].as_str().unwrap().to_string();
    assert_eq!(e.store.get_run_with_preemption(&cid).unwrap().1.unwrap().max_retries, 0);
    e.wait_training(&cid, 4);
    e.cloud.kill(3);
    e.assert_lost(&cid, 4, "");

    let mock = Http::mock_app();
    rt.block_on(async {
        let h: Value = mock.get("/api/health").await;
        assert!(!h["features"].as_array().unwrap().iter().any(|v| v == folo_server::store::FEATURE_CLOUD_SPOT_RESUME));
        let req = json!({ "dataset_id": "ds_001", "epochs": 1, "imgsz": 64, "batch": 2, "compute": { "connection_id": "cc_1", "offer_id": "o1" }, "max_preempt_retries": 0 });
        mock.err_post("/api/runs", req, 501, "not_implemented").await;
    });
    e.store.shutdown();
}

fn copy_dir_without_locks(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s == "cloud.lock" || s == ".lock" || s.ends_with(".lock") {
            continue;
        }
        let (from, to) = (entry.path(), dst.join(&name));
        if entry.file_type().unwrap().is_dir() {
            copy_dir_without_locks(&from, &to);
        } else {
            std::fs::copy(&from, &to).unwrap();
        }
    }
}
