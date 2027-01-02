//! Cloud failures, crash/restart recovery, lost-launch watchdogs, and spot/preemptible auto-resume.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use folo_cloud::ErrorKind;
use folo_server::api::*;
use folo_server::cloud::Tuning;
use folo_server::store::{MetricsQuery, RunOptions};
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::Http;
use super::harness::{
    Call, Env, Fault, TestCloud, cloud_run, connect, dataset, epochs, fast, finished, logged, no_gpu, offer,
    patch_json, phase, plane, record, rfc3339, run_of, steps, unix_now, until, wait_lock,
};

const WATCHDOG_AFTER_DEADLINE: f64 =
    900.0 + (folo_cloud::bootstrap::GRACE_S + folo_cloud::bootstrap::TERMINATE_TRIES_S) as f64;

fn crash_after_epoch1(
    store: Arc<RealStore>,
    cloud: &TestCloud,
    home: &Path,
    ds: &Dataset,
    conn: &str,
) -> String {
    cloud.hold_epochs(true);
    let run = store.create_run(cloud_run(ds, conn, 2)).unwrap();
    until("epoch 1", || run_of(&store, &run.id).best);
    drop(store);
    wait_lock(home, &run.id);
    run.id
}

fn lost_launch(home: &Path, conn: &str, id: &str, name: &str, age: f64, deadline_in: f64) {
    let now = unix_now();
    let i = json!({
        "id": id, "connection_id": conn, "provider": "test", "provider_ref": null, "name": name,
        "run_id": null, "offer": offer("cpu@test", CloudAvailability::High), "status": "launching",
        "created": rfc3339(now - age), "deadline": rfc3339(now + deadline_in)
    });
    let dir = home.join("cloud/instances");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{id}.json")), i.to_string()).unwrap();
}

fn copy_dir_without_locks(src: &Path, dst: &Path) {
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name.to_string_lossy().ends_with(".lock") {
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

#[test]
fn disconnect_boot_setup_shutdown_deadline_and_stop_retry_failures() {
    // 1. Disconnecting while offers are fetched prevents launching.
    let e = Env::new("cloud-disconnect-race");
    e.cloud.hold(Call::Offers);
    let creating = {
        let (store, cfg) = (e.store.clone(), cloud_run(&e.ds, &e.conn.id, 1));
        std::thread::spawn(move || store.create_run(cfg))
    };
    until("offers asked", || (e.cloud.calls(Call::Offers) == 1).then_some(()));
    e.store.disconnect_cloud(&e.conn.id).unwrap();
    e.cloud.release(Call::Offers);
    let done = e.finish(&creating.join().unwrap().unwrap().id);
    assert_eq!((done.error_code.as_deref(), e.cloud.calls(Call::Launch)), (Some("connection_not_found"), 0));

    // 2. Boot timeout, old worker feature gate, missing GPU, and setup failure release immediately.
    no_gpu();
    let t = TestDir::new("cloud-boot");
    let cloud = TestCloud::new(&t.join("workers"));
    let boot = |name: &str, tuning: Tuning| {
        let store = plane(&t.join(name), &cloud, tuning);
        let (ds, conn) = (dataset(&store), connect(&store));
        let run = store.create_run(cloud_run(&ds, &conn.id, 1)).unwrap();
        let done = finished(&store, &run.id);
        assert_eq!((done.error_code.as_deref(), cloud.live()), (Some("cloud_boot_failed"), 0));
        done.error.unwrap()
    };
    cloud.starting.store(u32::MAX, Ordering::SeqCst);
    assert!(
        boot("timeout", Tuning { boot_timeout: Duration::from_millis(300), ..fast() })
            .contains("did not start within")
    );
    cloud.starting.store(1, Ordering::SeqCst);
    cloud.gates.old.store(true, Ordering::SeqCst);
    assert!(boot("old", fast()).contains("uploads, run_cursors, run_checkpoint"));
    cloud.gates.old.store(false, Ordering::SeqCst);
    assert!(boot("no-gpu", Tuning { require_gpu: true, ..fast() }).contains("no GPU FOLO can use"));

    let es = Env::new("cloud-setup-shutdown");
    es.cloud.gates.down.store(true, Ordering::SeqCst);
    let rs = es.start(1);
    until("runs", || es.logged(&rs.id, "the instance runs").then_some(()));
    es.cloud.kill(0);
    let ds = es.finish(&rs.id);
    assert!(
        ds.error_code.as_deref() == Some("cloud_boot_failed")
            && ds.error.unwrap().contains("its setup failed")
    );
    es.cloud.gates.down.store(false, Ordering::SeqCst);

    // Shutdown before training releases immediately.
    es.cloud.starting.store(u32::MAX, Ordering::SeqCst);
    let rshut = es.start(1);
    until("launched", || (es.cloud.live() == 1).then_some(()));
    es.store.shutdown();
    assert_eq!(
        (es.cloud.live(), es.run(&rshut.id).status, phase(&es.run(&rshut.id))),
        (0, RunStatus::Stopped, CloudPhase::Released)
    );

    // 3. Deadline stops the run and releases; transient worker outage retries stop delivery.
    let ed = Env::tuning("cloud-deadline", |t| t.max_run = Some(Duration::from_secs(2)));
    ed.cloud.hold_epochs(true);
    let rd = ed.start(3);
    assert_eq!((ed.finish(&rd.id).status, ed.cloud.live()), (RunStatus::Stopped, 0));
    assert!(ed.logged(&rd.id, "the time limit of 2.0 s"));

    let er = Env::tuning("cloud-stop-retry", |t| t.lost_grace = Duration::from_secs(60));
    let rr = er.start_synced(5);
    er.cloud.gates.down.store(true, Ordering::SeqCst);
    er.store.stop_run(&rr.id).unwrap();
    until("stop failed", || er.logged(&rr.id, "asking the worker to stop the run").then_some(()));
    er.cloud.gates.down.store(false, Ordering::SeqCst);
    er.cloud.hold_epochs(false);
    assert_eq!((er.finish(&rr.id).status, er.cloud.live()), (RunStatus::Stopped, 0));
}

#[test]
fn lost_worker_collect_panic_reaper_and_restart_recovery() {
    // 1. Lost worker on stop, silence recovery, and lost worker during collection keep synced weights.
    let e = Env::tuning("cloud-stop-copy-lost", |t| t.max_preemption_retries = 0);
    let r1 = e.start_synced(2);
    e.cloud.kill(0);
    e.store.stop_run(&r1.id).unwrap();
    e.assert_lost(&r1.id, 1, "resume the run");
    assert!(e.weights(&r1.id).join("last.folo").is_file());

    e.cloud.hold_epochs(true);
    e.cloud.gates.cut_after_weights.store(true, Ordering::SeqCst);
    let r2 = e.start(2);
    let silent = || e.run(&r2.id).cloud.and_then(|c| c.unanswered_since);
    until("silence", silent);
    e.cloud.gates.cut_after_weights.store(false, Ordering::SeqCst);
    e.cloud.gates.cut.store(false, Ordering::SeqCst);
    until("answers", || silent().is_none().then_some(()));
    e.cloud.kill(1);
    e.assert_lost(&r2.id, 2, "");
    assert!(e.weights(&r2.id).join("last.folo").is_file());

    let ec = Env::tuning("cloud-collect-lost", |t| t.checkpoint_every = Duration::from_secs(3600));
    let rc = ec.start_synced(2);
    ec.cloud.gates.weights.store(true, Ordering::SeqCst);
    ec.store.stop_run(&rc.id).unwrap();
    until("collect", || (ec.cloud.gates.weights_held.load(Ordering::SeqCst) > 0).then_some(()));
    ec.cloud.kill(0);
    ec.cloud.gates.weights.store(false, Ordering::SeqCst);
    let lost = ec.assert_lost(&rc.id, 1, "copying weights/last.folo");
    assert_eq!(lost.cloud.unwrap().ended_in, Some(CloudPhase::Collecting));

    // 2. Panic & refused termination still release instances via reaper.
    let ep = Env::new("cloud-panic-term");
    ep.cloud.fail(Call::State, Fault::Panic, 1);
    let dp = ep.finish(&ep.start(1).id);
    assert_eq!(
        (dp.status, dp.error_code.as_deref(), ep.cloud.live()),
        (RunStatus::Failed, Some("internal"), 0)
    );
    ep.cloud.fail(Call::Terminate, Fault::Fail(ErrorKind::Unavailable), usize::MAX);
    let rt = ep.start(1);
    assert_eq!(ep.finish(&rt.id).status, RunStatus::Completed);
    let inst = ep.instances().into_iter().find(|i| i.status == CloudInstanceStatus::Terminating).unwrap();
    assert_eq!(ep.store.disconnect_cloud(&ep.conn.id).unwrap_err().body.code, "connection_in_use");
    ep.cloud.clear(Call::Terminate);
    until("reaper", || ep.instance(&inst.id).filter(|x| x.status == CloudInstanceStatus::Terminated));
    assert_eq!(ep.cloud.live(), 0);

    // 3. Restart follows live worker, heals torn metrics/logs, and terminates orphan launching records.
    let er = Env::new("cloud-restart");
    let (home, cloud, conn) = (er.home.clone(), er.cloud.clone(), er.conn.clone());
    let rid = crash_after_epoch1(er.store, &cloud, &home, &er.ds, &conn.id);
    let rdir = home.join("runs").join(&rid);
    let append = |p: PathBuf, b: &[u8]| {
        std::fs::OpenOptions::new().append(true).open(p).unwrap().write_all(b).unwrap()
    };
    append(rdir.join("metrics.jsonl"), br#"{"event":"step","epoch":2,"step":3"#);
    append(rdir.join("log.jsonl"), br#"{"t":"2026-01-01T00:00:00Z","level":"info","message":"torn"#);
    patch_json(&rdir.join("run.json"), |v| {
        v["run"]["cloud"]["unanswered_since"] = json!("2026-11-09T00:00:00Z")
    });
    cloud.launch_raw("folo-run_gone-a1b2", 60);
    lost_launch(&home, &conn.id, "ci_dead", "folo-run_gone-a1b2", 3600.0, 3600.0);
    lost_launch(&home, &conn.id, "ci_none", "folo-run_gone-c3d4", 3600.0, 3600.0);

    let store = plane(&home, &cloud, fast());
    until("followed", || logged(&store, &rid, "following the run on its worker again").then_some(()));
    until("orphans terminated", || {
        let all = store.cloud_instances().unwrap();
        let st = |id: &str| all.iter().find(|i| i.id == id).map(|i| i.status);
        (st("ci_dead") == Some(CloudInstanceStatus::Terminated)
            && st("ci_none") == Some(CloudInstanceStatus::Terminated))
        .then_some(())
    });
    cloud.hold_epochs(false);
    assert_eq!(finished(&store, &rid).status, RunStatus::Completed);
    let m = store.run_metrics(&rid, &MetricsQuery::default()).unwrap();
    assert_eq!((steps(&m), epochs(&m), cloud.live()), ((1..=4).collect::<Vec<_>>(), vec![1, 2], 0));
}

#[test]
fn unseen_launch_watchdogs_retry_terminate_late_and_prune() {
    let e = Env::tuning("cloud-unseen-all", |t| t.unseen_every = Duration::from_millis(100));
    let removed = connect(&e.store);

    // Late-listed instances stay hidden initially, then appear and get terminated with accrued cost.
    for (id, age, dl) in [("ci_four", 240.0, 3600.0), ("ci_last", 7200.0, 30.0 - WATCHDOG_AFTER_DEADLINE)] {
        let name = format!("folo-run_late-{id}");
        e.cloud.hide(&name, true);
        e.cloud.launch_raw(&name, 3600);
        lost_launch(&e.home, &e.conn.id, id, &name, age, dl);
    }
    // Never-listed with removed connection gets error; flaky look retries and clears; old record prunes.
    lost_launch(&e.home, &removed.id, "ci_gone", "folo-run_never-b", 360.0, 3600.0);
    let (flaky, old) = ("folo-run_flaky-a1b2", "folo-run_old-a1b2");
    e.cloud.script_find(flaky, &[2], &[]);
    lost_launch(&e.home, &e.conn.id, "ci_flaky", flaky, 360.0, 3600.0);
    e.cloud.script_find(old, &[2], &[]);
    lost_launch(&e.home, &e.conn.id, "ci_old", old, 8.0 * 86_400.0, -8.0 * 86_400.0);

    until("initial sweep", || {
        let gone_ok = e.instance("ci_gone").is_some_and(|i| !i.status.is_alive());
        let last_ok = e.instance("ci_last").is_some_and(|i| !i.status.is_alive());
        let four_alive = e.instance("ci_four").is_some_and(|i| i.status.is_alive());
        (gone_ok && last_ok && four_alive).then_some(())
    });
    e.store.disconnect_cloud(&removed.id).unwrap();
    let gi = until("removed error", || e.instance("ci_gone").filter(|i| i.error.is_some()));
    assert!(gi.error.unwrap().contains("never listed"));

    for id in ["ci_four", "ci_last"] {
        e.cloud.hide(&format!("folo-run_late-{id}"), false);
    }
    until("late terminated", || (e.cloud.live() == 0).then_some(()));
    until("flaky cleared", || {
        (e.cloud.calls_with(Call::Find, flaky) >= 3
            && e.instance("ci_flaky").is_some_and(|i| i.error.is_none()))
        .then_some(())
    });
    until("old pruned", || e.instance("ci_old").is_none().then_some(()));
}

#[test]
fn spot_preemption_auto_resume_reaper_sync_preempt_and_restart() {
    // 1. Preempted worker auto-reprovisions & resumes from synced checkpoint while reaper cleans up old pod.
    let e = Env::tuning("cloud-spot-resume", |t| {
        t.release_wait = Duration::from_millis(80);
        t.reaper_every = Duration::from_millis(50);
    });
    e.cloud.hold_epochs(true);
    let run = e.start(3);
    let events = record(&e.store, &run.id);
    e.wait_synced(&run.id);
    let first_inst = e.run(&run.id).cloud.and_then(|c| c.instance_id).unwrap();
    e.cloud.fail(Call::Terminate, Fault::Fail(ErrorKind::Unavailable), usize::MAX);
    e.cloud.kill(0);
    e.wait_training(&run.id, 2);
    assert_eq!(e.instance(&first_inst).unwrap().status, CloudInstanceStatus::Terminating);
    e.cloud.clear(Call::Terminate);
    until("reaper pod-1", || e.instance(&first_inst).filter(|i| i.status == CloudInstanceStatus::Terminated));
    e.cloud.hold_epochs(false);

    let done = e.finish(&run.id);
    let events = events.join().unwrap();
    assert_eq!(
        (done.status, done.epoch, e.cloud.calls(Call::Launch), e.cloud.live()),
        (RunStatus::Completed, 3, 2, 0)
    );
    assert!(
        e.logged(&run.id, "attempt 1/3") && e.logged(&run.id, "uploading the checkpoint weights/last.folo")
    );
    let phases: Vec<CloudPhase> = events
        .iter()
        .filter_map(|ev| if let RunEvent::Cloud(c) = ev { Some(c.phase) } else { None })
        .collect();
    assert_eq!(
        phases
            .windows(2)
            .filter(|w| w[0] != CloudPhase::Provisioning && w[1] == CloudPhase::Provisioning)
            .count(),
        1
    );
    assert_eq!(
        (steps(&e.metrics(&run.id)), epochs(&e.metrics(&run.id))),
        ((1..=6).collect::<Vec<_>>(), vec![1, 2, 3])
    );

    // 2. Preemption during replacement sync auto-reprovisions a third pod cleanly.
    let es = Env::new("cloud-spot-sync-preempt");
    let rs = es.start_synced(3);
    es.cloud.gates.uploads.store(true, Ordering::SeqCst);
    es.cloud.kill(0);
    until("upload held", || {
        (es.cloud.calls(Call::Launch) >= 2 && es.cloud.gates.uploads_held.load(Ordering::SeqCst) > 0)
            .then_some(())
    });
    es.cloud.kill(1);
    es.cloud.gates.uploads.store(false, Ordering::SeqCst);
    until("pod-3", || (es.cloud.calls(Call::Launch) >= 3).then_some(()));
    es.cloud.hold_epochs(false);
    assert_eq!(
        (es.finish(&rs.id).status, es.cloud.calls(Call::Launch), es.cloud.live()),
        (RunStatus::Completed, 3, 0)
    );
    assert!(es.logged(&rs.id, "attempt 2/3"));

    // 3. Restart during preemption backoff resumes cleanly after stop interrupts recovery.
    let er = Env::tuning("cloud-spot-restart", |t| t.preemption_backoff = Duration::from_secs(60));
    let (home1, home2, cloud) = (er.home.clone(), er.dir.join("home2"), er.cloud.clone());
    let rr = er.start_synced(3);
    cloud.kill(0);
    let cjson = home1.join("runs").join(&rr.id).join("cloud.json");
    until("recovering", || {
        std::fs::read_to_string(&cjson)
            .ok()
            .is_some_and(|s| s.contains("\"recovering_preemption\": true"))
            .then_some(())
    });
    copy_dir_without_locks(&home1, &home2);
    let t0 = Instant::now();
    er.store.stop_run(&rr.id).unwrap();
    assert_eq!(
        (er.finish(&rr.id).status, t0.elapsed() < Duration::from_secs(30)),
        (RunStatus::Stopped, true)
    );
    assert!(er.logged(&rr.id, "stopped during preemption recovery"));
    er.store.shutdown();
    drop(er.store);

    cloud.hold_epochs(false);
    let s_ok = plane(&home2, &cloud, fast());
    assert_eq!((finished(&s_ok, &rr.id).status, cloud.live()), (RunStatus::Completed, 0));
    s_ok.shutdown();
}

#[test]
fn spot_preemption_budget_exclusions_and_per_run_override() {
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

    // 1. Per-run budget=1 records preemption metadata and fails when exhausted.
    e.cloud.hold_epochs(true);
    let r1 = e.start_opts(4, opts(1));
    e.wait_synced(&r1.id);
    let first_inst = e.run(&r1.id).cloud.and_then(|c| c.instance_id).unwrap();
    e.cloud.kill(0);
    e.wait_training(&r1.id, 2);
    let pre1 = e.store.get_run_with_preemption(&r1.id).unwrap().1.unwrap();
    assert_eq!((pre1.retries, pre1.max_retries, pre1.preempted_instances), (1, 1, vec![first_inst]));
    e.cloud.kill(1);
    e.assert_lost(&r1.id, 2, "exhausted all 1 attempt(s)");

    // 2. Per-run budget=0, manual termination, and preemption without synced checkpoint do not auto-resume.
    let r0 = e.start_opts(3, opts(0));
    e.wait_synced(&r0.id);
    e.cloud.kill(2);
    e.assert_lost(&r0.id, 3, "the weights copied so far stay");

    let rm = e.start_synced(3);
    e.store.terminate_instance(&e.run(&rm.id).cloud.unwrap().instance_id.unwrap()).unwrap();
    e.assert_lost(&rm.id, 4, "terminated by hand");

    e.cloud.gates.weights.store(true, Ordering::SeqCst);
    let rw = e.start(3);
    until("weights held", || (e.cloud.gates.weights_held.load(Ordering::SeqCst) > 0).then_some(()));
    e.cloud.kill(4);
    e.cloud.gates.weights.store(false, Ordering::SeqCst);
    e.assert_lost(&rw.id, 5, "no synced checkpoint");

    // 3. HTTP `max_preempt_retries` on checkpoint continuation.
    let mdir = e.home.join("models");
    std::fs::create_dir_all(&mdir).unwrap();
    std::fs::copy(e.weights(&r0.id).join("last.folo"), mdir.join("ckpt-spot.folo")).unwrap();
    let ckpt = e.store.list_models().unwrap().into_iter().find(|m| m.name == "ckpt-spot").unwrap().id;
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let c = Http::from_store(e.store.clone());
    let req = json!({ "checkpoint": ckpt, "dataset_id": e.ds.id, "epochs": 3, "imgsz": 64, "batch": 2, "device": "auto", "compute": { "connection_id": e.conn.id, "offer_id": "cpu@test" }, "max_preempt_retries": 0 });
    let cid = rt.block_on(c.created::<Value>("/api/runs", req))["id"].as_str().unwrap().to_string();
    e.wait_training(&cid, 6);
    e.cloud.kill(5);
    e.assert_lost(&cid, 6, "");
    e.store.shutdown();
}
