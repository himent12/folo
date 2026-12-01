//! Failures and releases: removed connection, boot failures, lost worker, panics, refused terminations,
//! crash recovery, shutdown, deadline, stop retry, and torn log/metric healing.

use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use folo_cloud::ErrorKind;
use folo_server::api::*;
use folo_server::cloud::Tuning;
use folo_server::store::MetricsQuery;
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::json;

use super::harness::{
    Call, Env, Fault, TestCloud, cloud_run, connect, dataset, epochs, fast, finished, log_of, logged, no_gpu,
    offer, patch_json, phase, plane, rfc3339, run_of, steps, unix_now, until, wait_lock,
};

fn crash_after_epoch1(
    store: Arc<RealStore>,
    cloud: &TestCloud,
    home: &Path,
    ds: &Dataset,
    conn: &str,
) -> String {
    cloud.hold_epochs(true);
    let run = store.create_run(cloud_run(ds, conn, 2)).unwrap();
    until("epoch 1 here", || run_of(&store, &run.id).best);
    drop(store);
    wait_lock(home, &run.id);
    run.id
}

#[test]
fn a_connection_removed_while_a_run_starts_has_nothing_launched_on_it() {
    let e = Env::new("cloud-disconnect-race");
    e.cloud.hold(Call::Offers);
    let creating = {
        let (store, cfg) = (e.store.clone(), cloud_run(&e.ds, &e.conn.id, 1));
        std::thread::spawn(move || store.create_run(cfg))
    };
    until("offers asked for", || (e.cloud.calls(Call::Offers) == 1).then_some(()));
    e.store.disconnect_cloud(&e.conn.id).unwrap();
    e.cloud.release(Call::Offers);
    let run = creating.join().unwrap().unwrap();
    let done = finished(&e.store, &run.id);
    assert_eq!((done.status, done.error_code.as_deref()), (RunStatus::Failed, Some("connection_not_found")));
    assert_eq!((e.cloud.calls(Call::Launch), e.cloud.live()), (0, 0));
    assert!(e.store.cloud_instances().unwrap().is_empty());
}

#[test]
fn boot_failures_name_the_check_and_release() {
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
    let err = boot("old", fast());
    assert!(err.contains("cannot train cloud runs") && err.contains("uploads, run_cursors, run_checkpoint"));
    cloud.gates.old.store(false, Ordering::SeqCst);
    assert!(boot("no-gpu", Tuning { require_gpu: true, ..fast() }).contains("no GPU FOLO can use"));
}

#[test]
fn an_instance_that_gives_up_before_its_worker_answers_fails_the_boot_at_once() {
    let e = Env::new("cloud-setup");
    e.cloud.gates.down.store(true, Ordering::SeqCst);
    let run = e.start(1);
    until("the instance runs", || logged(&e.store, &run.id, "the instance runs").then_some(()));
    assert_eq!(phase(&run_of(&e.store, &run.id)), CloudPhase::Booting);
    e.cloud.kill(0);
    let done = finished(&e.store, &run.id);
    assert_eq!(
        (done.status, done.error_code.as_deref(), phase(&done)),
        (RunStatus::Failed, Some("cloud_boot_failed"), CloudPhase::Released)
    );
    let msg = done.error.clone().unwrap();
    assert!(
        msg.contains("its setup failed")
            && msg.contains("installs FOLO from http")
            && msg.contains("log at Test cloud")
            && !msg.contains("did not answer within")
    );
    assert_eq!(done.cloud.as_ref().unwrap().ended_in, Some(CloudPhase::Booting));
    assert_eq!(e.store.cloud_instances().unwrap()[0].status, CloudInstanceStatus::Terminated);
}

#[test]
fn a_stop_that_finds_the_worker_gone_loses_the_run_instead_of_collecting() {
    let e = Env::tuning("cloud-stop-lost", |t| t.max_preemption_retries = 0);
    let run = e.start_synced(2);
    e.cloud.kill(0);
    e.store.stop_run(&run.id).unwrap();
    e.assert_lost(&run.id, 1, "resume the run");
    assert!(e.weights(&run.id).join("last.folo").is_file());
}

#[test]
fn an_instance_lost_while_its_weights_are_collected_loses_the_run() {
    let e = Env::tuning("cloud-collect-lost", |t| t.checkpoint_every = Duration::from_secs(3600));
    let run = e.start_synced(2);
    e.cloud.gates.weights.store(true, Ordering::SeqCst);
    e.store.stop_run(&run.id).unwrap();
    until("collection's copy", || (e.cloud.gates.weights_held.load(Ordering::SeqCst) > 0).then_some(()));
    assert_eq!(phase(&run_of(&e.store, &run.id)), CloudPhase::Collecting);
    e.cloud.kill(0);
    e.cloud.gates.weights.store(false, Ordering::SeqCst);
    let lost = e.assert_lost(&run.id, 1, "copying weights/last.folo");
    assert!(lost.error.as_deref().unwrap().contains("resume the run"));
    assert!(e.weights(&run.id).join("last.folo").is_file());
    assert_eq!(lost.cloud.unwrap().ended_in, Some(CloudPhase::Collecting));
}

#[test]
fn a_checkpoint_fetched_just_before_the_worker_is_lost_is_kept() {
    let e = Env::tuning("cloud-copy-lost", |t| t.max_preemption_retries = 0);
    e.cloud.hold_epochs(true);
    e.cloud.gates.cut_after_weights.store(true, Ordering::SeqCst);
    let run = e.start(2);
    let weights = e.weights(&run.id);
    until("checkpoint fetched", || {
        std::fs::read_dir(&weights)
            .ok()?
            .filter_map(Result::ok)
            .map(|x| x.file_name().to_string_lossy().into_owned())
            .any(|n| n.starts_with(".last.folo.copy.") || n == "last.folo")
            .then_some(())
    });
    let silent = || run_of(&e.store, &run.id).cloud.and_then(|c| c.unanswered_since);
    until("silence on run", silent);
    e.cloud.gates.cut_after_weights.store(false, Ordering::SeqCst);
    e.cloud.gates.cut.store(false, Ordering::SeqCst);
    until("worker answers again", || silent().is_none().then_some(()));
    e.cloud.kill(0);
    let lost = e.assert_lost(&run.id, 1, "");
    assert!(weights.join("last.folo").is_file());
    let cloud = lost.cloud.unwrap();
    assert!(cloud.synced.is_some() && cloud.unanswered_since.is_none());
}

#[test]
fn a_panic_still_releases_the_instance() {
    let e = Env::new("cloud-panic");
    e.cloud.fail(Call::State, Fault::Panic, 1);
    let done = finished(&e.store, &e.start(1).id);
    assert_eq!(
        (done.status, done.error_code.as_deref(), e.cloud.live(), phase(&done)),
        (RunStatus::Failed, Some("internal"), 0, CloudPhase::Released)
    );
    assert!(done.error.as_deref().unwrap().contains("panicked"));
}

#[test]
fn a_refused_termination_is_retried_until_it_succeeds() {
    let e = Env::new("cloud-terminate");
    e.cloud.fail(Call::Terminate, Fault::Fail(ErrorKind::Unavailable), usize::MAX);
    let run = e.start(1);
    assert_eq!(finished(&e.store, &run.id).status, RunStatus::Completed);
    assert!(logged(&e.store, &run.id, "the instance is not terminated yet"));
    let i = e.store.cloud_instances().unwrap().remove(0);
    assert!(i.status == CloudInstanceStatus::Terminating && i.error.unwrap().contains("refuses Terminate"));
    assert!(
        e.cloud.live() == 1
            && e.store.disconnect_cloud(&e.conn.id).unwrap_err().body.code == "connection_in_use"
    );
    e.cloud.clear(Call::Terminate);
    until("reaper's termination", || {
        (e.store.cloud_instances().unwrap()[0].status == CloudInstanceStatus::Terminated).then_some(())
    });
    assert!(e.cloud.live() == 0 && e.store.cloud_instances().unwrap()[0].error.is_none());
}

#[test]
fn a_restart_releases_what_a_crash_left_and_follows_a_training_run_again() {
    let e = Env::new("cloud-restart");
    let (home, cloud, conn) = (e.home.clone(), e.cloud.clone(), e.conn.clone());
    let rid = crash_after_epoch1(e.store, &cloud, &home, &e.ds, &conn.id);

    patch_json(&home.join("runs").join(&rid).join("run.json"), |v| {
        v["run"]["cloud"]["unanswered_since"] = json!("2026-11-09T00:00:00Z");
    });
    cloud.gates.cut_after_weights.store(true, Ordering::SeqCst);
    cloud.gates.cut.store(true, Ordering::SeqCst);
    cloud.launch_raw("folo-run_gone-a1b2", 60);
    let created = rfc3339(unix_now() - 3600.0);
    for (id, name) in [("ci_dead", "folo-run_gone-a1b2"), ("ci_none", "folo-run_gone-c3d4")] {
        let rec = json!({ "id": id, "connection_id": conn.id, "provider": "test", "provider_ref": null, "name": name,
                          "run_id": "run_gone", "offer": offer("cpu@test", CloudAvailability::High),
                          "status": "launching", "created": created });
        std::fs::write(home.join("cloud/instances").join(format!("{id}.json")), rec.to_string()).unwrap();
    }
    assert_eq!(cloud.live(), 2);

    let store = plane(&home, &cloud, fast());
    until("run followed", || logged(&store, &rid, "following the run on its worker again").then_some(()));
    until("asked in vain", || logged(&store, &rid, "the worker did not answer").then_some(()));
    assert_eq!(
        run_of(&store, &rid).cloud.and_then(|c| c.unanswered_since).as_deref(),
        Some("2026-11-09T00:00:00Z")
    );
    cloud.gates.cut_after_weights.store(false, Ordering::SeqCst);
    cloud.gates.cut.store(false, Ordering::SeqCst);
    until("silence cleared", || {
        run_of(&store, &rid).cloud.is_some_and(|c| c.unanswered_since.is_none()).then_some(())
    });
    until("orphan terminated", || {
        let all = store.cloud_instances().unwrap();
        let st = |id: &str| all.iter().find(|i| i.id == id).map(|i| (i.status, i.cost_usd));
        (st("ci_dead").is_some_and(|s| s.0 == CloudInstanceStatus::Terminated)
            && st("ci_none") == Some((CloudInstanceStatus::Terminated, Some(0.0))))
        .then_some(())
    });
    cloud.hold_epochs(false);
    assert_eq!(finished(&store, &rid).status, RunStatus::Completed);
    let m = store.run_metrics(&rid, &MetricsQuery::default()).unwrap();
    assert_eq!((steps(&m), epochs(&m)), ((1..=4).collect::<Vec<_>>(), vec![1, 2]));
    let worker = cloud.worker(0);
    let w = worker.list_runs().unwrap().remove(0);
    assert_eq!((m, cloud.live()), (worker.run_metrics(&w.id, &MetricsQuery::default()).unwrap(), 0));
}

#[test]
fn a_shutdown_before_training_releases_the_instance() {
    let e = Env::new("cloud-shutdown");
    e.cloud.starting.store(u32::MAX, Ordering::SeqCst);
    let run = e.start(1);
    until("launched", || (e.cloud.live() == 1).then_some(()));
    e.store.shutdown();
    let stopped = run_of(&e.store, &run.id);
    assert_eq!(
        (e.cloud.live(), stopped.status, phase(&stopped)),
        (0, RunStatus::Stopped, CloudPhase::Released)
    );
    assert!(logged(&e.store, &run.id, "this server shuts down while the run is"));
    assert_eq!(e.store.cloud_instances().unwrap()[0].status, CloudInstanceStatus::Terminated);
}

#[test]
fn the_deadline_stops_the_run_and_releases_its_instance() {
    let e = Env::tuning("cloud-deadline", |t| t.max_run = Some(Duration::from_secs(2)));
    e.cloud.hold_epochs(true);
    let run = e.start(3);
    assert_eq!((finished(&e.store, &run.id).status, e.cloud.live()), (RunStatus::Stopped, 0));
    assert!(logged(&e.store, &run.id, "the time limit of 2.0 s"));
}

#[test]
fn a_stop_retries_delivery_after_a_transient_worker_outage() {
    let e = Env::tuning("cloud-stop-retry", |t| t.lost_grace = Duration::from_secs(60));
    let run = e.start_synced(5);
    e.cloud.gates.down.store(true, Ordering::SeqCst);
    e.store.stop_run(&run.id).unwrap();
    until("initial stop failed", || {
        logged(&e.store, &run.id, "asking the worker to stop the run").then_some(())
    });
    e.cloud.gates.down.store(false, Ordering::SeqCst);
    e.cloud.hold_epochs(false);
    let t0 = Instant::now();
    assert_eq!((finished(&e.store, &run.id).status, e.cloud.live()), (RunStatus::Stopped, 0));
    assert!(t0.elapsed() < Duration::from_secs(30));
}

#[test]
fn cloud_recovery_heals_torn_logs_and_metrics_before_appending() {
    let e = Env::new("cloud-torn-recovery");
    let (home, cloud, ds, conn) = (e.home.clone(), e.cloud.clone(), e.ds.clone(), e.conn.clone());
    let append = |p: std::path::PathBuf, b: &[u8]| {
        std::fs::OpenOptions::new().append(true).open(p).unwrap().write_all(b).unwrap();
    };

    let r1 = crash_after_epoch1(e.store, &cloud, &home, &ds, &conn.id);
    let r1_dir = home.join("runs").join(&r1);
    append(r1_dir.join("metrics.jsonl"), br#"{"event":"step","epoch":2,"step":3"#);
    append(r1_dir.join("log.jsonl"), br#"{"t":"2026-01-01T00:00:00Z","level":"info","message":"torn"#);

    let store = plane(&home, &cloud, fast());
    until("followed again", || logged(&store, &r1, "following the run on its worker again").then_some(()));
    cloud.hold_epochs(false);
    assert_eq!(finished(&store, &r1).status, RunStatus::Completed);
    let m = store.run_metrics(&r1, &MetricsQuery::default()).unwrap();
    assert_eq!((steps(&m), epochs(&m)), ((1..=4).collect::<Vec<_>>(), vec![1, 2]));
    assert!(logged(&store, &r1, "following the run on its worker again"));

    let r2 = crash_after_epoch1(store, &cloud, &home, &ds, &conn.id);
    let r2_dir = home.join("runs").join(&r2);
    patch_json(&r2_dir.join("cloud.json"), |v| {
        v["outcome"] = json!({ "status": "completed", "error": null, "code": null });
    });
    append(
        r2_dir.join("log.jsonl"),
        br#"{"t":"2026-01-01T00:00:00Z","level":"info","message":"torn-before-release"#,
    );

    let store = plane(&home, &cloud, fast());
    assert_eq!(finished(&store, &r2).status, RunStatus::Completed, "{:?}", log_of(&store, &r2));
    assert!(logged(&store, &r2, "terminating the instance") && cloud.live() == 0);
}
