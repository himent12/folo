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

use super::common::{Http, dir_names_opt};
use super::harness::{
    Call, Env, Fault, TestCloud, cloud_run, connect, dataset, epochs, fast, finished, log_of, logged, no_gpu,
    offer, patch_json, phase, plane, record, rfc3339, run_of, steps, unix_now, until, wait_lock,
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
    until("epoch 1 here", || run_of(&store, &run.id).best);
    drop(store);
    wait_lock(home, &run.id);
    run.id
}

fn lost_launch(home: &Path, conn: &str, id: &str, name: &str, age: f64, deadline_in: f64) {
    let now = unix_now();
    let i = json!({ "id": id, "connection_id": conn, "provider": "test", "provider_ref": null, "name": name,
                    "run_id": null, "offer": offer("cpu@test", CloudAvailability::High), "status": "launching",
                    "created": rfc3339(now - age), "deadline": rfc3339(now + deadline_in) });
    let dir = home.join("cloud/instances");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{id}.json")), i.to_string()).unwrap();
}

fn copy_dir_without_locks(src: &Path, dst: &Path) {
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
    let done = e.finish(&run.id);
    assert_eq!((done.status, done.error_code.as_deref()), (RunStatus::Failed, Some("connection_not_found")));
    assert_eq!((e.cloud.calls(Call::Launch), e.cloud.live()), (0, 0));
    assert!(e.instances().is_empty());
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
    until("the instance runs", || e.logged(&run.id, "the instance runs").then_some(()));
    assert_eq!(phase(&e.run(&run.id)), CloudPhase::Booting);
    e.cloud.kill(0);
    let done = e.finish(&run.id);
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
    assert_eq!(e.instances()[0].status, CloudInstanceStatus::Terminated);
}

#[test]
fn lost_worker_on_stop_or_checkpoint_copy_keeps_synced_weights() {
    let e = Env::tuning("cloud-stop-copy-lost", |t| t.max_preemption_retries = 0);
    // 1. Stop finding worker already gone fails as cloud_instance_lost while keeping synced last.folo.
    let r1 = e.start_synced(2);
    e.cloud.kill(0);
    e.store.stop_run(&r1.id).unwrap();
    e.assert_lost(&r1.id, 1, "resume the run");
    assert!(e.weights(&r1.id).join("last.folo").is_file());

    // 2. Worker goes silent right after checkpoint download, recovers, then dies; copied checkpoint stays.
    e.cloud.hold_epochs(true);
    e.cloud.gates.cut_after_weights.store(true, Ordering::SeqCst);
    let r2 = e.start(2);
    let weights = e.weights(&r2.id);
    until("checkpoint fetched", || {
        dir_names_opt(&weights)
            .into_iter()
            .any(|n| n.starts_with(".last.folo.copy.") || n == "last.folo")
            .then_some(())
    });
    let silent = || e.run(&r2.id).cloud.and_then(|c| c.unanswered_since);
    until("silence on run", silent);
    e.cloud.gates.cut_after_weights.store(false, Ordering::SeqCst);
    e.cloud.gates.cut.store(false, Ordering::SeqCst);
    until("worker answers again", || silent().is_none().then_some(()));
    e.cloud.kill(1);
    let lost = e.assert_lost(&r2.id, 2, "");
    assert!(weights.join("last.folo").is_file());
    let cloud = lost.cloud.unwrap();
    assert!(cloud.synced.is_some() && cloud.unanswered_since.is_none());
}

#[test]
fn an_instance_lost_while_its_weights_are_collected_loses_the_run() {
    let e = Env::tuning("cloud-collect-lost", |t| t.checkpoint_every = Duration::from_secs(3600));
    let run = e.start_synced(2);
    e.cloud.gates.weights.store(true, Ordering::SeqCst);
    e.store.stop_run(&run.id).unwrap();
    until("collection's copy", || (e.cloud.gates.weights_held.load(Ordering::SeqCst) > 0).then_some(()));
    assert_eq!(phase(&e.run(&run.id)), CloudPhase::Collecting);
    e.cloud.kill(0);
    e.cloud.gates.weights.store(false, Ordering::SeqCst);
    let lost = e.assert_lost(&run.id, 1, "copying weights/last.folo");
    assert!(lost.error.as_deref().unwrap().contains("resume the run"));
    assert!(e.weights(&run.id).join("last.folo").is_file());
    assert_eq!(lost.cloud.unwrap().ended_in, Some(CloudPhase::Collecting));
}

#[test]
fn panic_and_refused_termination_still_release_instances() {
    let e = Env::new("cloud-panic-term");
    e.cloud.fail(Call::State, Fault::Panic, 1);
    let done = e.finish(&e.start(1).id);
    assert_eq!(
        (done.status, done.error_code.as_deref(), e.cloud.live(), phase(&done)),
        (RunStatus::Failed, Some("internal"), 0, CloudPhase::Released)
    );
    assert!(done.error.as_deref().unwrap().contains("panicked"));

    e.cloud.fail(Call::Terminate, Fault::Fail(ErrorKind::Unavailable), usize::MAX);
    let run = e.start(1);
    assert_eq!(e.finish(&run.id).status, RunStatus::Completed);
    assert!(e.logged(&run.id, "the instance is not terminated yet"));
    let i = e.instances().into_iter().find(|i| i.status == CloudInstanceStatus::Terminating).unwrap();
    assert!(i.error.unwrap().contains("refuses Terminate"));
    assert!(
        e.cloud.live() == 1
            && e.store.disconnect_cloud(&e.conn.id).unwrap_err().body.code == "connection_in_use"
    );
    e.cloud.clear(Call::Terminate);
    until("reaper's termination", || {
        e.instance(&i.id).filter(|x| x.status == CloudInstanceStatus::Terminated)
    });
    assert!(e.cloud.live() == 0 && e.instance(&i.id).unwrap().error.is_none());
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
    let stopped = e.run(&run.id);
    assert_eq!(
        (e.cloud.live(), stopped.status, phase(&stopped)),
        (0, RunStatus::Stopped, CloudPhase::Released)
    );
    assert!(e.logged(&run.id, "this server shuts down while the run is"));
    assert_eq!(e.instances()[0].status, CloudInstanceStatus::Terminated);
}

#[test]
fn the_deadline_stops_the_run_and_releases_its_instance() {
    let e = Env::tuning("cloud-deadline", |t| t.max_run = Some(Duration::from_secs(2)));
    e.cloud.hold_epochs(true);
    let run = e.start(3);
    assert_eq!((e.finish(&run.id).status, e.cloud.live()), (RunStatus::Stopped, 0));
    assert!(e.logged(&run.id, "the time limit of 2.0 s"));
}

#[test]
fn a_stop_retries_delivery_after_a_transient_worker_outage() {
    let e = Env::tuning("cloud-stop-retry", |t| t.lost_grace = Duration::from_secs(60));
    let run = e.start_synced(5);
    e.cloud.gates.down.store(true, Ordering::SeqCst);
    e.store.stop_run(&run.id).unwrap();
    until("initial stop failed", || e.logged(&run.id, "asking the worker to stop the run").then_some(()));
    e.cloud.gates.down.store(false, Ordering::SeqCst);
    e.cloud.hold_epochs(false);
    let t0 = Instant::now();
    assert_eq!((e.finish(&run.id).status, e.cloud.live()), (RunStatus::Stopped, 0));
    assert!(t0.elapsed() < Duration::from_secs(30));
}

#[test]
fn cloud_recovery_heals_torn_logs_and_metrics_before_appending() {
    let e = Env::new("cloud-torn-recovery");
    let (home, cloud, ds, conn) = (e.home.clone(), e.cloud.clone(), e.ds.clone(), e.conn.clone());
    let append = |p: PathBuf, b: &[u8]| {
        std::fs::OpenOptions::new().append(true).open(p).unwrap().write_all(b).unwrap()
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

#[test]
fn instances_listed_after_the_wait_are_still_terminated() {
    let e = Env::tuning("cloud-listed-late", |t| t.unseen_every = Duration::from_millis(100));
    let cases = [
        ("ci_four", 240.0, 3600.0),
        ("ci_six", 360.0, 3600.0),
        ("ci_hours", 7200.0, 3600.0),
        ("ci_last", 7200.0, 30.0 - WATCHDOG_AFTER_DEADLINE),
    ];
    for (id, age, deadline_in) in cases {
        let name = format!("folo-run_late-{id}");
        e.cloud.hide(&name, true);
        e.cloud.launch_raw(&name, 3600);
        lost_launch(&e.home, &e.conn.id, id, &name, age, deadline_in);
    }
    let ended = until("records looked at", || {
        let all = e.instances();
        let alive = |id: &str| all.iter().find(|i| i.id == id).map(|i| i.status.is_alive());
        (alive("ci_four") == Some(true)
            && ["ci_six", "ci_hours", "ci_last"].iter().all(|i| alive(i) != Some(true)))
        .then_some(all)
    });
    assert_eq!(e.cloud.live(), 4);

    for (id, ..) in cases {
        e.cloud.hide(&format!("folo-run_late-{id}"), false);
    }
    until("every instance terminated", || (e.cloud.live() == 0).then_some(()));
    for (id, age, _) in cases {
        let i = until(id, || e.instance(id).filter(|i| i.status == CloudInstanceStatus::Terminated));
        assert!(i.cost_usd.unwrap() >= age / 3600.0 * 0.36 - 1e-3 && i.error.is_none(), "{id}: {i:?}");
    }
    for i in ended.iter().filter(|i| i.id != "ci_four") {
        assert_eq!((i.ended.as_ref(), i.cost_usd), (Some(&i.created), Some(0.0)), "{i:?}");
    }
}

#[test]
fn an_instance_never_listed_ends_at_no_cost_and_is_still_looked_for_after_its_watchdog_is_due() {
    let e = Env::tuning("cloud-never-listed", |t| t.unseen_every = Duration::from_millis(100));
    let (kept, removed) = (&e.conn, connect(&e.store));
    lost_launch(&e.home, &kept.id, "ci_kept", "folo-run_never-a", 360.0, -1.0 - WATCHDOG_AFTER_DEADLINE);
    lost_launch(&e.home, &removed.id, "ci_gone", "folo-run_never-b", 360.0, 3600.0);
    for id in ["ci_kept", "ci_gone"] {
        let i = until(id, || e.instance(id).filter(|i| !i.status.is_alive()));
        assert_eq!(
            (i.status, i.ended.as_ref(), i.cost_usd),
            (CloudInstanceStatus::Terminated, Some(&i.created), Some(0.0))
        );
    }
    e.store.disconnect_cloud(&removed.id).unwrap();
    let gone = until("failed look", || e.instance("ci_gone").filter(|i| i.error.is_some()));
    let msg = gone.error.unwrap();
    assert!(
        msg.contains("never listed")
            && msg.contains(&removed.id)
            && gone.status == CloudInstanceStatus::Terminated
    );
    until("looked for again", || (e.cloud.calls_with(Call::Find, "folo-run_never-a") >= 2).then_some(()));
    assert!(
        std::fs::read_to_string(e.home.join("cloud/instances/ci_kept.json"))
            .unwrap()
            .contains("unseen_until")
    );
    let kept_i = e.instance("ci_kept").unwrap();
    assert_eq!(
        (kept_i.status, kept_i.cost_usd, kept_i.error),
        (CloudInstanceStatus::Terminated, Some(0.0), None)
    );
    e.store.disconnect_cloud(&kept.id).unwrap();
}

#[test]
fn unseen_watchdog_retries_failed_looks_terminates_late_and_prunes_on_final_look() {
    let e = Env::new("cloud-unseen-sweeps");
    // 1. Failed look is retried at next sweep and clears error.
    let flaky = "folo-run_flaky-a1b2";
    e.cloud.script_find(flaky, &[2], &[]);
    lost_launch(&e.home, &e.conn.id, "ci_flaky", flaky, 360.0, 3600.0);
    // 2. Instance listed after its watchdog was due is still found and terminated.
    let later = "folo-run_later-a1b2";
    e.cloud.launch_raw(later, 3600);
    e.cloud.script_find(later, &[], &[1]);
    lost_launch(&e.home, &e.conn.id, "ci_later", later, 7200.0, -60.0 - WATCHDOG_AFTER_DEADLINE);
    // 3. Old watch ends and prunes only after a last look succeeds.
    let old = "folo-run_old-a1b2";
    e.cloud.script_find(old, &[2], &[]);
    lost_launch(&e.home, &e.conn.id, "ci_old", old, 8.0 * 86_400.0, -8.0 * 86_400.0);

    until("flaky third look", || (e.cloud.calls_with(Call::Find, flaky) >= 3).then_some(()));
    let fi = until("flaky error cleared", || e.instance("ci_flaky").filter(|i| i.error.is_none()));
    assert_eq!((fi.status, fi.cost_usd), (CloudInstanceStatus::Terminated, Some(0.0)));

    until("later instance terminated", || (e.cloud.live() == 0).then_some(()));
    let li = until("later record", || {
        e.instance("ci_later").filter(|i| i.status == CloudInstanceStatus::Terminated)
    });
    assert!(li.cost_usd.unwrap() >= 2.0 * 0.36 - 1e-3, "{li:?}");

    until("old record pruned", || e.instance("ci_old").is_none().then_some(()));
    assert_eq!(e.cloud.calls_with(Call::Find, old), 3);
}

#[test]
fn a_preempted_worker_auto_reprovisions_and_resumes_from_synced_checkpoint() {
    let e = Env::new("cloud-spot-resume");
    e.cloud.hold_epochs(true);
    let run = e.start(3);
    let events = record(&e.store, &run.id);
    e.wait_synced(&run.id);
    let first_inst = e.run(&run.id).cloud.and_then(|c| c.instance_id).unwrap();
    e.cloud.kill(0);
    until("replacement launched", || (e.cloud.calls(Call::Launch) >= 2).then_some(()));
    e.cloud.hold_epochs(false);

    let done = e.finish(&run.id);
    let events = events.join().unwrap();
    assert_eq!((done.status, done.epoch, phase(&done)), (RunStatus::Completed, 3, CloudPhase::Released));
    assert_eq!((e.cloud.calls(Call::Launch), e.cloud.live()), (2, 0));
    for needle in ["worker preempted or lost", "attempt 1/3", "uploading the checkpoint weights/last.folo"] {
        assert!(e.logged(&run.id, needle), "missing `{needle}` in {:?}", log_of(&e.store, &run.id));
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

    let m = e.metrics(&run.id);
    assert_eq!((steps(&m), epochs(&m)), ((1..=6).collect::<Vec<_>>(), vec![1, 2, 3]));
    let insts = e.instances();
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
    let insts = e.instances();
    assert!(insts.len() == 3 && insts.iter().all(|i| i.status == CloudInstanceStatus::Terminated));
}

#[test]
fn stop_request_during_preemption_backoff_cancels_recovery_promptly() {
    let e = Env::tuning("cloud-spot-stop", |t| t.preemption_backoff = Duration::from_secs(60));
    let run = e.start_synced(3);
    e.cloud.kill(0);
    until("recovery", || e.logged(&run.id, "auto-resuming from synced checkpoint").then_some(()));
    let t0 = Instant::now();
    e.store.stop_run(&run.id).unwrap();
    let done = e.finish(&run.id);
    assert!(t0.elapsed() < Duration::from_secs(30));
    assert_eq!((done.status, e.cloud.calls(Call::Launch), e.cloud.live()), (RunStatus::Stopped, 1, 0));
    assert!(
        e.logged(&run.id, "stopped during preemption recovery")
            && e.weights(&run.id).join("last.folo").is_file()
    );
}

#[test]
fn manual_termination_and_preemption_without_checkpoint_do_not_auto_resume() {
    let e = Env::new("cloud-spot-exclusions");
    let r1 = e.start_synced(3);
    let inst1 = e.run(&r1.id).cloud.and_then(|c| c.instance_id).unwrap();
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
    let first_id = e.run(&run.id).cloud.and_then(|c| c.instance_id).unwrap();

    e.cloud.fail(Call::Terminate, Fault::Fail(ErrorKind::Unavailable), usize::MAX);
    e.cloud.kill(0);
    e.wait_training(&run.id, 2);
    assert_eq!(e.instance(&first_id).unwrap().status, CloudInstanceStatus::Terminating);

    e.cloud.clear(Call::Terminate);
    until("reaper confirms pod-1", || {
        e.instance(&first_id).filter(|i| i.status == CloudInstanceStatus::Terminated)
    });
    assert!(e.run(&run.id).status.is_active());
    e.cloud.hold_epochs(false);
    assert_eq!((e.finish(&run.id).status, e.cloud.live()), (RunStatus::Completed, 0));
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
    let done = e.finish(&run.id);
    assert_eq!(
        (done.status, done.epoch, e.cloud.calls(Call::Launch), e.cloud.live()),
        (RunStatus::Completed, 3, 3, 0)
    );
    assert!(e.logged(&run.id, "attempt 2/3"));
}

#[test]
fn restart_during_preemption_recovery_continues_auto_resume() {
    let e = Env::tuning("cloud-spot-restart-backoff", |t| t.preemption_backoff = Duration::from_secs(60));
    let (home1, home2, cloud) = (e.home.clone(), e.dir.join("home2"), e.cloud.clone());
    let damaged = e.dir.join("damaged");
    let run = e.start_synced(3);
    cloud.kill(0);
    let cjson = home1.join("runs").join(&run.id).join("cloud.json");
    until("recovering persisted", || {
        (e.logged(&run.id, "auto-resuming from synced checkpoint")
            && std::fs::read_to_string(&cjson)
                .ok()
                .is_some_and(|s| s.contains("\"recovering_preemption\": true")))
        .then_some(())
    });

    copy_dir_without_locks(&home1, &home2);
    copy_dir_without_locks(&home1, &damaged);
    e.store.stop_run(&run.id).unwrap();
    let _ = e.finish(&run.id);
    e.store.shutdown();
    drop(e.store);

    let last = damaged.join("runs").join(&run.id).join("weights/last.folo");
    let good = std::fs::read(&last).unwrap();
    std::fs::write(&last, &good[..good.len() / 2]).unwrap();
    let store = plane(&damaged, &cloud, fast());
    let failed = finished(&store, &run.id);
    assert_eq!((failed.status, cloud.calls(Call::Launch)), (RunStatus::Failed, 1));
    let error = failed.error.unwrap();
    for part in
        ["restarted during preemption recovery, but no incomplete weights/last.folo", "last.folo is damaged"]
    {
        assert!(error.contains(part), "{error}");
    }
    store.shutdown();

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
    let first_inst = e.run(&r1.id).cloud.and_then(|c| c.instance_id).unwrap();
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
    let c = Http::from_store(e.store.clone());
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
