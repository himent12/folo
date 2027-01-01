//! Colab local SGD with the real trainer, worker HTTP API and controller over loopback.

use std::sync::atomic::Ordering;
use std::time::Duration;

use folo_cloud::ErrorKind;
use folo_server::Store;
use folo_server::api::{CloudPhase, RunStatus, SyntheticDataset, TrainConfig};
use folo_server::store::RunOptions;

use super::damaged::{assert_last_is_the_model, damage_best};
use super::harness::{Call, Env, Fault, cloud_run, epochs, log_of, phase, until};

fn config(e: &Env, size: u32) -> TrainConfig {
    let mut c = cloud_run(&e.ds, &e.conn.id, 1);
    c.compute.as_mut().unwrap().swarm_size = size;
    c
}

#[test]
fn swarm_checks_width_provider_dataset_and_paid_balance_before_renting() {
    let e = Env::new("cloud-swarm-preflight");
    for size in [0, 2, 9] {
        let err = e.store.create_run(config(&e, size)).unwrap_err();
        assert!(err.body.message.contains("swarm_size"), "{}", err.body.message);
    }
    e.cloud.swarm.store(true, Ordering::SeqCst);
    assert!(e.store.create_run(config(&e, 5)).unwrap_err().body.message.contains("training images"));
    e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
    let run = e.store.create_run(config(&e, 2)).unwrap();
    let done = e.finish(&run.id);
    assert_eq!(done.status, RunStatus::Failed);
    assert_eq!(e.cloud.calls(Call::Balance), 1);
    assert_eq!(e.cloud.calls(Call::Launch), 0);
    assert!(e.instances().is_empty());
}

#[test]
fn partial_swarm_launch_and_worker_mismatch_release_every_runtime() {
    for quota in [true, false] {
        let e = Env::new("cloud-swarm-refused");
        e.cloud.swarm.store(true, Ordering::SeqCst);
        if quota {
            e.cloud.quota.store(1, Ordering::SeqCst);
        } else {
            e.cloud.gates.old.store(true, Ordering::SeqCst);
        }
        let run = e.store.create_run(config(&e, 2)).unwrap();
        let done = e.finish(&run.id);
        assert_eq!((done.status, phase(&done)), (RunStatus::Failed, CloudPhase::Released));
        assert!(
            e.logged(&run.id, if quota { "runtime quota" } else { "swarm protocol" }),
            "{:?}",
            log_of(&e.store, &run.id)
        );
        assert_eq!(e.cloud.live(), 0);
        assert!(!e.instances().is_empty());
        assert!(e.instances().iter().all(|i| !i.status.is_alive()));
    }
}

#[test]
fn stopping_releases_the_ready_gpu_while_another_allocation_is_still_in_flight() {
    let e = Env::new("cloud-swarm-stop-launch");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    e.cloud.hold_after(Call::Launch, 1);
    let run = e.store.create_run(config(&e, 2)).unwrap();
    until("first GPU ready and another launch held", || {
        (e.cloud.calls(Call::Launch) == 2 && e.instances().iter().any(|i| i.provider_ref.is_some()))
            .then_some(())
    });
    e.store.stop_run(&run.id).unwrap();
    until("known runtime terminated without waiting for the other allocation", || {
        (e.cloud.calls(Call::Terminate) >= 1 && e.cloud.live() == 0).then_some(())
    });
    e.cloud.release(Call::Launch);
    let done = e.finish(&run.id);
    assert_eq!((done.status, e.cloud.live()), (RunStatus::Stopped, 0));
    assert_eq!(e.instances().len(), 2);
    assert!(e.instances().iter().all(|i| !i.status.is_alive()));
}

#[test]
fn swarm_shutdown_releases_the_group_while_the_second_balance_check_is_held() {
    let e = Env::new("cloud-swarm-shutdown-before-training");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    e.cloud.hold_after(Call::Balance, 1);
    let run = e.store.create_run(config(&e, 2)).unwrap();
    until("second balance check", || (e.cloud.calls(Call::Balance) == 2).then_some(()));
    assert_eq!(e.cloud.live(), 2);
    std::thread::scope(|scope| {
        scope.spawn(|| e.store.shutdown());
        super::harness::wait_sync("release before balance reply", Duration::from_secs(15), || {
            (e.cloud.live() == 0).then_some(())
        });
        e.cloud.release(Call::Balance);
    });
    let done = e.finish(&run.id);
    assert_eq!((done.status, phase(&done)), (RunStatus::Stopped, CloudPhase::Released));
    assert!(e.metrics(&run.id).steps.is_empty());
}

#[test]
fn exhausted_balance_after_provisioning_releases_the_group_before_training() {
    let e = Env::new("cloud-swarm-balance");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    e.cloud.hold(Call::Launch);
    let run = e.store.create_run(config(&e, 2)).unwrap();
    until("both workers provisioning", || (e.cloud.calls(Call::Launch) == 2).then_some(()));
    e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
    e.cloud.release(Call::Launch);
    let done = e.finish(&run.id);
    assert_eq!((done.status, phase(&done)), (RunStatus::Failed, CloudPhase::Released));
    assert_eq!((e.cloud.calls(Call::Balance), e.cloud.live()), (2, 0));
    assert_eq!(e.instances().len(), 2);
    assert!(e.metrics(&run.id).steps.is_empty());
}

#[test]
fn hybrid_swarm_trains_two_shards_with_one_rental_and_local_checkpoints() {
    let e = Env::new("cloud-hybrid");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let mut cfg = config(&e, 2);
    cfg.device = "hybrid".into();
    cfg.epochs = 2;
    for size in [1, 3] {
        let mut bad = cfg.clone();
        bad.compute.as_mut().unwrap().swarm_size = size;
        for err in [e.store.estimate_run(bad.clone()).unwrap_err(), e.store.create_run(bad).unwrap_err()] {
            assert_eq!(err.body.code, "invalid_config");
            assert!(err.body.message.contains("swarm_size"));
        }
    }
    let estimate = e.store.estimate_run(cfg.clone()).unwrap();
    assert!(estimate.basis.note.contains("One Colab runtime"));
    assert!(estimate.cli.unwrap().contains("--hybrid"));
    let run = e.store.create_run(cfg).unwrap();
    let done = e.finish(&run.id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &run.id));
    assert_eq!(phase(&done), CloudPhase::Released);
    assert_eq!(epochs(&e.metrics(&run.id)), [1, 2]);
    assert!(e.logged(&run.id, "averaged 2 workers"));
    assert_eq!((e.cloud.live(), e.cloud.calls(Call::Launch)), (0, 1));
    assert!(e.store.run_cli(&run.id).unwrap().cli.contains("--hybrid"));
    let file = folo_nn::io::ModelFile::open(e.weights(&run.id).join("last.folo")).unwrap();
    let checkpoint = file.checkpoint().unwrap();
    assert_eq!(checkpoint.epoch, 2);
    assert_eq!(checkpoint.train["swarm_size"], 2);
    assert!(e.weights(&run.id).join("best.folo").is_file());

    // Replay a crash between writing the completed local checkpoint and
    // persisting the controller outcome, then a stale interrupted record.
    use super::harness::{fast, finished, patch_json, plane};
    use serde_json::json;
    e.store.shutdown();
    let dir = e.home.join("runs").join(&run.id);
    patch_json(&dir.join("cloud.json"), |v| v["outcome"] = json!(null));
    patch_json(&dir.join("run.json"), |v| {
        v["run"]["status"] = json!("running");
        v["run"]["finished"] = json!(null);
        v["run"]["cloud"]["phase"] = json!("training");
    });
    let recovered = plane(&e.home, &e.cloud, fast());
    assert_eq!(finished(&recovered, &run.id).status, RunStatus::Completed);
    recovered.shutdown();
    patch_json(&dir.join("run.json"), |v| v["run"]["status"] = json!("stopped"));
    let stale = plane(&e.home, &e.cloud, fast());
    let err = stale.resume_run(&run.id, &Default::default()).unwrap_err();
    assert_eq!(err.body.code, "run_not_resumable");
    assert_eq!(e.cloud.calls(Call::Launch), 1);
}

#[test]
fn hybrid_rejects_changed_images_even_when_split_counts_match() {
    let e = Env::new("hybrid-changed-images");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let ds = folo_data::open(&e.ds.path).unwrap();
    let images = ds.train.entries();
    e.cloud.hold_after(Call::Balance, 1);
    let mut cfg = config(&e, 2);
    cfg.device = "hybrid".into();
    let run = e.store.create_run(cfg).unwrap();
    until("uploaded the original dataset", || (e.cloud.calls(Call::Balance) == 2).then_some(()));
    let changed = std::fs::copy(&images[0].image, &images[1].image);
    e.cloud.release(Call::Balance);
    changed.unwrap();
    let done = e.finish(&run.id);
    assert_eq!(done.status, RunStatus::Failed, "{:?}", log_of(&e.store, &run.id));
    assert!(e.logged(&run.id, "dataset changed"));
    assert_eq!(e.cloud.live(), 0);
    assert!(e.metrics(&run.id).steps.is_empty());
}

#[test]
fn hybrid_shutdown_releases_the_only_rental_instead_of_detaching() {
    let e = Env::new("hybrid-shutdown");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let mut cfg = config(&e, 2);
    cfg.device = "hybrid".into();
    cfg.epochs = 100;
    let run = e.store.create_run(cfg).unwrap();
    e.wait_training(&run.id, 1);
    e.cloud.hold(Call::State);
    std::thread::scope(|scope| {
        scope.spawn(|| e.store.shutdown());
        super::harness::wait_sync(
            "delete without waiting for provider state",
            Duration::from_secs(10),
            || (e.cloud.calls(Call::Terminate) > 0).then_some(()),
        );
        e.cloud.release(Call::State);
    });
    let done = e.finish(&run.id);
    assert_eq!((done.status, phase(&done)), (RunStatus::Stopped, CloudPhase::Released));
    assert_eq!((e.cloud.live(), e.cloud.calls(Call::Launch)), (0, 1));
}

#[test]
fn three_swarm_workers_share_one_epoch_and_one_checkpoint() {
    let e = Env::new("cloud-swarm");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let config = config(&e, 3);
    let options = RunOptions { max_preempt_retries: Some(0), ..Default::default() };
    let estimate = e.store.estimate_run_with_options(config.clone(), options.clone()).unwrap();
    let run = e.store.create_run_with_options(config, options).unwrap();
    let done = e.finish(&run.id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &run.id));
    assert_eq!(phase(&done), CloudPhase::Released);
    assert_eq!(epochs(&e.metrics(&run.id)), [1]);
    assert!(e.logged(&run.id, "averaged 3 workers"));
    let instances = e.instances();
    assert_eq!((e.cloud.live(), instances.len()), (0, 3));
    assert!(instances.iter().all(|i| i.run_id.as_deref() == Some(&run.id)
        && i.deadline == instances[0].deadline
        && !i.status.is_alive()));
    let file = folo_nn::io::ModelFile::open(e.weights(&run.id).join("last.folo")).unwrap();
    let checkpoint = file.checkpoint().unwrap();
    assert_eq!(checkpoint.epoch, 1);
    assert_eq!(checkpoint.train["swarm_size"], 3);
    assert!(e.weights(&run.id).join("best.folo").is_file());
    for cmd in [estimate.cli.unwrap(), e.store.run_cli(&run.id).unwrap().cli] {
        assert!(cmd.contains("--swarm-size 3") && cmd.contains("--max-preempt-retries 0"), "{cmd}");
        assert!(cmd.contains(&format!("--cloud {}", e.conn.id)) && cmd.contains(&e.ds.id), "{cmd}");
    }
}

#[test]
#[ignore = "manual loopback communication benchmark (docs/CLOUD.md)"]
fn swarm_loopback_overhead() {
    let width = std::env::var("FOLO_TEST_CLOUD_WORKERS")
        .map_or(2, |s| s.parse().expect("FOLO_TEST_CLOUD_WORKERS must be a worker count"));
    assert!((2..=folo_server::api::MAX_SWARM_SIZE).contains(&width));
    for size in [1, width] {
        let e = Env::new("cloud-swarm-overhead");
        e.cloud.swarm.store(size > 1, Ordering::SeqCst);
        let ds = e
            .store
            .create_synthetic(SyntheticDataset {
                name: "overhead".into(),
                images: 80,
                classes: vec!["circle".into(), "square".into()],
                imgsz: 64,
                seed: 5,
            })
            .unwrap();
        let mut cfg = cloud_run(&ds, &e.conn.id, 2);
        let amp = std::env::var("FOLO_TEST_CLOUD_AMP").as_deref() == Ok("1");
        cfg.amp = amp;
        cfg.batch = 8;
        cfg.compute.as_mut().unwrap().swarm_size = size;
        let start = std::time::Instant::now();
        let run = e.store.create_run(cfg).unwrap();
        let done = e.finish(&run.id);
        assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &run.id));
        let elapsed = start.elapsed();
        let metrics = e.metrics(&run.id);
        assert_eq!(epochs(&metrics), [1, 2]);
        assert_eq!(e.instances().len(), size as usize);
        let file = folo_nn::io::ModelFile::open(e.weights(&run.id).join("last.folo")).unwrap();
        let state = file.checkpoint().unwrap();
        assert_eq!(state.epoch, 2);
        assert_eq!(state.train["swarm_size"].as_u64().unwrap_or(1), u64::from(size));
        if amp {
            let state = &file.metadata().extra[folo_vision::train::AMP_KEY];
            let scaler = folo_nn::GradScaler::from_json(state).unwrap();
            eprintln!("AMP loss scale {}, {} skipped steps", scaler.scale(), scaler.skipped_steps());
        }
        eprintln!(
            "{size} worker(s) on {}, wall {elapsed:.2?}, epochs {:.2?} s",
            done.device,
            metrics.epochs.iter().map(|e| e.duration_s).collect::<Vec<_>>()
        );
        for line in log_of(&e.store, &run.id) {
            if line.message.contains("MiB per peer") {
                eprintln!("{}", line.message);
            }
        }
        assert_eq!(e.cloud.live(), 0);
    }
}

fn held_pair(e: &Env) -> String {
    e.cloud.swarm.store(true, Ordering::SeqCst);
    e.cloud.hold_epochs(true);
    let mut c = config(e, 2);
    c.epochs = 2;
    let run = e.store.create_run(c).unwrap();
    until("first averaged checkpoint", || {
        let r = e.run(&run.id);
        assert!(r.status.is_active(), "{:?}", log_of(&e.store, &run.id));
        r.cloud?.synced
    });
    run.id
}

#[test]
#[ignore = "manual multi-runtime balance and checkpoint acceptance (docs/CLOUD.md)"]
fn swarm_retries_a_balance_blip_and_drains_checkpoints_if_balance_runs_out() {
    for transient in [true, false] {
        let e =
            Env::tuning("cloud-swarm-running-balance", |t| t.swarm_check_every = Duration::from_millis(50));
        let id = held_pair(&e);
        if transient {
            e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Unavailable), 1);
            until("balance retry", || e.logged(&id, "temporarily unavailable").then_some(()));
            let probes = e.cloud.calls(Call::Balance);
            until("balance verified again", || (e.cloud.calls(Call::Balance) > probes).then_some(()));
            e.cloud.hold_epochs(false);
        } else {
            e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
        }
        let done = e.finish(&id);
        let expected = if transient { RunStatus::Completed } else { RunStatus::Failed };
        assert_eq!(done.status, expected, "{:?}", log_of(&e.store, &id));
        assert_eq!(e.cloud.live(), 0);
        assert!(e.weights(&id).join("best.folo").is_file() && e.weights(&id).join("last.folo").is_file());
    }
}

#[test]
fn a_swarm_that_loses_its_best_weights_and_last_metrics_shows_the_epoch_of_its_last_weights() {
    let e = Env::new("cloud-swarm-lost-best");
    let id = held_pair(&e);
    damage_best(&e);
    e.cloud.gates.metrics_down.store(true, Ordering::SeqCst);
    e.cloud.hold_epochs(false);
    let (run, model) = assert_last_is_the_model(&e, &id, "the copy arrived damaged");
    assert!(e.logged(&id, "final metrics or logs were unavailable"));
    assert_eq!((run.epoch, epochs(&e.metrics(&id))), (2, vec![1]));
    assert!(model.metrics.is_none(), "these are the metrics of epoch 1: {:?}", model.metrics);
}

#[test]
#[ignore = "manual multi-runtime balance and checkpoint acceptance (docs/CLOUD.md)"]
fn swarm_stops_during_a_stalled_mirror_and_recovers_best_when_last_cannot_publish() {
    let e = Env::tuning("cloud-swarm-stalled-mirror", |t| t.swarm_check_every = Duration::from_millis(50));
    let id = held_pair(&e);
    let gates = &e.cloud.gates;
    gates.metrics.store(true, Ordering::SeqCst);
    until("metrics request held", || (gates.metrics_held.load(Ordering::SeqCst) > 0).then_some(()));
    let weights = e.weights(&id);
    assert!(!weights.join("best.folo").exists());
    std::fs::create_dir(weights.join(".last.folo.final.download")).unwrap();
    e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
    until("independent stop request", || (gates.stop_requests.load(Ordering::SeqCst) > 0).then_some(()));
    // Even the terminal status poll will now fail to fetch telemetry.
    gates.metrics_down.store(true, Ordering::SeqCst);
    gates.metrics.store(false, Ordering::SeqCst);
    let done = e.finish(&id);
    assert!(e.logged(&id, "final metrics or logs were unavailable"));
    assert_eq!((done.status, done.error_code.as_deref()), (RunStatus::Failed, Some("cloud_refused")));
    let error = done.error.unwrap();
    assert!(error.contains("Balance") && error.contains("last.folo"), "{error}");
    for file in ["last.folo", "best.folo"] {
        folo_nn::io::ModelFile::open(weights.join(file)).unwrap();
    }
    assert_eq!(e.cloud.live(), 0);
}

#[test]
#[ignore = "manual multi-runtime balance and checkpoint acceptance (docs/CLOUD.md)"]
fn swarm_releases_followers_during_bounded_final_downloads() {
    let e = Env::tuning("cloud-swarm-slow-weights", |t| {
        t.swarm_checkpoint_timeout = Duration::from_millis(750);
    });
    let id = held_pair(&e);
    let gates = &e.cloud.gates;
    gates.weights.store(true, Ordering::SeqCst);
    e.store.stop_run(&id).unwrap();
    super::harness::wait_sync("leader collecting alone", Duration::from_secs(15), || {
        (gates.weights_held.load(Ordering::SeqCst) > 0 && e.cloud.live() == 1).then_some(())
    });
    super::harness::wait_sync("both downloads expired", Duration::from_secs(15), || {
        (e.cloud.live() == 0).then_some(())
    });
    gates.weights.store(false, Ordering::SeqCst);
    let done = e.finish(&id);
    assert_eq!(done.error_code.as_deref(), Some("cloud_sync_failed"));
    let error = done.error.unwrap();
    assert!(
        error.contains("last.folo") && error.contains("best.folo") && error.contains("timed out"),
        "{error}"
    );
    assert!(e.weights(&id).join("last.folo").is_file());
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_manual_stop_does_not_wait_for_a_pending_balance_probe() {
    let e = Env::tuning("cloud-swarm-pending-probe", |t| t.swarm_check_every = Duration::from_millis(50));
    let id = held_pair(&e);
    e.cloud.hold(Call::Balance);
    let before = e.cloud.calls(Call::Balance);
    until("pending balance probe", || (e.cloud.calls(Call::Balance) > before).then_some(()));
    e.store.stop_run(&id).unwrap();
    let done = e.finish(&id);
    assert_eq!((done.status, e.cloud.live()), (RunStatus::Stopped, 0));
    e.cloud.release(Call::Balance);
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_continuation_never_advertises_a_fresh_paid_command_even_after_restart() {
    let e = Env::new("cloud-swarm-continue-cli");
    let id = held_pair(&e);
    e.store.stop_run(&id).unwrap();
    let stopped = e.finish(&id);
    let checkpoint = format!("m_{}-last", id.trim_start_matches("run_"));
    e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
    let continued = e.store.continue_run(&checkpoint, stopped.config).unwrap();
    assert_eq!(e.finish(&continued.id).status, RunStatus::Failed);
    assert_eq!(e.store.run_cli(&continued.id).unwrap_err().body.code, "invalid_config");
    e.store.shutdown();
    drop(e.store);
    let reopened = super::harness::plane(&e.home, &e.cloud, super::harness::fast());
    let error = reopened.run_cli(&continued.id).unwrap_err();
    assert_eq!(error.body.code, "invalid_config");
    assert!(error.body.message.contains("checkpoint"));
    assert_eq!((e.cloud.calls(Call::Launch), e.cloud.live()), (2, 0));
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_recovers_when_the_leader_also_disappears_while_draining() {
    let e = Env::tuning("cloud-swarm-group-loss", |t| t.swarm_check_every = Duration::from_millis(50));
    let id = held_pair(&e);
    let leader = e.run(&id).cloud.unwrap().instance_id.unwrap();
    let rank = e.instances().into_iter().find(|i| i.id == leader).unwrap();
    let n = rank.provider_ref.unwrap().strip_prefix("pod-").unwrap().parse::<usize>().unwrap() - 1;
    e.cloud.gates.weights.store(true, Ordering::SeqCst);
    e.cloud.kill(1 - n);
    until("collection after losing follower", || {
        (e.cloud.gates.weights_held.load(Ordering::SeqCst) > 0).then_some(())
    });
    e.cloud.kill(n);
    e.cloud.gates.weights.store(false, Ordering::SeqCst);
    e.cloud.hold_epochs(false);
    let done = e.finish(&id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &id));
    assert_eq!((epochs(&e.metrics(&id)), e.cloud.live(), e.instances().len()), (vec![1, 2], 0, 4));
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_startup_cleanup_during_preemption_does_not_cancel_checkpoint_recovery() {
    let e = Env::new("cloud-swarm-preempt-on-resume");
    let id = held_pair(&e);
    e.store.stop_run(&id).unwrap();
    assert_eq!(e.finish(&id).status, RunStatus::Stopped);
    e.cloud.hold_epochs(false);
    // On resume hold one allocation and lose the other GPU during its upload.
    // The launch supervisor must release both even if the leader is the held rank.
    e.cloud.hold_after(Call::Launch, 3);
    e.cloud.gates.uploads.store(true, Ordering::SeqCst);
    e.store.resume_run(&id, &Default::default()).unwrap();
    until("one allocation and one upload pending", || {
        (e.cloud.calls(Call::Launch) == 4 && e.cloud.gates.uploads_held.load(Ordering::SeqCst) > 0)
            .then_some(())
    });
    e.cloud.kill(2);
    e.cloud.gates.uploads.store(false, Ordering::SeqCst);
    super::harness::wait_sync("launch watcher released the lost rank", Duration::from_secs(15), || {
        (e.cloud.calls_with(Call::Terminate, "pod-3") > 0).then_some(())
    });
    e.cloud.release(Call::Launch);
    let done = e.finish(&id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &id));
    assert!(e.logged(&id, "auto-resuming from synced checkpoint"));
    assert_eq!((epochs(&e.metrics(&id)), e.cloud.live(), e.instances().len()), (vec![1, 2], 0, 6));
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_detects_disappearance_even_while_the_leader_is_between_epochs() {
    let e = Env::tuning("cloud-swarm-liveness", |t| {
        t.swarm_check_every = Duration::from_millis(50);
        t.max_preemption_retries = 0;
    });
    let id = held_pair(&e);
    let lead = e.run(&id).cloud.unwrap().instance_id.unwrap();
    let follower = e.instances().into_iter().find(|i| i.id != lead).unwrap();
    let n = follower.provider_ref.unwrap().strip_prefix("pod-").unwrap().parse::<usize>().unwrap();
    e.cloud.kill(n - 1);
    e.assert_lost(&id, 2, "a Colab swarm worker disappeared");
    assert!(e.weights(&id).join("best.folo").is_file());
    assert_eq!(e.cloud.live(), 0);
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_stop_and_resume_preserves_width_and_releases_both_attempts() {
    let e = Env::new("cloud-swarm-resume");
    let id = held_pair(&e);
    let instances = e.instances();
    e.cloud.hold(Call::Terminate);
    e.store.stop_run(&id).unwrap();
    until("both deletions started before either returned", || {
        instances
            .iter()
            .all(|i| e.cloud.calls_with(Call::Terminate, i.provider_ref.as_ref().unwrap()) > 0)
            .then_some(())
    });
    e.cloud.release(Call::Terminate);
    let stopped = e.finish(&id);
    assert_eq!((stopped.status, stopped.epoch, e.cloud.live()), (RunStatus::Stopped, 1, 0));
    let err = e.store.resume_run(&id, serde_json::json!({"compute":null}).as_object().unwrap()).unwrap_err();
    assert!(err.body.message.contains("swarm_size"));
    e.cloud.hold_epochs(false);
    e.store.resume_run(&id, &Default::default()).unwrap();
    let done = e.finish(&id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &id));
    assert_eq!((epochs(&e.metrics(&id)), e.cloud.live(), e.instances().len()), (vec![1, 2], 0, 4));
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_replaces_a_lost_follower_from_the_last_averaged_checkpoint() {
    let e = Env::new("cloud-swarm-preemption");
    let id = held_pair(&e);
    let lead = e.run(&id).cloud.unwrap().instance_id.unwrap();
    let follower = e.instances().into_iter().find(|i| i.id != lead).unwrap();
    let n = follower.provider_ref.unwrap().strip_prefix("pod-").unwrap().parse::<usize>().unwrap();
    e.cloud.kill(n - 1);
    e.cloud.fail(Call::State, Fault::Hidden, 1); // first probe still reports the old Running state
    e.cloud.hold_epochs(false);
    let done = e.finish(&id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &id));
    assert!(e.logged(&id, "a Colab swarm worker disappeared"));
    assert_eq!((epochs(&e.metrics(&id)), e.cloud.live(), e.instances().len()), (vec![1, 2], 0, 4));
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_reconnects_to_the_existing_workers_after_controller_restart() {
    let e = Env::new("cloud-swarm-reconnect");
    let id = held_pair(&e);
    e.store.shutdown();
    drop(e.store);
    super::harness::wait_lock(&e.home, &id);
    assert_eq!(e.cloud.live(), 2);
    let store = super::harness::plane(&e.home, &e.cloud, super::harness::fast());
    e.cloud.hold_epochs(false);
    let done = super::harness::finished(&store, &id);
    assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&store, &id));
    assert_eq!((e.cloud.live(), e.cloud.calls(Call::Launch)), (0, 2));
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn manually_terminating_a_follower_never_rents_another_group() {
    let e = Env::new("cloud-swarm-terminate");
    let id = held_pair(&e);
    let lead = e.run(&id).cloud.unwrap().instance_id.unwrap();
    let follower = e.instances().into_iter().find(|i| i.id != lead).unwrap();
    e.store.terminate_instance(&follower.id).unwrap();
    e.assert_lost(&id, 2, "terminated by hand");
    assert_eq!(e.cloud.live(), 0);
}
