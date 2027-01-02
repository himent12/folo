//! Colab local SGD with the real trainer, worker HTTP API and controller over loopback.

use std::sync::atomic::Ordering;
use std::time::Duration;

use folo_cloud::ErrorKind;
use folo_server::Store;
use folo_server::api::{CloudPhase, RunStatus, SyntheticDataset, TrainConfig};
use folo_server::store::RunOptions;
use serde_json::json;

use super::damaged::{assert_last_is_the_model, damage_best};
use super::harness::{
    Call, Env, Fault, cloud_run, epochs, fast, finished, log_of, patch_json, phase, plane, until, wait_sync,
};

fn config(e: &Env, size: u32) -> TrainConfig {
    let mut c = cloud_run(&e.ds, &e.conn.id, 1);
    c.compute.as_mut().unwrap().swarm_size = size;
    c
}

fn follower_of(e: &Env, id: &str) -> (String, usize) {
    let lead = e.run(id).cloud.unwrap().instance_id.unwrap();
    let f = e.instances().into_iter().find(|i| i.id != lead).unwrap();
    let idx = f.provider_ref.unwrap().strip_prefix("pod-").unwrap().parse::<usize>().unwrap() - 1;
    (f.id, idx)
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
fn swarm_preflight_partial_launch_stop_shutdown_and_balance_guards() {
    // 1. Preflight checks width, provider support, dataset size, and paid balance.
    let e = Env::new("cloud-swarm-preflight");
    for size in [0, 2, 9] {
        assert!(e.store.create_run(config(&e, size)).unwrap_err().body.message.contains("swarm_size"));
    }
    e.cloud.swarm.store(true, Ordering::SeqCst);
    assert!(e.store.create_run(config(&e, 5)).unwrap_err().body.message.contains("training images"));
    e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
    let r = e.store.create_run(config(&e, 2)).unwrap();
    assert_eq!((e.finish(&r.id).status, e.cloud.calls(Call::Launch)), (RunStatus::Failed, 0));

    // 2. Partial quota exhaustion & protocol mismatch release every runtime.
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
        assert_eq!((done.status, phase(&done), e.cloud.live()), (RunStatus::Failed, CloudPhase::Released, 0));
        assert!(e.logged(&run.id, if quota { "runtime quota" } else { "swarm protocol" }));
    }

    // 3. Stop releases ready GPU while another launch is in-flight; exhausted post-launch balance releases group.
    let e = Env::new("cloud-swarm-stop-balance");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    e.cloud.hold_after(Call::Launch, 1);
    let r_stop = e.store.create_run(config(&e, 2)).unwrap();
    until("first ready", || {
        (e.cloud.calls(Call::Launch) == 2 && e.instances().iter().any(|i| i.provider_ref.is_some()))
            .then_some(())
    });
    e.store.stop_run(&r_stop.id).unwrap();
    until("known terminated", || (e.cloud.calls(Call::Terminate) >= 1 && e.cloud.live() == 0).then_some(()));
    e.cloud.release(Call::Launch);
    assert_eq!((e.finish(&r_stop.id).status, e.cloud.live()), (RunStatus::Stopped, 0));

    e.cloud.hold(Call::Launch);
    let r_bal = e.store.create_run(config(&e, 2)).unwrap();
    until("both launching", || (e.cloud.calls(Call::Launch) == 4).then_some(()));
    e.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
    e.cloud.release(Call::Launch);
    assert_eq!((e.finish(&r_bal.id).status, e.cloud.live()), (RunStatus::Failed, 0));

    // 4. Shutdown releases group while second balance check is held.
    let es = Env::new("cloud-swarm-shutdown");
    es.cloud.swarm.store(true, Ordering::SeqCst);
    es.cloud.hold_after(Call::Balance, 1);
    let rs = es.store.create_run(config(&es, 2)).unwrap();
    until("second balance", || (es.cloud.calls(Call::Balance) == 2).then_some(()));
    std::thread::scope(|scope| {
        scope.spawn(|| es.store.shutdown());
        wait_sync("released", Duration::from_secs(15), || (es.cloud.live() == 0).then_some(()));
        es.cloud.release(Call::Balance);
    });
    assert_eq!(
        (es.finish(&rs.id).status, phase(&es.run(&rs.id))),
        (RunStatus::Stopped, CloudPhase::Released)
    );
}

#[test]
fn hybrid_swarm_lifecycle_changed_images_and_shutdown() {
    // 1. Hybrid trains 2 shards with 1 rental, local checkpoint, crash-recovery, and stale resume guard.
    let e = Env::new("cloud-hybrid");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let mut cfg = config(&e, 2);
    cfg.device = "hybrid".into();
    cfg.epochs = 2;
    for size in [1, 3] {
        let mut bad = cfg.clone();
        bad.compute.as_mut().unwrap().swarm_size = size;
        assert_eq!(e.store.create_run(bad).unwrap_err().body.code, "invalid_config");
    }
    assert!(e.store.estimate_run(cfg.clone()).unwrap().cli.unwrap().contains("--hybrid"));
    let run = e.store.create_run(cfg).unwrap();
    let done = e.finish(&run.id);
    assert_eq!(
        (done.status, phase(&done), e.cloud.live(), e.cloud.calls(Call::Launch)),
        (RunStatus::Completed, CloudPhase::Released, 0, 1)
    );
    assert!(
        e.logged(&run.id, "averaged 2 workers") && e.store.run_cli(&run.id).unwrap().cli.contains("--hybrid")
    );
    let last_f = folo_nn::io::ModelFile::open(e.weights(&run.id).join("last.folo")).unwrap();
    let ckpt = last_f.checkpoint().unwrap();
    assert_eq!((ckpt.epoch, &ckpt.train["swarm_size"]), (2, &json!(2)));

    e.store.shutdown();
    let dir = e.home.join("runs").join(&run.id);
    patch_json(&dir.join("cloud.json"), |v| v["outcome"] = json!(null));
    patch_json(&dir.join("run.json"), |v| {
        v["run"]["status"] = json!("running");
        v["run"]["finished"] = json!(null);
        v["run"]["cloud"]["phase"] = json!("training");
    });
    let rec = plane(&e.home, &e.cloud, fast());
    assert_eq!(finished(&rec, &run.id).status, RunStatus::Completed);
    rec.shutdown();
    patch_json(&dir.join("run.json"), |v| v["run"]["status"] = json!("stopped"));
    assert_eq!(
        plane(&e.home, &e.cloud, fast()).resume_run(&run.id, &Default::default()).unwrap_err().body.code,
        "run_not_resumable"
    );

    // 2. Hybrid rejects changed dataset images and releases on shutdown without detaching.
    let e2 = Env::new("hybrid-changed-shutdown");
    e2.cloud.swarm.store(true, Ordering::SeqCst);
    let images = folo_data::open(&e2.ds.path).unwrap().train.entries().to_vec();
    e2.cloud.hold_after(Call::Balance, 1);
    let mut cfg2 = config(&e2, 2);
    cfg2.device = "hybrid".into();
    let r2 = e2.store.create_run(cfg2.clone()).unwrap();
    until("uploaded", || (e2.cloud.calls(Call::Balance) == 2).then_some(()));
    std::fs::copy(&images[0].image, &images[1].image).unwrap();
    e2.cloud.release(Call::Balance);
    assert!(e2.finish(&r2.id).status == RunStatus::Failed && e2.logged(&r2.id, "dataset changed"));

    cfg2.epochs = 100;
    let r3 = e2.store.create_run(cfg2).unwrap();
    e2.wait_training(&r3.id, 2);
    e2.cloud.hold(Call::State);
    std::thread::scope(|scope| {
        scope.spawn(|| e2.store.shutdown());
        wait_sync("terminated", Duration::from_secs(10), || {
            (e2.cloud.calls(Call::Terminate) > 0).then_some(())
        });
        e2.cloud.release(Call::State);
    });
    assert_eq!((e2.finish(&r3.id).status, e2.cloud.live()), (RunStatus::Stopped, 0));
}

#[test]
fn three_swarm_workers_and_lost_best_weights_fallback() {
    let e = Env::new("cloud-swarm");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let cfg = config(&e, 3);
    let options = RunOptions { max_preempt_retries: Some(0), ..Default::default() };
    let est = e.store.estimate_run_with_options(cfg.clone(), options.clone()).unwrap();
    let run = e.store.create_run_with_options(cfg, options).unwrap();
    let done = e.finish(&run.id);
    assert_eq!(
        (done.status, phase(&done), e.cloud.live(), e.instances().len()),
        (RunStatus::Completed, CloudPhase::Released, 0, 3)
    );
    assert!(e.logged(&run.id, "averaged 3 workers") && e.weights(&run.id).join("best.folo").is_file());
    for cmd in [est.cli.unwrap(), e.store.run_cli(&run.id).unwrap().cli] {
        assert!(cmd.contains("--swarm-size 3") && cmd.contains("--max-preempt-retries 0"));
    }

    // Swarm losing best.folo + final metrics still publishes last.folo without stale metrics.
    let e2 = Env::new("cloud-swarm-lost-best");
    let id = held_pair(&e2);
    damage_best(&e2);
    e2.cloud.gates.metrics_down.store(true, Ordering::SeqCst);
    e2.cloud.hold_epochs(false);
    let (run, model) = assert_last_is_the_model(&e2, &id, "the copy arrived damaged");
    assert_eq!((run.epoch, epochs(&e2.metrics(&id)), model.metrics.is_none()), (2, vec![1], true));
}

#[test]
#[ignore = "manual loopback communication benchmark (docs/CLOUD.md)"]
fn swarm_loopback_overhead() {
    let width = std::env::var("FOLO_TEST_CLOUD_WORKERS")
        .map_or(2, |s| s.parse().expect("FOLO_TEST_CLOUD_WORKERS must be a worker count"));
    assert!((2..=folo_server::api::MAX_SWARM_SIZE).contains(&width));
    let amp = std::env::var("FOLO_TEST_CLOUD_AMP").as_deref() == Ok("1");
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
        (cfg.amp, cfg.batch, cfg.compute.as_mut().unwrap().swarm_size) = (amp, 8, size);
        let start = std::time::Instant::now();
        let run = e.store.create_run(cfg).unwrap();
        let done = e.finish(&run.id);
        let elapsed = start.elapsed();
        assert_eq!(
            (done.status, e.cloud.live()),
            (RunStatus::Completed, 0),
            "{:?}",
            log_of(&e.store, &run.id)
        );
        let metrics = e.metrics(&run.id);
        assert_eq!((epochs(&metrics), e.instances().len()), (vec![1, 2], size as usize));
        let file = folo_nn::io::ModelFile::open(e.weights(&run.id).join("last.folo")).unwrap();
        let state = file.checkpoint().unwrap();
        assert_eq!((state.epoch, state.train["swarm_size"].as_u64().unwrap_or(1)), (2, u64::from(size)));
        if amp {
            let scaler =
                folo_nn::GradScaler::from_json(&file.metadata().extra[folo_vision::train::AMP_KEY]).unwrap();
            eprintln!("AMP loss scale {}, {} skipped steps", scaler.scale(), scaler.skipped_steps());
        }
        let ep_s: Vec<_> = metrics.epochs.iter().map(|m| m.duration_s).collect();
        eprintln!("{size} worker(s) on {}, wall {elapsed:.2?}, epochs {ep_s:.2?} s", done.device);
        for line in log_of(&e.store, &run.id) {
            if line.message.contains("MiB per peer") {
                eprintln!("{}", line.message);
            }
        }
    }
}

#[test]
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_multi_runtime_preemption_reconnect_and_balance_acceptance() {
    // 1. Preempted follower auto-recovers from last averaged checkpoint.
    let e = Env::new("cloud-swarm-preemption");
    let id = held_pair(&e);
    e.cloud.kill(follower_of(&e, &id).1);
    e.cloud.fail(Call::State, Fault::Hidden, 1);
    e.cloud.hold_epochs(false);
    assert_eq!(
        (e.finish(&id).status, epochs(&e.metrics(&id)), e.cloud.live(), e.instances().len()),
        (RunStatus::Completed, vec![1, 2], 0, 4)
    );

    // 2. Controller restart reconnects to existing workers.
    let e2 = Env::new("cloud-swarm-reconnect");
    let id2 = held_pair(&e2);
    e2.store.shutdown();
    drop(e2.store);
    super::harness::wait_lock(&e2.home, &id2);
    let store = plane(&e2.home, &e2.cloud, fast());
    e2.cloud.hold_epochs(false);
    assert_eq!((finished(&store, &id2).status, e2.cloud.live()), (RunStatus::Completed, 0));

    // 3. Manual termination of a follower never rents another group.
    let e3 = Env::new("cloud-swarm-terminate");
    let id3 = held_pair(&e3);
    e3.store.terminate_instance(&follower_of(&e3, &id3).0).unwrap();
    e3.assert_lost(&id3, 2, "terminated by hand");

    // 4. Checkpoint collection during balance exhaustion recovers best.folo and last.folo cleanly.
    let e4 = Env::tuning("cloud-swarm-balance-exhaust", |t| t.swarm_check_every = Duration::from_millis(50));
    let id4 = held_pair(&e4);
    e4.cloud.fail(Call::Balance, Fault::Fail(ErrorKind::Refused), 1);
    let done4 = e4.finish(&id4);
    assert_eq!(
        (done4.status, done4.error_code.as_deref(), e4.cloud.live()),
        (RunStatus::Failed, Some("cloud_refused"), 0)
    );
    for file in ["last.folo", "best.folo"] {
        folo_nn::io::ModelFile::open(e4.weights(&id4).join(file)).unwrap();
    }

    // 5. Stop and resume preserves swarm width and releases both attempts.
    let e5 = Env::new("cloud-swarm-resume");
    let id5 = held_pair(&e5);
    e5.store.stop_run(&id5).unwrap();
    let stopped = e5.finish(&id5);
    assert_eq!((stopped.status, stopped.epoch, e5.cloud.live()), (RunStatus::Stopped, 1, 0));
    let err = e5.store.resume_run(&id5, json!({"compute": null}).as_object().unwrap()).unwrap_err();
    assert!(err.body.message.contains("swarm_size"));
    e5.cloud.hold_epochs(false);
    e5.store.resume_run(&id5, &Default::default()).unwrap();
    assert_eq!(
        (e5.finish(&id5).status, epochs(&e5.metrics(&id5)), e5.cloud.live(), e5.instances().len()),
        (RunStatus::Completed, vec![1, 2], 0, 4)
    );
}
