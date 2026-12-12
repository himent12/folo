//! Colab local SGD with the real trainer, worker HTTP API and controller over loopback.

use std::sync::atomic::Ordering;

use folo_cloud::ErrorKind;
use folo_server::Store;
use folo_server::api::{CloudPhase, RunStatus, SyntheticDataset, TrainConfig};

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
fn three_swarm_workers_share_one_epoch_and_one_checkpoint() {
    let e = Env::new("cloud-swarm");
    e.cloud.swarm.store(true, Ordering::SeqCst);
    let run = e.store.create_run(config(&e, 3)).unwrap();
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
}

#[test]
#[ignore = "manual loopback communication benchmark (docs/CLOUD.md)"]
fn swarm_loopback_overhead() {
    for size in [1, 2] {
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
        cfg.batch = 8;
        cfg.compute.as_mut().unwrap().swarm_size = size;
        let start = std::time::Instant::now();
        let run = e.store.create_run(cfg).unwrap();
        let done = e.finish(&run.id);
        assert_eq!(done.status, RunStatus::Completed, "{:?}", log_of(&e.store, &run.id));
        let elapsed = start.elapsed();
        let metrics = e.metrics(&run.id);
        assert_eq!(epochs(&metrics), [1, 2]);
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
#[ignore = "manual multi-runtime lifecycle acceptance (docs/CLOUD.md)"]
fn swarm_stop_and_resume_preserves_width_and_releases_both_attempts() {
    let e = Env::new("cloud-swarm-resume");
    let id = held_pair(&e);
    e.store.stop_run(&id).unwrap();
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
