//! Exercise real model, EMA, schedule and optimizer state against a known peer update.
//! The HTTP transport and several simultaneous trainers are covered in folo-server.

use super::*;
use crate::train::swarm::{Block, Boundary, Exchange, Swarm};
use folo_nn::EmaState;

/// The leader ends training after the first epoch, because of the time if `time_limit`.
struct KnownPeer {
    time_limit: bool,
}

fn mean(x: f32) -> f32 {
    (0.6 * f64::from(x) + 0.4 * 0.125) as f32
}

impl Exchange for KnownPeer {
    fn average(&self, b: Block, values: &mut [f32], _: &AtomicBool) -> crate::Result<()> {
        assert_eq!((b.epoch, b.batch, b.images), (1, 0, 5));
        assert_eq!(b.weight(0, 2), 0.6);
        for x in values {
            *x = mean(*x);
        }
        Ok(())
    }

    fn peer_scalers(&self, _: u32, _: &AtomicBool) -> crate::Result<Vec<folo_nn::GradScaler>> {
        Ok(vec![folo_nn::GradScaler::new()])
    }

    fn finish(&self, b: &mut Boundary, _: &AtomicBool) -> crate::Result<()> {
        (b.early_stop, b.time_limit) = (true, self.time_limit);
        b.step = 2;
        Ok(())
    }
}

fn options(rank: usize) -> TrainOptions {
    let peer = Arc::new(KnownPeer { time_limit: false });
    TrainOptions { swarm: Some(Swarm::new(rank, 2, peer).unwrap()), ..TrainOptions::default() }
}

fn data() -> TrainData {
    synthetic_data(6, &["circle", "square"], 23, 0.2)
}

fn samples(t: &Trainer) -> Vec<(String, Vec<f32>)> {
    let mut tensors = vec![];
    for group in [
        t.model
            .named_tensors()
            .into_iter()
            .filter(|nt| nt.tensor.dtype().is_float())
            .map(|nt| (nt.name, nt.tensor))
            .collect(),
        t.ema.as_ref().unwrap().ema_tensors(),
        t.opt.state_tensors().unwrap(),
    ] {
        assert!(!group.is_empty());
        tensors.extend(group.into_iter().take(2));
    }
    super::super::checkpoint::download_all(&mut tensors).unwrap();
    tensors.into_iter().map(|(name, v)| (name, v.to_vec().unwrap())).collect()
}

fn check_reduction(device: &str) {
    let cfg = TrainConfig { device: device.into(), ..small_cfg(OptimizerChoice::Adamw) };
    let mut lead = Trainer::new(cfg, data(), options(0)).unwrap();
    assert_eq!((lead.nb, lead.sched.contract().steps_per_epoch), (2, 2));
    let mut loss = lead.train_epoch(0, &mut Clock::default()).unwrap().unwrap();
    let before = samples(&lead);
    let cls = loss.cls;
    lead.average_swarm(0, 0, Some(&mut loss)).unwrap();
    assert_eq!(loss.cls, mean(cls));
    let after = samples(&lead);
    for ((name, input), (_, result)) in before.iter().zip(&after) {
        assert!(result.iter().copied().eq(input.iter().copied().map(mean)), "{name}");
    }
    lead.epoch = 1;
    lead.at_boundary = true;
    let dir = folo_test_support::TestDir::new("swarm-mean");
    let path = dir.join("mean.folo");
    lead.save_checkpoint(&path).unwrap();
    drop(lead);
    assert!(matches!(Trainer::resume(&path, data(), TrainOptions::default(), ResumeOverrides::default()),
        Err(Error::Config(m)) if m.contains("needs 2 worker")));
    let resumed = Trainer::resume(&path, data(), options(1), ResumeOverrides::default()).unwrap();
    assert_eq!((resumed.nb, resumed.sched.step(), resumed.epoch), (1, 2, 1));
    assert!(samples(&resumed) == after, "resume lost reduced state");
}

#[test]
fn swarm_refuses_auto_batch_before_device_selection_and_probing() {
    let cfg =
        TrainConfig { auto_batch: true, device: "invalid-device".into(), ..small_cfg(OptimizerChoice::Sgd) };
    assert!(
        matches!(Trainer::new(cfg, data(), options(0)), Err(Error::Config(s)) if s.contains("fixed batch"))
    );
}

#[test]
fn swarm_checkpoint_carries_the_weighted_model_ema_and_optimizer() {
    check_reduction("cpu");
}

#[test]
fn swarm_gpu_averages_and_restores_the_same_values_as_the_host_reference() {
    if gpu_device_or_skip().is_some() {
        check_reduction("gpu:0");
    }
}

#[test]
fn swarm_short_shard_takes_the_leader_clock_and_early_stop() {
    let mut t = Trainer::new(small_cfg(OptimizerChoice::Sgd), data(), options(1)).unwrap();
    let result = t.run().unwrap();
    assert!(result.early_stopped && result.epochs.is_empty());
    assert_eq!(
        (t.epoch, t.sched.step(), t.opt.contract().step, t.ema.as_ref().unwrap().updates()),
        (1, 2, 2, 2)
    );
    assert!(!t.at_boundary);
}

#[test]
fn a_follower_reports_the_time_limit_of_the_leader() {
    let peer = Arc::new(KnownPeer { time_limit: true });
    let opts = TrainOptions { swarm: Some(Swarm::new(1, 2, peer).unwrap()), ..TrainOptions::default() };
    let s = Trainer::new(small_cfg(OptimizerChoice::Sgd), data(), opts).unwrap().run().unwrap();
    assert_eq!((s.status, s.time_limit, s.early_stopped), (RunStatus::Stopped, true, false));
    // Workers from before the field neither send it nor mind it.
    let old = r#"{"epoch":1,"early_stop":true,"step":2,"param_steps":{},"scaler":null,"nonfinite_streak":0}"#;
    let b: Boundary = serde_json::from_str(old).unwrap();
    assert!(!b.time_limit && serde_json::to_string(&b).unwrap() == old);
}

fn assert_ranks_agree(swarm: &LocalSwarmTrainer) {
    let ranks = swarm.trainers();
    assert!(ranks.len() >= 2);
    let ref_model = snap_bytes(ranks[0].detector(), "");
    let ref_ema = snap_bytes(ranks[0].ema_detector().unwrap(), "");
    let ref_step = ranks[0].schedule().step();
    for (r, tr) in ranks.iter().enumerate().skip(1) {
        assert_eq!(tr.epochs_completed(), ranks[0].epochs_completed(), "rank {r} epoch mismatch");
        assert_eq!(tr.schedule().step(), ref_step, "rank {r} schedule step mismatch");
        assert_eq!(tr.opt.contract().step, ranks[0].opt.contract().step, "rank {r} optim step mismatch");
        assert_eq!(snap_bytes(tr.detector(), ""), ref_model, "rank {r} live weights diverge from rank 0");
        assert_eq!(
            snap_bytes(tr.ema_detector().unwrap(), ""),
            ref_ema,
            "rank {r} EMA weights diverge from rank 0"
        );
    }
}

#[test]
fn local_swarm_trains_folo_v1_and_v2_two_ranks_with_exact_weight_agreement() {
    let data = synthetic_data(8, &["circle", "square"], 41, 0.25);
    for (tag, arch, opt) in [
        ("local-swarm-v1-2r", "folo-n", OptimizerChoice::Adamw),
        ("local-swarm-v2-2r", "folo2-n", OptimizerChoice::Musgd),
    ] {
        let dir = folo_test_support::TestDir::new(tag);
        let events = Arc::new(std::sync::Mutex::new(Vec::<folo_api::RunEvent>::new()));
        let sink = Arc::clone(&events);
        let cfg = TrainConfig { arch: arch.into(), epochs: 2, ..small_cfg(opt) };
        let opts = TrainOptions {
            run_dir: Some(dir.to_path_buf()),
            events: Some(Box::new(move |ev: &folo_api::RunEvent| sink.lock().unwrap().push(ev.clone()))),
            ..TrainOptions::default()
        };
        let mut swarm =
            LocalSwarmTrainer::new(cfg, vec![Device::Cpu, Device::Cpu], data.clone(), opts).unwrap();
        let summary = swarm.run().unwrap();
        assert_eq!((summary.status, summary.epochs_completed), (RunStatus::Completed, 2));
        assert_eq!(summary.epochs.len(), 2);
        assert!(summary.epochs.iter().all(|e| e.train_loss.total.is_finite()));
        assert!(dir.join("weights/last.folo").is_file());
        assert_ranks_agree(&swarm);

        let cfg_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        assert_eq!(
            (cfg_json["swarm"]["rank"].as_u64(), cfg_json["swarm"]["size"].as_u64()),
            (Some(0), Some(2))
        );
        let epoch_events = events.lock().unwrap().iter().filter(|e| matches!(e, RunEvent::Epoch(_))).count();
        assert_eq!(epoch_events, 2, "{tag}: rank 0 should emit one epoch event per epoch");
    }
}

#[test]
fn local_swarm_three_ranks_uneven_shards_and_bit_exact_resume_continuity() {
    // 9 total images with 2/9 val -> 7 training images -> uneven shards of sizes 3, 2, 2.
    let data = synthetic_data(9, &["circle", "square"], 59, 2.0 / 9.0);
    assert_eq!(data.train.len(), 7);
    let devices = vec![Device::Cpu, Device::Cpu, Device::Cpu];
    let cfg = TrainConfig { epochs: 2, ..small_cfg(OptimizerChoice::Sgd) };

    // Continuous 2-epoch 3-rank run.
    let mut continuous =
        LocalSwarmTrainer::new(cfg.clone(), devices.clone(), data.clone(), TrainOptions::default()).unwrap();
    let cont_summary = continuous.run().unwrap();
    assert_eq!((cont_summary.status, cont_summary.epochs_completed), (RunStatus::Completed, 2));
    assert_ranks_agree(&continuous);

    // Split run: stop after epoch 1, then resume across 3 ranks for epoch 2.
    let dir = folo_test_support::TestDir::new("local-swarm-3r-resume");
    let part_opts = TrainOptions {
        run_dir: Some(dir.to_path_buf()),
        after_epoch: Some(Box::new(StopAfter(1))),
        ..TrainOptions::default()
    };
    let part_summary = train_local_swarm(cfg, devices.clone(), data.clone(), part_opts).unwrap();
    assert_eq!((part_summary.status, part_summary.epochs_completed), (RunStatus::Stopped, 1));
    let ckpt = dir.join("weights/last.folo");
    assert!(ckpt.is_file());

    // Wrong worker count on resume is refused cleanly.
    let wrong_size = LocalSwarmTrainer::resume(
        &ckpt,
        vec![Device::Cpu, Device::Cpu],
        data.clone(),
        TrainOptions::default(),
        ResumeOverrides::default(),
    );
    assert!(matches!(wrong_size, Err(Error::Config(m)) if m.contains("needs 3 worker")));

    let mut resumed =
        LocalSwarmTrainer::resume(&ckpt, devices, data, TrainOptions::default(), ResumeOverrides::default())
            .unwrap();
    let res_summary = resumed.run().unwrap();
    assert_eq!((res_summary.status, res_summary.epochs_completed), (RunStatus::Completed, 2));
    assert_ranks_agree(&resumed);

    // Exact bit-for-bit parity between continuous 3-rank run and stopped + resumed 3-rank run.
    assert_eq!(
        snap_bytes(continuous.trainers()[0].detector(), ""),
        snap_bytes(resumed.trainers()[0].detector(), "")
    );
    assert_eq!(
        snap_bytes(continuous.trainers()[0].ema_detector().unwrap(), ""),
        snap_bytes(resumed.trainers()[0].ema_detector().unwrap(), "")
    );
}

#[test]
fn local_swarm_graceful_stop_and_input_validation() {
    let data = synthetic_data(8, &["circle", "square"], 71, 0.25);
    let stop = Arc::new(AtomicBool::new(false));
    let trigger = stop.clone();
    let opts = TrainOptions {
        events: Some(Box::new(move |ev: &RunEvent| {
            if matches!(ev, RunEvent::Epoch(ep) if ep.epoch == 1) {
                trigger.store(true, Ordering::Relaxed);
            }
        })),
        stop,
        ..TrainOptions::default()
    };
    let cfg = TrainConfig { epochs: 4, ..small_cfg(OptimizerChoice::Sgd) };
    let summary = train_local_swarm(cfg.clone(), vec![Device::Cpu, Device::Cpu], data.clone(), opts).unwrap();
    assert_eq!((summary.status, summary.epochs_completed), (RunStatus::Stopped, 1));

    // Input validation guards.
    assert!(matches!(
        LocalSwarmTrainer::new(cfg.clone(), vec![Device::Cpu], data.clone(), TrainOptions::default()),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        LocalSwarmTrainer::new(
            cfg.clone(),
            vec![Device::Cpu, Device::Gpu(0)],
            data.clone(),
            TrainOptions::default()
        ),
        Err(Error::Config(_))
    ));
    assert!(matches!(
        LocalSwarmTrainer::new(
            cfg.clone(),
            vec![Device::Gpu(0), Device::Gpu(0)],
            data.clone(),
            TrainOptions::default()
        ),
        Err(Error::Config(_))
    ));
    let tiny = synthetic_data(2, &["circle"], 11, 0.5); // 1 train image < 2 ranks
    assert!(matches!(
        LocalSwarmTrainer::new(cfg, vec![Device::Cpu, Device::Cpu], tiny, TrainOptions::default()),
        Err(Error::Dataset(_))
    ));
}

#[test]
fn local_swarm_partitions_workers_shares_ram_cache_and_rejects_single_worker_resume() {
    let data = synthetic_data(8, &["circle", "square"], 83, 0.25);
    let dir = folo_test_support::TestDir::new("local-swarm-workers-ram");
    let cfg = TrainConfig { epochs: 2, workers: 6, ..small_cfg(OptimizerChoice::Sgd) };
    let opts = TrainOptions {
        run_dir: Some(dir.to_path_buf()),
        cache: folo_data::CacheMode::Ram,
        after_epoch: Some(Box::new(StopAfter(1))),
        ..TrainOptions::default()
    };
    let mut swarm =
        LocalSwarmTrainer::new(cfg.clone(), vec![Device::Cpu, Device::Cpu], data.clone(), opts).unwrap();
    // Each rank gets total_workers / world_size = 3 loader workers, while rank 0 restores 6 for
    // validation and checkpoints so repeated resumes do not keep dividing workers down to 1.
    assert_eq!(swarm.config().workers, 6);
    assert_eq!(swarm.trainers()[0].loader.config().workers, 3);
    assert_eq!(swarm.trainers()[1].loader.config().workers, 3);
    let summary = swarm.run().unwrap();
    assert_eq!((summary.status, summary.epochs_completed), (RunStatus::Stopped, 1));
    let ckpt = dir.join("weights/last.folo");
    let cfg_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg_json["train"]["workers"].as_u64(), Some(6));

    // Resuming preserves total workers = 6 on rank 0 while partitioning loaders to 3 each and
    // sharing one RamCache across both ranks.
    let mut resumed = LocalSwarmTrainer::resume(
        &ckpt,
        vec![Device::Cpu, Device::Cpu],
        data.clone(),
        TrainOptions { cache: folo_data::CacheMode::Ram, ..TrainOptions::default() },
        ResumeOverrides::default(),
    )
    .unwrap();
    assert_eq!(resumed.config().workers, 6);
    assert_eq!(resumed.trainers()[0].loader.config().workers, 3);
    assert_eq!(resumed.trainers()[1].loader.config().workers, 3);
    let res_summary = resumed.run().unwrap();
    assert_eq!((res_summary.status, res_summary.epochs_completed), (RunStatus::Completed, 2));
    assert_ranks_agree(&resumed);

    // Resuming a 1-worker checkpoint with LocalSwarmTrainer fails cleanly upfront.
    let single_dir = folo_test_support::TestDir::new("local-swarm-1w-ckpt");
    let mut single = Trainer::new(
        TrainConfig { epochs: 2, ..small_cfg(OptimizerChoice::Sgd) },
        data.clone(),
        TrainOptions {
            run_dir: Some(single_dir.to_path_buf()),
            after_epoch: Some(Box::new(StopAfter(1))),
            ..TrainOptions::default()
        },
    )
    .unwrap();
    let _ = single.run().unwrap();
    let single_ckpt = single_dir.join("weights/last.folo");
    let err = LocalSwarmTrainer::resume(
        &single_ckpt,
        vec![Device::Cpu, Device::Cpu],
        data,
        TrainOptions::default(),
        ResumeOverrides::default(),
    )
    .err()
    .expect("1-worker checkpoint must be rejected by 2-worker LocalSwarmTrainer::resume");
    assert!(
        matches!(err, Error::Config(ref m) if m.contains("needs 1 worker(s), got 2")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn local_swarm_aborts_healthy_rank_mid_epoch_on_peer_failure() {
    // 16 training images across 2 ranks -> 8 batches of batch=1 per rank per epoch.
    // Abort the exchange on step 1 to verify rank 0 bails out immediately after its current batch
    // with the peer's failure error rather than churning all 8 batches or reporting RunStatus::Stopped.
    let data = synthetic_data(20, &["circle", "square"], 97, 0.2);
    assert_eq!(data.train.len(), 16);
    let group = LocalExchange::group(2).unwrap();
    let ex0 = Arc::clone(&group[0]) as Arc<dyn Exchange>;
    let ex1_abort = Arc::clone(&group[1]);
    let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let steps_seen = Arc::clone(&steps);
    let cfg = TrainConfig { batch: 1, nbs: 1, epochs: 2, ..small_cfg(OptimizerChoice::Sgd) };
    let opts = TrainOptions {
        swarm: Some(Swarm::new(0, 2, ex0).unwrap()),
        step_interval: std::time::Duration::ZERO,
        events: Some(Box::new(move |ev: &RunEvent| {
            if matches!(ev, RunEvent::Step(_)) {
                let n = steps_seen.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 {
                    ex1_abort.abort("simulated rank 2 OOM mid-epoch");
                }
            }
        })),
        ..TrainOptions::default()
    };
    let mut rank0 = Trainer::new(cfg, data, opts).unwrap();
    assert_eq!(rank0.batches_per_epoch(), 8);
    let err = rank0.run().expect_err("peer abort must fail rank 0 instead of returning RunStatus::Stopped");
    assert!(err.to_string().contains("simulated rank 2 OOM mid-epoch"), "unexpected error: {err}");
    let ran = steps.load(Ordering::Relaxed);
    assert!(ran <= 2, "expected prompt mid-epoch bailout after <= 2 batches, ran {ran}/8");
}
