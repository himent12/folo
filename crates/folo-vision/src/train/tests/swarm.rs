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
    assert!(matches!(resume_plain(&path, data(), TrainOptions::default()),
        Err(Error::Config(m)) if m.contains("needs 2 worker")));
    let resumed = resume_plain(&path, data(), options(1)).unwrap();
    assert_eq!((resumed.nb, resumed.sched.step(), resumed.epoch), (1, 2, 1));
    assert!(samples(&resumed) == after, "resume lost reduced state");
}

#[test]
fn swarm_validation_clock_and_time_limit_reporting() {
    let bad =
        TrainConfig { auto_batch: true, device: "invalid-device".into(), ..small_cfg(OptimizerChoice::Sgd) };
    assert!(
        matches!(Trainer::new(bad, data(), options(0)), Err(Error::Config(s)) if s.contains("fixed batch"))
    );
    let mut t = Trainer::new(small_cfg(OptimizerChoice::Sgd), data(), options(1)).unwrap();
    let r = t.run().unwrap();
    assert!(r.early_stopped && r.epochs.is_empty() && !t.at_boundary);
    assert_eq!(
        (t.epoch, t.sched.step(), t.opt.contract().step, t.ema.as_ref().unwrap().updates()),
        (1, 2, 2, 2)
    );
    let peer = Arc::new(KnownPeer { time_limit: true });
    let opts = TrainOptions { swarm: Some(Swarm::new(1, 2, peer).unwrap()), ..TrainOptions::default() };
    let s = Trainer::new(small_cfg(OptimizerChoice::Sgd), data(), opts).unwrap().run().unwrap();
    assert_eq!((s.status, s.time_limit, s.early_stopped), (RunStatus::Stopped, true, false));
    let old = r#"{"epoch":1,"early_stop":true,"step":2,"param_steps":{},"scaler":null,"nonfinite_streak":0}"#;
    let b: Boundary = serde_json::from_str(old).unwrap();
    assert!(!b.time_limit && serde_json::to_string(&b).unwrap() == old);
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

fn assert_ranks_agree(swarm: &LocalSwarmTrainer) {
    let ranks = swarm.trainers();
    assert!(ranks.len() >= 2);
    let ref_model = snap_bytes(ranks[0].detector(), "");
    let ref_ema = snap_bytes(ranks[0].ema_detector().unwrap(), "");
    let ref_step = ranks[0].schedule().step();
    for (r, tr) in ranks.iter().enumerate().skip(1) {
        assert_eq!(
            (tr.epochs_completed(), tr.schedule().step(), tr.opt.contract().step),
            (ranks[0].epochs_completed(), ref_step, ranks[0].opt.contract().step),
            "rank {r}"
        );
        assert_eq!(snap_bytes(tr.detector(), ""), ref_model, "rank {r} live");
        assert_eq!(snap_bytes(tr.ema_detector().unwrap(), ""), ref_ema, "rank {r} EMA");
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
        let (events, sink) = collect_events();
        let cfg = TrainConfig { arch: arch.into(), epochs: 2, ..small_cfg(opt) };
        let opts = TrainOptions { events: Some(sink), ..opts_dir(&dir) };
        let mut swarm = LocalSwarmTrainer::new(cfg, vec![Device::Cpu; 2], data.clone(), opts).unwrap();
        let s = swarm.run().unwrap();
        assert_eq!((s.status, s.epochs_completed, s.epochs.len()), (RunStatus::Completed, 2, 2));
        assert!(
            s.epochs.iter().all(|e| e.train_loss.total.is_finite())
                && dir.join("weights/last.folo").is_file()
        );
        assert_ranks_agree(&swarm);
        let cj = read_json(dir.join("config.json"));
        assert_eq!((cj["swarm"]["rank"].as_u64(), cj["swarm"]["size"].as_u64()), (Some(0), Some(2)));
        assert_eq!(events.lock().unwrap().iter().filter(|e| matches!(e, RunEvent::Epoch(_))).count(), 2);
    }
}

#[test]
fn local_swarm_three_ranks_uneven_shards_and_bit_exact_resume_continuity() {
    let data = synthetic_data(9, &["circle", "square"], 59, 2.0 / 9.0);
    assert_eq!(data.train.len(), 7);
    let (devices, cfg) = (vec![Device::Cpu; 3], TrainConfig { epochs: 2, ..small_cfg(OptimizerChoice::Sgd) });
    let mut cont =
        LocalSwarmTrainer::new(cfg.clone(), devices.clone(), data.clone(), TrainOptions::default()).unwrap();
    let cs = cont.run().unwrap();
    assert_eq!((cs.status, cs.epochs_completed), (RunStatus::Completed, 2));
    assert_ranks_agree(&cont);
    let dir = folo_test_support::TestDir::new("local-swarm-3r-resume");
    let ps = train_local_swarm(cfg, devices.clone(), data.clone(), opts_stop(&dir, 1)).unwrap();
    assert_eq!((ps.status, ps.epochs_completed), (RunStatus::Stopped, 1));
    let ckpt = dir.join("weights/last.folo");
    assert!(ckpt.is_file());
    assert!(
        matches!(swarm_resume(&ckpt, vec![Device::Cpu; 2], data.clone(), TrainOptions::default()), Err(Error::Config(m)) if m.contains("needs 3 worker"))
    );
    let mut res = swarm_resume(&ckpt, devices, data, TrainOptions::default()).unwrap();
    let rs = res.run().unwrap();
    assert_eq!((rs.status, rs.epochs_completed), (RunStatus::Completed, 2));
    assert_ranks_agree(&res);
    assert_eq!(snap_bytes(cont.trainers()[0].detector(), ""), snap_bytes(res.trainers()[0].detector(), ""));
    assert_eq!(
        snap_bytes(cont.trainers()[0].ema_detector().unwrap(), ""),
        snap_bytes(res.trainers()[0].ema_detector().unwrap(), "")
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
    let s = train_local_swarm(cfg.clone(), vec![Device::Cpu; 2], data.clone(), opts).unwrap();
    assert_eq!((s.status, s.epochs_completed), (RunStatus::Stopped, 1));
    for devices in
        [vec![Device::Cpu], vec![Device::Cpu, Device::Gpu(0)], vec![Device::Gpu(0), Device::Gpu(0)]]
    {
        assert!(matches!(
            LocalSwarmTrainer::new(cfg.clone(), devices, data.clone(), TrainOptions::default()),
            Err(Error::Config(_))
        ));
    }
    let tiny = synthetic_data(2, &["circle"], 11, 0.5);
    assert!(matches!(
        LocalSwarmTrainer::new(cfg, vec![Device::Cpu; 2], tiny, TrainOptions::default()),
        Err(Error::Dataset(_))
    ));
}

#[test]
fn local_swarm_partitions_workers_shares_ram_cache_and_rejects_single_worker_resume() {
    let data = synthetic_data(8, &["circle", "square"], 83, 0.25);
    let dir = folo_test_support::TestDir::new("local-swarm-workers-ram");
    let cfg = TrainConfig { epochs: 2, workers: 6, ..small_cfg(OptimizerChoice::Sgd) };
    let mut swarm = LocalSwarmTrainer::new(
        cfg,
        vec![Device::Cpu; 2],
        data.clone(),
        TrainOptions { cache: folo_data::CacheMode::Ram, ..opts_stop(&dir, 1) },
    )
    .unwrap();
    assert_eq!(
        (
            swarm.config().workers,
            swarm.trainers()[0].loader.config().workers,
            swarm.trainers()[1].loader.config().workers
        ),
        (6, 3, 3)
    );
    let s = swarm.run().unwrap();
    assert_eq!((s.status, s.epochs_completed), (RunStatus::Stopped, 1));
    let ckpt = dir.join("weights/last.folo");
    assert_eq!(read_json(dir.join("config.json"))["train"]["workers"].as_u64(), Some(6));
    let mut res = swarm_resume(
        &ckpt,
        vec![Device::Cpu; 2],
        data.clone(),
        TrainOptions { cache: folo_data::CacheMode::Ram, ..TrainOptions::default() },
    )
    .unwrap();
    assert_eq!(
        (
            res.config().workers,
            res.trainers()[0].loader.config().workers,
            res.trainers()[1].loader.config().workers
        ),
        (6, 3, 3)
    );
    let rs = res.run().unwrap();
    assert_eq!((rs.status, rs.epochs_completed), (RunStatus::Completed, 2));
    assert_ranks_agree(&res);
    let single_dir = folo_test_support::TestDir::new("local-swarm-1w-ckpt");
    Trainer::new(
        TrainConfig { epochs: 2, ..small_cfg(OptimizerChoice::Sgd) },
        data.clone(),
        opts_stop(&single_dir, 1),
    )
    .unwrap()
    .run()
    .unwrap();
    let err = swarm_resume(
        single_dir.join("weights/last.folo"),
        vec![Device::Cpu; 2],
        data,
        TrainOptions::default(),
    )
    .err()
    .unwrap();
    assert!(matches!(err, Error::Config(ref m) if m.contains("needs 1 worker(s), got 2")), "{err:?}");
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
