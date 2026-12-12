//! Exercise real model, EMA, schedule and optimizer state against a known peer update.
//! The HTTP transport and several simultaneous trainers are covered in folo-server.

use super::*;
use crate::train::swarm::{Block, Boundary, Exchange, Swarm};
use folo_nn::EmaState;

struct KnownPeer;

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
        b.early_stop = true;
        b.step = 2;
        Ok(())
    }
}

fn options(rank: usize) -> TrainOptions {
    TrainOptions { swarm: Some(Swarm::new(rank, 2, Arc::new(KnownPeer)).unwrap()), ..TrainOptions::default() }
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
