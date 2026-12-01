//! The trainer on the GPU: tiny run learning, device residency, CPU checkpoint reload, bit-exact epoch resume,
//! pipelined partial-window o2o/v2 runs, and non-finite mid-window recovery / max-streak abort.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use common::gpu::{
    assert_gpu_resume_bit_exact, capture_stem_weight, f32s, gpu_dev, gpu_train_cfg, poison_restore_opts,
    synth_data,
};
use folo_api::{RunEvent, RunStatus};
use folo_core::{Tensor, no_grad};
use folo_data::AugmentConfig;
use folo_nn::io::ModelFile;
use folo_nn::{Module, RunningStats};
use folo_test_support::{TestDir, TestFile};
use folo_vision::model::HeadMode;
use folo_vision::{TrainConfig, TrainOptions, Trainer};

#[test]
fn tiny_gpu_run_learns() {
    let Some(dev) = gpu_dev() else { return };
    let cfg = gpu_train_cfg(10, 4, 4, false);
    let mut t = Trainer::new(cfg, synth_data(20, 4, 128, 5, 3), TrainOptions::default()).unwrap();
    assert_eq!(t.device(), dev);
    assert!(t.model().named_tensors().iter().all(|n| n.tensor.device() == dev));
    assert!(t.ema_model().unwrap().named_tensors().iter().all(|n| n.tensor.device() == dev));
    let s = t.run().unwrap();
    assert_eq!((s.status, s.epochs_completed), (RunStatus::Completed, 10));
    let losses: Vec<f32> = s.epochs.iter().map(|e| e.train_loss.total).collect();
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    let tail = losses[losses.len() - 3..].iter().sum::<f32>() / 3.0;
    assert!(tail < 0.6 * losses[0], "the loss falls: {losses:?}");
    assert!(s.epochs.iter().all(|e| e.val.map50.is_finite()) && t.nonfinite_streak() == 0);
    assert_eq!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry(), Vec::<String>::new());

    let last = TestFile::new("gpu-train", "last.folo");
    t.save_checkpoint(&last).unwrap();
    assert_eq!(ModelFile::open(&last).unwrap().checkpoint().unwrap().epoch, 10);
    let cpu = folo_vision::model::FoloModel::open(&last).unwrap();
    assert!(cpu.named_tensors().iter().all(|n| n.tensor.device().is_cpu()));
}

#[test]
fn stopped_gpu_run_resumes_bit_exactly() {
    let Some(dev) = gpu_dev() else { return };
    let root = TestDir::new("gpu-resume");
    let cfg = TrainConfig {
        warmup_epochs: 1.0,
        augment: AugmentConfig { close_mosaic: 1, ..AugmentConfig::default() },
        ..gpu_train_cfg(2, 4, 8, false)
    };
    assert_gpu_resume_bit_exact(dev, cfg, synth_data(20, 4, 128, 5, 3), &root, "gpu-resume");
}

#[test]
fn pipelined_f32_o2o_and_partial_window_resume_bit_exactly() {
    let Some(dev) = gpu_dev() else { return };
    let root = TestDir::new("gpu-f32-partial");
    let td = synth_data(16, 4, 128, 11, 3);
    let cfg = TrainConfig { head: HeadMode::O2o, ..gpu_train_cfg(2, 4, 8, false) };
    let (a, _, _, _, _) = assert_gpu_resume_bit_exact(dev, cfg.clone(), td.clone(), &root, "partial");
    assert_eq!((a.batches_per_epoch(), a.accumulate(), a.schedule().step()), (3, 2, 4));

    let v2_cfg = TrainConfig { arch: "folo2-n".into(), epochs: 1, head: HeadMode::O2m, ..cfg };
    let mut v2 = Trainer::new(v2_cfg, td, TrainOptions::default()).unwrap();
    let sv2 = v2.run().unwrap();
    assert_eq!((sv2.epochs_completed, v2.schedule().step()), (1, 2));
    assert!(sv2.epochs[0].train_loss.total.is_finite());
}

#[test]
fn pipelined_gpu_nonfinite_mid_window_recovery_and_max_streak() {
    let Some(_) = gpu_dev() else { return };
    let td = synth_data(12, 4, 128, 13, 3);
    assert_eq!(td.train.len(), 8);
    let cfg = gpu_train_cfg(1, 4, 8, false);

    // 1. Mid-window rejection (batch 1 finite, batch 2 poisoned -> steps once with batch 1).
    let (slot, warns) = (Arc::default(), Arc::new(AtomicUsize::new(0)));
    let opts = poison_restore_opts(Arc::clone(&slot), Arc::clone(&warns), |_, step| step == 1);
    let mut t = Trainer::new(cfg.clone(), td.clone(), opts).unwrap();
    capture_stem_weight(&slot, t.model());
    assert_eq!(t.run().unwrap().epochs_completed, 1);
    assert_eq!((warns.load(Ordering::SeqCst), t.schedule().step(), t.nonfinite_streak()), (1, 1, 1));
    assert!(RunningStats::all_finite(t.model()).unwrap());
    assert!(t.model().parameters().iter().all(|p| f32s(p).iter().all(|v| v.is_finite())));

    // 2. Speculative backward error on confirmed bad batch (all params frozen + poisoned weight).
    type FreezeSlot = Arc<Mutex<Option<(Tensor, Tensor, Vec<Tensor>)>>>;
    let fslot: FreezeSlot = Arc::default();
    let (fcb, fwarns) = (Arc::clone(&fslot), Arc::new(AtomicUsize::new(0)));
    let fwarns_cb = Arc::clone(&fwarns);
    let opts_freeze = TrainOptions {
        step_interval: std::time::Duration::ZERO,
        events: Some(Box::new(move |ev| {
            if let RunEvent::Log(l) = ev
                && l.message.contains("non-finite loss")
            {
                fwarns_cb.fetch_add(1, Ordering::SeqCst);
                if let Some((w, saved, ps)) = fcb.lock().unwrap().as_ref() {
                    let _g = no_grad();
                    w.copy_from(saved).unwrap();
                    ps.iter().for_each(|p| p.set_requires_grad(true));
                }
            }
        })),
        ..TrainOptions::default()
    };
    let mut tf = Trainer::new(cfg.clone(), td, opts_freeze).unwrap();
    {
        let _g = no_grad();
        let ps = tf.model().parameters();
        let w = tf.model().backbone.stem.conv.weight.clone();
        let saved = w.mul_scalar(1.0).unwrap();
        w.fill_assign(f32::NAN).unwrap();
        ps.iter().for_each(|p| p.set_requires_grad(false));
        *fslot.lock().unwrap() = Some((w, saved, ps));
    }
    assert_eq!(tf.run().unwrap().epochs_completed, 1);
    assert_eq!((fwarns.load(Ordering::SeqCst), tf.schedule().step()), (1, 1));
    assert!(RunningStats::all_finite(tf.model()).unwrap());

    // 3. `MAX_NONFINITE_BATCHES` consecutive rejected batches with BN stats intact and zero steps.
    let s_cfg = TrainConfig { batch: 1, nbs: 2, imgsz: 64, ..cfg };
    let mut ts = Trainer::new(s_cfg, synth_data(16, 4, 64, 15, 2), TrainOptions::default()).unwrap();
    let bn_before: Vec<Vec<f32>> = ts.model().named_buffers().iter().map(|(_, b)| f32s(b)).collect();
    {
        let _g = no_grad();
        ts.model().backbone.stem.conv.weight.fill_assign(f32::NAN).unwrap();
    }
    let err = ts.run().unwrap_err();
    assert_eq!(err.code(), "training_failed", "{err}");
    assert_eq!((ts.nonfinite_streak(), ts.schedule().step()), (folo_vision::train::MAX_NONFINITE_BATCHES, 0));
    assert!(RunningStats::all_finite(ts.model()).unwrap());
    let bn_after: Vec<Vec<f32>> = ts.model().named_buffers().iter().map(|(_, b)| f32s(b)).collect();
    assert_eq!(bn_before, bn_after);
}
