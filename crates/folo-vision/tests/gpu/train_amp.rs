//! GPU training (`f32` and mixed-precision `amp`, `docs/MODEL.md` §8.8): learning, device residency,
//! bit-exact resume, loss scaler & overflow backoff, pipelined non-finite recovery, dual-head/v2 AMP, and CPU refusal.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::common::gpu::{
    assert_gpu_resume_bit_exact, capture_stem_weight, ckpt_tensors, close_slice, f32s, gpu_train_cfg,
    log_messages, on_dev, poison_restore_opts, stopping_opts, synth_data,
};
use crate::common::patch_safetensors_meta;
use crate::{gpu, gpu_tc};
use folo_api::{RunEvent, RunStatus};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, autocast, no_grad};
use folo_data::AugmentConfig;
use folo_nn::io::ModelFile;
use folo_nn::optim::GradAccumulator;
use folo_nn::{GradScaler, Module, RunningStats};
use folo_test_support::{TestDir, TestFile};
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::train::{AMP_KEY, ResumeOverrides};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

const TEST_SCALE: f32 = 1024.0;

#[test]
fn tiny_gpu_run_learns() {
    let (dev, _lock) = gpu!();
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
    let cpu = FoloModel::open(&last).unwrap();
    assert!(cpu.named_tensors().iter().all(|n| n.tensor.device().is_cpu()));
}

#[test]
fn stopped_gpu_run_resumes_bit_exactly() {
    let (dev, _lock) = gpu!();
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
    let (dev, _lock) = gpu!();
    let (root, td) = (TestDir::new("gpu-f32-partial"), synth_data(16, 4, 128, 11, 3));
    let cfg = TrainConfig { head: HeadMode::O2o, ..gpu_train_cfg(2, 4, 8, false) };
    let (a, _, _, _, _) = assert_gpu_resume_bit_exact(dev, cfg.clone(), td.clone(), &root, "partial");
    assert_eq!((a.batches_per_epoch(), a.accumulate(), a.schedule().step()), (3, 2, 4));

    let v2_cfg = TrainConfig { arch: "folo2-n".into(), epochs: 1, head: HeadMode::O2m, ..cfg };
    let mut v2 = Trainer::new(v2_cfg, td, TrainOptions::default()).unwrap();
    let sv2 = v2.run().unwrap();
    assert!(
        sv2.epochs_completed == 1 && v2.schedule().step() == 2 && sv2.epochs[0].train_loss.total.is_finite()
    );
}

#[test]
fn pipelined_gpu_nonfinite_mid_window_recovery_and_max_streak() {
    let (_, _lock) = gpu!();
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
    assert!(
        RunningStats::all_finite(t.model()).unwrap()
            && t.model().parameters().iter().all(|p| f32s(p).iter().all(|v| v.is_finite()))
    );

    // 2. Speculative backward error on confirmed bad batch (all params frozen + poisoned weight).
    type FreezeSlot = Arc<Mutex<Option<(Tensor, Tensor, Vec<Tensor>)>>>;
    let (fslot, fwarns): (FreezeSlot, _) = (Arc::default(), Arc::new(AtomicUsize::new(0)));
    let (fcb, fwarns_cb) = (Arc::clone(&fslot), Arc::clone(&fwarns));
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
    assert_eq!(
        (tf.run().unwrap().epochs_completed, fwarns.load(Ordering::SeqCst), tf.schedule().step()),
        (1, 1, 1)
    );
    assert!(RunningStats::all_finite(tf.model()).unwrap());

    // 3. `MAX_NONFINITE_BATCHES` consecutive rejected batches with BN stats intact and zero steps.
    let s_cfg = TrainConfig { batch: 1, nbs: 2, imgsz: 64, ..cfg };
    let mut ts = Trainer::new(s_cfg, synth_data(16, 4, 64, 15, 2), TrainOptions::default()).unwrap();
    let bn_before: Vec<Vec<f32>> = ts.model().named_buffers().iter().map(|(_, b)| f32s(b)).collect();
    {
        let _g = no_grad();
        ts.model().backbone.stem.conv.weight.fill_assign(f32::NAN).unwrap();
    }
    assert_eq!(ts.run().unwrap_err().code(), "training_failed");
    assert_eq!((ts.nonfinite_streak(), ts.schedule().step()), (folo_vision::train::MAX_NONFINITE_BATCHES, 0));
    assert!(RunningStats::all_finite(ts.model()).unwrap());
    assert_eq!(bn_before, ts.model().named_buffers().iter().map(|(_, b)| f32s(b)).collect::<Vec<_>>());
}

// ---- Mixed-precision AMP tests ----

fn rel_l2(a: &Tensor, b: &Tensor) -> f64 {
    let (av, bv) = (f32s(a), f32s(b));
    assert_eq!(av.len(), bv.len());
    let (d, n) = av
        .iter()
        .zip(bv)
        .fold((0f64, 0f64), |(d, n), (&x, y)| (d + (x as f64 - y as f64).powi(2), n + (y as f64).powi(2)));
    (d / n.max(1e-30)).sqrt()
}
fn whole_rel_l2(a: &[(String, Tensor)], b: &[(String, Tensor)]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (d2, n2) = a.iter().zip(b).fold((0f64, 0f64), |(d2, n2), ((_, x), (_, y))| {
        let e = rel_l2(x, y);
        let n = y.square().unwrap().sum_all().unwrap().item::<f32>().unwrap() as f64;
        (d2 + e * e * n, n2 + n)
    });
    (d2 / n2).sqrt()
}
fn smooth_loss(ys: &[&Tensor], dev: Device) -> Tensor {
    ys.iter()
        .enumerate()
        .map(|(i, y)| {
            let y = y.to_dtype(DType::F32).unwrap();
            let t = on_dev(&Tensor::randn(y.shape().clone(), 0.0, 1.0, &mut Rng::seed(40 + i as u64)), dev);
            y.sub(&t).unwrap().square().unwrap().mean_all().unwrap()
        })
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap()
}
fn param_grads(m: &dyn Module, grads: &folo_core::Grads, scale: f32) -> Vec<(String, Tensor)> {
    let _g = no_grad();
    m.named_parameters()
        .into_iter()
        .map(|(n, p)| {
            let g = grads.get(&p).unwrap_or_else(|| panic!("no gradient for {n}"));
            assert_eq!(g.dtype(), DType::F32, "{n}: f32 grad");
            (n, if scale == 1.0 { g.clone() } else { g.mul_scalar(1.0 / scale).unwrap() })
        })
        .collect()
}
fn amp_data() -> TrainData {
    synth_data(20, 4, 128, 5, 3)
}
fn amp_config() -> TrainConfig {
    TrainConfig {
        warmup_epochs: 1.0,
        augment: AugmentConfig { close_mosaic: 1, ..AugmentConfig::default() },
        ..gpu_train_cfg(2, 4, 8, true)
    }
}
fn gpu_resume(ckpt: &Path, td: TrainData, opts: TrainOptions) -> folo_vision::Result<Trainer> {
    let mut r = Trainer::resume(
        ckpt,
        td,
        opts,
        ResumeOverrides { device: Some("gpu:0".into()), ..Default::default() },
    )?;
    r.run()?;
    Ok(r)
}
fn edit_amp(path: &Path, edit: impl FnOnce(&mut folo_nn::AmpContract)) {
    let tmp = path.with_extension("tmp.folo");
    patch_safetensors_meta(path, &tmp, |meta| {
        let mut c: folo_nn::AmpContract = serde_json::from_str(&meta[AMP_KEY]).unwrap();
        edit(&mut c);
        meta.insert(AMP_KEY.into(), serde_json::to_string(&c).unwrap());
    });
    std::fs::rename(&tmp, path).unwrap();
}
fn assert_overflow_preserves_state(ckpt: &Path, td: TrainData, after_path: &Path, check_min: bool) {
    let mut skips = 0;
    edit_amp(ckpt, |c| {
        c.scale = 2f64.powi(120);
        skips = c.skip_streak;
    });
    let before = ckpt_tensors(ckpt);
    let s = gpu_resume(ckpt, td, stopping_opts(None, None)).unwrap();
    assert_eq!(s.epochs_completed(), 2);
    s.save_checkpoint(after_path).unwrap();
    let after = ckpt_tensors(after_path);
    assert_eq!(before.len(), after.len());
    let mut compared = 0;
    for ((n, a), (m, b)) in before.iter().zip(&after) {
        assert_eq!(n, m);
        if n.contains("running_") && !n.starts_with("ema.") {
            continue;
        }
        assert!(a == b, "{n} changed on overflow");
        compared += 1;
    }
    assert!(!check_min || (compared > 300 && before.iter().any(|(n, _)| n == "sched.__step")));
    let f = ModelFile::open(after_path).unwrap();
    let c = GradScaler::from_json(f.metadata().extra.get(AMP_KEY).unwrap()).unwrap().contract();
    assert_eq!((c.scale, c.skip_streak), (2f64.powi(118), skips + 2), "{c:?}");
}

#[test]
fn amp_gradients_match_f32_on_a_small_net() {
    use folo_nn::{Activation, Conv2d, Conv2dConfig, ConvBnAct, Forward};
    let (dev, _, _g) = gpu_tc!();
    let x = on_dev(&Tensor::rand_uniform([4, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(2)), dev);
    struct Net {
        stem: ConvBnAct,
        down: ConvBnAct,
        pw: ConvBnAct,
        fuse: ConvBnAct,
        dw: ConvBnAct,
        out: Conv2d,
    }
    impl Module for Net {
        fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
            for (n, m) in [
                ("stem", &self.stem as &dyn Module),
                ("down", &self.down),
                ("pw", &self.pw),
                ("fuse", &self.fuse),
                ("dw", &self.dw),
                ("out", &self.out),
            ] {
                f(n, m);
            }
        }
    }
    let run = |amp: bool| {
        let (rng, act) = (&mut Rng::seed(9), Activation::Silu);
        let mut net = Net {
            stem: ConvBnAct::new(3, 16, 3, 2, 1, act, rng),
            down: ConvBnAct::new(16, 32, 3, 2, 1, act, rng),
            pw: ConvBnAct::new(32, 32, 1, 1, 1, act, rng),
            fuse: ConvBnAct::new(48, 32, 3, 1, 1, act, rng),
            dw: ConvBnAct::new(32, 32, 3, 1, 32, act, rng),
            out: Conv2d::new(Conv2dConfig::new(32, 8, 1), rng),
        };
        net.to_device(dev).unwrap();
        net.train();
        let y = {
            let _a = amp.then(autocast);
            let s = net.stem.forward(&x).unwrap();
            let p = net.pw.forward(&net.down.forward(&s).unwrap()).unwrap();
            let q = p.reshape([4, 32, 256]).unwrap();
            let a = q.transpose(1, 2).unwrap().matmul(&q).unwrap().mul_scalar(32f32.sqrt().recip()).unwrap();
            let att = q.matmul(&a.softmax(-1).unwrap().transpose(1, 2).unwrap()).unwrap();
            let u = att.reshape([4, 32, 16, 16]).unwrap().add(&p).unwrap().upsample_nearest2d(2).unwrap();
            let f = net.fuse.forward(&Tensor::cat(&[&u, &s], 1).unwrap()).unwrap();
            net.out.forward(&net.dw.forward(&f).unwrap()).unwrap()
        };
        assert_eq!(y.dtype(), if amp { DType::F16 } else { DType::F32 });
        let scale = if amp { TEST_SCALE } else { 1.0 };
        param_grads(&net, &smooth_loss(&[&y], dev).mul_scalar(scale).unwrap().backward().unwrap(), scale)
    };
    let (g16, g32) = (run(true), run(false));
    assert_eq!(g16.len(), g32.len());
    for ((n, a), (_, b)) in g16.iter().zip(&g32) {
        assert!(rel_l2(a, b) <= 5e-3, "grad {n}: {}", rel_l2(a, b));
    }
    assert!(whole_rel_l2(&g16, &g32) <= 3e-3);
}

#[test]
fn amp_gradients_of_folo_n_are_as_close_as_f16_allows() {
    let (dev, _, _g) = gpu_tc!();
    let x = on_dev(&Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(2)), dev);
    let run = |mode: u8| {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(7)).unwrap();
        m.to_device(dev).unwrap();
        m.train();
        let q = |t: &Tensor| t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();
        if mode == 1 {
            let _g = no_grad();
            m.parameters().iter().for_each(|p| p.copy_from(&q(p)).unwrap());
        }
        let out = {
            let _a = (mode == 2).then(autocast);
            m.forward(&if mode == 1 { q(&x) } else { x.clone() }).unwrap()
        };
        let loss = smooth_loss(&[&out.box_raw, &out.cls_raw], dev);
        let scale = if mode == 2 { TEST_SCALE } else { 1.0 };
        let g = loss.mul_scalar(scale).unwrap().backward().unwrap();
        let bufs: Vec<_> = m.named_buffers().into_iter().map(|(n, t)| (n, t.clone())).collect();
        (loss.item::<f32>().unwrap(), param_grads(&m, &g, scale), bufs)
    };
    let ((l32, g32, b32), (_, gr, br), (l16, g16, b16)) = (run(0), run(1), run(2));
    assert!((l16 - l32).abs() <= 1e-2 * l32.abs(), "loss {l16} vs {l32}");
    assert!(whole_rel_l2(&g16, &g32) <= 4.0 * whole_rel_l2(&gr, &g32));
    assert!(g16.iter().all(|(_, g)| f32s(g).iter().all(|v| v.is_finite())));
    assert!(whole_rel_l2(&b16, &b32) <= 4.0 * whole_rel_l2(&br, &b32) + 1e-5);
}

#[test]
fn device_unscale_clip_matches_cpu_and_flags_overflow() {
    use folo_nn::optim::GradSource;
    let (dev, _, _g) = gpu_tc!();
    let shapes: [&[usize]; 3] = [&[16, 8, 3, 3], &[16], &[40, 7]];
    let params: Vec<Tensor> = shapes.iter().map(|s| Tensor::zeros(*s).requires_grad_()).collect();
    let grads: Vec<Tensor> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| Tensor::randn(*s, 0.0, 3e4, &mut Rng::seed(20 + i as u64)))
        .collect();
    let inv = 1.0 / 65536.0;
    for max_norm in [1.0, 1e9, 0.0] {
        let run = |device: Device, poison: Option<f32>| {
            let ps: Vec<_> = params.iter().map(|p| on_dev(p, device).detach().requires_grad_()).collect();
            let mut acc = GradAccumulator::new(&ps);
            let loss = ps
                .iter()
                .zip(&grads)
                .map(|(p, g)| p.mul(&on_dev(g, device)).unwrap().sum_all().unwrap())
                .reduce(|a, b| a.add(&b).unwrap())
                .unwrap();
            let mut gr = loss.backward().unwrap();
            if let Some(v) = poison {
                let g = gr.get(&ps[2]).unwrap();
                let mut host = f32s(g);
                host[17] = v;
                gr.insert(&ps[2], on_dev(&Tensor::from_vec(host, g.shape().clone()).unwrap(), device));
            }
            acc.add(&gr).unwrap();
            (
                acc.unscale_clip(inv, max_norm).unwrap(),
                ps.iter().map(|p| f32s(acc.grad(p).unwrap())).collect::<Vec<_>>(),
            )
        };
        let ((ok_c, cpu), (ok_g, gpu)) = (run(Device::Cpu, None), run(dev, None));
        assert!(ok_c && ok_g, "max_norm {max_norm}");
        for (c, g) in cpu.iter().zip(&gpu) {
            close_slice(g, c, 1e-5, 1e-5, &format!("max_norm {max_norm}"));
        }
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(!run(dev, Some(bad)).0 && !run(Device::Cpu, Some(bad)).0, "{max_norm}: {bad}");
        }
    }
}

#[test]
fn amp_run_resumes_bit_exactly_with_its_loss_scaler() {
    let (dev, _, _g) = gpu_tc!();
    let root = TestDir::new("amp-resume");
    let (a, r, ckpt, last_b, logs) = assert_gpu_resume_bit_exact(dev, amp_config(), amp_data(), &root, "amp");
    assert!(logs.iter().any(|m| m.starts_with("mixed precision:")));
    assert_eq!(
        logs.iter().filter(|m| m.contains("optimizer steps skipped for gradient overflow")).count(),
        2
    );
    let scaler_a = a.loss_scaler().unwrap();
    assert_eq!(r.loss_scaler(), Some(scaler_a));

    let f1 = ModelFile::open(&ckpt).unwrap();
    let stored = GradScaler::from_json(f1.metadata().extra.get(AMP_KEY).expect("folo.amp")).unwrap();
    assert_eq!(f1.checkpoint().unwrap().train["amp"], serde_json::json!(true));
    drop(f1);
    let over = ResumeOverrides { device: Some("gpu:0".into()), ..Default::default() };
    let r0 = Trainer::resume(&ckpt, amp_data(), stopping_opts(None, None), over).unwrap();
    assert_eq!(r0.loss_scaler(), Some(&stored));

    let f2 = ModelFile::open(&last_b).unwrap();
    for info in f2.tensor_infos() {
        assert!(matches!(f2.tensor(&info.name).unwrap().dtype(), DType::F32 | DType::I64));
    }
    assert_eq!(GradScaler::from_json(f2.metadata().extra.get(AMP_KEY).unwrap()).unwrap(), *scaler_a);
    drop(f2);

    let (overflow, streak) = (root.join("overflow.folo"), root.join("streak.folo"));
    std::fs::copy(&ckpt, &overflow).unwrap();
    std::fs::copy(&ckpt, &streak).unwrap();
    assert_overflow_preserves_state(&overflow, amp_data(), &root.join("overflow-after.folo"), true);

    let max = folo_vision::train::MAX_AMP_SKIPS as u64;
    edit_amp(&streak, |c| {
        (c.scale, c.skip_streak, c.skipped_steps) = (2f64.powi(120), max - 1, c.skipped_steps.max(max - 1))
    });
    let e = gpu_resume(&streak, amp_data(), stopping_opts(None, None)).err().expect("50th skip fails");
    assert!(
        e.code() == "training_failed"
            && e.to_string().contains(&format!("{max} consecutive optimizer steps")),
        "{e}"
    );
}

#[test]
fn amp_without_tensor_cores_is_not_supported() {
    let e = Trainer::new(
        TrainConfig { device: "cpu".into(), ..amp_config() },
        amp_data(),
        TrainOptions::default(),
    )
    .err()
    .expect("refused");
    assert!(e.code() == "not_supported" && e.to_string().contains("tensor cores"), "{e}");
}

fn run_amp_vs_f32(cfg: TrainConfig, tail_n: usize, check_fall: bool) -> (Trainer, Vec<String>) {
    let f32_s = Trainer::new(TrainConfig { amp: false, ..cfg.clone() }, amp_data(), TrainOptions::default())
        .unwrap()
        .run()
        .unwrap();
    let f32_l: Vec<f32> = f32_s.epochs.iter().map(|e| e.train_loss.total).collect();
    let log: Arc<Mutex<Vec<RunEvent>>> = Arc::default();
    let mut t = Trainer::new(cfg, amp_data(), stopping_opts(None, Some(Arc::clone(&log)))).unwrap();
    let l: Vec<f32> = t.run().unwrap().epochs.iter().map(|e| e.train_loss.total).collect();
    assert!(l.iter().all(|v| v.is_finite()), "{l:?}");
    let tail = |s: &[f32]| s[s.len() - tail_n..].iter().sum::<f32>() / tail_n as f32;
    assert!(tail(&l) <= 1.3 * tail(&f32_l), "amp {l:?} vs f32 {f32_l:?}");
    assert!(!check_fall || tail(&l) < 0.7 * l.iter().fold(0f32, |m, &v| m.max(v)));
    let sc = t.loss_scaler().unwrap();
    assert!(sc.skipped_steps() < 20 && sc.scale() >= 1.0, "{sc:?}");
    (t, log_messages(&log))
}

#[test]
fn tiny_amp_run_learns() {
    let (_, _, _g) = gpu_tc!();
    run_amp_vs_f32(gpu_train_cfg(10, 4, 4, true), 3, true);
    assert_eq!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry(), Vec::<String>::new());
}

#[test]
fn amp_trains_the_dual_head() {
    let (_, _, _g) = gpu_tc!();
    let (t, logs) =
        run_amp_vs_f32(TrainConfig { head: HeadMode::O2o, ..gpu_train_cfg(6, 4, 4, true) }, 2, false);
    assert!(t.model().has_o2o() && !logs.iter().any(|m| m.contains("non-finite loss")));
    let last = TestFile::new("amp-o2o", "last.folo");
    t.save_checkpoint(&last).unwrap();
    let m = FoloModel::open(&last).unwrap();
    assert!(m.has_o2o() && m.head_mode() == HeadMode::O2o);
}

#[test]
fn amp_o2o_branch_trains_under_autocast() {
    use folo_vision::{ImageTargets, LossConfig, Xyxy, detection_loss};
    let (dev, _, _g) = gpu_tc!();
    let mut cfg = ModelConfig::new("n", 2).unwrap();
    cfg.head = "o2o".into();
    let mut m = FoloModel::new(cfg).unwrap();
    m.to_device(dev).unwrap();
    m.train();
    let x = on_dev(&Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(4)), dev);
    let out = {
        let _a = autocast();
        m.forward(&x).unwrap()
    };
    let (bo, co) = out.o2o.clone().expect("o2o branch");
    assert!(
        out.mode == HeadMode::O2m
            && [&out.box_raw, &out.cls_raw, &bo, &co].iter().all(|t| t.dtype() == DType::F16)
    );
    let targets = vec![
        ImageTargets { boxes: vec![Xyxy::new(8., 8., 40., 44.)], labels: vec![1] },
        ImageTargets { boxes: vec![Xyxy::new(20., 4., 60., 30.)], labels: vec![0] },
    ];
    let f32_ = |t: &Tensor| t.to_dtype(DType::F32).unwrap();
    let lo = detection_loss(&f32_(&bo), &f32_(&co), &out.anchors, &targets, &LossConfig::o2o()).unwrap();
    assert!(f32s(&lo.total)[0].is_finite());
    let g = lo.total.backward().unwrap();
    let grad =
        |n: &str| g.get(&m.named_tensors().into_iter().find(|t| t.name == n).unwrap().tensor).map(f32s);
    for n in ["head.o2o.box.p3.conv0.conv.weight", "head.o2o.cls.p5.out.bias"] {
        let v = grad(n).unwrap_or_else(|| panic!("{n} got no grad"));
        assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0));
    }
    for n in ["backbone.stem.conv.weight", "neck.out3.cv1.conv.weight", "head.box.p3.conv0.conv.weight"] {
        assert!(grad(n).is_none_or(|v| v.iter().all(|x| *x == 0.0)));
    }
}

#[test]
fn amp_pipelined_partial_window_flush_and_unclipped_overflow() {
    let (dev, _, _g) = gpu_tc!();
    let (root, td) = (TestDir::new("amp-partial-win"), synth_data(16, 4, 128, 9, 3));
    assert_eq!(td.train.len(), 12);
    let base_cfg = gpu_train_cfg(2, 4, 8, true);

    let (a, _, ckpt, _, _) = assert_gpu_resume_bit_exact(dev, base_cfg.clone(), td.clone(), &root, "partial");
    assert_eq!(
        (
            a.batches_per_epoch(),
            a.accumulate(),
            a.schedule().step() + a.loss_scaler().unwrap().skipped_steps()
        ),
        (3, 2, 4)
    );

    let mut u = Trainer::new(
        TrainConfig { clip_grad_norm: 0.0, ..base_cfg.clone() },
        td.clone(),
        stopping_opts(Some(1), None),
    )
    .unwrap();
    assert_eq!(u.run().unwrap().epochs_completed, 1);
    let u_ckpt = root.join("unclipped-ovf.folo");
    u.save_checkpoint(&u_ckpt).unwrap();
    assert_overflow_preserves_state(&u_ckpt, td.clone(), &root.join("unclipped-after.folo"), false);

    let mut v2 = Trainer::new(
        TrainConfig { arch: "folo2-n".into(), epochs: 1, ..base_cfg },
        td.clone(),
        stopping_opts(None, None),
    )
    .unwrap();
    let sv2 = v2.run().unwrap();
    assert!(sv2.epochs_completed == 1 && sv2.epochs[0].train_loss.total.is_finite());
    assert_eq!(v2.schedule().step() + v2.loss_scaler().unwrap().skipped_steps(), 2);

    let clean = root.join("amp-midwin.folo");
    edit_amp(&ckpt, |c| (c.scale, c.skipped_steps, c.skip_streak) = (1024.0, 0, 0));
    std::fs::copy(&ckpt, &clean).unwrap();
    let (slot, warns) = (Arc::default(), Arc::new(AtomicUsize::new(0)));
    let opts = poison_restore_opts(Arc::clone(&slot), Arc::clone(&warns), |ep, step| ep == 2 && step == 4);
    let mut rm = Trainer::resume(
        &clean,
        td,
        opts,
        ResumeOverrides { device: Some("gpu:0".into()), ..Default::default() },
    )
    .unwrap();
    let step0 = rm.schedule().step();
    capture_stem_weight(&slot, rm.model());
    assert_eq!(rm.run().unwrap().epochs_completed, 2);
    assert_eq!(
        (
            warns.load(Ordering::SeqCst),
            rm.loss_scaler().unwrap().skipped_steps(),
            rm.loss_scaler().unwrap().scale(),
            rm.schedule().step()
        ),
        (1, 0, 1024.0, step0 + 2)
    );
    assert!(RunningStats::all_finite(rm.model()).unwrap());
}

#[test]
fn folo2_o2o_and_frozen_repconv_stay_f16_and_finite_under_amp() {
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
    let (dev, _, _g) = gpu_tc!();
    let cfg = FoloV2Config::new("n", 4).unwrap().with_head(HeadMode::O2o).with_iou_head(true);
    let mut m = FoloV2Model::new(cfg).unwrap();
    m.to_device(dev).unwrap();
    let x = on_dev(&Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(78)), dev);

    m.train();
    let out = {
        let _a = autocast();
        m.forward(&x).unwrap()
    };
    let (ob, oc) = out.o2o.as_ref().expect("o2o");
    let mut ys: Vec<&Tensor> = vec![&out.box_raw, &out.cls_raw, ob, oc];
    if let Some(iou) = out.iou_raw.as_ref() {
        ys.push(iou);
    }
    let grads = smooth_loss(&ys, dev).mul_scalar(TEST_SCALE).unwrap().backward().unwrap();
    for (name, p) in m.named_parameters() {
        let Some(g) = grads.get(&p) else { continue };
        assert!(g.dtype() == DType::F32 && f32s(g).iter().all(|v| v.is_finite()), "{name}");
    }

    let nms = folo_vision::nms::NmsConfig { conf: 0.0, max_det: 10, ..Default::default() };
    m.eval();
    let mixed = {
        let _a = autocast();
        m.forward(&x).unwrap()
    };
    assert_eq!(
        (mixed.box_raw.dtype(), mixed.cls_raw.dtype(), mixed.detections(&nms, 0.0).unwrap().len()),
        (DType::F16, DType::F32, 2)
    );

    m.fuse().unwrap();
    let ev = {
        let (_ng, _a) = (no_grad(), autocast());
        m.forward(&x).unwrap()
    };
    assert_eq!((ev.box_raw.dtype(), ev.cls_raw.dtype()), (DType::F16, DType::F16));
    assert_eq!((ev.detections(&nms, 0.0).unwrap().len(), ev.detections(&nms, 0.5).unwrap().len()), (2, 2));
}
