//! GPU training (`f32` and mixed-precision `amp`, `docs/MODEL.md` §8.8): learning, device residency,
//! bit-exact resume, loss scaler & overflow backoff, pipelined non-finite recovery, dual-head/v2 AMP, and CPU refusal.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::common::gpu::{
    assert_gpu_resume_bit_exact, capture_stem_weight, ckpt_tensors, close_slice, f32s, gpu_train_cfg, on_dev,
    poison_restore_opts, stopping_opts, synth_data,
};
use crate::common::{frontier_v2_gauge_fixture, gauge_channel_norms, max_abs_diff, patch_safetensors_meta};
use crate::{gpu, gpu_tc};
use folo_api::{RunEvent, RunStatus};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, autocast, no_grad};
use folo_data::AugmentConfig;
use folo_nn::io::ModelFile;
use folo_nn::optim::{GradAccumulator, GradSource};
use folo_nn::{GradScaler, Module, RunningStats};
use folo_test_support::{TestDir, TestFile};
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::train::{
    AMP_KEY, GAUGE_TARGET_NORM, GaugeNormReport, ResumeOverrides, apply_floor_gauge_norm,
};
use folo_vision::{TrainConfig, TrainData, TrainOptions, Trainer};

const TEST_SCALE: f32 = 1024.0;

#[test]
fn gpu_f32_training_learns_resumes_and_recovers_from_nonfinite_batches() {
    let (dev, _lock) = gpu!();

    // 1. 10-epoch learning + residency + checkpoint opens on CPU
    let mut t =
        Trainer::new(gpu_train_cfg(10, 4, 4, false), synth_data(20, 4, 128, 5, 3), TrainOptions::default())
            .unwrap();
    assert!(
        t.device() == dev
            && t.model().named_tensors().iter().all(|n| n.tensor.device() == dev)
            && t.ema_model().unwrap().named_tensors().iter().all(|n| n.tensor.device() == dev)
    );
    let s = t.run().unwrap();
    let losses: Vec<f32> = s.epochs.iter().map(|e| e.train_loss.total).collect();
    assert!(
        s.status == RunStatus::Completed
            && losses[7..].iter().sum::<f32>() / 3.0 < 0.6 * losses[0]
            && t.nonfinite_streak() == 0
    );
    assert!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry().is_empty());
    let last = TestFile::new("gpu-train", "last.folo");
    t.save_checkpoint(&last).unwrap();
    assert!(FoloModel::open(&last).unwrap().named_tensors().iter().all(|n| n.tensor.device().is_cpu()));

    // 2. Bit-exact GPU resume (O2M with close_mosaic + O2O partial window + v2 smoke)
    let root = TestDir::new("gpu-resume");
    let cfg_m = TrainConfig {
        warmup_epochs: 1.0,
        augment: AugmentConfig { close_mosaic: 1, ..Default::default() },
        ..gpu_train_cfg(2, 4, 8, false)
    };
    assert_gpu_resume_bit_exact(dev, cfg_m, synth_data(20, 4, 128, 5, 3), &root.join("o2m"), "gpu-resume");
    let td16 = synth_data(16, 4, 128, 11, 3);
    let cfg_o = TrainConfig { head: HeadMode::O2o, ..gpu_train_cfg(2, 4, 8, false) };
    let (a, _, _, _, _) =
        assert_gpu_resume_bit_exact(dev, cfg_o.clone(), td16.clone(), &root.join("o2o"), "partial");
    assert_eq!((a.batches_per_epoch(), a.accumulate(), a.schedule().step()), (3, 2, 4));
    let mut v2 = Trainer::new(
        TrainConfig { arch: "folo2-n".into(), epochs: 1, head: HeadMode::O2m, ..cfg_o },
        td16,
        TrainOptions::default(),
    )
    .unwrap();
    assert!(v2.run().unwrap().epochs[0].train_loss.total.is_finite() && v2.schedule().step() == 2);

    // 3. Mid-window non-finite recovery, frozen-param speculative backward error, and MAX_NONFINITE_BATCHES failure
    let td12 = synth_data(12, 4, 128, 13, 3);
    let cfg8 = gpu_train_cfg(1, 4, 8, false);
    let (slot, warns) = (Arc::default(), Arc::new(AtomicUsize::new(0)));
    let mut tn = Trainer::new(
        cfg8.clone(),
        td12.clone(),
        poison_restore_opts(Arc::clone(&slot), Arc::clone(&warns), |_, step| step == 1),
    )
    .unwrap();
    capture_stem_weight(&slot, tn.model());
    assert_eq!(
        (
            tn.run().unwrap().epochs_completed,
            warns.load(Ordering::SeqCst),
            tn.schedule().step(),
            tn.nonfinite_streak()
        ),
        (1, 1, 1, 1)
    );
    assert!(RunningStats::all_finite(tn.model()).unwrap());

    type FSlot = Arc<Mutex<Option<(Tensor, Tensor, Vec<Tensor>)>>>;
    let (fslot, fwarns): (FSlot, _) = (Arc::default(), Arc::new(AtomicUsize::new(0)));
    let (fcb, fwcb) = (Arc::clone(&fslot), Arc::clone(&fwarns));
    let mut tf = Trainer::new(
        cfg8.clone(),
        td12,
        TrainOptions {
            step_interval: std::time::Duration::ZERO,
            events: Some(Box::new(move |ev| {
                if let RunEvent::Log(l) = ev
                    && l.message.contains("non-finite loss")
                {
                    fwcb.fetch_add(1, Ordering::SeqCst);
                    if let Some((w, saved, ps)) = fcb.lock().unwrap().as_ref() {
                        let _g = no_grad();
                        w.copy_from(saved).unwrap();
                        ps.iter().for_each(|p| p.set_requires_grad(true));
                    }
                }
            })),
            ..Default::default()
        },
    )
    .unwrap();
    {
        let _g = no_grad();
        let (ps, w) = (tf.model().parameters(), tf.model().backbone.stem.conv.weight.clone());
        let saved = w.mul_scalar(1.0).unwrap();
        w.fill_assign(f32::NAN).unwrap();
        ps.iter().for_each(|p| p.set_requires_grad(false));
        *fslot.lock().unwrap() = Some((w, saved, ps));
    }
    assert_eq!(
        (tf.run().unwrap().epochs_completed, fwarns.load(Ordering::SeqCst), tf.schedule().step()),
        (1, 1, 1)
    );

    let mut ts = Trainer::new(
        TrainConfig { batch: 1, nbs: 2, imgsz: 64, ..cfg8 },
        synth_data(16, 4, 64, 15, 2),
        TrainOptions::default(),
    )
    .unwrap();
    let bn_before: Vec<_> = ts.model().named_buffers().iter().map(|(_, b)| f32s(b)).collect();
    {
        let _g = no_grad();
        ts.model().backbone.stem.conv.weight.fill_assign(f32::NAN).unwrap();
    }
    assert_eq!(
        (ts.run().unwrap_err().code(), ts.nonfinite_streak(), ts.schedule().step()),
        ("training_failed", folo_vision::train::MAX_NONFINITE_BATCHES, 0)
    );
    assert_eq!(bn_before, ts.model().named_buffers().iter().map(|(_, b)| f32s(b)).collect::<Vec<_>>());
}

// ---- Mixed-precision AMP helpers & tests ----

fn rel_l2(a: &Tensor, b: &Tensor) -> f64 {
    let (d, n) = f32s(a)
        .iter()
        .zip(f32s(b))
        .fold((0f64, 0f64), |(d, n), (&x, y)| (d + (x as f64 - y as f64).powi(2), n + (y as f64).powi(2)));
    (d / n.max(1e-30)).sqrt()
}
fn whole_rel_l2(a: &[(String, Tensor)], b: &[(String, Tensor)]) -> f64 {
    let (d2, n2) = a.iter().zip(b).fold((0f64, 0f64), |(d2, n2), ((_, x), (_, y))| {
        let (e, n) = (rel_l2(x, y), y.square().unwrap().sum_all().unwrap().item::<f32>().unwrap() as f64);
        (d2 + e * e * n, n2 + n)
    });
    (d2 / n2).sqrt()
}
fn smooth_loss(ys: &[&Tensor], dev: Device) -> Tensor {
    ys.iter()
        .enumerate()
        .map(|(i, y)| {
            let y = y.to_dtype(DType::F32).unwrap();
            let t = on_dev(&Tensor::randn(y.shape().clone(), 0., 1., &mut Rng::seed(40 + i as u64)), dev);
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
            let g = grads.get(&p).unwrap();
            assert_eq!(g.dtype(), DType::F32);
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
        augment: AugmentConfig { close_mosaic: 1, ..Default::default() },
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
fn assert_overflow_preserves_state(ckpt: &Path, td: TrainData, after_path: &Path) {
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
    assert_eq!(before.len(), after.len(), "overflow checkpoint tensor count changed");
    for ((n, a), (n2, b)) in before.iter().zip(&after) {
        assert_eq!(n, n2, "overflow checkpoint tensor names diverged");
        if !(n.contains("running_") && !n.starts_with("ema.")) {
            assert!(*a == *b, "{n} changed on overflow");
        }
    }
    let c =
        GradScaler::from_json(ModelFile::open(after_path).unwrap().metadata().extra.get(AMP_KEY).unwrap())
            .unwrap()
            .contract();
    assert_eq!((c.scale, c.skip_streak), (2f64.powi(118), skips + 2));
}

#[test]
fn amp_gradients_unscale_clip_o2o_and_v2_autocast_parity() {
    // CPU refusal
    assert_eq!(
        Trainer::new(
            TrainConfig { device: "cpu".into(), ..amp_config() },
            amp_data(),
            TrainOptions::default()
        )
        .err()
        .unwrap()
        .code(),
        "not_supported"
    );

    let (dev, _, _g) = gpu_tc!();

    // 1. FoloModel AMP gradients vs quantized f32 reference
    let x = on_dev(&Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(2)), dev);
    let run_m = |mode: u8| {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(7)).unwrap();
        m.to_device(dev).unwrap();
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
        (loss.item::<f32>().unwrap(), param_grads(&m, &g, scale), m.named_buffers())
    };
    let ((l32, g32, b32), (_, gr, br), (l16, g16, b16)) = (run_m(0), run_m(1), run_m(2));
    assert!(
        (l16 - l32).abs() <= 1e-2 * l32.abs()
            && whole_rel_l2(&g16, &g32) <= 4.0 * whole_rel_l2(&gr, &g32)
            && whole_rel_l2(&b16, &b32) <= 4.0 * whole_rel_l2(&br, &b32) + 1e-5
    );

    // 2. Device unscale_clip parity + overflow detection
    let shapes: [&[usize]; 3] = [&[16, 8, 3, 3], &[16], &[40, 7]];
    let params: Vec<_> = shapes.iter().map(|s| Tensor::zeros(*s).requires_grad_()).collect();
    let grads: Vec<_> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| Tensor::randn(*s, 0., 3e4, &mut Rng::seed(20 + i as u64)))
        .collect();
    for max_norm in [1.0, 1e9, 0.0] {
        let run = |device: Device, poison: Option<f32>| {
            let ps: Vec<_> = params.iter().map(|p| on_dev(p, device).detach().requires_grad_()).collect();
            let mut acc = GradAccumulator::new(&ps);
            let mut gr = ps
                .iter()
                .zip(&grads)
                .map(|(p, g)| p.mul(&on_dev(g, device)).unwrap().sum_all().unwrap())
                .reduce(|a, b| a.add(&b).unwrap())
                .unwrap()
                .backward()
                .unwrap();
            if let Some(v) = poison {
                let g = gr.get(&ps[2]).unwrap();
                let mut h = f32s(g);
                h[17] = v;
                gr.insert(&ps[2], on_dev(&Tensor::from_vec(h, g.shape().clone()).unwrap(), device));
            }
            acc.add(&gr).unwrap();
            (
                acc.unscale_clip(1.0 / 65536.0, max_norm).unwrap(),
                ps.iter().map(|p| f32s(acc.grad(p).unwrap())).collect::<Vec<_>>(),
            )
        };
        let ((ok_c, cpu), (ok_g, gpu)) = (run(Device::Cpu, None), run(dev, None));
        assert!(ok_c && ok_g);
        for (c, g) in cpu.iter().zip(&gpu) {
            close_slice(g, c, 1e-5, 1e-5, "unscale_clip");
        }
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(!run(dev, Some(bad)).0 && !run(Device::Cpu, Some(bad)).0);
        }
    }

    // 3. O2O branch detached under autocast + FoloV2Model O2O/IoU-head AMP & fused eval
    let mut cfg = ModelConfig::new("n", 2).unwrap();
    cfg.head = "o2o".into();
    let mut mo = FoloModel::new(cfg).unwrap();
    mo.to_device(dev).unwrap();
    let x64 = on_dev(&Tensor::rand_uniform([2, 3, 64, 64], 0., 1., &mut Rng::seed(4)), dev);
    let out_o = {
        let _a = autocast();
        mo.forward(&x64).unwrap()
    };
    let (bo, co) = out_o.o2o.clone().unwrap();
    assert!([&out_o.box_raw, &out_o.cls_raw, &bo, &co].iter().all(|t| t.dtype() == DType::F16));
    let tgts = vec![
        folo_vision::ImageTargets {
            boxes: vec![folo_vision::Xyxy::new(8., 8., 40., 44.)],
            labels: vec![1],
            weights: None,
        },
        folo_vision::ImageTargets {
            boxes: vec![folo_vision::Xyxy::new(20., 4., 60., 30.)],
            labels: vec![0],
            weights: None,
        },
    ];
    let g_o = folo_vision::detection_loss(
        &bo.to_dtype(DType::F32).unwrap(),
        &co.to_dtype(DType::F32).unwrap(),
        &out_o.anchors,
        &tgts,
        &folo_vision::LossConfig::o2o(),
    )
    .unwrap()
    .total
    .backward()
    .unwrap();
    let grad_of =
        |n: &str| g_o.get(&mo.named_tensors().into_iter().find(|t| t.name == n).unwrap().tensor).map(f32s);
    assert!(
        grad_of("head.o2o.cls.p5.out.bias").unwrap().iter().any(|&v| v != 0.0)
            && grad_of("backbone.stem.conv.weight").is_none_or(|v| v.iter().all(|&x| x == 0.0))
    );

    let mut mv2 = folo_vision::model::v2::FoloV2Model::new(
        folo_vision::model::v2::FoloV2Config::new("n", 4)
            .unwrap()
            .with_head(HeadMode::O2o)
            .with_iou_head(true),
    )
    .unwrap();
    mv2.to_device(dev).unwrap();
    let ov2 = {
        let _a = autocast();
        mv2.forward(&x64).unwrap()
    };
    let (ob, oc) = ov2.o2o.as_ref().unwrap();
    let gv2 = smooth_loss(&[&ov2.box_raw, &ov2.cls_raw, ob, oc, ov2.iou_raw.as_ref().unwrap()], dev)
        .mul_scalar(TEST_SCALE)
        .unwrap()
        .backward()
        .unwrap();
    assert!(
        mv2.named_parameters()
            .iter()
            .filter_map(|(_, p)| gv2.get(p))
            .all(|g| g.dtype() == DType::F32 && f32s(g).iter().all(|v| v.is_finite()))
    );
    let nms = folo_vision::nms::NmsConfig { conf: 0.0, max_det: 10, ..Default::default() };
    mv2.eval();
    let mixed = {
        let _a = autocast();
        mv2.forward(&x64).unwrap()
    };
    assert_eq!(
        (mixed.box_raw.dtype(), mixed.cls_raw.dtype(), mixed.detections(&nms, 0.0).unwrap().len()),
        (DType::F16, DType::F32, 2)
    );
    mv2.fuse().unwrap();
    let ev2 = {
        let (_ng, _a) = (no_grad(), autocast());
        mv2.forward(&x64).unwrap()
    };
    assert_eq!(
        (ev2.box_raw.dtype(), ev2.cls_raw.dtype(), ev2.detections(&nms, 0.5).unwrap().len()),
        (DType::F16, DType::F16, 2)
    );
}

#[test]
fn amp_runs_learn_resume_handle_overflow_and_pipelined_partial_windows() {
    let (dev, _, _g) = gpu_tc!();

    // 1. AMP learns vs f32 (O2M 10ep + O2O 6ep)
    for (head, epochs, tail_n, check_fall) in [(HeadMode::O2m, 10, 3, true), (HeadMode::O2o, 6, 2, false)] {
        let cfg = TrainConfig { head, ..gpu_train_cfg(epochs, 4, 4, true) };
        let f32_l: Vec<f32> =
            Trainer::new(TrainConfig { amp: false, ..cfg.clone() }, amp_data(), TrainOptions::default())
                .unwrap()
                .run()
                .unwrap()
                .epochs
                .iter()
                .map(|e| e.train_loss.total)
                .collect();
        let mut t = Trainer::new(cfg, amp_data(), TrainOptions::default()).unwrap();
        let amp_l: Vec<f32> = t.run().unwrap().epochs.iter().map(|e| e.train_loss.total).collect();
        let tail = |s: &[f32]| s[s.len() - tail_n..].iter().sum::<f32>() / tail_n as f32;
        assert!(amp_l.iter().all(|v| v.is_finite()) && tail(&amp_l) <= 1.3 * tail(&f32_l));
        assert!(!check_fall || tail(&amp_l) < 0.7 * amp_l.iter().fold(0f32, |m, &v| m.max(v)));
        assert!(t.loss_scaler().unwrap().skipped_steps() < 20 && t.loss_scaler().unwrap().scale() >= 1.0);
    }

    // 2. Bit-exact AMP resume + overflow state preservation + MAX_AMP_SKIPS failure
    let root = TestDir::new("amp-resume");
    let (a, r, ckpt, last_b, logs) =
        assert_gpu_resume_bit_exact(dev, amp_config(), amp_data(), &root.join("main"), "amp");
    assert!(logs.iter().any(|m| m.starts_with("mixed precision:")) && r.loss_scaler() == a.loss_scaler());
    let f2 = ModelFile::open(&last_b).unwrap();
    assert!(
        f2.tensor_infos()
            .iter()
            .all(|i| matches!(f2.tensor(&i.name).unwrap().dtype(), DType::F32 | DType::I64))
    );
    drop(f2);
    let (overflow, streak) = (root.join("ovf.folo"), root.join("streak.folo"));
    std::fs::copy(&ckpt, &overflow).unwrap();
    std::fs::copy(&ckpt, &streak).unwrap();
    assert_overflow_preserves_state(&overflow, amp_data(), &root.join("ovf-after.folo"));
    let max = folo_vision::train::MAX_AMP_SKIPS as u64;
    edit_amp(&streak, |c| {
        (c.scale, c.skip_streak, c.skipped_steps) = (2f64.powi(120), max - 1, c.skipped_steps.max(max - 1))
    });
    assert_eq!(
        gpu_resume(&streak, amp_data(), stopping_opts(None, None)).err().unwrap().code(),
        "training_failed"
    );

    // 3. Partial window AMP resume, unclipped overflow, v2 AMP smoke, and mid-window poison recovery
    let td16 = synth_data(16, 4, 128, 9, 3);
    let base_cfg = gpu_train_cfg(2, 4, 8, true);
    let (ap, _, pckpt, _, _) =
        assert_gpu_resume_bit_exact(dev, base_cfg.clone(), td16.clone(), &root.join("part"), "amp-partial");
    assert_eq!(
        (
            ap.batches_per_epoch(),
            ap.accumulate(),
            ap.schedule().step() + ap.loss_scaler().unwrap().skipped_steps()
        ),
        (3, 2, 4)
    );
    let mut u = Trainer::new(
        TrainConfig { clip_grad_norm: 0.0, ..base_cfg.clone() },
        td16.clone(),
        stopping_opts(Some(1), None),
    )
    .unwrap();
    u.run().unwrap();
    let u_ckpt = root.join("uovf.folo");
    u.save_checkpoint(&u_ckpt).unwrap();
    assert_overflow_preserves_state(&u_ckpt, td16.clone(), &root.join("uovf-after.folo"));
    let mut v2 = Trainer::new(
        TrainConfig { arch: "folo2-n".into(), epochs: 1, ..base_cfg },
        td16.clone(),
        stopping_opts(None, None),
    )
    .unwrap();
    assert!(v2.run().unwrap().epochs[0].train_loss.total.is_finite());

    let clean = root.join("amp-midwin.folo");
    edit_amp(&pckpt, |c| (c.scale, c.skipped_steps, c.skip_streak) = (1024.0, 0, 0));
    std::fs::copy(&pckpt, &clean).unwrap();
    let (slot, warns) = (Arc::default(), Arc::new(AtomicUsize::new(0)));
    let mut rm = Trainer::resume(
        &clean,
        td16,
        poison_restore_opts(Arc::clone(&slot), Arc::clone(&warns), |ep, step| ep == 2 && step == 4),
        ResumeOverrides { device: Some("gpu:0".into()), ..Default::default() },
    )
    .unwrap();
    let step0 = rm.schedule().step();
    capture_stem_weight(&slot, rm.model());
    assert_eq!(
        (
            rm.run().unwrap().epochs_completed,
            warns.load(Ordering::SeqCst),
            rm.loss_scaler().unwrap().skipped_steps(),
            rm.schedule().step()
        ),
        (2, 1, 0, step0 + 2)
    );
    assert!(folo_gpu::GpuContext::shared().unwrap().kernels_without_registry().is_empty());
}

#[test]
fn gpu_floor_gauge_norm_folo2_frontier_preserves_eval_and_fuse() {
    let (dev, _lock) = gpu!();

    let cpu_ref = frontier_v2_gauge_fixture(501);
    let mut gpu_model = frontier_v2_gauge_fixture(501);
    let param_ids: Vec<_> = gpu_model.parameters().iter().map(Tensor::id).collect();
    gpu_model.to_device(dev).unwrap();
    let fused_before = gpu_model.fused_eval_clone().unwrap();

    let x_gpu = on_dev(&Tensor::randn([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(502)), dev);
    let (o2m_before, o2o_before, (cba_before, rep_before)) = {
        let _g = no_grad();
        (
            gpu_model.forward_head(&x_gpu, HeadMode::O2m).unwrap(),
            gpu_model.forward_head(&x_gpu, HeadMode::O2o).unwrap(),
            gauge_channel_norms(&gpu_model),
        )
    };

    let cpu_report = apply_floor_gauge_norm(&cpu_ref).unwrap();
    let gpu_report = apply_floor_gauge_norm(&gpu_model).unwrap();
    assert_eq!(gpu_report, cpu_report);
    assert!(
        gpu_report.rep_layers_visited >= 22
            && gpu_report.rep_layers_rescaled == gpu_report.rep_layers_visited
    );
    assert_eq!(
        gpu_model.parameters().iter().map(Tensor::id).collect::<Vec<_>>(),
        param_ids,
        "in-place GPU gauge norm must preserve parameter TensorIds"
    );
    assert!(
        gpu_model.named_tensors().iter().all(|nt| nt.tensor.device() == dev),
        "GPU gauge norm must keep all tensors on GPU"
    );

    let (o2m_after, o2o_after, (cba_after, rep_after)) = {
        let _g = no_grad();
        (
            gpu_model.forward_head(&x_gpu, HeadMode::O2m).unwrap(),
            gpu_model.forward_head(&x_gpu, HeadMode::O2o).unwrap(),
            gauge_channel_norms(&gpu_model),
        )
    };
    for (tag, a, b) in [
        ("o2m box", &o2m_after.box_raw, &o2m_before.box_raw),
        ("o2m cls", &o2m_after.cls_raw, &o2m_before.cls_raw),
        ("o2m iou", o2m_after.iou_raw.as_ref().unwrap(), o2m_before.iou_raw.as_ref().unwrap()),
        ("o2o cls", &o2o_after.cls_raw, &o2o_before.cls_raw),
    ] {
        let diff = max_abs_diff(a, b);
        assert!(diff < 1e-5, "GPU Frontier FoloV2Model {tag} eval diff {diff:.3e} >= 1e-5");
    }
    for (tag, before, after) in
        [("ConvBnAct", &cba_before, &cba_after), ("WsQARepConv3x3", &rep_before, &rep_after)]
    {
        for (i, (&b, &a)) in before.iter().zip(after).enumerate() {
            let want = if b <= 1e-4 || b >= GAUGE_TARGET_NORM { b } else { (b * 4.0).min(GAUGE_TARGET_NORM) };
            assert!(
                (a - want).abs() <= 1e-4 * want.max(1.0),
                "GPU {tag}[{i}]: before={b}, after={a}, want={want}"
            );
        }
    }

    gpu_model.fuse().unwrap();
    for (before_t, after_t) in fused_before.named_tensors().iter().zip(gpu_model.named_tensors()) {
        assert_eq!(before_t.name, after_t.name);
        let diff = max_abs_diff(&before_t.tensor, &after_t.tensor);
        assert!(diff < 1e-5, "GPU fused tensor `{}` diff {diff:.3e} >= 1e-5", before_t.name);
    }

    // Fused and F16 GPU models are safely skipped.
    assert_eq!(apply_floor_gauge_norm(&gpu_model).unwrap(), GaugeNormReport::default());
    let mut f16_gpu = frontier_v2_gauge_fixture(503);
    f16_gpu.to_device(dev).unwrap();
    f16_gpu.to_dtype(DType::F16).unwrap();
    assert_eq!(apply_floor_gauge_norm(&f16_gpu).unwrap(), GaugeNormReport::default());
}
