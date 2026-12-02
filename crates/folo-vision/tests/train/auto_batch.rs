//! Deterministic analytic/mock tests and hardware-guarded live GPU tests for GPU auto-batch probing.

use crate::common::{
    base_auto_batch_req, cpu_tiny_train_cfg, gpu_dev, gpu_lock, mem_budget, shapes_cfg, synth_train_data,
};
use crate::resume;
use folo_core::Device;
use folo_gpu::{MemoryBudget, MemoryLimits, MemoryUsage, PoolStats};
use folo_nn::Module;
use folo_nn::optim::OptimKind;
use folo_test_support::TestDir;
use folo_vision::loss::DistillConfig;
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::train::{
    AutoBatchRequest, BatchLimitFactor, DEFAULT_AUTO_BATCH_UTILIZATION, MAX_AUTO_BATCH_CLASSES,
    MAX_AUTO_BATCH_UTILIZATION, MIN_AUTO_BATCH_UTILIZATION, TrainConfig, TrainData, TrainOptions, Trainer,
    auto_batch_plan, estimate_training_footprint, probe_batch_size,
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn tiny_data() -> TrainData {
    synth_train_data(&shapes_cfg(2, 2, 64, 7, &["circle", "square"]))
}

fn auto_train_cfg(device: &str) -> TrainConfig {
    TrainConfig {
        nbs: 4,
        device: device.into(),
        auto_batch: true,
        auto_batch_target: 0.80,
        ..cpu_tiny_train_cfg(1)
    }
}

fn req_with(arch: &str, f: impl FnOnce(&mut AutoBatchRequest)) -> AutoBatchRequest {
    let mut r = base_auto_batch_req(arch);
    f(&mut r);
    r
}

fn check_plan(
    r: &AutoBatchRequest,
    b: &MemoryBudget,
    want: (bool, usize, usize, usize, BatchLimitFactor),
    exp_nom: Option<usize>,
    exp_val: Option<usize>,
) -> folo_vision::train::AutoBatchPlan {
    let p = auto_batch_plan(r, b).unwrap();
    assert_eq!((p.fits, p.chosen_batch, p.grad_accum, p.effective_batch, p.limiting_factor), want);
    if let Some(nom) = exp_nom {
        assert_eq!(p.nominal_batch, nom);
    }
    if let Some(vb) = exp_val {
        assert_eq!(p.chosen_val_batch, vb);
    }
    p
}

#[test]
fn analytic_param_count_matches_folo_model_across_all_scales_and_heads() {
    for scale in ["n", "s", "m", "l", "x"] {
        for (head, nc) in [(HeadMode::O2m, 80), (HeadMode::O2o, 4)] {
            let mut mconf = ModelConfig::new(scale, nc).unwrap();
            mconf.head = head.as_str().into();
            let model = FoloModel::new(mconf).unwrap();
            let r = req_with(&format!("folo-{scale}"), |r| (r.num_classes, r.head) = (nc, head));
            let fp = estimate_training_footprint(&r).unwrap();
            assert_eq!(fp.model_params, model.num_parameters(), "folo-{scale} {head:?} nc={nc}");
            assert!(
                fp.fixed_bytes > (fp.model_params as u64) * 4
                    && fp.per_sample_bytes >= fp.max_single_tensor_per_sample
                    && fp.max_single_tensor_per_sample > 0
            );
        }
    }
}

#[test]
fn footprint_scales_monotonically_with_amp_ema_optimizer_o2o_and_teacher() {
    let fp = |f: fn(&mut AutoBatchRequest)| estimate_training_footprint(&req_with("folo-s", f)).unwrap();
    let f32_fp = fp(|_| {});
    let amp_fp = fp(|r| r.amp = true);
    assert!(
        amp_fp.per_sample_bytes < f32_fp.per_sample_bytes
            && amp_fp.max_single_tensor_per_sample < f32_fp.max_single_tensor_per_sample
    );
    assert!(fp(|r| r.ema = false).fixed_bytes < f32_fp.fixed_bytes);
    assert!(fp(|r| r.optimizer = OptimKind::Sgd).fixed_bytes < f32_fp.fixed_bytes);
    assert!(f32_fp.fixed_bytes < fp(|r| r.optimizer = OptimKind::AdamW).fixed_bytes);

    let o2o = fp(|r| r.head = HeadMode::O2o);
    assert!(o2o.model_params > f32_fp.model_params && o2o.per_sample_bytes > f32_fp.per_sample_bytes);
    let d_o2m = fp(|r| r.teacher_arch = Some("folo-m".into()));
    let d_o2o = fp(|r| {
        r.teacher_arch = Some("folo-m".into());
        r.teacher_head = HeadMode::O2o;
    });
    assert!(
        d_o2m.fixed_bytes > f32_fp.fixed_bytes
            && d_o2o.fixed_bytes > d_o2m.fixed_bytes
            && d_o2m.per_sample_bytes > f32_fp.per_sample_bytes
            && d_o2m.max_single_tensor_per_sample >= f32_fp.max_single_tensor_per_sample
    );

    let tiny_big = req_with("folo-n", |r| {
        r.teacher_arch = Some("folo-x".into());
        r.teacher_head = HeadMode::O2o;
    });
    let ts_fp = estimate_training_footprint(&tiny_big).unwrap();
    assert!(ts_fp.per_sample_bytes >= ts_fp.max_single_tensor_per_sample);
    let vram = ((ts_fp.fixed_bytes + ts_fp.per_sample_bytes) as f64 / 0.80).ceil() as u64 + 64 * MIB;
    let plan = auto_batch_plan(&tiny_big, &mem_budget(Some(vram), 4 * GIB, 2 * GIB)).unwrap();
    assert!(plan.fits && plan.headroom.fits);
}

#[test]
fn auto_batch_plan_handles_vram_buffer_limits_reclaim_and_grad_accum_pairing() {
    use BatchLimitFactor as L;
    let req = base_auto_batch_req("folo-n");
    let fp = estimate_training_footprint(&req).unwrap();
    let vram_for = |n: u64| {
        (((fp.fixed_bytes + n * fp.per_sample_bytes + fp.per_sample_bytes / 2) as f64) / 0.80).ceil() as u64
    };
    let ded_8 = vram_for(8);
    let tight = mem_budget(Some(ded_8), 4 * GIB, 2 * GIB);
    let hi = req_with("folo-s", |r| r.imgsz = 1280);
    let hi_fp = estimate_training_footprint(&hi).unwrap();
    let (s_lim, b_lim) =
        (4 * hi_fp.max_single_tensor_per_sample + 1024, 2 * hi_fp.max_single_tensor_per_sample + 1024);

    let p_big = check_plan(
        &req,
        &mem_budget(Some(24 * GIB), 4 * GIB, 2 * GIB),
        (true, 64, 1, 64, L::RequestedBatch),
        None,
        None,
    );
    assert_eq!((p_big.chosen_val_batch, p_big.needs_reclaim), (128, false));
    check_plan(&req, &tight, (true, 8, 8, 64, L::VramBudget), Some(64), None);
    let req128 = AutoBatchRequest { requested_batch: 128, nominal_batch: 64, ..req.clone() };
    check_plan(&req128, &tight, (true, 8, 16, 128, L::VramBudget), Some(128), None);
    let p43 = check_plan(
        &req,
        &mem_budget(Some(vram_for(43)), 4 * GIB, 2 * GIB),
        (true, 32, 2, 64, L::VramBudget),
        None,
        None,
    );
    assert_eq!(p43.max_fit_batch, Some(43));
    let p_hi_s = check_plan(
        &hi,
        &mem_budget(Some(64 * GIB), 4 * GIB, s_lim),
        (true, 4, 16, 64, L::StorageBindingLimit),
        None,
        None,
    );
    assert!((1..=4).contains(&p_hi_s.chosen_val_batch));
    check_plan(
        &hi,
        &mem_budget(Some(64 * GIB), b_lim, b_lim),
        (true, 2, 32, 64, L::MaxBufferSize),
        None,
        None,
    );
    check_plan(&req, &mem_budget(None, 4 * GIB, 2 * GIB), (true, 16, 4, 64, L::DeviceUnbounded), None, None);
    check_plan(
        &AutoBatchRequest { max_batch: Some(8), ..req.clone() },
        &mem_budget(None, 4 * GIB, 2 * GIB),
        (true, 8, 8, 64, L::MaxBatchCap),
        None,
        None,
    );
    check_plan(&hi, &mem_budget(None, 4 * GIB, s_lim), (true, 4, 16, 64, L::StorageBindingLimit), None, None);
    check_plan(
        &AutoBatchRequest { max_batch: Some(128), ..req.clone() },
        &mem_budget(Some(128 * GIB), 4 * GIB, 2 * GIB),
        (true, 128, 1, 128, L::MaxBatchCap),
        None,
        None,
    );
    let p_oom = check_plan(
        &req,
        &mem_budget(Some(64 * MIB), 64 * MIB, 64 * MIB),
        (false, 0, 0, 0, L::VramBudget),
        None,
        Some(0),
    );
    assert!(p_oom.summary_line().contains("batch 1 does not fit"));

    let cached = ded_8 / 2;
    let reclaim = MemoryBudget::new(
        MemoryLimits::new(Some(ded_8), 4 * GIB, 2 * GIB),
        MemoryUsage::from_pool(PoolStats {
            cached_bytes: cached,
            peak_held_bytes: cached,
            ..Default::default()
        }),
    );
    let p_rec = auto_batch_plan(&req, &reclaim).unwrap();
    assert!(
        p_rec.fits
            && p_rec.chosen_batch == 8
            && p_rec.needs_reclaim
            && p_rec.reclaimable_bytes == cached
            && p_rec.summary_line().contains("reclaiming")
    );
}

#[test]
fn amp_attention_softmax_wgrad_scratch_and_val_batch_respect_binding_limits() {
    use BatchLimitFactor as L;
    let hi_amp = req_with("folo-n", |r| {
        (r.imgsz, r.amp, r.requested_batch, r.nominal_batch) = (3840, true, 2, 4);
    });
    let p = auto_batch_plan(&hi_amp, &mem_budget(Some(48 * GIB), 4 * GIB, 2 * GIB)).unwrap();
    assert_eq!((p.fits, p.chosen_batch, p.limiting_factor), (true, 1, L::StorageBindingLimit));

    for (arch, imgsz, req_b, sb) in
        [("folo-x", 128, 8, 32 * MIB), ("folo-x", 128, 12, 45 * MIB), ("folo-n", 192, 56, 48 * MIB)]
    {
        let r = req_with(arch, |r| (r.imgsz, r.requested_batch, r.nominal_batch) = (imgsz, req_b, req_b));
        let p = auto_batch_plan(&r, &mem_budget(Some(24 * GIB), 128 * MIB, sb)).unwrap();
        assert!(
            p.fits
                && p.headroom.fits
                && p.chosen_batch < req_b
                && p.limiting_factor == L::StorageBindingLimit
                && p.headroom.requested_bytes <= sb
        );
    }

    let b128 = mem_budget(Some(24 * GIB), 256 * MIB, 128 * MIB);
    let p = auto_batch_plan(&base_auto_batch_req("folo-n"), &b128).unwrap();
    assert!(
        (p.fits, p.chosen_batch, p.grad_accum, p.effective_batch) == (true, 16, 4, 64)
            && p.chosen_val_batch <= 20
    );

    for bad_req in [
        req_with("folo-x", |r| (r.imgsz, r.amp, r.requested_batch, r.nominal_batch) = (1536, true, 1, 1)),
        req_with("folo-x", |r| {
            (r.imgsz, r.num_classes, r.requested_batch, r.nominal_batch) = (64, 100_000, 1, 1)
        }),
    ] {
        let p = auto_batch_plan(&bad_req, &b128).unwrap();
        assert_eq!(
            (p.fits, p.chosen_batch, p.chosen_val_batch, p.limiting_factor, p.headroom.fits),
            (false, 0, 0, L::StorageBindingLimit, false)
        );
    }

    let non_div = req_with("folo-n", |r| (r.requested_batch, r.nominal_batch) = (24, 64));
    let (p48, p24) = (
        auto_batch_plan(&non_div, &mem_budget(Some(48 * GIB), 4 * GIB, 2 * GIB)).unwrap(),
        auto_batch_plan(&non_div, &mem_budget(Some(24 * GIB), 4 * GIB, 2 * GIB)).unwrap(),
    );
    assert_eq!(
        (p48.fits, p48.target_effective_batch, p48.chosen_batch, p48.grad_accum, p48.effective_batch),
        (true, 72, 72, 1, 72)
    );
    assert_eq!((p24.fits, p24.chosen_batch, p24.grad_accum, p24.effective_batch), (true, 36, 2, 72));

    let big_nbs_req = AutoBatchRequest::from_train_config(
        &TrainConfig { arch: "folo-n".into(), batch: 16, nbs: 2048, ..TrainConfig::default() },
        80,
        5000,
        None,
        None,
        None,
    )
    .unwrap();
    let p = auto_batch_plan(&big_nbs_req, &mem_budget(Some(1024 * GIB), 16 * GIB, 16 * GIB)).unwrap();
    assert_eq!((p.fits, p.chosen_batch, p.limiting_factor), (true, 1024, L::ConfigMaxBatch));
}

#[test]
fn validation_and_config_serde_backwards_compatibility() {
    let base = base_auto_batch_req("folo-n");
    for bad in [
        AutoBatchRequest { arch: "folo-z".into(), ..base.clone() },
        AutoBatchRequest { imgsz: 100, ..base.clone() },
        AutoBatchRequest { num_classes: 0, ..base.clone() },
        AutoBatchRequest { num_classes: MAX_AUTO_BATCH_CLASSES + 1, ..base.clone() },
        AutoBatchRequest { num_classes: usize::MAX, ..base.clone() },
        AutoBatchRequest { requested_batch: 0, ..base.clone() },
        AutoBatchRequest { nominal_batch: 0, ..base.clone() },
        AutoBatchRequest { target_utilization: MIN_AUTO_BATCH_UTILIZATION - 0.01, ..base.clone() },
        AutoBatchRequest { target_utilization: MAX_AUTO_BATCH_UTILIZATION + 0.01, ..base.clone() },
        AutoBatchRequest { target_utilization: f64::NAN, ..base.clone() },
        AutoBatchRequest { max_batch: Some(0), ..base.clone() },
        AutoBatchRequest { val_batch: 4097, ..base.clone() },
        AutoBatchRequest { teacher_arch: Some("folo-q".into()), ..base },
    ] {
        assert!(estimate_training_footprint(&bad).is_err(), "{bad:?}");
    }
    let legacy: TrainConfig = serde_json::from_str(r#"{"arch":"folo-n","epochs":10}"#).unwrap();
    assert!(!legacy.auto_batch && (legacy.auto_batch_target - DEFAULT_AUTO_BATCH_UTILIZATION).abs() < 1e-12);
    for t in [0.1, 0.99, f64::NAN] {
        assert!(TrainConfig { auto_batch_target: t, ..TrainConfig::default() }.validate().is_err());
    }
}

#[test]
fn cpu_probe_returns_none_and_trainer_runs_and_resumes_cleanly() {
    assert!(probe_batch_size(Device::Cpu, &base_auto_batch_req("folo-n")).unwrap().is_none());
    let dir = TestDir::new("auto-batch-cpu");
    let opts = TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() };
    let mut trainer = Trainer::new(auto_train_cfg("cpu"), tiny_data(), opts).unwrap();
    assert!(trainer.config().batch == 2 && trainer.auto_batch_plan().is_none());
    let summary = trainer.run().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    let resumed = resume(summary.last.unwrap(), tiny_data(), TrainOptions::default());
    assert!(resumed.config().batch == 2 && resumed.auto_batch_plan().is_none());
}

#[test]
fn gpu_probe_and_trainer_auto_batch_end_to_end() {
    let _lock = gpu_lock();
    let Some(dev) = gpu_dev() else { return };
    let req =
        req_with("folo-n", |r| (r.imgsz, r.num_classes, r.requested_batch, r.nominal_batch) = (128, 2, 4, 8));
    let plan = probe_batch_size(dev, &req).unwrap().expect("GPU context present");
    assert!(
        plan.fits
            && plan.chosen_batch >= 1
            && plan.chosen_val_batch >= 1
            && plan.grad_accum >= 1
            && plan.single_buffer_limit_bytes > 0
            && plan.per_sample_bytes > 0
    );

    let gpu_cfg = auto_train_cfg(&dev.to_string());
    let err = Trainer::new(
        TrainConfig { distill: Some(DistillConfig::new("nonexistent-teacher-file.folo")), ..gpu_cfg.clone() },
        tiny_data(),
        TrainOptions::default(),
    )
    .err()
    .unwrap();
    assert!(err.to_string().contains("distill.teacher"), "{err}");

    let dir = TestDir::new("auto-batch-gpu");
    let opts = TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() };
    let mut trainer = Trainer::new(gpu_cfg, tiny_data(), opts).unwrap();
    let t_plan = trainer.auto_batch_plan().cloned().expect("auto_batch_plan recorded on GPU");
    assert!(
        t_plan.fits
            && trainer.run_config().get("auto_batch").is_some()
            && (trainer.config().batch, trainer.config().val_batch)
                == (t_plan.chosen_batch, t_plan.chosen_val_batch)
    );

    let summary = trainer.run().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    let resumed = resume(summary.last.unwrap(), tiny_data(), TrainOptions::default());
    assert_eq!(
        (resumed.config().batch, resumed.config().val_batch, resumed.accumulate()),
        (t_plan.chosen_batch, t_plan.chosen_val_batch, t_plan.grad_accum)
    );
}
