//! Deterministic analytic/mock tests and hardware-guarded live GPU tests for GPU auto-batch probing
//! (`folo_vision::train::auto_batch`) and its `Trainer` integration.

mod common;

use common::{base_auto_batch_req, cpu_tiny_train_cfg, gpu_dev, shapes_cfg, synth_train_data};
use folo_core::Device;
use folo_gpu::{MemoryBudget, MemoryLimits, MemoryUsage, PoolStats};
use folo_nn::Module;
use folo_nn::optim::OptimKind;
use folo_test_support::TestDir;
use folo_vision::loss::DistillConfig;
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::train::{
    AutoBatchRequest, BatchLimitFactor, DEFAULT_AUTO_BATCH_UTILIZATION, MAX_AUTO_BATCH_CLASSES,
    MAX_AUTO_BATCH_UTILIZATION, MIN_AUTO_BATCH_UTILIZATION, ResumeOverrides, TrainConfig, TrainData,
    TrainOptions, Trainer, auto_batch_plan, estimate_training_footprint, probe_batch_size,
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn budget(vram: Option<u64>, max_buf: u64, storage: u64) -> MemoryBudget {
    MemoryBudget::new(MemoryLimits::new(vram, max_buf, storage), MemoryUsage::default())
}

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

#[test]
fn analytic_param_count_matches_folo_model_across_all_scales_and_heads() {
    for scale in ["n", "s", "m", "l", "x"] {
        for (head, nc) in [(HeadMode::O2m, 80), (HeadMode::O2o, 4)] {
            let mut mconf = ModelConfig::new(scale, nc).unwrap();
            mconf.head = head.as_str().into();
            let model = FoloModel::new(mconf).unwrap();
            let fp = estimate_training_footprint(&AutoBatchRequest {
                num_classes: nc,
                head,
                ..base_auto_batch_req(&format!("folo-{scale}"))
            })
            .unwrap();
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
    let fp = |r: AutoBatchRequest| estimate_training_footprint(&r).unwrap();
    let base = base_auto_batch_req("folo-s");
    let (f32_fp, amp_fp) = (fp(base.clone()), fp(AutoBatchRequest { amp: true, ..base.clone() }));
    assert!(
        amp_fp.per_sample_bytes < f32_fp.per_sample_bytes
            && amp_fp.max_single_tensor_per_sample < f32_fp.max_single_tensor_per_sample
    );
    assert!(fp(AutoBatchRequest { ema: false, ..base.clone() }).fixed_bytes < f32_fp.fixed_bytes);
    assert!(
        fp(AutoBatchRequest { optimizer: OptimKind::Sgd, ..base.clone() }).fixed_bytes < f32_fp.fixed_bytes
    );
    assert!(
        f32_fp.fixed_bytes < fp(AutoBatchRequest { optimizer: OptimKind::AdamW, ..base.clone() }).fixed_bytes
    );

    let o2o = fp(AutoBatchRequest { head: HeadMode::O2o, ..base.clone() });
    assert!(o2o.model_params > f32_fp.model_params && o2o.per_sample_bytes > f32_fp.per_sample_bytes);
    let d_o2m = fp(AutoBatchRequest { teacher_arch: Some("folo-m".into()), ..base.clone() });
    let d_o2o =
        fp(AutoBatchRequest { teacher_arch: Some("folo-m".into()), teacher_head: HeadMode::O2o, ..base });
    assert!(
        d_o2m.fixed_bytes > f32_fp.fixed_bytes
            && d_o2o.fixed_bytes > d_o2m.fixed_bytes
            && d_o2m.per_sample_bytes > f32_fp.per_sample_bytes
            && d_o2m.max_single_tensor_per_sample >= f32_fp.max_single_tensor_per_sample
    );

    let tiny_big = AutoBatchRequest {
        teacher_arch: Some("folo-x".into()),
        teacher_head: HeadMode::O2o,
        ..base_auto_batch_req("folo-n")
    };
    let ts_fp = fp(tiny_big.clone());
    assert!(ts_fp.per_sample_bytes >= ts_fp.max_single_tensor_per_sample);
    let vram = ((ts_fp.fixed_bytes + ts_fp.per_sample_bytes) as f64 / 0.80).ceil() as u64 + 64 * MIB;
    let plan = auto_batch_plan(&tiny_big, &budget(Some(vram), 4 * GIB, 2 * GIB)).unwrap();
    assert!(plan.fits && plan.headroom.fits);
}

#[test]
fn auto_batch_plan_handles_vram_buffer_limits_reclaim_and_grad_accum_pairing() {
    let req = base_auto_batch_req("folo-n");
    let fp = estimate_training_footprint(&req).unwrap();
    let vram_for = |n: u64| {
        (((fp.fixed_bytes + n * fp.per_sample_bytes + fp.per_sample_bytes / 2) as f64) / 0.80).ceil() as u64
    };
    let ded_8 = vram_for(8);
    let tight_vram = budget(Some(ded_8), 4 * GIB, 2 * GIB);
    let hi_req = AutoBatchRequest { imgsz: 1280, ..base_auto_batch_req("folo-s") };
    let hi_fp = estimate_training_footprint(&hi_req).unwrap();
    let (s_limit, b_limit) =
        (4 * hi_fp.max_single_tensor_per_sample + 1024, 2 * hi_fp.max_single_tensor_per_sample + 1024);

    // Table-driven plan checks:
    // (req, budget, fits, chosen_batch, grad_accum, eff_batch, limiting_factor, exp_nominal, exp_val_batch).
    for (r, b, fits, chosen, ga, eff, lim, exp_nom, exp_val) in [
        (
            req.clone(),
            budget(Some(24 * GIB), 4 * GIB, 2 * GIB),
            true,
            64,
            1,
            64,
            BatchLimitFactor::RequestedBatch,
            None,
            None,
        ),
        (req.clone(), tight_vram, true, 8, 8, 64, BatchLimitFactor::VramBudget, Some(64), None),
        (
            AutoBatchRequest { requested_batch: 128, nominal_batch: 64, ..req.clone() },
            tight_vram,
            true,
            8,
            16,
            128,
            BatchLimitFactor::VramBudget,
            Some(128),
            None,
        ),
        (
            req.clone(),
            budget(Some(vram_for(43)), 4 * GIB, 2 * GIB),
            true,
            32,
            2,
            64,
            BatchLimitFactor::VramBudget,
            None,
            None,
        ),
        (
            hi_req.clone(),
            budget(Some(64 * GIB), 4 * GIB, s_limit),
            true,
            4,
            16,
            64,
            BatchLimitFactor::StorageBindingLimit,
            None,
            None,
        ),
        (
            hi_req.clone(),
            budget(Some(64 * GIB), b_limit, b_limit),
            true,
            2,
            32,
            64,
            BatchLimitFactor::MaxBufferSize,
            None,
            None,
        ),
        (
            req.clone(),
            budget(None, 4 * GIB, 2 * GIB),
            true,
            16,
            4,
            64,
            BatchLimitFactor::DeviceUnbounded,
            None,
            None,
        ),
        (
            AutoBatchRequest { max_batch: Some(8), ..req.clone() },
            budget(None, 4 * GIB, 2 * GIB),
            true,
            8,
            8,
            64,
            BatchLimitFactor::MaxBatchCap,
            None,
            None,
        ),
        (
            hi_req.clone(),
            budget(None, 4 * GIB, s_limit),
            true,
            4,
            16,
            64,
            BatchLimitFactor::StorageBindingLimit,
            None,
            None,
        ),
        (
            AutoBatchRequest { max_batch: Some(128), ..req.clone() },
            budget(Some(128 * GIB), 4 * GIB, 2 * GIB),
            true,
            128,
            1,
            128,
            BatchLimitFactor::MaxBatchCap,
            None,
            None,
        ),
        (
            req.clone(),
            budget(Some(64 * MIB), 64 * MIB, 64 * MIB),
            false,
            0,
            0,
            0,
            BatchLimitFactor::VramBudget,
            None,
            Some(0),
        ),
    ] {
        let p = auto_batch_plan(&r, &b).unwrap();
        assert_eq!(
            (p.fits, p.chosen_batch, p.grad_accum, p.effective_batch, p.limiting_factor),
            (fits, chosen, ga, eff, lim)
        );
        if let Some(nom) = exp_nom {
            assert_eq!(p.nominal_batch, nom);
        }
        if let Some(vb) = exp_val {
            assert_eq!(p.chosen_val_batch, vb);
        }
    }

    // Extra field checks: abundant val_batch/reclaim, non-divisor max_fit_batch, storage val_batch cap, reclaim & OOM summaries.
    let p_big = auto_batch_plan(&req, &budget(Some(24 * GIB), 4 * GIB, 2 * GIB)).unwrap();
    assert_eq!((p_big.chosen_val_batch, p_big.needs_reclaim), (128, false));
    assert_eq!(
        auto_batch_plan(&req, &budget(Some(vram_for(43)), 4 * GIB, 2 * GIB)).unwrap().max_fit_batch,
        Some(43)
    );
    assert!((1..=4).contains(
        &auto_batch_plan(&hi_req, &budget(Some(64 * GIB), 4 * GIB, s_limit)).unwrap().chosen_val_batch
    ));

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
    assert!(
        auto_batch_plan(&req, &budget(Some(64 * MIB), 64 * MIB, 64 * MIB))
            .unwrap()
            .summary_line()
            .contains("batch 1 does not fit")
    );
}

#[test]
fn amp_attention_softmax_wgrad_scratch_and_val_batch_respect_binding_limits() {
    let hi_res_amp = AutoBatchRequest {
        imgsz: 3840,
        amp: true,
        requested_batch: 2,
        nominal_batch: 4,
        ..base_auto_batch_req("folo-n")
    };
    let p = auto_batch_plan(&hi_res_amp, &budget(Some(48 * GIB), 4 * GIB, 2 * GIB)).unwrap();
    assert_eq!((p.fits, p.chosen_batch, p.limiting_factor), (true, 1, BatchLimitFactor::StorageBindingLimit));

    for (arch, imgsz, req_b, sb) in
        [("folo-x", 128, 8, 32 * MIB), ("folo-x", 128, 12, 45 * MIB), ("folo-n", 192, 56, 48 * MIB)]
    {
        let req = AutoBatchRequest {
            imgsz,
            requested_batch: req_b,
            nominal_batch: req_b,
            ..base_auto_batch_req(arch)
        };
        let p = auto_batch_plan(&req, &budget(Some(24 * GIB), 128 * MIB, sb)).unwrap();
        assert!(
            p.fits
                && p.headroom.fits
                && p.chosen_batch < req_b
                && p.limiting_factor == BatchLimitFactor::StorageBindingLimit
                && p.headroom.requested_bytes <= sb
        );
    }

    let b128 = budget(Some(24 * GIB), 256 * MIB, 128 * MIB);
    let p = auto_batch_plan(&base_auto_batch_req("folo-n"), &b128).unwrap();
    assert!(
        (p.fits, p.chosen_batch, p.grad_accum, p.effective_batch) == (true, 16, 4, 64)
            && p.chosen_val_batch <= 20
    );

    for bad_req in [
        AutoBatchRequest {
            imgsz: 1536,
            amp: true,
            requested_batch: 1,
            nominal_batch: 1,
            ..base_auto_batch_req("folo-x")
        },
        AutoBatchRequest {
            imgsz: 64,
            num_classes: 100_000,
            requested_batch: 1,
            nominal_batch: 1,
            ..base_auto_batch_req("folo-x")
        },
    ] {
        let p = auto_batch_plan(&bad_req, &b128).unwrap();
        assert_eq!(
            (p.fits, p.chosen_batch, p.chosen_val_batch, p.limiting_factor, p.headroom.fits),
            (false, 0, 0, BatchLimitFactor::StorageBindingLimit, false)
        );
    }

    let non_div =
        AutoBatchRequest { requested_batch: 24, nominal_batch: 64, ..base_auto_batch_req("folo-n") };
    let (p48, p24) = (
        auto_batch_plan(&non_div, &budget(Some(48 * GIB), 4 * GIB, 2 * GIB)).unwrap(),
        auto_batch_plan(&non_div, &budget(Some(24 * GIB), 4 * GIB, 2 * GIB)).unwrap(),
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
    let p = auto_batch_plan(&big_nbs_req, &budget(Some(1024 * GIB), 16 * GIB, 16 * GIB)).unwrap();
    assert_eq!((p.fits, p.chosen_batch, p.limiting_factor), (true, 1024, BatchLimitFactor::ConfigMaxBatch));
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
    let mut trainer = Trainer::new(
        auto_train_cfg("cpu"),
        tiny_data(),
        TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() },
    )
    .unwrap();
    assert!(trainer.config().batch == 2 && trainer.auto_batch_plan().is_none());
    let summary = trainer.run().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    let resumed = Trainer::resume(
        summary.last.unwrap(),
        tiny_data(),
        TrainOptions::default(),
        ResumeOverrides::default(),
    )
    .unwrap();
    assert!(resumed.config().batch == 2 && resumed.auto_batch_plan().is_none());
}

#[test]
fn gpu_probe_and_trainer_auto_batch_end_to_end() {
    let Some(dev) = gpu_dev() else { return };
    let req = AutoBatchRequest {
        imgsz: 128,
        num_classes: 2,
        requested_batch: 4,
        nominal_batch: 8,
        ..base_auto_batch_req("folo-n")
    };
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
    let mut trainer = Trainer::new(
        gpu_cfg,
        tiny_data(),
        TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() },
    )
    .unwrap();
    let t_plan = trainer.auto_batch_plan().cloned().expect("auto_batch_plan recorded on GPU");
    assert!(
        t_plan.fits
            && trainer.run_config().get("auto_batch").is_some()
            && (trainer.config().batch, trainer.config().val_batch)
                == (t_plan.chosen_batch, t_plan.chosen_val_batch)
    );

    let summary = trainer.run().unwrap();
    assert_eq!(summary.epochs_completed, 1);
    let resumed = Trainer::resume(
        summary.last.unwrap(),
        tiny_data(),
        TrainOptions::default(),
        ResumeOverrides::default(),
    )
    .unwrap();
    assert_eq!(
        (resumed.config().batch, resumed.config().val_batch, resumed.accumulate()),
        (t_plan.chosen_batch, t_plan.chosen_val_batch, t_plan.grad_accum)
    );
}
