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
use folo_vision::FoloV2Config;
use folo_vision::loss::{DistillAdapters, DistillConfig};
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

#[test]
fn analytic_footprint_auto_batch_plans_limits_and_validation() {
    use BatchLimitFactor as L;

    // Param count matches FoloModel across all scales & heads
    for scale in ["n", "s", "m", "l", "x"] {
        for (head, nc) in [(HeadMode::O2m, 80), (HeadMode::O2o, 4)] {
            let mut mconf = ModelConfig::new(scale, nc).unwrap();
            mconf.head = head.as_str().into();
            let model = FoloModel::new(mconf).unwrap();
            let fp = estimate_training_footprint(&req_with(&format!("folo-{scale}"), |r| {
                (r.num_classes, r.head) = (nc, head)
            }))
            .unwrap();
            assert_eq!(fp.model_params, model.num_parameters(), "folo-{scale} {head:?}");
            assert!(
                fp.fixed_bytes > (fp.model_params as u64) * 4
                    && fp.per_sample_bytes >= fp.max_single_tensor_per_sample
            );
        }
    }

    // Monotonicity with AMP, EMA, optimizer, O2O, and teacher
    let fp = |f: fn(&mut AutoBatchRequest)| estimate_training_footprint(&req_with("folo-s", f)).unwrap();
    let f32_fp = fp(|_| {});
    assert!(fp(|r| r.amp = true).per_sample_bytes < f32_fp.per_sample_bytes);
    assert!(fp(|r| r.ema = false).fixed_bytes < f32_fp.fixed_bytes);
    assert!(fp(|r| r.optimizer = OptimKind::Sgd).fixed_bytes < f32_fp.fixed_bytes);
    assert!(f32_fp.fixed_bytes < fp(|r| r.optimizer = OptimKind::AdamW).fixed_bytes);
    assert!(fp(|r| r.head = HeadMode::O2o).per_sample_bytes > f32_fp.per_sample_bytes);
    let d_o2m = fp(|r| r.teacher_arch = Some("folo-m".into()));
    let d_o2o = fp(|r| {
        r.teacher_arch = Some("folo-m".into());
        r.teacher_head = HeadMode::O2o;
    });
    assert!(d_o2o.fixed_bytes > d_o2m.fixed_bytes && d_o2m.per_sample_bytes > f32_fp.per_sample_bytes);

    // CWD distillation adds adapter fixed bytes and pyramid/F32 working memory, and propagates from TrainConfig.
    let mut teacher = req_with("folo2-n", |r| {
        r.teacher_arch = Some("folo2-l".into());
        r.amp = true;
    });
    let no_cwd = estimate_training_footprint(&teacher).unwrap();
    teacher.distill_cwd = true;
    let with_cwd = estimate_training_footprint(&teacher).unwrap();
    assert!(
        with_cwd.fixed_bytes > no_cwd.fixed_bytes
            && with_cwd.per_sample_bytes > no_cwd.per_sample_bytes
            && with_cwd.max_single_tensor_per_sample >= no_cwd.max_single_tensor_per_sample
    );
    for (gain, expected) in [(1.0, true), (0.0, false)] {
        let distill = DistillConfig { cwd_gain: gain, ..DistillConfig::new("t.folo") };
        let cfg = TrainConfig { distill: Some(distill), ..TrainConfig::for_arch("folo2-n") };
        let req =
            AutoBatchRequest::from_train_config(&cfg, 80, 1000, Some("folo2-l".into()), None, None).unwrap();
        assert_eq!(req.distill_cwd, expected, "cwd_gain={gain}");
    }

    // Standalone VFM P5 and dual-scale P4+P5 distillation add adapter fixed bytes & working memory without a teacher.
    let vfm = |p5, p4| {
        let req = req_with("folo2-l", |r| {
            r.amp = true;
            r.distill_vfm_channels = p5;
            r.distill_vfm_p4_channels = p4;
        });
        estimate_training_footprint(&req).unwrap()
    };
    let no_vfm = vfm(None, None);
    let with_vfm = vfm(Some(384), None);
    let with_vfm_p4 = vfm(None, Some(384));
    let with_vfm_dual = vfm(Some(384), Some(384));
    assert!(with_vfm.fixed_bytes > no_vfm.fixed_bytes && with_vfm.per_sample_bytes > no_vfm.per_sample_bytes);
    assert!(
        with_vfm_p4.fixed_bytes > no_vfm.fixed_bytes
            && with_vfm_p4.per_sample_bytes > with_vfm.per_sample_bytes
            && with_vfm_dual.fixed_bytes > with_vfm.fixed_bytes
            && with_vfm_dual.per_sample_bytes > with_vfm_p4.per_sample_bytes
    );

    let extra = |p3, rel| {
        estimate_training_footprint(&req_with("folo2-l", |r| {
            r.amp = true;
            r.distill_vfm_p3_channels = p3;
            r.distill_vfm_rel_channels = rel;
        }))
        .unwrap()
    };
    let p3 = extra(Some(384), None);
    let rel = extra(None, Some(384));
    assert!(p3.per_sample_bytes > with_vfm_p4.per_sample_bytes && p3.fixed_bytes > no_vfm.fixed_bytes);
    assert!(rel.per_sample_bytes > no_vfm.per_sample_bytes && rel.fixed_bytes == no_vfm.fixed_bytes);

    // AuxBackboneHead adds training-only fixed + per-sample memory without changing model_params (v1 & v2).
    for arch in ["folo2-n", "folo-n"] {
        let no_aux = estimate_training_footprint(&req_with(arch, |r| r.amp = true)).unwrap();
        let with_aux = estimate_training_footprint(&req_with(arch, |r| {
            r.amp = true;
            r.aux_head = true;
        }))
        .unwrap();
        assert_eq!(with_aux.model_params, no_aux.model_params, "{arch}");
        assert!(
            with_aux.fixed_bytes > no_aux.fixed_bytes && with_aux.per_sample_bytes > no_aux.per_sample_bytes,
            "{arch}"
        );
    }
    let mut aux_tcfg = TrainConfig::for_arch("folo2-n");
    assert!(!AutoBatchRequest::from_train_config(&aux_tcfg, 80, 1000, None, None, None).unwrap().aux_head);
    aux_tcfg.aux_head_gain = 0.3;
    assert!(AutoBatchRequest::from_train_config(&aux_tcfg, 80, 1000, None, None, None).unwrap().aux_head);

    // Table-driven plan cases: VRAM, storage binding, max buffer, unbounded, max_batch cap, OOM, reclaim, AMP high-res, non-divisible nbs
    let req = base_auto_batch_req("folo-n");
    let nfp = estimate_training_footprint(&req).unwrap();
    let vram_for = |n: u64| {
        (((nfp.fixed_bytes + n * nfp.per_sample_bytes + nfp.per_sample_bytes / 2) as f64) / 0.80).ceil()
            as u64
    };
    let ded_8 = vram_for(8);
    let tight = mem_budget(Some(ded_8), 4 * GIB, 2 * GIB);
    let hi = req_with("folo-s", |r| r.imgsz = 1280);
    let hi_fp = estimate_training_footprint(&hi).unwrap();
    let (s_lim, b_lim) =
        (4 * hi_fp.max_single_tensor_per_sample + 1024, 2 * hi_fp.max_single_tensor_per_sample + 1024);

    for (r, b, want) in [
        (req.clone(), mem_budget(Some(24 * GIB), 4 * GIB, 2 * GIB), (true, 64, 1, 64, L::RequestedBatch)),
        (req.clone(), tight, (true, 8, 8, 64, L::VramBudget)),
        (
            AutoBatchRequest { requested_batch: 128, nominal_batch: 64, ..req.clone() },
            tight,
            (true, 8, 16, 128, L::VramBudget),
        ),
        (req.clone(), mem_budget(Some(vram_for(43)), 4 * GIB, 2 * GIB), (true, 32, 2, 64, L::VramBudget)),
        (hi.clone(), mem_budget(Some(64 * GIB), 4 * GIB, s_lim), (true, 4, 16, 64, L::StorageBindingLimit)),
        (hi.clone(), mem_budget(Some(64 * GIB), b_lim, b_lim), (true, 2, 32, 64, L::MaxBufferSize)),
        (req.clone(), mem_budget(None, 4 * GIB, 2 * GIB), (true, 16, 4, 64, L::DeviceUnbounded)),
        (
            AutoBatchRequest { max_batch: Some(8), ..req.clone() },
            mem_budget(None, 4 * GIB, 2 * GIB),
            (true, 8, 8, 64, L::MaxBatchCap),
        ),
        (req.clone(), mem_budget(Some(64 * MIB), 64 * MIB, 64 * MIB), (false, 0, 0, 0, L::VramBudget)),
        (
            req_with("folo-n", |r| (r.imgsz, r.amp, r.requested_batch, r.nominal_batch) = (3840, true, 2, 4)),
            mem_budget(Some(48 * GIB), 4 * GIB, 2 * GIB),
            (true, 1, 4, 4, L::StorageBindingLimit),
        ),
        (
            req_with("folo-n", |r| (r.requested_batch, r.nominal_batch) = (24, 64)),
            mem_budget(Some(48 * GIB), 4 * GIB, 2 * GIB),
            (true, 72, 1, 72, L::RequestedBatch),
        ),
    ] {
        let p = auto_batch_plan(&r, &b).unwrap();
        assert_eq!((p.fits, p.chosen_batch, p.grad_accum, p.effective_batch, p.limiting_factor), want);
    }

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
            && p_rec.summary_line().contains("reclaiming")
    );

    let b128 = mem_budget(Some(24 * GIB), 256 * MIB, 128 * MIB);
    for bad_req in [
        req_with("folo-x", |r| (r.imgsz, r.amp, r.requested_batch, r.nominal_batch) = (1536, true, 1, 1)),
        req_with("folo-x", |r| {
            (r.imgsz, r.num_classes, r.requested_batch, r.nominal_batch) = (64, 100_000, 1, 1)
        }),
    ] {
        let p = auto_batch_plan(&bad_req, &b128).unwrap();
        assert!(!p.fits && p.limiting_factor == L::StorageBindingLimit);
    }
    let big_nbs = AutoBatchRequest::from_train_config(
        &TrainConfig { arch: "folo-n".into(), batch: 16, nbs: 2048, ..Default::default() },
        80,
        5000,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        auto_batch_plan(&big_nbs, &mem_budget(Some(1024 * GIB), 16 * GIB, 16 * GIB)).unwrap().limiting_factor,
        L::ConfigMaxBatch
    );

    // Validation & legacy config serde
    for bad in [
        AutoBatchRequest { arch: "folo-z".into(), ..req.clone() },
        AutoBatchRequest { imgsz: 100, ..req.clone() },
        AutoBatchRequest { num_classes: 0, ..req.clone() },
        AutoBatchRequest { num_classes: MAX_AUTO_BATCH_CLASSES + 1, ..req.clone() },
        AutoBatchRequest { requested_batch: 0, ..req.clone() },
        AutoBatchRequest { target_utilization: MIN_AUTO_BATCH_UTILIZATION - 0.01, ..req.clone() },
        AutoBatchRequest { target_utilization: MAX_AUTO_BATCH_UTILIZATION + 0.01, ..req.clone() },
        AutoBatchRequest { target_utilization: f64::NAN, ..req.clone() },
        AutoBatchRequest { max_batch: Some(0), ..req.clone() },
        AutoBatchRequest { distill_vfm_channels: Some(0), ..req.clone() },
        AutoBatchRequest { distill_vfm_p4_channels: Some(0), ..req.clone() },
        AutoBatchRequest { distill_vfm_p3_channels: Some(0), ..req.clone() },
        AutoBatchRequest { distill_vfm_rel_channels: Some(0), ..req.clone() },
        AutoBatchRequest { val_batch: 4097, ..req.clone() },
        AutoBatchRequest { teacher_arch: Some("folo-q".into()), ..req },
    ] {
        assert!(estimate_training_footprint(&bad).is_err());
    }
    let legacy: TrainConfig = serde_json::from_str(r#"{"arch":"folo-n","epochs":10}"#).unwrap();
    assert!(!legacy.auto_batch && (legacy.auto_batch_target - DEFAULT_AUTO_BATCH_UTILIZATION).abs() < 1e-12);
    assert!(
        [0.1, 0.99, f64::NAN]
            .iter()
            .all(|&t| TrainConfig { auto_batch_target: t, ..Default::default() }.validate().is_err())
    );
}

#[test]
fn cross_kd_matching_widths_only_add_tail_work_and_can_reduce_batch() {
    // Spec 3 Nano and Small share (32, 64), including their Plus variants.
    let mut cfg =
        TrainConfig { distill: Some(DistillConfig::new("teacher.folo")), ..TrainConfig::for_arch("folo2-n") };
    let request = |cfg: &TrainConfig| {
        AutoBatchRequest::from_train_config(cfg, 80, 8, Some("folo2-s".into()), None, None).unwrap()
    };
    let off = request(&cfg);
    let legacy = serde_json::to_value(&off).unwrap();
    assert!(legacy.get("distill_cross_kd").is_none() && legacy.get("cross_kd_teacher_config").is_none());
    assert_eq!(serde_json::from_value::<AutoBatchRequest>(legacy).unwrap(), off);
    cfg.distill.as_mut().unwrap().cross_kd_gain = 0.5;
    let on = request(&cfg);
    assert_eq!(on, off.clone().with_distill_cross_kd(true));
    let base = estimate_training_footprint(&off).unwrap();
    let cross = estimate_training_footprint(&on).unwrap();
    assert_eq!(base.fixed_bytes, cross.fixed_bytes);
    assert_eq!(base.model_params, cross.model_params);
    assert!(cross.per_sample_bytes > base.per_sample_bytes);

    let peak =
        auto_batch_plan(&off, &mem_budget(Some(32 * GIB), 4 * GIB, 2 * GIB)).unwrap().estimated_peak_bytes;
    let tight = mem_budget(Some(peak * 5 / 4 + 1), 4 * GIB, 2 * GIB);
    assert_eq!(auto_batch_plan(&off, &tight).unwrap().chosen_batch, 8);
    let plan = auto_batch_plan(&on, &tight).unwrap();
    assert!(plan.fits && plan.chosen_batch < 8);
    assert_eq!(plan.limiting_factor, BatchLimitFactor::VramBudget);
    assert_eq!(plan.effective_batch, cfg.nbs);
}

#[test]
fn cross_kd_adapters_follow_student_taps_and_only_replay_the_frozen_tail() {
    let teacher = FoloV2Config::new("x", 80)
        .unwrap()
        .with_spec(3)
        .with_fdr_loops(2)
        .with_fdr_cls_ctx(true)
        .with_iou_head(true)
        .with_head(HeadMode::O2o)
        .to_model_config()
        .unwrap();
    for (arch, widths) in [("folo-n", (24, 80)), ("folo2-s", (32, 64)), ("folo2-l", (64, 128))] {
        let mut cfg = TrainConfig::for_arch(arch);
        cfg.compact_box = (arch == "folo-n").then_some(true);
        let mut req =
            AutoBatchRequest::from_train_config(&cfg, 80, 1000, Some("folo2-x".into()), None, None).unwrap();
        if cfg.is_v2() {
            req = req.with_model_config(
                FoloV2Config::new(cfg.scale().unwrap(), 80)
                    .unwrap()
                    .with_plus(true)
                    .to_model_config()
                    .unwrap(),
            );
        }
        // Large differs in class width alone. Both triples must still be trainable.
        let adapters = DistillAdapters::from_seed(None, Some((widths, (64, 160))), 42).unwrap().unwrap();
        let params = adapters.num_parameters() as u64;
        let delta = |r: &AutoBatchRequest| {
            let base = estimate_training_footprint(r).unwrap();
            let cross = estimate_training_footprint(&r.clone().with_distill_cross_kd(true)).unwrap();
            assert_eq!(cross.model_params, base.model_params);
            (cross.fixed_bytes - base.fixed_bytes, cross.per_sample_bytes - base.per_sample_bytes)
        };
        req.optimizer = OptimKind::AdamW;
        let plain = delta(&req);
        req = req.with_teacher_config(teacher.clone()).with_distill_cwd(true);
        assert_eq!(delta(&req), plain);
        assert_eq!(plain.0, params * 16 * 5 / 4); // weights, gradients, two moments, pool overhead
        req.amp = true;
        let amp = delta(&req);
        assert!(amp.1 > 0 && amp.1 < plain.1);
        req.imgsz /= 2;
        assert_eq!(delta(&req), (amp.0, amp.1 / 4));
        req.optimizer = OptimKind::Sgd;
        assert_eq!(delta(&req).0, params * (12 + 2) * 5 / 4); // SGD plus cached F16 parameters
    }
}

#[test]
fn cross_kd_primary_alone_supplies_the_forward_and_tail_shapes() {
    let primary = ModelConfig::new_v2("s", 80).unwrap();
    let mut req = base_auto_batch_req("folo2-n");
    for params in [None, Some(50_000_000)] {
        req.teacher_params = params;
        let mut standalone = req.clone();
        standalone.cross_kd_teacher_config = Some(primary.clone());
        assert_eq!(
            estimate_training_footprint(&standalone).unwrap(),
            estimate_training_footprint(&req).unwrap()
        );
        let explicit = req.clone().with_teacher_config(primary.clone());
        let base = estimate_training_footprint(&explicit).unwrap();
        let cross = estimate_training_footprint(&standalone.with_distill_cross_kd(true)).unwrap();
        assert_eq!(cross, estimate_training_footprint(&explicit.with_distill_cross_kd(true)).unwrap());
        // 640px, F32, equal tap widths. Per anchor count 5 tap/tail maps, 5 logit/loss
        // buffers and one GT verification weight, plus the planner's 25% pool allowance.
        let floats = 5 * (32 + 64) + 5 * (4 * 16 + 80) + 1;
        assert_eq!(cross.per_sample_bytes - base.per_sample_bytes, 8400 * floats * 4 * 5 / 4);
    }
}

#[test]
fn cross_kd_uses_primary_teacher_even_when_the_largest_is_v1() {
    let mut req = base_auto_batch_req("folo2-n").with_distill_cross_kd(true);
    req.teacher_params = Some(50_000_000);
    assert!(estimate_training_footprint(&req).is_err());
    req.teacher_arch = Some("folo-x".into());
    assert!(estimate_training_footprint(&req).is_err());
    req.cross_kd_teacher_config = Some(ModelConfig::new_v2("s", 80).unwrap());
    let on = estimate_training_footprint(&req).unwrap();
    let off = estimate_training_footprint(&req.with_distill_cross_kd(false)).unwrap();
    assert_eq!(on.fixed_bytes, off.fixed_bytes);
    assert!(on.per_sample_bytes > off.per_sample_bytes);
}

#[test]
fn cpu_and_gpu_auto_batch_probe_and_trainer_resume_e2e() {
    assert!(probe_batch_size(Device::Cpu, &base_auto_batch_req("folo-n")).unwrap().is_none());
    let dir = TestDir::new("auto-batch-cpu");
    let mut tr = Trainer::new(
        auto_train_cfg("cpu"),
        tiny_data(),
        TrainOptions { run_dir: Some(dir.to_path_buf()), ..Default::default() },
    )
    .unwrap();
    assert!(tr.config().batch == 2 && tr.auto_batch_plan().is_none());
    let sum = tr.run().unwrap();
    assert_eq!(resume(sum.last.unwrap(), tiny_data(), TrainOptions::default()).config().batch, 2);

    let _lock = gpu_lock();
    let Some(dev) = gpu_dev() else { return };
    let plan = probe_batch_size(
        dev,
        &req_with("folo-n", |r| {
            (r.imgsz, r.num_classes, r.requested_batch, r.nominal_batch) = (128, 2, 4, 8)
        }),
    )
    .unwrap()
    .expect("GPU context");
    assert!(plan.fits && plan.chosen_batch >= 1 && plan.per_sample_bytes > 0);

    let gpu_cfg = auto_train_cfg(&dev.to_string());
    let missing =
        TrainConfig { distill: Some(DistillConfig::new("nonexistent-teacher.folo")), ..gpu_cfg.clone() };
    let err = Trainer::new(missing, tiny_data(), TrainOptions::default()).err().expect("missing teacher");
    assert!(err.to_string().contains("distill.teacher"), "{err}");
    let gdir = TestDir::new("auto-batch-gpu");
    let mut gtr = Trainer::new(
        gpu_cfg,
        tiny_data(),
        TrainOptions { run_dir: Some(gdir.to_path_buf()), ..Default::default() },
    )
    .unwrap();
    let tp = gtr.auto_batch_plan().cloned().expect("auto_batch_plan");
    assert!(
        tp.fits
            && gtr.run_config().get("auto_batch").is_some()
            && (gtr.config().batch, gtr.config().val_batch) == (tp.chosen_batch, tp.chosen_val_batch)
    );
    let gsum = gtr.run().unwrap();
    let gr = resume(gsum.last.unwrap(), tiny_data(), TrainOptions::default());
    assert_eq!(
        (gr.config().batch, gr.config().val_batch, gr.accumulate()),
        (tp.chosen_batch, tp.chosen_val_batch, tp.grad_accum)
    );
}

#[test]
fn fdr_edge_sample_footprint_accounts_for_o2m_and_o2o_activations() {
    let fp = |head: HeadMode, edge: bool| {
        let mut cfg = TrainConfig::for_arch("folo2-n");
        cfg.head = head;
        cfg.amp = false;
        cfg.v2_fdr_loops = Some(1);
        cfg.v2_fdr_edge_sample = Some(edge);
        let mc = FoloV2Config::new("n", 80)
            .unwrap()
            .with_head(head)
            .with_fdr_loops(1)
            .with_fdr_edge_sample(edge)
            .to_model_config()
            .unwrap();
        let req = AutoBatchRequest::from_train_config(&cfg, 80, 1000, None, None, None)
            .unwrap()
            .with_model_config(mc);
        estimate_training_footprint(&req).unwrap()
    };
    let (o2m_off, o2m_on) = (fp(HeadMode::O2m, false), fp(HeadMode::O2m, true));
    let (o2o_off, o2o_on) = (fp(HeadMode::O2o, false), fp(HeadMode::O2o, true));
    assert_eq!(o2m_on.model_params - o2m_off.model_params, 1_280);
    assert_eq!(o2o_on.model_params - o2o_off.model_params, 1_280);
    // c_edge=8, 4*c_edge=32, c_box=32 -> 72 ch/anchor * 8400 anchors * 4B * 5/4 pool allowance.
    let want_o2m_delta = 8400 * 72 * 4 * 5 / 4;
    assert_eq!(o2m_on.per_sample_bytes - o2m_off.per_sample_bytes, want_o2m_delta);
    assert_eq!(o2o_on.per_sample_bytes - o2o_off.per_sample_bytes, 2 * want_o2m_delta);
}
