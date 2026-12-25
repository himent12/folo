//! Dense distillation in the trainer (docs/MODEL.md §8.9) on a micro run.

use std::path::Path;

use crate::common::{
    StopAfter, log_messages, module_bits, run_and_assert_resume_bit_exact,
    run_and_assert_resume_bit_exact_with, save_v2_iou_seed_checkpoint, shapes_cfg, synth_train_data,
    train_opts, weights_hash,
};
use crate::resume;
use folo_data::AugmentConfig;
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
use folo_vision::{DistillConfig, TrainConfig, TrainData, TrainOptions, Trainer};

/// Exact weights hash of one epoch of [`micro`] without a teacher, derived on origin/main at 1436ad68 with AVX2+FMA.
const NO_TEACHER_HASHES: &[(&str, u64)] =
    &[("x86_64-windows-msvc", 0x350c_83fc_7129_2041), ("x86_64-linux-gnu", 0x2128_e27a_015f_8e8e)];

fn data() -> TrainData {
    synth_train_data(&shapes_cfg(8, 2, 64, 3, &["circle", "square"]))
}
fn micro(epochs: u32) -> TrainConfig {
    TrainConfig {
        epochs,
        batch: 4,
        nbs: 4,
        imgsz: 64,
        device: "cpu".into(),
        optimizer: OptimizerChoice::Adamw,
        lr0: 0.002,
        momentum: 0.9,
        warmup_epochs: 0.0,
        workers: 2,
        augment: AugmentConfig::none(),
        ..TrainConfig::default()
    }
}
fn micro_v2(epochs: u32) -> TrainConfig {
    TrainConfig { arch: "folo2-n".into(), ..micro(epochs) }
}
fn target() -> String {
    let env = if cfg!(target_env = "msvc") {
        "msvc"
    } else if cfg!(target_env = "gnu") {
        "gnu"
    } else if cfg!(target_env = "musl") {
        "musl"
    } else {
        "other"
    };
    format!("{}-{}-{env}", std::env::consts::ARCH, std::env::consts::OS)
}
fn avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}
fn teacher_classes(nc: usize) -> Vec<String> {
    (0..nc).map(|c| ["circle", "square", "star"][c].to_string()).collect()
}
fn teacher_file(dir: &TestDir, nc: usize, seed: u64) -> String {
    let mut m = folo_vision::FoloModel::with_rng(
        folo_nn::io::ModelConfig::new("n", nc).unwrap(),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes(teacher_classes(nc)).unwrap();
    let path = dir.join(format!("teacher-{nc}-{seed}.folo"));
    m.save(&path).unwrap();
    path.to_string_lossy().into_owned()
}
fn v2_teacher_file(dir: &TestDir, nc: usize, seed: u64, head: HeadMode, iou_head: bool) -> String {
    let mut m = FoloV2Model::with_rng(
        FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes(teacher_classes(nc)).unwrap();
    let path = dir.join(format!("teacher-v2-{nc}-{seed}-{}-{iou_head}.folo", head.as_str()));
    m.save(&path).unwrap();
    path.to_string_lossy().into_owned()
}
fn with_teacher(cfg: TrainConfig, teacher: &str) -> TrainConfig {
    TrainConfig { distill: Some(DistillConfig::new(teacher)), ..cfg }
}
fn train(cfg: TrainConfig) -> (u64, Vec<String>) {
    let (opts, log) = train_opts(None);
    let mut t = Trainer::new(cfg, data(), opts).unwrap();
    t.run().unwrap();
    (weights_hash(&t), log_messages(&log))
}

#[test]
fn distill_no_teacher_baseline_determinism_resume_and_validation() {
    // 1. No-teacher baseline matches frozen AVX2+FMA hash
    let run_plain = || {
        let mut t = Trainer::new(micro(1), data(), TrainOptions::default()).unwrap();
        t.run().unwrap();
        (weights_hash(&t), t)
    };
    let ((plain, t0), (plain2, _)) = (run_plain(), run_plain());
    assert_eq!(plain, plain2);
    if let Some(&(_, want)) = NO_TEACHER_HASHES.iter().find(|(k, _)| *k == target()).filter(|_| avx2_fma()) {
        assert_eq!(plain, want, "{plain:#018x} diverged from origin/main ({want:#018x})");
    }
    assert!(serde_json::to_value(t0.config()).unwrap().get("distill").is_none());

    // 2. Deterministic v1 distillation (O2M + O2O)
    let dir = TestDir::new("distill-v1");
    let teacher = teacher_file(&dir, 2, 7);
    let with = with_teacher(micro(1), &teacher);
    let (a, log) = train(with.clone());
    assert!(
        a == train(with).0
            && a != plain
            && log.iter().any(|l| l.contains("distilling from") && l.contains("temperature 4"))
    );
    assert!(log.iter().any(|l| l.starts_with("epoch 1: distillation cls") && l.contains("over 2 batches")));
    let o2o = with_teacher(TrainConfig { head: HeadMode::O2o, ..micro(1) }, &teacher);
    let (o, _) = train(o2o.clone());
    assert!(o == train(o2o).0 && o != a && o != plain);

    // 3. Bit-exact resume + turning distillation on at resume + missing teacher error
    let (dir_a, dir_b) = (dir.join("a"), dir.join("b"));
    let (_, log_b2) = run_and_assert_resume_bit_exact(
        with_teacher(micro(2), &teacher),
        &data(),
        &dir_a,
        &dir_b,
        "distill resume",
    );
    assert!(log_messages(&log_b2).iter().any(|l| l.contains("distilling from")));
    let stored = folo_nn::io::ModelFile::open(dir_b.join("weights/last.folo"))
        .unwrap()
        .checkpoint()
        .unwrap()
        .train
        .clone();
    assert_eq!(
        (stored["distill"]["teacher"].as_str(), stored["distill"]["dfl_gain"].as_f64()),
        (Some(teacher.as_str()), Some(1.5))
    );

    let run_on = dir.join("on");
    Trainer::new(
        micro(2),
        data(),
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&run_on)).0 },
    )
    .unwrap()
    .run()
    .unwrap();
    let ckpt = run_on.join("weights/last.folo");
    let saved = std::fs::read(&ckpt).unwrap();
    let mut r_plain = resume(&ckpt, data(), train_opts(None).0);
    r_plain.run().unwrap();
    std::fs::write(&ckpt, &saved).unwrap();
    let (opts_on, log_on) = train_opts(Some(&run_on));
    let mut r_on = Trainer::resume(
        &ckpt,
        data(),
        opts_on,
        ResumeOverrides { distill: Some(DistillConfig::new(&teacher)), ..Default::default() },
    )
    .unwrap();
    r_on.run().unwrap();
    assert!(
        weights_hash(&r_on) != weights_hash(&r_plain)
            && log_messages(&log_on).iter().any(|l| l.starts_with("epoch 2: distillation cls"))
    );

    // 4. Validation errors + refusing own checkpoint
    let three = teacher_file(&dir, 3, 9);
    let missing = dir.join("nowhere.folo").to_string_lossy().into_owned();
    let set = |d: DistillConfig| TrainConfig { distill: Some(d), ..micro(1) };
    for (cfg, needle) in [
        (with_teacher(micro(1), &three), "nc 3"),
        (with_teacher(micro(1), &missing), "does not exist"),
        (set(DistillConfig { temperature: 0.0, ..DistillConfig::new(&teacher) }), "distill.temperature"),
        (set(DistillConfig { dfl_gain: -1.0, ..DistillConfig::new(&teacher) }), "distill.dfl_gain"),
    ] {
        assert!(
            Trainer::new(cfg, data(), TrainOptions::default()).err().unwrap().to_string().contains(needle)
        );
    }
    let own_dir = dir.join("own");
    std::fs::create_dir_all(own_dir.join("weights")).unwrap();
    std::fs::copy(&teacher, own_dir.join("weights/last.folo")).unwrap();
    let own = |p: &Path| {
        Trainer::new(with_teacher(micro(1), &p.to_string_lossy()), data(), train_opts(Some(&own_dir)).0)
    };
    assert!(
        own(&own_dir.join("weights/last.folo"))
            .err()
            .unwrap()
            .to_string()
            .contains("this run's own checkpoint")
    );
    std::fs::remove_file(&teacher).unwrap();
    assert!(
        Trainer::resume(
            dir_a.join("weights/last.folo"),
            data(),
            train_opts(None).0,
            ResumeOverrides::default()
        )
        .err()
        .unwrap()
        .to_string()
        .contains("does not exist")
    );
}

#[test]
fn folo2_distillation_cross_family_iou_head_context_and_resume() {
    let dir = TestDir::new("distill-v2");
    let (v2_t, v1_t) = (v2_teacher_file(&dir, 2, 17, HeadMode::O2m, false), teacher_file(&dir, 2, 19));

    let (v2_plain, _) = train(micro_v2(1));
    let (h_v2_v2, log) = train(with_teacher(micro_v2(1), &v2_t));
    assert!(
        h_v2_v2 == train(with_teacher(micro_v2(1), &v2_t)).0
            && h_v2_v2 != v2_plain
            && log.iter().any(|l| l.contains("folo2-n"))
    );
    let (h_o2o, _) = train(with_teacher(TrainConfig { head: HeadMode::O2o, ..micro_v2(1) }, &v2_t));
    let (h_12, _) = train(with_teacher(micro_v2(1), &v1_t));
    let (h_21, _) = train(with_teacher(micro(1), &v2_t));
    assert!(h_o2o != h_v2_v2 && h_12 != v2_plain && h_12 != h_v2_v2 && h_21 != train(micro(1)).0);
    let bad_v2 = v2_teacher_file(&dir, 3, 21, HeadMode::O2m, false);
    assert!(
        Trainer::new(with_teacher(micro_v2(1), &bad_v2), data(), TrainOptions::default())
            .err()
            .unwrap()
            .to_string()
            .contains("nc 3")
    );

    // v2 iou_head + BCKD/GT-verify + bit-exact resume
    let (iou_t, ckpt_seed) = (v2_teacher_file(&dir, 2, 29, HeadMode::O2o, true), dir.join("iou-seed.folo"));
    save_v2_iou_seed_checkpoint(&ckpt_seed, &micro_v2(1), &data());
    let run_iou = |over: ResumeOverrides| {
        let mut t = Trainer::resume(&ckpt_seed, data(), TrainOptions::default(), over).unwrap();
        assert!(t.model_v2().unwrap().config().iou_head);
        t.run().unwrap();
        weights_hash(&t)
    };
    let h_no_kd = run_iou(ResumeOverrides::default());
    let h_kd = run_iou(ResumeOverrides { distill: Some(DistillConfig::new(&iou_t)), ..Default::default() });
    let mut ctx_d = DistillConfig::new(&iou_t);
    (ctx_d.bckd_gamma, ctx_d.gt_verify) = (0.5, true);
    let h_ctx = run_iou(ResumeOverrides { distill: Some(ctx_d), ..Default::default() });
    assert!(h_kd != h_no_kd && h_ctx != h_kd);
    let (_, log_b2) = run_and_assert_resume_bit_exact(
        with_teacher(micro_v2(2), &iou_t),
        &data(),
        &dir.join("a"),
        &dir.join("b"),
        "folo2 distill resume",
    );
    assert!(log_messages(&log_b2).iter().any(|l| l.contains("distilling from")));
}

fn v2_teacher_scale_file(dir: &TestDir, scale: &str, nc: usize, seed: u64) -> String {
    let mut m =
        FoloV2Model::with_rng(FoloV2Config::new(scale, nc).unwrap(), &mut folo_core::rng::Rng::seed(seed))
            .unwrap();
    m.set_classes(teacher_classes(nc)).unwrap();
    m.fuse().unwrap();
    let path = dir.join(format!("teacher-v2-{scale}-{nc}-{seed}.folo"));
    m.save(&path).unwrap();
    path.to_string_lossy().into_owned()
}

#[test]
fn folo2_cwd_and_cross_scale_cross_kd_resume_and_zero_export_cost() {
    use folo_nn::Module;
    use folo_nn::io::{FloatDType, FoloFile, ModelFile};

    let dir = TestDir::new("distill-cwd-cross");
    // Flagship large teacher (`folo2-l`: c_box=64, c_cls=128, neck=[256, 512, 512])
    // distilling into nano student (`folo2-n`: c_box=32, c_cls=64, neck=[64, 128, 192]).
    let teacher_l = v2_teacher_scale_file(&dir, "l", 2, 101);
    let tiny_data = synth_train_data(&shapes_cfg(2, 1, 64, 13, &["circle", "square"]));
    let mut distill = DistillConfig::new(&teacher_l);
    distill.cwd_gain = 0.75;
    distill.cwd_temperature = 3.5;
    distill.cross_kd_gain = 0.5;
    let cfg = TrainConfig { batch: 2, nbs: 2, workers: 0, distill: Some(distill), ..micro_v2(2) };

    // Baseline student param count and zero-adapter inference export check.
    let baseline_n = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    let baseline_params = baseline_n.num_parameters();
    let mut baseline_fused = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    baseline_fused.fuse().unwrap();
    let baseline_fused_params = baseline_fused.num_parameters();

    let init_adapter_bits = std::cell::RefCell::new(Vec::new());
    let init_student_bits = std::cell::RefCell::new(Vec::new());
    let (dir_a, dir_b) = (dir.join("a"), dir.join("b"));
    let (log_a, log_b2) = run_and_assert_resume_bit_exact_with(
        cfg.clone(),
        &tiny_data,
        &dir_a,
        &dir_b,
        "folo2-l -> folo2-n CWD + cross-scale CrossKD",
        |t| {
            let ad = t.distill_adapters().expect("CWD + cross-scale CrossKD adapters attached");
            assert!(ad.has_cwd() && ad.has_cross_kd());
            // Optimizer groups contain both model and adapter params (weights -> decay, biases -> bias).
            let opt_names: Vec<&str> =
                t.param_groups().iter().flat_map(|g| g.params.iter().map(|(n, _)| n.as_str())).collect();
            for (name, _) in ad.named_parameters() {
                assert!(opt_names.contains(&name.as_str()), "missing adapter param {name} in optimizer");
            }
            // EMA never tracks distill_adapter.* tensors.
            if let Some(ema) = t.ema_detector() {
                assert!(!ema.named_tensors().iter().any(|nt| nt.name.starts_with("distill_adapter.")));
            }
            *init_adapter_bits.borrow_mut() = module_bits(ad);
            *init_student_bits.borrow_mut() = module_bits(t.detector());
        },
        |resumed| {
            let ad = resumed.distill_adapters().expect("resumed trainer keeps adapters");
            assert!(ad.has_cwd() && ad.has_cross_kd());
            // Adapters actually updated during epoch 1 (non-zero gradients flowed into them!).
            assert_ne!(
                module_bits(ad),
                *init_adapter_bits.borrow(),
                "adapter weights must update during training"
            );
            assert_ne!(
                module_bits(resumed.detector()),
                *init_student_bits.borrow(),
                "student weights must update"
            );
        },
    );

    let msgs_a = log_messages(&log_a);
    assert!(
        msgs_a
            .iter()
            .any(|l| l.contains("cwd_gain 0.75 (T=3.5)") && l.contains("cross_kd_gain 0.5 (1x1 adapted)"))
    );
    assert!(msgs_a.iter().any(|l| l.starts_with("epoch 1: distillation cls") && l.contains("cwd ")));
    assert!(
        log_messages(&log_b2)
            .iter()
            .any(|l| l.starts_with("epoch 2: distillation cls") && l.contains("cwd "))
    );

    // Checkpoint persists distill_adapter.* tensors, NEVER ema.distill_adapter.*.
    let ckpt = dir_a.join("weights/last.folo");
    let ckpt_file = ModelFile::open(&ckpt).unwrap();
    let ckpt_names: Vec<&str> = ckpt_file.tensor_infos().iter().map(|i| i.name.as_str()).collect();
    assert!(ckpt_names.iter().any(|n| n.starts_with("distill_adapter.cwd.")));
    assert!(ckpt_names.iter().any(|n| n.starts_with("distill_adapter.cross_box.")));
    assert!(ckpt_names.iter().any(|n| n.starts_with("distill_adapter.cross_cls.")));
    assert!(!ckpt_names.iter().any(|n| n.starts_with("ema.distill_adapter.")));

    // Exported inference `.folo` (fused and unfused) has ZERO distill_adapter tensors and identical param count.
    let direct_det = folo_vision::model::Detector::open(&ckpt).unwrap();
    assert_eq!(direct_det.num_parameters(), baseline_params);
    let fused_out = dir.join("exported-fused.folo");
    direct_det.as_v2().unwrap().export(&fused_out, FloatDType::F32).unwrap();
    let unfused_out = dir.join("exported-unfused.folo");
    FoloFile::open(&ckpt).unwrap().export(&unfused_out, FloatDType::F32, false).unwrap();
    for (name, path, want_params) in [
        ("exported-fused.folo", &fused_out, baseline_fused_params),
        ("exported-unfused.folo", &unfused_out, baseline_params),
    ] {
        let ef = ModelFile::open(path).unwrap();
        assert!(
            !ef.tensor_infos().iter().any(|i| i.name.contains("distill_adapter")),
            "{name} must contain ZERO distill_adapter tensors"
        );
        let det = folo_vision::model::Detector::open(path).unwrap();
        assert_eq!(det.num_parameters(), want_params, "{name} parameter count mismatch");
    }
}

#[test]
fn multi_teacher_ensemble_training_and_cwd_resume_override() {
    let dir = TestDir::new("distill-ensemble");
    let t1 = v2_teacher_scale_file(&dir, "n", 2, 201);
    let t2 = v2_teacher_scale_file(&dir, "s", 2, 202);
    let ens_spec = format!("{t1},{t2}");

    let (h1, _) = train(with_teacher(micro_v2(1), &t1));
    let (h2, _) = train(with_teacher(micro_v2(1), &t2));
    let mut ens_d = DistillConfig::new(&ens_spec);
    ens_d.cwd_gain = 0.5;
    let ens_cfg = TrainConfig { distill: Some(ens_d), ..micro_v2(1) };
    let (h_ens_a, log_ens) = train(ens_cfg.clone());
    let (h_ens_b, _) = train(ens_cfg);
    assert_eq!(h_ens_a, h_ens_b, "multi-teacher ensemble training must be deterministic");
    assert_ne!(h_ens_a, h1);
    assert_ne!(h_ens_a, h2);
    assert!(log_ens.iter().any(|l| l.contains("2-teacher ensemble")));
    assert!(log_ens.iter().any(|l| l.contains("CWD target primary teacher 0")));

    // Turning CWD + CrossKD ON at resume from a non-distilled checkpoint attaches adapters cleanly.
    let run_dir = dir.join("resume-enable-cwd");
    Trainer::new(
        micro_v2(2),
        data(),
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&run_dir)).0 },
    )
    .unwrap()
    .run()
    .unwrap();
    let ckpt = run_dir.join("weights/last.folo");
    let mut ov = DistillConfig::new(&t2);
    ov.cwd_gain = 0.5;
    ov.cross_kd_gain = 0.25;
    let (opts, log) = train_opts(Some(&run_dir));
    let mut resumed =
        Trainer::resume(&ckpt, data(), opts, ResumeOverrides { distill: Some(ov), ..Default::default() })
            .unwrap();
    assert!(resumed.distill_adapters().is_some_and(|a| a.has_cwd() && !a.has_cross_kd()));
    let summary = resumed.run().unwrap();
    assert_eq!(summary.epochs_completed, 2);
    assert!(
        log_messages(&log).iter().any(|l| l.starts_with("epoch 2: distillation cls") && l.contains("cwd "))
    );
}

fn write_tiny_vfm_bank(dir: &Path, grid_h: usize, grid_w: usize, channels: usize, files: &[String]) {
    std::fs::create_dir_all(dir).unwrap();
    let elems = grid_h * grid_w * channels;
    let record_bytes = 4 + elems;
    let scale = 1.0f32 / 64.0;
    let mut bin = Vec::with_capacity(files.len() * record_bytes);
    for (slot, _) in files.iter().enumerate() {
        bin.extend_from_slice(&scale.to_le_bytes());
        for gy in 0..grid_h {
            for gx in 0..grid_w {
                for c in 0..channels {
                    let v = (((slot + 1) * 7 + gy * 13 + gx * 19 + c * 29) % 101) as f32 / 100.0 - 0.5;
                    let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    bin.push(q as u8);
                }
            }
        }
    }
    let meta = serde_json::json!({
        "version": 1,
        "model": "vit_large_patch14_reg4_dinov2.lvd142m",
        "license": "Apache-2.0",
        "grid_h": grid_h,
        "grid_w": grid_w,
        "channels": channels,
        "dtype": "i8",
        "layout": "hwc",
        "count": files.len(),
        "record_bytes": record_bytes,
        "files": files,
    });
    std::fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    std::fs::write(dir.join("features.bin"), bin).unwrap();
}

#[test]
fn folo2_vfm_standalone_and_combined_kd_resume_and_zero_export_cost() {
    use folo_data::{Dataset, ImageFormat, Split};
    use folo_nn::Module;
    use folo_nn::io::{FloatDType, FoloFile, ModelFile};

    let dir = TestDir::new("distill-vfm");
    let ds_dir = dir.join("yolo-ds");
    folo_data::synthetic::write_yolo(
        &shapes_cfg(4, 2, 64, 31, &["circle", "square"]),
        &ds_dir,
        ImageFormat::Png,
    )
    .unwrap();
    let loaded = folo_data::open(&ds_dir).unwrap();
    let train_split = std::sync::Arc::new(loaded.split(Split::Train).clone());
    let val_split = std::sync::Arc::new(loaded.split(Split::Val).clone());
    let disk_data = TrainData { train: train_split.clone(), val: val_split, classes: loaded.classes.clone() };

    // Populate a `.fvfm` bank covering 3 of the 4 train images (1 intentionally missing -> mask == 0).
    let files: Vec<String> = (0..train_split.len().saturating_sub(1))
        .map(|i| train_split.image_path(i).unwrap().file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(files.len(), 3);
    let vfm_dir = dir.join("vfm_bank");
    write_tiny_vfm_bank(&vfm_dir, 4, 4, 12, &files);
    let vfm_spec = vfm_dir.to_string_lossy().into_owned();

    // Baseline student param count (unfused & fused).
    let baseline_n = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    let baseline_params = baseline_n.num_parameters();
    let mut baseline_fused = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    baseline_fused.fuse().unwrap();
    let baseline_fused_params = baseline_fused.num_parameters();

    // 1. Standalone VFM KD WITHOUT a detector teacher (`teacher == ""`): bit-exact resume + adapter updates.
    let vfm_cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        workers: 2,
        distill: Some(DistillConfig::new_vfm(vfm_spec.clone(), 1.0)),
        ..micro_v2(2)
    };
    let init_ad = std::cell::RefCell::new(Vec::new());
    let init_stu = std::cell::RefCell::new(Vec::new());
    let (dir_a, dir_b) = (dir.join("vfm-a"), dir.join("vfm-b"));
    let (log_a, log_b2) = run_and_assert_resume_bit_exact_with(
        vfm_cfg.clone(),
        &disk_data,
        &dir_a,
        &dir_b,
        "standalone VFM P5 KD",
        |t| {
            let ad = t.distill_adapters().expect("vfm_p5 adapter attached");
            assert!(ad.has_vfm() && !ad.has_cwd() && !ad.has_cross_kd());
            let opt_names: Vec<&str> =
                t.param_groups().iter().flat_map(|g| g.params.iter().map(|(n, _)| n.as_str())).collect();
            for (name, _) in ad.named_parameters() {
                assert!(opt_names.contains(&name.as_str()), "missing {name} in optimizer");
            }
            if let Some(ema) = t.ema_detector() {
                assert!(!ema.named_tensors().iter().any(|nt| nt.name.starts_with("distill_adapter.")));
            }
            *init_ad.borrow_mut() = module_bits(ad);
            *init_stu.borrow_mut() = module_bits(t.detector());
        },
        |resumed| {
            let ad = resumed.distill_adapters().expect("resumed trainer keeps vfm_p5 adapter");
            assert!(ad.has_vfm() && !ad.has_cwd() && !ad.has_cross_kd());
            assert_ne!(module_bits(ad), *init_ad.borrow(), "vfm_p5 adapter weights must update");
            assert_ne!(module_bits(resumed.detector()), *init_stu.borrow(), "student weights must update");
        },
    );
    let msgs_a = log_messages(&log_a);
    assert!(
        msgs_a.iter().any(
            |l| l.contains("VFM dense feature distillation") && l.contains("matched 3/4 training images")
        )
    );
    assert!(msgs_a.iter().any(|l| l.starts_with("epoch 1: distillation vfm ") && !l.contains(" cls ")));
    assert!(log_messages(&log_b2).iter().any(|l| l.starts_with("epoch 2: distillation vfm ")));

    // Checkpoint persists `distill_adapter.vfm_p5.*` and NEVER `ema.distill_adapter.*`; exports strip it completely.
    let ckpt = dir_a.join("weights/last.folo");
    let ckpt_file = ModelFile::open(&ckpt).unwrap();
    let ckpt_names: Vec<&str> = ckpt_file.tensor_infos().iter().map(|i| i.name.as_str()).collect();
    assert!(ckpt_names.contains(&"distill_adapter.vfm_p5.weight"));
    assert!(ckpt_names.contains(&"distill_adapter.vfm_p5.bias"));
    assert!(!ckpt_names.iter().any(|n| n.starts_with("ema.distill_adapter.")));

    let direct_det = folo_vision::model::Detector::open(&ckpt).unwrap();
    assert_eq!(direct_det.num_parameters(), baseline_params);
    let probe = folo_core::Tensor::randn([1, 3, 64, 64], 0.0, 1.0, &mut folo_core::rng::Rng::seed(99));
    let ref_det = folo_vision::model::Detector::open(&ckpt).unwrap();
    ref_det.set_training(false);
    let ref_out = ref_det.forward(&probe).unwrap();

    let fused_out = dir.join("vfm-exported-fused.folo");
    direct_det.as_v2().unwrap().export(&fused_out, FloatDType::F32).unwrap();
    let unfused_out = dir.join("vfm-exported-unfused.folo");
    FoloFile::open(&ckpt).unwrap().export(&unfused_out, FloatDType::F32, false).unwrap();
    for (name, path, want_params) in [
        ("vfm-exported-fused.folo", &fused_out, baseline_fused_params),
        ("vfm-exported-unfused.folo", &unfused_out, baseline_params),
    ] {
        let ef = ModelFile::open(path).unwrap();
        assert!(!ef.tensor_infos().iter().any(|i| i.name.contains("distill_adapter")), "{name}");
        let det = folo_vision::model::Detector::open(path).unwrap();
        assert_eq!(det.num_parameters(), want_params, "{name}");
        det.set_training(false);
        let out = det.forward(&probe).unwrap();
        let a = ref_out.head.cls_raw.to_vec::<f32>().unwrap();
        let b = out.head.cls_raw.to_vec::<f32>().unwrap();
        let max_d = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "{name}: exported inference output diverged ({max_d})");
    }

    // 2. Standalone VFM with MuSGD differs from no-distill baseline.
    let plain_musgd_cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        workers: 0,
        optimizer: OptimizerChoice::Musgd,
        lr0: 0.01,
        ..micro_v2(1)
    };
    let vfm_musgd_cfg = TrainConfig {
        distill: Some(DistillConfig::new_vfm(vfm_spec.clone(), 1.0)),
        ..plain_musgd_cfg.clone()
    };
    let mut t_plain = Trainer::new(plain_musgd_cfg, disk_data.clone(), TrainOptions::default()).unwrap();
    t_plain.run().unwrap();
    let mut t_vfm_m = Trainer::new(vfm_musgd_cfg, disk_data.clone(), TrainOptions::default()).unwrap();
    t_vfm_m.run().unwrap();
    assert_ne!(weights_hash(&t_plain), weights_hash(&t_vfm_m));

    // 3. Combined `--teacher` (CWD) + `--vfm-dir` (VFM P5) training & bit-exact resume.
    let teacher_s = v2_teacher_scale_file(&dir, "s", 2, 303);
    let mut comb_d = DistillConfig::new(&teacher_s);
    comb_d.cwd_gain = 0.5;
    comb_d.vfm_dir = Some(vfm_spec.clone());
    comb_d.vfm_gain = 1.0;
    let comb_cfg = TrainConfig { batch: 2, nbs: 2, workers: 0, distill: Some(comb_d), ..micro_v2(2) };
    let (log_comb, _) = run_and_assert_resume_bit_exact_with(
        comb_cfg,
        &disk_data,
        &dir.join("comb-a"),
        &dir.join("comb-b"),
        "combined CWD + VFM P5 KD",
        |t| {
            let ad = t.distill_adapters().expect("cwd + vfm adapters attached");
            assert!(ad.has_cwd() && ad.has_vfm());
        },
        |_| {},
    );
    let comb_msgs = log_messages(&log_comb);
    assert!(
        comb_msgs
            .iter()
            .any(|l| l.starts_with("epoch 1: distillation cls") && l.contains("cwd ") && l.contains("vfm "))
    );

    // 4. Enabling standalone VFM on resume from a non-distilled checkpoint via `ResumeOverrides::distill`.
    let res_dir = dir.join("resume-enable-vfm");
    Trainer::new(
        TrainConfig { batch: 2, nbs: 2, workers: 0, ..micro_v2(2) },
        disk_data.clone(),
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&res_dir)).0 },
    )
    .unwrap()
    .run()
    .unwrap();
    let (opts_r, log_r) = train_opts(Some(&res_dir));
    let mut resumed = Trainer::resume(
        res_dir.join("weights/last.folo"),
        disk_data,
        opts_r,
        ResumeOverrides { distill: Some(DistillConfig::new_vfm(vfm_spec, 0.8)), ..Default::default() },
    )
    .unwrap();
    assert!(resumed.distill_adapters().is_some_and(|a| a.has_vfm() && !a.has_cwd()));
    let summary = resumed.run().unwrap();
    assert_eq!(summary.epochs_completed, 2);
    assert!(log_messages(&log_r).iter().any(|l| l.starts_with("epoch 2: distillation vfm ")));
}

#[test]
fn folo2_iou_head_distillation_validation_training_and_multi_teacher() {
    let dir = TestDir::new("distill-iou-head");
    let t_iou1 = v2_teacher_file(&dir, 2, 301, HeadMode::O2m, true);
    let t_iou2 = v2_teacher_file(&dir, 2, 302, HeadMode::O2m, true);
    let t_no_iou = v2_teacher_file(&dir, 2, 303, HeadMode::O2m, false);

    // 1. Fail closed when student lacks v2_iou_head=true (both v1 and v2 students) or teacher lacks iou_head.
    let mut d_iou = DistillConfig::new(&t_iou1);
    d_iou.iou_gain = 1.0;
    for bad_cfg in [
        TrainConfig { distill: Some(d_iou.clone()), ..micro(1) },
        TrainConfig { distill: Some(d_iou.clone()), ..micro_v2(1) },
    ] {
        let msg = Trainer::new(bad_cfg, data(), TrainOptions::default()).err().unwrap().to_string();
        assert!(msg.contains("distill.iou_gain") && msg.contains("v2_iou_head"), "got: {msg}");
    }
    let student_iou = |epochs: u32, distill: DistillConfig| TrainConfig {
        v2_iou_head: Some(true),
        distill: Some(distill),
        ..micro_v2(epochs)
    };
    for bad_teacher in [&t_no_iou, &format!("{t_no_iou},{t_no_iou}")] {
        let mut d_bad = DistillConfig::new(bad_teacher);
        d_bad.iou_gain = 1.0;
        let msg =
            Trainer::new(student_iou(1, d_bad), data(), TrainOptions::default()).err().unwrap().to_string();
        assert!(msg.contains("distill.iou_gain") && msg.contains("iou_head"), "got: {msg}");
    }

    // 2. End-to-end single-teacher training: deterministic, differs from iou_gain == 0.0, logs iou term.
    let (h_zero, log_zero) = train(student_iou(1, DistillConfig::new(&t_iou1)));
    assert!(!log_zero.iter().any(|l| l.contains("iou_gain")));
    assert!(!log_zero.iter().any(|l| l.starts_with("epoch 1: distillation") && l.contains(" iou ")));

    let (h_iou, log_iou) = train(student_iou(1, d_iou.clone()));
    assert_eq!(h_iou, train(student_iou(1, d_iou.clone())).0);
    assert_ne!(h_iou, h_zero, "distill.iou_gain > 0 must update student weights differently from 0.0");
    assert!(log_iou.iter().any(|l| l.contains("iou_gain 1")));
    assert!(log_iou.iter().any(|l| l.starts_with("epoch 1: distillation cls") && l.contains(" iou ")));

    // 3. Bit-exact resume with distill.iou_gain > 0.
    let (_, log_resumed) = run_and_assert_resume_bit_exact(
        student_iou(2, d_iou),
        &data(),
        &dir.join("iou-a"),
        &dir.join("iou-b"),
        "folo2 iou_head distill resume",
    );
    assert!(
        log_messages(&log_resumed)
            .iter()
            .any(|l| l.starts_with("epoch 2: distillation cls") && l.contains(" iou "))
    );

    // 4. Multi-teacher averaging (2 IoU-head teachers, plus mixed 1 IoU-head + 1 non-IoU-head teacher).
    let mut d_ens = DistillConfig::new(format!("{t_iou1},{t_iou2}"));
    d_ens.iou_gain = 1.0;
    let (h_ens, log_ens) = train(student_iou(1, d_ens.clone()));
    assert_eq!(h_ens, train(student_iou(1, d_ens)).0);
    assert_ne!(h_ens, h_iou);
    assert!(log_ens.iter().any(|l| l.contains("iou_gain 1 (2/2 teachers)")));

    let mut d_mix = DistillConfig::new(format!("{t_no_iou},{t_iou1}"));
    d_mix.iou_gain = 0.5;
    let (h_mix, log_mix) = train(student_iou(1, d_mix));
    assert_ne!(h_mix, h_zero);
    assert!(log_mix.iter().any(|l| l.contains("iou_gain 0.5 (1/2 teachers)")));
}

#[test]
fn dual_scale_vfm_p4_p5_v1_and_v2_resume_adapter_lifecycle_and_zero_export_cost() {
    use folo_data::{Dataset, ImageFormat, Split};
    use folo_nn::Module;
    use folo_nn::io::{FloatDType, FoloFile, ModelFile};

    let dir = TestDir::new("distill-vfm-p4-p5");
    let ds_dir = dir.join("yolo-ds");
    folo_data::synthetic::write_yolo(
        &shapes_cfg(4, 2, 64, 41, &["circle", "square"]),
        &ds_dir,
        ImageFormat::Png,
    )
    .unwrap();
    let loaded = folo_data::open(&ds_dir).unwrap();
    let train_split = std::sync::Arc::new(loaded.split(Split::Train).clone());
    let val_split = std::sync::Arc::new(loaded.split(Split::Val).clone());
    let disk_data = TrainData { train: train_split.clone(), val: val_split, classes: loaded.classes.clone() };

    let train_names: Vec<String> = (0..train_split.len())
        .map(|i| train_split.image_path(i).unwrap().file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let vfm_c8 = dir.join("vfm_c8");
    let vfm_c12 = dir.join("vfm_c12");
    write_tiny_vfm_bank(&vfm_c8, 4, 4, 8, &train_names[..3]);
    write_tiny_vfm_bank(&vfm_c12, 4, 4, 12, &train_names[..3]);
    let spec_c8 = vfm_c8.to_string_lossy().into_owned();
    let spec_c12 = vfm_c12.to_string_lossy().into_owned();

    // 1. Both FoloModel (v1 `folo-n`) and FoloV2Model (v2 `folo2-n`):
    //    dual-scale P4+P5 bit-exact resume, adapter updates, zero-inference-overhead export,
    //    and standalone P4 (`vfm_gain == 0.0, vfm_p4_gain > 0.0`).
    for (tag, base_cfg, is_v2) in [("v1", micro(2), false), ("v2", micro_v2(2), true)] {
        let base_params = if is_v2 {
            let m = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
            let mut mf = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
            mf.fuse().unwrap();
            (m.num_parameters(), mf.num_parameters())
        } else {
            let m = folo_vision::FoloModel::new(folo_nn::io::ModelConfig::new("n", 2).unwrap()).unwrap();
            let mut mf = folo_vision::FoloModel::new(folo_nn::io::ModelConfig::new("n", 2).unwrap()).unwrap();
            mf.fuse().unwrap();
            (m.num_parameters(), mf.num_parameters())
        };

        let dual_cfg = TrainConfig {
            batch: 2,
            nbs: 2,
            workers: 2,
            save_every_steps: 1,
            distill: Some(DistillConfig::new_vfm_dual(spec_c8.clone(), 1.0, 0.5)),
            ..base_cfg.clone()
        };
        let init_ad = std::cell::RefCell::new(Vec::new());
        let (dir_a, dir_b) = (dir.join(format!("{tag}-dual-a")), dir.join(format!("{tag}-dual-b")));
        let (log_a, log_b2) = run_and_assert_resume_bit_exact_with(
            dual_cfg,
            &disk_data,
            &dir_a,
            &dir_b,
            &format!("{tag} dual-scale VFM P4+P5"),
            |t| {
                let ad = t.distill_adapters().expect("vfm_p5 + vfm_p4 adapters attached");
                assert!(ad.has_vfm_p5() && ad.has_vfm_p4() && !ad.has_cwd() && !ad.has_cross_kd());
                let opt_names: Vec<&str> =
                    t.param_groups().iter().flat_map(|g| g.params.iter().map(|(n, _)| n.as_str())).collect();
                for (name, _) in ad.named_parameters() {
                    assert!(opt_names.contains(&name.as_str()), "{tag}: missing {name} in optimizer");
                }
                if let Some(ema) = t.ema_detector() {
                    assert!(!ema.named_tensors().iter().any(|nt| nt.name.starts_with("distill_adapter.")));
                }
                *init_ad.borrow_mut() = module_bits(ad);
            },
            |resumed| {
                let ad = resumed.distill_adapters().expect("resumed keeps vfm_p5 + vfm_p4");
                assert!(ad.has_vfm_p5() && ad.has_vfm_p4());
                assert_ne!(module_bits(ad), *init_ad.borrow(), "{tag}: adapters must update");
            },
        );
        let msgs_a = log_messages(&log_a);
        assert!(msgs_a.iter().any(|l| l.contains("vfm_gain 1, vfm_p4_gain 0.5")), "{tag}: {msgs_a:?}");
        assert!(
            msgs_a.iter().any(|l| l.starts_with("epoch 1: distillation vfm ") && l.contains(" vfm_p4 ")),
            "{tag}: {msgs_a:?}"
        );
        assert!(
            log_messages(&log_b2)
                .iter()
                .any(|l| l.starts_with("epoch 2: distillation vfm ") && l.contains(" vfm_p4 "))
        );

        // Verify checkpoint namespaces, `step.folo` weights, and fused/unfused exports from `best.folo`.
        let best = dir_a.join("weights/best.folo");
        let step_w = dir_a.join("weights/step.folo");
        let best_file = ModelFile::open(&best).unwrap();
        let best_names: Vec<&str> = best_file.tensor_infos().iter().map(|i| i.name.as_str()).collect();
        assert!(best_names.contains(&"distill_adapter.vfm_p5.weight"));
        assert!(best_names.contains(&"distill_adapter.vfm_p4.weight"));
        assert!(best_names.contains(&"distill_adapter.vfm_p4.bias"));
        assert!(!best_names.iter().any(|n| n.starts_with("ema.distill_adapter.")));
        assert!(
            !ModelFile::open(&step_w)
                .unwrap()
                .tensor_infos()
                .iter()
                .any(|i| i.name.contains("distill_adapter")),
            "{tag}: step.folo must have zero distill_adapter tensors"
        );

        let det = folo_vision::model::Detector::open(&best).unwrap();
        assert_eq!(det.num_parameters(), base_params.0, "{tag}: Detector::open(best.folo) param count");
        let probe = folo_core::Tensor::randn([1, 3, 64, 64], 0.0, 1.0, &mut folo_core::rng::Rng::seed(77));
        det.set_training(false);
        let ref_cls = det.forward(&probe).unwrap().head.cls_raw.to_vec::<f32>().unwrap();

        let fused_out = dir.join(format!("{tag}-best-fused.folo"));
        let unfused_out = dir.join(format!("{tag}-best-unfused.folo"));
        FoloFile::open(&best).unwrap().export(&unfused_out, FloatDType::F32, false).unwrap();
        match &det {
            folo_vision::model::Detector::V1(m) => m.export(&fused_out, FloatDType::F32).unwrap(),
            folo_vision::model::Detector::V2(m) => m.export(&fused_out, FloatDType::F32).unwrap(),
        }
        for (label, path, want_p) in
            [("fused", &fused_out, base_params.1), ("unfused", &unfused_out, base_params.0)]
        {
            let ef = ModelFile::open(path).unwrap();
            assert!(
                !ef.tensor_infos().iter().any(|i| i.name.contains("distill_adapter")),
                "{tag} {label}: exported best.folo must have zero distill_adapter tensors"
            );
            let loaded_det = folo_vision::model::Detector::open(path).unwrap();
            assert_eq!(loaded_det.num_parameters(), want_p, "{tag} {label} param count");
            loaded_det.set_training(false);
            let got_cls = loaded_det.forward(&probe).unwrap().head.cls_raw.to_vec::<f32>().unwrap();
            let diff = ref_cls.iter().zip(&got_cls).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "{tag} {label}: inference output diverged ({diff})");
        }

        // Standalone P4-only (`vfm_gain == 0.0, vfm_p4_gain == 0.75`, no teacher).
        let p4_only_cfg = TrainConfig {
            batch: 2,
            nbs: 2,
            workers: 0,
            epochs: 1,
            distill: Some(DistillConfig::new_vfm_dual(spec_c8.clone(), 0.0, 0.75)),
            ..base_cfg.clone()
        };
        let plain_cfg = TrainConfig { batch: 2, nbs: 2, workers: 0, epochs: 1, ..base_cfg };
        let mut t_plain = Trainer::new(plain_cfg, disk_data.clone(), TrainOptions::default()).unwrap();
        t_plain.run().unwrap();
        let (opts_p4, log_p4) = train_opts(None);
        let mut t_p4 = Trainer::new(p4_only_cfg, disk_data.clone(), opts_p4).unwrap();
        let ad = t_p4.distill_adapters().expect("p4-only adapter attached");
        assert!(!ad.has_vfm_p5() && ad.has_vfm_p4(), "{tag}: expected only vfm_p4 adapter");
        t_p4.run().unwrap();
        assert_ne!(weights_hash(&t_plain), weights_hash(&t_p4), "{tag}: standalone P4 must update student");
        let p4_msgs = log_messages(&log_p4);
        assert!(
            p4_msgs.iter().any(|l| l.starts_with("epoch 1: distillation vfm_p4 ") && !l.contains(" vfm ")),
            "{tag}: {p4_msgs:?}"
        );
    }

    // 2. Resume adapter lifecycle: add `vfm_p4` to P5-only, replace with new C_vfm=12, then drop `vfm_p4`.
    let lc_dir = dir.join("vfm-p4-lifecycle");
    let mut t1 = Trainer::new(
        TrainConfig {
            batch: 2,
            nbs: 2,
            workers: 0,
            epochs: 4,
            distill: Some(DistillConfig::new_vfm(spec_c8.clone(), 1.0)),
            ..micro_v2(4)
        },
        disk_data.clone(),
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&lc_dir)).0 },
    )
    .unwrap();
    t1.run().unwrap();
    let ckpt = lc_dir.join("weights/last.folo");
    let p5_after_ep1 = module_bits(t1.distill_adapters().unwrap().vfm_p5.as_ref().unwrap());

    // 2a. Add `vfm_p4` on resume: `vfm_p5` weights preserved bit-exact while `vfm_p4` attaches fresh.
    let (mut opts_add, log_add) = train_opts(Some(&lc_dir));
    opts_add.after_epoch = Some(Box::new(StopAfter(2)));
    let mut t_add = Trainer::resume(
        &ckpt,
        disk_data.clone(),
        opts_add,
        ResumeOverrides {
            distill: Some(DistillConfig::new_vfm_dual(spec_c8.clone(), 1.0, 0.5)),
            ..Default::default()
        },
    )
    .unwrap();
    let ad_add = t_add.distill_adapters().unwrap();
    assert!(ad_add.has_vfm_p5() && ad_add.has_vfm_p4());
    assert_eq!(
        module_bits(ad_add.vfm_p5.as_ref().unwrap()),
        p5_after_ep1,
        "vfm_p5 preserved when adding vfm_p4"
    );
    t_add.run().unwrap();
    assert!(
        log_messages(&log_add)
            .iter()
            .any(|l| l.starts_with("epoch 2: distillation vfm ") && l.contains(" vfm_p4 "))
    );

    // 2b. Replace with C_vfm=12 bank on resume: adapters re-shaped cleanly to [12, C_s, 1, 1].
    let (mut opts_rep, _) = train_opts(Some(&lc_dir));
    opts_rep.after_epoch = Some(Box::new(StopAfter(3)));
    let mut t_rep = Trainer::resume(
        &ckpt,
        disk_data.clone(),
        opts_rep,
        ResumeOverrides {
            distill: Some(DistillConfig::new_vfm_dual(spec_c12, 1.0, 0.5)),
            ..Default::default()
        },
    )
    .unwrap();
    let ad_rep = t_rep.distill_adapters().unwrap();
    assert_eq!(ad_rep.vfm_p5.as_ref().unwrap().weight.dims()[0], 12);
    assert_eq!(ad_rep.vfm_p4.as_ref().unwrap().weight.dims()[0], 12);
    t_rep.run().unwrap();
    let p5_after_ep3 = module_bits(t_rep.distill_adapters().unwrap().vfm_p5.as_ref().unwrap());

    // 2c. Drop `vfm_p4` on resume (`vfm_p4_gain = 0.0`): keeps `vfm_p5` bit-exact and drops `vfm_p4`.
    let (opts_drop, log_drop) = train_opts(Some(&lc_dir));
    let mut t_drop = Trainer::resume(
        &ckpt,
        disk_data,
        opts_drop,
        ResumeOverrides {
            distill: Some(DistillConfig::new_vfm(dir.join("vfm_c12").to_string_lossy(), 1.0)),
            ..Default::default()
        },
    )
    .unwrap();
    let ad_drop = t_drop.distill_adapters().unwrap();
    assert!(ad_drop.has_vfm_p5() && !ad_drop.has_vfm_p4());
    assert_eq!(
        module_bits(ad_drop.vfm_p5.as_ref().unwrap()),
        p5_after_ep3,
        "vfm_p5 preserved when dropping vfm_p4"
    );
    let sum = t_drop.run().unwrap();
    assert_eq!(sum.epochs_completed, 4);
    assert!(
        log_messages(&log_drop)
            .iter()
            .any(|l| l.starts_with("epoch 4: distillation vfm ") && !l.contains("vfm_p4"))
    );
}
