//! Dense distillation in the trainer (docs/MODEL.md §8.9) on a micro run.

use std::path::Path;

use super::check_exports;
use crate::common::{EventLog, micro_train_cfg};
use crate::common::{
    StopAfter, log_messages, module_bits, run_and_assert_resume_bit_exact,
    run_and_assert_resume_bit_exact_with, save_v2_iou_seed_checkpoint, shapes_cfg, synth_train_data,
    train_opts, weights_hash,
};
use crate::resume;
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
use folo_vision::{DistillConfig, TrainConfig, TrainData, TrainOptions, Trainer};

/// Exact weights hash of one epoch of [`micro`] without a teacher with AVX2+FMA, the same on Windows and Linux CI. Last
/// moved by the depthwise weight gradient of #1658, which adds the same products in another order: by 6.7e-7 of the
/// epoch's update, as far as 1 ULP of noise in the old kernel's gradient moves the weights (6.2e-7).
const NO_TEACHER_HASHES: &[(&str, u64)] =
    &[("x86_64-windows-msvc", 0x9918_848f_6d63_6c94), ("x86_64-linux-gnu", 0x9918_848f_6d63_6c94)];

pub(super) fn data() -> TrainData {
    synth_train_data(&shapes_cfg(8, 2, 64, 3, &["circle", "square"]))
}
fn micro(epochs: u32) -> TrainConfig {
    TrainConfig { nbs: 4, ..micro_train_cfg(epochs) }
}
pub(super) fn micro_v2(epochs: u32) -> TrainConfig {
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
    let cfg = FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head);
    save_teacher(dir, cfg, seed, false)
}
fn save_teacher(dir: &TestDir, cfg: FoloV2Config, seed: u64, fused: bool) -> String {
    let nc = cfg.num_classes;
    let mut m = FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes(teacher_classes(nc)).unwrap();
    if fused {
        m.fuse().unwrap();
    }
    let path = dir.join(format!("teacher-v2-{nc}-{seed}.folo"));
    m.save(&path).unwrap();
    path.to_string_lossy().into_owned()
}
fn with_teacher(cfg: TrainConfig, teacher: &str) -> TrainConfig {
    TrainConfig { distill: Some(DistillConfig::new(teacher)), ..cfg }
}
pub(super) fn train(cfg: TrainConfig) -> (u64, Vec<String>) {
    let (opts, log) = train_opts(None);
    let mut t = Trainer::new(cfg, data(), opts).unwrap();
    t.run().unwrap();
    (weights_hash(&t), log_messages(&log))
}

pub(super) fn stop_at_one(dir: &Path, cfg: TrainConfig, data: TrainData) -> Trainer {
    let opts = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(dir)).0 };
    let mut trainer = Trainer::new(cfg, data, opts).unwrap();
    trainer.run().unwrap();
    trainer
}

pub(super) fn resume_with(
    dir: &Path,
    data: TrainData,
    distill: DistillConfig,
    stop: Option<u32>,
) -> (Trainer, EventLog) {
    let (mut opts, log) = train_opts(Some(dir));
    if let Some(epoch) = stop {
        opts.after_epoch = Some(Box::new(StopAfter(epoch)));
    }
    let overrides = ResumeOverrides { distill: Some(distill), ..Default::default() };
    (Trainer::resume(dir.join("weights/last.folo"), data, opts, overrides).unwrap(), log)
}

fn assert_rejected(result: folo_vision::Result<Trainer>, expected: &str) {
    let err = result.err().expect("trainer should reject invalid distillation");
    assert!(err.to_string().contains(expected), "expected {expected:?}, got {err}");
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
    assert_has_log(&log_messages(&log_b2), &["distilling from"]);
    let stored =
        ModelFile::open(dir_b.join("weights/last.folo")).unwrap().checkpoint().unwrap().train.clone();
    assert_eq!(
        (stored["distill"]["teacher"].as_str(), stored["distill"]["dfl_gain"].as_f64()),
        (Some(teacher.as_str()), Some(1.5))
    );

    let run_on = dir.join("on");
    stop_at_one(&run_on, micro(2), data());
    let ckpt = run_on.join("weights/last.folo");
    let saved = std::fs::read(&ckpt).unwrap();
    let mut r_plain = resume(&ckpt, data(), train_opts(None).0);
    r_plain.run().unwrap();
    std::fs::write(&ckpt, &saved).unwrap();
    let (mut r_on, log_on) = resume_with(&run_on, data(), DistillConfig::new(&teacher), None);
    r_on.run().unwrap();
    assert_ne!(weights_hash(&r_on), weights_hash(&r_plain));
    assert_has_log(&log_messages(&log_on), &["epoch 2: distillation cls"]);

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
        assert_rejected(Trainer::new(cfg, data(), TrainOptions::default()), needle);
    }
    let own_dir = dir.join("own");
    std::fs::create_dir_all(own_dir.join("weights")).unwrap();
    let own_ckpt = own_dir.join("weights/last.folo");
    std::fs::copy(&teacher, &own_ckpt).unwrap();
    assert_rejected(
        Trainer::new(
            with_teacher(micro(1), &own_ckpt.to_string_lossy()),
            data(),
            train_opts(Some(&own_dir)).0,
        ),
        "this run's own checkpoint",
    );
    std::fs::remove_file(&teacher).unwrap();
    assert_rejected(
        Trainer::resume(
            dir_a.join("weights/last.folo"),
            data(),
            train_opts(None).0,
            ResumeOverrides::default(),
        ),
        "does not exist",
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
    assert_rejected(
        Trainer::new(with_teacher(micro_v2(1), &bad_v2), data(), TrainOptions::default()),
        "nc 3",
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

pub(super) fn fused_teacher(dir: &TestDir, scale: &str, seed: u64, iou_head: bool) -> String {
    let cfg = FoloV2Config::new(scale, 2).unwrap().with_head(HeadMode::O2m).with_iou_head(iou_head);
    save_teacher(dir, cfg, seed, true)
}

fn check_adapter_resume(
    cfg: TrainConfig,
    data: &TrainData,
    dir_a: &Path,
    dir_b: &Path,
    tag: &str,
    check: impl Fn(&folo_vision::loss::DistillAdapters),
) -> (Vec<String>, Vec<String>) {
    super::check_training_module(cfg, data, dir_a, dir_b, tag, "distill_adapter.", |t| {
        let ad = t.distill_adapters().expect("adapters attached");
        check(ad);
        ad
    })
}

fn assert_no_adapters(path: &Path) {
    let file = ModelFile::open(path).unwrap();
    assert!(
        !file.tensor_infos().iter().any(|i| i.name.contains("distill_adapter")),
        "{path:?}: unexpected adapter"
    );
}

fn adapter_names(ckpt: &Path) -> Vec<String> {
    let file = ModelFile::open(ckpt).unwrap();
    let names: Vec<_> = file.tensor_infos().iter().map(|i| i.name.clone()).collect();
    assert!(!names.iter().any(|n| n.starts_with("ema.distill_adapter.")), "{ckpt:?}");
    names
}

fn assert_has_log(msgs: &[String], needles: &[&str]) {
    assert!(msgs.iter().any(|l| needles.iter().all(|n| l.contains(n))), "missing {needles:?} in {msgs:?}");
}

#[test]
fn folo2_cwd_and_cross_scale_cross_kd_resume_and_zero_export_cost() {
    let dir = TestDir::new("distill-cwd-cross");
    let teacher_l = fused_teacher(&dir, "l", 101, false);
    let tiny_data = synth_train_data(&shapes_cfg(2, 1, 64, 13, &["circle", "square"]));
    let distill = DistillConfig {
        cwd_gain: 0.75,
        cwd_temperature: 3.5,
        cross_kd_gain: 0.5,
        ..DistillConfig::new(&teacher_l)
    };
    let cfg = TrainConfig { batch: 2, nbs: 2, workers: 0, distill: Some(distill), ..micro_v2(2) };

    let (dir_a, dir_b) = (dir.join("a"), dir.join("b"));
    let (msgs_a, msgs_b) = check_adapter_resume(
        cfg,
        &tiny_data,
        &dir_a,
        &dir_b,
        "folo2-l -> folo2-n CWD + cross-scale CrossKD",
        |ad| assert!(ad.has_cwd() && ad.has_cross_kd()),
    );
    assert_has_log(&msgs_a, &["cwd_gain 0.75 (T=3.5)", "cross_kd_gain 0.5 (1x1 adapted)"]);
    assert_has_log(&msgs_a, &["epoch 1: distillation cls", "cwd "]);
    assert_has_log(&msgs_b, &["epoch 2: distillation cls", "cwd "]);

    let ckpt = dir_a.join("weights/last.folo");
    let names = adapter_names(&ckpt);
    for prefix in ["distill_adapter.cwd.", "distill_adapter.cross_box.", "distill_adapter.cross_cls."] {
        assert!(names.iter().any(|n| n.starts_with(prefix)), "missing {prefix}");
    }
    check_exports(&ckpt, true, 99);
}

#[test]
fn cosine_annealing_resumes_at_the_current_epoch_without_mosaic() {
    let dir = TestDir::new("distill-cosine-resume");
    let teacher = teacher_file(&dir, 2, 123);
    let tiny = synth_train_data(&shapes_cfg(2, 1, 64, 17, &["circle", "square"]));
    let mut cfg = crate::common::cpu_tiny_train_cfg(3);
    cfg.augment.mosaic = 0.0;
    cfg.backbone_layer_decay = 0.75;
    cfg.distill = Some(DistillConfig {
        anneal: folo_vision::DistillAnneal::Cosine,
        close_scale: 0.0,
        ..DistillConfig::new(&teacher)
    });
    let (full, resumed) = run_and_assert_resume_bit_exact(
        cfg,
        &tiny,
        &dir.join("full"),
        &dir.join("resumed"),
        "cosine distillation",
    );
    for log in [full, resumed] {
        let msgs = log_messages(&log);
        assert_has_log(&msgs, &["epoch 2: distillation cls"]);
        assert!(!msgs.iter().any(|l| l.starts_with("epoch 3: distillation")));
    }
    let file = ModelFile::open(dir.join("resumed/weights/last.folo")).unwrap();
    let stored = &file.checkpoint().unwrap().train["distill"];
    assert_eq!(stored["anneal"], "cosine");
    assert_eq!(stored["cls_gain"], 0.5);
}

#[test]
fn fractional_close_scale_matches_explicit_gains_for_the_same_updates() {
    let dir = TestDir::new("distill-fractional-close");
    let teacher = teacher_file(&dir, 2, 123);
    let tiny = synth_train_data(&shapes_cfg(2, 1, 64, 17, &["circle", "square"]));
    let run = |scale, cls_gain, dfl_gain| {
        let mut cfg = crate::common::cpu_tiny_train_cfg(1);
        cfg.augment.mosaic = 1.0;
        cfg.augment.close_mosaic_fixed = Some(1);
        cfg.distill =
            Some(DistillConfig { close_scale: scale, cls_gain, dfl_gain, ..DistillConfig::new(&teacher) });
        let (opts, log) = train_opts(None);
        let mut t = Trainer::new(cfg, tiny.clone(), opts).unwrap();
        t.run().unwrap();
        let kd = log_messages(&log).into_iter().find(|l| l.starts_with("epoch 1: distillation cls")).unwrap();
        (weights_hash(&t), kd)
    };
    let scaled = run(0.25, 2.0, 3.0);
    assert_eq!(scaled, run(1.0, 0.5, 0.75));
    assert_ne!(scaled.1, run(1.0, 2.0, 3.0).1);
}

#[test]
fn close_scale_zero_stops_distillation_at_the_same_epoch_after_resume() {
    let dir = TestDir::new("distill-close-scale");
    let teacher = fused_teacher(&dir, "n", 117, false);
    let tiny = synth_train_data(&shapes_cfg(2, 1, 64, 17, &["circle", "square"]));
    let mut cfg = micro(2);
    cfg.batch = 2;
    cfg.nbs = 2;
    cfg.workers = 0;
    cfg.augment.mosaic = 1.0;
    cfg.augment.close_mosaic = 1;
    cfg.distill = Some(DistillConfig {
        cwd_gain: 0.5,
        cross_kd_gain: 0.5,
        close_scale: 0.0,
        background_cls_scale: 0.25,
        ..DistillConfig::new(teacher)
    });
    let (full, resumed) = check_adapter_resume(
        cfg,
        &tiny,
        &dir.join("full"),
        &dir.join("resumed"),
        "close mosaic without teacher",
        |ad| assert!(ad.has_cwd()),
    );
    assert!(full.iter().any(|l| l.starts_with("epoch 1: distillation cls")));
    for msgs in [full, resumed] {
        assert!(!msgs.iter().any(|l| l.starts_with("epoch 2: distillation")));
    }
    let file = ModelFile::open(dir.join("resumed/weights/last.folo")).unwrap();
    let stored = &file.checkpoint().unwrap().train["distill"];
    assert_eq!(stored["close_scale"], 0.0);
    assert_eq!(stored["background_cls_scale"], 0.25);
    assert_eq!(stored["cls_gain"], 0.5);
    assert_eq!(stored["cwd_gain"], 0.5);
}

#[test]
fn folo_v1_compact_student_cross_kd_from_v2_teacher_resume_and_zero_export_cost() {
    let dir = TestDir::new("distill-v1-cross-kd");
    let teacher_s = fused_teacher(&dir, "s", 109, false);
    let tiny_data = synth_train_data(&shapes_cfg(2, 1, 64, 17, &["circle", "square"]));
    let mut distill = DistillConfig::new(&teacher_s);
    distill.cwd_gain = 0.5;
    distill.cross_kd_gain = 0.5;
    let cfg = TrainConfig {
        arch: "folo-n".into(),
        compact_box: Some(true),
        batch: 2,
        nbs: 2,
        workers: 0,
        distill: Some(distill),
        ..micro(2)
    };

    let (dir_a, dir_b) = (dir.join("a"), dir.join("b"));
    let (msgs_a, msgs_b) = check_adapter_resume(
        cfg,
        &tiny_data,
        &dir_a,
        &dir_b,
        "folo2-s -> folo-n compact CWD + CrossKD",
        |ad| assert!(ad.has_cwd() && ad.has_cross_kd()),
    );
    assert!(
        msgs_a.iter().any(|l| l.contains("cwd_gain 0.5") && l.contains("cross_kd_gain 0.5 (1x1 adapted)"))
    );
    assert!(msgs_a.iter().any(|l| l.starts_with("epoch 1: distillation cls") && l.contains("cwd ")));
    assert!(msgs_b.iter().any(|l| l.starts_with("epoch 2: distillation cls") && l.contains("cwd ")));

    let ckpt = dir_a.join("weights/last.folo");
    let names = adapter_names(&ckpt);
    for prefix in ["distill_adapter.cwd.", "distill_adapter.cross_box.", "distill_adapter.cross_cls."] {
        assert!(names.iter().any(|n| n.starts_with(prefix)), "missing {prefix}");
    }
    let exported = dir.join("v1_compact_exported.folo");
    folo_nn::io::FoloFile::open(&ckpt)
        .unwrap()
        .export(&exported, folo_nn::io::FloatDType::F32, false)
        .unwrap();
    assert_no_adapters(&exported);
    let mut ref_mc = folo_nn::io::ModelConfig::new("n", 2).unwrap();
    ref_mc.compact_box = true;
    let ref_model = folo_vision::FoloModel::new(ref_mc).unwrap();
    let loaded = folo_vision::model::Detector::open(&exported).unwrap();
    assert_eq!(folo_nn::Module::num_parameters(&loaded), folo_nn::Module::num_parameters(&ref_model));
    assert!(
        loaded
            .forward(&folo_core::Tensor::rand_uniform(
                [1, 3, 64, 64],
                0.0,
                1.0,
                &mut folo_core::rng::Rng::seed(107)
            ))
            .is_ok()
    );
}

#[test]
fn multi_teacher_ensemble_training_and_cwd_resume_override() {
    let dir = TestDir::new("distill-ensemble");
    let (t1, t2) = (fused_teacher(&dir, "n", 201, false), fused_teacher(&dir, "s", 202, false));
    let (h1, _) = train(with_teacher(micro_v2(1), &t1));
    let (h2, _) = train(with_teacher(micro_v2(1), &t2));
    let ens_cfg = TrainConfig {
        distill: Some(DistillConfig {
            cwd_gain: 0.5,
            background_cls_scale: 0.5,
            ..DistillConfig::new(format!("{t1},{t2}"))
        }),
        ..micro_v2(1)
    };
    let (h_ens_a, log_ens) = train(ens_cfg.clone());
    assert!(h_ens_a == train(ens_cfg).0 && h_ens_a != h1 && h_ens_a != h2);
    assert_has_log(&log_ens, &["2-teacher ensemble"]);
    assert_has_log(&log_ens, &["CWD target primary teacher 0"]);

    let run_dir = dir.join("resume-enable-cwd");
    stop_at_one(&run_dir, micro_v2(2), data());
    let ov = DistillConfig { cwd_gain: 0.5, cross_kd_gain: 0.25, ..DistillConfig::new(&t2) };
    let (mut resumed, log) = resume_with(&run_dir, data(), ov, None);
    assert!(resumed.distill_adapters().is_some_and(|a| a.has_cwd() && !a.has_cross_kd()));
    assert_eq!(resumed.run().unwrap().epochs_completed, 2);
    assert_has_log(&log_messages(&log), &["epoch 2: distillation cls", "cwd "]);
}

fn vfm_data(dir: &TestDir, seed: u64) -> (TrainData, Vec<String>) {
    let cfg = shapes_cfg(4, 2, 64, seed, &["circle", "square"]);
    let (data, mut files) = crate::common::yolo_data(dir, cfg);
    // Omit the fourth train image to exercise the missing-file mask.
    assert_eq!(files.len(), 4);
    files.pop();
    (data, files)
}

fn vfm_bank(dir: &TestDir, channels: usize, files: &[String]) -> String {
    let path = dir.join(format!("vfm_c{channels}"));
    crate::common::write_vfm_bank(
        &path,
        "vit_large_patch14_reg4_dinov2.lvd142m",
        channels,
        files,
        |slot, i| {
            let (y, x, c) = (i / channels / 4, i / channels % 4, i % channels);
            (((slot + 1) * 7 + y * 13 + x * 19 + c * 29) % 101) as f32 / 100.0 - 0.5
        },
    )
}

#[test]
fn folo2_vfm_standalone_and_combined_kd_resume_and_zero_export_cost() {
    let dir = TestDir::new("distill-vfm");
    let (disk_data, files) = vfm_data(&dir, 31);
    let vfm_spec = vfm_bank(&dir, 12, &files);
    let base_b2 = |epochs| TrainConfig { batch: 2, nbs: 2, workers: 0, ..micro_v2(epochs) };
    let vfm_cfg = TrainConfig {
        workers: 2,
        distill: Some(DistillConfig::new_vfm(vfm_spec.clone(), 1.0)),
        ..base_b2(2)
    };
    let (dir_a, dir_b) = (dir.join("vfm-a"), dir.join("vfm-b"));
    let (msgs_a, msgs_b) =
        check_adapter_resume(vfm_cfg, &disk_data, &dir_a, &dir_b, "standalone VFM P5 KD", |ad| {
            assert!(ad.has_vfm() && !ad.has_cwd() && !ad.has_cross_kd())
        });
    assert_has_log(&msgs_a, &["VFM dense feature distillation", "matched 3/4 training images"]);
    assert!(msgs_a.iter().any(|l| l.starts_with("epoch 1: distillation vfm ") && !l.contains(" cls ")));
    assert_has_log(&msgs_b, &["epoch 2: distillation vfm "]);

    let ckpt = dir_a.join("weights/last.folo");
    let names = adapter_names(&ckpt);
    for name in ["distill_adapter.vfm_p5.weight", "distill_adapter.vfm_p5.bias"] {
        assert!(names.iter().any(|n| n == name), "missing {name}");
    }
    check_exports(&ckpt, true, 99);

    let run_disk = |cfg| {
        let mut t = Trainer::new(cfg, disk_data.clone(), TrainOptions::default()).unwrap();
        t.run().unwrap();
        weights_hash(&t)
    };
    let plain_musgd_cfg = TrainConfig { optimizer: OptimizerChoice::Musgd, lr0: 0.01, ..base_b2(1) };
    assert_ne!(
        run_disk(plain_musgd_cfg.clone()),
        run_disk(TrainConfig {
            distill: Some(DistillConfig::new_vfm(vfm_spec.clone(), 1.0)),
            ..plain_musgd_cfg
        })
    );

    let teacher_s = fused_teacher(&dir, "s", 303, false);
    let comb_d = DistillConfig {
        cwd_gain: 0.5,
        vfm_dir: Some(vfm_spec.clone()),
        vfm_gain: 1.0,
        ..DistillConfig::new(&teacher_s)
    };
    let (log_comb, _) = run_and_assert_resume_bit_exact_with(
        TrainConfig { distill: Some(comb_d), ..base_b2(2) },
        &disk_data,
        &dir.join("comb-a"),
        &dir.join("comb-b"),
        "combined CWD + VFM P5 KD",
        |t| assert!(t.distill_adapters().is_some_and(|ad| ad.has_cwd() && ad.has_vfm())),
        |_| {},
    );
    assert_has_log(&log_messages(&log_comb), &["epoch 1: distillation cls", "cwd ", "vfm "]);

    let res_dir = dir.join("resume-enable-vfm");
    stop_at_one(&res_dir, base_b2(2), disk_data.clone());
    let (mut resumed, log_r) = resume_with(&res_dir, disk_data, DistillConfig::new_vfm(vfm_spec, 0.8), None);
    assert!(resumed.distill_adapters().is_some_and(|a| a.has_vfm() && !a.has_cwd()));
    assert_eq!(resumed.run().unwrap().epochs_completed, 2);
    assert_has_log(&log_messages(&log_r), &["epoch 2: distillation vfm "]);
}

#[test]
fn folo2_iou_head_distillation_validation_training_and_multi_teacher() {
    let dir = TestDir::new("distill-iou-head");
    let (t_iou1, t_iou2, t_no_iou) = (
        v2_teacher_file(&dir, 2, 301, HeadMode::O2m, true),
        v2_teacher_file(&dir, 2, 302, HeadMode::O2m, true),
        v2_teacher_file(&dir, 2, 303, HeadMode::O2m, false),
    );
    let d_iou = DistillConfig { iou_gain: 1.0, ..DistillConfig::new(&t_iou1) };
    for bad_cfg in [
        TrainConfig { distill: Some(d_iou.clone()), ..micro(1) },
        TrainConfig { distill: Some(d_iou.clone()), ..micro_v2(1) },
    ] {
        assert_rejected(Trainer::new(bad_cfg, data(), TrainOptions::default()), "v2_iou_head");
    }
    let student_iou = |epochs: u32, distill: DistillConfig| TrainConfig {
        v2_iou_head: Some(true),
        distill: Some(distill),
        ..micro_v2(epochs)
    };
    for bad_teacher in [&t_no_iou, &format!("{t_no_iou},{t_no_iou}")] {
        assert_rejected(
            Trainer::new(
                student_iou(1, DistillConfig { iou_gain: 1.0, ..DistillConfig::new(bad_teacher) }),
                data(),
                TrainOptions::default(),
            ),
            "iou_head",
        );
    }

    let (h_zero, log_zero) = train(student_iou(1, DistillConfig::new(&t_iou1)));
    assert!(
        !log_zero.iter().any(
            |l| l.contains("iou_gain") || (l.starts_with("epoch 1: distillation") && l.contains(" iou "))
        )
    );

    let (h_iou, log_iou) = train(student_iou(1, d_iou.clone()));
    assert!(h_iou == train(student_iou(1, d_iou.clone())).0 && h_iou != h_zero);
    assert_has_log(&log_iou, &["iou_gain 1"]);
    assert_has_log(&log_iou, &["epoch 1: distillation cls", " iou "]);

    let (_, log_resumed) = run_and_assert_resume_bit_exact(
        student_iou(2, d_iou),
        &data(),
        &dir.join("iou-a"),
        &dir.join("iou-b"),
        "folo2 iou_head distill resume",
    );
    assert_has_log(&log_messages(&log_resumed), &["epoch 2: distillation cls", " iou "]);

    let d_ens = DistillConfig { iou_gain: 1.0, ..DistillConfig::new(format!("{t_iou1},{t_iou2}")) };
    let (h_ens, log_ens) = train(student_iou(1, d_ens.clone()));
    assert!(h_ens == train(student_iou(1, d_ens)).0 && h_ens != h_iou);
    assert_has_log(&log_ens, &["iou_gain 1 (2/2 teachers)"]);

    let (h_mix, log_mix) = train(student_iou(
        1,
        DistillConfig { iou_gain: 0.5, ..DistillConfig::new(format!("{t_no_iou},{t_iou1}")) },
    ));
    assert_ne!(h_mix, h_zero);
    assert_has_log(&log_mix, &["iou_gain 0.5 (1/2 teachers)"]);
}

#[test]
fn dual_scale_vfm_p4_p5_v1_and_v2_resume_adapter_lifecycle_and_zero_export_cost() {
    let dir = TestDir::new("distill-vfm-p4-p5");
    let (disk_data, files) = vfm_data(&dir, 41);
    let spec_c8 = vfm_bank(&dir, 8, &files);
    let spec_c12 = vfm_bank(&dir, 12, &files);

    // 1. Both FoloModel (v1 `folo-n`) and FoloV2Model (v2 `folo2-n`):
    //    dual-scale P4+P5 bit-exact resume, adapter updates, zero-inference-overhead export,
    //    and standalone P4 (`vfm_gain == 0.0, vfm_p4_gain > 0.0`).
    for (tag, base_cfg, is_v2) in [("v1", micro(2), false), ("v2", micro_v2(2), true)] {
        let dual_cfg = TrainConfig {
            batch: 2,
            nbs: 2,
            workers: 2,
            save_every_steps: 1,
            distill: Some(DistillConfig::new_vfm_dual(spec_c8.clone(), 1.0, 0.5)),
            ..base_cfg.clone()
        };
        let (dir_a, dir_b) = (dir.join(format!("{tag}-dual-a")), dir.join(format!("{tag}-dual-b")));
        let (msgs_a, msgs_b) = check_adapter_resume(
            dual_cfg,
            &disk_data,
            &dir_a,
            &dir_b,
            &format!("{tag} dual-scale VFM P4+P5"),
            |ad| {
                assert!(ad.has_vfm_p5() && ad.has_vfm_p4() && !ad.has_cwd() && !ad.has_cross_kd(), "{tag}");
            },
        );
        assert!(msgs_a.iter().any(|l| l.contains("vfm_gain 1, vfm_p4_gain 0.5")), "{tag}: {msgs_a:?}");
        assert!(
            msgs_a.iter().any(|l| l.starts_with("epoch 1: distillation vfm ") && l.contains(" vfm_p4 ")),
            "{tag}: {msgs_a:?}"
        );
        assert!(msgs_b.iter().any(|l| l.starts_with("epoch 2: distillation vfm ") && l.contains(" vfm_p4 ")));

        // Verify checkpoint namespaces, `step.folo` weights, and fused/unfused exports from `best.folo`.
        let best = dir_a.join("weights/best.folo");
        let names = adapter_names(&best);
        for suffix in ["vfm_p5.weight", "vfm_p4.weight", "vfm_p4.bias"] {
            assert!(names.contains(&format!("distill_adapter.{suffix}")), "{tag}: missing {suffix}");
        }
        assert_no_adapters(&dir_a.join("weights/step.folo"));
        check_exports(&best, is_v2, 77);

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
    let cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        workers: 0,
        distill: Some(DistillConfig::new_vfm(spec_c8.clone(), 1.0)),
        ..micro_v2(4)
    };
    let p5_bits = |t: &Trainer| module_bits(t.distill_adapters().unwrap().vfm_p5.as_ref().unwrap());
    let p5_after_ep1 = p5_bits(&stop_at_one(&lc_dir, cfg, disk_data.clone()));

    let dual = |spec| DistillConfig::new_vfm_dual(spec, 1.0, 0.5);
    let (mut t_add, log_add) = resume_with(&lc_dir, disk_data.clone(), dual(spec_c8), Some(2));
    assert!(
        t_add.distill_adapters().is_some_and(|a| a.has_vfm_p5() && a.has_vfm_p4())
            && p5_bits(&t_add) == p5_after_ep1
    );
    t_add.run().unwrap();
    assert_has_log(&log_messages(&log_add), &["epoch 2: distillation vfm ", " vfm_p4 "]);

    let (mut t_rep, _) = resume_with(&lc_dir, disk_data.clone(), dual(spec_c12.clone()), Some(3));
    let ad_rep = t_rep.distill_adapters().unwrap();
    assert_eq!(
        (ad_rep.vfm_p5.as_ref().unwrap().weight.dims()[0], ad_rep.vfm_p4.as_ref().unwrap().weight.dims()[0]),
        (12, 12)
    );
    t_rep.run().unwrap();
    let p5_after_ep3 = p5_bits(&t_rep);

    let (mut t_drop, log_drop) = resume_with(&lc_dir, disk_data, DistillConfig::new_vfm(spec_c12, 1.0), None);
    assert!(
        t_drop.distill_adapters().is_some_and(|a| a.has_vfm_p5() && !a.has_vfm_p4())
            && p5_bits(&t_drop) == p5_after_ep3
    );
    assert_eq!(t_drop.run().unwrap().epochs_completed, 4);
    assert!(
        log_messages(&log_drop)
            .iter()
            .any(|l| l.starts_with("epoch 4: distillation vfm ") && !l.contains("vfm_p4"))
    );
}

#[test]
fn multiscale_vfm_p3_p4_p5_and_relation_resume_and_export() {
    let dir = TestDir::new("distill-vfm-pyramid");
    let (data, files) = vfm_data(&dir, 57);
    let distill = DistillConfig {
        vfm_p3_gain: 0.25,
        vfm_rel_gain: 0.75,
        ..DistillConfig::new_vfm_dual(vfm_bank(&dir, 8, &files), 1.0, 0.5)
    };
    // Exercise two different grid sizes even on this two-batch fixture.
    let size = |seed, batch| folo_data::multi_scale_imgsz(96, 0.25, seed, 0, batch);
    let seed = (0..64).find(|&s| size(s, 0) != size(s, 1)).unwrap();
    let cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        imgsz: 96,
        multi_scale: 0.25,
        seed,
        distill: Some(distill),
        ..micro_v2(2)
    };
    let (a, b) = (dir.join("full"), dir.join("resumed"));
    let (full, resumed) = check_adapter_resume(cfg, &data, &a, &b, "multiscale VFM", |ad| {
        assert!(ad.has_vfm_p3() && ad.has_vfm_p4() && ad.has_vfm_p5());
    });
    for logs in [&full, &resumed] {
        assert_has_log(logs, &["epoch 2: distillation vfm ", " vfm_p4 ", " vfm_p3 ", " vfm_rel "]);
    }
    let last = b.join("weights/last.folo");
    let names = adapter_names(&last);
    for suffix in ["weight", "bias"] {
        assert!(names.contains(&format!("distill_adapter.vfm_p3.{suffix}")));
    }
    check_exports(&last, true, 71);
}

#[test]
fn vfm_relation_alone_changes_the_student_without_adapters() {
    let dir = TestDir::new("vfm-raw-p5");
    let (data, files) = vfm_data(&dir, 58);
    let d = DistillConfig { vfm_rel_gain: 1.0, ..DistillConfig::new_vfm(vfm_bank(&dir, 8, &files), 0.0) };
    let run = |distill| {
        let cfg = TrainConfig { distill, ..micro(1) };
        let (opts, log) = train_opts(None);
        let mut trainer = Trainer::new(cfg, data.clone(), opts).unwrap();
        assert!(trainer.distill_adapters().is_none());
        trainer.run().unwrap();
        (weights_hash(&trainer), log_messages(&log))
    };
    let (trained, logs) = run(Some(d));
    assert_ne!(trained, run(None).0);
    assert_has_log(&logs, &["epoch 1: distillation vfm_rel "]);
}
