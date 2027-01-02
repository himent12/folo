//! Dense distillation in the trainer (v1/v2, CWD, CrossKD, IoU KD, VFM P5/P4/P3/rel, multi-teacher & weights).

use std::path::Path;

use super::check_exports;
use crate::common::{
    EventLog, StopAfter, log_messages, micro_train_cfg, module_bits, run_and_assert_resume_bit_exact,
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

/// Exact weights hash of one epoch of [`micro`] without a teacher on AVX2+FMA.
const NO_TEACHER_HASHES: &[(&str, u64)] =
    &[("x86_64-windows-msvc", 0x9918_848f_6d63_6c94), ("x86_64-linux-gnu", 0x9918_848f_6d63_6c94)];

fn data() -> TrainData {
    synth_train_data(&shapes_cfg(8, 2, 64, 3, &["circle", "square"]))
}
fn micro(epochs: u32) -> TrainConfig {
    TrainConfig { nbs: 4, ..micro_train_cfg(epochs) }
}
fn micro_v2(epochs: u32) -> TrainConfig {
    TrainConfig { arch: "folo2-n".into(), ..micro(epochs) }
}
fn b2(base: TrainConfig) -> TrainConfig {
    TrainConfig { batch: 2, nbs: 2, workers: 0, ..base }
}
fn tiny_shapes(seed: u64) -> TrainData {
    synth_train_data(&shapes_cfg(2, 1, 64, seed, &["circle", "square"]))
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
fn v2_teacher_file(dir: &TestDir, nc: usize, seed: u64, head: HeadMode, iou_head: bool) -> String {
    save_teacher(
        dir,
        FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head),
        seed,
        false,
    )
}
pub(super) fn fused_teacher(dir: &TestDir, scale: &str, seed: u64, iou_head: bool) -> String {
    save_teacher(
        dir,
        FoloV2Config::new(scale, 2).unwrap().with_head(HeadMode::O2m).with_iou_head(iou_head),
        seed,
        true,
    )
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
fn stop_at_one(dir: &Path, cfg: TrainConfig, data: TrainData) -> Trainer {
    let mut t = Trainer::new(
        cfg,
        data,
        TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(dir)).0 },
    )
    .unwrap();
    t.run().unwrap();
    t
}
fn resume_with(
    dir: &Path,
    data: TrainData,
    distill: DistillConfig,
    stop: Option<u32>,
) -> (Trainer, EventLog) {
    let (mut opts, log) = train_opts(Some(dir));
    opts.after_epoch = stop.map(|e| Box::new(StopAfter(e)) as _);
    (
        Trainer::resume(
            dir.join("weights/last.folo"),
            data,
            opts,
            ResumeOverrides { distill: Some(distill), ..Default::default() },
        )
        .unwrap(),
        log,
    )
}
#[track_caller]
fn assert_rejected(result: folo_vision::Result<Trainer>, expected: &str) {
    let err = result.err().expect("expected rejection");
    assert!(err.to_string().contains(expected), "expected {expected:?}, got {err}");
}
#[track_caller]
fn assert_has_log(msgs: &[String], needles: &[&str]) {
    assert!(msgs.iter().any(|l| needles.iter().all(|n| l.contains(n))), "missing {needles:?} in {msgs:?}");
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
        let ad = t.distill_adapters().expect("adapters");
        check(ad);
        ad
    })
}
fn adapter_names(ckpt: &Path) -> Vec<String> {
    let names: Vec<_> =
        ModelFile::open(ckpt).unwrap().tensor_infos().iter().map(|i| i.name.clone()).collect();
    assert!(!names.iter().any(|n| n.starts_with("ema.distill_adapter.")));
    names
}
fn assert_no_adapters(path: &Path) {
    assert!(
        !ModelFile::open(path).unwrap().tensor_infos().iter().any(|i| i.name.contains("distill_adapter"))
    );
}

#[test]
fn distill_no_teacher_baseline_determinism_resume_and_validation() {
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

    let dir = TestDir::new("distill-v1");
    let teacher = teacher_file(&dir, 2, 7);
    let with = with_teacher(micro(1), &teacher);
    let (a, log) = train(with.clone());
    assert!(a == train(with).0 && a != plain);
    assert_has_log(&log, &["distilling from", "temperature 4"]);
    assert_has_log(&log, &["epoch 1: distillation cls", "over 2 batches"]);
    let o2o = with_teacher(TrainConfig { head: HeadMode::O2o, ..micro(1) }, &teacher);
    let (o, _) = train(o2o.clone());
    assert!(o == train(o2o).0 && o != a && o != plain);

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
fn folo2_distill_cross_family_iou_head_ensemble_and_teacher_weights() {
    let dir = TestDir::new("distill-v2-all");
    let (v2_t, v1_t) = (v2_teacher_file(&dir, 2, 17, HeadMode::O2m, false), teacher_file(&dir, 2, 19));
    let (v2_plain, _) = train(micro_v2(1));
    let (h_v2_v2, log) = train(with_teacher(micro_v2(1), &v2_t));
    assert!(h_v2_v2 == train(with_teacher(micro_v2(1), &v2_t)).0 && h_v2_v2 != v2_plain);
    assert_has_log(&log, &["folo2-n"]);
    let (h_o2o, _) = train(with_teacher(TrainConfig { head: HeadMode::O2o, ..micro_v2(1) }, &v2_t));
    let (h_12, _) = train(with_teacher(micro_v2(1), &v1_t));
    let (h_21, _) = train(with_teacher(micro(1), &v2_t));
    assert!(h_o2o != h_v2_v2 && h_12 != v2_plain && h_12 != h_v2_v2 && h_21 != train(micro(1)).0);
    assert_rejected(
        Trainer::new(
            with_teacher(micro_v2(1), &v2_teacher_file(&dir, 3, 21, HeadMode::O2m, false)),
            data(),
            TrainOptions::default(),
        ),
        "nc 3",
    );

    // v2 iou_head + BCKD/GT-verify + iou_gain validation/multi-teacher/resume
    let (t_iou1, t_iou2, t_no_iou) = (
        v2_teacher_file(&dir, 2, 29, HeadMode::O2o, true),
        v2_teacher_file(&dir, 2, 30, HeadMode::O2m, true),
        v2_teacher_file(&dir, 2, 31, HeadMode::O2m, false),
    );
    let ckpt_seed = dir.join("iou-seed.folo");
    save_v2_iou_seed_checkpoint(&ckpt_seed, &micro_v2(1), &data());
    let run_iou = |over: ResumeOverrides| {
        let mut t = Trainer::resume(&ckpt_seed, data(), TrainOptions::default(), over).unwrap();
        assert!(t.model_v2().unwrap().config().iou_head);
        t.run().unwrap();
        weights_hash(&t)
    };
    let h_no_kd = run_iou(ResumeOverrides::default());
    let h_kd = run_iou(ResumeOverrides { distill: Some(DistillConfig::new(&t_iou1)), ..Default::default() });
    let h_ctx = run_iou(ResumeOverrides {
        distill: Some(DistillConfig { bckd_gamma: 0.5, gt_verify: true, ..DistillConfig::new(&t_iou1) }),
        ..Default::default()
    });
    assert!(h_kd != h_no_kd && h_ctx != h_kd);

    let d_iou = DistillConfig { iou_gain: 1.0, ..DistillConfig::new(&t_iou1) };
    for bad in [
        TrainConfig { distill: Some(d_iou.clone()), ..micro(1) },
        TrainConfig { distill: Some(d_iou.clone()), ..micro_v2(1) },
    ] {
        assert_rejected(Trainer::new(bad, data(), TrainOptions::default()), "v2_iou_head");
    }
    let student_iou =
        |epochs, distill| TrainConfig { v2_iou_head: Some(true), distill: Some(distill), ..micro_v2(epochs) };
    for bad_t in [&t_no_iou, &format!("{t_no_iou},{t_no_iou}")] {
        assert_rejected(
            Trainer::new(
                student_iou(1, DistillConfig { iou_gain: 1.0, ..DistillConfig::new(bad_t) }),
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
    let (_, log_ir) = run_and_assert_resume_bit_exact(
        student_iou(2, d_iou),
        &data(),
        &dir.join("iou-a"),
        &dir.join("iou-b"),
        "iou resume",
    );
    assert_has_log(&log_messages(&log_ir), &["epoch 2: distillation cls", " iou "]);
    let d_ens = DistillConfig { iou_gain: 1.0, ..DistillConfig::new(format!("{t_iou1},{t_iou2}")) };
    let (h_ens, log_ens) = train(student_iou(1, d_ens.clone()));
    assert!(h_ens == train(student_iou(1, d_ens)).0 && h_ens != h_iou);
    assert_has_log(&log_ens, &["iou_gain 1 (2/2 teachers)"]);
    let (h_mix, log_mix) = train(student_iou(
        1,
        DistillConfig { iou_gain: 0.5, ..DistillConfig::new(format!("{t_no_iou},{t_iou1}")) },
    ));
    assert!(h_mix != h_zero);
    assert_has_log(&log_mix, &["iou_gain 0.5 (1/2 teachers)"]);

    // Multi-teacher ensemble + CWD resume override + weighted teachers
    let (ft1, ft2) = (fused_teacher(&dir, "n", 201, true), fused_teacher(&dir, "s", 202, true));
    let spec = format!("{ft1},{ft2}");
    let (h1, _) = train(with_teacher(micro_v2(1), &ft1));
    let (h2, _) = train(with_teacher(micro_v2(1), &ft2));
    let ens_cfg = TrainConfig {
        distill: Some(DistillConfig {
            cwd_gain: 0.5,
            background_cls_scale: 0.5,
            ..DistillConfig::new(&spec)
        }),
        ..micro_v2(1)
    };
    let (h_ea, log_ea) = train(ens_cfg.clone());
    assert!(h_ea == train(ens_cfg).0 && h_ea != h1 && h_ea != h2);
    assert_has_log(&log_ea, &["2-teacher ensemble"]);
    assert_has_log(&log_ea, &["CWD target primary teacher 0"]);

    let cwd_dir = dir.join("resume-cwd");
    stop_at_one(&cwd_dir, micro_v2(2), data());
    let (mut rc, log_rc) = resume_with(
        &cwd_dir,
        data(),
        DistillConfig { cwd_gain: 0.5, cross_kd_gain: 0.25, ..DistillConfig::new(&ft2) },
        None,
    );
    assert!(
        rc.distill_adapters().is_some_and(|a| a.has_cwd() && !a.has_cross_kd())
            && rc.run().unwrap().epochs_completed == 2
    );
    assert_has_log(&log_messages(&log_rc), &["epoch 2: distillation cls", "cwd "]);

    let w_cfg = |epochs, ws| {
        student_iou(epochs, DistillConfig { iou_gain: 0.5, teacher_weights: ws, ..DistillConfig::new(&spec) })
    };
    let (h_eq, log_eq) = train(w_cfg(1, None));
    let ((hw_a, log_wa), (hw_a2, _), (hw_flip, _)) = (
        train(w_cfg(1, Some(vec![4.0, 1.0]))),
        train(w_cfg(1, Some(vec![0.8, 0.2]))),
        train(w_cfg(1, Some(vec![0.2, 0.8]))),
    );
    assert!(!log_eq.iter().any(|l| l.contains("w=")) && hw_a == hw_a2 && hw_a != h_eq && hw_a != hw_flip);
    assert_has_log(&log_wa, &["2-teacher ensemble", "w=0.800", "w=0.200"]);
    let (_, log_wb) = run_and_assert_resume_bit_exact(
        w_cfg(2, Some(vec![0.75, 0.25])),
        &data(),
        &dir.join("w-a"),
        &dir.join("w-b"),
        "weighted resume",
    );
    assert_has_log(&log_messages(&log_wb), &["w=0.750", "w=0.250"]);
    assert_eq!(
        ModelFile::open(dir.join("w-b/weights/last.folo")).unwrap().checkpoint().unwrap().train["distill"]["teacher_weights"],
        serde_json::json!([0.75, 0.25])
    );

    let ov_dir = dir.join("w-override");
    stop_at_one(&ov_dir, w_cfg(2, None), data());
    let bad_ov = DistillConfig { teacher_weights: Some(vec![0.5, 0.3, 0.2]), ..DistillConfig::new(&spec) };
    for err in [
        Trainer::resume(
            ov_dir.join("weights/last.folo"),
            data(),
            TrainOptions::default(),
            ResumeOverrides { distill: Some(bad_ov), ..Default::default() },
        )
        .err()
        .unwrap(),
        Trainer::new(w_cfg(1, Some(vec![1.0])), data(), TrainOptions::default()).err().unwrap(),
    ] {
        assert!(err.code() == "invalid_config" && err.to_string().contains("expected 2"));
    }
    let (mut rw, log_rw) = resume_with(
        &ov_dir,
        data(),
        DistillConfig { iou_gain: 0.5, teacher_weights: Some(vec![0.9, 0.1]), ..DistillConfig::new(&spec) },
        None,
    );
    assert_eq!(rw.run().unwrap().epochs_completed, 2);
    assert_has_log(&log_messages(&log_rw), &["w=0.900", "w=0.100"]);
}

#[test]
fn cwd_cross_kd_cosine_anneal_and_close_scale_resume() {
    let dir = TestDir::new("distill-cwd-anneal");
    // 1. folo2-l -> folo2-n CWD + CrossKD & folo2-s -> folo-n compact CWD + CrossKD
    let (tl, ts) = (fused_teacher(&dir, "l", 101, false), fused_teacher(&dir, "s", 109, false));
    let check_cwd = |sub: &str, cfg: TrainConfig, seed, needles: &[&str]| {
        let (da, db) = (dir.join(format!("{sub}-a")), dir.join(format!("{sub}-b")));
        let (ma, mb) = check_adapter_resume(cfg, &tiny_shapes(seed), &da, &db, sub, |ad| {
            assert!(ad.has_cwd() && ad.has_cross_kd())
        });
        assert_has_log(&ma, needles);
        assert_has_log(&ma, &["epoch 1: distillation cls", "cwd "]);
        assert_has_log(&mb, &["epoch 2: distillation cls", "cwd "]);
        let ckpt = da.join("weights/last.folo");
        let names = adapter_names(&ckpt);
        for p in ["distill_adapter.cwd.", "distill_adapter.cross_box.", "distill_adapter.cross_cls."] {
            assert!(names.iter().any(|n| n.starts_with(p)));
        }
        ckpt
    };
    let ckpt_v2 = check_cwd(
        "v2-cwd",
        TrainConfig {
            distill: Some(DistillConfig {
                cwd_gain: 0.75,
                cwd_temperature: 3.5,
                cross_kd_gain: 0.5,
                ..DistillConfig::new(&tl)
            }),
            ..b2(micro_v2(2))
        },
        13,
        &["cwd_gain 0.75 (T=3.5)", "cross_kd_gain 0.5 (1x1 adapted)"],
    );
    check_exports(&ckpt_v2, true, 99);

    let ckpt_v1 = check_cwd(
        "v1-cwd",
        TrainConfig {
            arch: "folo-n".into(),
            compact_box: Some(true),
            distill: Some(DistillConfig { cwd_gain: 0.5, cross_kd_gain: 0.5, ..DistillConfig::new(&ts) }),
            ..b2(micro(2))
        },
        17,
        &["cwd_gain 0.5", "cross_kd_gain 0.5 (1x1 adapted)"],
    );
    let exported = dir.join("v1_compact_exported.folo");
    folo_nn::io::FoloFile::open(&ckpt_v1)
        .unwrap()
        .export(&exported, folo_nn::io::FloatDType::F32, false)
        .unwrap();
    assert_no_adapters(&exported);
    let mut ref_mc = folo_nn::io::ModelConfig::new("n", 2).unwrap();
    ref_mc.compact_box = true;
    let loaded = folo_vision::model::Detector::open(&exported).unwrap();
    assert_eq!(
        folo_nn::Module::num_parameters(&loaded),
        folo_nn::Module::num_parameters(&folo_vision::FoloModel::new(ref_mc).unwrap())
    );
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

    // 2. Cosine annealing resume + fractional close_scale equivalence + close_scale=0 stop at mosaic close
    let t_v1 = teacher_file(&dir, 2, 123);
    let mut cos_cfg = crate::common::cpu_tiny_train_cfg(3);
    cos_cfg.augment.mosaic = 0.0;
    cos_cfg.backbone_layer_decay = 0.75;
    cos_cfg.distill = Some(DistillConfig {
        anneal: folo_vision::DistillAnneal::Cosine,
        close_scale: 0.0,
        ..DistillConfig::new(&t_v1)
    });
    let (full, res) = run_and_assert_resume_bit_exact(
        cos_cfg,
        &tiny_shapes(17),
        &dir.join("cos-f"),
        &dir.join("cos-r"),
        "cosine",
    );
    for log in [full, res] {
        let msgs = log_messages(&log);
        assert_has_log(&msgs, &["epoch 2: distillation cls"]);
        assert!(!msgs.iter().any(|l| l.starts_with("epoch 3: distillation")));
    }
    let cos_file = ModelFile::open(dir.join("cos-r/weights/last.folo")).unwrap();
    let stored = &cos_file.checkpoint().unwrap().train["distill"];
    assert_eq!(
        (&stored["anneal"], &stored["cls_gain"]),
        (&serde_json::json!("cosine"), &serde_json::json!(0.5))
    );

    let tiny = tiny_shapes(17);
    let run_scale = |scale, cls_gain, dfl_gain| {
        let mut cfg = crate::common::cpu_tiny_train_cfg(1);
        (cfg.augment.mosaic, cfg.augment.close_mosaic_fixed) = (1.0, Some(1));
        cfg.distill =
            Some(DistillConfig { close_scale: scale, cls_gain, dfl_gain, ..DistillConfig::new(&t_v1) });
        let (opts, log) = train_opts(None);
        let mut t = Trainer::new(cfg, tiny.clone(), opts).unwrap();
        t.run().unwrap();
        (
            weights_hash(&t),
            log_messages(&log).into_iter().find(|l| l.starts_with("epoch 1: distillation cls")).unwrap(),
        )
    };
    let scaled = run_scale(0.25, 2.0, 3.0);
    assert!(scaled == run_scale(1.0, 0.5, 0.75) && scaled.1 != run_scale(1.0, 2.0, 3.0).1);

    let mut close_cfg = b2(micro(2));
    (close_cfg.augment.mosaic, close_cfg.augment.close_mosaic) = (1.0, 1);
    close_cfg.distill = Some(DistillConfig {
        cwd_gain: 0.5,
        cross_kd_gain: 0.5,
        close_scale: 0.0,
        background_cls_scale: 0.25,
        ..DistillConfig::new(fused_teacher(&dir, "n", 117, false))
    });
    let (cf, cr) =
        check_adapter_resume(close_cfg, &tiny, &dir.join("cl-f"), &dir.join("cl-r"), "close=0", |ad| {
            assert!(ad.has_cwd())
        });
    assert!(cf.iter().any(|l| l.starts_with("epoch 1: distillation cls")));
    assert!(![cf, cr].iter().flatten().any(|l| l.starts_with("epoch 2: distillation")));
    let cl_file = ModelFile::open(dir.join("cl-r/weights/last.folo")).unwrap();
    let st_cl = &cl_file.checkpoint().unwrap().train["distill"];
    for (k, v) in [("close_scale", 0.0), ("background_cls_scale", 0.25), ("cls_gain", 0.5), ("cwd_gain", 0.5)]
    {
        assert_eq!(st_cl[k], v, "{k}");
    }
}

fn vfm_data(dir: &TestDir, seed: u64) -> (TrainData, Vec<String>) {
    let (data, mut files) = crate::common::yolo_data(dir, shapes_cfg(4, 2, 64, seed, &["circle", "square"]));
    assert_eq!(files.len(), 4);
    files.pop(); // omit 4th image to exercise missing-file mask
    (data, files)
}
fn vfm_bank(dir: &TestDir, channels: usize, files: &[String]) -> String {
    crate::common::write_vfm_bank(
        &dir.join(format!("vfm_c{channels}")),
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
fn vfm_p5_dual_p4_p5_multiscale_relation_lifecycle_and_zero_export_cost() {
    let dir = TestDir::new("distill-vfm-all");
    let (disk_data, files) = vfm_data(&dir, 31);
    let (spec8, spec12) = (vfm_bank(&dir, 8, &files), vfm_bank(&dir, 12, &files));
    let base_b2 = |epochs| b2(micro_v2(epochs));

    // 1. Standalone VFM P5 with workers=2, MuSGD change, combined CWD+VFM, and resume-enable-VFM
    let vfm_cfg =
        TrainConfig { workers: 2, distill: Some(DistillConfig::new_vfm(spec12.clone(), 1.0)), ..base_b2(2) };
    let (ma, mb) = check_adapter_resume(
        vfm_cfg,
        &disk_data,
        &dir.join("vfm-a"),
        &dir.join("vfm-b"),
        "standalone VFM",
        |ad| assert!(ad.has_vfm() && !ad.has_cwd() && !ad.has_cross_kd()),
    );
    assert_has_log(&ma, &["VFM dense feature distillation", "matched 3/4 training images"]);
    assert!(ma.iter().any(|l| l.starts_with("epoch 1: distillation vfm ") && !l.contains(" cls ")));
    assert_has_log(&mb, &["epoch 2: distillation vfm "]);
    let ckpt = dir.join("vfm-a/weights/last.folo");
    let names = adapter_names(&ckpt);
    assert!(
        names.iter().any(|n| n == "distill_adapter.vfm_p5.weight")
            && names.iter().any(|n| n == "distill_adapter.vfm_p5.bias")
    );
    check_exports(&ckpt, true, 99);

    let run_disk = |cfg| {
        let mut t = Trainer::new(cfg, disk_data.clone(), TrainOptions::default()).unwrap();
        t.run().unwrap();
        weights_hash(&t)
    };
    let musgd = TrainConfig { optimizer: OptimizerChoice::Musgd, lr0: 0.01, ..base_b2(1) };
    assert_ne!(
        run_disk(musgd.clone()),
        run_disk(TrainConfig { distill: Some(DistillConfig::new_vfm(spec12.clone(), 1.0)), ..musgd })
    );

    let teacher_s = fused_teacher(&dir, "s", 303, false);
    let comb_d = DistillConfig {
        cwd_gain: 0.5,
        vfm_dir: Some(spec12.clone()),
        vfm_gain: 1.0,
        ..DistillConfig::new(&teacher_s)
    };
    let (log_comb, _) = run_and_assert_resume_bit_exact_with(
        TrainConfig { distill: Some(comb_d), ..base_b2(2) },
        &disk_data,
        &dir.join("comb-a"),
        &dir.join("comb-b"),
        "CWD+VFM",
        |t| assert!(t.distill_adapters().is_some_and(|ad| ad.has_cwd() && ad.has_vfm())),
        |_| {},
    );
    assert_has_log(&log_messages(&log_comb), &["epoch 1: distillation cls", "cwd ", "vfm "]);

    let res_dir = dir.join("resume-vfm");
    stop_at_one(&res_dir, base_b2(2), disk_data.clone());
    let (mut rv, log_rv) =
        resume_with(&res_dir, disk_data.clone(), DistillConfig::new_vfm(spec12.clone(), 0.8), None);
    assert!(
        rv.distill_adapters().is_some_and(|a| a.has_vfm() && !a.has_cwd())
            && rv.run().unwrap().epochs_completed == 2
    );
    assert_has_log(&log_messages(&log_rv), &["epoch 2: distillation vfm "]);

    // 2. Dual-scale P4+P5 on v1 & v2 + standalone P4-only
    for (tag, base_cfg, is_v2) in [("v1", micro(2), false), ("v2", micro_v2(2), true)] {
        let dual_cfg = TrainConfig {
            batch: 2,
            nbs: 2,
            workers: 2,
            save_every_steps: 1,
            distill: Some(DistillConfig::new_vfm_dual(spec8.clone(), 1.0, 0.5)),
            ..base_cfg.clone()
        };
        let (da, db) = (dir.join(format!("{tag}-d-a")), dir.join(format!("{tag}-d-b")));
        let (ma, mb) = check_adapter_resume(dual_cfg, &disk_data, &da, &db, tag, |ad| {
            assert!(ad.has_vfm_p5() && ad.has_vfm_p4() && !ad.has_cwd())
        });
        assert_has_log(&ma, &["vfm_gain 1, vfm_p4_gain 0.5"]);
        assert_has_log(&ma, &["epoch 1: distillation vfm ", " vfm_p4 "]);
        assert_has_log(&mb, &["epoch 2: distillation vfm ", " vfm_p4 "]);
        let best = da.join("weights/best.folo");
        let nms = adapter_names(&best);
        for s in ["vfm_p5.weight", "vfm_p4.weight", "vfm_p4.bias"] {
            assert!(nms.contains(&format!("distill_adapter.{s}")));
        }
        assert_no_adapters(&da.join("weights/step.folo"));
        check_exports(&best, is_v2, 77);

        let plain_cfg = b2(TrainConfig { epochs: 1, ..base_cfg });
        let (opts_p4, log_p4) = train_opts(None);
        let mut t_p4 = Trainer::new(
            TrainConfig {
                distill: Some(DistillConfig::new_vfm_dual(spec8.clone(), 0.0, 0.75)),
                ..plain_cfg.clone()
            },
            disk_data.clone(),
            opts_p4,
        )
        .unwrap();
        assert!(t_p4.distill_adapters().is_some_and(|ad| !ad.has_vfm_p5() && ad.has_vfm_p4()));
        t_p4.run().unwrap();
        assert_ne!(run_disk(plain_cfg), weights_hash(&t_p4));
        assert!(
            log_messages(&log_p4)
                .iter()
                .any(|l| l.starts_with("epoch 1: distillation vfm_p4 ") && !l.contains(" vfm "))
        );
    }

    // 3. Adapter lifecycle across resumes: P5(c=8) -> +P4(c=8) -> swap(c=12) -> drop P4
    let lc_dir = dir.join("vfm-lc");
    let p5_bits = |t: &Trainer| module_bits(t.distill_adapters().unwrap().vfm_p5.as_ref().unwrap());
    let p5_ep1 = p5_bits(&stop_at_one(
        &lc_dir,
        TrainConfig { distill: Some(DistillConfig::new_vfm(spec8.clone(), 1.0)), ..base_b2(4) },
        disk_data.clone(),
    ));
    let (mut t_add, log_add) = resume_with(
        &lc_dir,
        disk_data.clone(),
        DistillConfig::new_vfm_dual(spec8.clone(), 1.0, 0.5),
        Some(2),
    );
    assert!(
        t_add.distill_adapters().is_some_and(|a| a.has_vfm_p5() && a.has_vfm_p4())
            && p5_bits(&t_add) == p5_ep1
    );
    t_add.run().unwrap();
    assert_has_log(&log_messages(&log_add), &["epoch 2: distillation vfm ", " vfm_p4 "]);

    let (mut t_rep, _) = resume_with(
        &lc_dir,
        disk_data.clone(),
        DistillConfig::new_vfm_dual(spec12.clone(), 1.0, 0.5),
        Some(3),
    );
    let ad_rep = t_rep.distill_adapters().unwrap();
    assert_eq!(
        (ad_rep.vfm_p5.as_ref().unwrap().weight.dims()[0], ad_rep.vfm_p4.as_ref().unwrap().weight.dims()[0]),
        (12, 12)
    );
    t_rep.run().unwrap();
    let p5_ep3 = p5_bits(&t_rep);

    let (mut t_drop, log_drop) =
        resume_with(&lc_dir, disk_data.clone(), DistillConfig::new_vfm(spec12, 1.0), None);
    assert!(
        t_drop.distill_adapters().is_some_and(|a| a.has_vfm_p5() && !a.has_vfm_p4())
            && p5_bits(&t_drop) == p5_ep3
            && t_drop.run().unwrap().epochs_completed == 4
    );
    assert!(
        log_messages(&log_drop)
            .iter()
            .any(|l| l.starts_with("epoch 4: distillation vfm ") && !l.contains("vfm_p4"))
    );

    // 4. Multiscale P3+P4+P5+rel with multi_scale=0.25 + standalone vfm_rel (no adapters)
    let seed = (0..64)
        .find(|&s| {
            folo_data::multi_scale_imgsz(96, 0.25, s, 0, 0) != folo_data::multi_scale_imgsz(96, 0.25, s, 0, 1)
        })
        .unwrap();
    let ms_cfg = TrainConfig {
        batch: 2,
        nbs: 2,
        imgsz: 96,
        multi_scale: 0.25,
        seed,
        distill: Some(DistillConfig {
            vfm_p3_gain: 0.25,
            vfm_rel_gain: 0.75,
            ..DistillConfig::new_vfm_dual(spec8.clone(), 1.0, 0.5)
        }),
        ..micro_v2(2)
    };
    let (mf, mr) = check_adapter_resume(
        ms_cfg,
        &disk_data,
        &dir.join("ms-f"),
        &dir.join("ms-r"),
        "multiscale VFM",
        |ad| assert!(ad.has_vfm_p3() && ad.has_vfm_p4() && ad.has_vfm_p5()),
    );
    for logs in [&mf, &mr] {
        assert_has_log(logs, &["epoch 2: distillation vfm ", " vfm_p4 ", " vfm_p3 ", " vfm_rel "]);
    }
    let last_ms = dir.join("ms-r/weights/last.folo");
    let nms = adapter_names(&last_ms);
    assert!(
        nms.iter().any(|n| n == "distill_adapter.vfm_p3.weight")
            && nms.iter().any(|n| n == "distill_adapter.vfm_p3.bias")
    );
    check_exports(&last_ms, true, 71);

    let run_rel = |distill| {
        let (opts, log) = train_opts(None);
        let mut t = Trainer::new(TrainConfig { distill, ..micro(1) }, disk_data.clone(), opts).unwrap();
        assert!(t.distill_adapters().is_none());
        t.run().unwrap();
        (weights_hash(&t), log_messages(&log))
    };
    let (rel_h, rel_logs) =
        run_rel(Some(DistillConfig { vfm_rel_gain: 1.0, ..DistillConfig::new_vfm(spec8, 0.0) }));
    assert_ne!(rel_h, run_rel(None).0);
    assert_has_log(&rel_logs, &["epoch 1: distillation vfm_rel "]);
}
