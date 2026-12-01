//! Dense distillation in the trainer (docs/MODEL.md §8.9) on a micro run.

mod common;

use std::path::Path;

use common::{
    StopAfter, log_messages, run_and_assert_resume_bit_exact, save_v2_iou_seed_checkpoint, shapes_cfg,
    synth_train_data, train_opts, weights_hash,
};
use folo_data::AugmentConfig;
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
use folo_vision::{DistillConfig, TrainConfig, TrainData, TrainOptions, Trainer};

fn data() -> TrainData {
    synth_train_data(&shapes_cfg(8, 2, 64, 3, &["circle", "square"]))
}

/// 8 training images at 64 px in batches of 4 (one optimizer step per batch), AdamW, no augmentation.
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

/// Exact weights hash of one epoch of [`micro`] without a teacher, derived on origin/main at 1436ad68 with AVX2+FMA.
const NO_TEACHER_HASHES: &[(&str, u64)] =
    &[("x86_64-windows-msvc", 0x350c_83fc_7129_2041), ("x86_64-linux-gnu", 0x2128_e27a_015f_8e8e)];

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

fn teacher_file(dir: &TestDir, nc: usize, seed: u64) -> String {
    let mut m = folo_vision::FoloModel::with_rng(
        folo_nn::io::ModelConfig::new("n", nc).unwrap(),
        &mut folo_core::rng::Rng::seed(seed),
    )
    .unwrap();
    m.set_classes((0..nc).map(|c| ["circle", "square", "star"][c].to_string()).collect()).unwrap();
    let path = dir.join(format!("teacher-{nc}-{seed}.folo"));
    m.save(&path).unwrap();
    path.to_string_lossy().into_owned()
}

fn v2_teacher_file(dir: &TestDir, nc: usize, seed: u64, head: HeadMode, iou_head: bool) -> String {
    let cfg = FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head);
    let mut m = FoloV2Model::with_rng(cfg, &mut folo_core::rng::Rng::seed(seed)).unwrap();
    m.set_classes((0..nc).map(|c| ["circle", "square", "star"][c].to_string()).collect()).unwrap();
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
fn a_run_without_a_teacher_is_unchanged() {
    let run = || {
        let mut t = Trainer::new(micro(1), data(), TrainOptions::default()).unwrap();
        t.run().unwrap();
        (weights_hash(&t), t)
    };
    let ((h, t), (again, _)) = (run(), run());
    assert_eq!(h, again, "a run without a teacher is not deterministic");
    let target = target();
    match NO_TEACHER_HASHES.iter().find(|(k, _)| *k == target).filter(|_| avx2_fma()) {
        Some(&(_, want)) => {
            assert_eq!(h, want, "{h:#018x} on {target}: diverged from origin/main ({want:#018x})")
        }
        None => {
            eprintln!("note: weights hash {h:#018x} not compared for {target} (AVX2+FMA: {})", avx2_fma())
        }
    }
    assert!(serde_json::to_value(t.config()).unwrap().get("distill").is_none());
    assert!(t.run_config()["train"].get("distill").is_none());
}

#[test]
fn a_teacher_trains_deterministically() {
    let dir = TestDir::new("distill-det");
    let teacher = teacher_file(&dir, 2, 7);
    let (plain, _) = train(micro(1));
    let with = with_teacher(micro(1), &teacher);
    let (a, log) = train(with.clone());
    assert_eq!(a, train(with).0, "deterministic");
    assert_ne!(a, plain);
    assert!(log.iter().any(|l| l.contains("distilling from") && l.contains("temperature 4")));
    let line = log.iter().find(|l| l.starts_with("epoch 1: distillation cls")).expect("epoch terms");
    assert!(line.contains("over 2 batches"), "{line}");
    let o2o = with_teacher(TrainConfig { head: HeadMode::O2o, ..micro(1) }, &teacher);
    let (o, _) = train(o2o.clone());
    assert_eq!(o, train(o2o).0);
    assert!(o != a && o != plain);
}

#[test]
fn a_resume_reloads_the_teacher_and_continues_bit_exactly() {
    let dir = TestDir::new("distill-resume");
    let teacher = teacher_file(&dir, 2, 8);
    let cfg = with_teacher(micro(2), &teacher);
    let (dir_a, dir_b) = (dir.join("a"), dir.join("b"));
    let (_, log_b2) = run_and_assert_resume_bit_exact(cfg, &data(), &dir_a, &dir_b, "distill resume");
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

    std::fs::remove_file(&teacher).unwrap();
    let e = Trainer::resume(
        dir_a.join("weights/last.folo"),
        data(),
        train_opts(None).0,
        ResumeOverrides::default(),
    )
    .err()
    .expect("teacher is gone")
    .to_string();
    assert!(e.contains("distill.teacher") && e.contains("does not exist"), "{e}");
}

#[test]
fn a_resume_can_turn_distillation_on() {
    let dir = TestDir::new("distill-resume-on");
    let teacher = teacher_file(&dir, 2, 10);
    let run = dir.join("r");
    let opts = TrainOptions { after_epoch: Some(Box::new(StopAfter(1))), ..train_opts(Some(&run)).0 };
    Trainer::new(micro(2), data(), opts).unwrap().run().unwrap();
    let ckpt = run.join("weights/last.folo");
    let saved = std::fs::read(&ckpt).unwrap();

    let mut plain = Trainer::resume(&ckpt, data(), train_opts(None).0, ResumeOverrides::default()).unwrap();
    plain.run().unwrap();
    assert!(plain.config().distill.is_none());

    std::fs::write(&ckpt, &saved).unwrap();
    let (opts, log) = train_opts(Some(&run));
    let over = ResumeOverrides { distill: Some(DistillConfig::new(&teacher)), ..Default::default() };
    let mut on = Trainer::resume(&ckpt, data(), opts, over).unwrap();
    on.run().unwrap();
    assert!(log_messages(&log).iter().any(|l| l.starts_with("epoch 2: distillation cls")));
    assert_ne!(weights_hash(&on), weights_hash(&plain));
    let stored = folo_nn::io::ModelFile::open(&ckpt).unwrap().checkpoint().unwrap().train.clone();
    assert_eq!(stored["distill"]["teacher"], teacher.as_str());
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(run.join("config.json")).unwrap()).unwrap();
    assert_eq!(config["train"]["distill"]["teacher"], teacher.as_str());
}

#[test]
fn incompatible_teachers_and_bad_settings_are_errors() {
    let dir = TestDir::new("distill-bad");
    let (three, two) = (teacher_file(&dir, 3, 9), teacher_file(&dir, 2, 9));
    let missing = dir.join("nowhere.folo").to_string_lossy().into_owned();
    let set = |d: DistillConfig| TrainConfig { distill: Some(d), ..micro(1) };
    for (cfg, needles) in [
        (with_teacher(micro(1), &three), vec!["nc 3", "student 2"]),
        (with_teacher(micro(1), &missing), vec!["does not exist"]),
        (set(DistillConfig { temperature: 0.0, ..DistillConfig::new(&two) }), vec!["distill.temperature"]),
        (set(DistillConfig { dfl_gain: -1.0, ..DistillConfig::new(&two) }), vec!["distill.dfl_gain"]),
    ] {
        let e = Trainer::new(cfg, data(), TrainOptions::default()).err().expect("refused").to_string();
        assert!(needles.iter().all(|n| e.contains(n)), "{e}");
    }
}

#[test]
fn the_runs_own_checkpoint_is_not_a_teacher() {
    let dir = TestDir::new("distill-own");
    let teacher = teacher_file(&dir, 2, 11);
    let run = dir.join("r");
    std::fs::create_dir_all(run.join("weights")).unwrap();
    for name in ["last.folo", "best.folo"] {
        std::fs::copy(&teacher, run.join("weights").join(name)).unwrap();
    }
    let new = |t: &Path| {
        Trainer::new(with_teacher(micro(1), &t.to_string_lossy()), data(), train_opts(Some(&run)).0)
    };
    for own in [run.join("weights/last.folo"), run.join("weights/../weights/best.folo")] {
        let e = new(&own).err().expect("refused").to_string();
        assert!(e.contains("this run's own checkpoint") && e.contains("distill.teacher"), "{e}");
    }
    let copy = run.join("teacher.folo");
    std::fs::copy(run.join("weights/last.folo"), &copy).unwrap();
    assert!(new(&copy).is_ok());
    let own = run.join("weights/last.folo").to_string_lossy().into_owned();
    assert!(Trainer::new(with_teacher(micro(1), &own), data(), train_opts(None).0).is_ok());
}

#[test]
fn stored_configs_with_and_without_distill_load() {
    let mut old = serde_json::to_value(TrainConfig::default()).unwrap();
    old.as_object_mut().unwrap().remove("distill");
    assert_eq!(serde_json::from_value::<TrainConfig>(old).unwrap().distill, None);
    let with = with_teacher(TrainConfig::default(), "folo-s-coco");
    let v = serde_json::to_value(&with).unwrap();
    assert_eq!(
        v["distill"],
        serde_json::json!({ "teacher": "folo-s-coco", "cls_gain": 0.5, "dfl_gain": 1.5, "temperature": 4.0 })
    );
    assert_eq!(serde_json::from_value::<TrainConfig>(v).unwrap(), with);
}

#[test]
fn folo2_distillation_same_and_cross_family_deterministic() {
    let dir = TestDir::new("distill-v2-det");
    let v2_teacher = v2_teacher_file(&dir, 2, 17, HeadMode::O2m, false);
    let v1_teacher = teacher_file(&dir, 2, 19);

    let (v2_plain, _) = train(micro_v2(1));
    let v2_from_v2 = with_teacher(micro_v2(1), &v2_teacher);
    let (h_v2_v2, log) = train(v2_from_v2.clone());
    assert_eq!(h_v2_v2, train(v2_from_v2).0);
    assert_ne!(h_v2_v2, v2_plain);
    assert!(log.iter().any(|l| l.contains("distilling from") && l.contains("folo2-n")));
    assert!(
        log.iter().find(|l| l.starts_with("epoch 1: distillation cls")).unwrap().contains("over 2 batches")
    );

    let v2_o2o = with_teacher(TrainConfig { head: HeadMode::O2o, ..micro_v2(1) }, &v2_teacher);
    let (h_o2o, _) = train(v2_o2o.clone());
    assert!(h_o2o == train(v2_o2o).0 && h_o2o != h_v2_v2 && h_o2o != v2_plain);

    let v1_to_v2 = with_teacher(micro_v2(1), &v1_teacher);
    let (h_12, _) = train(v1_to_v2.clone());
    assert!(h_12 == train(v1_to_v2).0 && h_12 != v2_plain && h_12 != h_v2_v2);

    let (v1_plain, _) = train(micro(1));
    let v2_to_v1 = with_teacher(micro(1), &v2_teacher);
    let (h_21, log_21) = train(v2_to_v1.clone());
    assert!(h_21 == train(v2_to_v1).0 && h_21 != v1_plain && log_21.iter().any(|l| l.contains("folo2-n")));

    let bad_v2 = v2_teacher_file(&dir, 3, 21, HeadMode::O2m, false);
    let err = Trainer::new(with_teacher(micro_v2(1), &bad_v2), data(), TrainOptions::default())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("nc 3") && err.contains("student 2"), "{err}");
}

#[test]
fn folo2_distillation_with_iou_head_context_and_resume() {
    let dir = TestDir::new("distill-v2-iou-resume");
    let teacher = v2_teacher_file(&dir, 2, 29, HeadMode::O2o, true);
    let ckpt_seed = dir.join("iou-seed.folo");
    save_v2_iou_seed_checkpoint(&ckpt_seed, &micro_v2(1), &data());

    let run_iou = |over: ResumeOverrides| -> u64 {
        let mut t = Trainer::resume(&ckpt_seed, data(), TrainOptions::default(), over).unwrap();
        assert!(t.model_v2().unwrap().config().iou_head);
        t.run().unwrap();
        weights_hash(&t)
    };

    let h_no_kd = run_iou(ResumeOverrides::default());
    let over_kd = ResumeOverrides { distill: Some(DistillConfig::new(&teacher)), ..Default::default() };
    let h_kd = run_iou(over_kd.clone());
    assert!(h_kd == run_iou(over_kd) && h_kd != h_no_kd);

    let mut ctx_d = DistillConfig::new(&teacher);
    (ctx_d.bckd_gamma, ctx_d.gt_verify) = (0.5, true);
    let over_ctx = ResumeOverrides { distill: Some(ctx_d), ..Default::default() };
    let h_ctx = run_iou(over_ctx.clone());
    assert!(h_ctx == run_iou(over_ctx) && h_ctx != h_kd);

    let (_, log_b2) = run_and_assert_resume_bit_exact(
        with_teacher(micro_v2(2), &teacher),
        &data(),
        &dir.join("a"),
        &dir.join("b"),
        "folo2 distill resume",
    );
    assert!(log_messages(&log_b2).iter().any(|l| l.contains("distilling from")));
}
