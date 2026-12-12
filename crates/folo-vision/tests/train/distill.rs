//! Dense distillation in the trainer (docs/MODEL.md §8.9) on a micro run.

use std::path::Path;

use crate::common::{
    StopAfter, log_messages, run_and_assert_resume_bit_exact, save_v2_iou_seed_checkpoint, shapes_cfg,
    synth_train_data, train_opts, weights_hash,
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
