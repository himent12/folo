//! End-to-end verification of NorMuon + Cautious MuSGD wiring in `Trainer` and the flagship `< 2.4M`-param
//! `folo2-n-plus` frontier detector recipe (`v2_plus`, `v2_iou_head`, `v2_fdr_loops=1`, `v2_mhc_neck`,
//! GO-LSD, STAL, NorMuon, Cautious MuSGD, and `BoxFusion::W2` validation).

use folo_api::RunStatus;
use folo_data::AugmentConfig;
use folo_nn::Module;
use folo_nn::io::{ModelFile, Namespace};
use folo_nn::optim::{MuonNormMode, NorMuonConfig};
use folo_vision::fusion::BoxFusion;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::{OptimizerChoice, ResumeOverrides};
use folo_vision::val::{ValConfig, validate_detector};
use folo_vision::{Error, TrainConfig, Trainer};

use crate::common::{StopAfter, assert_ckpts_eq, log_messages, shapes_cfg, synth_train_data, train_opts};
use crate::run_dir;

/// YOLO26n fused parameter count (`docs/BENCHMARKS.md`).
const YOLO26N_FUSED_PARAMS: usize = 2_408_932;

fn frontier_nano_train_cfg(epochs: u32) -> TrainConfig {
    let mut cfg = TrainConfig::for_arch("folo2-n");
    cfg.epochs = epochs;
    cfg.batch = 2;
    cfg.nbs = 2;
    cfg.imgsz = 64;
    cfg.device = "cpu".into();
    cfg.workers = 0;
    cfg.warmup_epochs = 0.0;
    cfg.augment = AugmentConfig::none();
    cfg.seed = 17;
    cfg.v2_plus = Some(true);
    cfg.v2_iou_head = Some(true);
    cfg.v2_fdr_loops = Some(1);
    cfg.v2_mhc_neck = Some(true);
    cfg.loss.golsd_weight = 0.5;
    cfg.loss.tal.stal_min_px = 16.0;
    cfg.musgd.normuon_beta2 = Some(0.95);
    cfg.musgd.cautious = true;
    cfg
}

#[test]
fn frontier_nano_plus_fused_param_budget_is_under_yolo26n() {
    let base_cfg = FoloV2Config::new("n", 80).unwrap();
    let mut base = FoloV2Model::new(base_cfg.clone()).unwrap();
    base.fuse().unwrap();
    let base_fused = base.num_parameters();

    let frontier_cfg = base_cfg.with_plus(true).with_iou_head(true).with_fdr_loops(1).with_mhc_neck(true);
    let mut frontier = FoloV2Model::new(frontier_cfg).unwrap();
    let unfused = frontier.num_parameters();
    frontier.fuse().unwrap();
    let fused = frontier.num_parameters();

    println!(
        "folo2-n-plus frontier nc=80 params: base_fused={base_fused}, frontier_unfused={unfused}, \
         frontier_fused={fused}, margin_under_yolo26n={}",
        YOLO26N_FUSED_PARAMS as isize - fused as isize
    );
    assert!(
        fused < YOLO26N_FUSED_PARAMS,
        "folo2-n + v2_plus + v2_iou_head + v2_fdr_loops=1 + v2_mhc_neck fused params ({fused}) \
         must be strictly < YOLO26n ({YOLO26N_FUSED_PARAMS})"
    );
}

#[test]
fn musgd_normuon_cautious_serde_validation_and_non_musgd_isolation() {
    // 1. Default configs omit `musgd.normuon_beta2` and `musgd.cautious` for byte-identical checkpoints,
    //    and legacy JSON omitting these keys (or `musgd` altogether) deserializes to `(None, false)`.
    for cfg in [TrainConfig::default(), TrainConfig::for_arch("folo2-n")] {
        let mut json = serde_json::to_value(&cfg).unwrap();
        let musgd = json["musgd"].as_object().unwrap();
        assert!(musgd.get("normuon_beta2").is_none(), "default JSON must omit musgd.normuon_beta2");
        assert!(musgd.get("cautious").is_none(), "default JSON must omit musgd.cautious");
        let back: TrainConfig = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back.musgd.normuon_beta2, None);
        assert!(!back.musgd.cautious);
        json.as_object_mut().unwrap().remove("musgd");
        let legacy: TrainConfig = serde_json::from_value(json).unwrap();
        assert_eq!(legacy.musgd.normuon_beta2, None);
        assert!(!legacy.musgd.cautious);
    }

    // 1b. Boundary `normuon_beta2 = Some(0.0)` is valid.
    let mut zero_b2 = frontier_nano_train_cfg(1);
    zero_b2.musgd.normuon_beta2 = Some(0.0);
    zero_b2.validate().unwrap();

    // 2. Opt-in values serialize and round-trip cleanly.
    let enabled = frontier_nano_train_cfg(1);
    let en_json = serde_json::to_value(&enabled).unwrap();
    assert_eq!(en_json["musgd"]["normuon_beta2"], serde_json::json!(0.95));
    assert_eq!(en_json["musgd"]["cautious"], serde_json::json!(true));
    let roundtrip: TrainConfig = serde_json::from_value(en_json).unwrap();
    assert_eq!(roundtrip.musgd.normuon_beta2, Some(0.95));
    assert!(roundtrip.musgd.cautious);

    // 3. Invalid `musgd.normuon_beta2` rejected by both `TrainConfig::validate` and `Trainer::new`.
    let td = synth_train_data(&shapes_cfg(2, 1, 64, 11, &["circle", "square"]));
    for bad in [1.0, 0.99999999, -0.1, f64::NAN, f64::INFINITY] {
        let mut cfg = frontier_nano_train_cfg(1);
        cfg.musgd.normuon_beta2 = Some(bad);
        let err = cfg.validate().unwrap_err();
        assert!(
            matches!(&err, Error::Config(m) if m.contains("musgd.normuon_beta2")),
            "expected Error::Config for beta2={bad}, got {err:?}"
        );
        let err_new = Trainer::new(cfg, td.clone(), train_opts(None).0).err().unwrap();
        assert!(
            matches!(&err_new, Error::Config(m) if m.contains("musgd.normuon_beta2")),
            "expected Trainer::new Error::Config for beta2={bad}, got {err_new:?}"
        );
    }

    // 4. `musgd.cautious` and `musgd.normuon_beta2` apply only to MuSGD, leaving AdamW, SGD, and
    //    `Auto` resolving to AdamW (`auto_rule = 3`) untouched.
    for (opt_choice, auto_rule) in
        [(OptimizerChoice::Adamw, 5), (OptimizerChoice::Sgd, 5), (OptimizerChoice::Auto, 3)]
    {
        let mut cfg = TrainConfig::for_arch_and_optimizer("folo2-n", opt_choice);
        cfg.auto_rule = auto_rule;
        cfg.epochs = 1;
        cfg.batch = 2;
        cfg.nbs = 2;
        cfg.imgsz = 64;
        cfg.device = "cpu".into();
        cfg.workers = 0;
        cfg.augment = AugmentConfig::none();
        cfg.musgd.normuon_beta2 = Some(0.95);
        cfg.musgd.cautious = true;
        let t = Trainer::new(cfg, td.clone(), train_opts(None).0).unwrap();
        assert!(
            t.param_groups().iter().all(|g| !g.cautious),
            "{opt_choice:?} (auto_rule={auto_rule}) groups must not inherit musgd.cautious"
        );
    }

    // 5. `backbone_lr_scale != 1.0` preserves `cautious = true` on split `.backbone` groups for MuSGD.
    let mut split_cfg = frontier_nano_train_cfg(1);
    split_cfg.backbone_lr_scale = 0.25;
    let t_split = Trainer::new(split_cfg, td, train_opts(None).0).unwrap();
    assert!(t_split.param_groups().iter().any(|g| g.name.ends_with(".backbone")));
    assert!(t_split.param_groups().iter().all(|g| g.cautious));
}

#[test]
fn frontier_nano_normuon_cautious_resume_bit_exact_and_w2_val() {
    // 2 train images, batch=2, nbs=2 => 1 optimizer step per epoch.
    // Uninterrupted 3-step run vs (2 steps -> save checkpoint -> Trainer::resume -> 1 step).
    let ds = shapes_cfg(2, 2, 64, 23, &["circle", "square"]);
    let td = synth_train_data(&ds);
    let cfg = frontier_nano_train_cfg(3);

    let dir_a = run_dir("frontier-normuon-a");
    let dir_b = run_dir("frontier-normuon-b");

    // Uninterrupted 3-step run.
    let (opts_a, log_a) = train_opts(Some(&dir_a));
    let mut a = Trainer::new(cfg.clone(), td.clone(), opts_a).unwrap();
    assert!(a.param_groups().iter().all(|g| g.cautious));
    let sum_a = a.run().unwrap();
    assert_eq!((sum_a.status, sum_a.epochs_completed, a.schedule().step()), (RunStatus::Completed, 3, 3));
    assert!(
        log_messages(&log_a).iter().any(|m| m.contains("normuon 0.95") && m.contains("cautious")),
        "expected startup log to report normuon 0.95 and cautious"
    );

    // Interrupted after 2 steps, checkpoint inspected, resumed for final 1 step.
    let (mut opts_b1, _) = train_opts(Some(&dir_b));
    opts_b1.after_epoch = Some(Box::new(StopAfter(2)));
    let mut b1 = Trainer::new(cfg, td.clone(), opts_b1).unwrap();
    let sum_b1 = b1.run().unwrap();
    assert_eq!((sum_b1.status, sum_b1.epochs_completed, b1.schedule().step()), (RunStatus::Stopped, 2, 2));

    let ckpt_b = dir_b.join("weights/last.folo");
    {
        let file = ModelFile::open(&ckpt_b).unwrap();
        let meta = file.checkpoint().unwrap();
        assert_eq!(meta.optim.step, 2);
        assert_eq!(meta.optim.muon_norm, Some(MuonNormMode::NorMuon(NorMuonConfig::new(0.95))));
        assert!(meta.optim.groups.iter().all(|g| g.cautious));
        assert_eq!(meta.train["musgd"]["normuon_beta2"], serde_json::json!(0.95));
        assert_eq!(meta.train["musgd"]["cautious"], serde_json::json!(true));
        let normuon_tensors: Vec<_> =
            file.names(Namespace::Optim).into_iter().filter(|n| n.ends_with(".normuon_v")).collect();
        assert!(!normuon_tensors.is_empty(), "checkpoint must persist optim.*.normuon_v state tensors");
    }

    let (opts_b2, _) = train_opts(Some(&dir_b));
    let mut b2 = Trainer::resume(&ckpt_b, td.clone(), opts_b2, ResumeOverrides::default()).unwrap();
    assert_eq!(b2.schedule().step(), 2);
    assert!(b2.param_groups().iter().all(|g| g.cautious));
    let sum_b2 = b2.run().unwrap();
    assert_eq!((sum_b2.status, sum_b2.epochs_completed, b2.schedule().step()), (RunStatus::Completed, 3, 3));

    // Bit-exact parity across every model weight, BN buffer, EMA tensor, and optimizer state buffer
    // (`momentum_buffer`, `muon_buffer`, `normuon_v`, step counters).
    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &ckpt_b, "frontier-normuon-cautious");

    // End-to-end validation with Wasserstein-2 Gaussian Box Barycenter Fusion (`BoxFusion::W2`).
    b2.detector().eval();
    let mut val_cfg = ValConfig::new(64, 2);
    val_cfg.workers = 0;
    val_cfg.nms.fusion = BoxFusion::W2;
    val_cfg.nms.fusion_iou = 0.6;
    let val_res = validate_detector(b2.detector(), td.val.clone(), &val_cfg).unwrap();
    assert!(val_res.report.map50.is_finite() && val_res.report.map50_95.is_finite());
    assert_eq!(val_res.report.num_images, td.val.len() as u64);
}
