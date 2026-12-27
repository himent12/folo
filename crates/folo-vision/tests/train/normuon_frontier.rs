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
    let mut cfg = crate::common::tiny_v2(epochs, 2);
    (cfg.seed, cfg.v2_plus, cfg.v2_iou_head, cfg.v2_fdr_loops, cfg.v2_mhc_neck) =
        (17, Some(true), Some(true), Some(1), Some(true));
    (cfg.loss.golsd_weight, cfg.loss.tal.stal_min_px, cfg.musgd.normuon_beta2, cfg.musgd.cautious) =
        (0.5, 16.0, Some(0.95), true);
    cfg
}

#[test]
fn frontier_nano_plus_fused_param_budget_is_under_yolo26n() {
    let base_cfg = FoloV2Config::new("n", 80).unwrap();
    let mut base = FoloV2Model::new(base_cfg.clone()).unwrap();
    base.fuse().unwrap();
    let mut frontier =
        FoloV2Model::new(base_cfg.with_plus(true).with_iou_head(true).with_fdr_loops(1).with_mhc_neck(true))
            .unwrap();
    let unfused = frontier.num_parameters();
    frontier.fuse().unwrap();
    let fused = frontier.num_parameters();
    println!(
        "folo2-n-plus frontier nc=80 params: base_fused={}, frontier_unfused={unfused}, frontier_fused={fused}, margin_under_yolo26n={}",
        base.num_parameters(),
        YOLO26N_FUSED_PARAMS as isize - fused as isize
    );
    assert!(
        fused < YOLO26N_FUSED_PARAMS,
        "fused params ({fused}) must be < YOLO26n ({YOLO26N_FUSED_PARAMS})"
    );
}

#[test]
fn musgd_normuon_cautious_serde_validation_and_non_musgd_isolation() {
    for cfg in [TrainConfig::default(), TrainConfig::for_arch("folo2-n")] {
        let mut json = serde_json::to_value(&cfg).unwrap();
        let musgd = json["musgd"].as_object().unwrap();
        assert!(musgd.get("normuon_beta2").is_none() && musgd.get("cautious").is_none());
        let back: TrainConfig = serde_json::from_value(json.clone()).unwrap();
        json.as_object_mut().unwrap().remove("musgd");
        let legacy: TrainConfig = serde_json::from_value(json).unwrap();
        assert_eq!(
            (
                back.musgd.normuon_beta2,
                back.musgd.cautious,
                legacy.musgd.normuon_beta2,
                legacy.musgd.cautious
            ),
            (None, false, None, false)
        );
    }

    let mut zero_b2 = frontier_nano_train_cfg(1);
    zero_b2.musgd.normuon_beta2 = Some(0.0);
    zero_b2.validate().unwrap();

    let en_json = serde_json::to_value(frontier_nano_train_cfg(1)).unwrap();
    assert_eq!(
        (&en_json["musgd"]["normuon_beta2"], &en_json["musgd"]["cautious"]),
        (&serde_json::json!(0.95), &serde_json::json!(true))
    );
    let rt: TrainConfig = serde_json::from_value(en_json).unwrap();
    assert_eq!((rt.musgd.normuon_beta2, rt.musgd.cautious), (Some(0.95), true));

    let td = synth_train_data(&shapes_cfg(2, 1, 64, 11, &["circle", "square"]));
    for bad in [1.0, 0.99999999, -0.1, f64::NAN, f64::INFINITY] {
        let mut cfg = frontier_nano_train_cfg(1);
        cfg.musgd.normuon_beta2 = Some(bad);
        for err in
            [cfg.validate().unwrap_err(), Trainer::new(cfg, td.clone(), train_opts(None).0).err().unwrap()]
        {
            assert!(
                matches!(&err, Error::Config(m) if m.contains("musgd.normuon_beta2")),
                "beta2={bad}: {err:?}"
            );
        }
    }

    for (opt_choice, auto_rule) in
        [(OptimizerChoice::Adamw, 5), (OptimizerChoice::Sgd, 5), (OptimizerChoice::Auto, 3)]
    {
        let mut cfg = TrainConfig {
            auto_rule,
            epochs: 1,
            batch: 2,
            nbs: 2,
            imgsz: 64,
            device: "cpu".into(),
            workers: 0,
            augment: AugmentConfig::none(),
            ..TrainConfig::for_arch_and_optimizer("folo2-n", opt_choice)
        };
        (cfg.musgd.normuon_beta2, cfg.musgd.cautious) = (Some(0.95), true);
        let t = Trainer::new(cfg, td.clone(), train_opts(None).0).unwrap();
        assert!(t.param_groups().iter().all(|g| !g.cautious), "{opt_choice:?} auto_rule={auto_rule}");
    }

    let mut split_cfg = frontier_nano_train_cfg(1);
    split_cfg.backbone_lr_scale = 0.25;
    let t_split = Trainer::new(split_cfg, td, train_opts(None).0).unwrap();
    assert!(
        t_split.param_groups().iter().any(|g| g.name.ends_with(".backbone"))
            && t_split.param_groups().iter().all(|g| g.cautious)
    );
}

#[test]
fn frontier_nano_normuon_cautious_resume_bit_exact_and_w2_val() {
    let td = synth_train_data(&shapes_cfg(2, 2, 64, 23, &["circle", "square"]));
    let cfg = frontier_nano_train_cfg(3);
    let (dir_a, dir_b) = (run_dir("frontier-normuon-a"), run_dir("frontier-normuon-b"));

    let (opts_a, log_a) = train_opts(Some(&dir_a));
    let mut a = Trainer::new(cfg.clone(), td.clone(), opts_a).unwrap();
    assert!(a.param_groups().iter().all(|g| g.cautious));
    let sum_a = a.run().unwrap();
    assert_eq!((sum_a.status, sum_a.epochs_completed, a.schedule().step()), (RunStatus::Completed, 3, 3));
    assert!(log_messages(&log_a).iter().any(|m| m.contains("normuon 0.95") && m.contains("cautious")));

    let (mut opts_b1, _) = train_opts(Some(&dir_b));
    opts_b1.after_epoch = Some(Box::new(StopAfter(2)));
    let mut b1 = Trainer::new(cfg, td.clone(), opts_b1).unwrap();
    let sum_b1 = b1.run().unwrap();
    assert_eq!((sum_b1.status, sum_b1.epochs_completed, b1.schedule().step()), (RunStatus::Stopped, 2, 2));

    let ckpt_b = dir_b.join("weights/last.folo");
    {
        let file = ModelFile::open(&ckpt_b).unwrap();
        let meta = file.checkpoint().unwrap();
        assert_eq!(
            (meta.optim.step, meta.optim.muon_norm),
            (2, Some(MuonNormMode::NorMuon(NorMuonConfig::new(0.95))))
        );
        assert!(meta.optim.groups.iter().all(|g| g.cautious));
        assert_eq!(
            (&meta.train["musgd"]["normuon_beta2"], &meta.train["musgd"]["cautious"]),
            (&serde_json::json!(0.95), &serde_json::json!(true))
        );
        assert!(file.names(Namespace::Optim).iter().any(|n| n.ends_with(".normuon_v")));
    }

    let mut b2 =
        Trainer::resume(&ckpt_b, td.clone(), train_opts(Some(&dir_b)).0, ResumeOverrides::default()).unwrap();
    assert!(b2.schedule().step() == 2 && b2.param_groups().iter().all(|g| g.cautious));
    let sum_b2 = b2.run().unwrap();
    assert_eq!((sum_b2.status, sum_b2.epochs_completed, b2.schedule().step()), (RunStatus::Completed, 3, 3));
    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &ckpt_b, "frontier-normuon-cautious");

    b2.detector().eval();
    let mut val_cfg = ValConfig { workers: 0, ..ValConfig::new(64, 2) };
    (val_cfg.nms.fusion, val_cfg.nms.fusion_iou) = (BoxFusion::W2, 0.6);
    let val_res = validate_detector(b2.detector(), td.val.clone(), &val_cfg).unwrap();
    assert!(
        val_res.report.map50.is_finite()
            && val_res.report.map50_95.is_finite()
            && val_res.report.num_images == td.val.len() as u64
    );
}
