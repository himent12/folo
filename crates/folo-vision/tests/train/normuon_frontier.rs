//! NorMuon + Cautious MuSGD frontier `folo2-n-plus` param-budget, validation, bit-exact resume, and W2 val tests.

use crate::common::{assert_ckpts_eq, log_messages, shapes_cfg, synth_train_data, tiny_v2, train_opts};
use crate::{opts_stop, resume, run_dir};
use folo_api::RunStatus;
use folo_data::AugmentConfig;
use folo_nn::Module;
use folo_nn::io::{ModelFile, Namespace};
use folo_nn::optim::{MuonNormMode, NorMuonConfig};
use folo_vision::fusion::BoxFusion;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::train::OptimizerChoice;
use folo_vision::val::{ValConfig, validate_detector};
use folo_vision::{Error, TrainConfig, Trainer};

#[test]
fn frontier_nano_normuon_cautious_budget_validation_resume_and_w2_val() {
    let mut frontier = FoloV2Model::new(
        FoloV2Config::new("n", 80)
            .unwrap()
            .with_plus(true)
            .with_iou_head(true)
            .with_fdr_loops(1)
            .with_mhc_neck(true),
    )
    .unwrap();
    frontier.fuse().unwrap();
    assert!(frontier.num_parameters() < 2_408_932, "fused {} >= YOLO26n", frontier.num_parameters());

    let frontier_cfg = |epochs| {
        let mut c = tiny_v2(epochs, 2);
        (c.seed, c.v2_plus, c.v2_iou_head, c.v2_fdr_loops, c.v2_mhc_neck) =
            (17, Some(true), Some(true), Some(1), Some(true));
        (c.loss.golsd_weight, c.loss.tal.stal_min_px, c.musgd.normuon_beta2, c.musgd.cautious) =
            (0.5, 16.0, Some(0.95), true);
        c
    };

    for cfg in [TrainConfig::default(), TrainConfig::for_arch("folo2-n")] {
        let mut json = serde_json::to_value(&cfg).unwrap();
        assert!(json["musgd"].get("normuon_beta2").is_none() && json["musgd"].get("cautious").is_none());
        json.as_object_mut().unwrap().remove("musgd");
        let legacy: TrainConfig = serde_json::from_value(json).unwrap();
        assert_eq!((legacy.musgd.normuon_beta2, legacy.musgd.cautious), (None, false));
    }
    let mut zero_b2 = frontier_cfg(1);
    zero_b2.musgd.normuon_beta2 = Some(0.0);
    zero_b2.validate().unwrap();
    let en = serde_json::to_value(frontier_cfg(1)).unwrap();
    assert_eq!(serde_json::from_value::<TrainConfig>(en).unwrap().musgd.normuon_beta2, Some(0.95));

    let td = synth_train_data(&shapes_cfg(2, 2, 64, 23, &["circle", "square"]));
    for bad in [1.0, 0.99999999, -0.1, f64::NAN, f64::INFINITY] {
        let mut cfg = frontier_cfg(1);
        cfg.musgd.normuon_beta2 = Some(bad);
        for err in
            [cfg.validate().unwrap_err(), Trainer::new(cfg, td.clone(), train_opts(None).0).err().unwrap()]
        {
            assert!(matches!(&err, Error::Config(m) if m.contains("musgd.normuon_beta2")));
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
        assert!(
            Trainer::new(cfg, td.clone(), train_opts(None).0)
                .unwrap()
                .param_groups()
                .iter()
                .all(|g| !g.cautious)
        );
    }
    let mut split_cfg = frontier_cfg(1);
    split_cfg.backbone_lr_scale = 0.25;
    let t_split = Trainer::new(split_cfg, td.clone(), train_opts(None).0).unwrap();
    assert!(
        t_split.param_groups().iter().any(|g| g.name.ends_with(".backbone"))
            && t_split.param_groups().iter().all(|g| g.cautious)
    );

    let (dir_a, dir_b) = (run_dir("frontier-normuon-a"), run_dir("frontier-normuon-b"));
    let (opts_a, log_a) = train_opts(Some(&dir_a));
    let mut a = Trainer::new(frontier_cfg(3), td.clone(), opts_a).unwrap();
    assert!(a.param_groups().iter().all(|g| g.cautious));
    let sum_a = a.run().unwrap();
    assert_eq!((sum_a.status, sum_a.epochs_completed, a.schedule().step()), (RunStatus::Completed, 3, 3));
    assert!(log_messages(&log_a).iter().any(|m| m.contains("normuon 0.95") && m.contains("cautious")));

    let mut b1 = Trainer::new(frontier_cfg(3), td.clone(), opts_stop(&dir_b, 2)).unwrap();
    assert_eq!((b1.run().unwrap().status, b1.schedule().step()), (RunStatus::Stopped, 2));
    let ckpt_b = dir_b.join("weights/last.folo");
    let file = ModelFile::open(&ckpt_b).unwrap();
    let meta = file.checkpoint().unwrap();
    assert_eq!(
        (meta.optim.step, meta.optim.muon_norm),
        (2, Some(MuonNormMode::NorMuon(NorMuonConfig::new(0.95))))
    );
    assert!(
        meta.optim.groups.iter().all(|g| g.cautious)
            && file.names(Namespace::Optim).iter().any(|n| n.ends_with(".normuon_v"))
    );

    let mut b2 = resume(&ckpt_b, td.clone(), train_opts(Some(&dir_b)).0);
    assert!(b2.schedule().step() == 2 && b2.param_groups().iter().all(|g| g.cautious));
    assert_eq!((b2.run().unwrap().status, b2.schedule().step()), (RunStatus::Completed, 3));
    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &ckpt_b, "frontier-normuon-cautious");

    b2.detector().eval();
    let mut val_cfg = ValConfig { workers: 0, ..ValConfig::new(64, 2) };
    (val_cfg.nms.fusion, val_cfg.nms.fusion_iou) = (BoxFusion::W2, 0.6);
    let vr = validate_detector(b2.detector(), td.val.clone(), &val_cfg).unwrap();
    assert!(
        vr.report.map50.is_finite()
            && vr.report.map50_95.is_finite()
            && vr.report.num_images == td.val.len() as u64
    );
}
