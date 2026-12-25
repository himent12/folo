use super::*;

fn without_keys(cfg: &TrainConfig, keys: &[&str]) -> TrainConfig {
    let mut v = serde_json::to_value(cfg).unwrap();
    for k in keys {
        v.as_object_mut().unwrap().remove(*k);
    }
    serde_json::from_value(v).unwrap()
}

#[test]
fn auto_rule_versions_and_musgd_weights() {
    use folo_nn::optim::{AUTO_MUSGD_SCRATCH_WEIGHTS, MuSgdWeights};
    let cfg = TrainConfig { epochs: 30, batch: 16, ..TrainConfig::default() };
    assert_eq!(cfg.auto_rule, AUTO_RULE);
    let m = cfg.resolve_optimizer(2000, 80);
    assert_eq!(
        (m.kind, m.lr0, m.momentum, m.warmup_bias_lr, m.musgd),
        (OptimKind::MuSgd, 0.01, 0.937, 0.1, AUTO_MUSGD_SCRATCH_WEIGHTS)
    );
    let r = cfg.resolved_train(2000, 80);
    assert_eq!((r.optimizer, r.betas, r.warmup_bias_lr), (folo_api::ResolvedOptimizer::Musgd, None, 0.1));

    let r3 = TrainConfig { auto_rule: 3, ..cfg.clone() };
    assert_eq!((r3.resolve_optimizer(2000, 80).lr0, r3.resolve_optimizer(2000, 4).lr0), (0.001, 0.00125));
    let old = without_keys(&cfg, &["auto_rule"]);
    assert_eq!((old.auto_rule, old.resolve_optimizer(2000, 80).lr0), (1, 0.000119));

    let long = TrainConfig { epochs: 300, auto_rule: 3, ..cfg.clone() };
    let lm = long.resolve_optimizer(118_287, 80);
    assert_eq!((lm.kind, lm.lr0, lm.momentum, lm.warmup_bias_lr), (OptimKind::MuSgd, 0.01, 0.9, 0.0));
    for rule in [1, 2] {
        let c = TrainConfig { auto_rule: rule, ..long.clone() };
        assert_eq!(c.resolve_optimizer(118_287, 80).kind, OptimKind::Sgd);
    }
    for bad in [0, AUTO_RULE + 1] {
        assert!(TrainConfig { auto_rule: bad, ..cfg.clone() }.validate().is_err());
    }

    let r5 = TrainConfig { auto_rule: 5, ..cfg.clone() }.resolve_optimizer(2000, 80);
    let tuned = TrainConfig { transfer: true, ..cfg.clone() };
    let r4 = TrainConfig { auto_rule: 4, ..cfg.clone() }.resolve_optimizer(2000, 80);
    let mut explicit = TrainConfig { optimizer: OptimizerChoice::Musgd, ..cfg.clone() };
    explicit.musgd.muon = 0.3;
    assert_eq!(
        (r5.musgd, r5.lr0, tuned.resolve_optimizer(2000, 80).musgd, r4.musgd, r4.kind),
        (AUTO_MUSGD_SCRATCH_WEIGHTS, 0.01, MuSgdWeights::default(), MuSgdWeights::default(), m.kind)
    );
    assert_eq!(explicit.resolve_optimizer(2000, 80).musgd, MuSgdWeights { muon: 0.3, sgd: 1.0 });
    assert!(!without_keys(&tuned, &["transfer"]).transfer);

    let musgd = |muon, sgd| Some(folo_api::ResolvedMusgd { muon, sgd, cls_lr: 3.0 });
    let exp_r = TrainConfig { optimizer: OptimizerChoice::Musgd, ..cfg.clone() }.resolved_train(2000, 80);
    assert_eq!(
        (r.musgd, tuned.resolved_train(2000, 80).musgd, exp_r.musgd),
        (musgd(0.5, 0.5), musgd(0.2, 1.0), musgd(0.2, 1.0))
    );
    let sgd = TrainConfig { optimizer: OptimizerChoice::Sgd, ..cfg.clone() }.resolved_train(2000, 80);
    assert!(sgd.musgd.is_none() && serde_json::to_value(&sgd).unwrap().get("musgd").is_none());

    let mut old_r = serde_json::to_value(&r).unwrap();
    old_r.as_object_mut().unwrap().remove("musgd");
    let legacy = serde_json::json!({
        "optimizer": { "type": "musgd", "lr0": 0.01, "momentum": 0.937, "warmup_bias_lr": 0.1 },
        "accumulate": 4, "steps_per_epoch": 13, "train": serde_json::to_value(&cfg).unwrap(),
    });
    assert!(
        ResolvedOptim::from_run_config(&serde_json::json!({ "resolved": old_r })).unwrap().musgd.is_none()
            && ResolvedOptim::from_run_config(&legacy).unwrap().musgd.is_none()
    );
}

#[test]
fn folo2_recipe_defaults_and_auto_rule_6() {
    use folo_nn::optim::{AUTO_MUSGD_SCRATCH_WEIGHTS, AUTO_V2_SCRATCH_LR0, MuSgdWeights};
    let assert_recipe = |c: &TrainConfig, v2: bool, cautious: bool| {
        assert_eq!(c.is_v2(), v2);
        assert!(c.loss.tal.eps_free);
        assert_eq!(
            (c.musgd.geo, c.loss.box_loss, c.loss.box_gain, c.loss.dfl_ot_weight),
            (MuonGeoMode::Geo, BoxLossKind::Rpiou, FOLO2_RPIOU_BOX_GAIN, DEFAULT_DFL_OT_WEIGHT)
        );
        assert_eq!(
            (c.decoupled_wd, c.cautious_wd, c.weight_decay),
            (cautious, cautious, if cautious { FOLO2_CAUTIOUS_WEIGHT_DECAY } else { 0.0005 })
        );
    };
    let v1 = TrainConfig::for_arch("folo-n");
    assert_recipe(&v1, false, true);
    assert_recipe(&TrainConfig::for_arch_and_optimizer("folo-s", OptimizerChoice::Adamw), false, false);
    assert_eq!(TrainConfig::default().loss.dfl_ot_weight, 0.0);
    let v2 = TrainConfig::for_arch("folo2-n");
    assert_recipe(&v2, true, true);
    assert_eq!((v2.wd_eff, v2.effective_wd(v2.accumulate())), (None, FOLO2_CAUTIOUS_WEIGHT_DECAY));
    let v2_s = v2.resolve_optimizer(20_000, 80);
    assert_eq!(
        (v2_s.kind, v2_s.lr0, v2_s.musgd),
        (OptimKind::MuSgd, AUTO_V2_SCRATCH_LR0, AUTO_MUSGD_SCRATCH_WEIGHTS)
    );
    let v2_t = TrainConfig { transfer: true, ..v2.clone() }.resolve_optimizer(205, 3);
    assert_eq!((v2_t.lr0, v2_t.musgd), (0.01, MuSgdWeights::default()));
    let v2_r5 = TrainConfig { auto_rule: 5, ..v2 }.resolve_optimizer(20_000, 80);
    assert_eq!((v2_r5.lr0, v2_r5.musgd), (0.01, AUTO_MUSGD_SCRATCH_WEIGHTS));
    let v1_s = v1.resolve_optimizer(20_000, 80);
    assert_eq!((v1_s.lr0, v1_s.musgd), (0.01, AUTO_MUSGD_SCRATCH_WEIGHTS));
    assert_recipe(&TrainConfig::for_arch_and_optimizer("folo2-s", OptimizerChoice::Adamw), true, false);
    let mut api: folo_api::TrainConfig = serde_json::from_str(r#"{"dataset_id":"d"}"#).unwrap();
    assert_recipe(&TrainConfig::from_api(&api).unwrap(), false, true);
    assert_recipe(&TrainConfig::from_api_with_arch(&api, Some("folo2-n")).unwrap(), true, true);
    api.optimizer = folo_api::Optimizer::Adamw;
    assert_recipe(&TrainConfig::from_api(&api).unwrap(), false, false);
    assert_recipe(&TrainConfig::from_api_with_arch(&api, Some("folo2-n")).unwrap(), true, false);
}

#[test]
fn legacy_versioned_defaults_and_round_trips() {
    use folo_nn::optim::MuonOrtho;
    let cfg = TrainConfig::default();
    assert_eq!(
        (cfg.warmup_iters(4), TrainConfig { warmup_floor: 100, ..cfg.clone() }.warmup_iters(4)),
        (12, 100)
    );
    assert_eq!(without_keys(&cfg, &["warmup_floor"]).warmup_floor, 100);
    assert!(cfg.o2o_keeps_tal && !without_keys(&cfg, &["o2o_keeps_tal"]).o2o_keeps_tal);
    let from_api = TrainConfig::from_api(&serde_json::from_str(r#"{"dataset_id":"d"}"#).unwrap()).unwrap();
    assert!(
        from_api.o2o_keeps_tal
            && from_api.musgd.ortho == MuonOrtho::Polar4
            && cfg.musgd.ortho == MuonOrtho::Polar4
    );

    let mut old = serde_json::to_value(&cfg).unwrap();
    old["musgd"].as_object_mut().unwrap().remove("ortho");
    assert_eq!(serde_json::from_value::<TrainConfig>(old).unwrap().musgd.ortho, MuonOrtho::Ns5);
    assert_eq!(without_keys(&cfg, &["musgd"]).musgd.ortho, MuonOrtho::Ns5);
    for ortho in [MuonOrtho::Polar4, MuonOrtho::Polar5, MuonOrtho::Ns5] {
        let mut c = cfg.clone();
        c.musgd.ortho = ortho;
        assert_eq!(
            serde_json::from_value::<TrainConfig>(serde_json::to_value(&c).unwrap()).unwrap().musgd.ortho,
            ortho
        );
    }
    let json = serde_json::to_string(&cfg).unwrap();
    assert!(json.contains("backbone_lr_scale") && json.contains("freeze_backbone_epochs"));
    let loaded = without_keys(&cfg, &["backbone_lr_scale", "freeze_backbone_epochs"]);
    assert_eq!((loaded.backbone_lr_scale, loaded.freeze_backbone_epochs), (1.0, 0));
    TrainConfig { backbone_lr_scale: 0.1, freeze_backbone_epochs: 5, ..cfg.clone() }.validate().unwrap();
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(TrainConfig { backbone_lr_scale: bad, ..cfg.clone() }.validate().is_err());
    }
}

#[test]
fn ema_run_fraction_and_tal_rpiou_validation() {
    use folo_nn::{EMA_DECAY, EMA_TAU};
    let tuned = TrainConfig { transfer: true, ..TrainConfig::default() };
    let (def_b, bits) =
        ((EMA_DECAY.to_bits(), EMA_TAU.to_bits()), |(d, t): (f64, f64)| (d.to_bits(), t.to_bits()));
    assert_eq!((tuned.ema_run_fraction, tuned.ema_params(400)), (0.25, (0.99, 20.0)));
    assert_eq!((bits(tuned.ema_params(40_000)), bits(tuned.ema_params(1_000_000))), (def_b, def_b));
    assert_eq!(tuned.ema_params(39_996), (1.0 - 1.0 / 9999.0, 9999.0 / 5.0));
    assert_eq!(bits(TrainConfig::default().ema_params(400)), def_b);
    let old = without_keys(&tuned, &["ema_run_fraction"]);
    assert_eq!((old.ema_run_fraction, bits(old.ema_params(400))), (0.0, def_b));

    let r = tuned.resolved_train(205, 3);
    assert_eq!((r.ema_decay, r.ema_tau), (Some(0.99), Some(20.0)));
    let off = TrainConfig { ema: false, ..tuned.clone() }.resolved_train(205, 3);
    assert_eq!((off.ema_decay, off.ema_tau), (None, None));
    let mut file = serde_json::json!({ "resolved": r, "train": serde_json::to_value(&tuned).unwrap() });
    file["resolved"].as_object_mut().unwrap().retain(|k, _| !k.starts_with("ema_"));
    file["train"].as_object_mut().unwrap().remove("ema_run_fraction");
    let back = ResolvedOptim::from_run_config(&file).unwrap();
    assert_eq!((back.ema_decay, back.ema_tau), (Some(EMA_DECAY), Some(EMA_TAU)));
    for f in [-0.1, f64::NAN, f64::INFINITY] {
        assert!(TrainConfig { ema_run_fraction: f, ..tuned.clone() }.validate().is_err());
    }

    let a = crate::assign::assign(
        &[0.5],
        1,
        &[crate::boxes::Xyxy::new(100., 100., 110., 110.)],
        &[[16., 16.]],
        &[crate::boxes::Xyxy::new(0., 0., 32., 32.)],
        &[0],
        &crate::assign::TalConfig { eps: 0.0, ..Default::default() },
    );
    assert!(a.target_scores[0].is_nan());
    let mut ok = TrainConfig::default();
    let l = &mut ok.loss;
    (l.box_loss, l.rpiou_beta, l.rpiou_kappa, l.rpiou_delta, l.dfl_ot_weight, ok.musgd.geo) =
        (BoxLossKind::Rpiou, 0.25, 1.5, 0.4, 0.25, MuonGeoMode::Geo);
    ok.validate().unwrap();
    for m in [
        (|c| c.loss.tal.eps = 0.0) as fn(&mut TrainConfig),
        |c| c.loss.tal.eps = -1e-9,
        |c| c.loss.tal.eps = f32::NAN,
        |c| c.loss.tal.eps = f32::INFINITY,
        |c| c.loss.rpiou_beta = -0.01,
        |c| c.loss.rpiou_beta = 1.01,
        |c| c.loss.rpiou_kappa = 0.0,
        |c| c.loss.rpiou_kappa = f32::INFINITY,
        |c| c.loss.rpiou_delta = f32::NAN,
        |c| c.loss.dfl_ot_weight = -0.1,
    ] {
        let mut c = ok.clone();
        m(&mut c);
        assert!(c.validate().is_err());
    }
    let wm_err = TrainConfig { warmup_momentum: 1.0, ..ok }.validate().unwrap_err().to_string();
    assert!(wm_err.contains("warmup_momentum") && wm_err.contains('1'), "{wm_err}");
}

#[test]
fn resolved_train_and_run_config() {
    let cfg = TrainConfig { epochs: 30, batch: 8, auto_rule: 3, warmup_floor: 100, ..TrainConfig::default() };
    let r = cfg.resolved_train(1000, 3);
    assert_eq!(
        (r.optimizer, r.lr0, r.momentum, r.betas, r.warmup_bias_lr),
        (folo_api::ResolvedOptimizer::Adamw, 0.001429, 0.9, Some([0.9, 0.999]), 0.0)
    );
    assert_eq!(
        (r.batch, r.accumulate, r.nbs, r.optimizer_steps_per_epoch, r.warmup_iters),
        (8, 8, 64, 16, 100)
    );
    assert!(
        (r.weight_decay - 0.0005).abs() < 1e-12
            && (r.warmup_epochs, r.warmup_momentum, r.lrf, r.cos_lr) == (3.0, 0.8, 0.01, false)
    );
    let sgd =
        TrainConfig { optimizer: OptimizerChoice::Sgd, lr0: 0.02, ..cfg.clone() }.resolved_train(1000, 3);
    assert_eq!(
        (sgd.optimizer, sgd.lr0, sgd.momentum, sgd.betas),
        (folo_api::ResolvedOptimizer::Sgd, 0.02, 0.937, None)
    );
    assert_eq!(
        ResolvedOptim::from_run_config(&serde_json::json!({ "resolved": r, "optimizer": { "type": "sgd" } })),
        Some(r.clone())
    );
    let old = serde_json::json!({
        "train": cfg,
        "optimizer": { "type": "adamw", "lr0": 0.001429, "momentum": 0.9, "warmup_bias_lr": 0.0, "weight_decay": 0.0005 },
        "batches_per_epoch": 125, "accumulate": 8, "steps_per_epoch": 16, "warmup_iters": 100,
    });
    assert_eq!(ResolvedOptim::from_run_config(&old), Some(r));
    for broken in [serde_json::json!({}), serde_json::json!({ "optimizer": { "type": "auto" }, "train": {} })]
    {
        assert_eq!(ResolvedOptim::from_run_config(&broken), None);
    }
}

#[test]
fn lr_schedule_v2_overrides_and_transfer_caps_validate_and_round_trip() {
    let def = TrainConfig::default();
    assert_eq!(
        (
            def.lr_schedule,
            def.effective_lr_schedule(),
            def.wsd_decay_fraction,
            def.wsd_tail,
            def.restarts_cycles,
            def.iou_loss_gain,
            def.transfer_load_ema,
            def.transfer_match_classes,
            def.transfer_bias_lr_cap,
            def.ema_bn_recalibrate_batches,
        ),
        (
            LrScheduleKind::Linear,
            LrScheduleKind::Linear,
            0.2,
            WsdTailKind::Cosine,
            2,
            1.0,
            false,
            false,
            None,
            0
        )
    );
    let raw = serde_json::to_value(&def).unwrap();
    for opt_k in [
        "v2_plus",
        "v2_iou_head",
        "v2_spd_stem",
        "v2_fullpad",
        "transfer_match_classes",
        "transfer_bias_lr_cap",
    ] {
        assert!(raw.get(opt_k).is_none(), "default JSON should omit default/None key {opt_k}");
    }
    assert!(!without_keys(&def, &["transfer_match_classes"]).transfer_match_classes);
    let mc_on = TrainConfig { transfer_match_classes: true, ..def.clone() };
    let mc_rt: TrainConfig = serde_json::from_value(serde_json::to_value(&mc_on).unwrap()).unwrap();
    assert!(mc_rt.transfer_match_classes);

    // Legacy `cos_lr = true` with omitted `lr_schedule` preserves Cosine.
    let legacy_cos = without_keys(&TrainConfig { cos_lr: true, ..def.clone() }, &["lr_schedule"]);
    assert_eq!(legacy_cos.effective_lr_schedule(), LrScheduleKind::Cosine);
    assert!(legacy_cos.resolved_train(100, 4).cos_lr);

    // Explicit `lr_schedule` overrides `cos_lr = true`, and OneCycle forces warmup_iters == 0.
    let wsd = TrainConfig { cos_lr: true, lr_schedule: LrScheduleKind::Wsd, ..def.clone() };
    assert_eq!(wsd.effective_lr_schedule(), LrScheduleKind::Wsd);
    assert!(!wsd.resolved_train(100, 4).cos_lr);
    let oc = TrainConfig { lr_schedule: LrScheduleKind::OneCycle, warmup_epochs: 3.0, ..def.clone() };
    assert_eq!(oc.warmup_iters(10), 0);

    // Validation bounds for WSD, CosineRestarts, v2 overrides, iou_loss_gain, and transfer_bias_lr_cap.
    for bad_df in [0.0, 0.005, 0.96, -0.2, f32::NAN, f32::INFINITY] {
        assert!(TrainConfig { wsd_decay_fraction: bad_df, ..def.clone() }.validate().is_err());
    }
    assert!(TrainConfig { restarts_cycles: 0, ..def.clone() }.validate().is_err());
    for bad_g in [-0.1, f32::NAN, f32::INFINITY] {
        assert!(TrainConfig { iou_loss_gain: bad_g, ..def.clone() }.validate().is_err());
        assert!(TrainConfig { transfer_bias_lr_cap: Some(bad_g), ..def.clone() }.validate().is_err());
    }
    assert!(TrainConfig { v2_plus: Some(true), ..def.clone() }.validate().is_err());
    assert!(TrainConfig { v2_iou_head: Some(true), ..def.clone() }.validate().is_err());
    let mut v2 = TrainConfig::for_arch("folo2-n");
    (v2.v2_plus, v2.v2_iou_head, v2.v2_spd_stem, v2.v2_fullpad) =
        (Some(true), Some(true), Some(false), Some(false));
    v2.validate().unwrap();

    // `transfer_bias_lr_cap` clamps only transfer runs.
    let scratch_capped = TrainConfig { transfer: false, transfer_bias_lr_cap: Some(0.01), ..def.clone() };
    assert!((scratch_capped.resolve_optimizer(2000, 80).warmup_bias_lr - 0.1).abs() < 1e-12);
    let xfer_capped = TrainConfig { transfer: true, transfer_bias_lr_cap: Some(0.01), ..def.clone() };
    assert!((xfer_capped.resolve_optimizer(2000, 80).warmup_bias_lr - 0.01).abs() < 1e-12);
    let xfer_explicit = TrainConfig {
        transfer: true,
        optimizer: OptimizerChoice::Musgd,
        warmup_bias_lr: 0.1,
        transfer_bias_lr_cap: Some(0.005),
        ..def
    };
    assert!((xfer_explicit.resolve_optimizer(2000, 80).warmup_bias_lr - 0.005).abs() < 1e-12);
}

#[test]
fn patience_zero_disables_early_stopping_and_from_api_and_auto_batch_multiscale() {
    use crate::train::{AutoBatchRequest, early_stopped_at, update_best};
    use folo_nn::io::BestState;

    // `patience == 0` never triggers early stopping during training or on resume checks.
    let mut best = BestState::default();
    assert_eq!(update_best(&mut best, 0, 0.4, 0), (true, false));
    assert_eq!(update_best(&mut best, 1, 0.3, 0), (false, false));
    assert!(!early_stopped_at(1, &best, 0));
    assert!(!early_stopped_at(50, &best, 0));
    assert!(early_stopped_at(3, &best, 2));

    // `from_api` / `from_api_with_arch` apply optional schedule & early-stopping overrides directly.
    let api: folo_api::TrainConfig = serde_json::from_value(serde_json::json!({
        "dataset_id": "ds_1",
        "cos_lr": true,
        "patience": 0,
        "lrf": 0.05,
        "warmup_epochs": 1.5
    }))
    .unwrap();
    let cfg = TrainConfig::from_api(&api).unwrap();
    assert!(cfg.cos_lr && cfg.patience == 0);
    assert!((cfg.lrf - 0.05).abs() < 1e-12 && (cfg.warmup_epochs - 1.5).abs() < 1e-12);

    // Auto-batch sizes against the maximum sampled resolution when `multi_scale > 0`.
    let ms_cfg = TrainConfig { imgsz: 640, multi_scale: 0.5, ..TrainConfig::for_arch("folo2-n") };
    let req = AutoBatchRequest::from_train_config(&ms_cfg, 80, 1000, None, None, None).unwrap();
    assert_eq!(req.imgsz, 960);
}

#[test]
fn multi_scale_interval_defaults_validation_and_backward_compat() {
    let def = TrainConfig::default();
    assert_eq!(def.multi_scale_interval, 1);
    let raw = serde_json::to_value(&def).unwrap();
    assert_eq!(raw["multi_scale_interval"], 1);

    // Older configs without `multi_scale_interval` deserialize cleanly with default 1.
    let legacy = without_keys(&def, &["multi_scale_interval"]);
    assert_eq!(legacy.multi_scale_interval, 1);

    let ok = TrainConfig { multi_scale: 0.25, multi_scale_interval: 16, ..def.clone() };
    ok.validate().unwrap();
    let round_trip: TrainConfig = serde_json::from_value(serde_json::to_value(&ok).unwrap()).unwrap();
    assert_eq!((round_trip.multi_scale, round_trip.multi_scale_interval), (0.25, 16));

    let err = TrainConfig { multi_scale_interval: 0, ..def }.validate().unwrap_err().to_string();
    assert!(err.contains("multi_scale_interval"), "{err}");
}

#[test]
fn save_every_steps_defaults_omission_and_round_trip() {
    let def = TrainConfig::default();
    assert_eq!(def.save_every_steps, 0);
    let raw = serde_json::to_value(&def).unwrap();
    assert!(raw.get("save_every_steps").is_none(), "default 0 must be omitted from JSON");

    // Older configs without `save_every_steps` deserialize cleanly to 0.
    let legacy = without_keys(&def, &["save_every_steps"]);
    assert_eq!(legacy.save_every_steps, 0);
    legacy.validate().unwrap();

    let enabled = TrainConfig { save_every_steps: 250, ..def };
    enabled.validate().unwrap();
    let val = serde_json::to_value(&enabled).unwrap();
    assert_eq!(val["save_every_steps"], 250);
    let round_trip: TrainConfig = serde_json::from_value(val).unwrap();
    assert_eq!(round_trip.save_every_steps, 250);
}

#[test]
fn aux_head_gain_serde_defaults_and_validation() {
    let def = TrainConfig::default();
    assert_eq!(def.aux_head_gain, 0.0);
    let raw = serde_json::to_value(&def).unwrap();
    assert!(raw.get("aux_head_gain").is_none(), "default 0.0 must be omitted from JSON");
    assert_eq!(without_keys(&def, &["aux_head_gain"]).aux_head_gain, 0.0);

    for bad in [-0.1_f32, -1e-6, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 10.01] {
        let mut c = TrainConfig::for_arch("folo2-n");
        c.aux_head_gain = bad;
        assert!(c.validate().is_err(), "expected invalid aux_head_gain={bad}");
    }
    let v1_err = TrainConfig { aux_head_gain: 0.3, ..TrainConfig::for_arch("folo-n") }
        .validate()
        .unwrap_err()
        .to_string();
    assert!(v1_err.contains("folo2-*"), "{v1_err}");

    for scale in ["n", "s", "m", "l", "x"] {
        let mut c = TrainConfig::for_arch(format!("folo2-{scale}"));
        c.aux_head_gain = 0.3;
        c.validate().unwrap();
        let rt: TrainConfig = serde_json::from_value(serde_json::to_value(&c).unwrap()).unwrap();
        assert_eq!(rt.aux_head_gain, 0.3);
    }
}

#[test]
fn keep_last_epochs_defaults_omission_bounds_and_round_trip() {
    let def = TrainConfig::default();
    assert_eq!(def.keep_last_epochs, 0);
    let raw = serde_json::to_value(&def).unwrap();
    assert!(raw.get("keep_last_epochs").is_none(), "default 0 must be omitted from JSON");

    // Older configs without `keep_last_epochs` deserialize cleanly to 0.
    let legacy = without_keys(&def, &["keep_last_epochs"]);
    assert_eq!(legacy.keep_last_epochs, 0);
    legacy.validate().unwrap();

    for ok in [0, 1, 5, 100] {
        let cfg = TrainConfig { keep_last_epochs: ok, ..def.clone() };
        cfg.validate().unwrap();
        let val = serde_json::to_value(&cfg).unwrap();
        if ok == 0 {
            assert!(val.get("keep_last_epochs").is_none(), "0 must be omitted from JSON");
        } else {
            assert_eq!(val["keep_last_epochs"], ok);
        }
        let rt: TrainConfig = serde_json::from_value(val).unwrap();
        assert_eq!(rt.keep_last_epochs, ok);
    }

    for bad in [101, 500, u32::MAX] {
        let err = TrainConfig { keep_last_epochs: bad, ..def.clone() }.validate().unwrap_err().to_string();
        assert!(err.contains("keep_last_epochs"), "expected keep_last_epochs in `{err}`");
    }
}

#[test]
fn repeat_factor_t_defaults_omission_bounds_and_round_trip() {
    let def = TrainConfig::default();
    assert_eq!(def.repeat_factor_t, 0.0);
    let raw = serde_json::to_value(&def).unwrap();
    assert!(raw.get("repeat_factor_t").is_none(), "default 0.0 must be omitted from JSON");

    // Older configs without `repeat_factor_t` deserialize cleanly to 0.0.
    let legacy = without_keys(&def, &["repeat_factor_t"]);
    assert_eq!(legacy.repeat_factor_t, 0.0);
    legacy.validate().unwrap();

    for ok in [0.0_f32, 0.001, 0.05, 1.0] {
        let cfg = TrainConfig { repeat_factor_t: ok, ..def.clone() };
        cfg.validate().unwrap();
        let val = serde_json::to_value(&cfg).unwrap();
        if ok == 0.0 {
            assert!(val.get("repeat_factor_t").is_none(), "0.0 must be omitted from JSON");
        } else {
            assert!(val.get("repeat_factor_t").is_some());
        }
        let rt: TrainConfig = serde_json::from_value(val).unwrap();
        assert_eq!(rt.repeat_factor_t, ok);
    }

    for bad in [-0.001_f32, -1.0, 1.001, 2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = TrainConfig { repeat_factor_t: bad, ..def.clone() }.validate().unwrap_err().to_string();
        assert!(err.contains("repeat_factor_t"), "expected repeat_factor_t in `{err}`");
    }
}
