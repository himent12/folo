//! The trainer config of a new run: built from the flags, then changed by `--set KEY=VALUE`.

use folo_data::AugmentConfig;
use folo_vision::TrainConfig;
use folo_vision::train::LrScheduleKind;
use serde_json::json;

use crate::cli::TrainArgs;
use crate::output::CliError;

use super::invalid_config;

/// Builds the trainer config from flags, run `name`, `dataset`, `arch`, and `default_head`.
pub(super) fn config_of(
    args: &TrainArgs,
    name: String,
    dataset: String,
    arch: String,
    default_head: folo_vision::model::HeadMode,
) -> TrainConfig {
    TrainConfig {
        name,
        dataset,
        data_format: crate::dataset::format_of(args.format),
        epochs: args.epochs,
        batch: args.batch.fixed_or_default() as usize,
        auto_batch: args.batch.is_auto(),
        auto_batch_target: args
            .auto_batch_target
            .unwrap_or(folo_vision::train::DEFAULT_AUTO_BATCH_UTILIZATION),
        imgsz: args.imgsz,
        device: args.device.clone(),
        lr0: folo_vision::train::f32_decimal(args.lr0),
        lrf: args.lrf,
        cos_lr: args.cos_lr,
        lr_schedule: args.lr_schedule.map_or(LrScheduleKind::Linear, Into::into),
        amp: args.amp,
        head: args.head.map_or(default_head, Into::into),
        warmup_epochs: args.warmup_epochs,
        patience: args.patience,
        seed: args.seed,
        workers: args.workers.unwrap_or_else(folo_vision::train::default_workers),
        augment: AugmentConfig {
            mosaic: args.mosaic,
            mixup: args.mixup,
            hsv: [args.hsv[0], args.hsv[1], args.hsv[2]],
            fliplr: args.fliplr,
            scale: args.scale,
            translate: args.translate,
            close_mosaic: args.close_mosaic,
            ..AugmentConfig::default()
        },
        ..TrainConfig::for_arch_and_optimizer(arch, args.optimizer.into())
    }
}

/// Keys whose flags have side effects beyond setting the field; `--set` refuses them.
const FLAG_ONLY_KEYS: [(&str, &str); 6] = [
    ("name", "--name"),
    ("dataset", "--data"),
    ("data_format", "--format"),
    ("arch", "--model"),
    ("device", "--device"),
    ("amp", "--amp"),
];

/// Applies `--set KEY=VALUE` dotted overrides onto `cfg` (JSON if parseable, else string; objects merge).
pub(super) fn apply_sets(cfg: TrainConfig, sets: &[String]) -> Result<TrainConfig, CliError> {
    if sets.is_empty() {
        return Ok(cfg);
    }
    let bad = |msg: String| {
        invalid_config(msg)
            .hint("--set takes KEY=VALUE with a key of the run's config.json `train` object, e.g. --set momentum=0.9")
    };
    let prev_optimizer = cfg.optimizer;
    let mut explicit_keys = std::collections::HashSet::new();
    let mut v = serde_json::to_value(&cfg).expect("configs serialize");
    let sets_vfm_dir = sets.iter().any(|s| {
        s.split_once('=').is_some_and(|(k, raw)| match k.trim() {
            "distill.vfm_dir" => true,
            "distill" => serde_json::from_str::<serde_json::Value>(raw.trim())
                .ok()
                .and_then(|val| val.as_object().map(|obj| obj.contains_key("vfm_dir")))
                .unwrap_or(false),
            _ => false,
        })
    });
    // Seed skip-if-none keys so `--set` can address them while keeping default checkpoint JSON clean.
    if let Some(root) = v.as_object_mut() {
        for key in [
            "wd_eff",
            "compact_box",
            "v2_plus",
            "v2_iou_head",
            "v2_spd_stem",
            "v2_fullpad",
            "v2_fdr_loops",
            "v2_mhc_neck",
            "v2_wide_p5",
            "v2_spatial_pe",
            "v2_area_attn",
            "v2_aifi_layers",
            "v2_fdr_cls_ctx",
            "transfer_bias_lr_cap",
        ] {
            root.entry(key).or_insert(serde_json::Value::Null);
        }
        root.entry("save_every_steps").or_insert_with(|| json!(0u64));
        root.entry("keep_last_epochs").or_insert_with(|| json!(0u32));
        root.entry("repeat_factor_t").or_insert_with(|| json!(0.0f32));
        root.entry("transfer_match_classes").or_insert_with(|| json!(false));
        root.entry("aux_head_gain").or_insert_with(|| json!(0.0));
        if sets_vfm_dir {
            root.entry("distill").or_insert_with(|| {
                serde_json::to_value(folo_vision::DistillConfig::default()).expect("distill serializes")
            });
        }
        if let Some(loss) = root.get_mut("loss").and_then(serde_json::Value::as_object_mut) {
            loss.entry("golsd_weight").or_insert_with(|| json!(0.0));
            loss.entry("golsd_temp").or_insert_with(|| json!(2.0));
            loss.entry("pseudo_weight_gamma").or_insert_with(|| json!(0.0));
            if let Some(tal) = loss.get_mut("tal").and_then(serde_json::Value::as_object_mut) {
                tal.entry("stal_min_px").or_insert_with(|| json!(0.0));
            }
        }
        if let Some(musgd) = root.get_mut("musgd").and_then(serde_json::Value::as_object_mut) {
            musgd.entry("normuon_beta2").or_insert(serde_json::Value::Null);
            musgd.entry("cautious").or_insert_with(|| json!(false));
        }
        if let Some(distill) = root.get_mut("distill").and_then(serde_json::Value::as_object_mut) {
            distill.entry("teacher_weights").or_insert(serde_json::Value::Null);
            distill.entry("bckd_gamma").or_insert_with(|| json!(0.0));
            distill.entry("gt_verify").or_insert_with(|| json!(false));
            distill.entry("cross_kd_gain").or_insert_with(|| json!(0.0));
            distill.entry("cwd_gain").or_insert_with(|| json!(0.0));
            distill
                .entry("cwd_temperature")
                .or_insert_with(|| json!(folo_vision::loss::distill::DEFAULT_CWD_TEMPERATURE));
            distill.entry("vfm_dir").or_insert(serde_json::Value::Null);
            distill.entry("vfm_gain").or_insert_with(|| json!(0.0));
            distill.entry("vfm_p4_gain").or_insert_with(|| json!(0.0));
            distill.entry("iou_gain").or_insert_with(|| json!(0.0));
        }
    }
    for s in sets {
        let Some((key, raw)) = s.split_once('=') else {
            return Err(bad(format!("--set {s}: expected KEY=VALUE")));
        };
        let key_trimmed = key.trim();
        if let Some((k, flag)) = FLAG_ONLY_KEYS.iter().find(|(k, _)| *k == key_trimmed) {
            return Err(invalid_config(format!(
                "--set {k}: use {flag} (it does more than set the key: --set cannot change `{k}`)"
            ))
            .hint(format!("use {flag} instead of --set {k}=...")));
        }
        explicit_keys.insert(key_trimmed.to_string());
        let mut slot = &mut v;
        for part in key_trimmed.split('.') {
            let keys = slot.as_object().map(|o| o.keys().cloned().collect::<Vec<_>>().join(", "));
            slot = slot.get_mut(part).ok_or_else(|| {
                bad(format!(
                    "--set {key}: no training key `{part}`{}",
                    keys.map_or(String::new(), |k| format!(" (there are: {k})"))
                ))
            })?;
        }
        let value = serde_json::from_str(raw.trim()).unwrap_or_else(|_| json!(raw.trim()));
        merge(slot, value).map_err(|path| bad(format!("--set {key}: no training key `{path}`")))?;
    }
    let mut out: TrainConfig = serde_json::from_value(v).map_err(|e| bad(format!("--set: {e}")))?;
    if explicit_keys.contains("lr_schedule")
        && !explicit_keys.contains("cos_lr")
        && out.lr_schedule == LrScheduleKind::Linear
    {
        out.cos_lr = false;
    }
    // Align untouched optimizer-dependent weight-decay defaults when `--set optimizer=...` switches it.
    if out.optimizer != prev_optimizer {
        let target = TrainConfig::for_arch_and_optimizer(out.arch.clone(), out.optimizer);
        if !explicit_keys.contains("decoupled_wd") {
            out.decoupled_wd = target.decoupled_wd;
        }
        if !explicit_keys.contains("cautious_wd") {
            out.cautious_wd = target.cautious_wd;
        }
        if !explicit_keys.contains("weight_decay") {
            out.weight_decay = target.weight_decay;
        }
    }
    Ok(out)
}

/// Recursively merges `value` into `slot`, rejecting unknown object keys with their dotted path.
fn merge(slot: &mut serde_json::Value, value: serde_json::Value) -> Result<(), String> {
    match (slot, value) {
        (serde_json::Value::Object(have), serde_json::Value::Object(given)) => {
            for (k, v) in given {
                let next = have.get_mut(&k).ok_or_else(|| k.clone())?;
                merge(next, v).map_err(|path| format!("{k}.{path}"))?;
            }
            Ok(())
        }
        (slot, value) => {
            *slot = value;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_sets_supports_v2_fdr_mhc_stal_and_golsd_keys() {
        let base = TrainConfig::for_arch("folo2-n");
        let cfg = apply_sets(
            base,
            &[
                "v2_fdr_loops=1".into(),
                "v2_mhc_neck=true".into(),
                "loss.tal.stal_min_px=16.0".into(),
                "loss.golsd_weight=0.5".into(),
                "loss.golsd_temp=2.5".into(),
            ],
        )
        .unwrap();
        assert_eq!(cfg.v2_fdr_loops, Some(1));
        assert_eq!(cfg.v2_mhc_neck, Some(true));
        assert_eq!(cfg.loss.tal.stal_min_px, 16.0);
        assert_eq!(cfg.loss.golsd_weight, 0.5);
        assert_eq!(cfg.loss.golsd_temp, 2.5);

        let frontier = apply_sets(
            TrainConfig::for_arch("folo2-l"),
            &[
                "v2_wide_p5=true".into(),
                "v2_spatial_pe=true".into(),
                "v2_area_attn=true".into(),
                "v2_aifi_layers=2".into(),
                "v2_fdr_cls_ctx=true".into(),
            ],
        )
        .unwrap();
        assert_eq!(
            (
                frontier.v2_wide_p5,
                frontier.v2_spatial_pe,
                frontier.v2_area_attn,
                frontier.v2_aifi_layers,
                frontier.v2_fdr_cls_ctx
            ),
            (Some(true), Some(true), Some(true), Some(2), Some(true))
        );

        let parsed = <crate::cli::FusionArg as clap::ValueEnum>::from_str("w2", true).unwrap();
        assert_eq!(folo_vision::fusion::BoxFusion::from(parsed), folo_vision::fusion::BoxFusion::W2);
    }

    #[test]
    fn apply_sets_supports_musgd_normuon_and_cautious_keys() {
        let base = TrainConfig::for_arch("folo2-n");
        let base_json = serde_json::to_value(&base).unwrap();
        assert!(base_json["musgd"].get("normuon_beta2").is_none());
        assert!(base_json["musgd"].get("cautious").is_none());

        let cfg =
            apply_sets(base, &["musgd.normuon_beta2=0.95".into(), "musgd.cautious=true".into()]).unwrap();
        assert_eq!(cfg.musgd.normuon_beta2, Some(0.95));
        assert!(cfg.musgd.cautious);

        let cleared =
            apply_sets(cfg, &["musgd.normuon_beta2=null".into(), "musgd.cautious=false".into()]).unwrap();
        assert_eq!(cleared.musgd.normuon_beta2, None);
        assert!(!cleared.musgd.cautious);
        let cleared_json = serde_json::to_value(&cleared).unwrap();
        assert!(cleared_json["musgd"].get("normuon_beta2").is_none());
        assert!(cleared_json["musgd"].get("cautious").is_none());
    }

    #[test]
    fn apply_sets_supports_multi_scale_interval() {
        let base = TrainConfig::for_arch("folo-n");
        let cfg = apply_sets(base, &["multi_scale=0.25".into(), "multi_scale_interval=16".into()]).unwrap();
        assert_eq!((cfg.multi_scale, cfg.multi_scale_interval), (0.25, 16));
        cfg.validate().unwrap();

        let bad = apply_sets(cfg, &["multi_scale_interval=0".into()]).unwrap();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn apply_sets_supports_save_every_steps() {
        let base = TrainConfig::for_arch("folo-n");
        assert!(serde_json::to_value(&base).unwrap().get("save_every_steps").is_none());

        let cfg = apply_sets(base, &["save_every_steps=5".into()]).unwrap();
        assert_eq!(cfg.save_every_steps, 5);
        cfg.validate().unwrap();

        let disabled = apply_sets(cfg, &["save_every_steps=0".into()]).unwrap();
        assert_eq!(disabled.save_every_steps, 0);
        assert!(serde_json::to_value(&disabled).unwrap().get("save_every_steps").is_none());

        for bad in
            ["save_every_steps=-1", "save_every_steps=1.5", "save_every_steps=nope", "save_every_steps=null"]
        {
            let err = apply_sets(TrainConfig::for_arch("folo-n"), &[bad.into()]).unwrap_err();
            assert_eq!(err.code, "invalid_config", "{bad}");
        }
    }

    #[test]
    fn apply_sets_supports_transfer_match_classes() {
        let base = TrainConfig::for_arch("folo2-n");
        assert!(!base.transfer_match_classes);
        assert!(serde_json::to_value(&base).unwrap().get("transfer_match_classes").is_none());

        let enabled = apply_sets(base, &["transfer_match_classes=true".into()]).unwrap();
        assert!(enabled.transfer_match_classes);
        enabled.validate().unwrap();

        let disabled = apply_sets(enabled, &["transfer_match_classes=false".into()]).unwrap();
        assert!(!disabled.transfer_match_classes);
        assert!(serde_json::to_value(&disabled).unwrap().get("transfer_match_classes").is_none());
    }

    #[test]
    fn apply_sets_supports_aux_head_gain() {
        let base = TrainConfig::for_arch("folo2-n");
        assert!(serde_json::to_value(&base).unwrap().get("aux_head_gain").is_none());
        let cfg = apply_sets(base, &["aux_head_gain=0.3".into()]).unwrap();
        assert!((cfg.aux_head_gain - 0.3).abs() < 1e-6);
        cfg.validate().unwrap();

        let cleared = apply_sets(cfg, &["aux_head_gain=0.0".into()]).unwrap();
        assert_eq!(cleared.aux_head_gain, 0.0);
        assert!(serde_json::to_value(&cleared).unwrap().get("aux_head_gain").is_none());

        let v1_bad = apply_sets(TrainConfig::for_arch("folo-n"), &["aux_head_gain=0.3".into()]).unwrap();
        assert!(v1_bad.validate().is_err());
    }

    #[test]
    fn apply_sets_supports_pseudo_weight_gamma() {
        let base = TrainConfig::for_arch("folo-n");
        assert!(serde_json::to_value(&base).unwrap()["loss"].get("pseudo_weight_gamma").is_none());

        let cfg = apply_sets(base, &["loss.pseudo_weight_gamma=1.0".into()]).unwrap();
        assert_eq!(cfg.loss.pseudo_weight_gamma, 1.0);
        assert_eq!(serde_json::to_value(&cfg).unwrap()["loss"]["pseudo_weight_gamma"], json!(1.0));
        cfg.validate().unwrap();

        let max_cfg = apply_sets(cfg.clone(), &["loss.pseudo_weight_gamma=10.0".into()]).unwrap();
        assert_eq!(max_cfg.loss.pseudo_weight_gamma, 10.0);
        max_cfg.validate().unwrap();

        let disabled = apply_sets(cfg, &["loss.pseudo_weight_gamma=0.0".into()]).unwrap();
        assert_eq!(disabled.loss.pseudo_weight_gamma, 0.0);
        assert!(serde_json::to_value(&disabled).unwrap()["loss"].get("pseudo_weight_gamma").is_none());
        disabled.validate().unwrap();

        for bad in ["loss.pseudo_weight_gamma=-0.1", "loss.pseudo_weight_gamma=10.1"] {
            let out = apply_sets(TrainConfig::for_arch("folo-n"), &[bad.into()]).unwrap();
            assert!(out.validate().is_err(), "{bad}");
        }
        for bad in
            ["loss.pseudo_weight_gamma=NaN", "loss.pseudo_weight_gamma=nope", "loss.pseudo_weight_gamma=null"]
        {
            let err = apply_sets(TrainConfig::for_arch("folo-n"), &[bad.into()]).unwrap_err();
            assert_eq!(err.code, "invalid_config", "{bad}");
        }
    }

    #[test]
    fn apply_sets_supports_keep_last_epochs() {
        let base = TrainConfig::for_arch("folo-n");
        assert_eq!(base.keep_last_epochs, 0);
        assert!(serde_json::to_value(&base).unwrap().get("keep_last_epochs").is_none());

        let cfg = apply_sets(base, &["keep_last_epochs=5".into()]).unwrap();
        assert_eq!(cfg.keep_last_epochs, 5);
        cfg.validate().unwrap();

        let max = apply_sets(cfg.clone(), &["keep_last_epochs=100".into()]).unwrap();
        assert_eq!(max.keep_last_epochs, 100);
        max.validate().unwrap();

        let disabled = apply_sets(max, &["keep_last_epochs=0".into()]).unwrap();
        assert_eq!(disabled.keep_last_epochs, 0);
        assert!(serde_json::to_value(&disabled).unwrap().get("keep_last_epochs").is_none());

        for bad in
            ["keep_last_epochs=-1", "keep_last_epochs=1.5", "keep_last_epochs=nope", "keep_last_epochs=null"]
        {
            let err = apply_sets(TrainConfig::for_arch("folo-n"), &[bad.into()]).unwrap_err();
            assert_eq!(err.code, "invalid_config", "{bad}");
        }

        let over = apply_sets(TrainConfig::for_arch("folo-n"), &["keep_last_epochs=101".into()]).unwrap();
        assert_eq!(over.validate().unwrap_err().code(), "invalid_config");
    }

    #[test]
    fn apply_sets_supports_repeat_factor_t() {
        let base = TrainConfig::for_arch("folo-n");
        assert_eq!(base.repeat_factor_t, 0.0);
        assert!(serde_json::to_value(&base).unwrap().get("repeat_factor_t").is_none());

        let cfg = apply_sets(base, &["repeat_factor_t=0.005".into()]).unwrap();
        assert!((cfg.repeat_factor_t - 0.005).abs() < 1e-7);
        cfg.validate().unwrap();

        let one = apply_sets(cfg.clone(), &["repeat_factor_t=1.0".into()]).unwrap();
        assert_eq!(one.repeat_factor_t, 1.0);
        one.validate().unwrap();

        let disabled = apply_sets(one, &["repeat_factor_t=0.0".into()]).unwrap();
        assert_eq!(disabled.repeat_factor_t, 0.0);
        assert!(serde_json::to_value(&disabled).unwrap().get("repeat_factor_t").is_none());

        for bad in ["repeat_factor_t=-0.1", "repeat_factor_t=1.5"] {
            let out = apply_sets(TrainConfig::for_arch("folo-n"), &[bad.into()]).unwrap();
            assert_eq!(out.validate().unwrap_err().code(), "invalid_config", "{bad}");
        }
        for bad in ["repeat_factor_t=NaN", "repeat_factor_t=nope", "repeat_factor_t=null"] {
            let err = apply_sets(TrainConfig::for_arch("folo-n"), &[bad.into()]).unwrap_err();
            assert_eq!(err.code, "invalid_config", "{bad}");
        }
    }

    #[test]
    fn apply_sets_supports_distill_teacher_weights() {
        let with_teachers = || TrainConfig {
            distill: Some(folo_vision::DistillConfig::new("t1.folo,t2.folo")),
            ..TrainConfig::for_arch("folo2-n")
        };
        let base = with_teachers();
        assert!(serde_json::to_value(&base).unwrap()["distill"].get("teacher_weights").is_none());

        let cfg = apply_sets(base, &["distill.teacher_weights=[0.6,0.4]".into()]).unwrap();
        let d = cfg.distill.as_ref().unwrap();
        assert_eq!(d.teacher_weights.as_deref(), Some(&[0.6f32, 0.4][..]));
        assert_eq!(
            serde_json::to_value(&cfg).unwrap()["distill"]["teacher_weights"],
            json!([0.6f32, 0.4f32])
        );
        cfg.validate().unwrap();

        let cleared = apply_sets(cfg, &["distill.teacher_weights=null".into()]).unwrap();
        assert_eq!(cleared.distill.as_ref().unwrap().teacher_weights, None);
        assert!(serde_json::to_value(&cleared).unwrap()["distill"].get("teacher_weights").is_none());
        cleared.validate().unwrap();

        for bad in [
            "distill.teacher_weights=[]",
            "distill.teacher_weights=[0.0,1.0]",
            "distill.teacher_weights=[-0.5,1.0]",
        ] {
            let out = apply_sets(with_teachers(), &[bad.into()]).unwrap();
            assert_eq!(out.validate().unwrap_err().code(), "invalid_config", "{bad}");
        }
        for bad in [
            "distill.teacher_weights=nope",
            "distill.teacher_weights=0.5",
            r#"distill.teacher_weights=[0.6,"bad"]"#,
        ] {
            let err = apply_sets(with_teachers(), &[bad.into()]).unwrap_err();
            assert_eq!(err.code, "invalid_config", "{bad}");
        }
        let no_distill =
            apply_sets(TrainConfig::for_arch("folo2-n"), &["distill.teacher_weights=[0.6,0.4]".into()])
                .unwrap_err();
        assert_eq!(no_distill.code, "invalid_config");
    }
}
