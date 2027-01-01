//! The trainer config of a new run: built from the flags, then changed by `--set KEY=VALUE`.

use folo_data::AugmentConfig;
use folo_vision::TrainConfig;
use folo_vision::train::LrScheduleKind;
use serde_json::json;

use crate::cli::TrainArgs;
use crate::output::CliError;

use super::invalid_config;

/// `--max-hours` of a run on this machine, in seconds.
pub(super) fn max_time_secs(args: &TrainArgs) -> Result<Option<f64>, CliError> {
    let Some(h) = args.max_hours else { return Ok(None) };
    invalid_if!(
        !crate::cli::bounds::TRAIN_MAX_HOURS.contains_f64(h),
        "--max-hours must be above 0 and at most 8760, got {h}"
    );
    Ok(Some(h * 3600.0))
}

/// Builds the trainer config from flags, run `name`, `dataset`, `arch`, and `default_head`.
pub(super) fn config_of(
    args: &TrainArgs,
    name: String,
    dataset: String,
    arch: String,
    default_head: folo_vision::model::HeadMode,
) -> Result<TrainConfig, CliError> {
    let base = TrainConfig::for_recipe_and_optimizer(arch, args.recipe.into(), args.optimizer.into())
        .map_err(|e| {
            invalid_config(e.to_string())
                .hint("pass a FOLO v2 architecture such as --model folo2-n or --model folo2-l, or use --recipe standard")
        })?;
    let (cos_lr, lr_schedule) = match args.lr_schedule {
        Some(s) => {
            let kind: LrScheduleKind = s.into();
            (if kind == LrScheduleKind::Linear { false } else { args.cos_lr }, kind)
        }
        None if args.cos_lr => (true, base.lr_schedule),
        None => (base.cos_lr, base.lr_schedule),
    };
    let explicit_scale = args.explicit.iter().any(|k| k == "scale");
    Ok(TrainConfig {
        name,
        dataset,
        data_format: crate::dataset::format_of(args.format),
        epochs: args.epochs,
        max_time_secs: max_time_secs(args)?,
        classes: (!args.classes.is_empty()).then(|| args.classes.clone()),
        single_cls: args.single_cls,
        fraction: args.fraction,
        rect_train: args.rect,
        cls_weights: args.cls_weights.clone(),
        auto_cls_weights: args.auto_cls_weights.unwrap_or(0.0),
        batch: args.batch.fixed_or_default() as usize,
        auto_batch: args.batch.is_auto(),
        auto_batch_target: args
            .auto_batch_target
            .unwrap_or(folo_vision::train::DEFAULT_AUTO_BATCH_UTILIZATION),
        imgsz: args.imgsz,
        device: args.device.clone(),
        lr0: folo_vision::train::f32_decimal(args.lr0),
        lrf: args.lrf,
        cos_lr,
        lr_schedule,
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
            scale_min: if explicit_scale { None } else { base.augment.scale_min },
            scale_max: if explicit_scale { None } else { base.augment.scale_max },
            translate: args.translate,
            close_mosaic: args.close_mosaic,
            ..base.augment
        },
        ..base
    })
}

/// Under `--recipe vit` and `--recipe convnext`, keeps the backbone of that kind that the transfer checkpoint
/// `weights` has instead of the scale default (an explicit `--set v2_vit_backbone=...` or
/// `--set v2_convnext_backbone=...` applied afterward still wins).
pub(super) fn apply_weights_backbone(
    cfg: &mut TrainConfig,
    recipe: crate::cli::RecipeArg,
    weights: &folo_nn::io::ModelConfig,
) {
    let (from, to) = match recipe {
        crate::cli::RecipeArg::Vit => (&weights.vit_backbone, &mut cfg.v2_vit_backbone),
        crate::cli::RecipeArg::ConvNeXt => (&weights.convnext_backbone, &mut cfg.v2_convnext_backbone),
        crate::cli::RecipeArg::Standard | crate::cli::RecipeArg::Frontier => return,
    };
    if from.is_some() {
        to.clone_from(from);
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

/// Whether `--set` gives `distill.<key>`, alone or in a `distill` object.
pub(super) fn sets_distill(sets: &[String], key: &str) -> bool {
    sets.iter().any(|s| {
        s.split_once('=').is_some_and(|(k, raw)| match k.trim() {
            k if k.strip_prefix("distill.") == Some(key) => true,
            "distill" => serde_json::from_str::<serde_json::Value>(raw.trim())
                .ok()
                .and_then(|val| val.as_object().map(|obj| obj.contains_key(key)))
                .unwrap_or(false),
            _ => false,
        })
    })
}

/// Whether `--set` turns the start record on. The dataset is opened for it, before the other settings are known.
pub(super) fn sets_start_record(sets: &[String]) -> Result<bool, CliError> {
    let of_it = |s: &&String| s.split_once('=').is_some_and(|(key, _)| key.trim() == "start_record");
    let sets: Vec<String> = sets.iter().filter(of_it).cloned().collect();
    Ok(apply_sets(TrainConfig::default(), &sets)?.start_record)
}

fn seed_defaults(dst: &mut serde_json::Value, src: serde_json::Value) {
    if let (serde_json::Value::Object(d), serde_json::Value::Object(s)) = (dst, src) {
        for (k, val) in s {
            match d.get_mut(&k) {
                Some(existing) if existing.is_object() && val.is_object() => seed_defaults(existing, val),
                None => {
                    d.insert(k, val);
                }
                _ => {}
            }
        }
    }
}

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
    let prev_wd_explicit = cfg.weight_decay_explicit;
    let prev_blr_explicit = cfg.backbone_lr_explicit;
    let mut explicit_keys = std::collections::HashSet::new();
    let mut v = serde_json::to_value(&cfg).expect("configs serialize");
    if let Some(root) = v.as_object_mut() {
        root.remove("weight_decay_explicit");
        root.remove("backbone_lr_explicit");
    }
    // Keep insertion order stable for unknown-key lists and the first deserialization error.
    // Seed skip-if-none keys so `--set` can address them while keeping default checkpoint JSON clean.
    seed_defaults(
        &mut v,
        json!({
            "lora_rank": 0, "lora_alpha": 16.0, "lora_target": "backbone_and_neck", "lora_train_bn": false,
            "lora_save_adapter": true,
            "max_time_secs": null, "classes": null, "single_cls": false, "fraction": 1.0,
            "rect_train": false, "cls_weights": null, "auto_cls_weights": 0.0, "plots": false,
            "trackers": { "csv": false, "tensorboard": false, "jsonl": false, "webhook": null },
            "start_record": false,
        }),
    );
    seed_defaults(
        &mut v,
        json!({
            "wd_eff": null, "compact_box": null, "cls_channels": null, "v2_plus": null, "v2_iou_head": null,
            "v2_spd_stem": null, "v2_fullpad": null, "v2_fdr_loops": null,
            "v2_mhc_neck": null, "v2_wide_p5": null,
            "v2_spatial_pe": null, "v2_area_attn": null, "v2_aifi_layers": null, "v2_fdr_cls_ctx": null,
            "v2_fdr_edge_sample": null,
            "v2_vit_backbone": null, "v2_convnext_backbone": null, "v2_sta_rich": null,
            "v2_sparse_refine_k": null, "v2_sparse_refine_layers": null,
            "v2_sparse_refine_iter": null,
            "sparse_aux_gain": 0.0, "sparse_cdn_gain": 0.0,
            "sparse_cdn_groups": folo_vision::model::v2::DEFAULT_SPARSE_CDN_GROUPS,
            "transfer_bias_lr_cap": null, "save_every_steps": 0u64, "keep_last_epochs": 0u32,
            "backbone_layer_decay": 1.0,
            "repeat_factor_t": 0.0f32, "transfer_match_classes": false, "grad_checkpoint": false,
            "aux_head_gain": 0.0,
            "augment": { "copy_paste_min_weight": 0.0, "scale_min": null, "scale_max": null, "decay_epochs": 0 },
            "loss": {
                "golsd_weight": 0.0, "golsd_temp": 2.0,
                "pseudo_weight_gamma": 0.0, "pseudo_ignore_below": 0.0,
                "tal": { "stal_min_px": 0.0 },
            },
            "musgd": { "normuon_beta2": null, "cautious": false },
        }),
    );
    if sets_distill(sets, "vfm_dir")
        && let Some(root) = v.as_object_mut()
    {
        root.entry("distill").or_insert_with(|| {
            serde_json::to_value(folo_vision::DistillConfig::default()).expect("distill serializes")
        });
    }
    if let Some(distill) = v.get_mut("distill").and_then(serde_json::Value::as_object_mut) {
        for (key, value) in [
            ("teacher_weights", json!(null)),
            ("bckd_gamma", json!(0.0)),
            ("background_cls_scale", json!(1.0)),
            ("gt_verify", json!(false)),
            ("cross_kd_gain", json!(0.0)),
            ("cwd_gain", json!(0.0)),
            ("cwd_temperature", json!(folo_vision::loss::distill::DEFAULT_CWD_TEMPERATURE)),
            ("vfm_dir", json!(null)),
            ("vfm_gain", json!(0.0)),
            ("vfm_p4_gain", json!(0.0)),
            ("vfm_p3_gain", json!(0.0)),
            ("vfm_rel_gain", json!(0.0)),
            ("iou_gain", json!(0.0)),
            ("close_scale", json!(1.0)),
            ("anneal", json!("none")),
        ] {
            distill.entry(key).or_insert(value);
        }
    }
    for s in sets {
        let Some((key, raw)) = s.split_once('=') else {
            return Err(bad(format!("--set {s}: expected KEY=VALUE")));
        };
        let key_trimmed = key.trim();
        // This changes nothing in a run without `--amp`, but turns off the note about it (`amp_note.rs`).
        if key_trimmed == "amp" && raw.trim() == "false" {
            invalid_if!(cfg.amp, "--set amp=false contradicts --amp; leave one of them out");
            continue;
        }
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
    out.weight_decay_explicit =
        prev_wd_explicit || explicit_keys.contains("weight_decay") || explicit_keys.contains("wd_eff");
    out.backbone_lr_explicit = prev_blr_explicit
        || explicit_keys.contains("backbone_lr_scale")
        || explicit_keys.contains("backbone_layer_decay");
    if explicit_keys.contains("lr_schedule")
        && !explicit_keys.contains("cos_lr")
        && out.lr_schedule == LrScheduleKind::Linear
    {
        out.cos_lr = false;
    }
    if explicit_keys.contains("cos_lr")
        && !explicit_keys.contains("lr_schedule")
        && !out.cos_lr
        && out.lr_schedule == LrScheduleKind::Cosine
    {
        out.lr_schedule = LrScheduleKind::Linear;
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
            out.weight_decay_explicit = false;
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
    fn apply_sets_reaches_the_keys_of_lora_and_trackers() {
        let set = |sets: &[&str]| {
            let sets: Vec<String> = sets.iter().map(ToString::to_string).collect();
            apply_sets(TrainConfig::for_arch("folo-n"), &sets).unwrap()
        };
        // The seeded values are the defaults.
        let plain = set(&["momentum=0.9"]);
        assert_eq!(
            serde_json::to_value(&plain).unwrap(),
            serde_json::to_value(TrainConfig { momentum: 0.9, ..TrainConfig::for_arch("folo-n") }).unwrap()
        );
        let cfg = set(&[
            "lora_rank=8",
            "lora_alpha=4",
            "lora_target={\"custom_patterns\":[\"backbone*cv1\"]}",
            "lora_train_bn=true",
            "lora_save_adapter=false",
            "trackers.csv=true",
            "trackers.webhook=http://127.0.0.1:9000/folo",
        ]);
        cfg.validate().unwrap();
        assert_eq!(
            (cfg.lora_rank, cfg.lora_alpha, cfg.lora_train_bn, cfg.lora_save_adapter),
            (8, 4.0, true, false)
        );
        assert_eq!(
            serde_json::to_value(&cfg.lora_target).unwrap(),
            json!({ "custom_patterns": ["backbone*cv1"] })
        );
        assert_eq!(
            serde_json::to_value(&cfg.trackers).unwrap(),
            json!({ "csv": true, "tensorboard": false, "jsonl": false, "webhook": "http://127.0.0.1:9000/folo" })
        );
        assert_eq!(
            serde_json::to_value(set(&["lora_target=all_conv1x1"]).lora_target).unwrap(),
            "all_conv1x1"
        );
    }

    #[test]
    fn apply_sets_supports_large_scale_jitter_and_decay() {
        let base = TrainConfig::for_arch("folo-n");
        let json = serde_json::to_value(&base).unwrap();
        for key in ["scale_min", "scale_max", "decay_epochs"] {
            assert!(json["augment"].get(key).is_none());
        }
        let cfg = apply_sets(
            base,
            &[
                "augment.scale_min=0.25".into(),
                "augment.scale_max=1.75".into(),
                "augment.decay_epochs=6".into(),
            ],
        )
        .unwrap();
        cfg.validate().unwrap();
        let a = cfg.augment;
        assert_eq!((a.scale_min, a.scale_max, a.decay_epochs), (Some(0.25), Some(1.75), 6));
        let bad = apply_sets(cfg, &["augment.scale_min=null".into()]).unwrap();
        assert!(bad.validate().is_err());
    }

    #[test]
    fn apply_sets_keeps_distill_error_order() {
        let error = |sets: &[&str]| {
            let sets: Vec<_> = sets.iter().map(|s| s.to_string()).collect();
            apply_sets(TrainConfig::for_arch("folo-n"), &sets).unwrap_err().message
        };
        let dir = "distill.vfm_dir=123";
        assert_eq!(error(&[dir, "distill.vfm_gain=bad"]), error(&[dir]));
        let keys = error(&[dir, "unknown=1"]);
        assert!(keys.contains("aux_head_gain, distill"), "{keys}");
    }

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
                "v2_fdr_loops=1".into(),
                "v2_fdr_cls_ctx=true".into(),
                "v2_fdr_edge_sample=true".into(),
                "v2_sparse_refine_k=300".into(),
                "v2_sparse_refine_layers=2".into(),
                "v2_sparse_refine_iter=true".into(),
            ],
        )
        .unwrap();
        assert_eq!(
            (
                frontier.v2_wide_p5,
                frontier.v2_spatial_pe,
                frontier.v2_area_attn,
                frontier.v2_aifi_layers,
                frontier.v2_fdr_loops,
                frontier.v2_fdr_cls_ctx,
                frontier.v2_fdr_edge_sample,
                frontier.v2_sparse_refine_k,
                frontier.v2_sparse_refine_layers,
                frontier.v2_sparse_refine_iter,
            ),
            (
                Some(true),
                Some(true),
                Some(true),
                Some(2),
                Some(1),
                Some(true),
                Some(true),
                Some(300),
                Some(2),
                Some(true),
            )
        );

        let parsed = <crate::cli::FusionArg as clap::ValueEnum>::from_str("w2", true).unwrap();
        assert_eq!(folo_vision::fusion::BoxFusion::from(parsed), folo_vision::fusion::BoxFusion::W2);

        for name in ["dinov2_s", "dinov2_b", "dinov2_b_reg4", "dinov2_l_reg4"] {
            let vit =
                apply_sets(TrainConfig::for_arch("folo2-l"), &[format!("v2_vit_backbone={name}")]).unwrap();
            assert_eq!(vit.v2_vit_backbone.as_deref(), Some(name));
            vit.validate().unwrap();
            let vit_cleared = apply_sets(vit, &["v2_vit_backbone=null".into()]).unwrap();
            assert_eq!(vit_cleared.v2_vit_backbone, None);
        }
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

    fn check_skip_default_key(
        mk_base: impl Fn() -> TrainConfig,
        key: &str,
        valid: &[&str],
        default_val: &str,
        bad_validate: &[&str],
        bad_parse: &[&str],
    ) -> (TrainConfig, TrainConfig) {
        let path = format!("/{}", key.replace('.', "/"));
        let saved = |cfg: &TrainConfig| serde_json::to_value(cfg).unwrap().pointer(&path).cloned();
        let base = mk_base();
        assert!(saved(&base).is_none(), "{key} should be omitted by default");
        let mut cur = base;
        let mut first = None;
        for &val in valid {
            cur = apply_sets(cur, &[format!("{key}={val}")]).unwrap();
            cur.validate().unwrap();
            if first.is_none() {
                first = Some(cur.clone());
            } else {
                assert_eq!(saved(&cur), Some(serde_json::from_str(val).unwrap()), "{key}={val}");
            }
        }
        let cleared = apply_sets(cur, &[format!("{key}={default_val}")]).unwrap();
        cleared.validate().unwrap();
        assert!(saved(&cleared).is_none(), "{key}={default_val} should omit key");
        for &bad in bad_validate {
            let out = apply_sets(mk_base(), &[format!("{key}={bad}")]).unwrap();
            assert_eq!(out.validate().unwrap_err().code(), "invalid_config", "{key}={bad}");
        }
        for &bad in bad_parse {
            let err = apply_sets(mk_base(), &[format!("{key}={bad}")]).unwrap_err();
            assert_eq!(err.code, "invalid_config", "{key}={bad}");
        }
        (first.unwrap(), cleared)
    }

    #[test]
    fn apply_sets_supports_save_every_steps() {
        let (cfg, cleared) = check_skip_default_key(
            || TrainConfig::for_arch("folo-n"),
            "save_every_steps",
            &["5"],
            "0",
            &[],
            &["-1", "1.5", "nope", "null"],
        );
        assert_eq!((cfg.save_every_steps, cleared.save_every_steps), (5, 0));
    }

    #[test]
    fn apply_sets_supports_transfer_match_classes() {
        let (enabled, disabled) = check_skip_default_key(
            || TrainConfig::for_arch("folo2-n"),
            "transfer_match_classes",
            &["true"],
            "false",
            &[],
            &[],
        );
        assert!(enabled.transfer_match_classes && !disabled.transfer_match_classes);
    }

    #[test]
    fn apply_sets_supports_grad_checkpoint() {
        let (enabled, disabled) = check_skip_default_key(
            || TrainConfig::for_arch("folo2-l"),
            "grad_checkpoint",
            &["true"],
            "false",
            &[],
            &["1", "nope", "null"],
        );
        assert!(enabled.grad_checkpoint && !disabled.grad_checkpoint);
    }

    #[test]
    fn apply_sets_supports_aux_head_gain() {
        let (cfg, cleared) = check_skip_default_key(
            || TrainConfig::for_arch("folo2-n"),
            "aux_head_gain",
            &["0.3"],
            "0.0",
            &[],
            &[],
        );
        assert!((cfg.aux_head_gain - 0.3).abs() < 1e-6 && cleared.aux_head_gain == 0.0);
        let v1_ok = apply_sets(TrainConfig::for_arch("folo-n"), &["aux_head_gain=0.3".into()]).unwrap();
        assert!(v1_ok.validate().is_ok() && (v1_ok.aux_head_gain - 0.3).abs() < 1e-6);
    }

    #[test]
    fn apply_sets_supports_sparse_aux_and_cdn_keys() {
        let mk_sparse = || {
            let mut tc = TrainConfig::for_arch("folo2-n");
            tc.v2_sparse_refine_k = Some(300);
            tc.v2_sparse_refine_layers = Some(2);
            tc
        };
        let (aux, aux_clr) = check_skip_default_key(
            mk_sparse,
            "sparse_aux_gain",
            &["0.5", "1.0"],
            "0.0",
            &["-0.1", "10.5"],
            &["NaN", "nope", "null"],
        );
        assert!((aux.sparse_aux_gain - 0.5).abs() < 1e-6 && aux_clr.sparse_aux_gain == 0.0);

        let (cdn, cdn_clr) = check_skip_default_key(
            mk_sparse,
            "sparse_cdn_gain",
            &["0.75", "2.0"],
            "0.0",
            &["-0.1", "10.5"],
            &["NaN", "nope", "null"],
        );
        assert!((cdn.sparse_cdn_gain - 0.75).abs() < 1e-6 && cdn_clr.sparse_cdn_gain == 0.0);

        let (grp, grp_clr) = check_skip_default_key(
            mk_sparse,
            "sparse_cdn_groups",
            &["3", "8"],
            "5",
            &["0", "11"],
            &["-1", "1.5", "nope", "null"],
        );
        assert_eq!((grp.sparse_cdn_groups, grp_clr.sparse_cdn_groups), (3, 5));
    }

    #[test]
    fn apply_sets_supports_pseudo_weight_gamma() {
        let (cfg, cleared) = check_skip_default_key(
            || TrainConfig::for_arch("folo-n"),
            "loss.pseudo_weight_gamma",
            &["1.0", "10.0"],
            "0.0",
            &["-0.1", "10.1"],
            &["NaN", "nope", "null"],
        );
        assert_eq!((cfg.loss.pseudo_weight_gamma, cleared.loss.pseudo_weight_gamma), (1.0, 0.0));
        assert_eq!(serde_json::to_value(&cfg).unwrap()["loss"]["pseudo_weight_gamma"], json!(1.0));
    }

    #[test]
    fn apply_sets_supports_pseudo_ignore_below() {
        let (cfg, cleared) = check_skip_default_key(
            || TrainConfig::for_arch("folo-n"),
            "loss.pseudo_ignore_below",
            &["0.25", "0.75"],
            "0.0",
            &["-0.1", "1.0", "1.5"],
            &["NaN", "nope", "null"],
        );
        assert_eq!((cfg.loss.pseudo_ignore_below, cleared.loss.pseudo_ignore_below), (0.25, 0.0));
        assert_eq!(serde_json::to_value(&cfg).unwrap()["loss"]["pseudo_ignore_below"], json!(0.25));
    }

    #[test]
    fn apply_sets_supports_keep_last_epochs() {
        let (cfg, cleared) = check_skip_default_key(
            || TrainConfig::for_arch("folo-n"),
            "keep_last_epochs",
            &["5", "100"],
            "0",
            &["101"],
            &["-1", "1.5", "nope", "null"],
        );
        assert_eq!((cfg.keep_last_epochs, cleared.keep_last_epochs), (5, 0));
    }

    #[test]
    fn apply_sets_supports_repeat_factor_t() {
        let (cfg, cleared) = check_skip_default_key(
            || TrainConfig::for_arch("folo-n"),
            "repeat_factor_t",
            &["0.005", "1.0"],
            "0.0",
            &["-0.1", "1.5"],
            &["NaN", "nope", "null"],
        );
        assert!((cfg.repeat_factor_t - 0.005).abs() < 1e-7 && cleared.repeat_factor_t == 0.0);
    }

    #[test]
    fn apply_sets_supports_distill_teacher_weights() {
        let with_teachers = || TrainConfig {
            distill: Some(folo_vision::DistillConfig::new("t1.folo,t2.folo")),
            ..TrainConfig::for_arch("folo2-n")
        };
        let (cfg, cleared) = check_skip_default_key(
            with_teachers,
            "distill.teacher_weights",
            &["[0.6,0.4]"],
            "null",
            &["[]", "[0.0,1.0]", "[-0.5,1.0]"],
            &["nope", "0.5", r#"[0.6,"bad"]"#],
        );
        assert_eq!(cfg.distill.as_ref().unwrap().teacher_weights.as_deref(), Some(&[0.6f32, 0.4][..]));
        assert_eq!(cleared.distill.as_ref().unwrap().teacher_weights, None);
        let no_distill =
            apply_sets(TrainConfig::for_arch("folo2-n"), &["distill.teacher_weights=[0.6,0.4]".into()])
                .unwrap_err();
        assert_eq!(no_distill.code, "invalid_config");
    }

    #[test]
    fn recipe_cli_expansion_override_precedence_and_error_guards() {
        use clap::Parser;
        use folo_vision::train::OptimizerChoice;

        let build = |cmd: &str| {
            let args = super::super::tests::parse_train_cmd(cmd);
            let base = config_of(
                &args,
                "r".into(),
                "d".into(),
                args.model.clone(),
                folo_vision::model::HeadMode::O2m,
            )?;
            apply_sets(base, &args.set)
        };

        // 1. Standard preserves exact default behavior on v1 and v2.
        let std_v1 = build("folo train --data d --model folo-n --recipe standard").unwrap();
        assert_eq!(std_v1, build("folo train --data d --model folo-n").unwrap());
        assert!(!std_v1.cos_lr && std_v1.lr_schedule == LrScheduleKind::Linear);

        // 2. Frontier expands all zero-teacher breakthrough keys on folo2-*.
        let fr = build("folo train --data d --model folo2-l --recipe frontier").unwrap();
        fr.validate().unwrap();
        assert_eq!(
            (
                fr.v2_fdr_loops,
                fr.v2_fdr_cls_ctx,
                fr.v2_fdr_edge_sample,
                fr.v2_mhc_neck,
                fr.v2_iou_head,
                fr.v2_fullpad,
                fr.v2_sparse_refine_k,
                fr.v2_sparse_refine_layers,
            ),
            (Some(2), Some(true), Some(true), Some(true), Some(true), Some(true), Some(300), Some(2))
        );
        assert_eq!(
            (
                fr.sparse_cdn_gain,
                fr.sparse_aux_gain,
                fr.loss.mal_gamma,
                fr.loss.dfl_ot_weight,
                fr.loss.golsd_weight,
                fr.loss.tal.eps_free,
                fr.loss.tal.stal_min_px,
            ),
            (1.0, 0.5, 1.5, 0.25, 0.5, true, 16.0)
        );
        assert_eq!(
            (
                fr.augment.scale_min,
                fr.augment.scale_max,
                fr.augment.decay_epochs,
                fr.multi_scale,
                fr.multi_scale_interval,
                fr.keep_last_epochs,
                fr.ema_mode,
                fr.cos_lr,
                fr.lr_schedule,
            ),
            (Some(0.1), Some(2.0), 6, 0.25, 16, 5, folo_nn::EmaMode::Power, true, LrScheduleKind::Cosine)
        );

        // 3. Vit recipe selects scale-matched backbone, grad_checkpoint, and auto AdamW + LLRD.
        let vit_s = build("folo train --data d --model folo2-s --recipe vit").unwrap();
        let vit_l = build("folo train --data d --model folo2-l --recipe vit").unwrap();
        assert_eq!(
            (vit_s.v2_vit_backbone.as_deref(), vit_l.v2_vit_backbone.as_deref(), vit_l.grad_checkpoint),
            (Some("vit_t"), Some("dinov2_s_reg4"), true)
        );
        assert_eq!(vit_l.resolve_optimizer(20_000, 80).kind, folo_nn::optim::OptimKind::AdamW);
        assert_eq!(vit_l.resolved_backbone_lr(), (0.5, 0.85));

        // 4. Explicit CLI flags and `--set` apply AFTER the recipe and cleanly override recipe fields.
        let ov = build(
            "folo train --data d --model folo2-l --recipe vit --optimizer adamw --lr0 0.0003 --batch 8 --amp \
             --lr-schedule linear --mosaic 0.5 --set loss.mal_gamma=2.0 --set multi_scale=0.0 \
             --set grad_checkpoint=false --set ema_mode=legacy --set backbone_lr_scale=0.2",
        )
        .unwrap();
        ov.validate().unwrap();
        assert_eq!(
            (
                ov.optimizer,
                ov.lr0,
                ov.batch,
                ov.amp,
                ov.effective_lr_schedule(),
                ov.augment.mosaic,
                ov.loss.mal_gamma,
                ov.multi_scale,
                ov.grad_checkpoint,
                ov.ema_mode,
                ov.resolved_backbone_lr(),
            ),
            (
                OptimizerChoice::Adamw,
                0.0003,
                8,
                true,
                LrScheduleKind::Linear,
                0.5,
                2.0,
                0.0,
                false,
                folo_nn::EmaMode::Legacy,
                (0.2, 1.0),
            )
        );

        // 5. Rejects v1 models on frontier/vit, and rejects `--recipe` with `--resume` or `--cloud`.
        for cmd in [
            "folo train --data d --model folo-n --recipe frontier",
            "folo train --data d --model folo-s --recipe vit",
        ] {
            let err = build(cmd).unwrap_err();
            assert_eq!(
                (err.exit, err.code.as_str()),
                (crate::output::ExitCode::Usage, "invalid_config"),
                "{cmd}"
            );
            assert!(err.message.contains("folo2"), "{cmd}: {}", err.message);
        }
        for bad_cli in [
            "folo train --resume r/weights/last.folo --recipe frontier",
            "folo train --resume r/weights/last.folo --recipe standard",
            "folo train --data d --cloud cc_1 --recipe frontier",
        ] {
            let err = crate::cli::Cli::try_parse_from(bad_cli.split_whitespace()).unwrap_err();
            assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict, "{bad_cli}: {err}");
        }

        // 6. Explicit ViT weight_decay (`0.0005` / `0.004`) and `(1.0, 1.0)` LLRD overrides survive
        //    both `--recipe vit`, raw `--set v2_vit_backbone=...`, and JSON round-trips (`--resume`).
        for base_cmd in [
            "folo train --data d --model folo2-l --recipe vit",
            "folo train --data d --model folo2-l --set v2_vit_backbone=dinov2_s_reg4",
        ] {
            for wd in [0.0005_f64, 0.004_f64] {
                let cmd = format!(
                    "{base_cmd} --set weight_decay={wd} --set backbone_lr_scale=1.0 --set backbone_layer_decay=1.0"
                );
                let parsed = build(&cmd).unwrap();
                let round_tripped: TrainConfig =
                    serde_json::from_value(serde_json::to_value(&parsed).unwrap()).unwrap();
                let acc = round_tripped.accumulate();
                let resolved_wd = round_tripped.resolved_train(20_000, 80).weight_decay;
                let want_wd =
                    folo_nn::optim::effective_weight_decay(wd, round_tripped.batch, acc, round_tripped.nbs);
                assert!((resolved_wd - want_wd).abs() < 1e-12, "{cmd}: got {resolved_wd}, want {want_wd}");
                assert_eq!(round_tripped.resolved_backbone_lr(), (1.0, 1.0), "{cmd}");
            }
        }

        // 7. Explicit `--scale` clears recipe LSJ bounds (unless re-set via `--set`), and `--set cos_lr=false`
        //    reconciles recipe `lr_schedule = cosine` back to `linear`.
        let scale_zero = build("folo train --data d --model folo2-l --recipe frontier --scale 0").unwrap();
        assert_eq!(
            (scale_zero.augment.scale, scale_zero.augment.scale_min, scale_zero.augment.scale_max),
            (0.0, None, None)
        );
        let scale_and_set = build(
            "folo train --data d --model folo2-l --recipe frontier --scale 0 \
             --set augment.scale_min=0.2 --set augment.scale_max=1.5",
        )
        .unwrap();
        assert_eq!(
            (scale_and_set.augment.scale, scale_and_set.augment.scale_min, scale_and_set.augment.scale_max),
            (0.0, Some(0.2), Some(1.5))
        );
        let lin = build("folo train --data d --model folo2-l --recipe frontier --set cos_lr=false").unwrap();
        assert_eq!(
            (lin.cos_lr, lin.lr_schedule, lin.effective_lr_schedule()),
            (false, LrScheduleKind::Linear, LrScheduleKind::Linear)
        );

        // 8. Under `--recipe vit`, a transfer checkpoint's `vit_backbone` is preserved over the scale default,
        //    while an explicit `--set v2_vit_backbone=...` still overrides it.
        let mut xfer = config_of(
            &super::super::tests::parse_train_cmd("folo train --data d --weights vit.folo --recipe vit"),
            "r".into(),
            "d".into(),
            "folo2-l".into(),
            folo_vision::model::HeadMode::O2m,
        )
        .unwrap();
        assert_eq!(xfer.v2_vit_backbone.as_deref(), Some("dinov2_s_reg4"));
        let mut src = folo_nn::io::ModelConfig::new_v2("l", 80).unwrap();
        src.vit_backbone = Some("vit_t".into());
        apply_weights_backbone(&mut xfer, crate::cli::RecipeArg::Vit, &src);
        assert_eq!(xfer.v2_vit_backbone.as_deref(), Some("vit_t"));
        let overridden = apply_sets(xfer, &["v2_vit_backbone=dinov2_s".into()]).unwrap();
        assert_eq!(overridden.v2_vit_backbone.as_deref(), Some("dinov2_s"));

        // 9. `--recipe convnext` resolves its own backbone, keeps the one of ConvNeXt weights, and ignores ViT weights.
        let mut cnx = build("folo train --data d --model folo2-l --recipe convnext").unwrap();
        cnx.validate().unwrap();
        assert_eq!(
            (cnx.v2_convnext_backbone.as_deref(), cnx.v2_vit_backbone.as_deref(), cnx.grad_checkpoint),
            (Some("convnext_s"), None, true)
        );
        assert_eq!(cnx.resolve_optimizer(20_000, 80).kind, folo_nn::optim::OptimKind::AdamW);
        apply_weights_backbone(&mut cnx, crate::cli::RecipeArg::ConvNeXt, &src);
        assert_eq!(cnx.v2_convnext_backbone.as_deref(), Some("convnext_s"));
        (src.vit_backbone, src.convnext_backbone) = (None, Some("convnext_b".into()));
        apply_weights_backbone(&mut cnx, crate::cli::RecipeArg::ConvNeXt, &src);
        assert_eq!((cnx.v2_convnext_backbone.as_deref(), cnx.v2_vit_backbone), (Some("convnext_b"), None));

        let rich = build("folo train --data d --model folo2-s --recipe vit --set v2_sta_rich=false").unwrap();
        assert_eq!((vit_s.v2_sta_rich, rich.v2_sta_rich), (Some(true), Some(false)));
        let both =
            build("folo train --data d --model folo2-s --recipe vit --set v2_convnext_backbone=convnext_t")
                .unwrap();
        assert!(both.validate().is_err());
    }
}
