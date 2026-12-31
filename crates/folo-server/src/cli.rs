//! The `folo train` command of a [`TrainConfig`] (`RunEstimate.cli`, `GET /api/runs/{id}/cli`): the flags the CLI
//! maps back to the same training settings, so a run set up in Studio or over the API can be repeated from a
//! terminal on the server's machine. `crates/folo-cli`'s tests parse it with the real `folo` arguments and compare the
//! resulting config with the server's.

use folo_api::{CliCommand, DatasetFormat, Head, Optimizer, TrainConfig};

crate::util::delegate_methods! {
    fn default_api_config() -> TrainConfig => serde_json::from_value(serde_json::json!({ "dataset_id": "" })).expect("TrainConfig has defaults");
    /// The `auto` rule (`TrainConfig.auto_rule`, docs/MODEL.md §8.2) a run trained with.
    pub fn recorded_auto_rule(run_dir: &std::path::Path) -> Option<u32> => Some(recorded_train(run_dir)?.get("auto_rule").and_then(serde_json::Value::as_u64).map_or(1, |r| r as u32));
    /// The warmup floor (`TrainConfig.warmup_floor`, docs/MODEL.md §8.4) a run trained with.
    pub fn recorded_warmup_floor(run_dir: &std::path::Path) -> Option<u64> => Some(recorded_train(run_dir)?.get("warmup_floor").and_then(serde_json::Value::as_u64).unwrap_or(folo_nn::WARMUP_FLOOR));
    /// The EMA window fraction (`TrainConfig.ema_run_fraction`, docs/MODEL.md §8.5) a run trained with.
    pub fn recorded_ema_run_fraction(run_dir: &std::path::Path) -> Option<f64> => Some(recorded_train(run_dir)?.get("ema_run_fraction").and_then(serde_json::Value::as_f64).unwrap_or(0.0));
    /// Whether a run started from pretrained weights (`TrainConfig.transfer`, docs/MODEL.md §8.2).
    pub fn recorded_transfer(run_dir: &std::path::Path) -> Option<bool> => Some(recorded_train(run_dir)?.get("transfer").and_then(serde_json::Value::as_bool).unwrap_or(false));
    /// The distillation settings a run trained with (`distill`, docs/MODEL.md §8.9).
    pub fn recorded_distill(run_dir: &std::path::Path) -> Option<folo_vision::DistillConfig> => serde_json::from_value(recorded_train(run_dir)?.get("distill")?.clone()).ok();
    /// Architecture recorded in a run's `config.json` / checkpoint (`arch`), `None` when unrecorded.
    pub fn recorded_arch(run_dir: &std::path::Path) -> Option<String> => recorded_train(run_dir)?.get("arch")?.as_str().map(str::to_string);
    /// Optimizer recorded in a run's `config.json` / checkpoint (`optimizer`), `None` when unrecorded.
    pub fn recorded_optimizer(run_dir: &std::path::Path) -> Option<Optimizer> => serde_json::from_value(recorded_train(run_dir)?.get("optimizer")?.clone()).ok();
    /// Initial learning rate recorded in a run's `config.json` / checkpoint (`lr0`), `None` when unrecorded.
    pub fn recorded_lr0(run_dir: &std::path::Path) -> Option<f32> => recorded_train(run_dir)?.get("lr0")?.as_f64().map(|v| v as f32);
    fn targets_v2_model(cmd: &CliCommand) -> bool => cmd.argv.windows(2).any(|w| w[0] == "--model" && w[1].starts_with("folo2-")) || cmd.argv.iter().any(|a| a.starts_with("--model=folo2-"));
    // The backbones that `auto` rule 7 trains with AdamW + LLRD.
    fn targets_pretrained_backbone(cmd: &CliCommand) -> bool => cmd.argv.windows(2).any(|w| w[0] == "--set" && ["v2_vit_backbone=", "v2_convnext_backbone="].iter().any(|k| w[1].starts_with(k)));
    fn starts_from_weights(cmd: &CliCommand) -> bool => cmd.argv.iter().any(|a| a == "--weights" || a.starts_with("--weights="));
    fn push_set(cmd: &mut CliCommand, k: &str, v: impl std::fmt::Display) => cmd.argv.extend(["--set".to_string(), format!("{k}={v}")]);
    fn push_flag(cmd: &mut CliCommand, flag: &str, v: impl Into<String>) => cmd.argv.extend([flag.to_string(), v.into()]);
    fn refresh_cli(cmd: CliCommand) -> CliCommand => CliCommand { cli: shell_join(&cmd.argv), argv: cmd.argv };
    /// `argv` as one command line, quoted for PowerShell (as Studio shows commands).
    pub fn shell_join(argv: &[String]) -> String => argv.iter().map(|a| quote(a)).collect::<Vec<_>>().join(" ");
}

/// The command that trains `config` on the dataset at `data` (a path on the server's machine) read as `format`
/// (the registered format: `--format` unless it is `auto`), starting from `weights` (a `.folo` path there, or a
/// published name; `None` trains from scratch).
///
/// Settings equal to the CLI's defaults are left out (they are the API's defaults too). With `weights` the
/// architecture is the weights' (the CLI refuses `--model` with `--weights`), and the head is always given: the CLI
/// defaults to the weights file's head, the API to `o2m`. A value that starts with `-` (a run named `--amp`) is
/// attached as `--flag=value`, so it is never read as a flag. A Colab swarm uses registered
/// dataset and weight IDs and the original compute options, since a local run cannot repeat it.
pub fn train_command(
    config: &TrainConfig,
    data: &str,
    format: DatasetFormat,
    weights: Option<&str>,
) -> CliCommand {
    let d = default_api_config();
    let mut argv: Vec<String> = ["folo", "train"].map(String::from).to_vec();
    let mut arg = |flag: &str, value: String| {
        if value.starts_with('-') {
            argv.push(format!("--{flag}={value}"));
        } else {
            argv.push(format!("--{flag}"));
            argv.push(value);
        }
    };
    let swarm = config.compute.as_ref().filter(|c| c.swarm_size > 1);
    let (data, format, weights) = if let Some(c) = swarm {
        arg("cloud", c.connection_id.clone());
        arg("offer", c.offer_id.clone());
        arg("swarm-size", c.swarm_size.to_string());
        arg("max-hours", c.max_hours.to_string());
        if let Some(gb) = c.disk_gb {
            arg("disk-gb", gb.to_string());
        }
        (config.dataset_id.as_str(), DatasetFormat::Auto, config.weights.as_deref())
    } else {
        (data, format, weights)
    };
    arg("data", data.to_string());
    match format {
        DatasetFormat::Auto => {}
        DatasetFormat::Yolo => arg("format", "yolo".into()),
        DatasetFormat::Coco => arg("format", "coco".into()),
    }
    match weights {
        Some(w) => arg("weights", w.to_string()),
        None if config.arch != d.arch => arg("model", config.arch.as_str().to_string()),
        None => {}
    }
    if !config.name.trim().is_empty() {
        arg("name", config.name.clone());
    }
    for (flag, v, dv) in [
        ("epochs", config.epochs.to_string(), d.epochs.to_string()),
        ("batch", config.batch.to_string(), d.batch.to_string()),
        ("imgsz", config.imgsz.to_string(), d.imgsz.to_string()),
    ] {
        if v != dv {
            arg(flag, v);
        }
    }
    if swarm.is_none() && config.device != d.device {
        arg("device", config.device.clone());
    }
    if config.optimizer != d.optimizer
        && let Some(o) = match config.optimizer {
            Optimizer::Auto => Some("auto"),
            Optimizer::Sgd => Some("sgd"),
            Optimizer::Adamw => Some("adamw"),
            Optimizer::Musgd => Some("musgd"),
            Optimizer::Unknown => None,
        }
    {
        arg("optimizer", o.to_string());
    }
    if config.lr0 != d.lr0 {
        arg("lr0", config.lr0.to_string());
    }
    if config.seed != d.seed {
        arg("seed", config.seed.to_string());
    }
    if weights.is_some() || config.head != Head::O2m {
        arg("head", config.head.as_str().to_string());
    }
    let (a, da) = (&config.augment, &d.augment);
    for (flag, v, dv) in [
        ("mosaic", a.mosaic, da.mosaic),
        ("mixup", a.mixup, da.mixup),
        ("fliplr", a.fliplr, da.fliplr),
        ("scale", a.scale, da.scale),
        ("translate", a.translate, da.translate),
    ] {
        if v != dv {
            arg(flag, v.to_string());
        }
    }
    if a.hsv != da.hsv {
        arg("hsv", a.hsv.map(|v| v.to_string()).join(","));
    }
    if a.close_mosaic != da.close_mosaic {
        arg("close-mosaic", a.close_mosaic.to_string());
    }
    let tv = folo_vision::TrainConfig::default();
    if let Some(lrf) = config.lrf
        && (folo_vision::train::f32_decimal(lrf) - tv.lrf).abs() > 1e-12
    {
        arg("lrf", lrf.to_string());
    }
    if let Some(w) = config.warmup_epochs
        && (folo_vision::train::f32_decimal(w) - tv.warmup_epochs).abs() > 1e-12
    {
        arg("warmup-epochs", w.to_string());
    }
    if let Some(p) = config.patience
        && p != tv.patience
    {
        arg("patience", p.to_string());
    }
    if swarm.is_some() && config.device == "hybrid" {
        argv.push("--hybrid".into());
    }
    if config.amp {
        argv.push("--amp".into());
    }
    if config.cos_lr == Some(true) {
        argv.push("--cos-lr".into());
    }
    CliCommand { cli: shell_join(&argv), argv }
}

/// Finalize the swarm command only after recorded settings have been applied. Never
/// substitute a local run or silently drop a setting the cloud CLI cannot express.
pub(crate) fn with_swarm_options(
    mut cmd: CliCommand,
    config: &TrainConfig,
    arch: Option<&str>,
    retries: Option<u32>,
) -> crate::error::Result<CliCommand> {
    if config.compute.as_ref().is_none_or(|c| c.swarm_size == 1) {
        return Ok(cmd);
    }
    if arch.is_some_and(|a| a.starts_with("folo2-")) {
        return Err(crate::error::Error::invalid_config(
            "folo train --cloud cannot repeat FOLO v2-Iso runs. Use the run API instead.",
        ));
    }
    if let Some(flag) = cmd.argv.iter().find(|a| {
        matches!(
            a.as_str(),
            "--lrf" | "--warmup-epochs" | "--patience" | "--cos-lr" | "--teacher" | "--vfm-dir" | "--set"
        )
    }) {
        return Err(crate::error::Error::invalid_config(format!(
            "folo train --cloud cannot repeat this swarm's {flag} setting. Use the run API instead."
        )));
    }
    if let Some(n) = retries {
        crate::store::check_max_preempt_retries(Some(n), true)?;
        cmd.argv.extend(["--max-preempt-retries".into(), n.to_string()]);
        cmd.cli = shell_join(&cmd.argv);
    }
    Ok(cmd)
}

/// Refuses (`invalid_config`) the command of a config whose optimizer this build does not know
/// ([`Optimizer::Unknown`]: a run made by a newer FOLO).
pub fn check_optimizer(config: &TrainConfig) -> crate::error::Result<()> {
    if config.optimizer != Optimizer::Unknown {
        return Ok(());
    }
    Err(crate::error::Error::invalid_config(
        "this run's optimizer is unknown to this server (made by a newer FOLO): no folo train command here repeats it",
    )
    .hint("use the CLI of the FOLO version that made the run, or start a new run with --optimizer auto, sgd, adamw or musgd"))
}

fn recorded_train(run_dir: &std::path::Path) -> Option<serde_json::Value> {
    if let Ok(bytes) = std::fs::read(run_dir.join("config.json")) {
        let mut v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        return Some(v.get_mut("train")?.take());
    }
    ["last.folo", "best.folo"].iter().find_map(|f| {
        let header =
            folo_nn::io::safetensors::Container::read_header(&run_dir.join("weights").join(f)).ok()?;
        serde_json::from_str(header.metadata?.get("folo.train")?).ok()
    })
}

/// `cmd` with `--set auto_rule=N` when `config` asks for `auto` and the run trained under an older rule.
pub fn with_auto_rule(mut cmd: CliCommand, config: &TrainConfig, rule: Option<u32>) -> CliCommand {
    let current = folo_vision::TrainConfig::default().auto_rule;
    // Never elide rule 5/6 when `--weights` is present: a checkpoint can supply a ViT or ConvNeXt backbone
    // whose rule-7 optimizer resolution differs from rules 5/6.
    let elide_rule = !starts_from_weights(&cmd)
        && (matches!(
            (rule, current),
            (Some(5), 6 | 7) if !targets_v2_model(&cmd) && !targets_pretrained_backbone(&cmd)
        ) || matches!((rule, current), (Some(6), 7) if !targets_pretrained_backbone(&cmd)));
    if let Some(r) = rule
        && config.optimizer == Optimizer::Auto
        && r != current
        && !elide_rule
    {
        push_set(&mut cmd, "auto_rule", r);
        return refresh_cli(cmd);
    }
    cmd
}

/// `cmd` with `--set warmup_floor=N` when the run trained with another floor than a new run takes.
pub fn with_warmup_floor(mut cmd: CliCommand, floor: Option<u64>) -> CliCommand {
    if let Some(f) = floor
        && f != folo_vision::TrainConfig::default().warmup_floor
    {
        push_set(&mut cmd, "warmup_floor", f);
        return refresh_cli(cmd);
    }
    cmd
}

/// `cmd` with `--set ema_run_fraction=F` when the command starts from weights (`--weights`) and differs from default.
pub fn with_ema_run_fraction(mut cmd: CliCommand, fraction: Option<f64>) -> CliCommand {
    if let Some(f) = fraction
        && starts_from_weights(&cmd)
        && f != folo_vision::TrainConfig::default().ema_run_fraction
    {
        push_set(&mut cmd, "ema_run_fraction", f);
        return refresh_cli(cmd);
    }
    cmd
}

/// The MuSGD step weights a run's config records (`musgd.muon`, `musgd.sgd`).
pub fn recorded_musgd_weights(run_dir: &std::path::Path) -> Option<folo_nn::optim::MuSgdWeights> {
    let train = recorded_train(run_dir)?;
    let d = folo_nn::optim::MuSgdWeights::default();
    let w = |k: &str, def: f64| {
        train.get("musgd").and_then(|m| m.get(k)).and_then(serde_json::Value::as_f64).unwrap_or(def)
    };
    Some(folo_nn::optim::MuSgdWeights { muon: w("muon", d.muon), sgd: w("sgd", d.sgd) })
}

/// `cmd` with `--set auto_rule=4` for an `auto` run under rule 5+ that trained as a transfer run
/// while the command has no `--weights`.
pub fn with_transfer(
    mut cmd: CliCommand,
    config: &TrainConfig,
    rule: Option<u32>,
    transfer: Option<bool>,
    weights: Option<folo_nn::optim::MuSgdWeights>,
) -> CliCommand {
    let current = folo_vision::TrainConfig::default().auto_rule;
    if config.optimizer == Optimizer::Auto
        && transfer == Some(true)
        && rule.unwrap_or(current) >= 5
        && !starts_from_weights(&cmd)
        && !(rule.unwrap_or(current) >= 7 && targets_pretrained_backbone(&cmd))
    {
        if let Some(pos) = cmd.argv.windows(2).position(|w| w[0] == "--set" && w[1].starts_with("auto_rule="))
        {
            cmd.argv[pos + 1] = "auto_rule=4".to_string();
        } else {
            push_set(&mut cmd, "auto_rule", 4);
        }
        if let Some(w) = weights.filter(|w| *w != folo_nn::optim::MuSgdWeights::default()) {
            push_set(&mut cmd, "musgd.muon", w.muon);
            push_set(&mut cmd, "musgd.sgd", w.sgd);
        }
        return refresh_cli(cmd);
    }
    cmd
}

/// `cmd` with `--teacher`, `--vfm-dir`, and `--set distill.<key>=<value>` for each non-default setting.
pub fn with_distill(mut cmd: CliCommand, distill: Option<folo_vision::DistillConfig>) -> CliCommand {
    let Some(d) = distill else { return cmd };
    let start = folo_vision::DistillConfig::default();
    if d.has_teacher() {
        push_flag(&mut cmd, "--teacher", &d.teacher);
        for (k, v, s) in [
            ("cls_gain", d.cls_gain, start.cls_gain),
            ("dfl_gain", d.dfl_gain, start.dfl_gain),
            ("temperature", d.temperature, start.temperature),
            ("bckd_gamma", d.bckd_gamma, start.bckd_gamma),
            ("background_cls_scale", d.background_cls_scale, start.background_cls_scale),
            ("cross_kd_gain", d.cross_kd_gain, start.cross_kd_gain),
            ("cwd_gain", d.cwd_gain, start.cwd_gain),
            ("cwd_temperature", d.cwd_temperature, start.cwd_temperature),
            ("iou_gain", d.iou_gain, start.iou_gain),
        ] {
            if v != s {
                push_set(&mut cmd, &format!("distill.{k}"), v);
            }
        }
        if d.gt_verify != start.gt_verify {
            push_set(&mut cmd, "distill.gt_verify", d.gt_verify);
        }
        if let Some(ws) = &d.teacher_weights {
            let formatted = ws.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
            push_set(&mut cmd, "distill.teacher_weights", format!("[{formatted}]"));
        }
    }
    if let Some(vfm_dir) = &d.vfm_dir {
        push_flag(&mut cmd, "--vfm-dir", vfm_dir);
        if d.vfm_gain != folo_vision::loss::DEFAULT_VFM_GAIN {
            push_set(&mut cmd, "distill.vfm_gain", d.vfm_gain);
        }
        for (name, gain) in [
            ("distill.vfm_p4_gain", d.vfm_p4_gain),
            ("distill.vfm_p3_gain", d.vfm_p3_gain),
            ("distill.vfm_rel_gain", d.vfm_rel_gain),
        ] {
            if gain != 0.0 {
                push_set(&mut cmd, name, gain);
            }
        }
    }
    if d.has_any_active_term() {
        if d.close_scale != start.close_scale {
            push_set(&mut cmd, "distill.close_scale", d.close_scale);
        }
        if d.anneal != start.anneal
            && let Ok(serde_json::Value::String(schedule)) = serde_json::to_value(d.anneal)
        {
            push_set(&mut cmd, "distill.anneal", schedule);
        }
    }
    refresh_cli(cmd)
}

/// `cmd` with `--model <arch>` when `arch` names a `folo2-*` architecture (and no `--weights`).
pub fn with_arch(mut cmd: CliCommand, arch: Option<&str>) -> CliCommand {
    let Some(arch) = arch.filter(|a| a.starts_with("folo2-")) else { return cmd };
    if starts_from_weights(&cmd) {
        return cmd;
    }
    if let Some(pos) = cmd.argv.iter().position(|a| a == "--model") {
        if pos + 1 < cmd.argv.len() {
            cmd.argv[pos + 1] = arch.to_string();
        }
    } else if let Some(pos) = cmd.argv.iter().position(|a| a.starts_with("--model=")) {
        cmd.argv[pos] = format!("--model={arch}");
    } else {
        let insert_at = cmd
            .argv
            .iter()
            .position(|a| a == "--format")
            .or_else(|| cmd.argv.iter().position(|a| a == "--data"))
            .map_or(cmd.argv.len(), |i| (i + 2).min(cmd.argv.len()));
        cmd.argv.insert(insert_at, arch.to_string());
        cmd.argv.insert(insert_at, "--model".to_string());
    }
    cmd.cli = shell_join(&cmd.argv);
    cmd
}

/// `cmd` with `--set` pins for any unified training-recipe field whose recorded value in `run_dir` differs
/// from what a fresh run with `(config, arch)` would take (`docs/MODEL.md` §11.5).
pub fn with_recorded_v2_recipe(
    mut cmd: CliCommand,
    config: &TrainConfig,
    arch: Option<&str>,
    run_dir: &std::path::Path,
) -> CliCommand {
    let arch = arch.unwrap_or(config.arch.as_str());
    let Some(train_val) = recorded_train(run_dir) else { return cmd };
    let Ok(r) = serde_json::from_value::<folo_vision::TrainConfig>(train_val) else { return cmd };
    let Ok(d) = folo_vision::TrainConfig::from_api_with_arch(config, Some(arch)) else { return cmd };
    let mut set = |k: &str, v: String| cmd.argv.extend(["--set".to_string(), format!("{k}={v}")]);
    macro_rules! pin {
        () => {};
        (eq $k:literal => $a:expr, $b:expr; $($rest:tt)*) => { if $a != $b { set($k, $a.to_string()); } pin!($($rest)*); };
        (str $k:literal => $a:expr, $b:expr; $($rest:tt)*) => { if $a != $b { set($k, $a.as_str().to_string()); } pin!($($rest)*); };
        (eps $k:literal => $a:expr, $b:expr, $tol:expr; $($rest:tt)*) => { if ($a - $b).abs() > $tol { set($k, $a.to_string()); } pin!($($rest)*); };
        (serde $k:literal => $a:expr, $b:expr; $($rest:tt)*) => { if $a != $b && let Ok(v) = serde_json::to_value($a) && let Some(s) = v.as_str() { set($k, s.to_string()); } pin!($($rest)*); };
        (opt $k:literal => $a:expr, $b:expr; $($rest:tt)*) => { if $a != $b && let Some(v) = $a { set($k, v.to_string()); } pin!($($rest)*); };
    }
    pin!(
        str "musgd.geo" => r.musgd.geo, d.musgd.geo; eq "loss.tal.eps_free" => r.loss.tal.eps_free, d.loss.tal.eps_free;
        eps "loss.tal.stal_min_px" => r.loss.tal.stal_min_px, d.loss.tal.stal_min_px, 1e-6;
        serde "loss.box_loss" => r.loss.box_loss, d.loss.box_loss; eq "loss.box_gain" => r.loss.box_gain, d.loss.box_gain;
        eps "loss.mal_gamma" => r.loss.mal_gamma, d.loss.mal_gamma, 1e-6;
        eps "loss.dfl_ot_weight" => r.loss.dfl_ot_weight, d.loss.dfl_ot_weight, 1e-6;
        eps "loss.golsd_weight" => r.loss.golsd_weight, d.loss.golsd_weight, 1e-6;
        eq "decoupled_wd" => r.decoupled_wd, d.decoupled_wd; eq "cautious_wd" => r.cautious_wd, d.cautious_wd;
    );
    if (r.weight_decay - d.weight_decay).abs() > 1e-12
        || (r.uses_auto_vit() && r.weight_decay_explicit && r.wd_eff.is_none())
    {
        set("weight_decay", r.weight_decay.to_string());
    }
    pin!(
        opt "wd_eff" => r.wd_eff, d.wd_eff; str "lr_schedule" => r.lr_schedule, d.lr_schedule;
        eq "cos_lr" => r.cos_lr, d.cos_lr; eq "patience" => r.patience, d.patience;
        eps "lrf" => r.lrf, d.lrf, 1e-12; eps "warmup_epochs" => r.warmup_epochs, d.warmup_epochs, 1e-12;
        eps "wsd_decay_fraction" => r.wsd_decay_fraction, d.wsd_decay_fraction, 1e-12; serde "wsd_tail" => r.wsd_tail, d.wsd_tail;
        eq "restarts_cycles" => r.restarts_cycles, d.restarts_cycles; eps "multi_scale" => r.multi_scale, d.multi_scale, 1e-6;
        eq "multi_scale_interval" => r.multi_scale_interval, d.multi_scale_interval;
        eq "keep_last_epochs" => r.keep_last_epochs, d.keep_last_epochs;
        serde "ema_mode" => r.ema_mode, d.ema_mode;
        eq "ema_bn_recalibrate_batches" => r.ema_bn_recalibrate_batches, d.ema_bn_recalibrate_batches;
        opt "augment.scale_min" => r.augment.scale_min, d.augment.scale_min;
        opt "augment.scale_max" => r.augment.scale_max, d.augment.scale_max;
        eq "augment.decay_epochs" => r.augment.decay_epochs, d.augment.decay_epochs;
    );
    if (r.backbone_lr_scale - d.backbone_lr_scale).abs() > 1e-12
        || (r.uses_auto_vit() && r.backbone_lr_explicit)
    {
        set("backbone_lr_scale", r.backbone_lr_scale.to_string());
    }
    if (r.backbone_layer_decay - d.backbone_layer_decay).abs() > 1e-12
        || (r.uses_auto_vit() && r.backbone_lr_explicit)
    {
        set("backbone_layer_decay", r.backbone_layer_decay.to_string());
    }
    // The swarm API can only obtain compact_box or cls_channels from the registered weights.
    // Reusing those weights reproduces the choice without an unsupported --set.
    let swarm_weights = config.weights.is_some() && config.compute.as_ref().is_some_and(|c| c.swarm_size > 1);
    if !(r.compact_box == Some(true) && swarm_weights) {
        pin!(opt "compact_box" => r.compact_box, d.compact_box;);
    }
    if !(r.cls_channels.is_some() && swarm_weights) {
        pin!(opt "cls_channels" => r.cls_channels, d.cls_channels;);
    }
    pin!(
        opt "v2_plus" => r.v2_plus, d.v2_plus; opt "v2_iou_head" => r.v2_iou_head, d.v2_iou_head;
        opt "v2_spd_stem" => r.v2_spd_stem, d.v2_spd_stem; opt "v2_fullpad" => r.v2_fullpad, d.v2_fullpad;
        opt "v2_fdr_loops" => r.v2_fdr_loops, d.v2_fdr_loops; opt "v2_mhc_neck" => r.v2_mhc_neck, d.v2_mhc_neck;
        opt "v2_wide_p5" => r.v2_wide_p5, d.v2_wide_p5; opt "v2_spatial_pe" => r.v2_spatial_pe, d.v2_spatial_pe;
        opt "v2_area_attn" => r.v2_area_attn, d.v2_area_attn; opt "v2_aifi_layers" => r.v2_aifi_layers, d.v2_aifi_layers;
        opt "v2_fdr_cls_ctx" => r.v2_fdr_cls_ctx, d.v2_fdr_cls_ctx;
        opt "v2_fdr_edge_sample" => r.v2_fdr_edge_sample, d.v2_fdr_edge_sample;
        opt "v2_vit_backbone" => &r.v2_vit_backbone, &d.v2_vit_backbone;
        opt "v2_convnext_backbone" => &r.v2_convnext_backbone, &d.v2_convnext_backbone;
        opt "v2_sta_rich" => r.v2_sta_rich, d.v2_sta_rich;
        opt "v2_sparse_refine_k" => r.v2_sparse_refine_k, d.v2_sparse_refine_k;
        opt "v2_sparse_refine_layers" => r.v2_sparse_refine_layers, d.v2_sparse_refine_layers;
        opt "v2_sparse_refine_iter" => r.v2_sparse_refine_iter, d.v2_sparse_refine_iter;
        eq "grad_checkpoint" => r.grad_checkpoint, d.grad_checkpoint;
        eq "sparse_aux_gain" => r.sparse_aux_gain, d.sparse_aux_gain;
        eq "sparse_cdn_gain" => r.sparse_cdn_gain, d.sparse_cdn_gain;
        eq "sparse_cdn_groups" => r.sparse_cdn_groups, d.sparse_cdn_groups;
        eq "lora_rank" => r.lora_rank, d.lora_rank;
    );
    if r.lora_rank > 0 {
        pin!(
            eq "lora_alpha" => r.lora_alpha, d.lora_alpha; eq "lora_train_bn" => r.lora_train_bn, d.lora_train_bn;
            eq "lora_save_adapter" => r.lora_save_adapter, d.lora_save_adapter;
        );
        if r.lora_target != d.lora_target
            && let Ok(target) = serde_json::to_string(&r.lora_target)
        {
            set("lora_target", target);
        }
    }
    cmd.cli = shell_join(&cmd.argv);
    cmd
}

/// Auto-batch sizing recorded in a run's `config.json` / checkpoint (`auto_batch`, `auto_batch_target`).
pub fn recorded_auto_batch(run_dir: &std::path::Path) -> Option<crate::store::AutoBatchOptions> {
    let train = recorded_train(run_dir)?;
    train.get("auto_batch").and_then(serde_json::Value::as_bool).unwrap_or(false).then(|| {
        crate::store::AutoBatchOptions {
            enabled: true,
            target_utilization: train.get("auto_batch_target").and_then(serde_json::Value::as_f64),
        }
    })
}

/// `cmd` with auto-batch flags (`--batch auto` or `--set auto_batch=true`, plus `--auto-batch-target`).
pub fn with_auto_batch(
    mut cmd: CliCommand,
    config: &TrainConfig,
    auto_batch: Option<crate::store::AutoBatchOptions>,
) -> CliCommand {
    let Some(opts) = auto_batch.filter(|o| o.enabled) else { return cmd };
    if config.batch == default_api_config().batch {
        if let Some(pos) = cmd.argv.iter().position(|a| a == "--batch") {
            if pos + 1 < cmd.argv.len() {
                cmd.argv[pos + 1] = "auto".into();
            }
        } else {
            cmd.argv.extend(["--batch".to_string(), "auto".to_string()]);
        }
    } else {
        cmd.argv.extend(["--set".to_string(), "auto_batch=true".to_string()]);
    }
    if let Some(t) = opts.target_utilization
        && (t - folo_vision::train::DEFAULT_AUTO_BATCH_UTILIZATION).abs() > 1e-12
    {
        cmd.argv.extend(["--auto-batch-target".to_string(), t.to_string()]);
    }
    cmd.cli = shell_join(&cmd.argv);
    cmd
}

fn quote(a: &str) -> String {
    if !a.is_empty() && a.chars().all(|c| c.is_ascii_alphanumeric() || "-_./:=".contains(c)) {
        return a.to_string();
    }
    let mut q = String::with_capacity(a.len() + 2);
    q.push('\'');
    for c in a.chars() {
        q.push(c);
        if matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            q.push(c);
        }
    }
    q.push('\'');
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_test_support::TestDir;
    use serde_json::json;

    fn cfg() -> TrainConfig {
        serde_json::from_value(json!({ "dataset_id": "ds_1" })).unwrap()
    }
    fn write_cfg(dir: &std::path::Path, train: serde_json::Value) {
        std::fs::write(dir.join("config.json"), json!({ "train": train }).to_string()).unwrap();
    }

    #[test]
    fn swarm_command_inherits_compact_head_from_registered_weights() {
        let dir = TestDir::new("cli-compact-swarm");
        let mut c: TrainConfig = serde_json::from_value(json!({
            "dataset_id":"ds_1", "weights":"m_1",
            "compute":{"connection_id":"cc_1", "offer_id":"L4", "swarm_size":2}
        }))
        .unwrap();
        let arch = Some("folo-n");
        let mut recorded = folo_vision::TrainConfig::from_api_with_arch(&c, arch).unwrap();
        recorded.compact_box = Some(true);
        recorded.cls_channels = Some(80);
        write_cfg(&dir, serde_json::to_value(recorded).unwrap());
        let recipe = |c: &TrainConfig| {
            let base = train_command(c, "/data", DatasetFormat::Auto, None);
            with_recorded_v2_recipe(base, c, arch, &dir)
        };
        let cmd = with_swarm_options(recipe(&c), &c, arch, None).unwrap();
        assert!(cmd.cli.contains("--weights m_1"));
        assert!(!cmd.cli.contains("--set"));
        c.weights = None;
        let without_weights = recipe(&c).cli;
        assert!(without_weights.contains("compact_box=true"));
        assert!(without_weights.contains("cls_channels=80"));
    }

    #[test]
    fn swarm_cli_refuses_settings_that_only_the_api_can_repeat() {
        let c: TrainConfig = serde_json::from_value(serde_json::json!({
            "dataset_id":"ds_1", "compute":{"connection_id":"cc_1", "offer_id":"L4", "swarm_size":2}
        }))
        .unwrap();
        let cli = |c: &TrainConfig, arch| {
            let cmd = train_command(c, "/data", DatasetFormat::Auto, None);
            with_swarm_options(cmd, c, arch, None)
        };
        assert!(cli(&c, None).is_ok());
        assert!(cli(&c, Some("folo2-n")).unwrap_err().body.message.contains("v2"));
        let with_override = TrainConfig { patience: Some(5), ..c };
        assert!(cli(&with_override, None).unwrap_err().body.message.contains("--patience"));
    }

    #[test]
    fn defaults_quoting_and_unknown_optimizer() {
        let mut c = cfg();
        assert_eq!(
            train_command(&c, "D:/data/fasteners", DatasetFormat::Auto, None).cli,
            "folo train --data D:/data/fasteners"
        );
        (c.name, c.amp, c.augment.hsv) = ("fasteners n".into(), true, [0.0, 0.5, 0.25]);
        let cmd = train_command(&c, "C:/Users/a b/data", DatasetFormat::Coco, Some("folo-n"));
        assert_eq!(
            cmd.cli,
            "folo train --data 'C:/Users/a b/data' --format coco --weights folo-n --name 'fasteners n' --head o2m --hsv '0,0.5,0.25' --amp"
        );
        assert_eq!(cmd.argv[3], "C:/Users/a b/data");
        c.name = "--amp".into();
        assert!(train_command(&c, "d", DatasetFormat::Auto, None).argv.contains(&"--name=--amp".to_string()));

        let mut sched = cfg();
        (sched.cos_lr, sched.lrf, sched.warmup_epochs, sched.patience) =
            (Some(false), Some(0.01), Some(3.0), Some(100));
        assert_eq!(train_command(&sched, "D:/d", DatasetFormat::Auto, None).cli, "folo train --data D:/d");
        (sched.cos_lr, sched.lrf, sched.warmup_epochs, sched.patience) =
            (Some(true), Some(0.05), Some(1.5), Some(25));
        assert_eq!(
            train_command(&sched, "D:/d", DatasetFormat::Auto, None).cli,
            "folo train --data D:/d --lrf 0.05 --warmup-epochs 1.5 --patience 25 --cos-lr"
        );

        for o in [Optimizer::Auto, Optimizer::Sgd, Optimizer::Adamw, Optimizer::Musgd] {
            c.optimizer = o;
            assert!(check_optimizer(&c).is_ok());
        }
        c.optimizer = serde_json::from_value(json!("lion")).unwrap();
        let e = check_optimizer(&c).unwrap_err().body;
        assert!(e.code == "invalid_config" && e.message.contains("optimizer is unknown"));

        for (raw, want) in [
            ("D:/a-b_c.folo", "D:/a-b_c.folo"),
            ("a b", "'a b'"),
            ("0,0.5", "'0,0.5'"),
            ("O'Brien $HOME", "'O''Brien $HOME'"),
            ("it\u{2019}s", "'it\u{2019}\u{2019}s'"),
            ("", "''"),
        ] {
            assert_eq!(quote(raw), want);
        }
    }

    #[test]
    fn recorded_distillation_annealing_requires_an_active_teacher_or_bank() {
        let dir = TestDir::new("cli-distill-anneal");
        for (distill, expected) in [
            (
                json!({"teacher":"folo-s", "anneal":"cosine", "close_scale":0.25}),
                Some("distill.anneal=cosine"),
            ),
            (json!({"vfm_dir":"features", "vfm_gain":1.0, "anneal":"linear"}), Some("distill.anneal=linear")),
            (json!({"teacher":"folo-s", "anneal":"none"}), None),
            (json!({"anneal":"cosine"}), None),
        ] {
            write_cfg(&dir, json!({"distill":distill}));
            let base = train_command(&cfg(), "data", DatasetFormat::Auto, None);
            let cmd = with_distill(base, recorded_distill(&dir));
            let settings =
                cmd.argv.windows(2).filter(|w| w[0] == "--set" && w[1].starts_with("distill.anneal="));
            assert!(settings.map(|w| w[1].as_str()).eq(expected), "{}", cmd.cli);
        }
    }

    #[test]
    fn recorded_pins_and_checkpoint_fallback() {
        let dir = TestDir::new("cli-recorded");
        let mut c = cfg();
        let base = |c: &TrainConfig| train_command(c, "D:/coco", DatasetFormat::Coco, None);
        let tune = || train_command(&c, "D:/bccd", DatasetFormat::Yolo, Some("folo-n"));
        let tv = folo_vision::TrainConfig::default();

        // Missing config.json -> None; legacy config.json -> legacy defaults.
        assert_eq!(
            (recorded_auto_rule(&dir), recorded_warmup_floor(&dir), recorded_ema_run_fraction(&dir)),
            (None, None, None)
        );
        assert_eq!(with_distill(base(&c), recorded_distill(&dir)).cli, base(&c).cli);
        write_cfg(&dir, json!({ "epochs": 300, "transfer": true }));
        assert_eq!(
            (
                recorded_auto_rule(&dir),
                recorded_warmup_floor(&dir),
                recorded_ema_run_fraction(&dir),
                recorded_distill(&dir)
            ),
            (Some(1), Some(100), Some(0.0), None)
        );
        write_cfg(
            &dir,
            json!({ "auto_rule": 2, "ema_run_fraction": 0.1, "distill": { "teacher": "folo-s", "cls_gain": 0.5, "dfl_gain": 1.5, "temperature": 2.0 } }),
        );
        assert_eq!((recorded_auto_rule(&dir), recorded_ema_run_fraction(&dir)), (Some(2), Some(0.1)));
        assert_eq!(
            with_distill(base(&c), recorded_distill(&dir)).cli,
            "folo train --data D:/coco --format coco --teacher folo-s --set distill.temperature=2"
        );
        let mut weighted_d = folo_vision::DistillConfig::new("t1.folo,t2.folo");
        weighted_d.teacher_weights = Some(vec![0.6, 0.4]);
        assert_eq!(
            with_distill(base(&c), Some(weighted_d)).cli,
            "folo train --data D:/coco --format coco --teacher 't1.folo,t2.folo' --set 'distill.teacher_weights=[0.6,0.4]'"
        );
        let pyramid = folo_vision::DistillConfig {
            vfm_p3_gain: 0.25,
            vfm_rel_gain: 0.75,
            ..folo_vision::DistillConfig::new_vfm("D:/vfm", 0.0)
        };
        assert_eq!(
            with_distill(base(&c), Some(pyramid)).cli,
            "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_gain=0 --set distill.vfm_p3_gain=0.25 --set distill.vfm_rel_gain=0.75"
        );
        assert_eq!(
            with_distill(base(&c), Some(folo_vision::DistillConfig::new_vfm("D:/vfm", 0.5))).cli,
            "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_gain=0.5"
        );
        assert_eq!(
            with_distill(base(&c), Some(folo_vision::DistillConfig::new_vfm_dual("D:/vfm", 1.0, 0.5))).cli,
            "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_p4_gain=0.5"
        );
        assert_eq!(
            with_distill(base(&c), Some(folo_vision::DistillConfig::new_vfm_dual("D:/vfm", 0.0, 0.5))).cli,
            "folo train --data D:/coco --format coco --vfm-dir D:/vfm --set distill.vfm_gain=0 --set distill.vfm_p4_gain=0.5"
        );

        // Auto rule, warmup floor, EMA window, and auto-batch pinning.
        assert_eq!(
            with_auto_rule(base(&c), &c, Some(1)).cli,
            "folo train --data D:/coco --format coco --set auto_rule=1"
        );
        assert_eq!(with_auto_rule(base(&c), &c, Some(tv.auto_rule)).cli, base(&c).cli);
        assert_eq!(with_auto_rule(base(&c), &c, None).cli, base(&c).cli);
        assert!(
            with_warmup_floor(base(&c), Some(100))
                .argv
                .ends_with(&["--set".into(), "warmup_floor=100".into()])
        );
        assert_eq!(with_warmup_floor(base(&c), Some(tv.warmup_floor)).cli, base(&c).cli);
        assert!(
            with_ema_run_fraction(tune(), Some(0.0))
                .argv
                .ends_with(&["--set".into(), "ema_run_fraction=0".into()])
        );
        assert_eq!(with_ema_run_fraction(tune(), Some(tv.ema_run_fraction)).cli, tune().cli);
        assert_eq!(with_ema_run_fraction(base(&c), Some(0.0)).cli, base(&c).cli);

        let opts = crate::store::AutoBatchOptions { enabled: true, target_utilization: Some(0.75) };
        assert_eq!(
            with_auto_batch(base(&c), &c, Some(opts)).cli,
            "folo train --data D:/coco --format coco --batch auto --auto-batch-target 0.75"
        );
        let mut custom = cfg();
        custom.batch = 24;
        assert_eq!(
            with_auto_batch(base(&custom), &custom, Some(opts)).cli,
            "folo train --data D:/coco --format coco --batch 24 --set auto_batch=true --auto-batch-target 0.75"
        );

        c.optimizer = Optimizer::Sgd;
        assert_eq!(with_auto_rule(base(&c), &c, Some(1)).cli, base(&c).cli);

        // Checkpoint header fallback when config.json is absent.
        let ckpt_dir = TestDir::new("cli-recipe-checkpoint");
        std::fs::create_dir_all(ckpt_dir.join("weights")).unwrap();
        let ckpt = |file: &str, train: serde_json::Value| {
            let meta = std::collections::BTreeMap::from([("folo.train".to_string(), train.to_string())]);
            let t = folo_core::Tensor::from_vec(vec![0f32], [1]).unwrap();
            folo_nn::io::safetensors::write_file(
                &ckpt_dir.join("weights").join(file),
                Some(&meta),
                &[("w".into(), t)],
            )
            .unwrap();
        };
        ckpt("best.folo", json!({ "auto_rule": 2 }));
        assert_eq!((recorded_auto_rule(&ckpt_dir), recorded_warmup_floor(&ckpt_dir)), (Some(2), Some(100)));
        ckpt(
            "last.folo",
            json!({ "auto_rule": 4, "warmup_floor": 0, "distill": {"teacher":"folo-s", "anneal":"cosine"} }),
        );
        assert!(
            with_distill(base(&c), recorded_distill(&ckpt_dir)).cli.ends_with("--set distill.anneal=cosine")
        );
        assert_eq!((recorded_auto_rule(&ckpt_dir), recorded_warmup_floor(&ckpt_dir)), (Some(4), Some(0)));
        let mut recipe = folo_vision::TrainConfig::from_api_with_arch(&c, None).unwrap();
        recipe.augment.scale_min = Some(0.2);
        recipe.augment.scale_max = Some(2.0);
        recipe.augment.decay_epochs = 6;
        let recorded = serde_json::to_value(recipe).unwrap();
        ckpt("last.folo", recorded.clone());
        write_cfg(&dir, recorded);
        for source in [&dir, &ckpt_dir] {
            let cmd = with_recorded_v2_recipe(base(&c), &c, None, source);
            assert_eq!(
                cmd.cli,
                format!(
                    "{} --set augment.scale_min=0.2 --set augment.scale_max=2 --set augment.decay_epochs=6",
                    base(&c).cli
                )
            );
        }
        write_cfg(&ckpt_dir, json!({ "auto_rule": 3, "warmup_floor": 50 }));
        assert_eq!((recorded_auto_rule(&ckpt_dir), recorded_warmup_floor(&ckpt_dir)), (Some(3), Some(50)));
    }

    #[test]
    fn folo2_recorded_recipe_pins_only_legacy_differences() {
        let dir = TestDir::new("cli-folo2-recipe");
        let c = cfg();
        let base = || with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-n"));

        write_cfg(&dir, serde_json::to_value(folo_vision::TrainConfig::for_arch("folo2-n")).unwrap());
        assert_eq!(with_recorded_v2_recipe(base(), &c, Some("folo2-n"), &dir).cli, base().cli);

        let legacy =
            folo_vision::TrainConfig { arch: "folo2-n".into(), ..folo_vision::TrainConfig::default() };
        write_cfg(&dir, serde_json::to_value(legacy).unwrap());
        let cmd = with_recorded_v2_recipe(base(), &c, Some("folo2-n"), &dir);
        for needle in [
            "musgd.geo=legacy",
            "loss.tal.eps_free=false",
            "loss.box_loss=ciou",
            "loss.box_gain=7.5",
            "loss.dfl_ot_weight=0",
            "decoupled_wd=false",
            "cautious_wd=false",
            "weight_decay=0.0005",
        ] {
            assert!(cmd.cli.contains(needle), "missing {needle} in: {}", cmd.cli);
        }

        let v1_base = train_command(&c, "D:/coco", DatasetFormat::Coco, None);
        let v1_legacy = with_recorded_v2_recipe(v1_base.clone(), &c, Some("folo-n"), &dir);
        assert!(
            v1_legacy.cli.contains("loss.box_loss=ciou") && v1_legacy.cli.contains("loss.dfl_ot_weight=0")
        );
        write_cfg(&dir, serde_json::to_value(folo_vision::TrainConfig::for_arch("folo-n")).unwrap());
        assert_eq!(with_recorded_v2_recipe(v1_base.clone(), &c, Some("folo-n"), &dir).cli, v1_base.cli);

        // The other LoRA keys mean nothing without a rank.
        for (rank, pins) in [
            (0, &[][..]),
            (
                4,
                &[
                    "lora_rank=4",
                    "lora_alpha=8",
                    "lora_train_bn=true",
                    "lora_save_adapter=false",
                    r#"lora_target="all_conv1x1""#,
                ],
            ),
        ] {
            let run = folo_vision::TrainConfig {
                lora_rank: rank,
                lora_alpha: 8.0,
                lora_train_bn: true,
                lora_save_adapter: false,
                lora_target: serde_json::from_value(json!("all_conv1x1")).unwrap(),
                ..folo_vision::TrainConfig::for_arch("folo-n")
            };
            write_cfg(&dir, serde_json::to_value(run).unwrap());
            let cmd = with_recorded_v2_recipe(v1_base.clone(), &c, Some("folo-n"), &dir);
            let added = &cmd.argv[v1_base.argv.len()..];
            assert_eq!(added, pins.iter().flat_map(|p| ["--set", *p]).collect::<Vec<_>>());
        }

        let r5_v2 = with_auto_rule(base(), &c, Some(5));
        assert!(r5_v2.cli.ends_with("--set auto_rule=5"), "{}", r5_v2.cli);
        let r5_v2_t = with_transfer(r5_v2, &c, Some(5), Some(true), None);
        assert_eq!(r5_v2_t.argv.iter().filter(|a| a.starts_with("auto_rule=")).count(), 1);
        assert!(r5_v2_t.cli.ends_with("--set auto_rule=4"), "{}", r5_v2_t.cli);
        assert_eq!(with_auto_rule(v1_base.clone(), &c, Some(5)).cli, v1_base.cli);
        assert_eq!(with_auto_rule(base(), &c, Some(6)).cli, base().cli);
        let mut vit_base = base();
        push_set(&mut vit_base, "v2_vit_backbone", "dinov2_s_reg4");
        let vit_base = refresh_cli(vit_base);
        let mut cnx_base = base();
        push_set(&mut cnx_base, "v2_convnext_backbone", "convnext_s");
        assert!(with_auto_rule(cnx_base, &c, Some(6)).cli.ends_with("--set auto_rule=6"));
        assert!(with_auto_rule(vit_base.clone(), &c, Some(6)).cli.ends_with("--set auto_rule=6"));
        // Transfer from `--weights` never elides rule 5/6 (weights can carry a ViT backbone).
        let xfer_cmd = train_command(&c, "D:/coco", DatasetFormat::Coco, Some("vit.folo"));
        assert!(with_auto_rule(xfer_cmd.clone(), &c, Some(5)).cli.ends_with("--set auto_rule=5"));
        assert!(with_auto_rule(xfer_cmd, &c, Some(6)).cli.ends_with("--set auto_rule=6"));
        // Rule-7 ViT transfer without `--weights` skips rewriting to `auto_rule=4` (would undo AdamW).
        let r7_vit_t = with_transfer(vit_base.clone(), &c, Some(7), Some(true), None);
        assert!(!r7_vit_t.cli.contains("auto_rule=4"), "{}", r7_vit_t.cli);
        let r6_vit_t = with_transfer(with_auto_rule(vit_base, &c, Some(6)), &c, Some(6), Some(true), None);
        assert!(r6_vit_t.cli.ends_with("--set auto_rule=4"), "{}", r6_vit_t.cli);

        // Frontier & Vit recipes emit every non-default recipe pin (including explicit ViT overrides).
        for (recipe, extra) in [
            (folo_vision::TrainRecipe::Frontier, &[][..]),
            (
                folo_vision::TrainRecipe::Vit,
                &[
                    "v2_vit_backbone=dinov2_s_reg4",
                    "v2_sta_rich=true",
                    "grad_checkpoint=true",
                    "weight_decay=0.05",
                    "backbone_lr_scale=0.5",
                    "backbone_layer_decay=0.85",
                ][..],
            ),
            (
                folo_vision::TrainRecipe::ConvNeXt,
                &["v2_convnext_backbone=convnext_s", "grad_checkpoint=true", "weight_decay=0.05"][..],
            ),
        ] {
            let rec = folo_vision::TrainConfig::for_recipe("folo2-l", recipe).unwrap();
            write_cfg(&dir, serde_json::to_value(&rec).unwrap());
            let l_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-l"));
            let rcmd = with_recorded_v2_recipe(l_base, &c, Some("folo2-l"), &dir);
            for needle in [
                "loss.mal_gamma=1.5",
                "loss.golsd_weight=0.5",
                "loss.tal.stal_min_px=16",
                "multi_scale_interval=16",
                "keep_last_epochs=5",
                "ema_mode=power",
                "lr_schedule=cosine",
                "cos_lr=true",
            ]
            .into_iter()
            .chain(extra.iter().copied())
            {
                assert!(rcmd.cli.contains(needle), "missing {needle} in: {}", rcmd.cli);
            }
        }
        // Explicit ViT override matching CNN/flat defaults (`weight_decay=0.004`, `(1.0, 1.0)`) is pinned too.
        let mut vit_flat =
            folo_vision::TrainConfig::for_recipe("folo2-l", folo_vision::TrainRecipe::Vit).unwrap();
        (vit_flat.weight_decay, vit_flat.backbone_lr_scale, vit_flat.backbone_layer_decay) =
            (0.004, 1.0, 1.0);
        write_cfg(&dir, serde_json::to_value(&vit_flat).unwrap());
        let l_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-l"));
        let flat_cmd = with_recorded_v2_recipe(l_base, &c, Some("folo2-l"), &dir);
        for needle in ["weight_decay=0.004", "backbone_lr_scale=1", "backbone_layer_decay=1"] {
            assert!(flat_cmd.cli.contains(needle), "missing {needle} in: {}", flat_cmd.cli);
        }

        let mut frontier = folo_vision::TrainConfig::for_arch("folo2-s");
        frontier.v2_plus = Some(true);
        frontier.v2_fdr_loops = Some(1);
        frontier.v2_mhc_neck = Some(true);
        frontier.v2_wide_p5 = Some(true);
        frontier.v2_spatial_pe = Some(true);
        frontier.v2_area_attn = Some(true);
        frontier.v2_aifi_layers = Some(2);
        frontier.v2_fdr_cls_ctx = Some(true);
        frontier.v2_fdr_edge_sample = Some(true);
        frontier.grad_checkpoint = true;
        frontier.v2_sparse_refine_k = Some(300);
        frontier.v2_sparse_refine_layers = Some(2);
        frontier.v2_sparse_refine_iter = Some(true);
        frontier.sparse_aux_gain = 0.5;
        frontier.sparse_cdn_gain = 0.75;
        frontier.sparse_cdn_groups = 3;
        write_cfg(&dir, serde_json::to_value(frontier).unwrap());
        let s_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-s"));
        let fcmd = with_recorded_v2_recipe(s_base, &c, Some("folo2-s"), &dir);
        for needle in [
            "v2_plus=true",
            "v2_fdr_loops=1",
            "v2_mhc_neck=true",
            "v2_wide_p5=true",
            "v2_spatial_pe=true",
            "v2_area_attn=true",
            "v2_aifi_layers=2",
            "v2_fdr_cls_ctx=true",
            "v2_fdr_edge_sample=true",
            "grad_checkpoint=true",
            "v2_sparse_refine_k=300",
            "v2_sparse_refine_layers=2",
            "v2_sparse_refine_iter=true",
            "sparse_aux_gain=0.5",
            "sparse_cdn_gain=0.75",
            "sparse_cdn_groups=3",
        ] {
            assert!(fcmd.cli.contains(needle), "missing {needle} in: {}", fcmd.cli);
        }

        // Exact comparison against 0.0: tiny non-zero gains like 1e-7 must not be dropped.
        let mut tiny_sparse = folo_vision::TrainConfig::for_arch("folo2-s");
        tiny_sparse.v2_sparse_refine_k = Some(32);
        tiny_sparse.v2_sparse_refine_layers = Some(2);
        tiny_sparse.sparse_aux_gain = 1e-7;
        tiny_sparse.sparse_cdn_gain = 1e-7;
        write_cfg(&dir, serde_json::to_value(tiny_sparse).unwrap());
        let t_base = with_arch(train_command(&c, "D:/coco", DatasetFormat::Coco, None), Some("folo2-s"));
        let tcmd = with_recorded_v2_recipe(t_base, &c, Some("folo2-s"), &dir);
        assert!(
            tcmd.cli.contains("sparse_aux_gain=0.0000001") && tcmd.cli.contains("sparse_cdn_gain=0.0000001"),
            "tiny sparse gains dropped: {}",
            tcmd.cli
        );
    }
}
