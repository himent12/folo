//! The `folo train` command of a [`TrainConfig`] (`RunEstimate.cli`, `GET /api/runs/{id}/cli`): the flags the CLI
//! maps back to the same training settings, so a run set up in Studio or over the API can be repeated from a
//! terminal on the server's machine. `crates/folo-cli`'s tests parse it with the real `folo` arguments and compare the
//! resulting config with the server's.

use folo_api::{CliCommand, DatasetFormat, Head, Optimizer, TrainConfig};
use folo_vision::train::{OptimizerChoice, SOURCES_KEY, SourceFiles};
use serde_json::Value;

mod sources;

pub(crate) use sources::{Digests, Start, files_warning};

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
    fn targets_v2_model(cmd: &CliCommand) -> bool => cmd.argv.windows(2).any(|w| w[0] == "--model" && w[1].starts_with("folo2-")) || cmd.argv.iter().any(|a| a.starts_with("--model=folo2-"));
    // The backbones that `auto` rule 7 trains with AdamW + LLRD.
    fn targets_pretrained_backbone(cmd: &CliCommand) -> bool => cmd.argv.windows(2).any(|w| w[0] == "--set" && ["v2_vit_backbone=", "v2_convnext_backbone="].iter().any(|k| w[1].starts_with(k)));
    fn starts_from_weights(cmd: &CliCommand) -> bool => cmd.argv.iter().any(|a| a == "--weights" || a.starts_with("--weights="));
    fn push_set(cmd: &mut CliCommand, k: &str, v: impl std::fmt::Display) => cmd.argv.extend(["--set".to_string(), format!("{k}={v}")]);
    fn push_flag(cmd: &mut CliCommand, flag: &str, v: impl Into<String>) => cmd.argv.extend([flag.to_string(), v.into()]);
    fn refresh_cli(cmd: CliCommand) -> CliCommand => CliCommand { cli: shell_join(&cmd.argv), ..cmd };
    /// `argv` as one command line, quoted for PowerShell (as Studio shows commands).
    pub fn shell_join(argv: &[String]) -> String => argv.iter().map(|a| quote(a)).collect::<Vec<_>>().join(" ");
    fn recorded_train(run_dir: &std::path::Path) -> Option<Value> => Some(recorded(run_dir)?.0);
}

/// Refuses (`invalid_config`) the command of a config whose optimizer this build does not know
/// ([`Optimizer::Unknown`]: a run made by a newer FOLO).
pub fn check_optimizer(config: &TrainConfig) -> crate::error::Result<()> {
    crate::util::ensure(config.optimizer != Optimizer::Unknown, || {
        crate::error::Error::invalid_config("this run's optimizer is unknown to this server (made by a newer FOLO): no folo train command here repeats it")
            .hint("use the CLI of the FOLO version that made the run, or start a new run with --optimizer auto, sgd, adamw or musgd")
    })
}

/// Refuses (`invalid_config`) the command of a LoRA run without `--weights`: LoRA adapts a pretrained model, and the
/// server does not know which one a continued checkpoint started from.
fn check_lora(cmd: &CliCommand) -> crate::error::Result<()> {
    crate::util::ensure(
        !cmd.argv.windows(2).any(|w| w[0] == "--set" && w[1].starts_with("lora_rank="))
            || starts_from_weights(cmd),
        || {
            crate::error::Error::invalid_config("this run continued a LoRA checkpoint, and this server does not know its pretrained weights: no folo train command here repeats it")
            .hint("run folo train with --weights <the original weights> and the run's lora_* settings, or continue the checkpoint again")
        },
    )
}

/// `cmd` with `--set warmup_floor=N` when the run trained with another floor than a new run takes.
pub fn with_warmup_floor(cmd: CliCommand, floor: Option<u64>) -> CliCommand {
    let mut cmd = cmd;
    if let Some(f) = floor
        && f != folo_vision::TrainConfig::default().warmup_floor
    {
        push_set(&mut cmd, "warmup_floor", f);
        return refresh_cli(cmd);
    }
    cmd
}

/// `cmd` with `--set ema_run_fraction=F` when the command starts from weights (`--weights`) and differs from default.
pub fn with_ema_run_fraction(cmd: CliCommand, fraction: Option<f64>) -> CliCommand {
    let mut cmd = cmd;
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
    let (train, d) = (recorded_train(run_dir)?, folo_nn::optim::MuSgdWeights::default());
    let w = |k: &str, def: f64| {
        train.get("musgd").and_then(|m| m.get(k)).and_then(serde_json::Value::as_f64).unwrap_or(def)
    };
    Some(folo_nn::optim::MuSgdWeights { muon: w("muon", d.muon), sgd: w("sgd", d.sgd) })
}

/// The recorded `classes` as the value of `--classes`. `None` when only the JSON list of `--set` can hold them, such as
/// a name with a comma. A list that starts with `-` has to be attached with `=`.
fn class_list(classes: &Value) -> Option<String> {
    let names = classes.as_array()?.iter().map(Value::as_str).collect::<Option<Vec<_>>>()?;
    let list = names.join(",");
    (list.split(',').count() == names.len()).then_some(list)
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

/// The command that repeats the run in `run_dir`, which was started with `config`: [`train_command`] with the settings
/// that the run recorded. `arch` and `auto_batch` are the run's own.
pub fn run_command(
    config: &TrainConfig,
    run_dir: &std::path::Path,
    data: &str,
    format: DatasetFormat,
    weights: Option<&str>,
    arch: Option<&str>,
    auto_batch: Option<crate::store::AutoBatchOptions>,
) -> crate::error::Result<CliCommand> {
    let config = &with_recorded_flags(config, run_dir);
    check_optimizer(config)?;
    let rule = recorded_auto_rule(run_dir);
    let cmd = with_arch(train_command(config, data, format, weights), arch);
    let cmd = with_recorded_v2_recipe(cmd, config, arch, run_dir);
    check_lora(&cmd)?;
    let cmd = with_auto_rule(cmd, config, rule);
    let (transfer, musgd) = (recorded_transfer(run_dir), recorded_musgd_weights(run_dir));
    let cmd = with_transfer(cmd, config, rule, transfer, musgd);
    let cmd = with_warmup_floor(cmd, recorded_warmup_floor(run_dir));
    let cmd = with_ema_run_fraction(cmd, recorded_ema_run_fraction(run_dir));
    let cmd = with_distill(cmd, recorded_distill(run_dir));
    Ok(with_auto_batch(cmd, config, auto_batch))
}

/// `config` with the recorded value of each setting that [`train_command`] gives as a flag. A run that continued a
/// checkpoint trained with the checkpoint's settings, whatever its own `config` says. `device` stays, and so does the
/// batch that auto-batch started from.
fn with_recorded_flags(config: &TrainConfig, run_dir: &std::path::Path) -> TrainConfig {
    let Some(run) = recorded_train(run_dir) else { return config.clone() };
    let mut flags = serde_json::to_value(config).expect("configs serialize");
    for key in [
        "epochs",
        "batch",
        "imgsz",
        "optimizer",
        "lr0",
        "seed",
        "amp",
        "head",
        "cos_lr",
        "patience",
        "lrf",
        "warmup_epochs",
    ] {
        if let Some(v) = run.get(key)
            && !(key == "batch" && run.get("auto_batch") == Some(&Value::Bool(true)))
        {
            flags[key] = v.clone();
        }
    }
    let augment = flags["augment"].as_object_mut().expect("`augment` is an object");
    for (key, v) in augment.iter_mut() {
        if let Some(recorded) = run.get("augment").and_then(|a| a.get(key)) {
            *v = recorded.clone();
        }
    }
    let mut flags: TrainConfig = serde_json::from_value(flags).unwrap_or_else(|_| config.clone());
    let arch = run.get("arch").and_then(Value::as_str);
    if let Ok(Some(arch)) = crate::store::check_arch_override(arch) {
        flags.arch = arch;
    }
    flags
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
    CliCommand { cli: shell_join(&argv), argv, warning: None }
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
            "--lrf"
                | "--warmup-epochs"
                | "--patience"
                | "--cos-lr"
                | "--teacher"
                | "--vfm-dir"
                | "--classes"
                | "--set"
        ) || a.starts_with("--classes=")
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

/// The settings a run trained with, and the weights files it loaded if it recorded them.
fn recorded(run_dir: &std::path::Path) -> Option<(Value, Option<SourceFiles>)> {
    let sources = |v: &Value| serde_json::from_value(v.get(SOURCES_KEY)?.clone()).ok();
    if let Ok(bytes) = std::fs::read(run_dir.join("config.json")) {
        let mut v: Value = serde_json::from_slice(&bytes).ok()?;
        let files = sources(&v);
        return Some((v.get_mut("train")?.take(), files));
    }
    ["last.folo", "best.folo"].iter().find_map(|f| {
        let header =
            folo_nn::io::safetensors::Container::read_header(&run_dir.join("weights").join(f)).ok()?;
        let train: Value = serde_json::from_str(header.metadata?.get("folo.train")?).ok()?;
        let files = sources(&train);
        Some((train, files))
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

/// Recorded settings that [`with_recorded_v2_recipe`] does not pin.
const NOT_PINNED: [&str; 24] = [
    // The flags of `train_command` that `with_recorded_flags` sets, and the ones of this run.
    "name",
    "dataset",
    "data_format",
    "arch",
    "epochs",
    "batch",
    "imgsz",
    "device",
    "optimizer",
    "lr0",
    "amp",
    "head",
    "seed",
    // The other `with_*` functions.
    "auto_rule",
    "transfer",
    "warmup_floor",
    "ema_run_fraction",
    "distill",
    "auto_batch",
    "auto_batch_target",
    // The machine's, and where its records go (a webhook's address can hold a secret).
    "workers",
    "trackers",
    // Notes on how another setting was chosen.
    "weight_decay_explicit",
    "backbone_lr_explicit",
];

/// Appends each setting of `run` that differs in `new`, nested ones with dotted keys. A key that `run` leaves out is at
/// its default there, and so it is in `new`: the API cannot set any of those.
fn changed_settings(parent: &str, run: &Value, new: &Value, changed: &mut Vec<(String, Value)>) {
    for (k, v) in run.as_object().into_iter().flatten() {
        let key = format!("{parent}{k}");
        match new.get(k) {
            _ if NOT_PINNED.contains(&key.as_str()) => {}
            Some(n) if n == v => {}
            Some(n) if n.is_object() && v.is_object() => changed_settings(&format!("{key}."), v, n, changed),
            _ => changed.push((key, v.clone())),
        }
    }
}

/// `cmd` with `--set` for each setting recorded in `run_dir` that a new run with `(config, arch)` would not take
/// (`docs/MODEL.md` §11.5). It compares the whole configs, so it also covers settings added later.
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
    // Through text, so that an `f32` keeps its shortest decimal form.
    let json = |c: &folo_vision::TrainConfig| {
        serde_json::to_string(c).and_then(|s| serde_json::from_str::<Value>(&s)).expect("configs serialize")
    };
    let mut pins = Vec::new();
    changed_settings("", &json(&r), &json(&d), &mut pins);

    let from_weights = starts_from_weights(&cmd);
    // Rule 7 replaces an untouched default, also the old one. A pin would turn it into a choice.
    let same_vit_decay = r.uses_auto_vit() && !r.weight_decay_explicit && {
        let new = folo_vision::TrainConfig { weight_decay: d.weight_decay, ..r.clone() };
        new.resolved_train(1, 1).weight_decay == r.resolved_train(1, 1).weight_decay
    };
    // The swarm API can only obtain compact_box or cls_channels from the registered weights.
    // Reusing those weights reproduces the choice without an unsupported --set.
    let swarm_weights = config.weights.is_some() && config.compute.as_ref().is_some_and(|c| c.swarm_size > 1);
    // From rule 5 on, `auto` ignores these from scratch, and `with_transfer` pins them for a transfer without weights.
    let own_musgd = r.optimizer != OptimizerChoice::Auto || r.auto_rule < 5 || from_weights;
    pins.retain(|(key, _)| match key.as_str() {
        "compact_box" => !(r.compact_box == Some(true) && swarm_weights),
        "cls_channels" => !swarm_weights,
        // A run takes it from its weights, as the API cannot set it. Without weights, 0 is the default.
        "dfl_margin" => !from_weights && r.dfl_margin != Some(0),
        "weight_decay" => !same_vit_decay,
        "musgd.muon" | "musgd.sgd" => own_musgd,
        // Auto-batch sized it for that machine.
        "val_batch" => !r.auto_batch,
        // These act on the weights that a run starts from.
        k if k.starts_with("transfer_") => from_weights,
        k => r.lora_rank > 0 || !k.starts_with("lora_"),
    });
    // Rule 7 replaces the defaults of these for a ViT or ConvNeXt backbone, so a chosen default needs a pin too.
    if r.uses_auto_vit() {
        for (key, v, chosen) in [
            ("weight_decay", r.weight_decay, r.weight_decay_explicit && r.wd_eff.is_none()),
            ("backbone_lr_scale", r.backbone_lr_scale, r.backbone_lr_explicit),
            ("backbone_layer_decay", r.backbone_layer_decay, r.backbone_lr_explicit),
        ] {
            if chosen && pins.iter().all(|(k, _)| k != key) {
                pins.push((key.into(), v.into()));
            }
        }
    }
    for (key, v) in pins {
        // PowerShell 5.1 drops the double quotes inside a JSON list of names.
        if key == "classes"
            && let Some(list) = class_list(&v)
        {
            if list.starts_with('-') {
                cmd.argv.push(format!("--classes={list}"));
            } else {
                push_flag(&mut cmd, "--classes", list);
            }
            continue;
        }
        match v {
            Value::String(s) => push_set(&mut cmd, &key, s),
            Value::Number(n) if n.is_f64() => push_set(&mut cmd, &key, n.as_f64().unwrap_or_default()),
            v => push_set(&mut cmd, &key, v),
        }
    }
    refresh_cli(cmd)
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

#[cfg(test)]
mod tests;
