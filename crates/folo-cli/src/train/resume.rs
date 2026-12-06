//! `folo train --resume`: continuing a run from its checkpoint, with the flags it may and may not change.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use folo_api::json;
use folo_vision::train::ResumeOverrides;
use folo_vision::{TrainConfig, TrainOptions, Trainer};
use serde_json::{Value, json};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::TrainArgs;
use crate::engine::{engine_error, open_dataset};
use crate::output::{CliError, Out};

use super::progress::progress_sink;
use super::stop::RunClaim;
use super::{check_auto_batch_target, invalid_config, teacher_setting, train_data};

pub(super) fn resume(
    args: &TrainArgs,
    ckpt: &Path,
    out: Out,
    stop: Arc<AtomicBool>,
    nb: Arc<AtomicU64>,
) -> Result<(Trainer, PathBuf, RunClaim), CliError> {
    if !ckpt.is_file() {
        return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(ckpt))));
    }
    let file = folo_nn::io::ModelFile::open(ckpt).map_err(|e| engine_error("train", e.into()))?;
    let Some(c) = file.checkpoint() else {
        return Err(invalid_config(format!(
            "{} is a weights file, not a training checkpoint",
            json::path(ckpt)
        ))
        .hint("resume from runs/<name>/weights/last.folo"));
    };
    let stored: TrainConfig = serde_json::from_value(c.train.clone())
        .map_err(|e| rt_err("invalid_weights", format!("folo.train is not a TrainConfig: {e}")))?;
    let early_stopped =
        c.best.fitness.is_some() && (c.epoch as i64 - 1) - c.best.epoch >= stored.patience as i64;
    if c.epoch >= stored.epochs as u64 || early_stopped {
        let best = ckpt.with_file_name("best.folo");
        let mut paths = vec![("model", if best.is_file() { best.as_path() } else { ckpt })];
        paths.extend((!stored.dataset.is_empty()).then(|| ("dataset", Path::new(&stored.dataset))));
        return Err(rt_err(
            "run_not_resumable",
            format!(
                "the run of {} already completed ({} of {} epochs{})",
                json::path(ckpt),
                c.epoch,
                stored.epochs,
                if early_stopped { ", stopped early" } else { "" }
            ),
        )
        .hint(json::cli_command(
            "to train further, start a new run from its weights: folo train --model {model} --data {dataset} --epochs <n>",
            &paths,
        )));
    }
    if let Some(s) = args.set.iter().find(|s| !s.trim_start().starts_with("distill.")) {
        return Err(invalid_config(format!(
            "--set {s} cannot change a resumed run (a resumed run keeps its settings; only distill.* may change)"
        ))
        .hint("leave --set out, or start a new run from its weights with --model <run>/weights/best.folo"));
    }
    check_resume_flags(args, &stored)?;
    let distill = resume_distill(args, &stored)?;
    let run_dir = ckpt
        .parent()
        .filter(|p| p.file_name().is_some_and(|n| n == "weights"))
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| args.project.join(&stored.name));
    let data_arg =
        args.data.as_deref().or((!stored.dataset.is_empty()).then_some(stored.dataset.as_str())).ok_or_else(
            || {
                usage_err("the checkpoint does not say which dataset the run used")
                    .hint("pass --data with the dataset the run was started on")
            },
        )?;
    let format = if args.explicit.iter().any(|f| f == "format") {
        crate::dataset::format_of(args.format)
    } else {
        stored.data_format
    };
    let (ds, _) = open_dataset(data_arg, format)?;
    let data = train_data(&ds)?;
    let claim = match std::fs::create_dir_all(&run_dir).and_then(|()| RunClaim::take(&run_dir)) {
        Ok(Some(c)) => c,
        Ok(None) => {
            return Err(rt_err(
                "run_active",
                format!("another `folo train` is running the run in {}", json::path(&run_dir)),
            ));
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let marker = run_dir.join(super::stop::RUN_MARKER);
            return Err(usage_err(format!(
                "{} is not a file FOLO wrote; `folo train` will not overwrite it",
                json::path(&marker)
            ))
            .hint("move or rename that file, then resume again"));
        }
        Err(e) => return Err(io_err(format!("cannot claim the run folder {}: {e}", json::path(&run_dir)))),
    };
    let opts = TrainOptions {
        run_dir: Some(run_dir.clone()),
        events: Some(progress_sink(out, args.json_events, stored.epochs, nb)),
        stop,
        cache: args.cache.into(),
        ..TrainOptions::default()
    };
    let overrides = ResumeOverrides {
        workers: args.workers,
        device: args.explicit.iter().any(|f| f == "device").then(|| args.device.clone()),
        data_format: Some(format),
        distill,
    };
    Ok((Trainer::resume(ckpt, data, opts, overrides).map_err(|e| engine_error("train", e))?, run_dir, claim))
}

/// Computes the resume distillation override (`None` when neither `--teacher` nor `--set` is passed).
pub(super) fn resume_distill(
    args: &TrainArgs,
    stored: &TrainConfig,
) -> Result<Option<folo_vision::DistillConfig>, CliError> {
    if args.teacher.is_none() && args.set.is_empty() {
        return Ok(None);
    }
    let mut base = TrainConfig { distill: stored.distill.clone(), ..TrainConfig::default() };
    if let Some(t) = &args.teacher {
        crate::weights::resolve(Path::new(t))?;
        let teacher = teacher_setting(t);
        base.distill = Some(match base.distill.take() {
            Some(d) => folo_vision::DistillConfig { teacher, ..d },
            None => folo_vision::DistillConfig::new(teacher),
        });
    } else if base.distill.is_none() {
        return Err(invalid_config("--set distill.* on a resumed run that does not distil needs --teacher")
            .hint("add --teacher <weights> to distil from the resumed epoch on"));
    }
    let d = super::config::apply_sets(base, &args.set)?.distill.expect("distill is set");
    d.validate().map_err(invalid_config)?;
    Ok(Some(d))
}

/// Flags a resume may change.
const RESUME_MAY_CHANGE: &[&str] =
    &["resume", "data", "format", "workers", "device", "json_events", "project", "cache", "teacher"];

/// Verifies every explicit non-changeable flag repeats the run's stored setting.
pub(super) fn check_resume_flags(args: &TrainArgs, stored: &TrainConfig) -> Result<(), CliError> {
    let have = serde_json::to_value(stored).expect("configs serialize");
    for id in args.explicit.iter().filter(|id| !RESUME_MAY_CHANGE.contains(&id.as_str())) {
        let (stored_value, given) = match id.as_str() {
            "model" => (have["arch"].clone(), json!(args.model)),
            "name" => (have["name"].clone(), json!(args.name)),
            "epochs" => (have["epochs"].clone(), json!(args.epochs)),
            "batch" => match args.batch {
                crate::cli::BatchArg::Auto if stored.auto_batch => (json!("auto"), json!("auto")),
                crate::cli::BatchArg::Auto => (have["batch"].clone(), json!("auto")),
                crate::cli::BatchArg::Fixed(n) => (have["batch"].clone(), json!(n)),
            },
            "auto_batch_target" => {
                if let Some(t) = args.auto_batch_target {
                    check_auto_batch_target(t)?;
                }
                let prev = if stored.auto_batch { have["auto_batch_target"].clone() } else { Value::Null };
                (prev, json!(args.auto_batch_target))
            }
            "imgsz" => (have["imgsz"].clone(), json!(args.imgsz)),
            "optimizer" => (have["optimizer"].clone(), json!(format!("{:?}", args.optimizer).to_lowercase())),
            "lr0" => (have["lr0"].clone(), json!(folo_vision::train::f32_decimal(args.lr0))),
            "lrf" => (have["lrf"].clone(), json!(args.lrf)),
            "cos_lr" => (have["cos_lr"].clone(), json!(args.cos_lr)),
            "lr_schedule" => (
                json!(stored.effective_lr_schedule()),
                json!(args.lr_schedule.map(folo_vision::train::LrScheduleKind::from)),
            ),
            "amp" => (have["amp"].clone(), json!(args.amp)),
            "head" => (have["head"].clone(), json!(args.head.map(folo_vision::model::HeadMode::from))),
            "warmup_epochs" => (have["warmup_epochs"].clone(), json!(args.warmup_epochs)),
            "patience" => (have["patience"].clone(), json!(args.patience)),
            "seed" => (have["seed"].clone(), json!(args.seed)),
            "mosaic" => (have["augment"]["mosaic"].clone(), json!(args.mosaic)),
            "mixup" => (have["augment"]["mixup"].clone(), json!(args.mixup)),
            "fliplr" => (have["augment"]["fliplr"].clone(), json!(args.fliplr)),
            "scale" => (have["augment"]["scale"].clone(), json!(args.scale)),
            "translate" => (have["augment"]["translate"].clone(), json!(args.translate)),
            "close_mosaic" => (have["augment"]["close_mosaic"].clone(), json!(args.close_mosaic)),
            "hsv" => (have["augment"]["hsv"].clone(), json!(args.hsv)),
            "weights" => {
                return Err(invalid_config(
                    "--weights cannot change a resumed run (it continues from its checkpoint)",
                )
                .hint("leave --weights out to resume the run, or start a new run from those weights without --resume"));
            }
            _ => continue,
        };
        let f32_setting = !matches!(id.as_str(), "lrf" | "warmup_epochs" | "auto_batch_target");
        if !same(&stored_value, &given, f32_setting) {
            let flag = format!("--{}", id.replace('_', "-"));
            return Err(invalid_config(format!(
                "{flag} {} differs from the run's {} (a resumed run keeps its settings)",
                show(&given),
                show(&stored_value)
            ))
            .hint(format!(
                "leave {flag} out to resume the run as it was started (only --workers, --device, --data, \
                 --format, --cache, --project and --json-events may change), or start a new run from its weights \
                 with --model <run>/weights/best.folo"
            )));
        }
    }
    Ok(())
}

/// Equal JSON values: integers exact; floats exact or equal as `f32` when `f32_setting` is true.
pub(super) fn same(a: &Value, b: &Value, f32_setting: bool) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if !x.is_f64() && !y.is_f64() => x == y,
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap_or(f64::NAN), y.as_f64().unwrap_or(f64::NAN));
            x == y || (f32_setting && x as f32 == y as f32)
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y, f32_setting))
        }
        _ => a == b,
    }
}

fn show(v: &Value) -> String {
    let mut v = v.clone();
    json::clean_floats(&mut v);
    match v {
        Value::String(s) => s,
        Value::Null => "(none)".into(),
        other => other.to_string(),
    }
}
