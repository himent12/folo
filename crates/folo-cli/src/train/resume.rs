//! `folo train --resume`: continuing a run from its checkpoint, with the flags it may and may not change.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use folo_api::json;
use folo_vision::train::ResumeOverrides;
use folo_vision::{LocalSwarmTrainer, TrainConfig, TrainOptions, Trainer};
use serde_json::{Value, json};

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::TrainArgs;
use crate::engine::engine_error;
use crate::output::{CliError, Out};

use super::progress::progress_sink;
use super::stop::RunClaim;
use super::{
    ActiveTrainer, apply_distill_cli_flags, check_auto_batch_target, config::max_time_secs,
    finalize_distill_after_sets, invalid_config, open_data, train_data,
};

/// Makes `--resume` name the checkpoint itself, before a command reads anything from it: a run folder stands for the
/// `weights/last.folo` in it. A path that does not name the run folder, such as `last.folo` from inside `weights`,
/// becomes absolute, because the run goes on in the folder that its checkpoint is in.
pub(crate) fn find_checkpoint(resume: &mut Option<PathBuf>) -> Result<(), CliError> {
    let Some(path) = resume else { return Ok(()) };
    if path.is_dir() {
        let checkpoint = path.join("weights").join("last.folo");
        if !checkpoint.is_file() {
            return Err(not_found_err(
                "path_not_found",
                format!("{} has no weights/last.folo", json::path(path)),
            )
            .hint(WHAT_TO_RESUME));
        }
        *path = checkpoint;
    }
    let run_dir = path.parent().and_then(Path::parent);
    if run_dir.is_none_or(|dir| dir.file_name().is_none())
        && let Ok(absolute) = std::path::absolute(&*path)
    {
        *path = absolute;
    }
    Ok(())
}

const WHAT_TO_RESUME: &str =
    "pass the run folder that the training printed, or a checkpoint in it (runs/<name>/weights/last.folo)";

pub(super) fn resume(
    args: &TrainArgs,
    ckpt: &Path,
    out: Out,
    stop: Arc<AtomicBool>,
    nb: Arc<AtomicU64>,
    init_devices: Option<&[folo_core::Device]>,
) -> Result<(ActiveTrainer, PathBuf, RunClaim), CliError> {
    let cache_dir = super::image_cache_dir(args.cache)?;
    if !ckpt.is_file() {
        return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(ckpt)))
            .hint(WHAT_TO_RESUME));
    }
    let file = folo_vision::train::open_checkpoint(ckpt)
        .map_err(|e| crate::task::unsupported("train", ckpt).unwrap_or_else(|| engine_error("train", e)))?;
    let Some(c) = file.checkpoint() else {
        return Err(invalid_config(format!(
            "{} is a weights file, not a training checkpoint",
            json::path(ckpt)
        ))
        .hint("resume from runs/<name>/weights/last.folo"));
    };
    let stored: TrainConfig = serde_json::from_value(c.train.clone())
        .map_err(|e| rt_err("invalid_weights", format!("folo.train is not a TrainConfig: {e}")))?;
    let early_stopped = folo_vision::train::early_stopped_at(c.epoch, &c.best, stored.patience);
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
    let saved_swarm_size = c.train.get("swarm_size").and_then(|v| v.as_u64()).unwrap_or(1);
    if saved_swarm_size > u64::from(folo_api::MAX_SWARM_SIZE) {
        return Err(rt_err(
            "invalid_weights",
            format!(
                "folo.train.swarm_size is {saved_swarm_size}, more than the {} workers a swarm can have",
                folo_api::MAX_SWARM_SIZE
            ),
        ));
    }
    let device_explicit = args.explicit.iter().any(|f| f == "device");
    let device_spec = if device_explicit { args.device.as_str() } else { stored.device.as_str() };
    let normalized_all = if folo_vision::train::is_all_gpus_spec(device_spec)
        && let Some(devs) = init_devices
        && !devs.is_empty()
    {
        Some(devs.to_vec())
    } else {
        None
    };
    let mut devices = match &normalized_all {
        Some(devs) => devs.clone(),
        None => folo_vision::train::resolve_devices(device_spec).map_err(|e| engine_error("train", e))?,
    };
    // Library-saved CPU swarm checkpoints store `device = "cpu"` alongside `swarm_size > 1`.
    // Expand `[Device::Cpu]` to `saved_swarm_size` workers so `folo train --resume` continues them.
    if saved_swarm_size > 1 && devices == [folo_core::Device::Cpu] {
        if !device_spec.trim().eq_ignore_ascii_case("cpu") {
            out.human(format!(
                "no GPU for --device {device_spec}: resuming this {saved_swarm_size}-worker swarm with \
                 {saved_swarm_size} workers on the CPU"
            ));
        }
        devices = vec![folo_core::Device::Cpu; saved_swarm_size as usize];
    }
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
    let (ds, _) = open_data(data_arg, format, stored.start_record, args.cache, out).map_err(|e| {
        if args.data.is_none() && e.code == "dataset_not_found" {
            return e.hint("the run used this dataset; if it has moved, pass its new path with --data");
        }
        e
    })?;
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
        cache_dir,
        warnings: ds.report.left_out_warning().into_iter().collect(),
        program: Some(folo_cli::VERSION.into()),
        ..TrainOptions::default()
    };
    let device_override = match &normalized_all {
        Some(devs) => Some(folo_vision::train::format_device_list(devs)),
        None => device_explicit.then(|| args.device.clone()),
    };
    let overrides = ResumeOverrides {
        workers: args.workers,
        device: device_override,
        data_format: Some(format),
        distill,
        new_teacher: names_teacher(args),
        max_time_secs: max_time_secs(args)?,
    };
    let trainer = if devices.len() == 1 {
        Trainer::resume(ckpt, data, opts, overrides)
            .map(|t| ActiveTrainer::Single(Box::new(t)))
            .map_err(|e| engine_error("train", e))?
    } else {
        LocalSwarmTrainer::resume(ckpt, devices, data, opts, overrides)
            .map(|s| ActiveTrainer::Swarm(Box::new(s)))
            .map_err(|e| engine_error("train", e))?
    };
    Ok((trainer, run_dir, claim))
}

/// Computes the resume distillation override (`None` when neither `--teacher`, `--vfm-dir`, nor `--set` is passed).
pub(super) fn resume_distill(
    args: &TrainArgs,
    stored: &TrainConfig,
) -> Result<Option<folo_vision::DistillConfig>, CliError> {
    if args.teacher.is_none() && args.vfm_dir.is_none() && args.set.is_empty() {
        return Ok(None);
    }
    let mut base = TrainConfig { distill: stored.distill.clone(), ..TrainConfig::default() };
    let teacher_count = apply_distill_cli_flags(&mut base, args.teacher.as_deref(), args.vfm_dir.as_deref())?;
    if base.distill.is_none() && !super::config::sets_distill(&args.set, "vfm_dir") {
        return Err(invalid_config(
            "--set distill.* on a resumed run that does not distil needs --teacher or --vfm-dir",
        )
        .hint("add --teacher <weights> or --vfm-dir <dir> to distil from the resumed epoch on"));
    }
    let prev_teacher = base.distill.as_ref().map(|d| d.teacher.clone());
    let mut cfg = super::config::apply_sets(base, &args.set)?;
    finalize_distill_after_sets(&mut cfg, prev_teacher.as_deref(), teacher_count, true)?;
    Ok(Some(cfg.distill.expect("distill is set")))
}

/// Whether the command names a teacher itself. The other `distill.*` settings keep the run's.
pub(super) fn names_teacher(args: &TrainArgs) -> bool {
    args.teacher.is_some() || super::config::sets_distill(&args.set, "teacher")
}

/// Flags a resume may change.
const RESUME_MAY_CHANGE: &[&str] = &[
    "resume",
    "data",
    "format",
    "workers",
    "device",
    "json_events",
    "project",
    "cache",
    "teacher",
    "vfm_dir",
    "max_hours",
];

/// Verifies every explicit non-changeable flag repeats the run's stored setting.
pub(super) fn check_resume_flags(args: &TrainArgs, stored: &TrainConfig) -> Result<(), CliError> {
    let have = serde_json::to_value(stored).expect("configs serialize");
    let check_pair = |k: &str, stored_value: Value, given: Value| -> Result<(), CliError> {
        let f32_setting =
            !matches!(k, "lrf" | "warmup_epochs" | "auto_batch_target" | "fraction" | "auto_cls_weights");
        if same(&stored_value, &given, f32_setting) {
            return Ok(());
        }
        let flag = format!("--{}", k.replace('_', "-"));
        Err(invalid_config(format!(
            "{flag} {} differs from the run's {} (a resumed run keeps its settings)",
            show(&given),
            show(&stored_value)
        ))
        .hint(format!(
            "leave {flag} out to resume the run as it was started (only --workers, --device, --data, \
             --format, --cache, --project, --json-events and --max-hours may change), or start a new run from its weights \
             with --model <run>/weights/best.folo"
        )))
    };
    macro_rules! fields {
        ($source:expr, $key:expr; $($k:ident),*) => {
            match $key {
                $(stringify!($k) => Some(($source[$key].clone(), json!(args.$k))),)*
                _ => None,
            }
        };
    }
    for id in args.explicit.iter().filter(|id| !RESUME_MAY_CHANGE.contains(&id.as_str())) {
        let k = id.as_str();
        if let Some((sv, g)) =
            fields!(have, k; name, epochs, imgsz, lrf, cos_lr, amp, warmup_epochs, patience, seed).or_else(
                || fields!(have["augment"], k; mosaic, mixup, fliplr, scale, translate, close_mosaic, hsv),
            )
        {
            check_pair(k, sv, g)?;
            continue;
        }
        let (stored_value, given) = match k {
            "model" => (have["arch"].clone(), json!(args.model)),
            "lr0" => (have[k].clone(), json!(folo_vision::train::f32_decimal(args.lr0))),
            // Left out of the stored config at their defaults.
            "classes" => (json!(stored.classes), json!(args.classes)),
            "single_cls" => (json!(stored.single_cls), json!(args.single_cls)),
            "rect" => (json!(stored.rect_train), json!(args.rect)),
            "cls_weights" => (json!(stored.cls_weights), json!(args.cls_weights)),
            "auto_cls_weights" => {
                (json!(stored.auto_cls_weights), json!(args.auto_cls_weights.unwrap_or(0.0)))
            }
            "fraction" => (json!(stored.fraction), json!(args.fraction)),
            "optimizer" => (have[k].clone(), json!(format!("{:?}", args.optimizer).to_lowercase())),
            "head" => (have[k].clone(), json!(args.head.map(folo_vision::model::HeadMode::from))),
            "lr_schedule" => (
                json!(stored.effective_lr_schedule()),
                json!(args.lr_schedule.map(folo_vision::train::LrScheduleKind::from)),
            ),
            "batch" => match args.batch {
                crate::cli::BatchArg::Auto if stored.auto_batch => (json!("auto"), json!("auto")),
                crate::cli::BatchArg::Auto => (have["batch"].clone(), json!("auto")),
                crate::cli::BatchArg::Fixed(n) => (have["batch"].clone(), json!(n)),
            },
            "auto_batch_target" => {
                if let Some(t) = args.auto_batch_target {
                    check_auto_batch_target(t)?;
                }
                (if stored.auto_batch { have[k].clone() } else { Value::Null }, json!(args.auto_batch_target))
            }
            "weights" => {
                return Err(invalid_config("--weights cannot change a resumed run (it continues from its checkpoint)")
                    .hint("leave --weights out to resume the run, or start a new run from those weights without --resume"));
            }
            "recipe" => {
                return Err(invalid_config(
                    "--recipe cannot be used with --resume (a resumed run keeps its checkpoint's settings)",
                )
                .hint("leave --recipe out to resume the run, or start a new run without --resume"));
            }
            _ => continue,
        };
        check_pair(k, stored_value, given)?;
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

#[cfg(test)]
mod tests {
    use folo_test_support::TestDir;

    use super::*;

    fn found(path: impl AsRef<Path>) -> Result<PathBuf, CliError> {
        let mut resume = Some(path.as_ref().to_path_buf());
        find_checkpoint(&mut resume).map(|()| resume.unwrap())
    }

    #[test]
    fn a_run_folder_stands_for_its_last_checkpoint() {
        let dir = TestDir::new("find-checkpoint");
        let (run, empty) = (dir.join("run"), dir.join("empty"));
        let last = run.join("weights").join("last.folo");
        std::fs::create_dir_all(run.join("weights")).unwrap();
        std::fs::create_dir_all(&empty).unwrap();
        std::fs::write(&last, "a checkpoint").unwrap();

        assert_eq!(found(&run).unwrap(), last);
        assert_eq!(found(&last).unwrap(), last);
        for folder in [&empty, &run.join("weights")] {
            let e = found(folder).unwrap_err();
            assert_eq!(e.code, "path_not_found");
            assert!(e.message.ends_with("has no weights/last.folo"), "{}", e.message);
            assert!(e.hint.unwrap().contains("the run folder"));
        }
        let mut none = None;
        find_checkpoint(&mut none).unwrap();
        assert_eq!(none, None);
    }

    #[test]
    fn a_path_without_the_run_folder_becomes_absolute() {
        for path in ["last.folo", "./last.folo", "weights/last.folo", "./weights/last.folo"] {
            assert_eq!(found(path).unwrap(), std::path::absolute(path).unwrap(), "{path}");
        }
        for path in ["run/weights/last.folo", "runs/run/weights/best.folo", "missing/run/folder"] {
            assert_eq!(found(path).unwrap(), Path::new(path), "{path}");
        }
    }
}
