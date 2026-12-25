//! `folo train --cloud`: launches and follows a cloud training run with `--max-preempt-retries` and live
//! spot-preemption progress.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use folo_api::{
    Augment, CloudAvailability, CloudOffer, Compute, DatasetFormat, Head, Optimizer, RegisterDataset, Run,
    RunStatus, TrainConfig,
};
use folo_server::RealStore;
use folo_server::store::{
    AutoBatchOptions, CloudPreemptionStatus, DEFAULT_MAX_PREEMPT_RETRIES, RunOptions, Store,
    check_max_preempt_retries, parse_arch_override,
};
use serde_json::json;

use crate::bench::{StoreTarget, connect_store, not_found_err, usage_err};
use crate::cli::bounds::{
    CLOUD_DISK_GB, CLOUD_MAX_HOURS, CLOUD_MAX_PREEMPT_RETRIES, CLOUD_SWARM_SIZE, NON_NEGATIVE_FLOAT,
    TRAIN_EPOCHS, TRAIN_IMGSZ, TRAIN_LR0, TRAIN_SCALE, UNIT_INTERVAL,
};
use crate::cli::{FormatArg, HeadArg, JsonEvents, OptimizerArg, TrainArgs};
use crate::cloud::api_error;
use crate::output::{CliError, ExitCode, Out};
use crate::serve_lock::ServeLock;

use super::invalid_config;

const POLL_LOCAL: Duration = Duration::from_millis(250);
const POLL_SERVER: Duration = Duration::from_millis(1000);
const MAX_STOP_RETRIES: u32 = 5;

const LOCAL_ONLY_FLAGS: &[&str] = &[
    "project",
    "workers",
    "cache",
    "teacher",
    "vfm_dir",
    "set",
    "device",
    "lrf",
    "cos_lr",
    "lr_schedule",
    "warmup_epochs",
    "patience",
    "auto_batch_target",
];
const CLOUD_ONLY_CONN_FLAGS: &[&str] = &["data_dir", "server", "token", "tls_ca"];

fn flag_name(id: &str) -> String {
    format!("--{}", id.replace('_', "-"))
}

/// Rejects explicit `--server` / `--data-dir` / `--token` / `--tls-ca` on a local run while ignoring env vars.
pub(super) fn reject_explicit_cloud_conn_flags(args: &TrainArgs) -> Result<(), CliError> {
    if let Some(id) = CLOUD_ONLY_CONN_FLAGS.iter().find(|&&id| args.explicit.iter().any(|e| e == id)) {
        return Err(usage_err(format!("{} on `folo train` requires `--cloud <CONNECTION_ID>`", flag_name(id)))
            .hint("pass `--cloud <CONNECTION_ID>` to train on a cloud connection, or omit the flag for local training"));
    }
    Ok(())
}

/// Validates cloud-mode arguments before touching disk or the network.
pub(super) fn validate_cloud_args(args: &TrainArgs) -> Result<(folo_api::Arch, Option<String>), CliError> {
    if args.hybrid {
        if args.explicit.iter().any(|s| s == "swarm_size") && args.swarm_size != 2 {
            return Err(invalid_config("--hybrid requires exactly two GPUs (one local, one Colab)"));
        }
        if args.server.is_some() {
            return Err(invalid_config("--hybrid uses this machine's GPU. Run it without --server"));
        }
    }
    if args.resume.is_some() {
        return Err(usage_err("--cloud cannot be combined with local checkpoint --resume")
            .hint("resume stopped/failed cloud runs from Studio or via MCP `train` with `resume_run_id`"));
    }
    if let Some(id) = LOCAL_ONLY_FLAGS.iter().find(|&&id| args.explicit.iter().any(|e| e == id)) {
        return Err(usage_err(format!(
            "{} is for local training and is not supported with `--cloud`",
            flag_name(id)
        ))
        .hint("omit local-only flags when using `--cloud`"));
    }
    let check = |ok: bool, msg: String| if ok { Ok(()) } else { Err(invalid_config(msg)) };
    check(
        CLOUD_SWARM_SIZE.contains_u64(u64::from(args.swarm_size)),
        format!("--swarm-size must be in 1..={}, got {}", folo_api::MAX_SWARM_SIZE, args.swarm_size),
    )?;
    if let Some(h) = args.max_hours {
        check(CLOUD_MAX_HOURS.contains_f64(h), format!("--max-hours must be finite in 0.25..=720, got {h}"))?;
    }
    if let Some(gb) = args.disk_gb {
        check(
            CLOUD_DISK_GB.contains_u64(u64::from(gb)),
            format!("--disk-gb must be in 10..=4096, got {gb}"),
        )?;
    }
    if let Some(n) = args.max_preempt_retries {
        let max = folo_server::store::MAX_PREEMPT_RETRIES;
        check(
            CLOUD_MAX_PREEMPT_RETRIES.contains_u64(u64::from(n)),
            format!("--max-preempt-retries must be in 0..={max}, got {n}"),
        )?;
    }
    check_max_preempt_retries(args.max_preempt_retries, true).map_err(api_error)?;
    check(
        TRAIN_EPOCHS.contains_u64(u64::from(args.epochs)),
        format!("--epochs must be in 1..=10000, got {}", args.epochs),
    )?;
    if matches!(args.format, FormatArg::Voc) {
        return Err(invalid_config("`--format voc` is not supported with `--cloud` (cloud training accepts `auto`, `yolo`, or `coco`)")
            .hint("convert the dataset with `folo dataset convert` or omit `--format voc`"));
    }
    if args.batch.is_auto() {
        return Err(invalid_config("`--batch auto` is not supported for cloud runs yet (pass an explicit integer `--batch`)")
            .hint("pick an integer `--batch` such as `--batch 16` for `--cloud`, or omit `--cloud` to auto-batch locally"));
    }
    let b = args.batch.fixed_or_default();
    check((1..=1024).contains(&b), format!("--batch must be in 1..=1024, got {b}"))?;
    check(
        TRAIN_IMGSZ.contains_u64(u64::from(args.imgsz)),
        format!("--imgsz must be in 64..=4096 and a multiple of 32, got {}", args.imgsz),
    )?;
    check(
        TRAIN_LR0.contains_f64(f64::from(args.lr0)),
        format!("--lr0 must be in (0, 10), got {}", args.lr0),
    )?;
    let aug_ok =
        [args.mosaic, args.mixup, args.fliplr].into_iter().all(|v| UNIT_INTERVAL.contains_f64(f64::from(v)))
            && TRAIN_SCALE.contains_f64(f64::from(args.scale))
            && NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.translate))
            && args.hsv.iter().all(|&v| NON_NEGATIVE_FLOAT.contains_f64(f64::from(v)));
    check(aug_ok, "augmentation hyperparameters out of range (check --mosaic, --mixup, --fliplr, --scale, --translate, --hsv)".into())?;
    if let Some(name) = args.name.as_deref() {
        super::check_run_name(name)?;
    }
    if args.weights.is_some() {
        return Ok((folo_api::Arch::N, None));
    }
    let (arch, ov) = parse_arch_override(&args.model).map_err(|e| {
        invalid_config(format!("--model: {}", e.body.message))
            .hint("pass a v1 model architecture (folo-n..folo-x) or use --weights <MODEL_ID>")
    })?;
    if ov.is_some() {
        return Err(invalid_config(format!(
            "`--model {}` (FOLO v2-Iso) is not supported for cloud runs yet",
            args.model
        ))
        .hint(
            "pick a v1 architecture (`folo-n`..`folo-x`) for `--cloud`, or omit `--cloud` to train locally",
        ));
    }
    Ok((arch, None))
}

struct CloudSession {
    store: Arc<dyn Store>,
    local: Option<ServeLock>,
}

impl Drop for CloudSession {
    fn drop(&mut self) {
        if self.local.is_some() {
            self.store.shutdown();
        }
    }
}

fn open_session(args: &TrainArgs) -> Result<CloudSession, CliError> {
    let bad =
        |why| usage_err(format!("--server (or FOLO_SERVER) must be a valid http:// or https:// URL ({why})"));
    match connect_store(
        args.server.as_deref(),
        args.data_dir.clone(),
        args.token.as_deref(),
        args.tls_ca.as_deref(),
        bad,
    )? {
        StoreTarget::Http { store, .. } => Ok(CloudSession { store, local: None }),
        StoreTarget::Local { data_dir, lock } => Ok(CloudSession {
            store: Arc::new(RealStore::open(data_dir).published_weights(folo_api::weights::cache_dir())),
            local: Some(lock),
        }),
    }
}

pub(super) fn train_cloud(mut args: TrainArgs, out: Out) -> Result<(), CliError> {
    let (mut arch, _) = validate_cloud_args(&args)?;
    if args.hybrid {
        args.swarm_size = 2;
        if args.amp {
            folo_gpu::context::request_tensor_cores();
        }
    }
    let connection_id = args.cloud.clone().expect("train_cloud requires --cloud");
    let data_arg = args.data.as_deref().expect("clap requires --data without --resume");
    let session = open_session(&args)?;

    let mut weights_head = None;
    if let Some(w) = &args.weights {
        let (model, model_arch) = session.store.get_model_with_arch(w).map_err(api_error)?;
        let (parsed, ov) = parse_arch_override(&model_arch).map_err(api_error)?;
        if ov.is_some() {
            return Err(invalid_config(format!(
                "`--weights {w}` uses {model_arch} (FOLO v2-Iso), which is not supported for cloud runs yet"
            ))
            .hint("use v1 weights (`folo-n`..`folo-x`) for `--cloud`, or omit `--cloud` to train locally"));
        }
        (arch, weights_head) = (parsed, Some(model.head));
    }

    let dataset_id = match session.store.get_dataset(data_arg) {
        Ok(ds) => ds.id,
        Err(e) if e.body.code == "dataset_not_found" => {
            let path = if args.server.is_some() { data_arg.to_string() } else { super::absolute(data_arg) };
            let format = match args.format {
                FormatArg::Auto | FormatArg::Voc => DatasetFormat::Auto,
                FormatArg::Yolo => DatasetFormat::Yolo,
                FormatArg::Coco => DatasetFormat::Coco,
            };
            let ds = session
                .store
                .register_dataset(RegisterDataset { name: None, path, format })
                .map_err(api_error)?;
            out.human(format!("dataset {} '{}' ({})", ds.id, ds.name, ds.path));
            ds.id
        }
        Err(e) => return Err(api_error(e)),
    };

    let offer_id = match &args.offer {
        Some(id) => id.clone(),
        None => select_default_offer(
            &session.store.cloud_offers(&connection_id, false).map_err(api_error)?.offers,
            &connection_id,
        )?,
    };

    let cfg = TrainConfig {
        name: args.name.clone().unwrap_or_default(),
        dataset_id,
        arch,
        epochs: args.epochs,
        batch: args.batch.fixed_or_default(),
        imgsz: args.imgsz,
        device: if args.hybrid { "hybrid" } else { "auto" }.into(),
        optimizer: match args.optimizer {
            OptimizerArg::Auto => Optimizer::Auto,
            OptimizerArg::Sgd => Optimizer::Sgd,
            OptimizerArg::Adamw => Optimizer::Adamw,
            OptimizerArg::Musgd => Optimizer::Musgd,
        },
        lr0: args.lr0,
        weights: args.weights.clone(),
        augment: Augment {
            mosaic: args.mosaic,
            mixup: args.mixup,
            hsv: [args.hsv[0], args.hsv[1], args.hsv[2]],
            fliplr: args.fliplr,
            scale: args.scale,
            translate: args.translate,
            close_mosaic: args.close_mosaic,
        },
        seed: args.seed,
        amp: args.amp,
        head: resolve_cloud_head(args.head, weights_head),
        compute: Some(Compute {
            connection_id: connection_id.clone(),
            offer_id: offer_id.clone(),
            max_hours: args.max_hours.map_or(folo_api::DEFAULT_MAX_HOURS, |h| h as f32),
            disk_gb: args.disk_gb,
            swarm_size: args.swarm_size,
        }),
        cos_lr: None,
        patience: None,
        lrf: None,
        warmup_epochs: None,
    };
    let options = RunOptions {
        auto_batch: AutoBatchOptions {
            enabled: args.batch.is_auto(),
            target_utilization: args.auto_batch_target,
        },
        arch: None,
        max_preempt_retries: args.max_preempt_retries,
    };

    let stop = Arc::new(AtomicBool::new(false));
    if args.hybrid {
        out.human("Hybrid swarm: GPU 0 here and one paid Colab GPU. Transferring model state can outweigh the training time saved.");
    } else if args.swarm_size > 1 {
        out.human(format!(
            "Colab swarm: {} paid runtimes, {} images per GPU per batch. Each runtime uses compute units.",
            args.swarm_size, cfg.batch
        ));
    }
    super::watch_interrupt(stop.clone(), "stopping the cloud run (interrupt again to abort)…");

    let run = session.store.create_run_with_options(cfg, options).map_err(api_error)?;
    let retries = args.max_preempt_retries.unwrap_or(DEFAULT_MAX_PREEMPT_RETRIES);
    out.record(&json!({
        "event": "started", "run_id": run.id, "name": run.name, "status": run.status,
        "connection_id": connection_id, "offer_id": offer_id, "max_preempt_retries": retries,
        "swarm_size": args.swarm_size, "hybrid": args.hybrid,
    }));
    out.human(format!(
        "started cloud run {} '{}' on {} (offer {}, max spot retries: {retries})",
        run.id, run.name, connection_id, offer_id
    ));

    let poll = if session.local.is_some() { POLL_LOCAL } else { POLL_SERVER };
    follow_cloud_run_with_poll(&session, &run.id, &stop, args.json_events, out, poll)
}

fn resolve_cloud_head(explicit: Option<HeadArg>, weights_head: Option<Head>) -> Head {
    match explicit {
        Some(HeadArg::O2o) => Head::O2o,
        Some(HeadArg::O2m) => Head::O2m,
        None => weights_head.unwrap_or(Head::O2m),
    }
}

fn select_default_offer(offers: &[CloudOffer], connection_id: &str) -> Result<String, CliError> {
    offers.iter().find(|o| o.availability != CloudAvailability::None).map(|o| o.id.clone()).ok_or_else(|| {
        not_found_err(
            "offer_not_found",
            format!("connection '{connection_id}' has no in-stock offers right now"),
        )
        .hint("run `folo cloud offers <CONNECTION_ID>` to inspect availability or pass `--offer <OFFER_ID>`")
    })
}

fn failed_run_error(run: &Run) -> CliError {
    let code = run.error_code.as_deref().unwrap_or("training_failed");
    CliError::new(
        ExitCode::of(code),
        code,
        run.error.clone().unwrap_or_else(|| format!("cloud run {} failed", run.id)),
    )
}

#[derive(PartialEq, Eq)]
struct ProgressSig {
    status: RunStatus,
    phase: Option<String>,
    epoch: u32,
    step: u64,
    preemption: Option<(u32, u32, bool)>,
}

fn follow_cloud_run_with_poll(
    session: &CloudSession,
    run_id: &str,
    stop: &AtomicBool,
    json_events: JsonEvents,
    out: Out,
    poll: Duration,
) -> Result<(), CliError> {
    let (mut last_sig, mut stop_ack, mut stop_fails) = (None::<ProgressSig>, false, 0u32);
    loop {
        if stop.load(Ordering::Relaxed) && !stop_ack {
            match session.store.stop_run(run_id) {
                Ok(_) => (stop_ack, stop_fails) = (true, 0),
                Err(e) if e.body.code == "run_not_active" => stop_ack = true,
                Err(e) => {
                    stop_fails += 1;
                    out.record(&json!({
                        "event": "stop_retry", "run_id": run_id, "attempt": stop_fails,
                        "max_attempts": MAX_STOP_RETRIES, "code": e.body.code, "error": e.body.message,
                    }));
                    out.human(format!("warning: stop request for cloud run {run_id} failed ({stop_fails}/{MAX_STOP_RETRIES}): {}", e.body.message));
                    if stop_fails >= MAX_STOP_RETRIES {
                        return Err(CliError::new(
                            ExitCode::of(&e.body.code),
                            &e.body.code,
                            format!(
                                "failed to stop cloud run {run_id} after Ctrl+C ({MAX_STOP_RETRIES} attempts): {}; \
                                 the cloud instance may still be running",
                                e.body.message
                            ),
                        )
                        .hint(format!("stop it manually in Studio, via `POST /api/runs/{run_id}/stop`, or check `folo cloud instances`")));
                    }
                    std::thread::sleep(poll);
                    continue;
                }
            }
        }
        let (run, preemption) = match session.store.get_run_with_preemption(run_id) {
            Ok(v) => v,
            Err(_) if stop.load(Ordering::Relaxed) && !stop_ack => continue,
            Err(e) => return Err(api_error(e)),
        };
        let sig = ProgressSig {
            status: run.status,
            phase: run.cloud.as_ref().map(|c| c.phase.as_str().to_string()),
            epoch: run.epoch,
            step: if json_events == JsonEvents::Epoch { 0 } else { run.step },
            preemption: preemption.as_ref().map(|p| (p.retries, p.max_retries, p.recovering)),
        };
        if last_sig.as_ref() != Some(&sig) {
            emit_progress(&run, preemption.as_ref(), out);
            last_sig = Some(sig);
        }
        match run.status {
            RunStatus::Completed | RunStatus::Stopped => {
                emit_done(&run, preemption.as_ref(), out);
                return Ok(());
            }
            RunStatus::Failed => {
                emit_done(&run, preemption.as_ref(), out);
                return Err(failed_run_error(&run));
            }
            RunStatus::Queued | RunStatus::Running | RunStatus::Stopping => std::thread::sleep(poll),
        }
    }
}

fn emit_record(mut rec: serde_json::Value, preemption: Option<&CloudPreemptionStatus>, out: Out) {
    if let Some(p) = preemption {
        rec["cloud_preemption"] = json!(p);
    }
    out.record(&rec);
}

fn emit_progress(run: &Run, preemption: Option<&CloudPreemptionStatus>, out: Out) {
    emit_record(
        json!({
            "event": "progress", "run_id": run.id, "status": run.status, "epoch": run.epoch, "epochs": run.epochs,
            "step": run.step, "cloud_phase": run.cloud.as_ref().map(|c| c.phase.as_str()),
            "cost_usd": run.cloud.as_ref().and_then(|c| c.cost_usd),
        }),
        preemption,
        out,
    );
    let phase = run.cloud.as_ref().map_or("-", |c| c.phase.as_str());
    let mut line = format!("{} [{}] epoch {}/{} step {}", run.id, phase, run.epoch, run.epochs, run.step);
    if let Some(b) = run.best {
        line.push_str(&format!(" best mAP50-95 {:.3}", b.map50_95));
    }
    if let Some(p) = preemption {
        if p.recovering {
            line.push_str(&format!(
                " | spot recovery in progress (preemptions {}/{})",
                p.retries, p.max_retries
            ));
        } else if p.retries > 0 {
            line.push_str(&format!(" | spot preemptions {}/{}", p.retries, p.max_retries));
        }
    }
    out.human(line);
}

fn emit_done(run: &Run, preemption: Option<&CloudPreemptionStatus>, out: Out) {
    emit_record(
        json!({
            "event": "done", "run_id": run.id, "name": run.name, "status": run.status, "epoch": run.epoch,
            "epochs": run.epochs, "model_id": run.model_id, "best": run.best,
            "cost_usd": run.cloud.as_ref().and_then(|c| c.cost_usd), "error": run.error, "error_code": run.error_code,
        }),
        preemption,
        out,
    );
    let mut msg = format!("cloud run {} finished ({:?})", run.id, run.status);
    if let Some(m) = &run.model_id {
        msg.push_str(&format!("; model {m}"));
    }
    if let Some(p) = preemption
        && p.retries > 0
    {
        let note = if run.status == RunStatus::Completed {
            format!("survived {} spot preemption(s)", p.retries)
        } else {
            format!("after {} spot preemption retry/retries", p.retries)
        };
        msg.push_str(&format!("; {note} (limit {})", p.max_retries));
    }
    out.human(msg);
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::super::tests::parse_train_cmd;
    use super::*;
    use crate::cli::Cli;

    fn sample_run(id: &str, status: &str, error: Option<&str>, error_code: Option<&str>) -> Run {
        serde_json::from_value(json!({
            "id": id, "name": "spot", "status": status, "config": { "dataset_id": "ds_1" },
            "created": "2026-11-27T00:00:00Z", "started": null, "finished": null,
            "epoch": 1, "epochs": 5, "step": 2, "steps_per_epoch": 2,
            "eta_s": null, "best": null, "device": "gpu:0", "model_id": null,
            "error": error, "error_code": error_code
        }))
        .unwrap()
    }

    #[test]
    fn cloud_flag_validation_catches_invalid_ranges_and_local_only_flags() {
        let e = reject_explicit_cloud_conn_flags(&parse_train_cmd(
            "folo train --data d --server http://127.0.0.1:7878",
        ))
        .unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "usage"));
        assert!(e.message.contains("--cloud"), "{}", e.message);

        let e = validate_cloud_args(&parse_train_cmd(
            "folo train --data d --cloud cc_1 --max-preempt-retries 21",
        ))
        .unwrap_err();
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "invalid_config"));

        for extra in [
            "--project out",
            "--workers 2",
            "--cache ram",
            "--teacher m.folo",
            "--set momentum=0.9",
            "--device cpu",
            "--lrf 0.1",
            "--cos-lr",
            "--warmup-epochs 5",
            "--patience 20",
            "--auto-batch-target 0.7",
        ] {
            let cmd = format!("folo train --data d --cloud cc_1 {extra}");
            let err = Cli::try_parse_from(cmd.split_whitespace()).unwrap_err();
            assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict, "{extra}: {err}");
        }

        for (extra, needle) in [
            ("--hybrid --swarm-size 1", "--hybrid"),
            ("--hybrid --swarm-size 3", "--hybrid"),
            ("--hybrid --server http://localhost:7878", "--hybrid"),
            ("--swarm-size 0", "--swarm-size"),
            ("--swarm-size 9", "--swarm-size"),
            ("--format voc", "--format voc"),
            ("--batch auto", "--batch auto"),
            ("--model folo2-n", "folo2-n"),
        ] {
            let e =
                validate_cloud_args(&parse_train_cmd(&format!("folo train --data d --cloud cc_1 {extra}")))
                    .unwrap_err();
            assert_eq!((e.exit, e.code.as_str()), (ExitCode::Usage, "invalid_config"), "{extra}");
            assert!(e.message.contains(needle), "{extra}: {}", e.message);
        }

        let ok = parse_train_cmd(
            "folo train --data d --cloud cc_1 --offer t4 --swarm-size 3 --max-hours 2.5 --disk-gb 80 --max-preempt-retries 5 --model folo-s",
        );
        assert_eq!(ok.swarm_size, 3);
        assert!(Cli::try_parse_from(["folo", "train", "--data", "d", "--hybrid"]).is_err());
        let hybrid = parse_train_cmd("folo train --data d --cloud cc_1 --hybrid");
        assert!(hybrid.hybrid && validate_cloud_args(&hybrid).is_ok());
        assert!(Cli::try_parse_from(["folo", "train", "--data", "d", "--swarm-size", "2"]).is_err());
        assert_eq!(validate_cloud_args(&ok).unwrap(), (folo_api::Arch::S, None));
    }

    #[test]
    fn default_offer_skips_out_of_stock_and_failed_run_preserves_error_code() {
        let offer = |id: &str, price, availability| CloudOffer {
            id: id.into(),
            gpu: "GPU".into(),
            vram_bytes: 24 << 30,
            gpu_count: 1,
            price_per_hour: Some(price),
            region: None,
            availability,
            detail: None,
        };
        let offers = [
            offer("cheap-oos", 0.10, CloudAvailability::None),
            offer("in-stock", 0.45, CloudAvailability::Low),
            offer("high-stock", 0.80, CloudAvailability::High),
        ];
        assert_eq!(select_default_offer(&offers, "cc_1").unwrap(), "in-stock");
        assert_eq!(resolve_cloud_head(None, None), Head::O2m);
        assert_eq!(resolve_cloud_head(None, Some(Head::O2o)), Head::O2o);
        assert_eq!(resolve_cloud_head(Some(HeadArg::O2m), Some(Head::O2o)), Head::O2m);
        assert_eq!(resolve_cloud_head(Some(HeadArg::O2o), Some(Head::O2m)), Head::O2o);

        let err =
            select_default_offer(&[offer("cheap-oos", 0.10, CloudAvailability::None)], "cc_1").unwrap_err();
        assert_eq!((err.exit, err.code.as_str()), (ExitCode::NotFound, "offer_not_found"));

        let mut run = sample_run("run_fail", "failed", Some("worker preempted"), Some("cloud_instance_lost"));
        let e = failed_run_error(&run);
        assert_eq!((e.exit, e.code.as_str()), (ExitCode::Runtime, "cloud_instance_lost"));
        assert!(e.message.contains("worker preempted"));

        for (code, exit, want) in [
            (Some("not_supported"), ExitCode::NotImplemented, "not_supported"),
            (None, ExitCode::Runtime, "training_failed"),
        ] {
            run.error_code = code.map(Into::into);
            let e = failed_run_error(&run);
            assert_eq!((e.exit, e.code.as_str()), (exit, want));
        }
    }

    #[test]
    fn follow_retries_transient_stop_error_and_reports_persistent_stop_failure() {
        use folo_server::error::{Error as ServerError, Result as SRes};
        use std::sync::atomic::AtomicU32;

        struct StopStore {
            fail_stops: AtomicU32,
            stop_calls: AtomicU32,
            stopped: AtomicBool,
            trigger_stop_on_poll: Option<Arc<AtomicBool>>,
        }
        macro_rules! stub_store {
            ($(fn $n:ident(&self $(, $_:ident : $t:ty)*) -> $r:ty;)*) => {
                $(fn $n(&self $(, _: $t)*) -> $r { unimplemented!() })*
            };
        }
        impl Store for StopStore {
            fn is_mock(&self) -> bool {
                true
            }
            fn gpus(&self) -> Vec<folo_api::GpuInfo> {
                vec![]
            }
            fn get_run(&self, id: &str) -> SRes<Run> {
                if let Some(flag) = &self.trigger_stop_on_poll
                    && !flag.swap(true, Ordering::SeqCst)
                {
                    return Err(ServerError::internal("poll failed as Ctrl+C arrived"));
                }
                if !self.stopped.load(Ordering::SeqCst)
                    && self.stop_calls.load(Ordering::SeqCst) <= self.fail_stops.load(Ordering::SeqCst)
                {
                    return Err(ServerError::internal("server temporarily unreachable"));
                }
                let status = if self.stopped.load(Ordering::SeqCst) { "stopped" } else { "running" };
                Ok(sample_run(id, status, None, None))
            }
            fn stop_run(&self, id: &str) -> SRes<Run> {
                if self.stop_calls.fetch_add(1, Ordering::SeqCst) < self.fail_stops.load(Ordering::SeqCst) {
                    return Err(ServerError::internal("transient stop error"));
                }
                self.stopped.store(true, Ordering::SeqCst);
                self.get_run(id)
            }
            stub_store! {
                fn list_datasets(&self) -> SRes<Vec<folo_api::Dataset>>;
                fn register_dataset(&self, a: RegisterDataset) -> SRes<folo_api::Dataset>;
                fn get_dataset(&self, a: &str) -> SRes<folo_api::Dataset>;
                fn delete_dataset(&self, a: &str) -> SRes<()>;
                fn list_images(&self, a: &str, b: &folo_server::store::ImageQuery) -> SRes<folo_api::ImagePage>;
                fn create_synthetic(&self, a: folo_api::SyntheticDataset) -> SRes<folo_api::Dataset>;
                fn list_issues(&self, a: &str, b: &folo_server::store::IssueQuery) -> SRes<folo_api::IssuePage>;
                fn image(&self, a: &str, b: &str, c: Option<u32>) -> SRes<folo_server::store::ImageData>;
                fn list_models(&self) -> SRes<Vec<folo_api::Model>>;
                fn get_model(&self, a: &str) -> SRes<folo_api::Model>;
                fn model_eval(&self, a: &str) -> SRes<folo_api::ModelEval>;
                fn export_model(&self, a: &str, b: folo_api::ExportSpec) -> SRes<folo_api::ExportResult>;
                fn list_runs(&self) -> SRes<Vec<Run>>;
                fn create_run(&self, a: TrainConfig) -> SRes<Run>;
                fn move_run(&self, a: &str, b: folo_server::store::QueueMove) -> SRes<Run>;
                fn delete_run(&self, a: &str) -> SRes<()>;
                fn run_metrics(&self, a: &str, b: &folo_server::store::MetricsQuery) -> SRes<folo_api::RunMetrics>;
                fn run_logs(&self, a: &str, b: &folo_server::store::LogsQuery) -> SRes<folo_api::RunLogs>;
                fn run_samples(&self, a: &str, b: Option<u32>) -> SRes<folo_api::RunSamples>;
                fn subscribe(&self, a: &str) -> SRes<folo_server::store::Subscription>;
                fn predict(&self, a: folo_server::store::PredictInput) -> SRes<folo_api::PredictResponse>;
            }
        }
        let mk = |fail_stops, trigger| {
            Arc::new(StopStore {
                fail_stops: AtomicU32::new(fail_stops),
                stop_calls: AtomicU32::new(0),
                stopped: AtomicBool::new(false),
                trigger_stop_on_poll: trigger,
            })
        };
        let run = |store: Arc<StopStore>, id, stop: &AtomicBool, ev| {
            follow_cloud_run_with_poll(
                &CloudSession { store, local: None },
                id,
                stop,
                ev,
                Out { json: false },
                Duration::from_millis(1),
            )
        };

        let transient = mk(1, None);
        run(transient.clone(), "run_t1", &AtomicBool::new(true), JsonEvents::All).unwrap();
        assert_eq!(transient.stop_calls.load(Ordering::SeqCst), 2);

        let persistent = mk(100, None);
        let err = run(persistent.clone(), "run_p1", &AtomicBool::new(true), JsonEvents::Epoch).unwrap_err();
        assert_eq!(
            (persistent.stop_calls.load(Ordering::SeqCst), err.code.as_str()),
            (MAX_STOP_RETRIES, "internal")
        );
        assert!(err.message.contains("run_p1"), "{}", err.message);

        let late_stop = Arc::new(AtomicBool::new(false));
        let in_flight = mk(0, Some(late_stop.clone()));
        run(in_flight.clone(), "run_f1", &late_stop, JsonEvents::All).unwrap();
        assert_eq!(in_flight.stop_calls.load(Ordering::SeqCst), 1);
    }
}
