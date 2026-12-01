//! Building a [`Trainer`]: a new run ([`Trainer::new`], optionally from weights), a resumed one
//! ([`Trainer::resume`]) and what both share: the model, EMA, optimizer, schedule, loader and the run's warnings.

use std::collections::BTreeMap;
use std::path::Path;

use folo_api::LogLevel;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::{DataLoader, LoaderConfig};
use folo_nn::io::{BestState, ModelConfig, ModelFile};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, OptimKind, Optimizer, Sgd, StandardGroups};
use folo_nn::{DecayKind, EmaMode, EmaPowerConfig, EmaState, GradScaler, LrSchedule, ModelEma, Module};

use super::events::Emitter;
use super::teacher::Teacher;
use super::{
    AMP_KEY, CLOSE_MOSAIC_KEY, NONFINITE_STREAK_KEY, ResumeOverrides, SHORT_RUN_STEPS, TRAIN_IMAGES_KEY,
    TrainConfig, TrainData, TrainOptions, Trainer, WIOU_IOU_MEAN_KEY, WIOU_IOU_MEAN_O2O_KEY, amp_support,
    can_place, place_detector, resolve_device,
};
use crate::error::{Error, Result};
use crate::loss::LossConfig;
use crate::model::Detector;

/// The closing epochs a resumed run keeps: [`CLOSE_MOSAIC_KEY`] of its `folo.train`, or for a checkpoint from
/// before the cap, the old rule `min(close_mosaic, epochs)`.
pub fn resumed_close_mosaic(train: &serde_json::Value, cfg: &TrainConfig) -> u32 {
    match train.get(CLOSE_MOSAIC_KEY).and_then(|v| v.as_u64()) {
        Some(n) => u32::try_from(n).unwrap_or(u32::MAX).min(cfg.epochs),
        None => cfg.augment.close_mosaic.min(cfg.epochs),
    }
}

/// Warnings for a run too short to learn from, emitted as `warn` log lines after the run's first log line and
/// kept in `config.json` (`warnings`):
/// - a run from scratch (`from_scratch`) with fewer than [`SHORT_RUN_STEPS`] optimizer steps;
/// - a warmup longer than half of the run (docs/MODEL.md §8.4 caps only its 100-step floor, at 30% of the run,
///   so this takes an explicit `warmup_epochs` close to `epochs`).
pub fn schedule_warnings(
    cfg: &TrainConfig,
    sched: &LrSchedule,
    train_images: usize,
    from_scratch: bool,
) -> Vec<String> {
    let c = sched.contract();
    let (total, warmup, spe) = (sched.total_iters(), c.warmup_iters, c.steps_per_epoch);
    let mut out = Vec::new();
    if from_scratch && total < SHORT_RUN_STEPS {
        let acc = cfg.accumulate();
        let batch = if acc > 1 {
            format!("batch {} × accumulate {acc}", cfg.batch)
        } else {
            format!("batch {}", cfg.batch)
        };
        out.push(format!(
            "this run takes only {total} optimizer steps ({} epochs × {spe}: {train_images} training images, {batch}); \
             a detector trained from scratch usually needs a few hundred steps to learn anything, so expect an mAP \
             near 0. Train for at least {} epochs, add images, or start from pretrained weights",
            cfg.epochs,
            SHORT_RUN_STEPS.div_ceil(spe.max(1)),
        ));
    }
    if warmup.saturating_mul(2) > total {
        out.push(format!(
            "warmup takes {warmup} of the run's {total} optimizer steps, so the learning rate reaches lr0 only in the \
             second half of the run; lower warmup_epochs (now {}) or train for more epochs",
            cfg.warmup_epochs
        ));
    }
    out
}

impl Trainer {
    /// A new run of `cfg` on `data`.
    pub fn new(cfg: TrainConfig, data: TrainData, opts: TrainOptions) -> Result<Self> {
        let weights = opts.weights.clone();
        // Stored with the run (`folo.train`), so a resume resolves `auto` as this run started (§8.2, rule 5).
        let cfg = TrainConfig { transfer: weights.is_some(), ..cfg };
        cfg.validate()?;
        let opened_weights = match &weights {
            Some(w) => Some((w.clone(), ModelFile::open(w)?)),
            None => None,
        };
        // When fine-tuning a `folo2-*` run from `--weights` of a matching `folo2-<scale>` file, carry forward its
        // architectural v2 flags (`iou_head`, `spd_stem`, `plus`, `fullpad`) so optional branches like `iou_out`
        // are not silently dropped on transfer.
        let inherited_v2_mconf = opened_weights.as_ref().and_then(|(_, file)| {
            if !cfg.is_v2() {
                return None;
            }
            let src = &file.metadata().config;
            let want_scale = cfg.scale().ok()?;
            if !src.is_v2() || src.scale != want_scale {
                return None;
            }
            let mut mc = ModelConfig::new_v2_spec(want_scale, data.classes.len(), src.spec).ok()?;
            mc.head = cfg.head.as_str().into();
            mc.iou_head = src.iou_head;
            mc.spd_stem = src.spd_stem;
            mc.plus = src.plus;
            mc.fullpad = src.fullpad;
            if cfg.loss.uses_focal_bias_prior() {
                mc.mal_bias_prior = Some(true);
            }
            Some(mc)
        });
        let mut t = Self::build(cfg, data, opts, false, inherited_v2_mconf.as_ref())?;
        t.warnings = schedule_warnings(&t.cfg, &t.sched, t.data.train.len(), weights.is_none());
        if let Some((w, file)) = opened_weights {
            let report = t.model.transfer_from(&file)?;
            if t.cfg.gauge_norm {
                let gn = super::gauge::apply_floor_gauge_norm(&t.model)?;
                t.pending_logs.push((
                    LogLevel::Info,
                    format!(
                        "floor gauge norm: rescaled {}/{} channels across {}/{} Conv+BN layers",
                        gn.channels_rescaled, gn.total_channels, gn.layers_rescaled, gn.layers_visited
                    ),
                ));
            }
            if let Some(ema) = &mut t.ema {
                ema.reset(&t.model)?;
            }
            // What did not transfer keeps its fresh initialisation; usually the class outputs of another class
            // list (`skipped`: in the file with another shape), which is expected rather than a failure.
            let total = t.model.named_tensors().len();
            let kept = total.saturating_sub(report.loaded.len());
            let mut line = format!(
                "transferred {} of {total} tensors from {}",
                report.loaded.len(),
                folo_api::json::path(&w)
            );
            if kept > 0 {
                line.push_str(&format!("; the other {kept} keep their fresh initialisation"));
                if !report.skipped.is_empty() {
                    line.push_str(&format!(
                        " ({} of the file's tensors were not used: another shape, such as the class outputs of \
                         another class list, or not part of this model)",
                        report.skipped.len()
                    ));
                }
            }
            t.pending_logs.push((LogLevel::Info, line));
        }
        Ok(t)
    }

    /// Continue the run a checkpoint (`last.folo` or `best.folo`) belongs to, with its stored config
    /// (`folo.train`). `data` must be the same dataset (same class list, same number of training images).
    pub fn resume(
        checkpoint: impl AsRef<Path>,
        data: TrainData,
        opts: TrainOptions,
        overrides: ResumeOverrides,
    ) -> Result<Self> {
        let path = checkpoint.as_ref();
        let file = ModelFile::open(path)?;
        let c = file.checkpoint().ok_or_else(|| {
            Error::Config(format!(
                "{} is a weights file, not a training checkpoint",
                folo_api::json::path(path)
            ))
        })?;
        let mut cfg: TrainConfig = serde_json::from_value(c.train.clone()).map_err(|e| {
            Error::Config(format!("{}: folo.train is not a TrainConfig: {e}", folo_api::json::path(path)))
        })?;
        if let Some(w) = overrides.workers {
            cfg.workers = w;
        }
        if let Some(d) = overrides.device {
            cfg.device = d;
        }
        if let Some(f) = overrides.data_format {
            cfg.data_format = f;
        }
        if let Some(d) = overrides.distill {
            cfg.distill = Some(d);
        }
        cfg.augment.close_mosaic_fixed = Some(resumed_close_mosaic(&c.train, &cfg));
        if let Some(n) = c.train.get(TRAIN_IMAGES_KEY).and_then(|v| v.as_u64())
            && n != data.train.len() as u64
        {
            return Err(Error::Dataset(format!(
                "the checkpoint was trained on {n} training images, the dataset has {}; resume on the dataset the \
                 run started with",
                data.train.len()
            )));
        }
        if file.metadata().classes != data.classes {
            return Err(Error::Dataset(format!(
                "the checkpoint was trained on classes {:?}, the dataset has {:?}",
                file.metadata().classes,
                data.classes
            )));
        }
        let mut t = Self::build(cfg, data, opts, true, Some(&file.metadata().config))?;
        let ema = t.ema.as_mut().map(|e| e as &mut dyn EmaState);
        let r = file.resume(&t.model, t.opt.as_mut(), ema, Some(t.data.classes.clone()))?;
        // Older AdamW checkpoints saved before `folo.optim.param_steps` existed restore every parameter's step
        // count to `optim.step`. If the checkpoint was saved while the backbone was still frozen
        // (`epoch <= freeze_backbone_epochs`), restore backbone counters to 0 so unfreezing gets `t = 1` bias
        // correction (older checkpoints resumed past the freeze boundary keep the global-step fallback; FORMAT.md).
        if c.optim.kind == OptimKind::AdamW
            && c.optim.param_steps.is_empty()
            && t.cfg.freeze_backbone_epochs > 0
            && r.epoch <= t.cfg.freeze_backbone_epochs as u64
        {
            t.opt.reset_param_steps(&|name| name.starts_with("backbone."));
        }
        let (want, got) = (t.sched.contract(), r.schedule.contract());
        if (want.epochs, want.steps_per_epoch, want.kind) != (got.epochs, got.steps_per_epoch, got.kind) {
            return Err(Error::Dataset(format!(
                "the checkpoint's schedule ({} epochs of {} steps) does not match this dataset ({} of {}); resume \
                 on the dataset the run started with",
                got.epochs, got.steps_per_epoch, want.epochs, want.steps_per_epoch
            )));
        }
        t.sched = r.schedule;
        // Whether the run started from weights is not recorded, so a resume repeats only the warmup warning.
        t.warnings = schedule_warnings(&t.cfg, &t.sched, t.data.train.len(), false);
        if t.scaler.is_some() {
            let v = file.metadata().extra.get(AMP_KEY).ok_or_else(|| {
                Error::Config(format!(
                    "{}: a mixed-precision run's checkpoint without {AMP_KEY}",
                    path.display()
                ))
            })?;
            t.scaler = Some(GradScaler::from_json(v)?);
        }
        t.epoch = u32::try_from(r.epoch).map_err(|_| Error::Config("folo.epoch out of range".into()))?;
        t.best = r.best;
        t.extra_meta = file.metadata().extra.clone();
        // Written afresh by `save_checkpoint` when the run has a scaler or uses WIoU v3.
        t.extra_meta.remove(AMP_KEY);
        t.extra_meta.remove(WIOU_IOU_MEAN_KEY);
        t.extra_meta.remove(WIOU_IOU_MEAN_O2O_KEY);
        let parse_wiou_mean = |key: &str, default: f32| -> Result<f32> {
            match file.metadata().extra.get(key) {
                Some(v) => {
                    let parsed: f32 =
                        v.parse().map_err(|_| Error::Config(format!("{key} `{v}` is not a number")))?;
                    if !(parsed.is_finite() && parsed > 0.0) {
                        return Err(Error::Config(format!("{key} `{v}` must be finite and > 0")));
                    }
                    Ok(parsed)
                }
                None => Ok(default),
            }
        };
        t.wiou_iou_mean = parse_wiou_mean(WIOU_IOU_MEAN_KEY, 1.0)?;
        // Older WIoU checkpoints stored only the shared EMA; seed the o2o EMA from it to avoid resetting the baseline.
        t.wiou_iou_mean_o2o = parse_wiou_mean(WIOU_IOU_MEAN_O2O_KEY, t.wiou_iou_mean)?;
        t.last_saved = Some((path.to_path_buf(), t.epoch));
        t.consecutive_bad = match file.metadata().extra.get(NONFINITE_STREAK_KEY) {
            Some(v) => v
                .parse()
                .map_err(|_| Error::Config(format!("{NONFINITE_STREAK_KEY} `{v}` is not a count")))?,
            None => 0,
        };
        t.best_metrics = file.metadata().metrics.map(|m| folo_api::ValMetrics {
            map50: m.map50 as f32,
            map50_95: m.map50_95 as f32,
            precision: m.precision as f32,
            recall: m.recall as f32,
            per_class: Vec::new(),
            best_f1_conf: m.best_f1_conf.map(|c| c as f32),
        });
        t.pending_logs.push((
            LogLevel::Info,
            format!(
                "resumed from {} after epoch {} (optimizer step {})",
                folo_api::json::path(path),
                t.epoch,
                t.sched.step()
            ),
        ));
        Ok(t)
    }

    fn build(
        mut cfg: TrainConfig,
        data: TrainData,
        opts: TrainOptions,
        is_resume: bool,
        resume_mconf: Option<&ModelConfig>,
    ) -> Result<Self> {
        cfg.validate()?;
        let n_train = data.train.len();
        let nc = data.classes.len();
        if nc == 0 {
            return Err(Error::Dataset("the dataset has no classes".into()));
        }
        if n_train == 0 {
            return Err(Error::Dataset("the dataset has no training images".into()));
        }
        if data.train.class_names().len() > nc {
            return Err(Error::Dataset(format!(
                "the training split names {} classes but the run has {nc}",
                data.train.class_names().len()
            )));
        }
        let mut pending_logs = Vec::new();
        let (close, close_eff) = (cfg.augment.close_mosaic, cfg.augment.close_mosaic_epochs(cfg.epochs));
        if cfg.augment.mosaic > 0.0 && cfg.augment.close_mosaic_fixed.is_none() && close > close_eff {
            pending_logs.push((
                LogLevel::Info,
                format!(
                    "close_mosaic {close} is more than half of the {} epochs: mosaic closes for the last {close_eff} \
                     instead",
                    cfg.epochs
                ),
            ));
        }
        let mut device = resolve_device(&cfg.device)?;
        if !device.is_cpu() && cfg.device.trim().eq_ignore_ascii_case("auto") {
            // `auto` must never pick a device the model cannot be placed on.
            if let Err(e) = can_place(device) {
                pending_logs.push((LogLevel::Warn, format!("{e}; training on the CPU")));
                device = Device::Cpu;
            }
        }

        if cfg.amp {
            amp_support(device)?;
        }

        let mconf = match resume_mconf {
            Some(mc) => mc.clone(),
            None => {
                let mut mc = if cfg.is_v2() {
                    ModelConfig::new_v2(cfg.scale()?, nc)?
                } else {
                    ModelConfig::new(cfg.scale()?, nc)?
                };
                mc.head = cfg.head.as_str().into();
                if cfg.is_v2() && cfg.loss.uses_focal_bias_prior() {
                    mc.mal_bias_prior = Some(true);
                }
                mc
            }
        };

        // Wired GPU auto-batch sizing (opt-in on new runs; resumed runs keep their checkpointed batch/schedule).
        let auto_batch_plan = if !is_resume && cfg.auto_batch {
            if let Some(ctx) = folo_gpu::context_for(device) {
                let (teacher_arch, teacher_head, teacher_config) = match &cfg.distill {
                    Some(d) => {
                        let path = super::resolve_teacher(&d.teacher)?;
                        let file = ModelFile::open(&path)?;
                        let tmconf = file.metadata().config.clone();
                        let head = if tmconf.has_o2o() {
                            crate::model::HeadMode::O2o
                        } else {
                            crate::model::HeadMode::O2m
                        };
                        let t_arch = format!("{}-{}", tmconf.family, tmconf.scale);
                        (Some(t_arch), Some(head), Some(tmconf))
                    }
                    None => (None, None, None),
                };
                let pre_kind = cfg.resolve_optimizer(n_train, nc).kind;
                let orig_eff_wd = cfg.resolved_wd_mode(pre_kind, cfg.accumulate()).2;
                let mut req = super::AutoBatchRequest::from_train_config(
                    &cfg,
                    nc,
                    n_train,
                    teacher_arch,
                    teacher_head,
                    None,
                )?
                .with_model_config(mconf.clone());
                if let Some(tc) = teacher_config {
                    req = req.with_teacher_config(tc);
                }
                let plan = super::auto_batch_plan(&req, &ctx.memory_budget())?;
                if !plan.fits {
                    return Err(Error::Config(format!(
                        "auto_batch: cannot fit training on {device}: {}; enable --amp, lower --imgsz, or choose a \
                         smaller model scale",
                        plan.summary_line()
                    )));
                }
                if plan.needs_reclaim {
                    ctx.release_memory().map_err(|e| Error::Core(e.into()))?;
                }
                cfg.batch = plan.chosen_batch;
                cfg.nbs = plan.nominal_batch;
                cfg.val_batch = plan.chosen_val_batch;
                // Preserve the original effective weight decay whenever auto-batch alters `(batch, nbs, accumulate)`
                // so regularization strength stays invariant alongside the effective batch size.
                let post_kind = cfg.resolve_optimizer(n_train, nc).kind;
                if cfg.wd_eff.is_none()
                    && (cfg.resolved_wd_mode(post_kind, plan.grad_accum).2 - orig_eff_wd).abs() > 1e-12
                {
                    cfg.wd_eff = Some(orig_eff_wd);
                }
                pending_logs.push((LogLevel::Info, plan.summary_line()));
                Some(plan)
            } else {
                pending_logs.push((
                    LogLevel::Info,
                    format!(
                        "auto_batch enabled, but training on {device} (no folo-gpu VRAM budget); keeping batch {}",
                        cfg.batch
                    ),
                ));
                None
            }
        } else {
            None
        };

        let resolved = cfg.resolve_optimizer(n_train, nc);
        // The kernels an earlier run of this kind used compile on every core while the model and loader are built.
        crate::precompile::precompile(
            device,
            &format!(
                "train {} {} head {} {} nc {nc}",
                cfg.arch,
                if cfg.amp { "amp" } else { "f32" },
                cfg.head.as_str(),
                resolved.kind.as_str()
            ),
            &format!("imgsz {} batch {}", cfg.imgsz, cfg.batch),
        );
        let mut init = Rng::seed(cfg.seed);
        let mut model = Detector::from_model_config(&mconf, &mut init)?;
        // Safeguard #38: focal classification losses (MAL, VFL with vfl_gamma > 0, QFL with qfl_beta > 0) require
        // the focal bias prior b_0 = ln(0.01 / 0.99) = -4.59512 (not -11.54, which would collapse epoch-1 negative
        // gradients via p_0^gamma). Always apply to freshly initialized heads so cross-class transfers (whose class
        // bias is skipped by `transfer_from`) also start at -4.59512; same-class transfers and resumes overwrite it
        // when loading weights.
        if cfg.loss.uses_focal_bias_prior() {
            const FOCAL_BIAS_PRIOR: f32 = -4.595_12;
            for (name, p) in model.named_parameters() {
                if is_cls_head_param(&name) && name.ends_with(".out.bias") {
                    folo_nn::init::constant_(&p, FOCAL_BIAS_PRIOR)?;
                }
            }
        }
        model.set_classes(data.classes.clone())?;
        model.set_imgsz(cfg.imgsz);
        let model = place_detector(model, device)?;
        model.train();
        let ema = if cfg.ema {
            let mut shadow = Detector::new(&mconf)?;
            shadow.set_classes(data.classes.clone())?;
            shadow.set_imgsz(cfg.imgsz);
            let spe = n_train.div_ceil(cfg.batch).div_ceil(cfg.accumulate()) as u64;
            let total = cfg.epochs as u64 * spe;
            match cfg.ema_mode {
                EmaMode::Legacy => {
                    // §8.5: a fine-tune averages over a share of its optimizer steps (a resume restores the stored values).
                    let (decay, tau) = cfg.ema_params(total);
                    Some(ModelEma::with_params(place_detector(shadow, device)?, &model, decay, tau)?)
                }
                EmaMode::Power => {
                    let warmup = cfg.warmup_iters(spe);
                    let t_0 = if !cfg.transfer {
                        0.0
                    } else if warmup > 0 {
                        warmup as f64
                    } else {
                        (0.03 * total as f64).round().max(1.0)
                    };
                    Some(ModelEma::with_power(
                        place_detector(shadow, device)?,
                        &model,
                        EmaPowerConfig::new(t_0),
                    )?)
                }
            }
        } else {
            None
        };
        // The frozen teacher of §8.9, if the run has one (a new run and a resume alike load it here).
        let teacher = match &cfg.distill {
            Some(d) => {
                let (t, logs) = Teacher::load(d, &model, device, cfg.amp, opts.run_dir.as_deref())?;
                pending_logs.extend(logs);
                Some(t)
            }
            None => None,
        };

        let accumulate = cfg.accumulate();
        let (decoupled_wd, cautious_wd, wd) = cfg.resolved_wd_mode(resolved.kind, accumulate);
        if resolved.kind == OptimKind::AdamW && cautious_wd {
            return Err(Error::Config("cautious_wd is supported for SGD and MuSGD only, not AdamW".into()));
        }
        if resolved.kind != OptimKind::MuSgd && cfg.cls_lr_close_scale != 1.0 {
            return Err(Error::Config(
                "cls_lr_close_scale applies only to MuSGD (which has a separate .cls parameter group)".into(),
            ));
        }

        let std_groups = StandardGroups::from_module(&model);
        let apply_wd_mode = |mut gs: Vec<folo_nn::optim::ParamGroup>| {
            if decoupled_wd || cautious_wd {
                for g in &mut gs {
                    g.decoupled_wd = decoupled_wd;
                    g.cautious_wd = cautious_wd;
                }
            }
            gs
        };
        let apply_backbone_lr = |gs: Vec<folo_nn::optim::ParamGroup>| {
            if cfg.backbone_lr_scale == 1.0 { gs } else { split_backbone_groups(gs, cfg.backbone_lr_scale) }
        };
        let opt: Box<dyn Optimizer> =
            match resolved.kind {
                OptimKind::Sgd => Box::new(Sgd::new(apply_backbone_lr(apply_wd_mode(
                    std_groups.into_groups(resolved.lr0, resolved.momentum, wd),
                )))?),
                OptimKind::AdamW => Box::new(AdamW::new(apply_backbone_lr(std_groups.into_groups(
                    resolved.lr0,
                    resolved.momentum,
                    wd,
                )))?),
                // MODEL.md §8.2: the head's class branches (o2m and o2o) train at 3x the LR.
                OptimKind::MuSgd => Box::new(MuSgd::with_ortho_and_geo(
                    apply_backbone_lr(apply_wd_mode(std_groups.into_boosted_groups(
                        resolved.lr0,
                        resolved.momentum,
                        wd,
                        is_cls_head_param,
                        cfg.musgd.cls_lr,
                    ))),
                    resolved.musgd,
                    cfg.musgd.ortho,
                    cfg.musgd.geo,
                )?),
            };
        let nb = n_train.div_ceil(cfg.batch);
        let spe = nb.div_ceil(accumulate);
        let sched = LrSchedule::with_warmup_iters(
            if cfg.cos_lr { DecayKind::Cosine } else { DecayKind::Linear },
            cfg.epochs as u64,
            spe as u64,
            cfg.lrf,
            cfg.warmup_iters(spe as u64),
            resolved.warmup_bias_lr,
            cfg.warmup_momentum,
        )?;
        let loader = DataLoader::new(
            data.train.clone(),
            LoaderConfig {
                batch_size: cfg.batch,
                imgsz: cfg.imgsz,
                workers: cfg.workers,
                shuffle: true,
                drop_last: false,
                seed: cfg.seed,
                augment: Some(cfg.augment),
                epochs: cfg.epochs,
                prefetch_batches: 2,
                u8_images: folo_gpu::context_for(device).is_some(),
                cache: opts.cache,
            },
        )?;
        let acc = GradAccumulator::new(&model.parameters());
        let loss_cfg = LossConfig { reg_max: model.reg_max(), ..cfg.loss };

        let file = match &opts.run_dir {
            Some(dir) => {
                std::fs::create_dir_all(dir.join("weights"))
                    .map_err(|e| Error::io(dir.join("weights"), e))?;
                let p = dir.join("metrics.jsonl");
                let f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                    .map_err(|e| Error::io(&p, e))?;
                Some(std::io::BufWriter::new(f))
            }
            None => None,
        };
        let emitter = Emitter::new(opts.events, file, opts.step_interval, (cfg.epochs, nb as u64));
        let scaler = cfg.amp.then(GradScaler::new);
        Ok(Trainer {
            cfg,
            data,
            device,
            model,
            ema,
            teacher,
            opt,
            sched,
            acc,
            loader,
            loss_cfg,
            resolved,
            nb,
            accumulate,
            epoch: 0,
            best: BestState::default(),
            best_metrics: None,
            emitter,
            opts_dir: opts.run_dir,
            stop: opts.stop,
            pending_logs,
            warnings: Vec::new(),
            at_boundary: true,
            consecutive_bad: 0,
            wiou_iou_mean: 1.0,
            wiou_iou_mean_o2o: 1.0,
            extra_meta: BTreeMap::new(),
            last_saved: None,
            scaler,
            prefetched: None,
            pending_write: None,
            after_epoch: opts.after_epoch,
            auto_batch_plan,
        })
    }
}

/// Whether parameter `name` belongs to a classification head branch (v1 `head.cls.*` / `head.o2o.cls.*` or v2
/// `head.o2o.{p3,p4,p5}.cls.*`).
fn is_cls_head_param(name: &str) -> bool {
    name.starts_with("head.cls.")
        || name.starts_with("head.o2o.cls.")
        || (name.starts_with("head.o2o.") && name.contains(".cls."))
}

/// Split `backbone.*` parameters out of each optimizer group into `<group>.backbone` with
/// `base_lr * backbone_lr_scale` (preserving `depthwise` masks and all other hyperparameters).
fn split_backbone_groups(
    groups: Vec<folo_nn::optim::ParamGroup>,
    backbone_lr_scale: f64,
) -> Vec<folo_nn::optim::ParamGroup> {
    let mut out = Vec::with_capacity(groups.len() * 2);
    for mut g in groups {
        let params = std::mem::take(&mut g.params);
        let dw_all = std::mem::take(&mut g.depthwise);
        let mut rest_params = Vec::new();
        let mut rest_dw = Vec::new();
        let mut bb_params = Vec::new();
        let mut bb_dw = Vec::new();
        for (i, (name, tensor)) in params.into_iter().enumerate() {
            let dw = dw_all.get(i).copied().unwrap_or(false);
            if name.starts_with("backbone.") {
                bb_params.push((name, tensor));
                bb_dw.push(dw);
            } else {
                rest_params.push((name, tensor));
                rest_dw.push(dw);
            }
        }
        if !rest_params.is_empty() || bb_params.is_empty() {
            out.push(folo_nn::optim::ParamGroup {
                params: rest_params,
                depthwise: if rest_dw.iter().any(|&d| d) { rest_dw } else { Vec::new() },
                ..g.clone()
            });
        }
        if !bb_params.is_empty() {
            let scaled = g.base_lr * backbone_lr_scale;
            out.push(folo_nn::optim::ParamGroup {
                name: format!("{}.backbone", g.name),
                params: bb_params,
                base_lr: scaled,
                lr: scaled,
                depthwise: if bb_dw.iter().any(|&d| d) { bb_dw } else { Vec::new() },
                ..g
            });
        }
    }
    out
}
