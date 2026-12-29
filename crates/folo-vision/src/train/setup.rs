//! Building a [`Trainer`]: a new run ([`Trainer::new`]), a resumed one ([`Trainer::resume`]), and shared setup.

use std::collections::BTreeMap;
use std::path::Path;

use folo_api::LogLevel;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::{DataLoader, Letterbox, LetterboxOptions, LoaderConfig, VfmStore};
use folo_nn::io::{BestState, ModelConfig, ModelFile, Source};
use folo_nn::optim::{AdamW, GradAccumulator, MuSgd, OptimKind, Optimizer, ParamGroup, Sgd, StandardGroups};
use folo_nn::{
    DEFAULT_ONE_CYCLE_DIV_FACTOR, DEFAULT_ONE_CYCLE_PCT_START, EmaMode, EmaPowerConfig, EmaState, GradScaler,
    LrSchedule, ModelEma, Module,
};

use super::events::Emitter;
use super::teacher::Teacher;
use super::{
    AMP_KEY, AutoBatchPlan, CLOSE_MOSAIC_KEY, LrScheduleKind, NONFINITE_STREAK_KEY, ResolvedOptim,
    ResumeOverrides, SHORT_RUN_STEPS, TRAIN_IMAGES_KEY, TrainConfig, TrainData, TrainOptions, Trainer,
    WIOU_IOU_MEAN_KEY, WIOU_IOU_MEAN_O2O_KEY, amp_support, can_place, f32_decimal, place_detector,
    resolve_device,
};
use crate::error::{Error, Result};
use crate::loss::LossConfig;
use crate::model::{Detector, HeadMode};

/// The closing epochs a resumed run keeps: [`CLOSE_MOSAIC_KEY`] of its `folo.train`, or `min(close_mosaic, epochs)`.
pub fn resumed_close_mosaic(train: &serde_json::Value, cfg: &TrainConfig) -> u32 {
    train
        .get(CLOSE_MOSAIC_KEY)
        .and_then(|v| v.as_u64())
        .map_or(cfg.augment.close_mosaic, |n| u32::try_from(n).unwrap_or(u32::MAX))
        .min(cfg.epochs)
}

/// Warnings for a run too short to learn from or whose warmup exceeds half of the run.
pub fn schedule_warnings(
    cfg: &TrainConfig,
    sched: &LrSchedule,
    train_images: usize,
    from_scratch: bool,
) -> Vec<String> {
    let (c, total) = (sched.contract(), sched.total_iters());
    let (warmup, spe) = (c.warmup_iters, c.steps_per_epoch);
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
            cfg.epochs, SHORT_RUN_STEPS.div_ceil(spe.max(1)),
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

fn validate_setup(cfg: &TrainConfig, data: &TrainData, opts: &TrainOptions) -> Result<()> {
    // TrainConfig::validate can already initialize a GPU and test model placement.
    if let Some(swarm) = &opts.swarm {
        swarm.validate(cfg, data.train.len())?;
    }
    cfg.validate()
}

// Normalize the mean box area by the finest grid cell. Only use
// training annotations, without decoding images or changing the sampler.
fn tiny_box_area(train: &dyn folo_data::Dataset, imgsz: u32, stride: u32) -> Option<f64> {
    let opts = LetterboxOptions::default();
    let (mut sum, mut count) = (0.0, 0usize);
    for i in 0..train.len() {
        // Datasets without image headers use square normalized coordinates.
        let resized = match train.image_size(i) {
            Some((w, h)) if w > 0 && h > 0 => Letterbox::compute(w, h, imgsz, imgsz, &opts).resized,
            _ => [imgsz; 2],
        };
        let [width, height] = resized.map(|v| f64::from(v) / f64::from(stride));
        for b in train.boxes(i) {
            let area = (f64::from(b.w) * width) * (f64::from(b.h) * height);
            if area.is_finite() && area > 0.0 {
                sum += area;
                count += 1;
            }
        }
    }
    (count > 0 && sum <= count as f64).then_some(sum / count as f64)
}

// A cell center offset uniform on [-1/2, 1/2] adds 1/12 to the mean
// squared distance from center to edge. Match this RMS in stride units,
// so each coarser level initially spans a correspondingly larger object.
fn init_tiny_boxes(model: &Detector, area: f64) -> Result<()> {
    let bins = model.reg_max();
    let mean = (area * 0.25 + 1.0 / 12.0).sqrt().min((bins - 1) as f64 * 0.5);
    // The maximum-entropy distribution with a fixed mean on these bins
    // has p(k) proportional to q^k. Solve for q on the finite bin support.
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..48 {
        let q = (lo + hi) * 0.5;
        if (0..bins).rev().fold(0.0, |acc, k| acc * q + (k as f64 - mean)) > 0.0 {
            hi = q;
        } else {
            lo = q;
        }
    }
    let slope = ((lo + hi) * 0.5).ln();
    let logits = (0..4 * bins)
        .map(|k| (f64::from(folo_nn::init::BOX_BIAS_PRIOR) + slope * (k % bins) as f64) as f32)
        .collect();
    let src = folo_core::Tensor::from_vec(logits, [4 * bins])?;
    let _guard = folo_core::no_grad();
    for i in 0..model.strides().len() {
        let (main, extra) = match model {
            Detector::V1(m) => {
                (&m.head.levels[i].box_branch.out, m.head.o2o.as_ref().map(|lv| &lv[i].box_branch.out))
            }
            Detector::V2(m) => (&m.head.levels[i].box_branch.out, None),
        };
        for proj in std::iter::once(main).chain(extra) {
            if let Some(bias) = &proj.bias {
                bias.copy_from(&src)?;
            }
        }
    }
    Ok(())
}

impl Trainer {
    /// A new run of `cfg` on `data`.
    pub fn new(cfg: TrainConfig, data: TrainData, opts: TrainOptions) -> Result<Self> {
        let weights = opts.weights.clone();
        let mut cfg = TrainConfig { transfer: weights.is_some(), ..cfg };
        validate_setup(&cfg, &data, &opts)?;
        let opened =
            weights.as_ref().map(|w| Ok::<_, Error>((w.clone(), ModelFile::open(w)?))).transpose()?;
        if let Some((_, file)) = &opened {
            let src = &file.metadata().config;
            cfg.dfl_margin.get_or_insert(src.dfl_margin);
            if src.compact_box && super::auto_batch::parse_arch(&cfg.arch)? == (false, "n") {
                cfg.compact_box.get_or_insert(true);
            }
            if let Some(w) = src.cls_channels
                && !cfg.is_v2()
                && !src.is_v2()
                && src.scale == cfg.scale()?
            {
                let nc = data.classes.len().max(1);
                let c_p3 = crate::model::Scaling::of(&ModelConfig::new(cfg.scale()?, nc)?).ch(256);
                if w != crate::model::head::Detect::cls_width(c_p3, nc, None) {
                    cfg.cls_channels.get_or_insert(w);
                }
            }
        }
        let transfer_mc = opened.as_ref().and_then(|(_, file)| {
            let (src, scale) = (&file.metadata().config, cfg.scale().ok()?);
            if cfg.is_v2() != src.is_v2() || src.scale != scale {
                return None;
            }
            let nc = data.classes.len();
            let mut mc = if src.is_v2() {
                let mut mc = ModelConfig {
                    iou_head: src.iou_head,
                    spd_stem: src.spd_stem,
                    plus: src.plus,
                    fullpad: src.fullpad,
                    fdr_loops: src.fdr_loops,
                    mhc_neck: src.mhc_neck,
                    wide_p5: src.wide_p5,
                    spatial_pe: src.spatial_pe,
                    area_attn: src.area_attn,
                    aifi_layers: src.aifi_layers,
                    fdr_cls_ctx: src.fdr_cls_ctx,
                    fdr_edge_sample: src.fdr_edge_sample,
                    vit_backbone: src.vit_backbone.clone(),
                    sparse_refine_k: src.sparse_refine_k,
                    sparse_refine_layers: src.sparse_refine_layers,
                    ..ModelConfig::new_v2_spec(scale, nc, src.spec).ok()?
                };
                apply_v2_overrides(&cfg, &mut mc);
                mc
            } else {
                ModelConfig::new(scale, nc).ok()?
            };
            mc.head = cfg.head.as_str().into();
            // Folding uses running_var + epsilon, so copying the tensors alone can change predictions.
            mc.bn_eps = src.bn_eps;
            Some(mc)
        });
        let mut t = Self::build(cfg, data, opts, None, transfer_mc.as_ref())?;
        t.warnings = schedule_warnings(&t.cfg, &t.sched, t.schedule_images(), weights.is_none());
        if let Some((w, file)) = opened {
            let (report, class_report) = t.model.transfer_from_with_options(
                &file,
                t.cfg.transfer_load_ema,
                t.cfg.transfer_match_classes,
            )?;
            if t.cfg.gauge_norm {
                let gn = super::gauge::apply_floor_gauge_norm(&t.model)?;
                let rep = if gn.rep_layers_visited > 0 {
                    format!(" ({}/{} WS-QARepConv3x3)", gn.rep_layers_rescaled, gn.rep_layers_visited)
                } else {
                    String::new()
                };
                t.pending_logs.push((
                    LogLevel::Info,
                    format!(
                        "floor gauge norm: rescaled {}/{} channels across {}/{} Conv+BN layers{rep}",
                        gn.channels_rescaled, gn.total_channels, gn.layers_rescaled, gn.layers_visited
                    ),
                ));
            }
            if let Some(ema) = &mut t.ema {
                ema.reset(&t.model)?;
            }
            let (sliced, total) =
                (class_report.map_or(0, |cr| cr.tensors_sliced), t.model.named_tensors().len());
            let kept = total.saturating_sub(report.loaded.len()).saturating_sub(sliced);
            let unused = report.skipped.len().saturating_sub(sliced);
            let src_note = if report.source == Source::Ema { " (EMA)" } else { "" };
            let mut line = format!(
                "transferred {} of {total} tensors{src_note} from {}",
                report.loaded.len(),
                folo_api::json::path(&w)
            );
            if sliced > 0 {
                line.push_str(&format!(
                    "; partially transferred {sliced} classification output tensors by class name"
                ));
            }
            if kept > 0 {
                line.push_str(&format!("; the other {kept} keep their fresh initialisation"));
                if unused > 0 {
                    line.push_str(&format!(
                        " ({unused} of the file's tensors were not used: another shape, such as the class outputs of \
                         another class list, or not part of this model)"
                    ));
                }
            }
            t.pending_logs.push((LogLevel::Info, line));
            if let Some(cr) = class_report
                && (cr.tensors_sliced > 0 || file.metadata().classes != t.model.classes())
            {
                let suffix = if cr.tensors_sliced > 0 {
                    format!(" across {} classification output tensors", cr.tensors_sliced)
                } else {
                    "; classification output tensors keep their fresh initialisation".into()
                };
                t.pending_logs.push((
                    LogLevel::Info,
                    format!(
                        "matched {} of {} classes by name{suffix}",
                        cr.matched_classes, cr.target_classes
                    ),
                ));
            }
        }
        Ok(t)
    }

    /// Continue the run a checkpoint (`last.folo` or `best.folo`) belongs to, with its stored config (`folo.train`).
    pub fn resume(
        checkpoint: impl AsRef<Path>,
        data: TrainData,
        opts: TrainOptions,
        overrides: ResumeOverrides,
    ) -> Result<Self> {
        let (path, shown) = (checkpoint.as_ref(), folo_api::json::path(checkpoint.as_ref()));
        let file = ModelFile::open(path)?;
        let c = file
            .checkpoint()
            .ok_or_else(|| Error::Config(format!("{shown} is a weights file, not a training checkpoint")))?;
        let mut cfg: TrainConfig = serde_json::from_value(c.train.clone())
            .map_err(|e| Error::Config(format!("{shown}: folo.train is not a TrainConfig: {e}")))?;
        super::swarm::check_resume(&c.train, opts.swarm.as_ref().map_or(1, |s| s.size()))?;
        cfg.workers = overrides.workers.unwrap_or(cfg.workers);
        cfg.device = overrides.device.unwrap_or(cfg.device);
        cfg.data_format = overrides.data_format.unwrap_or(cfg.data_format);
        let distill_override = overrides.distill.is_some();
        cfg.distill = overrides.distill.or(cfg.distill);
        cfg.augment.close_mosaic_fixed = Some(resumed_close_mosaic(&c.train, &cfg));
        if let Some(n) = c.train.get(TRAIN_IMAGES_KEY).and_then(|v| v.as_u64())
            && n != data.train.len() as u64
        {
            return Err(Error::Dataset(format!(
                "the checkpoint was trained on {n} training images, the dataset has {}; resume on the dataset the run started with",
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
        validate_setup(&cfg, &data, &opts)?;
        let mut t = Self::build(cfg, data, opts, Some(&c.train), Some(&file.metadata().config))?;
        let ema = t.ema.as_mut().map(|e| e as &mut dyn EmaState);
        let r = file.resume_with_extras(
            &t.model,
            t.distill_adapters.as_ref().map(|a| a as &dyn Module),
            t.aux_head.as_ref().map(|a| a as &dyn Module),
            t.opt.as_mut(),
            ema,
            Some(t.data.classes.clone()),
            distill_override,
        )?;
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
                "the checkpoint's schedule ({} epochs of {} steps) does not match this dataset ({} of {}); resume on the dataset the run started with",
                got.epochs, got.steps_per_epoch, want.epochs, want.steps_per_epoch
            )));
        }
        t.sched = r.schedule;
        t.warnings = schedule_warnings(&t.cfg, &t.sched, t.schedule_images(), false);
        let extra = &file.metadata().extra;
        if t.scaler.is_some() {
            let v = extra.get(AMP_KEY).ok_or_else(|| {
                Error::Config(format!(
                    "{}: a mixed-precision run's checkpoint without {AMP_KEY}",
                    path.display()
                ))
            })?;
            t.scaler = Some(GradScaler::from_json(v)?);
        }
        t.epoch = u32::try_from(r.epoch).map_err(|_| Error::Config("folo.epoch out of range".into()))?;
        t.best = r.best;
        t.extra_meta = extra.clone();
        [AMP_KEY, WIOU_IOU_MEAN_KEY, WIOU_IOU_MEAN_O2O_KEY].into_iter().for_each(|k| {
            t.extra_meta.remove(k);
        });
        let parse_pos = |k: &str, def: f32| -> Result<f32> {
            let Some(v) = extra.get(k) else { return Ok(def) };
            let p: f32 = v.parse().map_err(|_| Error::Config(format!("{k} `{v}` is not a number")))?;
            if p.is_finite() && p > 0.0 {
                Ok(p)
            } else {
                Err(Error::Config(format!("{k} `{v}` must be finite and > 0")))
            }
        };
        t.wiou_iou_mean = parse_pos(WIOU_IOU_MEAN_KEY, 1.0)?;
        t.wiou_iou_mean_o2o = parse_pos(WIOU_IOU_MEAN_O2O_KEY, t.wiou_iou_mean)?;
        t.last_saved = Some((path.to_path_buf(), t.epoch));
        t.consecutive_bad = extra
            .get(NONFINITE_STREAK_KEY)
            .map(|v| {
                v.parse().map_err(|_| Error::Config(format!("{NONFINITE_STREAK_KEY} `{v}` is not a count")))
            })
            .transpose()?
            .unwrap_or(0);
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
            format!("resumed from {shown} after epoch {} (optimizer step {})", t.epoch, t.sched.step()),
        ));
        Ok(t)
    }

    fn build(
        mut cfg: TrainConfig,
        data: TrainData,
        opts: TrainOptions,
        resume_train: Option<&serde_json::Value>,
        resume_mconf: Option<&ModelConfig>,
    ) -> Result<Self> {
        let is_resume = resume_train.is_some();
        let (n_train, nc) = (data.train.len(), data.classes.len());
        if nc == 0 || n_train == 0 || data.train.class_names().len() > nc {
            return Err(Error::Dataset(if nc == 0 {
                "the dataset has no classes".into()
            } else if n_train == 0 {
                "the dataset has no training images".into()
            } else {
                format!(
                    "the training split names {} classes but the run has {nc}",
                    data.train.class_names().len()
                )
            }));
        }
        let mut pending_logs = Vec::new();
        let (close, close_eff) = (cfg.augment.close_mosaic, cfg.augment.close_mosaic_epochs(cfg.epochs));
        if cfg.augment.mosaic > 0.0 && cfg.augment.close_mosaic_fixed.is_none() && close > close_eff {
            pending_logs.push((
                LogLevel::Info,
                format!("close_mosaic {close} is more than half of the {} epochs: mosaic closes for the last {close_eff} instead", cfg.epochs),
            ));
        }
        let mut device = resolve_device(&cfg.device)?;
        if !device.is_cpu()
            && cfg.device.trim().eq_ignore_ascii_case("auto")
            && let Err(e) = can_place(device)
        {
            pending_logs.push((LogLevel::Warn, format!("{e}; training on the CPU")));
            device = Device::Cpu;
        }
        if cfg.amp {
            amp_support(device)?;
        }

        let mut mconf = match resume_mconf {
            Some(mc) => mc.clone(),
            None => {
                let mut mc = if cfg.is_v2() {
                    ModelConfig::new_v2(cfg.scale()?, nc)?
                } else {
                    ModelConfig::new(cfg.scale()?, nc)?
                };
                mc.head = cfg.head.as_str().into();
                if cfg.is_v2() {
                    apply_v2_overrides(&cfg, &mut mc);
                }
                mc
            }
        };
        if !is_resume {
            mconf.dfl_margin = cfg.dfl_margin.unwrap_or_default();
            mconf.compact_box = cfg.compact_box.unwrap_or_default();
            mconf.cls_channels = cfg.cls_channels;
        }
        let vfm_store = cfg
            .distill
            .as_ref()
            .filter(|d| d.has_vfm())
            .map(|d| -> Result<_> {
                let spec = d.vfm_dir.as_deref().expect("validated vfm_dir");
                let store = std::sync::Arc::new(VfmStore::open_spec(spec)?);
                let matched = (0..n_train)
                    .filter(|&i| data.train.image_path(i).and_then(|p| store.lookup_path(p)).is_some())
                    .count();
                let gains = d.vfm_gains().into_iter().filter(|&(_, gain)| gain > 0.0)
                    .map(|(name, gain)| format!("{name} {gain}")).collect::<Vec<_>>().join(", ");
                pending_logs.push((
                    LogLevel::Info,
                    format!(
                        "VFM dense feature distillation: {spec} ({}x{}x{}, {} records, matched {matched}/{n_train} training images), {gains}",
                        store.grid_h(), store.grid_w(), store.channels(), store.len(),
                    ),
                ));
                if matched == 0 {
                    pending_logs.push((
                        LogLevel::Warn,
                        "VFM store matched 0 training images; VFM distillation loss will stay 0 (check filenames in meta.json)".into(),
                    ));
                }
                Ok(store)
            })
            .transpose()?;
        if cfg.loss.pseudo_weight_gamma > 0.0 || cfg.loss.pseudo_ignore_below > 0.0 {
            super::epoch::log_soft_scores(
                data.train.as_ref(),
                cfg.loss.pseudo_weight_gamma,
                cfg.loss.pseudo_ignore_below,
                &mut pending_logs,
            );
        }
        let auto_batch_plan = (!is_resume && cfg.auto_batch)
            .then(|| {
                apply_auto_batch(
                    &mut cfg,
                    &mconf,
                    device,
                    n_train,
                    nc,
                    vfm_store.as_ref().map(|s| s.channels()),
                    &mut pending_logs,
                )
            })
            .transpose()?
            .flatten();

        // Old checkpoints counted every class. Keep their order even if the two schedules
        // happen to round to the same number of optimizer steps.
        let saved_len = resume_train.and_then(|train| train.get(super::RFS_POSITIVE_EPOCH_LEN));
        let rfs_positives_only = cfg.repeat_factor_t > 0.0
            && cfg.loss.pseudo_ignore_below > 0.0
            && (!is_resume || saved_len.is_some());
        let loader = DataLoader::new_with_rfs_ignore_below(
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
                multi_scale: cfg.multi_scale,
                multi_scale_interval: cfg.multi_scale_interval,
                repeat_factor_t: cfg.repeat_factor_t,
                vfm: vfm_store.clone(),
                vfm_p3: cfg.distill.as_ref().is_some_and(|d| d.has_vfm_p3()),
                vfm_p4: cfg.distill.as_ref().is_some_and(|d| d.has_vfm_p4()),
            },
            if rfs_positives_only { cfg.loss.pseudo_ignore_below } else { 0.0 },
        )?;
        let epoch_samples = loader.epoch_len();
        if let Some(saved) = saved_len {
            let expected = saved.as_u64().filter(|_| rfs_positives_only).ok_or_else(|| {
                Error::Config(format!("invalid folo.train.{}", super::RFS_POSITIVE_EPOCH_LEN))
            })?;
            if expected != epoch_samples as u64 {
                return Err(Error::Dataset(format!(
                    "the checkpoint used {expected} repeat-factor samples per epoch, got {epoch_samples}. Resume with the original labels and scores"
                )));
            }
        }
        let (local, largest) = match &opts.swarm {
            Some(s) => {
                let local = s.images(epoch_samples);
                pending_logs.push((LogLevel::Info, format!(
                    "swarm worker {} of {}: {local} of {epoch_samples} training images per epoch, batch {} per GPU",
                    s.rank() + 1, s.size(), cfg.batch,
                )));
                (local, epoch_samples.div_ceil(s.size()))
            }
            None => (epoch_samples, epoch_samples),
        };
        let resolved = cfg.resolve_optimizer(largest, nc);
        let pre_tag = format!(
            "train {} {} head {} {} nc {nc}",
            cfg.arch,
            if cfg.amp { "amp" } else { "f32" },
            cfg.head.as_str(),
            resolved.kind.as_str()
        );
        crate::precompile::precompile(device, &pre_tag, &format!("imgsz {} batch {}", cfg.imgsz, cfg.batch));
        let mut model = Detector::from_model_config(&mconf, &mut Rng::seed(cfg.seed))?;
        if cfg.tiny_box_prior && !is_resume && !cfg.transfer {
            let stride = model.strides()[0];
            let message = if let Some(area) = tiny_box_area(data.train.as_ref(), cfg.imgsz, stride) {
                init_tiny_boxes(&model, area)?;
                format!(
                    "tiny box prior applied for a mean training box area of {:.2} px² at stride {stride}",
                    area * f64::from(stride).powi(2)
                )
            } else {
                format!(
                    "kept uniform box priors because the mean box area exceeds one stride-{stride} cell or no usable boxes were found"
                )
            };
            pending_logs.push((LogLevel::Info, message));
        }
        if cfg.loss.uses_focal_bias_prior() {
            for (name, p) in model.named_parameters() {
                if is_cls_head_param(&name) && name.ends_with(".out.bias") {
                    folo_nn::init::constant_(&p, -4.595_12)?;
                }
            }
        }
        model.set_classes(data.classes.clone())?;
        model.set_imgsz(cfg.imgsz);
        let model = place_detector(model, device)?;
        model.train();

        let (accumulate, nb) = (cfg.accumulate(), local.div_ceil(cfg.batch));
        debug_assert!(opts.swarm.is_some() || nb == loader.batches_per_epoch());
        let spe = largest.div_ceil(cfg.batch).div_ceil(accumulate) as u64;
        let ema = cfg.ema.then(|| build_ema(&cfg, &mconf, &model, &data.classes, device, spe)).transpose()?;
        let teacher = cfg
            .distill
            .as_ref()
            .filter(|d| d.has_teacher())
            .map(|d| {
                Teacher::load(d, &model, device, cfg.amp, cfg.multi_scale > 0.0, opts.run_dir.as_deref())
            })
            .transpose()?
            .map(|(t, logs)| {
                pending_logs.extend(logs);
                t
            });
        let mut distill_adapters = cfg
            .distill
            .as_ref()
            .map(|d| {
                let cwd_ch = teacher
                    .as_ref()
                    .filter(|_| d.cwd_gain > 0.0)
                    .map(|t| (model.neck_channels(), t.primary_neck_channels()));
                let cross_ch = teacher
                    .as_ref()
                    .filter(|_| d.cross_kd_gain > 0.0)
                    .and_then(|t| t.primary_v2_head_widths().map(|tw| (model.cross_kd_widths(), tw)));
                let neck = model.neck_channels();
                let level = |active, ch| vfm_store.as_ref().filter(|_| active).map(|s| (ch, s.channels()));
                let vfm = [
                    level(d.has_vfm_p3(), neck[0]),
                    level(d.has_vfm_p4(), neck[1]),
                    level(d.has_vfm_p5(), neck[2]),
                ];
                crate::loss::distill::DistillAdapters::from_seed_with_vfm_pyramid(
                    cwd_ch, cross_ch, vfm, cfg.seed,
                )
            })
            .transpose()?
            .flatten();
        if let Some(ad) = &mut distill_adapters {
            ad.to_device(device)?;
        }
        let mut aux_head = (cfg.aux_head_gain > 0.0)
            .then(|| -> Result<_> {
                let mal = model.as_v2().is_some_and(|v2| v2.config().mal_bias_prior)
                    || cfg.loss.uses_focal_bias_prior();
                Ok(super::AuxBackboneHead::from_model_config(&mconf, mal, cfg.seed)?)
            })
            .transpose()?;
        if let Some(aux) = &mut aux_head {
            aux.to_device(device)?;
            aux.train();
        }
        let opt = build_optimizer(
            &cfg,
            resolved,
            accumulate,
            &model,
            distill_adapters.as_ref(),
            aux_head.as_ref(),
        )?;
        let sched = build_schedule(&cfg, resolved, spe)?;
        let mut acc_params = model.parameters();
        for extra in
            [distill_adapters.as_ref().map(|a| a as &dyn Module), aux_head.as_ref().map(|a| a as &dyn Module)]
                .into_iter()
                .flatten()
        {
            acc_params.extend(extra.parameters());
        }
        let acc = GradAccumulator::new(&acc_params);
        let loss_cfg = LossConfig { reg_max: model.reg_max(), ..cfg.loss };
        let file = opts
            .run_dir
            .as_ref()
            .map(|dir| {
                std::fs::create_dir_all(dir.join("weights"))
                    .map_err(|e| Error::io(dir.join("weights"), e))?;
                let p = dir.join("metrics.jsonl");
                let f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&p)
                    .map_err(|e| Error::io(&p, e))?;
                Ok::<_, Error>(std::io::BufWriter::new(f))
            })
            .transpose()?;
        let emitter = Emitter::new(opts.events, file, opts.step_interval, (cfg.epochs, nb as u64));
        let scaler = cfg.amp.then(GradScaler::new);
        Ok(Trainer {
            swarm: opts.swarm,
            cfg,
            data,
            device,
            model,
            ema,
            teacher,
            distill_adapters,
            aux_head,
            opt,
            sched,
            acc,
            loader,
            rfs_positives_only,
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

fn apply_v2_overrides(cfg: &TrainConfig, mc: &mut ModelConfig) {
    mc.plus = cfg.v2_plus.or(mc.plus);
    mc.iou_head = cfg.v2_iou_head.or(mc.iou_head);
    mc.spd_stem = cfg.v2_spd_stem.or(mc.spd_stem);
    mc.fullpad = cfg.v2_fullpad.or(mc.fullpad);
    for (src, dst) in [
        (cfg.v2_mhc_neck, &mut mc.mhc_neck),
        (cfg.v2_wide_p5, &mut mc.wide_p5),
        (cfg.v2_spatial_pe, &mut mc.spatial_pe),
        (cfg.v2_area_attn, &mut mc.area_attn),
        (cfg.v2_fdr_cls_ctx, &mut mc.fdr_cls_ctx),
        (cfg.v2_fdr_edge_sample, &mut mc.fdr_edge_sample),
    ] {
        if let Some(flag) = src {
            *dst = flag.then_some(true);
        }
    }
    for (src, dst) in [
        (cfg.v2_fdr_loops, &mut mc.fdr_loops),
        (cfg.v2_aifi_layers, &mut mc.aifi_layers),
        (cfg.v2_sparse_refine_k, &mut mc.sparse_refine_k),
        (cfg.v2_sparse_refine_layers, &mut mc.sparse_refine_layers),
    ] {
        if let Some(n) = src {
            *dst = (n > 0).then_some(n as u32);
        }
    }
    if let Some(vit) = &cfg.v2_vit_backbone {
        mc.vit_backbone = Some(vit.clone());
    }
    if cfg.v2_sparse_refine_k == Some(0) {
        mc.sparse_refine_layers = None;
    }
    if let Some((_, _, m)) =
        folo_nn::io::scale_row_v2_spec_wide(&mc.scale, mc.spec, mc.wide_p5.unwrap_or(false))
    {
        mc.max_channels = m;
    }
    if cfg.loss.uses_focal_bias_prior() {
        mc.mal_bias_prior = Some(true);
    }
}

fn build_schedule(cfg: &TrainConfig, resolved: ResolvedOptim, spe: u64) -> Result<LrSchedule> {
    let kind = cfg.effective_lr_schedule();
    let warmup = cfg.warmup_iters(spe);
    let sched = LrSchedule::with_warmup_iters(
        kind.into_decay_kind(),
        cfg.epochs as u64,
        spe,
        cfg.lrf,
        warmup,
        resolved.warmup_bias_lr,
        cfg.warmup_momentum,
    )?;
    Ok(match kind {
        LrScheduleKind::Linear | LrScheduleKind::Cosine => sched,
        LrScheduleKind::Wsd => sched.with_wsd(f32_decimal(cfg.wsd_decay_fraction), cfg.wsd_tail.into_nn())?,
        LrScheduleKind::OneCycle => {
            sched.with_one_cycle(DEFAULT_ONE_CYCLE_PCT_START, DEFAULT_ONE_CYCLE_DIV_FACTOR)?
        }
        LrScheduleKind::CosineRestarts => {
            let total = (cfg.epochs as u64).saturating_mul(spe);
            let cycles = cfg.restarts_cycles.max(1) as u64;
            let period = total.saturating_sub(warmup).max(1).div_ceil(cycles).max(1);
            sched.with_restarts(period, 1)?
        }
    })
}

fn apply_auto_batch(
    cfg: &mut TrainConfig,
    mconf: &ModelConfig,
    device: Device,
    n_train: usize,
    nc: usize,
    vfm_channels: Option<usize>,
    pending_logs: &mut Vec<(LogLevel, String)>,
) -> Result<Option<AutoBatchPlan>> {
    let Some(ctx) = folo_gpu::context_for(device) else {
        pending_logs.push((
            LogLevel::Info,
            format!(
                "auto_batch enabled, but training on {device} (no folo-gpu VRAM budget); keeping batch {}",
                cfg.batch
            ),
        ));
        return Ok(None);
    };
    let mut cross_kd_teacher_config = None;
    let (t_arch, t_head, t_params, t_cfg) = match &cfg.distill {
        Some(d) if d.has_teacher() => {
            let paths = super::resolve_teachers(&d.teacher)?;
            d.normalized_teacher_weights(paths.len())?;
            let mut best: Option<(usize, ModelConfig)> = None;
            let mut total_params = 0usize;
            for (index, p) in paths.iter().enumerate() {
                let file = ModelFile::open(p)?;
                let tc = file.metadata().config.clone();
                // The ordinary forward uses the largest teacher as a proxy. CrossKD always uses teacher 0.
                if index == 0 && paths.len() > 1 && d.cross_kd_gain > 0.0 {
                    cross_kd_teacher_config = Some(tc.clone());
                }
                let params: usize = file
                    .names(folo_nn::io::Namespace::Model)
                    .into_iter()
                    .filter_map(|n| file.info(n))
                    .map(|i| i.shape.iter().product::<usize>())
                    .sum();
                total_params = total_params.saturating_add(params);
                if best.as_ref().is_none_or(|(bp, _)| params > *bp) {
                    best = Some((params, tc));
                }
            }
            let tc = best.expect("at least one teacher").1;
            let head = if tc.has_o2o() { HeadMode::O2o } else { HeadMode::O2m };
            let extra_params = (paths.len() > 1).then_some(total_params);
            (Some(format!("{}-{}", tc.family, tc.scale)), Some(head), extra_params, Some(tc))
        }
        _ => (None, None, None, None),
    };
    let orig_wd = cfg.resolved_wd_mode(cfg.resolve_optimizer(n_train, nc).kind, cfg.accumulate()).2;
    let vfm_p5_ch = cfg.distill.as_ref().filter(|d| d.has_vfm_p5()).and(vfm_channels);
    let vfm_p4_ch = cfg.distill.as_ref().filter(|d| d.has_vfm_p4()).and(vfm_channels);
    let mut req = super::AutoBatchRequest::from_train_config(cfg, nc, n_train, t_arch, t_head, t_params)?
        .with_model_config(mconf.clone())
        .with_distill_vfm_channels(vfm_p5_ch)
        .with_distill_vfm_p4_channels(vfm_p4_ch)
        .with_distill_vfm_p3_channels(cfg.distill.as_ref().filter(|d| d.has_vfm_p3()).and(vfm_channels))
        .with_distill_vfm_rel_channels(cfg.distill.as_ref().filter(|d| d.has_vfm_rel()).and(vfm_channels));
    if let Some(tc) = t_cfg {
        req = req.with_teacher_config(tc);
    }
    req.cross_kd_teacher_config = cross_kd_teacher_config;
    let plan = super::auto_batch_plan(&req, &ctx.memory_budget())?;
    config_error_if!(
        !plan.fits,
        "auto_batch: cannot fit training on {device}: {}; enable --amp, lower --imgsz, or choose a smaller model scale",
        plan.summary_line()
    );
    if plan.needs_reclaim {
        ctx.release_memory().map_err(|e| Error::Core(e.into()))?;
    }
    (cfg.batch, cfg.nbs, cfg.val_batch) = (plan.chosen_batch, plan.nominal_batch, plan.chosen_val_batch);
    let post_kind = cfg.resolve_optimizer(n_train, nc).kind;
    if cfg.wd_eff.is_none() && (cfg.resolved_wd_mode(post_kind, plan.grad_accum).2 - orig_wd).abs() > 1e-12 {
        cfg.wd_eff = Some(orig_wd);
    }
    pending_logs.push((LogLevel::Info, plan.summary_line()));
    Ok(Some(plan))
}

fn build_ema(
    cfg: &TrainConfig,
    mconf: &ModelConfig,
    model: &Detector,
    classes: &[String],
    device: Device,
    spe: u64,
) -> Result<ModelEma<Detector>> {
    let mut shadow = Detector::new(mconf)?;
    shadow.set_classes(classes.to_vec())?;
    shadow.set_imgsz(cfg.imgsz);
    let (shadow, total) = (place_detector(shadow, device)?, cfg.epochs as u64 * spe);
    Ok(match cfg.ema_mode {
        EmaMode::Legacy => {
            let (d, tau) = cfg.ema_params(total);
            ModelEma::with_params(shadow, model, d, tau)?
        }
        EmaMode::Power => {
            let w = cfg.warmup_iters(spe);
            let t0 = if !cfg.transfer {
                0.0
            } else if w > 0 {
                w as f64
            } else {
                (0.03 * total as f64).round().max(1.0)
            };
            ModelEma::with_power(shadow, model, EmaPowerConfig::new(t0))?
        }
    })
}

fn build_optimizer(
    cfg: &TrainConfig,
    resolved: ResolvedOptim,
    accumulate: usize,
    model: &Detector,
    adapters: Option<&crate::loss::distill::DistillAdapters>,
    aux_head: Option<&super::AuxBackboneHead>,
) -> Result<Box<dyn Optimizer>> {
    let (decoupled, cautious, wd) = cfg.resolved_wd_mode(resolved.kind, accumulate);
    config_error_if!(
        resolved.kind == OptimKind::AdamW && cautious,
        "cautious_wd is supported for SGD and MuSGD only, not AdamW"
    );
    config_error_if!(
        resolved.kind != OptimKind::MuSgd && cfg.cls_lr_close_scale != 1.0,
        "cls_lr_close_scale applies only to MuSGD (which has a separate .cls parameter group)"
    );
    let mut sg = StandardGroups::from_module(model);
    for extra in
        [adapters.map(|a| a as &dyn Module), aux_head.map(|a| a as &dyn Module)].into_iter().flatten()
    {
        let eg = StandardGroups::from_module(extra);
        sg.decay.extend(eg.decay);
        sg.bn.extend(eg.bn);
        sg.bias.extend(eg.bias);
        sg.depthwise.extend(eg.depthwise);
    }
    let mut groups = match resolved.kind {
        OptimKind::MuSgd => {
            sg.into_boosted_groups(resolved.lr0, resolved.momentum, wd, is_cls_head_param, cfg.musgd.cls_lr)
        }
        _ => sg.into_groups(resolved.lr0, resolved.momentum, wd),
    };
    if resolved.kind != OptimKind::AdamW && (decoupled || cautious) {
        groups.iter_mut().for_each(|g| (g.decoupled_wd, g.cautious_wd) = (decoupled, cautious));
    }
    if resolved.kind == OptimKind::MuSgd && cfg.musgd.cautious {
        groups.iter_mut().for_each(|g| g.cautious = true);
    }
    if cfg.backbone_lr_scale != 1.0 {
        groups = split_backbone_groups(groups, cfg.backbone_lr_scale);
    }
    Ok(match resolved.kind {
        OptimKind::Sgd => Box::new(Sgd::new(groups)?),
        OptimKind::AdamW => Box::new(AdamW::new(groups)?),
        OptimKind::MuSgd => {
            let mut opt = MuSgd::with_ortho_and_geo(groups, resolved.musgd, cfg.musgd.ortho, cfg.musgd.geo)?;
            if let Some(beta2) = cfg.musgd.normuon_beta2 {
                opt = opt.with_normuon(beta2)?;
            }
            Box::new(opt)
        }
    })
}

fn is_cls_head_param(name: &str) -> bool {
    name.starts_with("head.cls.")
        || name.starts_with("head.o2o.cls.")
        || (name.starts_with("head.o2o.") && name.contains(".cls."))
        || name.starts_with("aux_head.cls.")
}

fn split_backbone_groups(groups: Vec<ParamGroup>, scale: f64) -> Vec<ParamGroup> {
    let mut out = Vec::with_capacity(groups.len() * 2);
    let mask = |dw: Vec<bool>| if dw.iter().any(|&d| d) { dw } else { Vec::new() };
    for mut g in groups {
        let (params, dw_all) = (std::mem::take(&mut g.params), std::mem::take(&mut g.depthwise));
        let (mut rp, mut rdw, mut bp, mut bdw) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, (n, t)) in params.into_iter().enumerate() {
            let dw = dw_all.get(i).copied().unwrap_or(false);
            if n.starts_with("backbone.") {
                bp.push((n, t));
                bdw.push(dw);
            } else {
                rp.push((n, t));
                rdw.push(dw);
            }
        }
        if !rp.is_empty() || bp.is_empty() {
            out.push(ParamGroup { params: rp, depthwise: mask(rdw), ..g.clone() });
        }
        if !bp.is_empty() {
            let lr = g.base_lr * scale;
            out.push(ParamGroup {
                name: format!("{}.backbone", g.name),
                params: bp,
                base_lr: lr,
                lr,
                depthwise: mask(bdw),
                ..g
            });
        }
    }
    out
}
