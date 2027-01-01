//! `folo train --task depth`.

use std::path::Path;

use folo_api::{LogLevel, json};
use folo_core::rng::Rng;
use folo_data::dataset::depth::{
    DepthBatch, DepthDataset, DepthFiles, DepthLoaderConfig, LoadedDepth, epoch_batches,
};
use folo_data::{AugmentConfig, Split};
use folo_nn::Module;
use folo_vision::TrainConfig;
use folo_vision::depth::{
    DEPTH_STRIDE, DepthEvalConfig, DepthLossConfig, DepthRange, DepthTrainConfig, DepthTrainer,
    FoloDepthModel,
};
use folo_vision::model::Detector;
use folo_vision::train::f32_decimal;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Depth, measured, normalized_maps, open, units};
use crate::bench::usage_err;
use crate::cli::{OptimizerArg, TrainArgs};
use crate::engine::engine_error;
use crate::output::{CliError, Out};
use crate::task::run::{self, Epoch, Epochs, LogLines, save_weights};
use crate::task::setup::{self, Start, scratch_config};
use crate::task::{Measured, Task, check_flags, fit, given};

const EXAMPLE: &str = "loss.grad_gain=1";
/// How many images say whether the depths of a dataset are in the range of the model.
const SAMPLED: usize = 16;

pub(super) fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
    check_flags(
        "train",
        Depth::NAME,
        &args.explicit,
        &[&setup::TRAIN_FLAGS[..], Depth::TRAIN_FLAGS].concat(),
    )?;
    let eng = |e| engine_error("train", e);
    let start = Start::of::<Depth>(args)?;
    let settings = Settings::of(args, &start)?;
    let data = open("train", setup::data_arg(args), Some(settings.depth_scale), &[Split::Train, Split::Val])?;
    if data.train.is_empty() {
        return Err(setup::no_training_images("depth datasets need images/train and depths/train"));
    }
    let images = [data.train.len(), data.val.len()];
    let mut warnings = Vec::new();
    let scale = settings.depth_scale;
    let asked = args.depth_scale.or(setup::sets(&args.set, "depth_scale").then_some(scale));
    for files in [&data.train, &data.val] {
        warnings.extend(normalized_maps(files, asked)?);
    }
    warnings.extend(far_depths(&data.train, settings.range));
    let device = setup::device(args)?;
    let (weights, scratch) = (start.path().map(json::path), start.path().is_none());
    let (mut model, log) = build(start, &args.model, settings.range, settings.fit.seed)?;
    model.to_device(device).map_err(|e| eng(e.into()))?;
    let like = as_detector(&settings.fit, args.patience);
    let short = setup::own_short_run_warnings("depth model", "wrong depths", &like, images[0], scratch);
    warnings.extend(short.map_err(eng)?);

    let plan = setup::About {
        task: Depth::NAME,
        arch: model.arch(),
        device,
        weights,
        classes: &[],
        images,
        report: &data.report,
        epochs: settings.fit.epochs,
        settings: settings.json(),
        log,
        warnings,
    }
    .plan(args);
    let Settings { fit: cfg, loss, .. } = settings;
    let trainer = DepthTrainer::new(model, loss, cfg.clone(), images[0]).map_err(eng)?;
    run::train(args, plan, Training { data, trainer, cfg, scale, skipped: 0 }, out)
}

/// The settings of a run, as in the `train` object of its `config.json`.
struct Settings {
    fit: DepthTrainConfig,
    loss: DepthLossConfig,
    range: DepthRange,
    depth_scale: f32,
}

impl Settings {
    /// The settings of the flags and of `--set`. A depth model keeps its range unless a flag changes it.
    fn of(args: &TrainArgs, start: &Start<FoloDepthModel>) -> Result<Self, CliError> {
        let batch = setup::batch_size(args, Depth::NAME)?;
        if args.optimizer == OptimizerArg::Musgd {
            return Err(usage_err("--optimizer musgd is not for depth models: they use adamw or sgd")
                .hint("the default, auto, is adamw here"));
        }
        let range = match start {
            Start::Task(_, model) => model.range(),
            _ => DepthRange::default(),
        };
        let defaults = DepthTrainConfig::default();
        // These flags have a detector's default, which is wrong for AdamW and for a decoder alone.
        let given = |id| given(&args.explicit, id);
        let settings = Settings {
            fit: DepthTrainConfig {
                epochs: if given("epochs") { args.epochs as usize } else { defaults.epochs },
                batch,
                imgsz: args.imgsz,
                adamw: args.optimizer != OptimizerArg::Sgd,
                lr0: if given("lr0") { f32_decimal(args.lr0) } else { defaults.lr0 },
                lrf: args.lrf,
                warmup_epochs: if given("warmup_epochs") {
                    args.warmup_epochs
                } else {
                    defaults.warmup_epochs
                },
                flip_lr: args.fliplr,
                seed: args.seed,
                ..defaults
            },
            loss: DepthLossConfig::default(),
            range: DepthRange {
                min_depth: args.min_depth.unwrap_or(range.min_depth),
                max_depth: args.max_depth.unwrap_or(range.max_depth),
            },
            depth_scale: units("train", args.depth_scale)?.depth_scale,
        };
        // A flag that is not finite would not survive the JSON of `--set`.
        settings.checked(args.patience, false)?.with(&args.set)?.checked(args.patience, true)
    }

    /// Checks each setting. Until all are `complete`, one end of the range can still change, so that the two ends need not
    /// fit together.
    fn checked(self, patience: u32, complete: bool) -> Result<Self, CliError> {
        let eng = |e| engine_error("train", e);
        // The detection trainer knows the range of each setting.
        as_detector(&self.fit, patience).validate().map_err(eng)?;
        let DepthRange { min_depth, max_depth } = self.range;
        if complete || !(min_depth.is_finite() && max_depth.is_finite()) {
            self.range.check().map_err(eng)?;
        }
        self.loss.check().map_err(eng)?;
        units("train", Some(self.depth_scale))?;
        Ok(self)
    }

    fn json(&self) -> Value {
        let mut all = serde_json::to_value(&self.fit).expect("the settings serialize");
        all["min_depth"] = json!(f32_decimal(self.range.min_depth));
        all["max_depth"] = json!(f32_decimal(self.range.max_depth));
        all["depth_scale"] = json!(f32_decimal(self.depth_scale));
        all["loss"] = serde_json::to_value(self.loss).expect("the settings serialize");
        all
    }

    /// Applies `--set KEY=VALUE`.
    fn with(self, sets: &[String]) -> Result<Self, CliError> {
        /// The settings that are not in [`DepthTrainConfig`], which refuses them.
        #[derive(Deserialize)]
        struct Own {
            loss: DepthLossConfig,
            depth_scale: f32,
            #[serde(flatten)]
            range: DepthRange,
        }
        let mut all: serde_json::Map<String, Value> = setup::apply_sets(self.json(), sets, EXAMPLE)?;
        let own = ["loss", "depth_scale", "min_depth", "max_depth"];
        let own: Value = own.iter().filter_map(|key| all.remove_entry(*key)).collect();
        let wrong = |e: serde_json::Error| setup::bad_set(format!("--set: {e}"), EXAMPLE);
        let Own { loss, depth_scale, range } = serde_json::from_value(own).map_err(wrong)?;
        Ok(Settings { fit: serde_json::from_value(all.into()).map_err(wrong)?, loss, range, depth_scale })
    }
}

/// The settings as those of a detector's run, for its checks and warnings.
fn as_detector(cfg: &DepthTrainConfig, patience: u32) -> TrainConfig {
    TrainConfig {
        epochs: u32::try_from(cfg.epochs).unwrap_or(u32::MAX),
        batch: cfg.batch,
        nbs: cfg.nbs,
        imgsz: cfg.imgsz,
        lr0: cfg.lr0,
        lrf: cfg.lrf,
        momentum: cfg.momentum,
        weight_decay: cfg.weight_decay,
        warmup_epochs: cfg.warmup_epochs,
        warmup_bias_lr: cfg.warmup_bias_lr,
        warmup_momentum: cfg.warmup_momentum,
        clip_grad_norm: cfg.clip_grad_norm,
        patience,
        seed: cfg.seed,
        augment: AugmentConfig { fliplr: cfg.flip_lr, ..Default::default() },
        ..Default::default()
    }
}

/// Says when most of the measured depths are outside `range`, as with a wrong `--depth-scale`. They would not count in
/// the whole run. Some of the images are enough to see that.
fn far_depths(files: &DepthFiles, range: DepthRange) -> Option<String> {
    let step = files.len().div_ceil(SAMPLED).max(1);
    let samples = (0..files.len()).step_by(step).filter_map(|i| files.get(i).ok());
    let (mut measured, mut inside) = (0, 0);
    for sample in samples {
        measured += sample.depth.num_valid();
        inside += sample.depth.data.iter().filter(|&&d| range.contains(d)).count();
    }
    let DepthRange { min_depth, max_depth } = range;
    (inside * 2 < measured).then(|| {
        format!(
            "only {:.0}% of the measured depths are between {min_depth} and {max_depth}, and the others are ignored. \
             --min-depth and --max-depth set this range, and --depth-scale the unit of 16-bit maps",
            100.0 * inside as f64 / measured as f64
        )
    })
}

/// A model for depths in `range` on the CPU, with the weights of `start`.
fn build(
    start: Start<FoloDepthModel>,
    arch: &str,
    range: DepthRange,
    seed: u64,
) -> Result<(FoloDepthModel, LogLines), CliError> {
    let eng = |e: folo_vision::Error| engine_error("train", e);
    let nn = |e: folo_nn::Error| eng(e.into());
    let rng = &mut Rng::seed(seed);
    match start {
        Start::Scratch => {
            let config = scratch_config(arch).map_err(eng)?;
            Ok((FoloDepthModel::new(&config, range, rng).map_err(eng)?, Vec::new()))
        }
        Start::Detector(path, file) => {
            let detector = Detector::from_model_config(&file.metadata().config, rng).map_err(nn)?;
            let loaded = detector.transfer_from(&file).map_err(nn)?.loaded;
            let model = FoloDepthModel::from_detector(detector, range, rng).map_err(eng)?;
            // A depth model has no head.
            let loaded = loaded.iter().filter(|name| !name.starts_with("head.")).count();
            let log = setup::transferred(loaded, &model, &path);
            Ok((model, vec![log]))
        }
        Start::Task(path, mut model) => {
            let (all, old) = (model.named_tensors().len(), model.range());
            let mut log = vec![setup::transferred(all, &*model, &path)];
            if old != range {
                model.set_range(range).map_err(eng)?;
                log.push((
                    LogLevel::Info,
                    format!(
                        "depths from {} to {} now, and {} to {} in {}: the model has to learn the new scale first",
                        range.min_depth,
                        range.max_depth,
                        old.min_depth,
                        old.max_depth,
                        json::path(&path)
                    ),
                ));
            }
            Ok((*model, log))
        }
    }
}

struct Training {
    data: LoadedDepth,
    trainer: DepthTrainer,
    cfg: DepthTrainConfig,
    /// The steps per unit of 16-bit maps.
    scale: f32,
    /// How many unreadable training images were reported.
    skipped: usize,
}

impl Epochs for Training {
    fn batches(&self) -> usize {
        self.data.train.len().div_ceil(self.cfg.batch)
    }

    fn epoch(
        &mut self,
        epoch: usize,
        go_on: &mut dyn FnMut(usize) -> bool,
    ) -> folo_vision::Result<Option<Epoch>> {
        let Training { data, trainer, cfg, scale, skipped } = self;
        let DepthTrainConfig { batch, imgsz, seed, flip_lr, median_scaling, .. } = *cfg;
        let loader = DepthLoaderConfig {
            batch_size: batch,
            imgsz,
            stride: DEPTH_STRIDE,
            seed,
            shuffle: true,
            flip_lr,
        };
        let mut images = 0;
        // The means are over the images with a measured depth, which are those that the model learns from.
        let step = |batch: DepthBatch| {
            let loss = trainer.step(batch)?;
            images += loss.images;
            Ok((loss.images, [loss.items.silog, loss.items.grad]))
        };
        let batches = epoch_batches(&data.train, &loader, epoch)?;
        let Some([silog, grad]) = fit::mean_losses(batches, go_on, step)? else { return Ok(None) };
        let range = trainer.model().range();
        if images == 0 {
            let DepthRange { min_depth, max_depth } = range;
            return Err(folo_vision::Error::Dataset(format!(
                "no training image has a measured depth between {min_depth} and {max_depth}: check --min-depth, \
                 --max-depth and --depth-scale"
            )));
        }
        trainer.update()?;
        // Without averaged weights this is the model that learns. The next step switches it back.
        let model = trainer.model();
        model.eval();
        let on = if data.val.is_empty() { &data.train } else { &data.val };
        let eval = DepthEvalConfig { range, median_scaling };
        let mut val = score(model, on, batch, &eval, *scale)?;
        // A table of epochs has no room for all of them.
        let shown = ["AbsRel", "RMSE", "<1.25"];
        let all = val.columns.iter().copied().zip(val.overall.iter().copied());
        (val.columns, val.overall) = all.filter(|(name, _)| shown.contains(name)).unzip();
        let unreadable = trainer.unreadable();
        if unreadable.len() > *skipped {
            *skipped = unreadable.len();
            let (&index, reason) = unreadable.iter().next().expect("there are some");
            let file = json::path(&data.train.entries()[index].image);
            val.warnings.push(format!(
                "{} training image(s) could not be read; the first: {file}: {reason}",
                unreadable.len()
            ));
        }
        Ok(Some(Epoch { loss: vec![("silog", silog), ("grad", grad)], total: silog + grad, val }))
    }

    fn save(&self, path: &Path, metrics: &Value) -> folo_vision::Result<()> {
        let model = self.trainer.model();
        save_weights(path, model.metadata()?.into(), metrics, model)
    }
}

/// The scores of `model` after an epoch. It has none if its depths are not finite numbers, and then must not be saved.
fn score(
    model: &FoloDepthModel,
    on: &DepthFiles,
    batch: usize,
    cfg: &DepthEvalConfig,
    scale: f32,
) -> folo_vision::Result<Measured> {
    let report = model.validate(on, model.imgsz(), batch, cfg)?;
    if !report.metrics.abs_rel.is_finite() {
        let message = "the depths of the model are not finite numbers: lower lr0";
        return Err(folo_vision::Error::Failed(message.into()));
    }
    Ok(measured(&report, on, cfg, scale))
}

#[cfg(test)]
mod tests {
    use folo_nn::io::{FoloFile, ModelConfig, Purpose};

    use super::super::super::tests::{Files, weights};
    use super::*;

    const ROOM: DepthRange = DepthRange { min_depth: 0.5, max_depth: 20.0 };

    fn model() -> FoloDepthModel {
        FoloDepthModel::new(&ModelConfig::new("n", 2).unwrap(), ROOM, &mut Rng::seed(1)).unwrap()
    }

    #[test]
    fn flags_replace_the_settings_of_depth_and_not_of_detectors() {
        let f = Files::new("task-depth-settings");
        let settings = |flags: &str, start: &Start<FoloDepthModel>| {
            Settings::of(&f.train_args(&format!("--task depth --data @none {flags}")), start).unwrap().json()
        };
        let depth = |flags: &str, start: &Start<FoloDepthModel>| {
            let all = settings(flags, start);
            ["epochs", "lr0", "warmup_epochs", "adamw", "min_depth", "max_depth", "depth_scale"]
                .map(|key| all[key].to_string())
        };
        let own = depth("", &Start::Scratch);
        assert_eq!(own, ["50", "0.0005", "1.0", "true", "0.1", "10.0", "1000.0"]);
        assert_eq!(depth("--optimizer adamw", &Start::Scratch), own);
        // The first three are what a detector has without the flags.
        let given = "--epochs 100 --lr0 0.01 --warmup-epochs 3 --optimizer sgd --min-depth 0.001 --max-depth 80 \
                     --depth-scale 256";
        let want = ["100", "0.01", "3.0", "false", "0.001", "80.0", "256.0"];
        assert_eq!(depth(given, &Start::Scratch), want);
        let sets = "--set epochs=3 --set adamw=false --set max_depth=80 --set depth_scale=256";
        assert_eq!(depth(sets, &Start::Scratch), ["3", "0.0005", "1.0", "false", "0.1", "80.0", "256.0"]);

        // The flag alone does not fit the default of the other end.
        let sets = "--min-depth 20 --set max_depth=80";
        assert_eq!(depth(sets, &Start::Scratch)[4..6], ["20.0", "80.0"]);

        // A depth model keeps its range.
        let start = Start::Task("depth.folo".into(), Box::new(model()));
        assert_eq!(depth("", &start)[4..6], ["0.5", "20.0"]);
        assert_eq!(depth("--max-depth 80", &start)[4..6], ["0.5", "80.0"]);

        let all = settings("--set loss.grad_gain=0.25 --set ema=false --fliplr 0 --seed 7", &Start::Scratch);
        assert_eq!((&all["loss"]["grad_gain"], &all["ema"]), (&json!(0.25), &json!(false)));
        assert_eq!((&all["flip_lr"], &all["seed"]), (&json!(0.0), &json!(7)));
    }

    #[test]
    fn a_model_without_finite_depths_has_no_scores() {
        let f = Files::new("task-depth-nan").rooms().damaged();
        let file = FoloFile::open(f.at("depth.folo")).unwrap();
        let model = FoloDepthModel::from_file(&file, Purpose::Inference).unwrap();
        let data = open("train", f.at("rooms").to_str().unwrap(), None, &[Split::Val]).unwrap();
        let cfg = DepthEvalConfig { range: model.range(), median_scaling: false };
        let e = score(&model, &data.val, 1, &cfg, 1000.0).err().expect("no scores").to_string();
        assert!(e.contains("not finite numbers"), "{e}");
    }

    #[test]
    fn a_model_starts_with_the_weights_of_its_file() {
        let same = |start, range| {
            let (model, log) = build(start, "folo-n", range, 9).unwrap();
            assert_eq!(model.range(), range);
            (weights(&model) == weights(&self::model()), log.into_iter().map(|l| l.1).collect::<Vec<_>>())
        };
        assert_eq!(same(Start::Scratch, ROOM), (false, Vec::new()));
        let file = || Start::Task("depth.folo".into(), Box::new(model()));
        let (kept, log) = same(file(), ROOM);
        assert!(kept && log.len() == 1 && log[0].ends_with("tensors come from depth.folo"), "{log:?}");
        let (kept, log) = same(file(), DepthRange { max_depth: 80.0, ..ROOM });
        assert!(kept && log.len() == 2, "{log:?}");
        assert!(log[1].starts_with("depths from 0.5 to 80 now, and 0.5 to 20 in depth.folo"), "{log:?}");
    }
}
