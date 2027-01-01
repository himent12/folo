//! A new run from a damaged checkpoint, or with one as its teacher.

use folo_data::{BBox, CacheMode, Sample, Split};
use folo_nn::io::{ModelConfig, ModelFile};
use folo_test_support::TestDir;

use super::*;
use crate::loss::DistillConfig;
use crate::train::setup::build_auto_batch_request;

/// The same tensor twice.
const TRAINED: &str = "backbone.stem.conv.weight";
const AVERAGED: &str = "ema.backbone.stem.conv.weight";

fn data() -> TrainData {
    synthetic_data(8, &["circle"], 5, 0.25)
}

/// Writes the checkpoint of a run with or without averaged weights. Then one bit of the tensor `damaged` flips.
fn checkpoint(path: &Path, averaged: bool, damaged: Option<&str>) {
    let cfg = TrainConfig { ema: averaged, ..small_cfg(OptimizerChoice::Sgd) };
    Trainer::new(cfg, data(), TrainOptions::default()).unwrap().save_checkpoint(path).unwrap();
    let at = damaged.map(|name| ModelFile::open(path).unwrap().info(name).unwrap().offsets.0);
    if let Some(at) = at {
        let mut bytes = std::fs::read(path).unwrap();
        let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        bytes[data + at] ^= 1;
        std::fs::write(path, bytes).unwrap();
    }
}

#[track_caller]
fn refused<T>(result: Result<T>) -> String {
    let error = result.err().expect("refused");
    let message = error.summary();
    assert_eq!(error.code(), "invalid_weights", "{message}");
    assert!(message.contains("m.folo does not match its checksum: it is damaged"), "{message}");
    message
}

fn taught_by(teachers: &[&Path]) -> TrainConfig {
    let teachers: Vec<_> = teachers.iter().map(|path| path.display().to_string()).collect();
    TrainConfig { distill: Some(DistillConfig::new(teachers.join(","))), ..small_cfg(OptimizerChoice::Sgd) }
}

fn from(path: &Path, load_ema: bool) -> (TrainConfig, TrainOptions) {
    let cfg = TrainConfig { transfer_load_ema: load_ema, ..small_cfg(OptimizerChoice::Sgd) };
    (cfg, TrainOptions { weights: Some(path.into()), ..TrainOptions::default() })
}

#[test]
fn a_run_starts_only_from_whole_weights() {
    let dir = TestDir::new("damaged-start");
    let path = dir.join("m.folo");
    let start = |load_ema| {
        let (cfg, opts) = from(&path, load_ema);
        Trainer::new(cfg, data(), opts)
    };
    let averaged = "Its averaged weights are whole: --set transfer_load_ema=true starts from those. ";

    checkpoint(&path, true, None);
    for load_ema in [false, true] {
        start(load_ema).unwrap();
    }

    checkpoint(&path, true, Some(TRAINED));
    let message = refused(start(false));
    assert!(message.contains(averaged), "{message}");
    start(true).unwrap();

    checkpoint(&path, true, Some(AVERAGED));
    for load_ema in [false, true] {
        let message = refused(start(load_ema));
        assert!(!message.contains("averaged weights"), "{message}");
    }

    // Without averaged weights, a run takes the trained ones also with the setting.
    checkpoint(&path, false, Some(TRAINED));
    for load_ema in [false, true] {
        let message = refused(start(load_ema));
        assert!(!message.contains("averaged weights"), "{message}");
    }
}

/// Training images that nobody may look at.
struct Untouched(Arc<dyn Dataset>);

impl Dataset for Untouched {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn get(&self, _: usize) -> folo_data::Result<Sample> {
        unreachable!("an image is read before the weights")
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.0.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        self.0.class_names()
    }
    fn split(&self) -> Split {
        self.0.split()
    }
    fn image_size(&self, _: usize) -> Option<(u32, u32)> {
        unreachable!("an image is measured before the weights are read")
    }
}

/// The RAM cache asks for the size of every image when it is made.
#[test]
fn damaged_weights_are_refused_before_the_image_cache_is_made() {
    let dir = TestDir::new("damaged-before-cache");
    let path = dir.join("m.folo");
    let untouched = || {
        let data = data();
        TrainData { train: Arc::new(Untouched(data.train)), ..data }
    };
    let two = || vec![Device::Cpu; 2];

    checkpoint(&path, true, Some(TRAINED));
    let start = || {
        let (cfg, opts) = from(&path, false);
        (cfg, TrainOptions { cache: CacheMode::Ram, ..opts })
    };
    let (cfg, opts) = start();
    refused(Trainer::new(cfg, untouched(), opts));
    let (cfg, opts) = start();
    refused(LocalSwarmTrainer::new(cfg, two(), untouched(), opts));

    // The second teacher is damaged when a run begins, between its start and its resume, or via a resume override.
    let whole = dir.join("whole.folo");
    checkpoint(&whole, true, None);
    let cfg = taught_by(&[&whole, &path]);
    let ram_opts = || TrainOptions { cache: CacheMode::Ram, ..TrainOptions::default() };
    let (alone, swarm, plain_swarm) =
        (dir.join("alone.folo"), dir.join("swarm.folo"), dir.join("plain.folo"));
    checkpoint(&path, true, None);
    Trainer::new(cfg.clone(), data(), TrainOptions::default()).unwrap().save_checkpoint(&alone).unwrap();
    LocalSwarmTrainer::new(cfg.clone(), two(), data(), TrainOptions::default()).unwrap().trainers[0]
        .save_checkpoint(&swarm)
        .unwrap();
    LocalSwarmTrainer::new(small_cfg(OptimizerChoice::Sgd), two(), data(), TrainOptions::default())
        .unwrap()
        .trainers[0]
        .save_checkpoint(&plain_swarm)
        .unwrap();

    checkpoint(&path, true, Some(AVERAGED));
    let override_bad = ResumeOverrides { distill: cfg.distill.clone(), ..Default::default() };
    refused(Trainer::new(cfg.clone(), untouched(), ram_opts()));
    refused(LocalSwarmTrainer::new(cfg, two(), untouched(), ram_opts()));
    refused(Trainer::resume(&alone, untouched(), ram_opts(), ResumeOverrides::default()));
    refused(LocalSwarmTrainer::resume(&swarm, two(), untouched(), ram_opts(), ResumeOverrides::default()));
    refused(Trainer::resume(&whole, untouched(), ram_opts(), override_bad.clone()));
    refused(LocalSwarmTrainer::resume(&plain_swarm, two(), untouched(), ram_opts(), override_bad));
}

#[test]
fn a_damaged_teacher_is_refused_before_the_batch_size_is_chosen() {
    let dir = TestDir::new("damaged-teacher");
    let path = dir.join("m.folo");
    let cfg = taught_by(&[&path]);
    let model = ModelConfig::new("n", 1).unwrap();
    // Only the averaged weights teach, or the trained ones of a file without them.
    for (averaged, damaged, whole) in [
        (true, None, true),
        (true, Some(TRAINED), true),
        (true, Some(AVERAGED), false),
        (false, Some(TRAINED), false),
    ] {
        checkpoint(&path, averaged, damaged);
        let run = Trainer::new(cfg.clone(), data(), TrainOptions::default()).map(drop);
        let batch = build_auto_batch_request(&cfg, &model, 8, 1, None).map(drop);
        for result in [run, batch] {
            if whole {
                result.unwrap();
            } else {
                refused(result);
            }
        }
    }
}
