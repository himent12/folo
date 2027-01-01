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

#[test]
fn a_local_swarm_refuses_damaged_weights_before_it_fills_the_image_cache() {
    let dir = TestDir::new("damaged-start-swarm");
    let path = dir.join("m.folo");
    checkpoint(&path, true, Some(TRAINED));
    let (cfg, opts) = from(&path, false);
    let data = data();
    let data = TrainData { train: Arc::new(Untouched(data.train)), ..data };
    let opts = TrainOptions { cache: CacheMode::Ram, ..opts };
    refused(LocalSwarmTrainer::new(cfg, vec![Device::Cpu; 2], data, opts));
}

#[test]
fn a_damaged_teacher_is_refused_before_the_batch_size_is_chosen() {
    let dir = TestDir::new("damaged-teacher");
    let path = dir.join("m.folo");
    let cfg = TrainConfig {
        distill: Some(DistillConfig::new(path.display().to_string())),
        ..small_cfg(OptimizerChoice::Sgd)
    };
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
