//! What a new run takes over from its weights file when the V1 class branch has another width, and what it logs.

use folo_core::rng::Rng;
use folo_nn::io::{ModelConfig, ModelFile};
use folo_test_support::TestDir;

use super::*;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::model::{Detector, FoloModel};

/// Compact Nano has 64 class channels for up to 64 classes and 80 for the 80 classes of its COCO weights.
#[test]
fn nano_reports_every_class_layer_that_starts_fresh() {
    let dir = TestDir::new("transfer-class-width");
    let mut config = ModelConfig::new("n", 80).unwrap();
    config.compact_box = true;
    let mut source = FoloModel::new(config).unwrap();
    let mut names: Vec<String> = (0..80).map(|i| format!("c{i}")).collect();
    names[7] = "circle".into();
    source.set_classes(names).unwrap();
    for (name, bias) in source.state().iter().filter(|(n, _)| n.ends_with(".out.bias")) {
        assert!(!name.contains(".cls.") || folo_nn::init::constant_(bias, 5.0).is_ok());
    }
    let path = dir.join("coco.folo");
    source.save(&path).unwrap();

    let data = synthetic_data(4, &["square", "circle"], 31, 0.5);
    let run = |cls_channels, transfer_match_classes| {
        let cfg = TrainConfig { cls_channels, transfer_match_classes, ..small_cfg(OptimizerChoice::Sgd) };
        let options = TrainOptions { weights: Some(path.clone()), ..Default::default() };
        let run = Trainer::new(cfg, data.clone(), options).unwrap();
        let lines: Vec<String> = run.pending_logs.iter().map(|(_, line)| line.clone()).collect();
        let bias = run.model().head.levels[0].cls_branch.out.bias.as_ref().unwrap().to_vec::<f32>().unwrap();
        (run.model().head.c_cls, bias, lines.join("\n"))
    };
    let prior = folo_nn::init::cls_bias_prior(2, 8);
    let loaded = "; the other 51 keep their fresh initialisation (not used from the file: 45 of another shape, 6 \
                  class outputs of another class list)";
    let hint = "the class branch is 64 channels wide in this model and 80 in the file, so 45 tensors of its hidden \
                layers do not fit and those layers start fresh too; `--set cls_channels=80` keeps the file's width \
                and loads them";

    let (width, bias, log) = run(None, false);
    assert_eq!((width, bias), (64, vec![prior; 2]), "the default width follows the class count");
    assert!(log.contains("transferred 366 of 417 tensors from ") && log.contains(loaded), "{log}");
    assert!(log.contains(hint) && !log.contains("matched "), "{log}");

    let (width, bias, log) = run(None, true);
    assert_eq!((width, bias), (64, vec![prior; 2]), "no bias without its weight");
    assert!(log.contains("transferred 366 of 417 tensors from ") && log.contains(loaded), "{log}");
    let none = "matched 1 of 2 classes by name, but copied none of their outputs: 6 classification output tensors do \
                not fit this model and keep their fresh initialisation";
    assert!(log.contains(hint) && log.contains(none) && !log.contains("partially transferred"), "{log}");

    let (width, bias, log) = run(Some(80), true);
    assert_eq!((width, bias), (80, vec![prior, 5.0]));
    assert!(log.contains("transferred 411 of 417 tensors from "), "{log}");
    assert!(log.contains("partially transferred 6 classification output tensors by class name\n"), "{log}");
    assert!(log.contains("matched 1 of 2 classes by name across 6 classification output tensors"), "{log}");
    assert!(!log.contains("channels wide") && !log.contains("start fresh"), "{log}");
}

/// The lines that a run logs about `model` when it takes over `source` and matches the classes by name.
fn matched_log(dir: &TestDir, source: &Detector, model: &Detector) -> String {
    let path = dir.join("source.folo");
    match source {
        Detector::V1(m) => m.save(&path),
        Detector::V2(m) => m.save(&path),
    }
    .unwrap();
    let cfg = TrainConfig { transfer_match_classes: true, ..small_cfg(OptimizerChoice::Sgd) };
    let logs = crate::train::transfer::load(model, &cfg, &path, &ModelFile::open(&path).unwrap()).unwrap();
    logs.into_iter().map(|(_, line)| line + "\n").collect()
}

#[test]
fn every_tensor_that_is_not_used_has_its_reason() {
    let dir = TestDir::new("transfer-log-same-classes");
    let classes: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
    let v1 = |cls_channels| -> Detector {
        let config = ModelConfig { compact_box: true, cls_channels, ..ModelConfig::new("n", 3).unwrap() };
        let mut model = FoloModel::with_rng(config, &mut Rng::seed(1)).unwrap();
        model.set_classes(classes.clone()).unwrap();
        model.into()
    };
    let log = matched_log(&dir, &v1(Some(80)), &v1(None));
    let unused = "transferred 366 of 417 tensors from ";
    let reasons = "; the other 51 keep their fresh initialisation (not used from the file: 48 of another shape, 3 class \
                   biases without their weight)\n";
    assert!(log.contains(unused) && log.contains(reasons), "{log}");
    assert!(log.contains("matched 3 of 3 classes by name, but copied none of their outputs: 6 "), "{log}");

    // The suppression terms of the O2O head have one value per class and no width, so they fit every scale.
    let v2 = |scale: &str| -> Detector {
        let config = FoloV2Config::new(scale, 3).unwrap().with_head(crate::model::HeadMode::O2o);
        let mut model = FoloV2Model::with_rng(config, &mut Rng::seed(2)).unwrap();
        model.set_classes(classes.clone()).unwrap();
        model.into()
    };
    let nano = v2("n");
    let log = matched_log(&dir, &v2("m"), &nano);
    let outputs = nano.named_tensors().iter().filter(|t| folo_nn::io::is_class_output(&t.name)).count();
    let line = format!(
        "matched 3 of 3 classes by name across 3 classification output tensors; {} more do not fit this model and keep \
         their fresh initialisation\n",
        outputs - 3
    );
    assert!(log.contains(&line), "{log}");
}
