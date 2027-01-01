//! A COCO mark and calibration tables belong to the weights they were attached to, so training drops them.

use folo_core::rng::Rng;
use folo_nn::io::{Metadata, ModelConfig, ModelFile};
use folo_test_support::TestDir;

use super::*;
use crate::model::FoloModel;
use crate::preset::{COCO_CLASSES, COCO_FIT_META_KEY, file_has_coco_fit};
use crate::{LoadedEdgeTable, LoadedRankTable, RankTable};

const KEYS: [&str; 3] = [COCO_FIT_META_KEY, Metadata::RANK_TABLE, Metadata::EDGE_TABLE];

/// Writes `src` to `dst` with the mark and both tables, as `folo weights tables` does, and a line of somebody else.
fn calibrate(src: &Path, dst: &Path) {
    let rank = LoadedRankTable::Base(Box::new(RankTable {
        center: [0.; 25],
        gain: [1.; 25],
        bias: [0.; 12],
        output: [0.; 12],
        linear: [0.; 25],
        shift: 0.8,
        input: [[0.; 12]; 25],
    }));
    let values =
        ["true".into(), rank.to_json_string().unwrap(), LoadedEdgeTable::builtin().to_json_string().unwrap()];
    rewrite_checkpoint_meta(src, dst, |_, header| {
        header.extend(KEYS.map(String::from).into_iter().zip(values));
        header.insert("lab.note".into(), "kept".into());
    });
    assert!(file_has_coco_fit(&ModelFile::open(dst).unwrap()));
}

/// The lines of `calibrate` that each weights file of the run has.
fn lines_in(run: &Path) -> Vec<(String, Vec<String>)> {
    let mut files: Vec<_> =
        std::fs::read_dir(run.join("weights")).unwrap().map(|f| f.unwrap().path()).collect();
    files.sort();
    files
        .iter()
        .filter(|p| p.extension().is_some_and(|e| e == "folo"))
        .map(|p| {
            let file = ModelFile::open(p).unwrap();
            let extra = &file.metadata().extra;
            let found = KEYS.into_iter().chain(["lab.note"]).filter(|k| extra.contains_key(*k));
            (p.file_name().unwrap().to_string_lossy().into(), found.map(String::from).collect())
        })
        .collect()
}

#[test]
fn neither_a_fine_tune_nor_a_resume_keeps_the_mark_or_the_tables() {
    let dir = TestDir::new("calibration-dropped");
    let [plain, start, run] = ["plain.folo", "start.folo", "run"].map(|n| dir.join(n));
    let names: Vec<String> = COCO_CLASSES.iter().map(|c| (*c).into()).collect();
    let mut source = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(1)).unwrap();
    source.set_classes(names.clone()).unwrap();
    source.save(&plain).unwrap();
    calibrate(&plain, &start);

    // The new pictures keep the 80 COCO names, so nothing but the missing mark tells the result from a COCO model.
    let data = TrainData { classes: names, ..synthetic_data(5, &["circle", "square"], 3, 0.2) };
    let until = |epoch, weights| TrainOptions {
        run_dir: Some(run.clone()),
        after_epoch: Some(Box::new(StopAfter(epoch))),
        weights,
        ..TrainOptions::default()
    };
    let cfg = TrainConfig { epochs: 3, keep_last_epochs: 2, ..small_cfg(OptimizerChoice::Sgd) };
    Trainer::new(cfg, data.clone(), until(1, Some(start))).unwrap().run().unwrap();
    let after_fine_tune = lines_in(&run);
    assert!(after_fine_tune.len() >= 2, "{after_fine_tune:?}");
    assert!(after_fine_tune.iter().all(|(_, lines)| lines.is_empty()), "{after_fine_tune:?}");

    // Attached to the checkpoint by hand, they describe epoch 1. The run goes on without them.
    let (last, edited) = (run.join("weights/last.folo"), dir.join("edited.folo"));
    calibrate(&last, &edited);
    std::fs::rename(edited, &last).unwrap();
    Trainer::resume(last, data, until(2, None), ResumeOverrides::default()).unwrap().run().unwrap();
    let after_resume = lines_in(&run);
    let calibrated = |lines: &[String]| lines.iter().any(|l| KEYS.contains(&l.as_str()));
    assert!(after_resume.iter().all(|(_, lines)| !calibrated(lines)), "{after_resume:?}");
    let last_lines =
        after_resume.iter().find(|(name, _)| name == "last.folo").map(|(_, lines)| lines.as_slice());
    assert_eq!(last_lines, Some(&["lab.note".to_string()][..]), "other lines stay");
}
