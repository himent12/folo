//! What a run says about the weights files it used ([`SourceFiles`]), and what a resume makes of it.

use std::path::PathBuf;

use folo_core::rng::Rng;
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::*;
use crate::loss::DistillConfig;
use crate::model::ModelConfig;
use crate::preset::coco::sha256_hex;
use crate::train::local_swarm::build_ranks_parallel;

/// Writes an untrained two-class `folo-n` and returns the SHA-256 of the file.
fn write_model(path: &Path, seed: u64) -> String {
    FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(seed)).unwrap().save(path).unwrap();
    sha256_hex(&std::fs::read(path).unwrap())
}

fn two_classes() -> TrainData {
    synthetic_data(5, &["circle", "square"], 3, 0.2)
}

fn distilled(teachers: &[&Path]) -> TrainConfig {
    let list: Vec<_> = teachers.iter().map(|p| p.display().to_string()).collect();
    TrainConfig {
        epochs: 4,
        distill: Some(DistillConfig::new(list.join(","))),
        ..small_cfg(OptimizerChoice::Sgd)
    }
}

/// Options of a run in `dir` that stops after `epoch`.
fn until(epoch: u32, dir: &Path, weights: Option<PathBuf>) -> TrainOptions {
    TrainOptions { weights, ..opts_stop(dir, epoch) }
}

fn resume(dir: &Path, epoch: u32, overrides: ResumeOverrides) -> Result<Trainer> {
    Trainer::resume(dir.join("weights/last.folo"), two_classes(), until(epoch, dir, None), overrides)
}

/// The records in `last.folo` and in `config.json`.
fn stored(dir: &Path) -> [Value; 2] {
    let file = ModelFile::open(dir.join("weights/last.folo")).unwrap();
    [
        file.checkpoint().unwrap().train[SOURCES_KEY].clone(),
        read_json(dir.join("config.json"))[SOURCES_KEY].clone(),
    ]
}

/// Changes the record in `last.folo` (`None` removes it).
fn rewrite(dir: &Path, record: Option<Value>) {
    let (last, edited) = (dir.join("weights/last.folo"), dir.join("edited.folo"));
    rewrite_checkpoint_meta(&last, &edited, |_, header| {
        let mut train: Value = serde_json::from_str(&header["folo.train"]).unwrap();
        train.as_object_mut().unwrap().remove(SOURCES_KEY);
        if let Some(r) = record {
            train[SOURCES_KEY] = r;
        }
        header.insert("folo.train".into(), train.to_string());
    });
    std::fs::rename(edited, last).unwrap();
}

#[test]
fn sources_kept_through_resumes_and_changed_teacher_handling() {
    let dir = TestDir::new("sources-kept");
    let [start, t1, t2, other] = ["start.folo", "t1.folo", "t2.folo", "other.folo"].map(|n| dir.join(n));
    let [w, a, b] = [(&start, 1), (&t1, 2), (&t2, 3)].map(|(p, seed)| write_model(p, seed));
    let run = dir.join("run");
    let want = json!({"weights": w, "teachers": [b, a]});
    Trainer::new(distilled(&[&t2, &t1]), two_classes(), until(1, &run, Some(start.clone())))
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(stored(&run), [want.clone(), want.clone()]);
    // Resume does not re-read start weights.
    write_model(&start, 9);
    for epoch in [2, 3] {
        resume(&run, epoch, ResumeOverrides::default()).unwrap().run().unwrap();
        assert_eq!(stored(&run), [want.clone(), want.clone()], "after epoch {epoch}");
    }
    let scratch = micro(1, 0, TrainOptions::default());
    assert_eq!(json!(scratch.sources()), json!({"weights": "none", "teachers": []}));
    assert_eq!(scratch.run_config()[SOURCES_KEY], json!(scratch.sources()));
    // Changing a teacher file stops resume until named.
    let run2 = dir.join("run2");
    let cfg = distilled(&[&t1]);
    Trainer::new(cfg.clone(), two_classes(), until(1, &run2, None)).unwrap().run().unwrap();
    let new = write_model(&t1, 4);
    let gains = DistillConfig { cls_gain: 0.5, ..cfg.distill.unwrap() };
    for distill in [None, Some(gains)] {
        let e =
            resume(&run2, 2, ResumeOverrides { distill, ..Default::default() }).err().unwrap().to_string();
        assert!(e.contains(&a) && e.contains(&new) && e.contains("--teacher"), "{e}");
    }
    let want2 = json!({"weights": "none", "teachers": [new], "earlier_teachers": [a]});
    resume(&run2, 2, ResumeOverrides { new_teacher: true, ..Default::default() }).unwrap().run().unwrap();
    assert_eq!(stored(&run2), [want2.clone(), want2.clone()]);
    resume(&run2, 3, ResumeOverrides::default()).unwrap().run().unwrap();
    assert_eq!(stored(&run2), [want2.clone(), want2]);
    let third = write_model(&other, 5);
    let resumed_with = |teachers: &[&Path]| {
        let ov = ResumeOverrides { distill: distilled(teachers).distill, ..Default::default() };
        let s = resume(&run2, 4, ov).unwrap().sources().unwrap().clone();
        [s.teachers, s.earlier_teachers]
    };
    assert_eq!(resumed_with(&[&other]), [vec![third.clone()], vec![a.clone(), new.clone()]]);
    assert_eq!(resumed_with(&[&other, &t1]), [vec![third.clone(), new.clone()], vec![a.clone()]]);
    rewrite(&run2, Some(json!({"weights": "none", "teachers": [new], "earlier_teachers": [new, a]})));
    assert_eq!(resumed_with(&[&other]), [vec![third], vec![new, a]]);
    // Bad or absent source_sha256 records on resume.
    for bad in [
        json!("none"),
        json!({"weights": "none"}),
        json!({"weights": "", "teachers": []}),
        json!({"weights": "none", "teachers": ["none"]}),
    ] {
        rewrite(&run2, Some(bad.clone()));
        let e = resume(&run2, 2, ResumeOverrides::default()).err().unwrap().to_string();
        assert!(e.contains("invalid folo.train.source_sha256"), "{bad}: {e}");
    }
    rewrite(&run2, None);
    write_model(&t1, 6);
    let mut t = resume(&run2, 2, ResumeOverrides::default()).unwrap();
    assert!(t.sources().is_none());
    assert!(t.pending_logs.iter().any(|(_, m)| m.contains("does not say which teacher file")));
    t.run().unwrap();
    assert_eq!(stored(&run2), [Value::Null, Value::Null]);
}

#[test]
fn workers_that_loaded_different_files_do_not_start() {
    let dir = TestDir::new("sources-workers");
    let paths = ["a.folo", "b.folo"].map(|n| dir.join(n));
    for (p, seed) in paths.iter().zip(1..) {
        write_model(p, seed);
    }
    let build = |files: [PathBuf; 2]| {
        build_ranks_parallel(
            files
                .into_iter()
                .map(|w| {
                    move || Ok(micro(1, 0, TrainOptions { weights: Some(w), ..TrainOptions::default() }))
                })
                .collect(),
        )
    };
    let refused = |r: Result<Vec<Trainer>>| {
        r.err().unwrap().to_string().contains("changed while the workers loaded them")
    };
    let [a, b] = paths;
    assert_eq!(build([a.clone(), a.clone()]).unwrap().len(), 2);
    assert!(refused(build([a.clone(), b.clone()])));

    // Without a record in the checkpoint, the workers of a resume still have to agree on the teacher.
    let run = dir.join("run");
    Trainer::new(distilled(&[&a]), two_classes(), until(1, &run, None)).unwrap().run().unwrap();
    rewrite(&run, None);
    let build = |teachers: [&PathBuf; 2]| {
        let run = &run;
        build_ranks_parallel(
            teachers
                .into_iter()
                .map(|t| {
                    let distill = Some(DistillConfig::new(t.display().to_string()));
                    move || resume(run, 2, ResumeOverrides { distill, ..Default::default() })
                })
                .collect(),
        )
    };
    assert!(build([&a, &a]).unwrap().iter().all(|t| t.sources().is_none()));
    assert!(refused(build([&a, &b])));
}
