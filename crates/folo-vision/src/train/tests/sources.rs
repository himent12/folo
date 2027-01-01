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
    TrainOptions {
        run_dir: Some(dir.into()),
        after_epoch: Some(Box::new(StopAfter(epoch))),
        weights,
        ..TrainOptions::default()
    }
}

fn resume(dir: &Path, epoch: u32, overrides: ResumeOverrides) -> Result<Trainer> {
    Trainer::resume(dir.join("weights/last.folo"), two_classes(), until(epoch, dir, None), overrides)
}

/// The records in `last.folo` and in `config.json`.
fn stored(dir: &Path) -> [Value; 2] {
    let file = ModelFile::open(dir.join("weights/last.folo")).unwrap();
    let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    [file.checkpoint().unwrap().train[SOURCES_KEY].clone(), config[SOURCES_KEY].clone()]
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
fn a_run_keeps_the_hashes_of_its_start_weights_and_teachers_through_resumes() {
    let dir = TestDir::new("sources-kept");
    let [start, t1, t2] = ["start.folo", "t1.folo", "t2.folo"].map(|n| dir.join(n));
    let [w, a, b] = [(&start, 1), (&t1, 2), (&t2, 3)].map(|(p, seed)| write_model(p, seed));
    let run = dir.join("run");
    let want = json!({"weights": w, "teachers": [b, a]});

    let opts = until(1, &run, Some(start.clone()));
    Trainer::new(distilled(&[&t2, &t1]), two_classes(), opts).unwrap().run().unwrap();
    assert_eq!(stored(&run), [want.clone(), want.clone()]);

    // A resume does not read the start weights again, so what happens to that file does not matter.
    write_model(&start, 9);
    for epoch in [2, 3] {
        resume(&run, epoch, ResumeOverrides::default()).unwrap().run().unwrap();
        assert_eq!(stored(&run), [want.clone(), want.clone()], "after epoch {epoch}");
    }

    let scratch = micro(1, 0, TrainOptions::default());
    assert_eq!(json!(scratch.sources()), json!({"weights": "none", "teachers": []}));
    assert_eq!(scratch.run_config()[SOURCES_KEY], json!(scratch.sources()));
}

#[test]
fn another_teacher_file_stops_a_resume_until_it_is_named() {
    let dir = TestDir::new("sources-changed");
    let (teacher, run) = (dir.join("t.folo"), dir.join("run"));
    let old = write_model(&teacher, 2);
    let cfg = distilled(&[&teacher]);
    Trainer::new(cfg.clone(), two_classes(), until(1, &run, None)).unwrap().run().unwrap();

    let new = write_model(&teacher, 3);
    let gains = DistillConfig { cls_gain: 0.5, ..cfg.distill.unwrap() };
    for distill in [None, Some(gains)] {
        let e = resume(&run, 2, ResumeOverrides { distill, ..Default::default() }).err().unwrap().to_string();
        assert!(e.contains(&old) && e.contains(&new) && e.contains("--teacher"), "{e}");
    }

    // The first epoch used the old file, so its hash stays in the record.
    let want = json!({"weights": "none", "teachers": [new], "earlier_teachers": [old]});
    let named = ResumeOverrides { new_teacher: true, ..Default::default() };
    resume(&run, 2, named).unwrap().run().unwrap();
    assert_eq!(stored(&run), [want.clone(), want.clone()]);
    resume(&run, 3, ResumeOverrides::default()).unwrap().run().unwrap();
    assert_eq!(stored(&run), [want.clone(), want]);

    // Another path in `distill` names the teacher as well.
    let other = dir.join("other.folo");
    let third = write_model(&other, 4);
    let resumed_with = |teachers: &[&Path]| {
        let overrides = ResumeOverrides { distill: distilled(teachers).distill, ..Default::default() };
        let s = resume(&run, 4, overrides).unwrap().sources().unwrap().clone();
        [s.teachers, s.earlier_teachers]
    };
    assert_eq!(resumed_with(&[&other]), [vec![third.clone()], vec![old.clone(), new.clone()]]);
    // A teacher that stays is not an earlier one, and one that left twice is listed once.
    assert_eq!(resumed_with(&[&other, &teacher]), [vec![third.clone(), new.clone()], vec![old.clone()]]);
    rewrite(&run, Some(json!({"weights": "none", "teachers": [new], "earlier_teachers": [new, old]})));
    assert_eq!(resumed_with(&[&other]), [vec![third], vec![new, old]]);
}

#[test]
fn a_checkpoint_without_the_record_resumes_and_stays_without_it() {
    let dir = TestDir::new("sources-old");
    let (teacher, run) = (dir.join("t.folo"), dir.join("run"));
    write_model(&teacher, 2);
    Trainer::new(distilled(&[&teacher]), two_classes(), until(1, &run, None)).unwrap().run().unwrap();

    for bad in [
        json!("none"),
        json!({"weights": "none"}),
        json!({"weights": "", "teachers": []}),
        json!({"weights": "none", "teachers": ["none"]}),
    ] {
        rewrite(&run, Some(bad.clone()));
        let e = resume(&run, 2, ResumeOverrides::default()).err().unwrap().to_string();
        assert!(e.contains("invalid folo.train.source_sha256"), "{bad}: {e}");
    }

    rewrite(&run, None);
    write_model(&teacher, 3);
    let mut t = resume(&run, 2, ResumeOverrides::default()).unwrap();
    assert!(t.sources().is_none());
    assert!(t.pending_logs.iter().any(|(_, m)| m.contains("does not say which teacher file")));
    t.run().unwrap();
    assert_eq!(stored(&run), [Value::Null, Value::Null]);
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
