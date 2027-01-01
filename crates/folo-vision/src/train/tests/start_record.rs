//! What a run with [`TrainConfig::start_record`] writes before its first step, and what it compares later.

use std::collections::BTreeMap;
use std::path::PathBuf;

use folo_core::rng::Rng;
use folo_data::{CacheMode, DataError, ImageFormat, LoadedDataset, OpenOptions, Split};
use folo_nn::io::Metadata;
use folo_nn::io::safetensors::Container;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::*;
use crate::loss::DistillConfig;
use crate::model::ModelConfig;
use crate::preset::coco::sha256_hex;
use crate::train::start_record::tensors_sha256;

/// A made-up home folder with a dataset of 8 pictures, 6 of them for training, and a run folder.
struct Home {
    dir: TestDir,
    ds: PathBuf,
    run: PathBuf,
}

impl Home {
    fn new() -> Self {
        let dir = TestDir::new("start-record");
        let (ds, run) = (dir.join("somebody/pictures/shapes"), dir.join("somebody/runs/demo"));
        std::fs::create_dir_all(ds.parent().unwrap()).unwrap();
        let shapes = SyntheticConfig {
            images: 8,
            classes: vec!["circle".into(), "square".into()],
            imgsz: 64,
            seed: 5,
            empty_fraction: 0.0,
            val_fraction: 0.25,
            ..SyntheticConfig::default()
        };
        folo_data::synthetic::write_yolo(&shapes, &ds, ImageFormat::Png).unwrap();
        Home { dir, ds, run }
    }

    fn data(&self) -> TrainData {
        split(
            folo_data::open_recorded(&self.ds, &OpenOptions::default(), &[Split::Train, Split::Val]).unwrap(),
        )
    }

    /// Options of a run that stops after `epoch`.
    fn until(&self, epoch: u32) -> TrainOptions {
        TrainOptions {
            run_dir: Some(self.run.clone()),
            after_epoch: Some(Box::new(StopAfter(epoch))),
            ..TrainOptions::default()
        }
    }

    fn start(&self, cfg: TrainConfig) -> Result<Trainer> {
        Trainer::new(cfg, self.data(), self.until(1))
    }

    fn resume(&self) -> Result<Trainer> {
        let last = self.run.join("weights/last.folo");
        Trainer::resume(last, self.data(), self.until(2), ResumeOverrides::default())
    }

    fn file(&self, name: &str) -> PathBuf {
        self.run.join(START_RECORD_DIR).join(name)
    }

    fn record(&self) -> Value {
        serde_json::from_slice(&std::fs::read(self.file("record.json")).unwrap()).unwrap()
    }

    /// Cached features in `somebody/features` with one record for each of `files`, which differ by `value`.
    fn features(&self, files: &[String], value: u8) -> PathBuf {
        let (bank, bytes) = (self.dir.join("somebody/features"), 4 + 4 * 4 * 8);
        std::fs::create_dir_all(&bank).unwrap();
        let meta = json!({
            "version": 1, "model": "made-up", "license": "Apache-2.0", "grid_h": 4, "grid_w": 4, "channels": 8,
            "dtype": "i8", "layout": "hwc", "count": files.len(), "record_bytes": bytes, "files": files,
        });
        // Under the old names is what an open bank still reads.
        for f in ["meta.json", "features.bin"] {
            if bank.join(f).exists() {
                std::fs::rename(bank.join(f), bank.join(format!("{f}.old"))).unwrap();
            }
        }
        std::fs::write(bank.join("meta.json"), meta.to_string()).unwrap();
        let one = [&0.5f32.to_le_bytes()[..], &[value; 4 * 4 * 8]].concat();
        std::fs::write(bank.join("features.bin"), one.repeat(files.len())).unwrap();
        bank
    }

    /// The names of the training pictures, in order.
    fn names(&self) -> Vec<String> {
        let data = self.data();
        let name = |i| data.train.image_path(i).unwrap().file_name().unwrap().to_str().unwrap().to_string();
        (0..data.train.len()).map(name).collect()
    }

    /// Any picture of a split.
    fn picture(&self, split: &str) -> PathBuf {
        let mut files: Vec<_> = std::fs::read_dir(self.ds.join("images").join(split))
            .unwrap()
            .map(|f| f.unwrap().path())
            .collect();
        files.sort();
        files.swap_remove(1)
    }
}

fn split(ds: LoadedDataset) -> TrainData {
    TrainData { train: Arc::new(ds.train), val: Arc::new(ds.val), classes: ds.classes }
}

fn cfg() -> TrainConfig {
    TrainConfig { start_record: true, name: "demo".into(), epochs: 3, ..small_cfg(OptimizerChoice::Sgd) }
}

fn sha_of(path: &Path) -> String {
    sha256_hex(&std::fs::read(path).unwrap())
}

fn header(path: &Path) -> BTreeMap<String, String> {
    Container::parse(&std::fs::read(path).unwrap()).unwrap().metadata.unwrap()
}

fn entry(path: &Path) -> Option<String> {
    header(path).remove(Metadata::START_RECORD)
}

fn weights(run: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(run.join("weights")).unwrap().map(|f| f.unwrap().path()).collect()
}

/// Appends a byte to a file, and gives a function that puts the old content back.
fn change(path: &Path) -> impl Fn() + use<> {
    let (path, old) = (path.to_path_buf(), std::fs::read(path).unwrap());
    std::fs::write(&path, [&old[..], b" "].concat()).unwrap();
    move || std::fs::write(&path, &old).unwrap()
}

#[track_caller]
fn error<T>(r: Result<T>) -> String {
    r.err().expect("should be refused").to_string()
}

#[test]
fn a_run_records_what_it_read_and_every_weights_file_names_the_record() {
    let home = Home::new();
    let cfg = TrainConfig { keep_last_epochs: 3, save_every_steps: 2, ..cfg() };
    home.start(cfg).unwrap().run().unwrap();
    let record = home.record();
    let digest = sha_of(&home.file("record.json"));

    // The lists have every file of the dataset, by the name inside of it and with the digest of its content.
    let list = std::fs::read_to_string(home.file("inputs.sha256")).unwrap();
    let names: Vec<&str> = list.lines().map(|l| l.split_once("  ").unwrap().1).collect();
    for (line, name) in list.lines().zip(&names) {
        assert_eq!(line, format!("{}  {name}", sha_of(&home.ds.join(name))));
    }
    assert!(names.is_sorted() && names.contains(&"data.yaml") && names.len() == 17, "{names:?}");
    for (name, key, images) in [("train.txt", "train", 6), ("val.txt", "val", 2)] {
        let members = std::fs::read_to_string(home.file(name)).unwrap();
        assert!(members.lines().all(|m| names.contains(&m)) && members.lines().count() == images);
        assert_eq!(record["data"][key], json!({"images": images, "sha256": sha256_hex(members.as_bytes())}));
    }
    let of = |folder: &str| {
        let lines: String = list.split_inclusive('\n').filter(|l| l.contains(folder)).collect();
        json!({"files": 8, "sha256": sha256_hex(lines.as_bytes())})
    };
    let data = &record["data"];
    assert_eq!((&data["images"], &data["labels"]), (&of("  images/"), &of("  labels/")));
    assert_eq!((&data["files"], &data["inputs_sha256"]), (&json!(17), &json!(sha256_hex(list.as_bytes()))));
    assert_eq!(data["about"], json!([{"file": "data.yaml", "sha256": sha_of(&home.ds.join("data.yaml"))}]));
    assert_eq!(data["left_out"], json!([]));

    // What the run is, and what ran it.
    for (key, want) in [
        ("format", json!("folo-start-record")),
        ("version", json!(1)),
        ("run", json!("demo")),
        ("seed", json!(0)),
        ("classes", json!(["circle", "square"])),
        (
            "outside",
            json!({"weights": "none", "teachers": "none", "features": "none", "matched_features": "none"}),
        ),
    ] {
        assert_eq!(record[key], want, "{key}");
    }
    let program = std::env::current_exe().unwrap();
    assert_eq!(record["program"]["sha256"], sha_of(&program));
    assert_eq!(record["program"]["file"], program.file_name().unwrap().to_str().unwrap());
    assert_eq!(record["settings"]["keep_last_epochs"], 3);
    assert_eq!(
        (&record["start"]["epoch"], &record["start"]["file_sha256"]),
        (&json!(0), &json!(sha_of(&home.file("initial.folo"))))
    );

    // Nothing says where the files are on this machine.
    let place = home.dir.file_name().unwrap().to_str().unwrap();
    for name in ["record.json", "inputs.sha256", "train.txt", "val.txt", "initial.folo"] {
        let bytes = std::fs::read(home.file(name)).unwrap();
        for private in [place, "somebody", "pictures"] {
            assert!(!bytes.windows(private.len()).any(|w| w == private.as_bytes()), "{name} names {private}");
        }
    }

    let named = |want: &[&str]| {
        let files = weights(&home.run);
        for name in want {
            assert!(files.iter().any(|f| f.ends_with(name)), "{name}: {files:?}");
        }
        for f in files.iter().filter(|f| f.extension().is_some_and(|e| e == "folo")) {
            assert_eq!(entry(f).as_ref(), Some(&digest), "{}", f.display());
        }
    };
    named(&["last.folo", "best.folo", "epoch_001.folo", "step.folo"]);
    assert_eq!(entry(&home.file("initial.folo")), None);

    let mut t = home.resume().unwrap();
    t.run().unwrap();
    assert_eq!((t.epoch, sha_of(&home.file("record.json"))), (2, digest.clone()));
    named(&["last.folo", "best.folo", "epoch_001.folo", "epoch_002.folo", "step.folo"]);
}

#[test]
fn the_setting_changes_neither_the_training_nor_the_files_of_other_runs() {
    let home = Home::new();
    let run = |start_record: bool, cache| {
        let _ = std::fs::remove_dir_all(&home.run);
        let opts = TrainOptions { cache, ..home.until(2) };
        let mut t = Trainer::new(TrainConfig { start_record, ..cfg() }, home.data(), opts).unwrap();
        t.run().unwrap();
        snap_bytes(t.model(), "")
    };
    let on = run(true, CacheMode::None);
    assert!(run(true, CacheMode::Ram) == on && home.file("record.json").is_file());
    assert!(run(false, CacheMode::None) == on);
    assert!(!home.run.join(START_RECORD_DIR).exists());
    let config: Value =
        serde_json::from_slice(&std::fs::read(home.run.join("config.json")).unwrap()).unwrap();
    assert!(config.get("start_record").is_none());
    for f in weights(&home.run) {
        assert!(!header(&f).values().any(|v| v.contains("start_record")) && entry(&f).is_none());
    }
}

/// The digest of the tensors is the same for the same start, so a file that only claims to be one shows.
#[test]
fn the_tensor_digest_tells_a_random_start_from_trained_weights() {
    let home = Home::new();
    let digest = |seed: u64| {
        let _ = std::fs::remove_dir_all(&home.run);
        home.start(TrainConfig { seed, ..cfg() }).unwrap().keep_start_record().unwrap();
        let start = home.record()["start"].clone();
        (start["tensors_sha256"].as_str().unwrap().to_string(), start["file_sha256"].clone())
    };
    let (other, _) = digest(1);
    let (first, _) = digest(0);
    assert_ne!(first, other);
    let _ = std::fs::remove_dir_all(&home.run);
    home.start(cfg()).unwrap().run().unwrap();
    assert_eq!(home.record()["start"]["tensors_sha256"], first);

    // Trained tensors under the header of the start.
    let fake = home.dir.join("fake.folo");
    let header = header(&home.file("initial.folo"));
    rewrite_checkpoint_meta(&home.run.join("weights/last.folo"), &fake, |_, h| *h = header);
    let of = |path: &Path| tensors_sha256(&std::fs::read(path).unwrap()).unwrap();
    let (count, trained) = of(&fake);
    assert_eq!(of(&home.file("initial.folo")), (count, first.clone()));
    assert_ne!(trained, first);
}

#[test]
fn a_resume_stops_when_the_data_or_the_record_is_another() {
    let home = Home::new();
    home.start(cfg()).unwrap().run().unwrap();
    let digest = sha_of(&home.file("record.json"));
    let unchanged = || home.resume().unwrap().keep_start_record().unwrap();
    unchanged();

    let name = |p: &Path| p.file_name().unwrap().to_str().unwrap().to_string();
    let (picture, val) = (home.picture("train"), home.picture("val"));
    let label = home.ds.join("labels/train").join(name(&picture)).with_extension("txt");
    for file in [&picture, &val, &label, &home.ds.join("data.yaml")] {
        let restore = change(file);
        // As an ordinary error of the run, which does no step.
        let mut t = home.resume().unwrap();
        let e = error(t.run());
        assert!(e.contains(&name(file)) && e.contains("other content") && t.epoch == 1, "{e}");
        restore();
    }
    // Another number of training images stops a resume without a record too.
    for (split, want) in [("train", "the dataset has 7"), ("val", "images/val/zzz.png is new")] {
        let new = home.ds.join("images").join(split).join("zzz.png");
        std::fs::copy(&picture, &new).unwrap();
        let e = error(home.resume().and_then(|mut t| t.keep_start_record()));
        assert!(e.contains(want), "{e}");
        std::fs::remove_file(new).unwrap();
    }

    for file in ["record.json", "inputs.sha256", "train.txt", "val.txt", "initial.folo"] {
        let restore = change(&home.file(file));
        let e = error(home.resume().unwrap().keep_start_record());
        assert!(e.contains(&format!("start/{file} is not the file")), "{e}");
        restore();
    }
    unchanged();
    let (kept, aside) = (home.run.join(START_RECORD_DIR), home.dir.join("aside"));
    std::fs::rename(&kept, &aside).unwrap();
    let e = error(home.resume().unwrap().keep_start_record());
    assert!(e.contains("cannot go on without it") && e.contains("start/record.json"), "{e}");
    assert!(!kept.exists());
    std::fs::rename(&aside, &kept).unwrap();
    unchanged();
    assert_eq!(sha_of(&home.file("record.json")), digest);

    // A checkpoint that lost the entry gets no new record, and one continued by an older version no longer has it.
    let (last, edited) = (home.run.join("weights/last.folo"), home.dir.join("edited.folo"));
    let resumed = |mutate: fn(&mut BTreeMap<String, String>)| {
        rewrite_checkpoint_meta(&last, &edited, |_, h| mutate(h));
        Trainer::resume(&edited, home.data(), home.until(2), ResumeOverrides::default()).unwrap()
    };
    let mut t = resumed(|h| drop(h.remove(Metadata::START_RECORD)));
    assert!(error(t.keep_start_record()).contains("cannot be made after the start"));
    let mut t = resumed(|h| {
        let mut train: Value = serde_json::from_str(&h["folo.train"]).unwrap();
        train.as_object_mut().unwrap().remove("start_record").unwrap();
        h.insert("folo.train".into(), train.to_string());
    });
    t.keep_start_record().unwrap();
    assert!(!t.extra_meta.contains_key(Metadata::START_RECORD));
    assert!(t.pending_logs.iter().any(|(_, m)| m.contains("no longer name the record")));
}

#[test]
fn a_record_that_cannot_be_written_stops_the_run_before_its_first_step() {
    let home = Home::new();
    let blocked = || {
        let _ = std::fs::remove_dir_all(&home.run);
        std::fs::create_dir_all(&home.run).unwrap();
        std::fs::write(home.run.join(START_RECORD_DIR), "a file in the way").unwrap();
    };
    blocked();
    let mut t = home.start(cfg()).unwrap();
    let (start, place) = (snap_bytes(t.model(), ""), home.run.join(START_RECORD_DIR).display().to_string());
    assert!(error(t.run()).contains(&place));
    let no_step = |t: &Trainer| t.epoch == 0 && snap_bytes(t.model(), "") == start;
    assert!(no_step(&t) && !home.run.join("weights/last.folo").exists());

    let devices = || vec![Device::Cpu, Device::Cpu];
    let mut t = LocalSwarmTrainer::new(cfg(), devices(), home.data(), home.until(1)).unwrap();
    assert!(error(t.run()).contains(&place));
    assert!(t.trainers.len() == 2 && t.trainers.iter().all(no_step));

    // Without the obstacle, two workers share one record, which a resume of both compares.
    std::fs::remove_file(home.run.join(START_RECORD_DIR)).unwrap();
    LocalSwarmTrainer::new(cfg(), devices(), home.data(), home.until(1)).unwrap().run().unwrap();
    let digest = sha_of(&home.file("record.json"));
    let last = home.run.join("weights/last.folo");
    let resume = |epoch| {
        LocalSwarmTrainer::resume(
            &last,
            devices(),
            home.data(),
            home.until(epoch),
            ResumeOverrides::default(),
        )
    };
    resume(2).unwrap().run().unwrap();
    assert_eq!((entry(&last), sha_of(&home.file("record.json"))), (Some(digest.clone()), digest));
    let _ = change(&home.picture("train"));
    let mut t = resume(3).unwrap();
    assert!(error(t.run()).contains("other content") && t.trainers.iter().all(|t| t.epoch == 2));
}

/// Changes a file when an epoch ends.
struct ChangeAfter(u32, PathBuf);
impl EpochHook for ChangeAfter {
    fn pauses(&mut self, epoch: u32) -> bool {
        epoch == self.0
    }
    fn pause(&mut self, _epoch: u32, _stop: &AtomicBool) {
        let _ = change(&self.1);
    }
}

#[test]
fn a_picture_that_changes_during_the_run_stops_it_unless_memory_holds_the_old_one() {
    let home = Home::new();
    let run = |split: Option<&str>, cache| {
        let _ = std::fs::remove_dir_all(&home.run);
        let picture = home.picture(split.unwrap_or("train"));
        let old = std::fs::read(&picture).unwrap();
        let after_epoch: Option<Box<dyn EpochHook>> =
            split.map(|_| Box::new(ChangeAfter(1, picture.clone())) as Box<dyn EpochHook>);
        let opts = TrainOptions { cache, after_epoch, ..home.until(0) };
        let mut t = Trainer::new(cfg(), home.data(), opts).unwrap();
        let result = t.run().map(|s| (s.epochs_completed, snap_bytes(t.model(), "")));
        std::fs::write(&picture, old).unwrap();
        (result, picture)
    };
    let whole = run(None, CacheMode::None).0.unwrap();
    assert_eq!(whole.0, 3);
    for split in ["train", "val"] {
        let (result, picture) = run(Some(split), CacheMode::None);
        match result.unwrap_err() {
            Error::Data(DataError::Changed { path, .. }) => assert_eq!(path, picture),
            e => panic!("{e}"),
        }
    }
    assert!(run(Some("train"), CacheMode::Ram).0.unwrap() == whole);
}

#[test]
fn files_outside_of_the_dataset_are_named_with_their_digest() {
    let home = Home::new();
    let model = |name: &str, seed: u64| {
        let path = home.dir.join("somebody").join(name);
        let mc = ModelConfig::new("n", 2).unwrap();
        FoloModel::with_rng(mc, &mut Rng::seed(seed)).unwrap().save(&path).unwrap();
        path
    };
    let (start, teacher) = (model("start.folo", 1), model("teacher.folo", 2));
    let bank = home.features(&home.names(), 3);

    let distill = DistillConfig {
        vfm_dir: Some(bank.display().to_string()),
        vfm_gain: 1.0,
        ..DistillConfig::new(teacher.display().to_string())
    };
    let cfg = TrainConfig { distill: Some(distill), ..cfg() };
    let new = || {
        let _ = std::fs::remove_dir_all(&home.run);
        Trainer::new(cfg.clone(), home.data(), TrainOptions { weights: Some(start.clone()), ..home.until(1) })
            .unwrap()
    };
    new().run().unwrap();
    let named = |file: &str, path: &Path| json!({"file": file, "sha256": sha_of(path)});
    assert_eq!(
        home.record()["outside"],
        json!({
            "weights": named("start.folo", &start),
            "teachers": [named("teacher.folo", &teacher)],
            "features": [
                named("features/meta.json", &bank.join("meta.json")),
                named("features/features.bin", &bank.join("features.bin")),
            ],
            "matched_features": {"images": 6, "sha256": sha256_hex(b"0 0\n0 1\n0 2\n0 3\n0 4\n0 5\n")},
        })
    );
    let text = std::fs::read_to_string(home.file("record.json")).unwrap();
    assert!(!text.contains("somebody"), "{text}");

    // The start weights are not read again, the others have to stay.
    std::fs::remove_file(&start).unwrap();
    home.resume().unwrap().keep_start_record().unwrap();
    let mut bin = std::fs::read(bank.join("features.bin")).unwrap();
    *bin.last_mut().unwrap() = 4;
    std::fs::write(bank.join("features.bin"), bin).unwrap();
    assert!(error(home.resume().unwrap().keep_start_record()).contains("cached features"));
    model("teacher.folo", 3);
    let overrides = ResumeOverrides { new_teacher: true, ..Default::default() };
    let last = home.run.join("weights/last.folo");
    let mut t = Trainer::resume(last, home.data(), home.until(2), overrides).unwrap();
    assert!(error(t.keep_start_record()).contains("teachers"));
    drop(t);

    // The settings and the record cannot disagree about a random start.
    model("start.folo", 1);
    let mut t = new();
    t.cfg.transfer = false;
    assert!(error(t.keep_start_record()).contains("transfer=false"));
    assert!(!home.file("record.json").exists());
}

/// The record is about the features that the run reads, not about what is in their folder later.
#[test]
fn the_record_has_the_features_that_are_open_and_which_picture_got_which() {
    let mut home = Home::new();
    let names = home.names();
    // Both folders have records for the pictures, except for the last one. Which fit depends on the dataset's folder.
    let of = |ds: &str| names[..5].iter().map(|n| format!("{ds}/images/train/{n}")).collect::<Vec<_>>();
    let files = [of("shapes"), of("moved")].concat();
    let bank = home.features(&files, 3);
    let distill = DistillConfig::new_vfm(bank.display().to_string(), 1.0);
    let cfg = TrainConfig { distill: Some(distill), ..cfg() };
    let shas = || ["meta.json", "features.bin"].map(|f| sha_of(&bank.join(f)));
    let recorded = |home: &Home| {
        let record = home.record();
        [0usize, 1].map(|i| record["outside"]["features"][i]["sha256"].as_str().unwrap().to_string())
    };
    let first = shas();

    // Other files take their place before the first step.
    let other = [of("moved"), of("shapes")].concat();
    let mut t = home.start(cfg.clone()).unwrap();
    home.features(&other, 4);
    assert!(shas().iter().zip(&first).all(|(a, b)| a != b));
    t.keep_start_record().unwrap();
    assert_eq!(recorded(&home), first);
    drop(t);

    std::fs::remove_dir_all(&home.run).unwrap();
    home.features(&files, 3);
    home.start(cfg.clone()).unwrap().run().unwrap();
    assert_eq!(recorded(&home), first);
    assert_eq!(
        home.record()["outside"]["matched_features"],
        json!({"images": 5, "sha256": sha256_hex(b"0 0\n0 1\n0 2\n0 3\n0 4\n-\n")})
    );
    home.resume().unwrap().keep_start_record().unwrap();
    // A resume that opened others is refused, although the right ones are back when it compares.
    home.features(&files, 4);
    let mut t = home.resume().unwrap();
    home.features(&files, 3);
    assert!(error(t.keep_start_record()).contains("cached features (distill.vfm_dir)"));
    drop(t);

    // In another folder the same pictures get the other records.
    let moved = home.ds.with_file_name("moved");
    let back = std::mem::replace(&mut home.ds, moved);
    std::fs::rename(&back, &home.ds).unwrap();
    let e = error(home.resume().unwrap().keep_start_record());
    assert!(e.contains("other cached features than at the start"), "{e}");
    std::fs::rename(&home.ds, &back).unwrap();
    home.ds = back;
    home.resume().unwrap().keep_start_record().unwrap();

    // All workers read one bank, so the record is about every one of them.
    std::fs::remove_dir_all(&home.run).unwrap();
    let devices = || vec![Device::Cpu, Device::Cpu];
    let one_bank = |t: &LocalSwarmTrainer| {
        let bank = |t: &Trainer| t.loader.config().vfm.clone().unwrap();
        Arc::ptr_eq(&bank(&t.trainers[0]), &bank(&t.trainers[1]))
    };
    let mut t = LocalSwarmTrainer::new(cfg, devices(), home.data(), home.until(1)).unwrap();
    assert!(one_bank(&t));
    t.run().unwrap();
    assert_eq!(recorded(&home), first);
    let last = home.run.join("weights/last.folo");
    let t =
        LocalSwarmTrainer::resume(last, devices(), home.data(), home.until(2), ResumeOverrides::default());
    assert!(one_bank(&t.unwrap()));
}

#[test]
fn a_part_of_the_dataset_and_left_out_pictures_are_recorded() {
    let home = Home::new();
    let picture = home.picture("train");
    let name = picture.file_stem().unwrap().to_str().unwrap();
    std::fs::write(home.ds.join(format!("labels/train/{name}.txt")), "0 0.5 wide 0.1 0.1\n").unwrap();
    home.start(TrainConfig { fraction: 0.6, ..cfg() }).unwrap().keep_start_record().unwrap();
    let data = home.record()["data"].clone();
    assert_eq!(
        data["left_out"],
        json!([{
            "image": format!("images/train/{name}.png"),
            "file": format!("labels/train/{name}.txt"),
            "reason": "broken_label",
        }])
    );
    // Everything that was read is in the list, and the members of the split are those that the run uses.
    assert_eq!((&data["files"], &data["train"]["images"]), (&json!(17), &json!(3)));
    assert_eq!(std::fs::read_to_string(home.file("train.txt")).unwrap().lines().count(), 3);
}

#[test]
fn what_cannot_be_recorded_is_refused_at_the_start() {
    let home = Home::new();
    let refused = |data: TrainData, opts: TrainOptions| error(Trainer::new(cfg(), data, opts));
    let no_folder = TrainOptions { run_dir: None, ..home.until(1) };
    assert!(refused(home.data(), no_folder).contains("needs a run folder"));
    let disk =
        TrainOptions { cache: CacheMode::Disk, cache_dir: Some(home.dir.join("cache")), ..home.until(1) };
    assert!(refused(home.data(), disk).contains("--cache disk"));
    let plain = || split(folo_data::open(&home.ds).unwrap());
    let other = TrainData { val: home.data().val, ..home.data() };
    for data in [
        plain(),
        other,
        TrainData { val: plain().val, ..home.data() },
        synthetic_data(5, &["circle"], 1, 0.2),
    ] {
        assert!(refused(data, home.until(1)).contains("open_recorded"));
    }
    assert!(!home.run.join(START_RECORD_DIR).exists());
}
