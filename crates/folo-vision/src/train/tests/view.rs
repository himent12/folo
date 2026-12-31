//! `classes`, `single_cls` and `fraction`: a run on a view gives the bits of a run on a dataset that was cut by hand.

use folo_data::{CacheMode, InMemoryDataset, Sample};
use folo_test_support::TestDir;

use super::*;

const CLASSES: [&str; 3] = ["circle", "square", "triangle"];

fn strings(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

fn cfg() -> TrainConfig {
    small_cfg(OptimizerChoice::Adamw)
}

fn data() -> TrainData {
    synthetic_data(15, &CLASSES, 5, 0.2)
}

/// `data()` as separate samples: `map` changes the classes, `keep` chooses training images.
fn by_hand(names: &[&str], map: impl Fn(u32) -> Option<u32>, keep: impl Fn(usize) -> bool) -> TrainData {
    let whole = data();
    let cut = |ds: &Arc<dyn Dataset>, keep: &dyn Fn(usize) -> bool| -> Arc<dyn Dataset> {
        let sample = |i| {
            let s = ds.get(i).unwrap();
            let boxes =
                s.boxes.into_iter().filter_map(|b| Some(folo_data::BBox { class: map(b.class)?, ..b }));
            Sample { image: s.image, boxes: boxes.collect(), weights: None }
        };
        let samples = (0..ds.len()).filter(|&i| keep(i)).map(sample).collect();
        Arc::new(InMemoryDataset { samples, classes: strings(names), split: ds.split() })
    };
    TrainData { train: cut(&whole.train, &keep), val: cut(&whole.val, &|_| true), classes: strings(names) }
}

fn run(cfg: TrainConfig, data: TrainData, opts: TrainOptions) -> (Trainer, TrainSummary) {
    let mut t = Trainer::new(cfg, data, opts).unwrap();
    let s = t.run().unwrap();
    (t, s)
}

#[track_caller]
fn assert_same_run(a: &(Trainer, TrainSummary), b: &(Trainer, TrainSummary)) {
    assert!(snap_bytes(a.0.detector(), "") == snap_bytes(b.0.detector(), ""));
    assert_eq!(a.0.data.classes, b.0.data.classes);
    assert_eq!(a.0.best_metrics, b.0.best_metrics);
}

#[test]
fn selected_classes_train_like_a_dataset_that_has_only_them() {
    let view = run(
        TrainConfig { classes: Some(strings(&["2", "circle"])), ..cfg() },
        data(),
        TrainOptions::default(),
    );
    let map = |c| [Some(0), None, Some(1)][c as usize];
    let hand = run(cfg(), by_hand(&["circle", "triangle"], map, |_| true), TrainOptions::default());
    assert_same_run(&view, &hand);
}

#[test]
fn single_cls_trains_like_a_dataset_with_one_class() {
    let view = run(TrainConfig { single_cls: true, ..cfg() }, data(), TrainOptions::default());
    let hand = run(cfg(), by_hand(&["object"], |_| Some(0), |_| true), TrainOptions::default());
    assert_same_run(&view, &hand);
}

#[test]
fn a_fraction_trains_on_fewer_images_and_validates_on_all() {
    let part = TrainConfig { fraction: 0.5, ..cfg() };
    let view = run(part.clone(), data(), TrainOptions::default());
    let whole = data();
    let kept: Vec<_> = (0..view.0.data.train.len()).map(|i| view.0.data.train.boxes(i).to_vec()).collect();
    assert_eq!((kept.len(), view.0.data.val.len()), (6, 3));
    let hand = by_hand(&CLASSES, Some, |i| kept.iter().any(|b| b == whole.train.boxes(i)));
    assert_same_run(&view, &run(cfg(), hand, TrainOptions::default()));
    let other = Trainer::new(TrainConfig { seed: 1, ..part }, data(), TrainOptions::default()).unwrap();
    assert!((0..6).any(|i| other.data.train.boxes(i) != &kept[i][..]));
}

#[test]
fn a_resumed_run_keeps_its_view() {
    let part = TrainConfig { classes: Some(strings(&["square"])), fraction: 0.7, seed: 4, ..cfg() };
    let t = assert_bit_exact_resume(part, data(), "view-resume", |t| {
        let ckpt = folo_nn::io::ModelFile::open(t.last_saved.as_ref().unwrap().0.clone()).unwrap();
        assert_eq!(ckpt.metadata().classes, ["square"]);
        let train = &ckpt.checkpoint().unwrap().train;
        assert_eq!(
            (&train["classes"], &train["fraction"]),
            (&serde_json::json!(["square"]), &serde_json::json!(0.7))
        );
        assert_eq!(train[TRAIN_IMAGES_KEY], 8);
    });
    assert_eq!(t.data.train.len(), 8);
}

/// The workers get the view once, before the shared RAM cache is made for it.
#[test]
fn a_local_swarm_trains_and_resumes_on_the_view() {
    let part = TrainConfig { single_cls: true, fraction: 0.7, ..cfg() };
    let devices = || vec![Device::Cpu, Device::Cpu];
    let dir = TestDir::new("view-swarm");
    let opts = |after_epoch| TrainOptions {
        run_dir: Some(dir.to_path_buf()),
        cache: CacheMode::Ram,
        after_epoch,
        ..TrainOptions::default()
    };
    let mut whole =
        LocalSwarmTrainer::new(part.clone(), devices(), data(), TrainOptions { run_dir: None, ..opts(None) })
            .unwrap();
    whole.run().unwrap();
    let mut first =
        LocalSwarmTrainer::new(part, devices(), data(), opts(Some(Box::new(StopAfter(1))))).unwrap();
    assert_eq!(first.run().unwrap().epochs_completed, 1);
    let last = dir.join("weights/last.folo");
    let mut rest =
        LocalSwarmTrainer::resume(last, devices(), data(), opts(None), ResumeOverrides::default()).unwrap();
    rest.run().unwrap();
    for t in rest.trainers.iter().chain(&whole.trainers) {
        assert_eq!((t.data.train.len(), &t.data.classes[..]), (8, &strings(&["object"])[..]));
    }
    assert!(snap_bytes(rest.trainers[0].detector(), "") == snap_bytes(whole.trainers[0].detector(), ""));
}

#[test]
fn views_that_cannot_be_made_are_refused() {
    let refused =
        |cfg: TrainConfig| Trainer::new(cfg, data(), TrainOptions::default()).err().unwrap().to_string();
    assert!(
        refused(TrainConfig { classes: Some(strings(&["hexagon"])), ..cfg() }).contains("0 circle, 1 square")
    );
    assert!(refused(TrainConfig { classes: Some(vec![]), ..cfg() }).contains("empty"));
    for bad in [0.0, 1.5, f64::NAN] {
        assert!(refused(TrainConfig { fraction: bad, ..cfg() }).contains("fraction"), "{bad}");
        assert!(TrainConfig { fraction: bad, ..cfg() }.validate().is_err());
    }
    let tiny = TrainConfig { fraction: 0.01, ..cfg() };
    let swarm = LocalSwarmTrainer::new(tiny, vec![Device::Cpu; 2], data(), TrainOptions::default());
    assert!(swarm.err().unwrap().to_string().contains("one training image per worker"));
}

#[test]
fn the_defaults_leave_no_trace_in_the_config() {
    let json = serde_json::to_value(cfg()).unwrap();
    for key in ["classes", "single_cls", "fraction"] {
        assert!(json.get(key).is_none(), "{key}");
    }
    let back: TrainConfig = serde_json::from_value(json).unwrap();
    assert_eq!((back.classes, back.single_cls, back.fraction), (None, false, 1.0));
    let t = Trainer::new(cfg(), data(), TrainOptions::default()).unwrap();
    assert_eq!(super::super::view::summary(&t.cfg, &t.data), None);
}
