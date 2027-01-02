//! `classes`, `single_cls` and `fraction`: a run on a view gives the bits of a run on a dataset that was cut by hand.

use folo_data::{CacheMode, InMemoryDataset, Sample};
use folo_test_support::TestDir;

use super::*;

const CLASSES: [&str; 3] = ["circle", "square", "triangle"];

crate::short_fns!(
    fn strings(list: &[&str]) -> Vec<String> => list.iter().map(|s| (*s).to_string()).collect();
    fn cfg() -> TrainConfig => small_cfg(OptimizerChoice::Adamw);
    fn data() -> TrainData => synthetic_data(15, &CLASSES, 5, 0.2);
);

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

crate::short_fns!(
    fn run(cfg: TrainConfig, data: TrainData) -> (Trainer, TrainSummary) => { let mut t = new_tr(cfg, data); let s = t.run().unwrap(); (t, s) };
    #[track_caller] fn assert_same_run(a: &(Trainer, TrainSummary), b: &(Trainer, TrainSummary)) => { assert!(snap_bytes(a.0.detector(), "") == snap_bytes(b.0.detector(), "")); assert_eq!((&a.0.data.classes, &a.0.best_metrics), (&b.0.data.classes, &b.0.best_metrics)); };
);

#[test]
fn views_match_hand_cut_datasets_and_reject_invalid() {
    let view = run(TrainConfig { classes: Some(strings(&["2", "circle"])), ..cfg() }, data());
    assert_same_run(
        &view,
        &run(cfg(), by_hand(&["circle", "triangle"], |c| [Some(0), None, Some(1)][c as usize], |_| true)),
    );
    let single = run(TrainConfig { single_cls: true, ..cfg() }, data());
    assert_same_run(&single, &run(cfg(), by_hand(&["object"], |_| Some(0), |_| true)));
    let part = TrainConfig { fraction: 0.5, ..cfg() };
    let frac = run(part.clone(), data());
    let whole = data();
    let kept: Vec<_> = (0..frac.0.data.train.len()).map(|i| frac.0.data.train.boxes(i).to_vec()).collect();
    assert_eq!((kept.len(), frac.0.data.val.len()), (6, 3));
    assert_same_run(
        &frac,
        &run(cfg(), by_hand(&CLASSES, Some, |i| kept.iter().any(|b| b == whole.train.boxes(i)))),
    );
    let other = new_tr(TrainConfig { seed: 1, ..part }, data());
    assert!((0..6).any(|i| other.data.train.boxes(i) != &kept[i][..]));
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
    let swarm = LocalSwarmTrainer::new(
        TrainConfig { fraction: 0.01, ..cfg() },
        vec![Device::Cpu; 2],
        data(),
        TrainOptions::default(),
    );
    assert!(swarm.err().unwrap().to_string().contains("one training image per worker"));
    let json = serde_json::to_value(cfg()).unwrap();
    for key in ["classes", "single_cls", "fraction"] {
        assert!(json.get(key).is_none(), "{key}");
    }
    let back: TrainConfig = serde_json::from_value(json).unwrap();
    assert_eq!((back.classes, back.single_cls, back.fraction), (None, false, 1.0));
    let t = new_tr(cfg(), data());
    assert_eq!(super::super::view::summary(&t.cfg, &t.data), None);
}

#[test]
fn a_resumed_run_and_local_swarm_keep_their_view() {
    let part = TrainConfig { classes: Some(strings(&["square"])), fraction: 0.7, seed: 4, ..cfg() };
    let t = assert_bit_exact_resume(part, data(), "view-resume", |t| {
        let ckpt = folo_nn::io::ModelFile::open(t.last_saved.as_ref().unwrap().0.clone()).unwrap();
        assert_eq!(ckpt.metadata().classes, ["square"]);
        let train = &ckpt.checkpoint().unwrap().train;
        assert_eq!(
            (&train["classes"], &train["fraction"], &train[TRAIN_IMAGES_KEY]),
            (&serde_json::json!(["square"]), &serde_json::json!(0.7), &serde_json::json!(8))
        );
    });
    assert_eq!(t.data.train.len(), 8);
    let sp = TrainConfig { single_cls: true, fraction: 0.7, ..cfg() };
    let devices = || vec![Device::Cpu; 2];
    let dir = TestDir::new("view-swarm");
    let opts = |after_epoch| TrainOptions { cache: CacheMode::Ram, after_epoch, ..opts_dir(&dir) };
    let mut whole =
        LocalSwarmTrainer::new(sp.clone(), devices(), data(), TrainOptions { run_dir: None, ..opts(None) })
            .unwrap();
    whole.run().unwrap();
    let mut first =
        LocalSwarmTrainer::new(sp, devices(), data(), opts(Some(Box::new(StopAfter(1))))).unwrap();
    assert_eq!(first.run().unwrap().epochs_completed, 1);
    let mut rest = swarm_resume(dir.join("weights/last.folo"), devices(), data(), opts(None)).unwrap();
    rest.run().unwrap();
    for t in rest.trainers.iter().chain(&whole.trainers) {
        assert_eq!((t.data.train.len(), &t.data.classes[..]), (8, &strings(&["object"])[..]));
    }
    assert!(snap_bytes(rest.trainers[0].detector(), "") == snap_bytes(whole.trainers[0].detector(), ""));
}
