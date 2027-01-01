//! The note about classes of only a few pixels: when a new run logs it, and what it says.

use folo_data::{BBox, Dataset, Image, InMemoryDataset, Sample, Split};
use folo_test_support::TestDir;

use super::super::object_size::{small_class_note, tiny_box_area};
use super::*;

/// Images of one size (`None`: unknown), each with its boxes as `(class, width, height)` in pixels of that image.
struct Boxes {
    size: Option<(u32, u32)>,
    images: Vec<Vec<BBox>>,
    scores: Option<Vec<f32>>,
}

impl Boxes {
    fn new(size: (u32, u32), boxes: &[(u32, f32, f32)]) -> Self {
        let scaled = |&(class, w, h): &(u32, f32, f32)| {
            BBox::new(class, 0.5, 0.5, w / size.0 as f32, h / size.1 as f32)
        };
        Self { size: Some(size), images: boxes.iter().map(|b| vec![scaled(b)]).collect(), scores: None }
    }
}

impl Dataset for Boxes {
    fn len(&self) -> usize {
        self.images.len()
    }
    fn get(&self, _index: usize) -> folo_data::Result<Sample> {
        unreachable!("the note opens no image")
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        &self.images[index]
    }
    fn weights(&self, _index: usize) -> Option<&[f32]> {
        self.scores.as_deref()
    }
    fn class_names(&self) -> &[String] {
        &[]
    }
    fn split(&self) -> Split {
        Split::Train
    }
    fn image_size(&self, _index: usize) -> Option<(u32, u32)> {
        self.size
    }
}

/// `n` square boxes of `px` pixels.
fn squares(class: u32, n: usize, px: f32) -> Vec<(u32, f32, f32)> {
    vec![(class, px, px); n]
}

fn note_at(imgsz: u32, train: &dyn Dataset) -> Option<String> {
    let classes = ["ball", "human", "car", "never"].map(String::from);
    small_class_note(train, &classes, &TrainConfig { imgsz, ..TrainConfig::default() })
}

fn note(boxes: &[(u32, f32, f32)]) -> Option<String> {
    note_at(640, &Boxes::new((640, 640), boxes))
}

#[test]
fn the_note_names_the_smallest_class_and_counts_the_others() {
    let boxes = [squares(1, 12, 3.0), squares(2, 30, 40.0)].concat();
    assert_eq!(
        note(&boxes).unwrap(),
        "note: the objects of class `human` are only about 3.0 px in size at --imgsz 640 (median of 12 training \
         boxes, root of width times height). Objects this small can be hard to detect. A larger --imgsz may help, but \
         training then takes longer and needs more memory"
    );
    let two = note(&[boxes.clone(), squares(0, 10, 4.5)].concat()).unwrap();
    assert!(two.contains("`human`") && two.contains(" One more class is below 5 px. "), "{two}");
    let three = note(&[boxes, squares(0, 10, 4.5), squares(3, 10, 2.0)].concat()).unwrap();
    assert!(three.contains("`never`") && three.contains(" 2 more classes are below 5 px. "), "{three}");
}

#[test]
fn only_a_median_below_the_limit_of_enough_boxes_gets_the_note() {
    assert!(note(&squares(0, 10, 4.9)).is_some());
    assert_eq!(note(&squares(0, 10, 5.1)), None);
    // 5/640 and its products are exact, so this class is at the limit and not below it.
    assert_eq!(note(&squares(0, 10, 5.0)), None);
    assert_eq!(note(&squares(0, 9, 3.0)), None, "too few boxes");
    assert_eq!(note(&[]), None);
    // The median decides, not the mean: one large box changes nothing, and neither do a few small ones.
    assert!(note(&[squares(0, 10, 3.0), squares(0, 1, 600.0)].concat()).is_some());
    assert_eq!(note(&[squares(0, 10, 3.0), squares(0, 11, 30.0)].concat()), None);
    // With an even number of boxes, the median is the mean of the two in the middle: 4.5 and 5.5 px.
    let halves = |large: f32| note(&[squares(0, 5, large), squares(0, 5, 3.0)].concat());
    assert!(halves(6.0).unwrap().contains("about 4.5 px"));
    assert_eq!(halves(8.0), None);
    // A long thin box counts with the root of its area: 2 × 8 px is 4 px, and 2 × 18 px is 6 px.
    assert!(note(&[(0, 2.0, 8.0); 10]).unwrap().contains("about 4.0 px"));
    assert_eq!(note(&[(0, 2.0, 18.0); 10]), None);
    // Boxes without an area, with negative sides, or of a class that does not exist do not count.
    assert_eq!(
        note(&[squares(0, 9, 3.0), squares(0, 5, 0.0), squares(0, 5, -3.0), squares(7, 20, 3.0)].concat()),
        None
    );
}

#[test]
fn sizes_are_those_after_the_letterbox() {
    let boxes = squares(0, 10, 8.0);
    // 1280 × 720 shrinks by half at 640 on both sides, and not at all at 1280.
    let wide = Boxes::new((1280, 720), &boxes);
    assert!(note_at(640, &wide).unwrap().contains("about 4.0 px in size at --imgsz 640 "));
    assert_eq!(note_at(1280, &wide), None);
    // The letterbox enlarges a small image: 3 px become 6.
    let small = Boxes::new((320, 320), &squares(0, 10, 3.0));
    assert_eq!(note_at(640, &small), None);
    assert!(note_at(320, &small).unwrap().contains("about 3.0 px"));
}

#[test]
fn images_of_unknown_size_and_ignored_boxes_do_not_count() {
    let mut train = Boxes::new((640, 640), &squares(0, 10, 3.0));
    for size in [None, Some((0, 640))] {
        train.size = size;
        assert_eq!(note_at(640, &train), None, "{size:?}");
        // The start value of the box prior takes such images as square instead: (3 / 8)² cells.
        assert!((tiny_box_area(&train, 640, 8).unwrap() - 0.140625).abs() < 1e-6);
    }
    train.size = Some((640, 640));
    train.scores = Some(vec![0.2]);
    let note_below = |below: f32| {
        let mut cfg = TrainConfig { imgsz: 640, ..TrainConfig::default() };
        cfg.loss.pseudo_ignore_below = below;
        small_class_note(&train, &["ball".into()], &cfg)
    };
    assert!(note_below(0.0).is_some());
    assert_eq!(note_below(0.5), None);
}

#[test]
fn a_new_run_logs_the_note_once_and_a_resumed_one_does_not() {
    let data = |px: f32| {
        let boxes = vec![BBox::new(0, 0.5, 0.5, px / 64.0, px / 64.0); 5];
        let sample = Sample { image: Image::new(64, 64, [90; 3]), boxes, weights: None };
        let classes = vec!["dot".to_string()];
        let split =
            |split| InMemoryDataset { samples: vec![sample.clone(); 4], classes: classes.clone(), split };
        TrainData {
            train: Arc::new(split(Split::Train)),
            val: Arc::new(split(Split::Val)),
            classes: classes.clone(),
        }
    };
    let notes = |t: &Trainer| -> Vec<(LogLevel, String)> {
        t.pending_logs.iter().filter(|(_, line)| line.starts_with("note: ")).cloned().collect()
    };
    let new =
        |px: f32| Trainer::new(small_cfg(OptimizerChoice::Adamw), data(px), TrainOptions::default()).unwrap();

    let run = new(3.0);
    let logged = notes(&run);
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert!(logged[0].0 == LogLevel::Info && logged[0].1.contains("`dot`"), "{logged:?}");
    assert!(notes(&new(20.0)).is_empty());

    let dir = TestDir::new("train-object-size");
    let last = dir.join("last.folo");
    run.save_checkpoint(&last).unwrap();
    let resumed =
        Trainer::resume(&last, data(3.0), TrainOptions::default(), ResumeOverrides::default()).unwrap();
    assert!(notes(&resumed).is_empty());
}
