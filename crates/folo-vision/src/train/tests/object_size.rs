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
fn small_class_note_rules_and_letterbox_scaling() {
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
    assert!(note(&squares(0, 10, 4.9)).is_some());
    for none_case in [
        squares(0, 10, 5.1),
        squares(0, 10, 5.0),
        squares(0, 9, 3.0),
        vec![],
        [squares(0, 10, 3.0), squares(0, 11, 30.0)].concat(),
        vec![(0, 2.0, 18.0); 10],
        [squares(0, 9, 3.0), squares(0, 5, 0.0), squares(0, 5, -3.0), squares(7, 20, 3.0)].concat(),
    ] {
        assert_eq!(note(&none_case), None);
    }
    assert!(note(&[squares(0, 10, 3.0), squares(0, 1, 600.0)].concat()).is_some());
    let halves = |large: f32| note(&[squares(0, 5, large), squares(0, 5, 3.0)].concat());
    assert!(halves(6.0).unwrap().contains("about 4.5 px") && halves(8.0).is_none());
    assert!(note(&[(0, 2.0, 8.0); 10]).unwrap().contains("about 4.0 px"));
    let wide = Boxes::new((1280, 720), &squares(0, 10, 8.0));
    assert!(note_at(640, &wide).unwrap().contains("about 4.0 px in size at --imgsz 640 "));
    assert_eq!(note_at(1280, &wide), None);
    let small = Boxes::new((320, 320), &squares(0, 10, 3.0));
    assert!(note_at(640, &small).is_none() && note_at(320, &small).unwrap().contains("about 3.0 px"));
    let mut train = Boxes::new((640, 640), &squares(0, 10, 3.0));
    for size in [None, Some((0, 640))] {
        train.size = size;
        assert_eq!(note_at(640, &train), None, "{size:?}");
        assert!((tiny_box_area(&train, 640, 8).unwrap() - 0.140625).abs() < 1e-6);
    }
    (train.size, train.scores) = (Some((640, 640)), Some(vec![0.2]));
    let note_below = |below: f32| {
        let mut cfg = TrainConfig { imgsz: 640, ..TrainConfig::default() };
        cfg.loss.pseudo_ignore_below = below;
        small_class_note(&train, &["ball".into()], &cfg)
    };
    assert!(note_below(0.0).is_some() && note_below(0.5).is_none());
}

#[test]
fn a_new_run_logs_the_note_once_and_a_resumed_one_does_not() {
    let data = |px: f32| {
        let boxes = vec![BBox::new(0, 0.5, 0.5, px / 64.0, px / 64.0); 5];
        let sample = Sample { image: Image::new(64, 64, [90; 3]), boxes, weights: None };
        let classes = vec!["dot".to_string()];
        let split = |s| {
            Arc::new(InMemoryDataset { samples: vec![sample.clone(); 4], classes: classes.clone(), split: s })
        };
        TrainData { train: split(Split::Train), val: split(Split::Val), classes }
    };
    let notes = |t: &Trainer| -> Vec<(LogLevel, String)> {
        t.pending_logs.iter().filter(|(_, line)| line.starts_with("note: ")).cloned().collect()
    };
    let new = |px: f32| new_tr(small_cfg(OptimizerChoice::Adamw), data(px));
    let run = new(3.0);
    let logged = notes(&run);
    assert!(
        logged.len() == 1 && logged[0].0 == LogLevel::Info && logged[0].1.contains("`dot`"),
        "{logged:?}"
    );
    assert!(notes(&new(20.0)).is_empty());
    let dir = TestDir::new("train-object-size");
    let last = dir.join("last.folo");
    run.save_checkpoint(&last).unwrap();
    assert!(notes(&resume_plain(&last, data(3.0), TrainOptions::default()).unwrap()).is_empty());
}
