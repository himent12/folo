//! The plots of real evaluations and runs: what lands in the folder, that each file decodes and shows something, and
//! that drawing is deterministic. The `plots` bench measures how long it takes.

use folo_api::{Epoch, Loss, ValMetrics};
use folo_data::Image;
use folo_test_support::TestDir;
use folo_vision::plots::{self, EpochRecord};
use folo_vision::preset::COCO_CLASSES;
use folo_vision::{Detection, Evaluator, Truth, Xyxy};

use super::plot_inputs::{Large, evaluate};

/// Share of the pixels that are not white.
fn drawn(img: &Image) -> f64 {
    let (pixels, _) = img.data.as_chunks::<3>();
    pixels.iter().filter(|p| **p != [255; 3]).count() as f64 / pixels.len() as f64
}

fn names(paths: &[std::path::PathBuf]) -> Vec<&str> {
    paths.iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect()
}

const EVAL_FILES: [&str; 4] =
    ["PR_curve.png", "F1_curve.png", "confusion_matrix.png", "confusion_matrix_normalized.png"];

#[test]
fn evaluation_plots_are_written_for_any_class_count() {
    let dir = TestDir::new("plots-eval");
    for (nc, images) in [(0, 0), (1, 0), (1, 6), (3, 20), (80, 60)] {
        let report = if images == 0 { Evaluator::new(nc).compute() } else { evaluate(nc, images) };
        let out = dir.path().join(format!("runs/{nc}-{images}"));
        let files = plots::write_eval_plots(&out, &report, &COCO_CLASSES[..nc]).unwrap();
        assert_eq!(names(&files), EVAL_FILES);
        for file in &files {
            let img = folo_data::read_image(file).unwrap();
            let share = drawn(&img);
            assert!((0.001..0.99).contains(&share), "{}: {share} drawn", file.display());
            assert!(img.width <= 1400 && img.height <= 1400, "{}: {img:?}", file.display());
        }
        // Nothing but the plots is left, also after writing them again.
        assert_eq!(plots::write_eval_plots(&out, &report, &COCO_CLASSES[..nc]).unwrap(), files);
        assert_eq!(std::fs::read_dir(&out).unwrap().count(), 4);
    }
}

#[test]
fn a_run_adds_its_training_results() {
    let dir = TestDir::new("plots-run");
    let epoch = |n: u32| Epoch {
        epoch: n,
        train_loss: Loss { box_: 2.0 / n as f32, cls: 1.0 / n as f32, dfl: 1.0, total: 4.0 / n as f32 },
        val: ValMetrics {
            map50: 0.1 * n as f32,
            map50_95: 0.05 * n as f32,
            precision: 0.5,
            recall: 0.4,
            per_class: vec![],
            best_f1_conf: None,
        },
        duration_s: 1.0,
    };
    let epochs: Vec<EpochRecord> = (1..=8).map(|n| EpochRecord::from(&epoch(n))).collect();
    assert_eq!((epochs[1].map50_95, epochs[1].train_loss.box_), (0.1, 1.0));
    let files = plots::write_run_plots(dir.path(), &epochs, None, &COCO_CLASSES).unwrap();
    assert_eq!(names(&files), ["results.png"]);
    let files =
        plots::write_run_plots(dir.path(), &epochs, Some(&evaluate(3, 8)), &COCO_CLASSES[..3]).unwrap();
    assert_eq!(names(&files)[0], "results.png");
    assert_eq!(names(&files)[1..], EVAL_FILES);
    let results = folo_data::read_image(&files[0]).unwrap();
    assert_eq!(results, plots::plot_training_results(&epochs));
}

#[test]
fn a_better_model_changes_the_curves() {
    let (weak, strong) = (evaluate(3, 20), {
        let mut e = Evaluator::new(3);
        let truth = Truth { bbox: Xyxy::new(10.0, 10.0, 60.0, 60.0), class: 1 };
        e.add_image(&[Detection { bbox: truth.bbox, score: 0.9, class: 1 }], &[truth]);
        e.compute()
    });
    let classes = &COCO_CLASSES[..3];
    assert_ne!(plots::plot_pr_curve(&weak, classes), plots::plot_pr_curve(&strong, classes));
    assert_ne!(plots::plot_f1_curve(&weak, classes), plots::plot_f1_curve(&strong, classes));
    assert_eq!(plots::plot_f1_curve(&weak, classes), plots::plot_f1_curve(&weak, classes));
    // A perfect detector: its normalised diagonal cell is the darkest shade, and the cell beside it is empty.
    let matrix = plots::plot_confusion_matrix(&strong, classes, true);
    let count = |c: [u8; 3]| matrix.data.as_chunks::<3>().0.iter().filter(|p| **p == c).count();
    assert!(count([0x07, 0x36, 0x57]) > 8_000, "one filled cell of 95 by 95 pixels");
}

#[test]
fn a_large_run_draws_the_same_twice() {
    let large = Large::new();
    for (name, draw) in large.plots() {
        let img = draw();
        assert!((0.001..=1.0).contains(&drawn(&img)), "{name} is blank");
        assert_eq!(img, draw(), "{name}");
    }
}
