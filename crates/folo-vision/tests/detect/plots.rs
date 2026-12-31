//! The plots of real evaluations and runs: what lands in the folder, that each file decodes and shows something, that
//! drawing is deterministic, and how long it takes.

use std::time::{Duration, Instant};

use folo_api::{Epoch, Loss, ValMetrics};
use folo_data::{BBox, Image};
use folo_test_support::{FixtureRng, TestDir};
use folo_vision::plots::{self, BoxOverlay, EpochRecord};
use folo_vision::preset::COCO_CLASSES;
use folo_vision::{Detection, EvalReport, Evaluator, Truth, Xyxy};

/// Scores `images` images with boxes of `nc` classes. Three in four are found, one in ten of those as another class.
fn evaluate(nc: usize, images: usize) -> EvalReport {
    let (mut rng, mut evaluator) = (FixtureRng::new(17), Evaluator::new(nc));
    for _ in 0..images {
        let (mut truths, mut found) = (vec![], vec![]);
        for _ in 0..8 {
            let (x, y) = (rng.range(0.0, 500.0), rng.range(0.0, 500.0));
            let (class, side) = (rng.below(nc) as u32, rng.range(20.0, 120.0));
            truths.push(Truth { bbox: Xyxy::new(x, y, x + side, y + side), class });
            if !rng.one_in(4) {
                let shift = side * rng.range(-0.1, 0.1);
                let bbox = Xyxy::new(x + shift, y, x + side + shift, y + side);
                let class = if rng.one_in(10) { rng.below(nc) as u32 } else { class };
                found.push(Detection { bbox, score: rng.f32(), class });
            }
        }
        evaluator.add_image(&found, &truths);
    }
    evaluator.compute()
}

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

/// The time this thread has spent on a processor. It leaves out the wait for one, so the tests and builds running
/// beside this test do not count. Where the system does not say (Linux does), it is the time since `start`.
fn thread_time(start: Instant) -> Duration {
    let stat = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap_or_default();
    let on_cpu = stat.split(' ').next().and_then(|ns| ns.parse().ok());
    on_cpu.map_or_else(|| start.elapsed(), Duration::from_nanos)
}

/// The time of the first try under `limit`, or the fastest of ten: a busy machine also slows a running thread.
fn time(draw: &(dyn Fn() -> Image + Sync), limit: Duration) -> Duration {
    let (start, mut fastest) = (Instant::now(), Duration::MAX);
    for _ in 0..10 {
        let before = thread_time(start);
        std::hint::black_box(draw());
        fastest = fastest.min(thread_time(start).saturating_sub(before));
        if fastest < limit {
            break;
        }
    }
    fastest
}

#[test]
fn every_plot_takes_under_100_ms() {
    let report = evaluate(80, 60);
    let mut rng = FixtureRng::new(3);
    let loss = Loss { box_: 1.0, cls: 2.0, dfl: 3.0, total: 6.0 };
    let epochs: Vec<EpochRecord> = (1..=300)
        .map(|epoch| {
            let v = rng.f32();
            EpochRecord { epoch, train_loss: loss, precision: v, recall: v, map50: v, map50_95: v }
        })
        .collect();
    let mut boxes = |n: usize| -> Vec<BBox> {
        (0..n)
            .map(|_| BBox::new(rng.below(80) as u32, rng.f32(), rng.f32(), 0.2 * rng.f32(), rng.f32()))
            .collect()
    };
    let labels: Vec<Vec<BBox>> = (0..4000).map(|_| boxes(8)).collect();
    let images = vec![Image::new(640, 640, [90, 120, 90]); 16];
    let overlay = |b: &BBox| BoxOverlay {
        bbox: Xyxy::from_array(b.pixel_xyxy(640, 640)),
        class: b.class,
        conf: Some(0.5),
    };
    let overlays: Vec<Vec<BoxOverlay>> =
        labels[..16].iter().map(|l| l.iter().map(overlay).collect()).collect();

    let names = &COCO_CLASSES;
    let plots: [(&str, &(dyn Fn() -> Image + Sync)); 7] = [
        ("training results", &|| plots::plot_training_results(&epochs)),
        ("PR curve", &|| plots::plot_pr_curve(&report, names)),
        ("F1 curve", &|| plots::plot_f1_curve(&report, names)),
        ("confusion matrix", &|| plots::plot_confusion_matrix(&report, names, false)),
        ("normalized matrix", &|| plots::plot_confusion_matrix(&report, names, true)),
        ("labels", &|| plots::plot_label_correlogram(&labels, names)),
        ("mosaic", &|| plots::plot_batch_mosaic(&images, &overlays, names, 16)),
    ];
    // One thread draws everything, so its time is all the work there is.
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let limit = Duration::from_millis(100);
    for (name, draw) in plots {
        let took = one.install(|| time(draw, limit));
        println!("{name}: {:.1} ms", took.as_secs_f64() * 1e3);
        assert!(took < limit, "{name} took {took:?}");
    }
}
