//! Evaluation & training plots: files written, non-blank PNG decode, determinism, and IO error handling.

use std::path::Path;
use std::sync::Arc;

use folo_api::{Epoch, Loss, ValMetrics};
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{BBox, Dataset, Image, Sample, Split};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::model::{Detector, FoloModel, ModelConfig};
use folo_vision::plots::{self, EpochRecord};
use folo_vision::preset::COCO_CLASSES;
use folo_vision::val::{ValConfig, validate, validate_rect_detector};
use folo_vision::{Detection, Evaluator, Truth, Xyxy};

use super::plot_inputs::{Large, evaluate};

const EVAL_FILES: [&str; 4] =
    ["PR_curve.png", "F1_curve.png", "confusion_matrix.png", "confusion_matrix_normalized.png"];

fn drawn(img: &Image) -> f64 {
    let px = img.data.as_chunks::<3>().0;
    px.iter().filter(|p| **p != [255; 3]).count() as f64 / px.len() as f64
}

fn names(paths: &[std::path::PathBuf]) -> Vec<&str> {
    paths.iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect()
}

fn shapes(images: usize) -> Arc<dyn Dataset> {
    Arc::new(
        SyntheticDataset::new(
            SyntheticConfig {
                images,
                imgsz: 64,
                classes: vec!["circle".into(), "square".into()],
                val_fraction: 0.0,
                ..SyntheticConfig::default()
            },
            Split::Train,
        )
        .unwrap(),
    )
}

struct Unread(Arc<dyn Dataset>);
impl Dataset for Unread {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn get(&self, index: usize) -> folo_data::Result<Sample> {
        panic!("image {index} was read")
    }
    fn boxes(&self, index: usize) -> &[BBox] {
        self.0.boxes(index)
    }
    fn class_names(&self) -> &[String] {
        self.0.class_names()
    }
    fn split(&self) -> Split {
        self.0.split()
    }
}

#[test]
fn eval_run_large_and_validation_plots_with_io_errors() {
    let dir = TestDir::new("plots-all");
    for (nc, images) in [(0, 0), (3, 20), (80, 60)] {
        let report = if images == 0 { Evaluator::new(nc).compute() } else { evaluate(nc, images) };
        let out = dir.path().join(format!("runs/{nc}-{images}"));
        let files = plots::write_eval_plots(&out, &report, &COCO_CLASSES[..nc]).unwrap();
        assert_eq!(names(&files), EVAL_FILES);
        for f in &files {
            let img = folo_data::read_image(f).unwrap();
            assert!((0.001..0.99).contains(&drawn(&img)) && img.width <= 1400 && img.height <= 1400);
        }
    }

    let epochs: Vec<EpochRecord> = (1..=6u32)
        .map(|n| {
            EpochRecord::from(&Epoch {
                epoch: n,
                train_loss: Loss {
                    box_: 2.0 / n as f32,
                    cls: 1.0 / n as f32,
                    dfl: 1.0,
                    total: 4.0 / n as f32,
                },
                val: ValMetrics {
                    map50: 0.1 * n as f32,
                    map50_95: 0.05 * n as f32,
                    precision: 0.5,
                    recall: 0.4,
                    per_class: vec![],
                    best_f1_conf: None,
                },
                duration_s: 1.0,
            })
        })
        .collect();
    let run_dir = dir.path().join("run");
    let files = plots::write_run_plots(&run_dir, &epochs, Some(&evaluate(3, 8)), &COCO_CLASSES[..3]).unwrap();
    assert_eq!((names(&files)[0], &names(&files)[1..]), ("results.png", EVAL_FILES.as_slice()));
    assert_eq!(folo_data::read_image(&files[0]).unwrap(), plots::plot_training_results(&epochs));

    let (weak, strong) = (evaluate(3, 20), {
        let mut e = Evaluator::new(3);
        let t = Truth { bbox: Xyxy::new(10., 10., 60., 60.), class: 1 };
        e.add_image(&[Detection { bbox: t.bbox, score: 0.9, class: 1 }], &[t]);
        e.compute()
    });
    assert_ne!(
        plots::plot_pr_curve(&weak, &COCO_CLASSES[..3]),
        plots::plot_pr_curve(&strong, &COCO_CLASSES[..3])
    );
    assert!(
        plots::plot_confusion_matrix(&strong, &COCO_CLASSES[..3], true)
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|p| **p == [0x07, 0x36, 0x57])
            .count()
            > 8_000
    );
    for (name, draw) in Large::new().plots() {
        let img = draw();
        assert!((0.001..=1.0).contains(&drawn(&img)) && img == draw(), "{name}");
    }

    // Validation plots + IO error fails before reading images
    let model = FoloModel::new(ModelConfig::new("n", 2).unwrap()).unwrap();
    model.eval();
    let ds = shapes(3);
    let ls = |p: &Path| {
        let mut v: Vec<_> = std::fs::read_dir(p).unwrap().map(|f| f.unwrap().path()).collect();
        v.sort();
        v
    };
    let cfg = ValConfig { workers: 0, keep_detections: true, ..ValConfig::new(64, 2) };
    let plain = validate(&model, ds.clone(), &cfg).unwrap();
    let out = dir.path().join("val");
    let drawn_too = validate(&model, ds.clone(), &cfg.clone().with_plots_dir(out.clone())).unwrap();
    assert_eq!((&plain.report, &plain.detections), (&drawn_too.report, &drawn_too.detections));
    let mut expected: Vec<_> = EVAL_FILES.map(|f| out.join(f)).to_vec();
    expected.sort();
    assert_eq!(ls(&out), expected);
    assert_eq!(
        folo_data::read_image(&out.join(plots::PR_CURVE_FILE)).unwrap(),
        plots::plot_pr_curve(&plain.report, ds.class_names())
    );

    let (det, blocked) = (Detector::from(model), dir.path().join("blocked"));
    std::fs::create_dir_all(blocked.join(plots::F1_CURVE_FILE)).unwrap();
    let unread: Arc<dyn Dataset> = Arc::new(Unread(ds));
    for bad in [out.join(plots::PR_CURVE_FILE), blocked] {
        assert_eq!(
            validate_rect_detector(
                &det,
                unread.clone(),
                &ValConfig { plots_dir: Some(bad), ..cfg.clone() },
                false
            )
            .unwrap_err()
            .code(),
            "io_error"
        );
    }
}
