//! Seeded inputs for the diagnostic plots. The `plots` bench includes this file too.

use folo_api::Loss;
use folo_data::{BBox, Image};
use folo_test_support::FixtureRng;
use folo_vision::plots::{self, BoxOverlay, EpochRecord};
use folo_vision::preset::COCO_CLASSES;
use folo_vision::{Detection, EvalReport, Evaluator, Truth, Xyxy};

/// Scores `images` images with boxes of `nc` classes. Three in four are found, one in ten of those as another class.
pub fn evaluate(nc: usize, images: usize) -> EvalReport {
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

/// The name of a plot and what draws it.
pub type Named<'a> = (&'static str, Box<dyn Fn() -> Image + 'a>);

/// The inputs of a large run: 80 classes, 300 epochs, 32,000 labels and a batch of 16 images of 640 by 640 pixels.
pub struct Large {
    report: EvalReport,
    epochs: Vec<EpochRecord>,
    labels: Vec<Vec<BBox>>,
    images: Vec<Image>,
    overlays: Vec<Vec<BoxOverlay>>,
}

impl Large {
    pub fn new() -> Self {
        let mut rng = FixtureRng::new(3);
        let train_loss = Loss { box_: 1.0, cls: 2.0, dfl: 3.0, total: 6.0 };
        let mut epoch = |epoch| {
            let v = rng.f32();
            EpochRecord { epoch, train_loss, precision: v, recall: v, map50: v, map50_95: v }
        };
        let epochs = (1..=300).map(&mut epoch).collect();
        let mut label = |_| BBox::new(rng.below(80) as u32, rng.f32(), rng.f32(), 0.2 * rng.f32(), rng.f32());
        let labels: Vec<Vec<BBox>> = (0..4000).map(|_| (0..8).map(&mut label).collect()).collect();
        let overlay = |b: &BBox| BoxOverlay {
            bbox: Xyxy::from_array(b.pixel_xyxy(640, 640)),
            class: b.class,
            conf: Some(0.5),
        };
        Large {
            report: evaluate(80, 60),
            epochs,
            overlays: labels[..16].iter().map(|l| l.iter().map(overlay).collect()).collect(),
            labels,
            images: vec![Image::new(640, 640, [90, 120, 90]); 16],
        }
    }

    /// Every plot of the run by name.
    pub fn plots(&self) -> [Named<'_>; 7] {
        let names = &COCO_CLASSES;
        [
            ("training results", Box::new(|| plots::plot_training_results(&self.epochs))),
            ("PR curve", Box::new(|| plots::plot_pr_curve(&self.report, names))),
            ("F1 curve", Box::new(|| plots::plot_f1_curve(&self.report, names))),
            ("confusion matrix", Box::new(|| plots::plot_confusion_matrix(&self.report, names, false))),
            ("normalized matrix", Box::new(|| plots::plot_confusion_matrix(&self.report, names, true))),
            ("labels", Box::new(|| plots::plot_label_correlogram(&self.labels, names))),
            ("mosaic", Box::new(|| plots::plot_batch_mosaic(&self.images, &self.overlays, names, 16))),
        ]
    }
}
