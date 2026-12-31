//! Seeded inputs for the diagnostic plots. The `plots` bench includes this file too.

use std::sync::Arc;

use folo_api::Loss;
use folo_data::dataset::obb::ObbBox;
use folo_data::dataset::seg::{BitMask, rasterize_polygon};
use folo_data::{BBox, Image};
use folo_test_support::FixtureRng;
use folo_vision::classify::ClassificationResult;
use folo_vision::plots::{
    self, BoxOverlay, EpochRecord, KeypointOverlay, ObbOverlay, PoseOverlay, SegmentOverlay,
};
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

/// The inputs of a large run: 80 classes, 300 epochs, 32,000 labels and a batch of 16 images of 640 by 640 pixels with 8
/// objects each, which also have a mask, 17 keypoints and a rotated box.
pub struct Large {
    report: EvalReport,
    epochs: Vec<EpochRecord>,
    labels: Vec<Vec<BBox>>,
    images: Vec<Image>,
    overlays: Vec<Vec<BoxOverlay>>,
    masks: Vec<Vec<BitMask>>,
    poses: Vec<Vec<PoseOverlay>>,
    rotated: Vec<Vec<ObbOverlay>>,
    results: Vec<ClassificationResult>,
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
        let overlays: Vec<Vec<BoxOverlay>> =
            labels[..16].iter().map(|l| l.iter().map(overlay).collect()).collect();
        let classes: Arc<[String]> = COCO_CLASSES.map(String::from).into();
        let mut result = |_| {
            let scores: Vec<f32> = (0..80).map(|_| rng.f32().powi(8)).collect();
            let sum: f32 = scores.iter().sum();
            ClassificationResult::new(scores.iter().map(|s| s / sum).collect(), classes.clone())
        };
        Large {
            report: evaluate(80, 60),
            epochs,
            masks: overlays.iter().map(|l| l.iter().map(ellipse).collect()).collect(),
            poses: overlays.iter().map(|l| l.iter().map(pose).collect()).collect(),
            rotated: overlays.iter().map(|l| l.iter().map(turned).collect()).collect(),
            results: (0..16).map(&mut result).collect(),
            overlays,
            labels,
            images: vec![Image::new(640, 640, [90, 120, 90]); 16],
        }
    }

    /// Every plot of the run by name.
    pub fn plots(&self) -> [Named<'_>; 11] {
        let names = &COCO_CLASSES;
        let segments = move || -> Vec<Vec<SegmentOverlay<'_>>> {
            let images = self.overlays.iter().zip(&self.masks);
            images
                .map(|(o, m)| {
                    o.iter().zip(m).map(|(&object, mask)| SegmentOverlay { object, mask }).collect()
                })
                .collect()
        };
        [
            ("training results", Box::new(|| plots::plot_training_results(&self.epochs))),
            ("PR curve", Box::new(|| plots::plot_pr_curve(&self.report, names))),
            ("F1 curve", Box::new(|| plots::plot_f1_curve(&self.report, names))),
            ("confusion matrix", Box::new(|| plots::plot_confusion_matrix(&self.report, names, false))),
            ("normalized matrix", Box::new(|| plots::plot_confusion_matrix(&self.report, names, true))),
            ("labels", Box::new(|| plots::plot_label_correlogram(&self.labels, names))),
            ("mosaic", Box::new(|| plots::plot_batch_mosaic(&self.images, &self.overlays, names, 16))),
            (
                "segment mosaic",
                Box::new(move || plots::draw_segment_mosaic(&self.images, &segments(), names, 16)),
            ),
            (
                "pose mosaic",
                Box::new(|| {
                    plots::draw_pose_mosaic(&self.images, &self.poses, plots::skeleton_limbs(17), names, 16)
                }),
            ),
            ("OBB mosaic", Box::new(|| plots::draw_obb_mosaic(&self.images, &self.rotated, names, 16))),
            (
                "classify grid",
                Box::new(|| plots::draw_classify_grid(&self.images, &self.results, &[3; 16], 5, 16)),
            ),
        ]
    }
}

/// Points on the ellipse inside a box.
fn around(b: &Xyxy, points: usize) -> impl Iterator<Item = [f32; 2]> {
    let (cx, cy, rx, ry) =
        ((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0, (b.x2 - b.x1) / 2.0, (b.y2 - b.y1) / 2.0);
    (0..points).map(move |i| {
        let (sin, cos) = (i as f32 / points as f32 * std::f32::consts::TAU).sin_cos();
        [cx + rx * cos, cy + ry * sin]
    })
}

fn ellipse(o: &BoxOverlay) -> BitMask {
    rasterize_polygon(&around(&o.bbox, 32).collect::<Vec<_>>(), 640, 640)
}

/// Seventeen keypoints on the ellipse, some of them hidden or missing.
fn pose(o: &BoxOverlay) -> PoseOverlay {
    let point =
        |(i, [x, y]): (usize, [f32; 2])| (i % 7 != 6).then_some(KeypointOverlay { x, y, hidden: i % 5 == 4 });
    PoseOverlay { object: *o, keypoints: around(&o.bbox, 17).enumerate().map(point).collect() }
}

fn turned(o: &BoxOverlay) -> ObbOverlay {
    let (b, angle) = (&o.bbox, o.class as f32 * 0.1);
    let (cx, cy, w, h) = ((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0, b.x2 - b.x1, b.y2 - b.y1);
    ObbOverlay { bbox: ObbBox { cx, cy, w, h, angle }, class: o.class, conf: o.conf }
}
