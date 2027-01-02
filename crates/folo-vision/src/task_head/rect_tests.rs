//! Network inputs without the padding that an image does not need ([`InputSize::rect`]), for every task, and validation
//! on squares.

use std::fmt::Debug;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::dataset::image_to_chw;
use folo_data::dataset::obb::unletterbox;
use folo_data::dataset::pose::{KeypointLabel, KeypointLayout, PoseLabel, Visibility};
use folo_data::dataset::seg::SegLabel;
use folo_data::dataset::task::{TaskDataset, TaskLabel, TaskSample};
use folo_data::dataset::{depth, semseg};
use folo_data::{BBox, Image, Letterbox, LetterboxOptions};
use folo_nn::{Module, init};

use super::tests::{configs, randomize};
use crate::boxes::Xyxy;
use crate::depth::{DepthEvalConfig, DepthEvaluator, DepthRange, FoloDepthModel, depth_maps};
use crate::model::ModelConfig;
use crate::nms::NmsConfig;
use crate::obb::{FoloObbModel, ObbNmsConfig};
use crate::pose::{FoloPoseModel, PoseEvaluator, PoseTruth, TaskModel, default_sigmas};
use crate::predict::{InputSize, letterbox_on_host, rect_canvas};
use crate::segment::{FoloSegmentModel, SegEvaluator, SegPredictConfig, SegTruth};
use crate::semseg::{FoloSemSegModel, IGNORE_INDEX, SemSegEvaluator, class_masks};
use crate::test_util::f32v;

const SIDE: u32 = 96;
const TRIMMED: InputSize = InputSize::rect(SIDE);
const RANGE: DepthRange = DepthRange { min_depth: 0.5, max_depth: 12.0 };

/// Image sizes, wide and tall, with even and uneven sides, and the input that each gets without needless padding.
const SIZES: [([u32; 2], [u32; 2]); 5] = [
    ([90, 50], [96, 64]),
    ([50, 90], [64, 96]),
    ([101, 33], [96, 32]),
    ([33, 101], [32, 96]),
    ([70, 70], [96, 96]),
];

/// An image without a symmetry, so that exchanged sides or a shift change the results.
fn picture([width, height]: [u32; 2]) -> Image {
    let pixel = |x: u32, y: u32| [x * 5 + y, y * 7, (x * x + 3 * y) / 4].map(|v| (v % 256) as u8);
    let data = (0..height).flat_map(|y| (0..width).flat_map(move |x| pixel(x, y))).collect();
    Image { width, height, data }
}

crate::short_fns!(
    fn pictures() -> Vec<Image> => SIZES[..4].iter().map(|(size, _)| picture(*size)).collect() => "Wide and tall images.";
    fn varies(mask: &semseg::ClassMask) -> bool => mask.data().iter().any(|&c| c != mask.data()[0]);
    fn nms() -> NmsConfig => NmsConfig { conf: 0.01, max_det: 20, ..Default::default() };
    fn layout() -> KeypointLayout => KeypointLayout::new([4, 3], None).unwrap();
);

fn random<M: Module>(model: M, seed: u64) -> M {
    randomize(&model, seed);
    model.eval();
    model
}

/// A model that gives each of our pictures two classes, and not in the same places with and without the padding. Most
/// models give every pixel the same class, the one with the largest bias, and then no input can be told from another.
/// So this tries random models, and shifts between two of the classes, until one will do. None can if `predict` never
/// trims the padding.
fn random_class_maps(cfg: &ModelConfig) -> FoloSemSegModel {
    let _g = no_grad();
    let cfg = ModelConfig { bn_momentum: 0.999, ..cfg.clone() };
    let input = |images: &[Image]| {
        let boxes: Vec<_> = images.iter().map(|i| TRIMMED.letterbox(i.width, i.height)).collect();
        letterbox_on_host(images, &boxes).unwrap()
    };
    let tells_inputs_apart = |model: &FoloSemSegModel| {
        SIZES.iter().all(|(size, _)| {
            let [trimmed, square] = [TRIMMED, SIDE.into()]
                .map(|input| model.predict(&[picture(*size)], input).unwrap().remove(0));
            varies(&trimmed) && varies(&square) && (trimmed != square || size[0] == size[1])
        })
    };
    for seed in 0..50 {
        let model = FoloSemSegModel::new(&cfg, &mut Rng::seed(seed)).unwrap();
        // Batch norm takes the statistics of two pictures without padding, so that what they show reaches the last
        // layer.
        model.train();
        model.forward(&input(&[picture([96, 96]), picture([70, 70])])).unwrap();
        model.eval();
        // By how much class 1 beats class 0, everywhere in our pictures.
        let mut leads = Vec::new();
        for (size, _) in SIZES {
            let scores = f32v(&model.forward(&input(&[picture(size)])).unwrap());
            let (first, others) = scores.split_at(scores.len() / 3);
            leads.extend(first.iter().zip(others).map(|(a, b)| b - a));
        }
        leads.sort_by(f32::total_cmp);
        let bias = model.decoder.out.bias.as_ref().unwrap();
        let fresh = f32v(bias);
        for tenth in [5, 4, 6, 3, 7, 2, 8, 1, 9] {
            // Class 2 never wins.
            let shifted = vec![fresh[0], fresh[1] - leads[leads.len() * tenth / 10], fresh[2] - 100.0];
            init::copy_(bias, &Tensor::from_vec(shifted, [3]).unwrap()).unwrap();
            if tells_inputs_apart(&model) {
                return model;
            }
        }
    }
    panic!("no model tells a trimmed input from a square one");
}

#[test]
fn an_image_gets_the_input_that_detectors_give_it() {
    for ([w, h], out) in SIZES {
        assert_eq!(TRIMMED.letterbox(w, h).out, out);
        assert_eq!(rect_canvas(w, h, SIDE, true), out);
        assert_eq!(InputSize::from(SIDE).letterbox(w, h).out, [SIDE; 2]);
    }
    assert_eq!(InputSize::rect(640).letterbox(1280, 720).out, [640, 384]);
}

/// `predict` against `by_hand`, which gets the input and where the image lies in it.
fn check<T: PartialEq + Debug>(
    predict: impl Fn(&[Image], InputSize) -> Vec<T>,
    by_hand: impl Fn(&Tensor, &[Letterbox]) -> Vec<T>,
) {
    let _g = no_grad();
    for (size, out) in SIZES {
        let image = [picture(size)];
        let options = LetterboxOptions { stride: Some(32), ..Default::default() };
        let boxes = [Letterbox::compute(size[0], size[1], SIDE, SIDE, &options)];
        let input = letterbox_on_host(&image, &boxes).unwrap();
        assert_eq!(input.dims(), [1, 3, out[1] as usize, out[0] as usize]);
        let found = predict(&image, TRIMMED);
        assert!(found == by_hand(&input, &boxes), "{size:?}: not the results of this input");
        // A square image has no padding to trim.
        assert_eq!(found == predict(&image, SIDE.into()), size[0] == size[1], "{size:?}");
    }

    // Images that need different inputs share the square. Images of one shape do not need it.
    let all = pictures();
    assert!(predict(&all, TRIMMED) == predict(&all, SIDE.into()));
    let alike = [picture([90, 50]), picture([180, 100])];
    assert!(predict(&alike, TRIMMED) != predict(&alike, SIDE.into()));
}

#[test]
fn masks_come_from_the_trimmed_input() {
    for cfg in &configs(3) {
        let model = random(FoloSegmentModel::new(cfg, &mut Rng::seed(1)).unwrap(), 2);
        let cfg = SegPredictConfig { nms: nms(), ..Default::default() };
        check(
            |images, size| {
                let found = model.predict(images, size, &cfg).unwrap();
                assert!(found.iter().flatten().any(|d| d.mask.count() > 0), "no masks to compare");
                found
            },
            |x, boxes| crate::segment::postprocess(&model.forward(x).unwrap(), boxes, &cfg).unwrap(),
        );
    }
}

#[test]
fn keypoints_come_from_the_trimmed_input() {
    for cfg in &configs(3) {
        let model = random(FoloPoseModel::new(cfg, layout(), &mut Rng::seed(3)).unwrap(), 4);
        check(
            |images, size| {
                let found = model.predict(images, size, &nms()).unwrap();
                assert!(found.iter().any(|found| !found.is_empty()), "no keypoints to compare");
                found
            },
            |x, boxes| {
                crate::pose::postprocess(&model.forward(x).unwrap(), model.layout(), boxes, &nms()).unwrap()
            },
        );
    }
}

#[test]
fn classes_of_pixels_come_from_the_trimmed_input() {
    for cfg in &configs(3) {
        let model = random_class_maps(cfg);
        check(
            |images, size| {
                let found = model.predict(images, size).unwrap();
                assert!(found.iter().any(varies), "one class everywhere, so nothing to compare");
                let sizes = |mask: &semseg::ClassMask| [mask.width() as u32, mask.height() as u32];
                assert!(found.iter().zip(images).all(|(m, i)| sizes(m) == [i.width, i.height]));
                found
            },
            |x, boxes| class_masks(&model.forward(x).unwrap(), boxes).unwrap(),
        );
    }
}

#[test]
fn depths_come_from_the_trimmed_input() {
    for cfg in &configs(3) {
        let model = random(FoloDepthModel::new(cfg, RANGE, &mut Rng::seed(7)).unwrap(), 8);
        check(
            |images, size| {
                let found = model.predict(images, size).unwrap();
                assert!(found.iter().zip(images).all(|(m, i)| [m.width, m.height] == [i.width, i.height]));
                found
            },
            |x, boxes| depth_maps(&model.forward(x).unwrap(), boxes).unwrap(),
        );
    }
}

#[test]
fn oriented_boxes_come_from_the_trimmed_input() {
    // Without the IoU head of `configs`, which is for upright boxes.
    for cfg in [ModelConfig::new("n", 3), ModelConfig::new_v2("n", 3)].map(Result::unwrap) {
        let mut model = random(FoloObbModel::new(&cfg).unwrap(), 9);
        model.set_imgsz(SIDE);
        let nms = ObbNmsConfig { conf: 0.01, max_det: 20, ..Default::default() };
        let options = LetterboxOptions { stride: Some(32), ..Default::default() };
        for (size, [w, h]) in SIZES {
            let image = picture(size);
            let lb = Letterbox::compute(size[0], size[1], SIDE, SIDE, &options);
            let input = image_to_chw(&lb.apply(&image, options.pad_value));
            let input = Tensor::from_vec(input, [1, 3, h as usize, w as usize]).unwrap();
            let mut want = model.detect(&input, &nms).unwrap().remove(0);
            want.retain_mut(|d| unletterbox(&d.bbox, &lb).map(|b| d.bbox = b).is_some());
            let found = model.predict_at(&image, TRIMMED, &nms).unwrap();
            assert!(!found.is_empty() && found == want, "{size:?}: not the results of this input");
            let square = model.predict(&image, &nms).unwrap();
            assert_eq!(model.predict_at(&image, SIDE, &nms).unwrap(), square);
            assert_eq!(found == square, size[0] == size[1], "{size:?}");
        }
    }
}

/// Sizes that no model takes and images without pixels are errors, as a square and trimmed.
#[test]
fn impossible_inputs_are_errors() {
    let cfg = &configs(3)[0];
    let masks = random(FoloSegmentModel::new(cfg, &mut Rng::seed(1)).unwrap(), 2);
    let turned = random(FoloObbModel::new(cfg).unwrap(), 9);
    let refused = |image: &Image, size: InputSize, why: &str| {
        let errors = [
            masks.predict(std::slice::from_ref(image), size, &Default::default()).unwrap_err(),
            turned.predict_at(image, size, &Default::default()).unwrap_err(),
        ];
        for e in errors {
            assert!(e.to_string().contains(why), "{size:?}: {e}");
        }
    };
    for rect in [false, true] {
        for imgsz in [0, 33] {
            refused(&picture([640, 320]), InputSize { imgsz, rect }, "positive multiple of 32");
        }
        for size in [[0, 0], [0, 20], [20, 0]] {
            refused(&picture(size), InputSize { imgsz: SIDE, rect }, "empty image");
        }
    }
}

/// Images in memory with their labels.
struct Labelled<L: TaskLabel> {
    samples: Vec<TaskSample<L>>,
    classes: Vec<String>,
    layout: L::Layout,
}

impl<L: TaskLabel> Labelled<L> {
    /// `label` gives the labels of an image.
    fn new(classes: &[String], layout: L::Layout, label: impl Fn(&Image) -> Vec<L>) -> Self {
        let samples =
            pictures().into_iter().map(|image| TaskSample { labels: label(&image), image }).collect();
        Labelled { samples, classes: classes.to_vec(), layout }
    }
}

impl<L: TaskLabel> TaskDataset<L> for Labelled<L>
where
    L::Layout: Send + Sync,
{
    crate::short_fns!(
        fn len(&self) -> usize => self.samples.len();
        fn get(&self, index: usize) -> folo_data::Result<TaskSample<L>> => Ok(self.samples[index].clone());
        fn labels(&self, index: usize) -> &[L] => &self.samples[index].labels;
        fn class_names(&self) -> &[String] => &self.classes;
        fn layout(&self) -> &L::Layout => &self.layout;
    );
}

/// A box in pixels, normalised to its image.
fn normalised(b: Xyxy, class: u32, image: &Image) -> BBox {
    let (w, h) = (image.width as f32, image.height as f32);
    BBox {
        class,
        cx: (b.x1 + b.x2) / 2.0 / w,
        cy: (b.y1 + b.y2) / 2.0 / h,
        w: (b.x2 - b.x1) / w,
        h: (b.y2 - b.y1) / h,
    }
}

/// The metrics of models for these tasks were always measured on squares. Trimmed inputs would change them without a
/// word. The labels are what the model finds in the square, so that the metrics tell the two inputs apart.
#[test]
fn validation_of_masks_and_keypoints_stays_on_squares() {
    let (val, cfg) = (NmsConfig::val(), &configs(3)[0]);
    let model = random(FoloSegmentModel::new(cfg, &mut Rng::seed(1)).unwrap(), 2);
    let cfg_val = SegPredictConfig { nms: val.clone(), ..Default::default() };
    let find =
        |image: &Image, size| model.predict(std::slice::from_ref(image), size, &cfg_val).unwrap().remove(0);
    let data = Labelled::new(model.detector.classes(), (), |image| {
        let outline = |d: &crate::segment::SegDetection| {
            let (b, [w, h]) = (d.detection.bbox, [image.width as f32, image.height as f32]);
            let corners = [[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]];
            SegLabel { class: d.detection.class, polygon: corners.map(|[x, y]| [x / w, y / h]).to_vec() }
        };
        find(image, SIDE.into()).iter().take(10).map(outline).collect()
    });
    let by_hand = |size: InputSize| {
        let mut eval = SegEvaluator::new(3);
        for s in &data.samples {
            let truth = |l| SegTruth::from_label(l, s.image.width, s.image.height);
            eval.add_image(&find(&s.image, size), &s.labels.iter().map(truth).collect::<Vec<_>>());
        }
        eval.compute()
    };
    let report = model.validate(&data, SIDE, 1).unwrap();
    assert!(report.boxes.map50_95 > 0.1, "{}", report.boxes.map50_95);
    assert_eq!(report, by_hand(SIDE.into()));
    assert!(report != by_hand(TRIMMED), "the metrics do not tell the inputs apart");

    let model = random(FoloPoseModel::new(cfg, layout(), &mut Rng::seed(3)).unwrap(), 4);
    let find =
        |image: &Image, size| model.predict(std::slice::from_ref(image), size, &val).unwrap().remove(0);
    let data = Labelled::new(model.detector.classes(), layout(), |image| {
        let figure = |d: &crate::pose::PoseDetection| {
            let (w, h) = (image.width as f32, image.height as f32);
            let point = |k: &crate::pose::Keypoint| KeypointLabel::new(k.x / w, k.y / h, Visibility::Visible);
            let bbox = normalised(d.detection.bbox, d.detection.class, image);
            PoseLabel::new(bbox, d.keypoints.iter().map(point).collect(), &layout())
        };
        find(image, SIDE.into()).iter().take(10).map(figure).collect()
    });
    let by_hand = |size: InputSize| {
        let mut eval = PoseEvaluator::new(3, default_sigmas(&layout())).unwrap();
        for s in &data.samples {
            let truth = |l| PoseTruth::from_label(l, s.image.width, s.image.height);
            eval.add_image(&find(&s.image, size), &s.labels.iter().map(truth).collect::<Vec<_>>());
        }
        eval.compute()
    };
    let report = model.validate(&data, SIDE, 1).unwrap();
    assert!(report.boxes.map50_95 > 0.1, "{}", report.boxes.map50_95);
    assert_eq!(report, by_hand(SIDE.into()));
    assert!(report != by_hand(TRIMMED), "the metrics do not tell the inputs apart");
}

/// Images in memory with a map each.
struct Mapped<T> {
    samples: Vec<T>,
    classes: Vec<String>,
}

impl semseg::SemSegDataset for Mapped<semseg::SemSegSample> {
    crate::short_fns!(
        fn len(&self) -> usize => self.samples.len();
        fn get(&self, index: usize) -> folo_data::Result<semseg::SemSegSample> => Ok(self.samples[index].clone());
        fn class_names(&self) -> &[String] => &self.classes;
    );
}

impl depth::DepthDataset for Mapped<depth::DepthSample> {
    crate::short_fns!(
        fn len(&self) -> usize => self.samples.len();
        fn get(&self, index: usize) -> folo_data::Result<depth::DepthSample> => Ok(self.samples[index].clone());
    );
}

#[test]
fn validation_of_maps_stays_on_squares() {
    let cfg = &configs(3)[0];
    let model = random_class_maps(cfg);
    let find =
        |image: &Image, size: InputSize| model.predict(std::slice::from_ref(image), size).unwrap().remove(0);
    let samples = pictures()
        .into_iter()
        .map(|image| semseg::SemSegSample { mask: find(&image, SIDE.into()), image })
        .collect();
    let data = Mapped { samples, classes: model.detector.classes().to_vec() };
    assert_eq!(model.validate(&data, SIDE, 1).unwrap().pixel_accuracy, 1.0);
    let mut eval = SemSegEvaluator::new(3, IGNORE_INDEX).unwrap();
    data.samples.iter().for_each(|s| eval.add_image(&find(&s.image, TRIMMED), &s.mask).unwrap());
    assert!(eval.compute().pixel_accuracy < 1.0, "the metrics do not tell the inputs apart");

    let model = random(FoloDepthModel::new(cfg, RANGE, &mut Rng::seed(7)).unwrap(), 8);
    let find =
        |image: &Image, size: InputSize| model.predict(std::slice::from_ref(image), size).unwrap().remove(0);
    let samples = pictures()
        .into_iter()
        .map(|image| depth::DepthSample { depth: find(&image, SIDE.into()), image })
        .collect();
    let data = Mapped { samples, classes: Vec::new() };
    let eval_cfg = DepthEvalConfig { range: RANGE, ..Default::default() };
    assert_eq!(model.validate(&data, SIDE, 1, &eval_cfg).unwrap().metrics.abs_rel, 0.0);
    let mut eval = DepthEvaluator::new(eval_cfg).unwrap();
    for s in &data.samples {
        eval.add_image(&find(&s.image, TRIMMED), &s.depth).unwrap();
    }
    assert!(eval.compute().metrics.abs_rel > 0.0, "the metrics do not tell the inputs apart");
}
