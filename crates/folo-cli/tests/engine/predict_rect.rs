//! `folo predict --rect` for the tasks besides detection, compared with the library on a wide and a tall picture.

use std::slice;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::Image;
use folo_data::dataset::obb::unletterbox;
use folo_data::dataset::pose::KeypointLayout;
use folo_nn::Module;
use folo_nn::io::ModelConfig;
use folo_vision::depth::{DepthRange, FoloDepthModel};
use folo_vision::obb::{FoloObbModel, ObbNmsConfig};
use folo_vision::pose::FoloPoseModel;
use folo_vision::segment::{FoloSegmentModel, SegPredictConfig};
use folo_vision::{InputSize, NmsConfig};
use serde_json::{Value, json};

use crate::common::{Cli, assert_match, events_of, varr, vf};

const SIDE: u32 = 64;
/// The sizes of the pictures, and their inputs without the padding that they do not need.
const PICTURES: [(&str, [u32; 2], [u32; 2]); 2] =
    [("wide.png", [200, 70], [64, 32]), ("tall.png", [31, 77], [32, 64])];
const OBJECTS: &str = "--conf 0.001 --iou 0.7 --max-det 9";

/// The numbers of each object in a picture, or those of its map.
type Found = Vec<Vec<f32>>;

fn numbers(v: &Value, keys: &[&str]) -> Vec<f32> {
    keys.iter().map(|key| vf(&v[*key]) as f32).collect()
}

fn boxes(record: &Value, read: impl Fn(&Value) -> Vec<f32>) -> Found {
    varr(&record["boxes"]).iter().map(read).collect()
}

/// A model whose results depend on the picture: one pass in training mode fits its running statistics.
fn warmed_up<M: Module, T>(model: M, forward: impl Fn(&M, &Tensor) -> folo_vision::Result<T>) -> M {
    let _guard = no_grad();
    model.train();
    forward(&model, &Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(5))).unwrap();
    model.eval();
    model
}

/// Runs `@<task>.folo` on both pictures. `read` takes the numbers from a record, and `library` gives those of the
/// pictures of one call.
fn check(
    t: &Cli,
    task: &str,
    flags: &str,
    read: impl Fn(&Value) -> Found,
    library: impl Fn(&[Image], InputSize) -> Vec<Found>,
) {
    let pictures = PICTURES.map(|(name, ..)| folo_data::read_image(&t.join(name)).unwrap());
    let run = |more: &str, rect: bool| -> Vec<Found> {
        let command =
            format!("predict --model @{task}.folo @wide.png @tall.png --imgsz {SIDE} {flags} {more}");
        let lines = t.lines(&command);
        assert_match(
            lines.last().unwrap(),
            json!({ "event": "done", "task": task, "images": 2, "imgsz": SIDE, "rect": rect }),
        );
        events_of(&lines, "prediction").into_iter().map(&read).collect()
    };
    let alone = |size: InputSize| -> Vec<Found> {
        pictures.iter().flat_map(|picture| library(slice::from_ref(picture), size)).collect()
    };

    let (square, trimmed) = (run("", false), run("--rect", true));
    assert_eq!(square, alone(SIDE.into()), "{task}");
    assert_eq!(trimmed, alone(InputSize::rect(SIDE)), "{task} with --rect");
    for (square, trimmed) in square.iter().zip(&trimmed) {
        assert!(!square.is_empty() && square != trimmed, "{task}: nothing was compared");
    }
    // The two need different inputs, so a batch of both gets the square.
    assert_eq!(run("--rect --batch 2", true), library(&pictures, SIDE.into()), "{task} in one batch");
}

#[test]
fn models_of_every_task_trim_the_padding_when_asked() {
    let t = Cli::new("predict-rect").cpu();
    for (name, [w, h], trimmed) in PICTURES {
        assert_eq!(InputSize::rect(SIDE).letterbox(w, h).out, trimmed);
        let pixel = |x: u32, y: u32| [x * 5 + y, y * 7, (x * x + 3 * y) / 4].map(|v| (v % 256) as u8);
        image::RgbImage::from_fn(w, h, |x, y| image::Rgb(pixel(x, y))).save(t.join(name)).unwrap();
    }
    let config = ModelConfig { bn_momentum: 0.9, ..ModelConfig::new("n", 2).unwrap() };
    let rng = &mut Rng::seed(1);
    let nms = NmsConfig { conf: 0.001, iou: 0.7, max_det: 9, ..Default::default() };

    let mut model = warmed_up(FoloSegmentModel::new(&config, rng).unwrap(), |m, x| m.forward(x));
    model.save(t.join("segment.folo")).unwrap();
    model.fuse().unwrap();
    let cfg = SegPredictConfig { nms: nms.clone(), ..Default::default() };
    check(
        &t,
        "segment",
        OBJECTS,
        |record| {
            boxes(record, |b| {
                [numbers(b, &["x1", "y1", "x2", "y2", "score"]), numbers(&b["mask"], &["area"])].concat()
            })
        },
        |pictures, size| {
            let found = model.predict(pictures, size, &cfg).unwrap();
            let numbers = |s: &folo_vision::segment::SegDetection| {
                let b = s.detection.bbox;
                vec![b.x1, b.y1, b.x2, b.y2, s.detection.score, s.mask.count() as f32]
            };
            found.iter().map(|found| found.iter().map(numbers).collect()).collect()
        },
    );

    let layout = KeypointLayout::new([4, 3], None).unwrap();
    let mut model = warmed_up(FoloPoseModel::new(&config, layout, rng).unwrap(), |m, x| m.forward(x));
    model.save(t.join("pose.folo")).unwrap();
    model.fuse().unwrap();
    check(
        &t,
        "pose",
        OBJECTS,
        |record| {
            boxes(record, |b| {
                let points = varr(&b["keypoints"]).iter().flat_map(varr).map(|v| vf(v) as f32);
                numbers(b, &["x1", "y1", "x2", "y2", "score"]).into_iter().chain(points).collect()
            })
        },
        |pictures, size| {
            let found = model.predict(pictures, size, &nms).unwrap();
            let numbers = |p: &folo_vision::pose::PoseDetection| {
                let b = p.detection.bbox;
                let points = p.keypoints.iter().flat_map(|k| [k.x, k.y, k.score]);
                [b.x1, b.y1, b.x2, b.y2, p.detection.score].into_iter().chain(points).collect()
            };
            found.iter().map(|found| found.iter().map(numbers).collect()).collect()
        },
    );

    let mut model = warmed_up(FoloObbModel::with_rng(&config, rng).unwrap(), |m, x| Ok(m.forward(x)?));
    model.save(t.join("obb.folo")).unwrap();
    model.fuse().unwrap();
    let nms = ObbNmsConfig { conf: 0.001, iou: 0.7, max_det: 9, ..Default::default() };
    check(
        &t,
        "obb",
        OBJECTS,
        |record| boxes(record, |b| numbers(b, &["cx", "cy", "w", "h", "angle", "score"])),
        |pictures, size| {
            let (input, letterboxes) = model.network_input(pictures, size).unwrap();
            let found = model.detect(&input, &nms).unwrap();
            let in_picture = |found: Vec<folo_vision::obb::ObbDetection>, lb| {
                let turned = found.iter().filter_map(|d| Some((unletterbox(&d.bbox, lb)?, d.score)));
                turned.map(|(b, score)| vec![b.cx, b.cy, b.w, b.h, b.angle, score]).collect()
            };
            found.into_iter().zip(&letterboxes).map(|(found, lb)| in_picture(found, lb)).collect()
        },
    );

    let range = DepthRange { min_depth: 0.5, max_depth: 8.0 };
    let mut model = warmed_up(FoloDepthModel::new(&config, range, rng).unwrap(), |m, x| m.forward(x));
    model.save(t.join("depth.folo")).unwrap();
    model.fuse().unwrap();
    check(
        &t,
        "depth",
        "",
        |record| vec![numbers(&record["depth"], &["min", "mean", "max"])],
        |pictures, size| {
            let maps = model.predict(pictures, size).unwrap();
            let summary = |map: &folo_data::dataset::depth::DepthMap| {
                let depths = || map.data.iter().copied();
                let mean = depths().map(f64::from).sum::<f64>() / map.data.len() as f64;
                let (min, max) = (depths().fold(f32::MAX, f32::min), depths().fold(0.0, f32::max));
                vec![vec![min, mean as f32, max]]
            };
            maps.iter().map(summary).collect()
        },
    );
}
