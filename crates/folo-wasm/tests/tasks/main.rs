//! Native tests of instance and semantic segmentation, pose estimation, oriented boxes, classification, monocular depth
//! and task inspection: parity with `folo_vision`'s own prediction on the CPU and WebGPU, mask formats and their memory bound,
//! options, and files of the wrong task.

#[macro_use]
#[path = "../common/mod.rs"]
mod common;

macro_rules! task_helpers {
    ($load_vis:vis $load:ident($Wasm:ty), $native:ident($Native:ty) $(, imgsz: $imgsz:expr)?) => {
        $load_vis fn $load(bytes: Vec<u8>, backend: BackendChoice) -> $Wasm {
            block_on(<$Wasm>::load(bytes, load_options(backend))).unwrap()
        }

        fn $native(bytes: Vec<u8>) -> $Native {
            let mut m = <$Native>::from_file(&FoloFile::from_bytes(bytes).unwrap(), Purpose::Inference).unwrap();
            m.fuse().unwrap();
            $(m.set_imgsz($imgsz);)?
            m
        }
    };
}

macro_rules! check_webgpu_precision {
    ($Wasm:ty, $cases:expr, |$picture:ident, $model:ident, $want_model:ident, $precision:ident, $tol:ident| $body:block) => {
        if !has_gpu() {
            return;
        }
        let $picture = Picture::new(130, 100);
        for (bytes, $precision, $tol) in $cases {
            let $want_model =
                block_on(<$Wasm>::load(bytes.clone(), load_options(BackendChoice::Cpu))).unwrap();
            let load = LoadOptions { precision: Some($precision), ..load_options(BackendChoice::Webgpu) };
            let $model = block_on(<$Wasm>::load(bytes, load)).unwrap();
            assert_eq!($model.info().precision == $precision, $model.info().precision_fallback.is_none());
            $body
        }
    };
}

mod classify;
mod depth;
mod obb;
mod semseg;

use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::dataset::pose::KeypointLayout;
use folo_data::dataset::seg::{BitMask, rasterize_polygon};
use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::nms::NmsConfig;
use folo_vision::pose::{FoloPoseModel, PoseDetection};
use folo_vision::predict::InputSize;
use folo_vision::segment::{self, FoloSegmentModel, SegDetection, SegPredictConfig};
use folo_vision::{FoloV2Config, ModelConfig};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, Classifier, DepthEstimator, Detector, LoadOptions, MaskRle, ObbDetector,
    PoseEstimator, PoseResult, Precision, SegmentOptions, SegmentResult, Segmenter, SemSegmenter,
    TaskOptions, TrackInputBox, Tracker, inspect_model_task,
};

use common::{
    assert_boxes_close_unordered, assert_json_err_all, block_on, detector_only_bytes, from_json, has_gpu,
    pattern_rgba, randomize, save_to_bytes, sorted_json_keys,
};

const NAMES: [&str; 3] = ["person", "dog", "cat"];
const IMGSZ: u32 = 96;

fn v1() -> ModelConfig {
    ModelConfig::new("n", NAMES.len()).unwrap()
}

/// With an IoU head, whose output takes part in the scores.
fn v2() -> ModelConfig {
    FoloV2Config::new("n", NAMES.len()).unwrap().with_iou_head(true).to_model_config().unwrap()
}

fn names() -> Vec<String> {
    NAMES.map(String::from).to_vec()
}

fn segment_file(config: &ModelConfig, seed: u64) -> Vec<u8> {
    let mut m = FoloSegmentModel::new(config, &mut Rng::seed(seed)).unwrap();
    m.detector.set_classes(names()).unwrap();
    randomize(&m, seed, m.detector.is_v2());
    save_to_bytes("wasm-segment", "m.folo", |p| m.save(p).unwrap())
}

fn pose_file(config: &ModelConfig, kpt_shape: [usize; 2], seed: u64) -> Vec<u8> {
    let layout = KeypointLayout::new(kpt_shape, None).unwrap();
    let mut m = FoloPoseModel::new(config, layout, &mut Rng::seed(seed)).unwrap();
    m.detector.set_classes(names()).unwrap();
    randomize(&m, seed, m.detector.is_v2());
    save_to_bytes("wasm-pose", "m.folo", |p| m.save(p).unwrap())
}

cached_bytes!(segment_v1, segment_file(&v1(), 5));
cached_bytes!(segment_v2, segment_file(&v2(), 6));
cached_bytes!(pose_v1, pose_file(&v1(), [5, 3], 7));
cached_bytes!(pose_v2, pose_file(&v2(), [4, 2], 8));

fn load_options(backend: BackendChoice) -> LoadOptions {
    LoadOptions { backend, model_id: Some("m_1".into()), imgsz: Some(IMGSZ), precision: None }
}

task_helpers!(segmenter(Segmenter), native_segmenter(FoloSegmentModel));
task_helpers!(estimator(PoseEstimator), native_estimator(FoloPoseModel));

/// A picture as the RGBA bytes of JS and as the RGB image of the native API.
struct Picture {
    w: u32,
    h: u32,
    rgba: Vec<u8>,
    rgb: Image,
}

impl Picture {
    fn new(w: u32, h: u32) -> Self {
        let rgba = pattern_rgba(w, h, 40);
        let rgb = rgba_to_image(&rgba, w, h).unwrap();
        Picture { w, h, rgba, rgb }
    }

    fn segment(&self, m: &Segmenter, opts: SegmentOptions) -> SegmentResult {
        block_on(m.predict(&self.rgba, self.w, self.h, opts)).unwrap()
    }

    fn pose(&self, m: &PoseEstimator, opts: TaskOptions) -> PoseResult {
        block_on(m.predict(&self.rgba, self.w, self.h, opts)).unwrap()
    }

    /// The input that `rect: true` stands for.
    fn rect_input(&self) -> (Tensor, Letterbox) {
        let opts = LetterboxOptions { stride: Some(32), ..Default::default() };
        let lb = Letterbox::compute(self.w, self.h, IMGSZ, IMGSZ, &opts);
        let [w, h] = lb.out.map(|v| v as usize);
        let mut data = vec![0.0f32; 3 * w * h];
        lb.apply_planar_f32(&self.rgb, PAD_VALUE, 1.0 / 255.0, &mut data);
        (Tensor::from_vec(data, [1, 3, h, w]).unwrap(), lb)
    }
}

fn scored(d: &folo_vision::nms::Detection) -> ScoredBox {
    let b = d.bbox;
    let name = NAMES[d.class as usize].into();
    ScoredBox { class: d.class, name, score: d.score, x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 }
}

fn mask_of(rle: &MaskRle) -> BitMask {
    let [h, w] = rle.size;
    let mut mask = BitMask::new(w, h);
    let mut at = 0;
    for (i, &n) in rle.counts.iter().enumerate() {
        assert!(n > 0 || i == 0, "an empty run: {:?}", rle.counts);
        for cell in at..at + n as usize {
            if i % 2 == 1 {
                mask.fill_span(cell % h, cell / h, cell / h + 1);
            }
        }
        at += n as usize;
    }
    assert_eq!(at, w * h);
    mask
}

fn assert_masks_match(got: &SegmentResult, rle: &SegmentResult, want: &[SegDetection], what: &str) {
    assert!(want.iter().filter(|d| d.mask.count() > 0).count() > 3, "{what}: needs masks");
    assert_eq!([got.boxes.len(), rle.boxes.len()], [want.len(); 2], "{what}");
    for ((g, r), w) in got.boxes.iter().zip(&rle.boxes).zip(want) {
        assert_eq!((&g.detection, &r.detection), (&scored(&w.detection), &scored(&w.detection)), "{what}");
        assert_eq!((g.area, r.area), (w.mask.count() as f64, w.mask.count() as f64), "{what}");
        let polygons: Vec<Vec<f32>> = segment::mask_polygons(&w.mask).iter().map(|p| p.concat()).collect();
        assert_eq!((g.polygons.as_ref(), g.rle.as_ref()), (Some(&polygons), None), "{what}");
        assert_eq!((r.polygons.as_ref(), &mask_of(r.rle.as_ref().unwrap())), (None, &w.mask), "{what}");
    }
}

fn seg_config(conf: f32, max_det: usize) -> SegPredictConfig {
    SegPredictConfig {
        nms: NmsConfig { conf, iou: 0.6, max_det, ..Default::default() },
        ..Default::default()
    }
}

#[test]
fn masks_are_those_of_native_prediction() {
    let picture = Picture::new(90, 50);
    for (bytes, name) in [(segment_v1(), "v1"), (segment_v2(), "v2")] {
        let model = segmenter(bytes.clone(), BackendChoice::Cpu);
        let reference = native_segmenter(bytes);
        let cfg = seg_config(0.4, 40);
        let run = |rest: &str| {
            ["polygons", "rle"].map(|masks| {
                let opts = format!(r#"{{"conf":0.4,"iou":0.6,"maxDet":40,"masks":"{masks}"{rest}}}"#);
                picture.segment(&model, from_json(&opts))
            })
        };
        let want = reference.predict(std::slice::from_ref(&picture.rgb), IMGSZ, &cfg).unwrap().remove(0);
        let [got, rle] = run(r#","rect":false"#);
        assert_masks_match(&got, &rle, &want, &format!("{name} square"));

        let size = InputSize::rect(IMGSZ);
        assert_eq!(size.letterbox(90, 50).out, [96, 64]);
        let want = reference.predict(std::slice::from_ref(&picture.rgb), size, &cfg).unwrap().remove(0);
        let [got, rle] = run("");
        assert_masks_match(&got, &rle, &want, &format!("{name} rect"));
    }
}

fn assert_poses_match(got: &PoseResult, want: &[PoseDetection], what: &str) {
    assert!(want.len() > 3, "{what}: needs objects");
    assert_eq!(got.boxes.len(), want.len(), "{what}");
    for (g, w) in got.boxes.iter().zip(want) {
        assert_eq!(g.detection, scored(&w.detection), "{what}");
        let points: Vec<_> = w.keypoints.iter().map(|k| [k.x, k.y, k.score]).collect();
        assert_eq!(g.keypoints, points, "{what}");
    }
}

#[test]
fn keypoints_are_those_of_native_prediction() {
    let picture = Picture::new(90, 50);
    for (bytes, shape) in [(pose_v1(), [5, 3]), (pose_v2(), [4, 2])] {
        let model = estimator(bytes.clone(), BackendChoice::Cpu);
        let reference = native_estimator(bytes);
        assert_eq!(model.info().kpt_shape, Some(shape));
        // Every setting that decides which objects stay.
        let nms = NmsConfig {
            conf: 0.45,
            iou: 0.5,
            max_det: 30,
            per_class_conf: Some([(2, 0.4)].into()),
            classes: Some(vec![0, 2]),
            agnostic: true,
            ..Default::default()
        };
        let opts = |rect: &str| -> TaskOptions {
            from_json(&format!(
                r#"{{"conf":0.45,"iou":0.5,"maxDet":30,"perClassConf":{{"2":0.4}},"classes":["person",2],"agnosticNms":true{rect}}}"#
            ))
        };
        let want = reference.predict(std::slice::from_ref(&picture.rgb), IMGSZ, &nms).unwrap().remove(0);
        let got = picture.pose(&model, opts(r#","rect":false"#));
        assert_poses_match(&got, &want, &format!("{shape:?} square"));
        assert!(got.boxes.iter().all(|b| b.detection.class != 1 && b.keypoints.len() == shape[0]));
        if shape[1] == 2 {
            assert!(got.boxes.iter().flat_map(|b| &b.keypoints).all(|k| k[2] == 1.0));
        }

        let size = InputSize::rect(IMGSZ);
        let want = reference.predict(std::slice::from_ref(&picture.rgb), size, &nms).unwrap().remove(0);
        assert_poses_match(&picture.pose(&model, opts("")), &want, &format!("{shape:?} rect"));
    }
}

#[test]
fn masks_of_large_images_are_coarser_but_in_the_same_place() {
    let model = segmenter(segment_v1(), BackendChoice::Cpu);
    let picture = Picture::new(200, 111);
    let run = |masks: &str, size: u32| {
        let opts = format!(r#"{{"conf":0.4,"maxDet":12,"masks":"{masks}","maskSize":{size}}}"#);
        picture.segment(&model, from_json(&opts))
    };
    let full = run("rle", 200);
    assert_eq!(full.boxes[0].rle.as_ref().unwrap().size, [111, 200]);
    let (coarse, outlines) = (run("rle", 50), run("polygons", 50));
    assert_eq!([coarse.boxes.len(), outlines.boxes.len()], [full.boxes.len(); 2]);
    let mut compared = 0;
    for ((f, c), o) in full.boxes.iter().zip(&coarse.boxes).zip(&outlines.boxes) {
        assert_boxes_close_unordered(
            &[c.detection.clone(), o.detection.clone()],
            std::slice::from_ref(&f.detection),
            1e-6,
            1e-2,
            false,
            "boxes do not depend on the mask size",
        );
        let small = mask_of(c.rle.as_ref().unwrap());
        assert_eq!((small.width(), small.height()), (50, 28));
        // Outlines on the coarse grid, drawn at full size, cover the cells of the coarse mask.
        let mut drawn = vec![false; 200 * 111];
        for p in o.polygons.as_ref().unwrap() {
            let points: Vec<[f32; 2]> = p.as_chunks::<2>().0.to_vec();
            assert!(points.iter().all(|[x, y]| (0.0..=200.0).contains(x) && (0.0..=111.0).contains(y)));
            let part = rasterize_polygon(&points, 200, 111);
            drawn.iter_mut().enumerate().for_each(|(i, d)| *d ^= part.get(i % 200, i / 200));
        }
        let (mask, mut agree) = (mask_of(f.rle.as_ref().unwrap()), 0);
        for (i, &d) in drawn.iter().enumerate() {
            let (x, y) = (i % 200, i / 200);
            assert_eq!(d, small.get(x / 4, ((y as f32 + 0.5) * 28.0 / 111.0) as usize), "{x}, {y}");
            agree += u64::from(d && mask.get(x, y));
        }
        assert_eq!(c.area, o.area);
        assert!((c.area - small.count() as f64 * 4.0 * 111.0 / 28.0).abs() < 1e-2);
        if mask.count() > 2000 {
            let union = mask.count() + drawn.iter().filter(|d| **d).count() as u64 - agree;
            assert!(agree as f64 / union as f64 > 0.8, "{agree} of {union}");
            compared += 1;
        }
    }
    assert!(compared > 0, "needs a large mask");

    // The bound on memory: rejected before the network runs, and not reached by the defaults.
    let predict = |json: &str| block_on(model.predict(&picture.rgba, 200, 111, from_json(json)));
    let huge = vec![0; 4 * 8000 * 4];
    let refused = block_on(model.predict(&huge, 8000, 4, from_json(r#"{"maskSize":8192,"maxDet":1000000}"#)));
    assert!(refused.unwrap_err().contains("1000000 masks of 8000x4 can take more than 512 MiB"));
    for bad in [r#"{"maskSize":31}"#, r#"{"maskSize":8193}"#, r#"{"maskThreshold":1.5}"#] {
        assert!(predict(bad).unwrap_err().starts_with("mask_"), "{bad}");
    }
    assert!(predict(r#"{"maskThreshold":1}"#).unwrap().boxes.iter().all(|b| b.area == 0.0));
}

#[test]
fn json_of_options_and_results() {
    let picture = Picture::new(40, 30);
    let (seg, pose) = (segmenter(segment_v1(), BackendChoice::Cpu), estimator(pose_v1(), BackendChoice::Cpu));
    let few: SegmentOptions =
        from_json(r#"{"conf":0.3,"maxDet":2,"masks":null,"maskSize":null,"rect":null,"unknown":1}"#);
    assert_eq!((few.common.conf, few.common.max_det, few.masks), (Some(0.3), Some(2), None));
    let masks = picture.segment(&seg, few);
    let keys = ["backend", "boxes", "device", "image", "model_id", "timing"];
    assert_eq!(sorted_json_keys(&masks), keys);
    assert_eq!((masks.model_id.as_str(), masks.backend, masks.boxes.len()), ("m_1", Backend::Cpu, 2));
    let of_box = ["area", "class", "name", "polygons", "score", "x1", "x2", "y1", "y2"];
    assert_eq!(sorted_json_keys(&masks.boxes[0]), of_box);
    let rle = picture.segment(&seg, from_json(r#"{"conf":0.3,"maxDet":1,"masks":"rle"}"#));
    assert_eq!(sorted_json_keys(rle.boxes[0].rle.as_ref().unwrap()), ["counts", "size"]);
    let poses = picture.pose(&pose, from_json(r#"{"conf":0.3,"maxDet":1}"#));
    assert_eq!(sorted_json_keys(&poses), keys);
    let of_box = ["class", "keypoints", "name", "score", "x1", "x2", "y1", "y2"];
    assert_eq!(sorted_json_keys(&poses.boxes[0]), of_box);

    let turned = obb::detector(obb::obb_v1(), BackendChoice::Cpu);
    let found =
        block_on(turned.predict(&picture.rgba, 40, 30, from_json(r#"{"conf":0.1,"maxDet":1}"#))).unwrap();
    assert_eq!(sorted_json_keys(&found), keys);
    let of_box = ["angle", "class", "corners", "cx", "cy", "h", "name", "score", "w", "x1", "x2", "y1", "y2"];
    assert_eq!(sorted_json_keys(&found.boxes[0]), of_box);
    let whole = classify::classifier(classify::classify_v1(), BackendChoice::Cpu);
    let found = block_on(whole.predict(&picture.rgba, 40, 30, from_json(r#"{"topK":null}"#))).unwrap();
    assert_eq!(sorted_json_keys(&found), ["backend", "device", "image", "model_id", "timing", "top"]);
    assert_eq!((found.top.len(), found.model_id.as_str(), found.image.width), (5, "m_1", 40));
    assert_eq!(sorted_json_keys(&found.top[0]), ["class", "name", "score"]);

    let common = [
        "adapter",
        "arch",
        "backend",
        "classes",
        "device",
        "fallback",
        "family",
        "imgsz",
        "modelId",
        "precision",
        "precisionFallback",
        "simd128",
        "task",
        "threads",
    ];
    for (info, own) in [(seg.info(), "numProtos"), (pose.info(), "kptShape")] {
        let mut want = [&common[..], &[own]].concat();
        want.sort_unstable();
        assert_eq!(sorted_json_keys(info), want);
        assert_eq!((info.imgsz, info.classes.clone(), info.family.as_str()), (IMGSZ, names(), "folo"));
    }
    for (info, task) in
        [(seg.info(), "segment"), (pose.info(), "pose"), (turned.info(), "obb"), (whole.info(), "classify")]
    {
        assert_eq!((info.task.as_str(), info.arch.as_str(), info.imgsz), (task, "folo-n", IMGSZ));
    }
    assert_eq!(sorted_json_keys(turned.info()), common);
    assert_eq!((turned.info().classes.len(), whole.info().classes.len()), (3, 7));
    assert_eq!(seg.info().num_protos, Some(segment::NUM_PROTOS));

    assert_json_err_all::<SegmentOptions>(&[
        r#"{"masks":"bitmap"}"#,
        r#"{"maxDet":-1}"#,
        r#"{"classes":[1.5]}"#,
    ]);
    assert_json_err_all::<TaskOptions>(&[r#"{"perClassConf":{"0":2}}"#, r#"{"conf":"high"}"#]);
    for (json, message) in [
        (r#"{"conf":1.5}"#, "conf must be finite and in 0..=1, got 1.5"),
        (r#"{"maxDet":0}"#, "max_det must be at least 1"),
        (r#"{"classes":["bird"]}"#, "classes: the model has no class named \"bird\""),
        (r#"{"classes":[3]}"#, "classes: the model has no class 3, its ids are below 3"),
    ] {
        let got = [
            block_on(seg.predict(&picture.rgba, 40, 30, from_json(json))).unwrap_err(),
            block_on(pose.predict(&picture.rgba, 40, 30, from_json(json))).unwrap_err(),
        ];
        assert_eq!(got, [message; 2], "{json}");
    }
    assert!(picture.pose(&pose, from_json(r#"{"conf":0,"classes":[]}"#)).boxes.is_empty());
    for (w, h) in [(40, 31), (0, 30), (u32::MAX, u32::MAX)] {
        assert!(block_on(pose.predict(&picture.rgba, w, h, TaskOptions::default())).is_err());
    }

    // The boxes go straight into a tracker.
    let boxes: Vec<TrackInputBox> = masks.boxes.iter().map(|b| (&b.detection).into()).collect();
    let mut tracker = Tracker::new(from_json(r#"{"highThresh":0.2,"newTrackThresh":0.2}"#)).unwrap();
    assert_eq!(tracker.update(&boxes).len(), 2);
}

#[test]
fn loading_checks_the_task_and_explains_the_precision() {
    let load = |precision, imgsz| LoadOptions { precision, imgsz, ..load_options(BackendChoice::Cpu) };
    for (precision, why) in [(Precision::F16, "f16 needs WebGPU"), (Precision::Int8, "int8 is for detection")]
    {
        let model = block_on(PoseEstimator::load(pose_v1(), load(Some(precision), None))).unwrap();
        assert_eq!((model.info().precision, model.info().imgsz), (Precision::F32, 640));
        assert!(model.info().precision_fallback.as_ref().unwrap().starts_with(why));
    }
    assert!(block_on(PoseEstimator::load(pose_v1(), load(None, Some(100)))).is_err());

    let cpu = || load_options(BackendChoice::Cpu);
    let segment = |bytes| block_on(Segmenter::load(bytes, cpu())).err();
    let pose = |bytes| block_on(PoseEstimator::load(bytes, cpu())).err();
    let detect = |bytes| block_on(Detector::load(bytes, cpu())).err();
    let message = |held: &str, want: &str, class: &str| {
        Some(format!("this .folo file holds a `{held}` model, not a `{want}` model; load it with {class}"))
    };
    assert_eq!(segment(pose_v1()), message("pose", "segment", "FoloPoseEstimator"));
    assert_eq!(segment(detector_only_bytes()), message("detect", "segment", "FoloDetector"));
    assert_eq!(pose(segment_v1()), message("segment", "pose", "FoloSegmenter"));
    assert_eq!(detect(segment_v1()), message("segment", "detect", "FoloSegmenter"));
    assert_eq!(detect(pose_v2()), message("pose", "detect", "FoloPoseEstimator"));
    let turned = |bytes| block_on(ObbDetector::load(bytes, cpu())).err();
    let whole = |bytes| block_on(Classifier::load(bytes, cpu())).err();
    assert_eq!(turned(classify::classify_v1()), message("classify", "obb", "FoloClassifier"));
    assert_eq!(whole(obb::obb_v1()), message("obb", "classify", "FoloObbDetector"));
    let pixels = |bytes| block_on(SemSegmenter::load(bytes, cpu())).err();
    assert_eq!(pixels(segment_v1()), message("segment", "semseg", "FoloSegmenter"));
    assert_eq!(segment(semseg::semseg_v1()), message("semseg", "segment", "FoloSemSeg"));
    let far = |bytes| block_on(DepthEstimator::load(bytes, cpu())).err();
    assert_eq!(far(semseg::semseg_v1()), message("semseg", "depth", "FoloSemSeg"));
    assert_eq!(pixels(depth::depth_v1()), message("depth", "semseg", "FoloDepth"));
    let cut = |bytes: Vec<u8>| bytes[..bytes.len() - 4].to_vec();
    for bad in [Vec::new(), vec![7; 64], cut(segment_v1())] {
        assert!(
            segment(bad.clone()).is_some() && pose(bad.clone()).is_some() && detect(bad.clone()).is_some()
        );
        assert!(turned(bad.clone()).is_some() && whole(bad.clone()).is_some());
        assert!(pixels(bad.clone()).is_some() && far(bad).is_some());
    }
}

#[test]
fn the_header_alone_tells_the_task() {
    for (bytes, task) in [
        (detector_only_bytes(), "detect"),
        (segment_v2(), "segment"),
        (pose_v2(), "pose"),
        (obb::obb_v1(), "obb"),
        (classify::classify_v1(), "classify"),
        (semseg::semseg_v1(), "semseg"),
        (depth::depth_v1(), "depth"),
    ] {
        let end = 8 + u64::from_le_bytes(*bytes.first_chunk().unwrap()) as usize;
        assert_eq!(inspect_model_task(&bytes).as_deref(), Ok(task));
        assert_eq!(inspect_model_task(&bytes[..end]).as_deref(), Ok(task), "without the weights");
        assert!(inspect_model_task(&bytes[..end - 1]).unwrap_err().contains("cut off"));
    }
    let file = |header: &str| [&(header.len() as u64).to_le_bytes()[..], header.as_bytes()].concat();
    for (bytes, message) in [
        (vec![1, 2, 3], "not a .folo file: only 3 bytes"),
        (vec![0xff; 64], "not a .folo file, or cut off"),
        (file("{,}"), "not a .folo file: "),
        // A safetensors file of another program.
        (file("{}"), ""),
        (file(r#"{"__metadata__":{"format":"pt"}}"#), ""),
    ] {
        let error = inspect_model_task(&bytes).unwrap_err();
        assert!(error.starts_with(message) && !error.is_empty(), "{error}");
    }
}

/// The best overlap that each mask of `want` finds in `got`.
fn assert_masks_close(got: &SegmentResult, want: &SegmentResult) {
    for w in &want.boxes {
        let mask = mask_of(w.rle.as_ref().unwrap());
        if mask.count() < 50 {
            continue;
        }
        let near = |g: &&folo_wasm::SegmentBox| {
            g.detection.class == w.detection.class && (g.detection.x1 - w.detection.x1).abs() < 0.5
        };
        let masks = got.boxes.iter().filter(near).map(|g| mask_of(g.rle.as_ref().unwrap()).iou(&mask));
        assert!(masks.fold(0.0, f32::max) > 0.95, "{:?}", w.detection);
    }
}

#[test]
fn webgpu_gives_the_results_of_the_cpu() {
    if !has_gpu() {
        return;
    }
    let picture = Picture::new(90, 50);
    let boxes = |r: &SegmentResult| r.boxes.iter().map(|b| b.detection.clone()).collect::<Vec<_>>();
    let opts = || from_json::<SegmentOptions>(r#"{"conf":0.45,"maxDet":300,"masks":"rle"}"#);
    for bytes in [segment_v1(), segment_v2()] {
        let want = picture.segment(&segmenter(bytes.clone(), BackendChoice::Cpu), opts());
        for precision in [Precision::F32, Precision::F16] {
            let load = LoadOptions { precision: Some(precision), ..load_options(BackendChoice::Auto) };
            let model = block_on(Segmenter::load(bytes.clone(), load)).unwrap();
            let info = model.info();
            assert_eq!((info.backend, info.fallback.as_ref()), (Backend::Webgpu, None));
            assert_eq!(info.precision == precision, info.precision_fallback.is_none());
            let got = picture.segment(&model, opts());
            assert_eq!(got.backend, Backend::Webgpu);
            if info.precision == Precision::F32 {
                assert_boxes_close_unordered(&boxes(&got), &boxes(&want), 1e-3, 0.1, true, "segment");
                assert_masks_close(&got, &want);
            } else {
                assert!(got.boxes.len().abs_diff(want.boxes.len()) * 10 <= want.boxes.len());
            }
        }
    }
    let opts = || from_json::<TaskOptions>(r#"{"conf":0.45}"#);
    let want = picture.pose(&estimator(pose_v2(), BackendChoice::Cpu), opts());
    let got = picture.pose(&estimator(pose_v2(), BackendChoice::Webgpu), opts());
    assert_eq!(got.boxes.len(), want.boxes.len());
    for w in &want.boxes {
        let close = |g: &folo_wasm::PoseBox| {
            let points = g.keypoints.iter().flatten().zip(w.keypoints.iter().flatten());
            g.detection.class == w.detection.class && points.into_iter().all(|(a, b)| (a - b).abs() < 0.1)
        };
        assert!(got.boxes.iter().any(close), "{w:?}");
    }
}
