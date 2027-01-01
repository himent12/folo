//! Classification and oriented boxes, compared with the engine's own models, and every task on a GPU.

use std::ffi::{CStr, c_char};
use std::path::Path;
use std::ptr;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::dataset::classify::center_crop;
use folo_data::dataset::obb::unletterbox;
use folo_data::dataset::pose::KeypointLayout;
use folo_data::{Image, ImageFormat, Letterbox, LetterboxOptions, write_image};
use folo_ffi::{
    FoloClassifyModel, FoloClassifyResult, FoloImageView, FoloObbDetection, FoloObbModel, FoloObbResult,
    FoloPixelFormat, FoloStatus, folo_classify_free, folo_classify_info_json, folo_classify_load,
    folo_classify_predict_file, folo_classify_predict_image, folo_classify_result_free, folo_obb_free,
    folo_obb_info_json, folo_obb_load, folo_obb_predict_file, folo_obb_predict_image, folo_obb_result_free,
    folo_pose_free, folo_pose_load, folo_pose_predict_image, folo_pose_result_free, folo_segment_free,
    folo_segment_load, folo_segment_predict_image, folo_segment_result_free,
};
use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::ModelConfig;
use folo_vision::classify::{ClassifyHeadConfig, FoloClassifier};
use folo_vision::model::HeadMode;
use folo_vision::obb::{self, ObbDetection, ObbNmsConfig, obb_nms};
use folo_vision::predict::InputSize;

use crate::real_models::has_gpu;
use crate::tasks::{CPU, IMGSZ, array, config, images, read, save_pose, save_segment, swapped};
use crate::{
    OwnedPtr, assert_fields, borrow_json, caller_frame, cstr, frame_kinds, last_err, output, path_cstr,
    synthetic_rgb_image, take_json,
};

/// More classes than the five that `top_k` lists by default. One name needs escaping in JSON.
const FLOWERS: [&str; 7] = ["aster", "\"iris\"", "lily", "peony", "rose", "tulip", "violet"];
const SHIPS: [&str; 2] = ["ship", "Dock é"];

/// [`warm_up`](crate::warm_up) with the images that the tests use. After noise, some models are so sure of one class that
/// every image gives the same scores, or give values that `f16` cannot hold.
pub(crate) fn warm_up_on_images<T, E: std::fmt::Debug>(forward: impl FnOnce(&Tensor) -> Result<T, E>) {
    let _guard = no_grad();
    let inputs: Vec<Tensor> =
        test_images().iter().map(|img| network_input(&center_crop(img, IMGSZ))).collect();
    forward(&Tensor::cat(&inputs.iter().collect::<Vec<_>>(), 0).unwrap()).unwrap();
}

pub(crate) fn save_classify(path: &Path, is_v2: bool) {
    let config = ModelConfig { num_classes: FLOWERS.len(), ..config(is_v2) };
    let head = ClassifyHeadConfig { embed: 48, dropout: 0.1 };
    let mut model = FoloClassifier::with_rng(&config, head, &mut Rng::seed(47)).unwrap();
    warm_up_on_images(|x| model.forward(x));
    model.set_classes(FLOWERS.map(String::from).to_vec()).unwrap();
    model.set_imgsz(IMGSZ);
    model.eval();
    model.save(path).unwrap();
}

/// A classifier with every value of some parameters replaced.
fn save_damaged_classify(path: &Path, damage: &[(&str, f32)]) {
    save_classify(path, false);
    let model = FoloClassifier::open(path).unwrap();
    let params = model.named_parameters();
    let _guard = no_grad();
    for (name, value) in damage {
        let (_, param) = params.iter().find(|(n, _)| n == name).unwrap();
        let values = vec![*value; param.dims().iter().product()];
        param.copy_from(&Tensor::from_vec(values, param.dims()).unwrap()).unwrap();
    }
    model.save(path).unwrap();
}

pub(crate) fn save_obb(path: &Path, is_v2: bool, head: HeadMode) {
    let config = ModelConfig { head: head.as_str().into(), ..config(is_v2) };
    let mut model = obb::FoloObbModel::with_rng(&config, &mut Rng::seed(53)).unwrap();
    warm_up_on_images(|x| model.forward(x));
    model.set_classes(SHIPS.map(String::from).to_vec()).unwrap();
    model.set_imgsz(IMGSZ);
    model.eval();
    model.save(path).unwrap();
}

fn open_classify(path: &Path, opts: &CStr) -> OwnedPtr<FoloClassifyModel> {
    let path = path_cstr(path);
    OwnedPtr::new(
        output(|out| unsafe { folo_classify_load(path.as_ptr(), opts.as_ptr(), out) }),
        folo_classify_free,
    )
}

pub(crate) fn open_obb(path: &Path, opts: &CStr) -> OwnedPtr<FoloObbModel> {
    let path = path_cstr(path);
    OwnedPtr::new(output(|out| unsafe { folo_obb_load(path.as_ptr(), opts.as_ptr(), out) }), folo_obb_free)
}

#[track_caller]
fn classify(
    model: &OwnedPtr<FoloClassifyModel>,
    view: &FoloImageView,
    opts: &CStr,
) -> OwnedPtr<FoloClassifyResult> {
    OwnedPtr::new(
        output(|out| unsafe { folo_classify_predict_image(model.as_ptr(), view, opts.as_ptr(), out) }),
        folo_classify_result_free,
    )
}

#[track_caller]
pub(crate) fn detect(
    model: &OwnedPtr<FoloObbModel>,
    view: &FoloImageView,
    opts: &CStr,
) -> OwnedPtr<FoloObbResult> {
    OwnedPtr::new(
        output(|out| unsafe { folo_obb_predict_image(model.as_ptr(), view, opts.as_ptr(), out) }),
        folo_obb_result_free,
    )
}

/// An image of the input size as the C ABI gives it to a network: `v * (1 / 255)`, as for detectors. The engine's
/// `predict` for these two tasks computes `v / 255`, which can round the last bit differently.
fn network_input(img: &Image) -> Tensor {
    let plane = |c: usize| img.data.iter().skip(c).step_by(3).map(|&v| v as f32 * (1.0 / 255.0));
    let planes: Vec<f32> = (0..3).flat_map(plane).collect();
    Tensor::from_vec(planes, [1, 3, img.height as usize, img.width as usize]).unwrap()
}

/// Sizes of [`images`], and central squares that are reduced by a whole number.
pub(crate) fn test_images() -> Vec<Image> {
    let more = [(150, 128), (256, 300)].map(|(w, h)| synthetic_rgb_image(w, h));
    images().into_iter().chain(more).collect()
}

/// Checks a result against the probability of every class.
#[track_caller]
fn assert_classes(result: &FoloClassifyResult, want: &[f32], top_k: usize) -> serde_json::Value {
    // SAFETY: The result owns these arrays until it is freed.
    let (top, scores) =
        unsafe { (array(result.top, result.num_top), array(result.scores, result.num_classes)) };
    assert_eq!(scores, want);
    assert_eq!(top.len(), top_k);
    let mut ids: Vec<usize> = (0..want.len()).collect();
    ids.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
    let json = borrow_json(result.json);
    let listed = json["top"].as_array().unwrap();
    assert_eq!(listed.len(), top_k);
    for ((got, entry), id) in top.iter().zip(listed).zip(ids) {
        assert_eq!((got.class_id as usize, got.score), (id, want[id]));
        // SAFETY: As above, for a NUL-terminated string.
        assert_eq!(unsafe { CStr::from_ptr(got.name) }.to_str().unwrap(), FLOWERS[id]);
        assert_fields!(entry; "class" => id, "name" => FLOWERS[id]);
        assert_eq!(read::<f32>(&entry["score"]), want[id]);
    }
    json
}

#[test]
fn classes_match_the_engine_in_every_pixel_format() {
    let dir = TestDir::new("ffi-classify");
    for is_v2 in [false, true] {
        let weights = dir.join(format!("cls-{is_v2}.folo"));
        save_classify(&weights, is_v2);
        let mut rust = FoloClassifier::open(&weights).unwrap();
        rust.fuse().unwrap();
        let scores = |img: &Image, size: u32| {
            rust.classify(&network_input(&center_crop(img, size))).unwrap().remove(0).probs
        };
        let model = open_classify(&weights, CPU);
        let info = take_json(output(|out| unsafe { folo_classify_info_json(model.as_ptr(), out) }));
        assert_fields!(info; "task" => "classify", "family" => "folo-classify", "arch" => rust.arch(), "device" => "cpu", "precision" => "f32", "imgsz" => IMGSZ, "in_channels" => 3, "num_classes" => 7, "classes" => FLOWERS, "embed" => 48);

        let mut answers = Vec::new();
        for (i, img) in test_images().into_iter().enumerate() {
            let want = scores(&img, IMGSZ);
            assert_ne!(scores(&swapped(&img), IMGSZ), want);
            let near = rust.predict(&img).unwrap().probs;
            assert!(near.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4), "{near:?} {want:?}");
            answers.push(want.clone());
            for (format, pad) in frame_kinds(i) {
                let (_pixels, view) = caller_frame(&img, format, pad);
                let result = classify(&model, &view, c"");
                assert_eq!((result.get().width, result.get().height), (img.width, img.height));
                let json = assert_classes(result.get(), &want, 5);
                assert_fields!(json; "device" => "cpu", "precision" => "f32", "effective" => serde_json::json!({ "imgsz": IMGSZ, "top_k": 5 }));
                assert_fields!(json["image"]; "width" => img.width, "height" => img.height);
                let t = result.get().timing;
                assert!(t.inference_ms > 0.0 && t.total_ms >= t.inference_ms);
                assert!((json["timing"]["total_ms"].as_f64().unwrap() - t.total_ms).abs() < 1e-3);
            }
            let (_pixels, view) = caller_frame(&img, FoloPixelFormat::Bgra32, 5);
            assert_classes(classify(&model, &view, cr#"{"top_k":1}"#).get(), &want, 1);
            let all = classify(&model, &view, cr#"{"top_k":1000,"detailed_timing":true}"#);
            assert_eq!(assert_classes(all.get(), &want, 7)["effective"]["top_k"], 7);
        }
        answers.dedup();
        assert!(answers.len() > 1, "the same answer for every image");

        // The border outside the central square does not count.
        let mut img = synthetic_rgb_image(90, 40);
        let want = scores(&img, IMGSZ);
        img.data.chunks_mut(270).for_each(|row| row[..75].fill(255));
        let (_pixels, view) = caller_frame(&img, FoloPixelFormat::Bgra32, 5);
        assert_classes(classify(&model, &view, c"").get(), &want, 5);

        // A part of a packed image, with the row pitch of the whole.
        let part = img.data.chunks(270).skip(4).take(32).flat_map(|row| &row[30..126]).copied().collect();
        let first = 4 * 270 + 30;
        let view = FoloImageView {
            data: img.data[first..].as_ptr(),
            data_len: img.data.len() - first,
            width: 32,
            height: 32,
            channels: FoloPixelFormat::Rgb24.code(),
            stride_bytes: 270,
        };
        let want = scores(&Image { data: part, width: 32, height: 32 }, IMGSZ);
        assert_classes(classify(&model, &view, c"").get(), &want, 5);

        // A file at another input size.
        let (img, file) = (&images()[0], dir.join("a.png"));
        write_image(img, &file, ImageFormat::Png).unwrap();
        let (path, opts) = (path_cstr(&file), cr#"{"imgsz":96,"top_k":3}"#);
        let result = OwnedPtr::new(
            output(|out| unsafe {
                folo_classify_predict_file(model.as_ptr(), path.as_ptr(), opts.as_ptr(), out)
            }),
            folo_classify_result_free,
        );
        assert_eq!(assert_classes(result.get(), &scores(img, 96), 3)["effective"]["imgsz"], 96);
    }
}

/// Softmax makes every probability NaN when one logit is NaN or infinite. That is not an answer.
#[test]
fn a_classifier_whose_scores_are_not_finite_gives_an_error() {
    let dir = TestDir::new("ffi-classify-nan");
    let (_pixels, view) = caller_frame(&synthetic_rgb_image(64, 64), FoloPixelFormat::Rgb24, 0);
    // The weights of the second file are finite. Their products are not.
    let damages: [&[(&str, f32)]; 2] =
        [&[("head.linear.bias", f32::NAN)], &[("head.conv.bn.bias", 10.0), ("head.linear.weight", f32::MAX)]];
    for (i, damage) in damages.into_iter().enumerate() {
        let weights = dir.join(format!("{i}.folo"));
        save_damaged_classify(&weights, damage);
        let model = open_classify(&weights, CPU);
        let mut out = ptr::dangling_mut();
        let status = unsafe { folo_classify_predict_image(model.as_ptr(), &view, c"".as_ptr(), &mut out) };
        assert_eq!((status, out.is_null()), (FoloStatus::Internal.code(), true), "{damage:?}");
        let (message, code) = last_err();
        assert!(message.unwrap().contains("not finite numbers"), "{damage:?}: {:?}", last_err());
        assert_eq!(code.as_deref(), Some("internal"));
    }
}

#[track_caller]
pub(crate) fn assert_obbs(result: &FoloObbResult, want: &[ObbDetection]) -> serde_json::Value {
    // SAFETY: The result owns this array until it is freed.
    let got = unsafe { array(result.detections, result.num_detections) };
    let json = borrow_json(result.json);
    let boxes = json["boxes"].as_array().unwrap();
    assert_eq!((got.len(), boxes.len()), (want.len(), want.len()));
    for ((got, entry), d) in got.iter().zip(boxes).zip(want) {
        let FoloObbDetection { cx, cy, w, h, angle, corners, score, class_id } = *got;
        assert_eq!([cx, cy, w, h, angle], d.bbox.to_array());
        assert_eq!(corners, *d.bbox.corners().as_flattened());
        assert_eq!((score, class_id), (d.score, d.class));
        assert_fields!(entry; "class" => class_id, "name" => SHIPS[class_id as usize]);
        let values = ["cx", "cy", "w", "h", "angle", "score"].map(|k| read::<f32>(&entry[k]));
        assert_eq!(values, [cx, cy, w, h, angle, score]);
        assert_eq!(read::<[[f32; 2]; 4]>(&entry["corners"]), d.bbox.corners());
    }
    json
}

/// The engine's results on the input that the C ABI makes.
pub(crate) struct Reference<'a> {
    model: &'a obb::FoloObbModel,
    input: Tensor,
    letterbox: Letterbox,
}

impl<'a> Reference<'a> {
    pub(crate) fn new(model: &'a obb::FoloObbModel, img: &Image, size: impl Into<InputSize>) -> Self {
        let letterbox = size.into().letterbox(img.width, img.height);
        let fitted = letterbox.apply(img, LetterboxOptions::default().pad_value);
        Reference { model, input: network_input(&fitted), letterbox }
    }

    fn to_image(&self, mut found: Vec<ObbDetection>) -> Vec<ObbDetection> {
        found.retain_mut(|d| unletterbox(&d.bbox, &self.letterbox).map(|b| d.bbox = b).is_some());
        found
    }

    pub(crate) fn detect(&self, nms: &ObbNmsConfig) -> Vec<ObbDetection> {
        self.to_image(self.model.detect(&self.input, nms).unwrap().remove(0))
    }

    /// Only the anchors whose best class is `class`, picked before NMS and `max_det`.
    fn detect_class(&self, nms: &ObbNmsConfig, class: u32) -> Vec<ObbDetection> {
        let _guard = no_grad();
        let out = self.model.forward(&self.input).unwrap();
        let (boxes, scores) = out.decode_images().unwrap().remove(0);
        let mut found: Vec<ObbDetection> = boxes
            .into_iter()
            .zip(scores.as_chunks::<2>().0)
            .map(|(bbox, s)| ObbDetection { bbox, score: s[0].max(s[1]), class: (s[1] > s[0]).into() })
            .filter(|d| d.class == class && d.score >= nms.conf)
            .collect();
        if out.mode == HeadMode::O2m {
            found = obb_nms(&found, nms);
        } else {
            found.sort_by(|a, b| b.score.total_cmp(&a.score));
            found.truncate(nms.max_det);
        }
        self.to_image(found)
    }
}

#[test]
fn oriented_boxes_match_the_engine_in_every_pixel_format() {
    let dir = TestDir::new("ffi-obb");
    for (is_v2, head) in [(false, HeadMode::O2m), (true, HeadMode::O2m), (false, HeadMode::O2o)] {
        let weights = dir.join(format!("obb-{is_v2}-{}.folo", head.as_str()));
        save_obb(&weights, is_v2, head);
        let mut rust = obb::FoloObbModel::open(&weights).unwrap();
        rust.fuse().unwrap();
        assert_eq!(rust.head_mode(), head);
        let model = open_obb(&weights, CPU);
        let info = take_json(output(|out| unsafe { folo_obb_info_json(model.as_ptr(), out) }));
        assert_fields!(info; "task" => "obb", "family" => "folo-obb", "arch" => rust.arch(), "device" => "cpu", "imgsz" => IMGSZ, "in_channels" => 3, "classes" => SHIPS, "head_mode" => head.as_str(), "has_o2o" => head == HeadMode::O2o);

        let nms = ObbNmsConfig { conf: 0.001, iou: 0.3, max_det: 4, ..Default::default() };
        let agnostic = ObbNmsConfig { agnostic: true, ..nms };
        let (mut seen, mut filter_matters, mut agnostic_matters) = ([0; 2], false, false);
        for (i, img) in images().into_iter().enumerate() {
            let engine = Reference::new(&rust, &img, IMGSZ);
            let (want, across) = (engine.detect(&nms), engine.detect(&agnostic));
            assert!(!want.is_empty(), "nothing found, so nothing compared");
            agnostic_matters |= across != want;
            assert_ne!(Reference::new(&rust, &swapped(&img), IMGSZ).detect(&nms), want);
            let one_class = [0, 1].map(|class| engine.detect_class(&nms, class));
            for (class, found) in (0..).zip(&one_class) {
                seen[class as usize] += found.len();
                let late: Vec<_> = want.iter().filter(|d| d.class == class).copied().collect();
                filter_matters |= late != *found;
            }
            for (format, pad) in frame_kinds(i) {
                let (_pixels, view) = caller_frame(&img, format, pad);
                let result = detect(&model, &view, cr#"{"conf":0.001,"iou":0.3,"max_det":4}"#);
                assert_eq!((result.get().width, result.get().height), (img.width, img.height));
                let json = assert_obbs(result.get(), &want);
                assert_fields!(json["effective"]; "imgsz" => IMGSZ, "max_det" => 4, "agnostic_nms" => false);
                assert!(json["effective"].get("classes").is_none());
            }
            let (_pixels, view) = caller_frame(&img, FoloPixelFormat::Bgra32, 5);
            // Both classes, so only NMS differs.
            let opts = cr#"{"conf":0.001,"iou":0.3,"max_det":4,"agnostic_nms":true,"classes":["SHIP",1]}"#;
            let json = assert_obbs(detect(&model, &view, opts).get(), &across);
            assert_fields!(json["effective"]; "agnostic_nms" => true, "classes" => [0, 1]);
            for (found, class) in one_class.iter().zip([r#""ship""#, "1"]) {
                let opts = format!(r#"{{"conf":0.001,"iou":0.3,"max_det":4,"classes":[{class}]}}"#);
                assert_obbs(detect(&model, &view, &cstr(&opts)).get(), found);
            }
        }
        assert!(seen.iter().all(|&n| n > 0), "a class without objects: {seen:?}");
        assert!(filter_matters, "filtering after NMS and `max_det` would pass too");
        assert_eq!(agnostic_matters, head == HeadMode::O2m);

        // The engine's own predict, which rounds the input differently, and a file at another input size.
        let (img, file) = (&images()[0], dir.join("a.png"));
        write_image(img, &file, ImageFormat::Png).unwrap();
        rust.set_imgsz(96);
        let want = Reference::new(&rust, img, 96).detect(&nms);
        let near = rust.predict(img, &nms).unwrap();
        assert_eq!(near.len(), want.len());
        for (a, b) in near.iter().zip(&want) {
            assert_eq!(a.class, b.class);
            // The boxes of this random model are up to thousands of pixels wide.
            let corners = a.bbox.corners().into_iter().zip(b.bbox.corners());
            let near = corners.into_iter().all(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()) < 0.5);
            assert!(near && (a.score - b.score).abs() < 1e-3, "{a:?} {b:?}");
        }
        let (path, opts) = (path_cstr(&file), cr#"{"conf":0.001,"iou":0.3,"max_det":4,"imgsz":96}"#);
        let result = OwnedPtr::new(
            output(|out| unsafe { folo_obb_predict_file(model.as_ptr(), path.as_ptr(), opts.as_ptr(), out) }),
            folo_obb_result_free,
        );
        assert_obbs(result.get(), &want);

        // Nothing found, or nothing asked for.
        let (_pixels, view) = caller_frame(img, FoloPixelFormat::Bgr24, 0);
        for opts in [cr#"{"conf":1.0}"#, cr#"{"conf":0.0,"classes":[]}"#] {
            let empty = detect(&model, &view, opts);
            assert!(empty.get().num_detections == 0 && empty.get().detections.is_null());
            assert_eq!(borrow_json(empty.get().json)["boxes"], serde_json::json!([]));
        }
    }
}

#[test]
fn classifiers_and_oriented_boxes_check_handles_pointers_images_and_options() {
    let dir = TestDir::new("ffi-classify-obb-errors");
    let paths = [dir.join("cls.folo"), dir.join("obb.folo")];
    save_classify(&paths[0], false);
    save_obb(&paths[1], false, HeadMode::O2m);
    let (cls, boxes) = (open_classify(&paths[0], CPU), open_obb(&paths[1], CPU));
    let img = synthetic_rgb_image(20, 10);
    let (_pixels, good) = caller_frame(&img, FoloPixelFormat::Bgr24, 0);

    // The same call on both kinds of model.
    let call = |view: *const FoloImageView, opts: &CStr, want: FoloStatus| {
        let (mut c, mut o) = (ptr::dangling_mut(), ptr::dangling_mut());
        let status =
            [unsafe { folo_classify_predict_image(cls.as_ptr(), view, opts.as_ptr(), &mut c) }, unsafe {
                folo_obb_predict_image(boxes.as_ptr(), view, opts.as_ptr(), &mut o)
            }];
        assert_eq!(status, [want.code(); 2], "{opts:?}: {:?}", last_err());
        assert!(c.is_null() && o.is_null());
    };
    call(ptr::null(), c"", FoloStatus::NullPointer);
    for view in [
        FoloImageView { height: 0, ..good },
        FoloImageView { channels: 2, ..good },
        FoloImageView { data_len: good.data_len - 1, ..good },
        FoloImageView { stride_bytes: 59, ..good },
    ] {
        call(&view, c"", FoloStatus::InvalidImage);
    }
    for opts in [c"[", cr#"{"imgsz":50}"#, cr#"{"nms_kind":"diou"}"#, cr#"{"mask_format":"bits"}"#] {
        call(&good, opts, FoloStatus::InvalidConfig);
    }

    // Options of one kind, checked before the file is opened.
    let missing = path_cstr(&dir.join("missing.png"));
    let (mut c, mut o) = (ptr::null_mut(), ptr::null_mut());
    for (opts, needle) in [
        (cr#"{"top_k":0}"#, "top_k"),
        (cr#"{"conf":0.5}"#, "conf"),
        // The network sees the central square, which has no padding to trim.
        (cr#"{"rect":true}"#, "rect"),
        (c"", "missing.png"),
    ] {
        let status =
            unsafe { folo_classify_predict_file(cls.as_ptr(), missing.as_ptr(), opts.as_ptr(), &mut c) };
        let want = if opts.is_empty() { FoloStatus::Io } else { FoloStatus::InvalidConfig };
        assert_eq!(status, want.code(), "{opts:?}");
        assert!(last_err().0.unwrap().contains(needle), "{opts:?}: {:?}", last_err());
    }
    for (opts, needle) in [
        (cr#"{"top_k":1}"#, "top_k"),
        (cr#"{"iou":1.5}"#, "iou"),
        (cr#"{"max_det":0}"#, "max_det"),
        (cr#"{"classes":[2]}"#, "no class 2"),
        (cr#"{"classes":["boat"]}"#, "no class named \"boat\""),
        (cr#"{"classes":[-1]}"#, "class id or a class name"),
        (c"", "missing.png"),
    ] {
        let status =
            unsafe { folo_obb_predict_file(boxes.as_ptr(), missing.as_ptr(), opts.as_ptr(), &mut o) };
        let want = if opts.is_empty() { FoloStatus::Io } else { FoloStatus::InvalidConfig };
        assert_eq!(status, want.code(), "{opts:?}");
        assert!(last_err().0.unwrap().contains(needle), "{opts:?}: {:?}", last_err());
    }
    let null = FoloStatus::NullPointer.code();
    assert_eq!(unsafe { folo_classify_predict_file(cls.as_ptr(), ptr::null(), ptr::null(), &mut c) }, null);
    assert_eq!(unsafe { folo_obb_predict_image(boxes.as_ptr(), &good, ptr::null(), ptr::null_mut()) }, null);

    // int8 is for detectors.
    for (path, load) in paths.iter().zip([true, false]) {
        let (path, opts) = (path_cstr(path), cr#"{"precision":"int8"}"#);
        let (mut c, mut o) = (ptr::null_mut(), ptr::null_mut());
        let status = if load {
            unsafe { folo_classify_load(path.as_ptr(), opts.as_ptr(), &mut c) }
        } else {
            unsafe { folo_obb_load(path.as_ptr(), opts.as_ptr(), &mut o) }
        };
        assert_eq!((status, c.is_null(), o.is_null()), (FoloStatus::NotSupported.code(), true, true));
    }

    // Handles of another kind, freed handles and NULL.
    let mut json: *mut c_char = ptr::null_mut();
    let invalid = FoloStatus::InvalidHandle.code();
    let (cls_raw, obb_raw) = (cls.as_mut_ptr(), boxes.as_mut_ptr());
    assert_eq!(unsafe { folo_classify_info_json(obb_raw.cast(), &mut json) }, invalid);
    assert_eq!(unsafe { folo_obb_info_json(cls_raw.cast(), &mut json) }, invalid);
    unsafe {
        folo_classify_free(cls_raw);
        folo_classify_free(cls_raw);
        folo_obb_free(obb_raw);
        folo_classify_free(ptr::null_mut());
        folo_obb_free(ptr::null_mut());
        folo_classify_result_free(ptr::null_mut());
        folo_obb_result_free(ptr::null_mut());
    }
    call(&good, c"", FoloStatus::InvalidHandle);
}

/// Loads `$path`, and gives a closure that returns the JSON of an image's result. Everything a result holds is in it.
macro_rules! runner {
    ($path:expr, $load_opts:expr, $opts:expr, $load:ident, $free:ident, $predict:ident, $free_result:ident) => {{
        let path = path_cstr($path);
        let model =
            OwnedPtr::new(output(|out| unsafe { $load(path.as_ptr(), $load_opts.as_ptr(), out) }), $free);
        Box::new(move |view: &FoloImageView| {
            let result = OwnedPtr::new(
                output(|out| unsafe { $predict(model.as_ptr(), view, $opts.as_ptr(), out) }),
                $free_result,
            );
            let mut json = borrow_json(result.get().json);
            json.as_object_mut().unwrap().remove("timing");
            json
        }) as Box<dyn Fn(&FoloImageView) -> serde_json::Value>
    }};
}

/// The scores of a result, best first.
fn scores(json: &serde_json::Value) -> Vec<f32> {
    let list = json.get("top").unwrap_or(&json["boxes"]);
    list.as_array().unwrap().iter().map(|d| read(&d["score"])).collect()
}

#[test]
fn every_task_reads_every_pixel_format_on_a_gpu() {
    if !has_gpu() {
        eprintln!("skipped: no GPU");
        return;
    }
    let dir = TestDir::new("ffi-tasks-gpu");
    let [seg, pose, cls, boxes] = ["seg", "pose", "cls", "obb"].map(|n| dir.join(n));
    save_segment(&seg, false);
    save_pose(&pose, true, KeypointLayout::new([5, 3], None).unwrap());
    save_classify(&cls, true);
    save_obb(&boxes, false, HeadMode::O2m);
    let runners = |load: &'static CStr| {
        [
            runner!(
                &seg,
                load,
                cr#"{"conf":0.001,"max_det":9,"polygons":true}"#,
                folo_segment_load,
                folo_segment_free,
                folo_segment_predict_image,
                folo_segment_result_free
            ),
            runner!(
                &pose,
                load,
                cr#"{"conf":0.001,"max_det":9}"#,
                folo_pose_load,
                folo_pose_free,
                folo_pose_predict_image,
                folo_pose_result_free
            ),
            runner!(
                &cls,
                load,
                cr#"{"top_k":7}"#,
                folo_classify_load,
                folo_classify_free,
                folo_classify_predict_image,
                folo_classify_result_free
            ),
            runner!(
                &boxes,
                load,
                cr#"{"conf":0.001,"max_det":9}"#,
                folo_obb_load,
                folo_obb_free,
                folo_obb_predict_image,
                folo_obb_result_free
            ),
        ]
    };
    let cpu = runners(CPU);
    for (load, tolerance) in
        [(cr#"{"device":"gpu:0"}"#, 1e-3), (cr#"{"device":"gpu:0","precision":"f16"}"#, 2e-2)]
    {
        for (gpu, cpu) in runners(load).iter().zip(&cpu) {
            for (i, img) in images().iter().enumerate() {
                let (_pixels, view) = caller_frame(img, FoloPixelFormat::Rgb24, 0);
                let (want, reference) = (gpu(&view), cpu(&view));
                assert_eq!(want["device"], "gpu:0");
                let (a, b) = (scores(&want), scores(&reference));
                assert!(!a.is_empty() && !b.is_empty(), "{want} {reference}");
                // Half precision can change which of two overlapping boxes wins, so only the best one is compared.
                let compared = if want["precision"] == "f16" { 1 } else { a.len().max(b.len()) };
                let close = |i| a.get(i).zip(b.get(i)).is_some_and(|(a, b)| f32::abs(a - b) < tolerance);
                assert!((0..compared).all(close), "{want} {reference}");
                for (format, pad) in frame_kinds(i) {
                    let (_pixels, view) = caller_frame(img, format, pad);
                    assert_eq!(gpu(&view), want, "{format:?} {pad}");
                }
                let (_pixels, view) = caller_frame(&swapped(img), FoloPixelFormat::Rgb24, 0);
                assert_ne!(gpu(&view), want);
            }
        }
    }
}
