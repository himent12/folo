//! Box selection for a model that another runtime ran: the same boxes as the engine's, from the settings in FOLO's table.

use std::ffi::CStr;
use std::ptr;

use folo_core::rng::Rng;
use folo_ffi::{FoloPrediction, FoloStatus, folo_postprocess, folo_prediction_free};
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{DflInputs, NmsConfig, postprocess_with_inputs};
use folo_vision::preset::COCO_CLASSES;
use folo_vision::{Prediction, Timing, Xyxy};
use serde_json::{Value, json};

use crate::{OwnedPtr, assert_fields, assert_pred_matches_rust, cstr, last_err};

const SIZE: [u32; 2] = [96, 64];

fn strides() -> Vec<f32> {
    [8u32, 16, 32].iter().flat_map(|&s| vec![s as f32; (96 / s * 64u32.div_ceil(s)) as usize]).collect()
}

/// Three objects, each seen by many places that do not quite agree, and weak scores for everything else.
fn scene(classes: usize) -> (Vec<Xyxy>, Vec<f32>) {
    let mut rng = Rng::seed(41);
    let mut shift = |by: f32| rng.uniform(-by / 2.0, by / 2.0);
    let objects = [[4.0, 6.0, 44.0, 50.0], [10.0, 8.0, 50.0, 52.0], [60.0, 20.0, 90.0, 60.0]];
    let (mut boxes, mut scores) = (Vec::new(), Vec::new());
    for i in 0..strides().len() {
        let [x1, y1, x2, y2] = objects[i % 3];
        boxes.push(Xyxy::new(x1 + shift(5.0), y1 + shift(5.0), x2 + shift(5.0), y2 + shift(5.0)));
        scores.extend((0..classes).map(|c| {
            let strong = c == i % 3 % classes && i % 2 == 0;
            (if strong { 0.5 } else { 0.05 }) + shift(0.09)
        }));
    }
    (boxes, scores)
}

fn rows(boxes: &[Xyxy], scores: &[f32], classes: usize) -> Vec<f32> {
    let of = |(b, s): (&Xyxy, &[f32])| [&[b.x1, b.y1, b.x2, b.y2], s].concat();
    boxes.iter().zip(scores.chunks(classes)).flat_map(of).collect()
}

fn model(classes: &[String], more: Value) -> Value {
    let mut model = json!({ "arch": "folo-n", "classes": classes, "strides": [8, 16, 32], "reg_max": 16 });
    model.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    model
}

fn names(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("class {i}")).collect()
}

fn coco() -> Vec<String> {
    COCO_CLASSES.map(String::from).to_vec()
}

#[track_caller]
fn choose(rows: &[f32], model: &Value, options: &Value) -> OwnedPtr<FoloPrediction> {
    let (model, options) = (cstr(&model.to_string()), cstr(&options.to_string()));
    let [width, height] = SIZE;
    let call = |out: &mut *mut FoloPrediction| unsafe {
        folo_postprocess(rows.as_ptr(), rows.len(), width, height, model.as_ptr(), options.as_ptr(), out)
    };
    OwnedPtr::new(crate::output(call), folo_prediction_free)
}

#[test]
fn every_row_of_the_table_gives_the_boxes_of_the_engine() {
    use {BoxFusion as F, ScoreRule as S};
    let table = [
        (coco(), json!({ "coco_fit": true }), "coco_o2m", F::Sebf, S::DflLoop, 0.78),
        (coco(), json!({}), "custom_o2m", F::Sebf, S::None, 0.70),
        (coco(), json!({ "coco_fit": true, "iou_head": true }), "iou_head", F::Sebf, S::None, 0.70),
        (coco(), json!({ "coco_fit": true, "in_channels": 4 }), "custom_o2m", F::Sebf, S::None, 0.70),
        // A mark that stayed on a model with other classes.
        (names(3), json!({ "coco_fit": true }), "custom_o2m", F::Sebf, S::None, 0.70),
        (names(1), json!({}), "custom_o2m", F::Sebf, S::None, 0.70),
        (coco(), json!({ "coco_fit": true, "reg_max": 1 }), "non_standard", F::None, S::None, 0.70),
    ];
    let strides = strides();
    let precision: Vec<_> = strides.iter().map(|s| [1.0 / (0.1 * s * s); 4]).collect();
    let dfl = DflInputs { precision: Some(&precision), strides: Some(&strides), ..DflInputs::default() };
    for (classes, more, tier, fusion, score, iou) in table {
        let (boxes, scores) = scene(classes.len());
        let (rows, model) = (rows(&boxes, &scores, classes.len()), model(&classes, more));
        for (preset, task) in [("balanced", "predict"), ("balanced", "val"), ("fast", "predict")] {
            let plain = preset == "fast";
            let (fusion, score) = if plain { (F::None, S::None) } else { (fusion, score) };
            let base = if task == "val" { NmsConfig::val() } else { NmsConfig::default() };
            let config = NmsConfig { fusion, score, iou: if plain { 0.70 } else { iou }, ..base };
            let want = postprocess_with_inputs(&boxes, &scores, dfl, classes.len(), &config, HeadMode::O2m);
            assert!(want.len() > 2, "{tier}: {} boxes", want.len());
            let want =
                Prediction { width: 96, height: 64, detections: want, timing: Timing::new(0.0, 0.0, 0.0) };

            let found = choose(&rows, &model, &json!({ "preset": preset, "task": task }));
            let effective = assert_pred_matches_rust(found.get(), &want)["effective"].take();
            assert_fields!(effective; "preset" => preset, "task" => task, "checkpoint_profile" => tier, "head" => "o2m", "imgsz" => 96, "rect" => true, "multi_label" => task == "val", "fusion" => fusion.as_str(), "score" => score.as_str());
            let number = |name: &str| effective[name].as_f64().unwrap() as f32;
            assert_eq!((number("iou"), number("conf")), (config.iou, config.conf));
            let notes = effective["notes"].to_string();
            let missing = notes.contains("without the box distribution");
            assert_eq!(missing, !plain && tier != "non_standard", "{notes}");
        }
    }
}

#[test]
fn only_a_model_that_could_be_marked_is_told_how() {
    let (boxes, scores) = scene(80);
    let rows = rows(&boxes, &scores, 80);
    let notes = |model: Value, options: Value| {
        let found = choose(&rows, &model, &options);
        crate::borrow_json(found.get().json)["effective"]["notes"].to_string()
    };
    assert!(notes(model(&coco(), json!({})), json!({})).contains("--coco-fit"));
    assert!(!notes(model(&names(80), json!({})), json!({})).contains("--coco-fit"));
    let marked = model(&coco(), json!({ "coco_fit": true }));
    assert!(notes(marked.clone(), json!({})).contains("dfl-loop"));
    // A score that the caller chose does not get a reason that is not true.
    let off = notes(marked, json!({ "score": "none" }));
    assert!(!off.contains("dfl-loop") && off.contains("0.70"), "{off}");
}

#[test]
fn a_box_that_only_its_neighbours_lift_over_conf_is_found() {
    let mut boxes = vec![Xyxy::new(0.0, 0.0, 8.0, 8.0); strides().len()];
    let mut scores = vec![0.0; boxes.len() * 80];
    for i in 0..8 {
        boxes[i] = Xyxy::new(20.0, 10.0, 60.0, 50.0);
        scores[i * 80 + 2] = 0.2;
    }
    let rows = rows(&boxes, &scores, 80);
    let marked = model(&coco(), json!({ "coco_fit": true }));
    assert_eq!(choose(&rows, &marked, &json!({ "preset": "fast" })).get().num_detections, 0);
    let found = choose(&rows, &marked, &json!({}));
    assert_eq!(found.get().num_detections, 1);
    let best = unsafe { &*found.get().detections };
    assert!(best.class_id == 2 && best.score > 0.3 && best.score < 0.4, "{}", best.score);

    // A threshold of its own for the class counts for the new score too.
    let strict = json!({ "per_class_conf": { "2": 0.5 } });
    assert_eq!(choose(&rows, &marked, &strict).get().num_detections, 0);
}

#[test]
fn what_cannot_work_is_refused() {
    let classes = names(2);
    let (boxes, scores) = scene(2);
    let (rows, good) = (rows(&boxes, &scores, 2), model(&classes, json!({})));
    let refused = |rows: &[f32], [width, height]: [u32; 2], model: Option<&Value>, options: Option<&CStr>| {
        let model = model.map(|m| cstr(&m.to_string()));
        let mut out = ptr::dangling_mut();
        let (model, options) =
            (model.as_ref().map_or(ptr::null(), |m| m.as_ptr()), options.map_or(ptr::null(), CStr::as_ptr));
        let status =
            unsafe { folo_postprocess(rows.as_ptr(), rows.len(), width, height, model, options, &mut out) };
        assert!(out.is_null());
        (status, last_err().0.unwrap())
    };
    let invalid = FoloStatus::InvalidConfig.code();
    for (options, why) in [
        (cr#"{"preset":"accurate"}"#, "accurate"),
        (cr#"{"fusion":"dfl"}"#, "box distribution"),
        (cr#"{"score":"dfl-rank"}"#, "box distribution"),
        (cr#"{"score":"dfl-consensus"}"#, "box distribution"),
        (cr#"{"refine_edges":true}"#, "refine_edges"),
        (cr#"{"conf":1.5}"#, "conf"),
        (cr#"{"max_det":0}"#, "max_det"),
        (cr#"{"per_class_conf":{"0":2.0}}"#, "0"),
    ] {
        let (status, message) = refused(&rows, SIZE, Some(&good), Some(options));
        assert!(status == invalid && message.contains(why), "{options:?}: {message}");
    }
    let bare = |without: &str| {
        let mut model = good.clone();
        model.as_object_mut().unwrap().remove(without);
        model
    };
    for (model, why) in [
        (bare("reg_max"), "reg_max"),
        (bare("classes"), "classes"),
        (bare("strides"), "strides"),
        (model(&classes, json!({ "strides": [8, 0, 32] })), "strides"),
        (model(&names(3), json!({})), "rows_len"),
        (model(&classes, json!({ "strides": [8, 16] })), "rows_len"),
        // Counted before memory is taken for them.
        (model(&classes, json!({ "strides": vec![1; 4096] })), "rows_len"),
    ] {
        let (status, message) = refused(&rows, SIZE, Some(&model), None);
        assert!(status == invalid && message.contains(why), "{message}");
    }
    for (rows, size, why) in [
        (&rows[1..], SIZE, "rows_len"),
        (&[], SIZE, "rows_len"),
        (&rows, [96, 60], "height"),
        (&rows, [0, 64], "width"),
    ] {
        let (status, message) = refused(rows, size, Some(&good), None);
        assert!(status == invalid && message.contains(why), "{message}");
    }
    let null = FoloStatus::NullPointer.code();
    assert_eq!(refused(&rows, SIZE, None, None).0, null);
    let text = cstr(&good.to_string());
    let mut out = ptr::dangling_mut();
    let status =
        unsafe { folo_postprocess(ptr::null(), rows.len(), 96, 64, text.as_ptr(), ptr::null(), &mut out) };
    assert!(status == null && out.is_null());
}
