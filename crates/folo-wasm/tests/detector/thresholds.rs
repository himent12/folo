//! Per-class confidence thresholds (`perClassConf`) and inclusive threshold parity (`confInclusive`) tests
//! across `detect`, `detectTiled`, and `detectTta` on CPU and WebGPU for `folo-*` and `folo2-*`.

use std::collections::BTreeMap;

use folo_wasm::detector::rgba_to_image;
use folo_wasm::{BackendChoice, DetectOptions, Precision, TileDetectOptions, TtaDetectOptions};

use super::{
    assert_modes_match_predictor, folo2_bytes, folo2_iou_bytes, folo2_o2o_bytes, has_box_exact, has_gpu,
    load_with_imgsz, make_predictor, model_bytes, rgba,
};

fn check_variant_thresholds(label: &str, bytes: Vec<u8>, backend: BackendChoice) {
    let is_gpu = backend == BackendChoice::Webgpu;
    let (imgsz, w, h) = (128, 160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();

    let det = load_with_imgsz(bytes.clone(), backend, Some(Precision::F32), imgsz).unwrap();

    let probe = pollster::block_on(det.detect(
        &img,
        w,
        h,
        DetectOptions { conf: 0.1, iou: 0.7, max_det: 60, ..Default::default() },
    ))
    .unwrap();
    assert!(!probe.response.boxes.is_empty(), "{label}: probe needs detections");

    // Exact boundary score for `boundary.class`, high threshold suppressing `other`, low admitting `third`.
    let boundary = &probe.response.boxes[probe.response.boxes.len() / 2];
    let per_class = BTreeMap::from([
        (boundary.class, boundary.score),
        ((boundary.class + 1) % 3, 0.9999),
        ((boundary.class + 2) % 3, 0.15),
    ]);

    let (fallback_conf, iou, max_det) = (0.55, 0.7, 40);
    let mut single_pair = Vec::with_capacity(2);
    for conf_inclusive in [false, true] {
        let opts = DetectOptions {
            conf: fallback_conf,
            iou,
            max_det,
            per_class_conf: Some(per_class.clone()),
            conf_inclusive,
        };
        let p = make_predictor(bytes.clone(), is_gpu, false, imgsz, &opts);
        let (single, _, _) = assert_modes_match_predictor(
            &format!("{label} ({backend:?}, inclusive={conf_inclusive})"),
            &det,
            &p,
            &img,
            &rgb,
            w,
            h,
            &opts,
            112,
            &[0.75, 1.0],
            false,
        );
        single_pair.push(single);
    }

    assert!(
        !has_box_exact(&single_pair[0], boundary),
        "{label} ({backend:?}): strict `>` must exclude exact boundary score {}",
        boundary.score
    );
    assert!(
        has_box_exact(&single_pair[1], boundary),
        "{label} ({backend:?}): inclusive `>=` must keep exact boundary score {}",
        boundary.score
    );

    // Boundary `conf = 0.0` with `conf_inclusive = true` exercises `strict_floor(0.0) = -f32::MIN_POSITIVE`.
    let zero_opts = DetectOptions { conf: 0.0, iou, max_det: 15, per_class_conf: None, conf_inclusive: true };
    let p_zero = make_predictor(bytes, is_gpu, false, imgsz, &zero_opts);
    let got_zero = pollster::block_on(det.detect(&img, w, h, zero_opts)).unwrap();
    assert_eq!(
        got_zero.response.boxes,
        p_zero.predict(&rgb).unwrap().scored_boxes(p_zero.classes()),
        "{label} ({backend:?}): conf=0.0 inclusive mismatch"
    );

    // Empty `per_class_conf: Some({})` matches `per_class_conf: None`.
    let base =
        DetectOptions { conf: fallback_conf, iou, max_det, per_class_conf: None, conf_inclusive: false };
    let empty_map = pollster::block_on(det.detect(
        &img,
        w,
        h,
        DetectOptions { per_class_conf: Some(BTreeMap::new()), ..base },
    ))
    .unwrap();
    let none_map = pollster::block_on(det.detect(&img, w, h, base)).unwrap();
    assert_eq!(empty_map.response.boxes, none_map.response.boxes);
}

fn check_all_variants(backend: BackendChoice) {
    for (label, bytes) in [
        ("folo1-o2m", model_bytes()),
        ("folo2-o2m", folo2_bytes()),
        ("folo2-iou_head", folo2_iou_bytes()),
        ("folo2-o2o", folo2_o2o_bytes()),
    ] {
        check_variant_thresholds(label, bytes, backend);
    }
}

#[test]
fn per_class_conf_and_conf_inclusive_match_predictor_cpu() {
    check_all_variants(BackendChoice::Cpu);
}

#[test]
fn per_class_conf_and_conf_inclusive_match_predictor_gpu() {
    if !has_gpu() {
        return;
    }
    check_all_variants(BackendChoice::Webgpu);
}

#[test]
fn per_class_conf_json_parsing_and_invalid_rejection() {
    let d: DetectOptions =
        serde_json::from_str(r#"{"conf":0.4,"perClassConf":{"0":0.25,"2":0.8},"confInclusive":true}"#)
            .unwrap();
    assert_eq!((d.conf_inclusive, d.per_class_conf), (true, Some(BTreeMap::from([(0, 0.25), (2, 0.8)]))));

    let t: TileDetectOptions =
        serde_json::from_str(r#"{"tileSize":320,"perClassConf":{"1":0.6},"confInclusive":true}"#).unwrap();
    assert_eq!((t.conf_inclusive, t.per_class_conf), (true, Some(BTreeMap::from([(1, 0.6)]))));

    let a: TtaDetectOptions =
        serde_json::from_str(r#"{"hflip":false,"perClassConf":{"0":0.0,"3":1.0},"confInclusive":true}"#)
            .unwrap();
    assert_eq!((a.conf_inclusive, a.per_class_conf), (true, Some(BTreeMap::from([(0, 0.0), (3, 1.0)]))));

    assert_eq!(
        serde_json::from_str::<DetectOptions>(r#"{"perClassConf":null}"#).unwrap().per_class_conf,
        None
    );
    assert_eq!(
        serde_json::from_str::<DetectOptions>(r#"{"perClassConf":{}}"#).unwrap().per_class_conf,
        Some(BTreeMap::new())
    );

    for bad in [
        r#"{"perClassConf":[]}"#,
        r#"{"perClassConf":{"-1":0.5}}"#,
        r#"{"perClassConf":{"+0":0.5}}"#,
        r#"{"perClassConf":{"00":0.5}}"#,
        r#"{"perClassConf":{"01":0.5}}"#,
        r#"{"perClassConf":{"1.5":0.5}}"#,
        r#"{"perClassConf":{"abc":0.5}}"#,
        r#"{"perClassConf":{"4294967296":0.5}}"#,
        r#"{"perClassConf":{"0":1.00000001}}"#,
        r#"{"perClassConf":{"0":1.01,"0":0.5}}"#,
        r#"{"perClassConf":{"0":0.5,"0":1.01}}"#,
        r#"{"perClassConf":{"00":0.5,"0":0.5}}"#,
        r#"{"perClassConf":{"0":-1e-12}}"#,
        r#"{"perClassConf":{"0":"0.5"}}"#,
        r#"{"perClassConf":{"0":null}}"#,
        r#"{"confInclusive":"true"}"#,
    ] {
        assert!(serde_json::from_str::<DetectOptions>(bad).is_err(), "DetectOptions: {bad}");
        assert!(serde_json::from_str::<TileDetectOptions>(bad).is_err(), "TileDetectOptions: {bad}");
        assert!(serde_json::from_str::<TtaDetectOptions>(bad).is_err(), "TtaDetectOptions: {bad}");
    }

    let det = load_with_imgsz(model_bytes(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let img = [0u8; 4 * 4 * 4];
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
        let bad_map = Some(BTreeMap::from([(0, bad_val)]));
        assert!(
            pollster::block_on(det.detect(
                &img,
                4,
                4,
                DetectOptions { per_class_conf: bad_map.clone(), ..Default::default() }
            ))
            .is_err()
        );
        assert!(
            pollster::block_on(det.detect_tiled(
                &img,
                4,
                4,
                TileDetectOptions { per_class_conf: bad_map.clone(), ..Default::default() }
            ))
            .is_err()
        );
        assert!(
            pollster::block_on(det.detect_tta(
                &img,
                4,
                4,
                TtaDetectOptions { per_class_conf: bad_map, ..Default::default() }
            ))
            .is_err()
        );
    }
}
