//! The `classes` filter and class-agnostic NMS against `folo_vision::Predictor`.

use folo_vision::{PredictConfig, Predictor};

use super::common::randomize;
use super::*;

cached_bytes!(varied_bytes, {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(7)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    randomize(&m, 7, false);
    save_to_bytes("wasm-classes", "m.folo", |p| m.save(p).unwrap())
});

fn predictor(gpu: bool, conf: f32, classes: Option<Vec<u32>>, agnostic: bool) -> Predictor {
    let cfg = PredictConfig { imgsz: 128, conf, rect: true, classes, agnostic, ..Default::default() };
    Predictor::from_detector(load_vision_det(varied_bytes(), gpu, false), cfg).unwrap()
}

fn check(gpu: bool) {
    let load = if gpu { load_gpu } else { load_cpu };
    let (det, f) = (load(varied_bytes(), 128), TestFrame::new(160, 120));
    let all = f.detect(&det, from_json(r#"{"preset":"fast","conf":0.4}"#)).response.boxes;
    assert!((0..3).all(|c| all.iter().any(|b| b.class == c)), "needs every class: {all:?}");

    // Filtered before `maxDet` counts, by id and by name.
    let square = Some(vec![1]);
    let json = |class: &str| format!(r#"{{"preset":"fast","conf":0.4,"maxDet":5,"classes":[{class}]}}"#);
    let mut p = predictor(gpu, 0.4, square.clone(), false);
    p.set_config(PredictConfig { max_det: 5, ..p.config().clone() }).unwrap();
    let want = pred_boxes(&p, &f.rgb);
    assert!(want.len() == 5 && want.iter().all(|b| b.name == "square"));
    for class in ["1", r#""square""#, r#""SQUARE", 1"#] {
        assert_eq!(f.detect(&det, from_json(&json(class))).response.boxes, want, "{class}");
    }
    assert!(f.detect(&det, from_json(r#"{"conf":0,"classes":[]}"#)).response.boxes.is_empty());

    // Class-agnostic NMS, alone and with both kinds of merging.
    let agnostic =
        f.detect(&det, from_json(r#"{"preset":"fast","conf":0.4,"agnosticNms":true}"#)).response.boxes;
    let p = predictor(gpu, 0.4, None, true);
    assert_eq!(agnostic, pred_boxes(&p, &f.rgb));
    assert!(agnostic.len() < all.len(), "{} of {}", agnostic.len(), all.len());
    let p = predictor(gpu, 0.4, square, true);
    let tiles = |own: &str| -> TileDetectOptions {
        from_json(&format!(r#"{{"preset":"fast","conf":0.4,"tileSize":96,"classes":["square"],{own}}}"#))
    };
    let want = pred_tiled(&p, &f.rgb, &tiles(r#""classAgnostic":true"#));
    assert_eq!(f.tiled(&det, tiles(r#""agnosticNms":true"#)).response.boxes, want);
    assert!(!want.is_empty() && want.iter().all(|b| b.class == 1));
    let views = |own: &str| -> TtaDetectOptions {
        from_json(&format!(r#"{{"preset":"fast","conf":0.4,"scales":[0.75,1],"classes":["square"],{own}}}"#))
    };
    let want = pred_tta(&p, &f.rgb, &views(r#""classAgnostic":true"#));
    assert_eq!(f.tta(&det, views(r#""agnosticNms":true"#)).response.boxes, want);
    assert!(!want.is_empty() && want.iter().all(|b| b.class == 1));
}

#[test]
fn cpu_classes_and_agnostic_nms_match_predictor() {
    check(false);
}

#[test]
fn gpu_classes_and_agnostic_nms_match_predictor() {
    if has_gpu() {
        check(true);
    }
}

cached_bytes!(varied_o2o_bytes, {
    let cfg = FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(17)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    randomize(&m, 17, true);
    save_to_bytes("wasm-classes-o2o", "m2.folo", |p| m.save(p).unwrap())
});

/// The top-k of an `o2o` head must not spend `maxDet` on boxes of other classes.
fn check_o2o(gpu: bool) {
    let load = if gpu { load_gpu } else { load_cpu };
    let (det, f) = (load(varied_o2o_bytes(), 128), TestFrame::new(160, 120));
    let opts = |own: &str| {
        format!(r#"{{"preset":"fast","head":"o2o","conf":0,"tileSize":96,"scales":[0.75,1],{own}}}"#)
    };
    let single = |own: &str| f.detect(&det, from_json(&opts(own))).response.boxes;
    let tiled = |own: &str| f.tiled(&det, from_json(&opts(own))).response.boxes;
    let tta = |own: &str| f.tta(&det, from_json(&opts(own))).response.boxes;

    let all = single(r#""maxDet":1000"#);
    assert_eq!(single(r#""maxDet":4"#), all[..4]);
    let mut outranked = 0;
    for class in 0..3 {
        let of_class: Vec<_> = all.iter().filter(|b| b.class == class).cloned().collect();
        for n in [1, 4] {
            let own = format!(r#""classes":[{class}],"maxDet":{n}"#);
            assert_eq!(single(&own), of_class[..n], "class {class}, {n}");
            outranked += usize::from(all[..n].iter().all(|b| b.class != class));
        }
        let own = format!(r#""classes":[{class}],"maxDet":1"#);
        for merged in [tiled(&own), tta(&own)] {
            assert!(merged.len() == 1 && merged[0].class == class, "class {class}: {merged:?}");
        }
    }
    assert!(outranked > 0, "needs a class whose best box comes after `maxDet` others");

    // The thresholds of single classes act after the cut, as in native prediction: boxes of class 0 take places among
    // the best 20, and no others move up when they are dropped.
    let best = all.iter().filter(|b| b.class < 2).take(20);
    let want: Vec<_> = best.filter(|b| b.class == 1).cloned().collect();
    let more = all.iter().filter(|b| b.class == 1).count();
    assert!(
        (1..20.min(more)).contains(&want.len()),
        "needs both classes among the best: {} of {more}",
        want.len()
    );
    assert_eq!(single(r#""classes":[0,1],"perClassConf":{"0":1},"maxDet":20"#), want);
    let cfg = PredictConfig {
        imgsz: 128,
        conf: 0.0,
        rect: true,
        head: Some(HeadMode::O2o),
        classes: Some(vec![0, 1]),
        max_det: 20,
        ..Default::default()
    };
    let mut p = Predictor::from_detector(load_vision_det(varied_o2o_bytes(), gpu, false), cfg).unwrap();
    p.set_per_class_conf(Some([(0, 1.0)].into())).unwrap();
    assert_eq!(pred_boxes(&p, &f.rgb), want);
}

#[test]
fn cpu_o2o_filters_classes_before_max_det() {
    check_o2o(false);
}

#[test]
fn gpu_o2o_filters_classes_before_max_det() {
    if has_gpu() {
        check_o2o(true);
    }
}

#[test]
fn unknown_classes_are_errors_and_an_o2o_head_says_that_it_has_no_nms() {
    let (det, f) = (load_cpu(folo2_o2o_bytes(), 128), TestFrame::new(64, 64));
    let run = |json: &str| block_on(det.detect(&f.img, 64, 64, from_json(json)));
    assert_eq!(
        run(r#"{"classes":["hexagon"]}"#).unwrap_err(),
        "classes: the model has no class named \"hexagon\""
    );
    assert_eq!(
        run(r#"{"classes":[3]}"#).unwrap_err(),
        "classes: the model has no class 3, its ids are below 3"
    );
    assert_json_err_all::<DetectOptions>(&[
        r#"{"classes":"square"}"#,
        r#"{"classes":[-1]}"#,
        r#"{"classes":[null]}"#,
    ]);

    let notes = |json: &str| run(json).unwrap().response.effective.unwrap().notes;
    let about = |notes: &[String]| notes.iter().filter(|n| n.contains("agnosticNms")).count();
    assert_eq!(about(&notes(r#"{"head":"o2o","agnosticNms":true}"#)), 1);
    assert_eq!(about(&notes(r#"{"head":"o2o"}"#)), 0);
    assert_eq!(about(&notes(r#"{"head":"o2m","agnosticNms":true}"#)), 0);
}
