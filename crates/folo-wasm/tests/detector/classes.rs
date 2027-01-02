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

cached_bytes!(varied_o2o_bytes, {
    let cfg = FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(17)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    randomize(&m, 17, true);
    save_to_bytes("wasm-classes-o2o", "m2.folo", |p| m.save(p).unwrap())
});

fn predictor(gpu: bool, conf: f32, classes: Option<Vec<u32>>, agnostic: bool) -> Predictor {
    let cfg = PredictConfig { imgsz: 128, conf, rect: true, classes, agnostic, ..Default::default() };
    Predictor::from_detector(load_vision_det(varied_bytes(), gpu, false), cfg).unwrap()
}

#[test]
fn classes_agnostic_nms_and_o2o_filter_match_predictor() {
    let backends: &[bool] = if has_gpu() { &[false, true] } else { &[false] };
    let f = TestFrame::new(160, 120);
    for &gpu in backends {
        let load = if gpu { load_gpu } else { load_cpu };
        let det = load(varied_bytes(), 128);
        let all = f.detect(&det, from_json(r#"{"preset":"fast","conf":0.4}"#)).response.boxes;
        assert!((0..3).all(|c| all.iter().any(|b| b.class == c)));

        let square = Some(vec![1]);
        let mut p = predictor(gpu, 0.4, square.clone(), false);
        p.set_config(PredictConfig { max_det: 5, ..p.config().clone() }).unwrap();
        let want = pred_boxes(&p, &f.rgb);
        assert!(want.len() == 5 && want.iter().all(|b| b.name == "square"));
        for class in ["1", r#""square""#, r#""SQUARE", 1"#] {
            let json = format!(r#"{{"preset":"fast","conf":0.4,"maxDet":5,"classes":[{class}]}}"#);
            assert_eq!(f.detect(&det, from_json(&json)).response.boxes, want, "{class}");
        }
        assert!(f.detect(&det, from_json(r#"{"conf":0,"classes":[]}"#)).response.boxes.is_empty());

        let agnostic =
            f.detect(&det, from_json(r#"{"preset":"fast","conf":0.4,"agnosticNms":true}"#)).response.boxes;
        assert_eq!(agnostic, pred_boxes(&predictor(gpu, 0.4, None, true), &f.rgb));
        assert!(agnostic.len() < all.len());
        let p = predictor(gpu, 0.4, square, true);
        let tiles = |own: &str| -> TileDetectOptions {
            from_json(&format!(r#"{{"preset":"fast","conf":0.4,"tileSize":96,"classes":["square"],{own}}}"#))
        };
        let want = pred_tiled(&p, &f.rgb, &tiles(r#""classAgnostic":true"#));
        assert_eq!(f.tiled(&det, tiles(r#""agnosticNms":true"#)).response.boxes, want);
        assert!(!want.is_empty() && want.iter().all(|b| b.class == 1));
        let views = |own: &str| -> TtaDetectOptions {
            from_json(&format!(
                r#"{{"preset":"fast","conf":0.4,"scales":[0.75,1],"classes":["square"],{own}}}"#
            ))
        };
        let want = pred_tta(&p, &f.rgb, &views(r#""classAgnostic":true"#));
        assert_eq!(f.tta(&det, views(r#""agnosticNms":true"#)).response.boxes, want);
        assert!(!want.is_empty() && want.iter().all(|b| b.class == 1));

        // O2O top-k filters classes before maxDet, and perClassConf applies after cut.
        let det_o2o = load(varied_o2o_bytes(), 128);
        let opts = |own: &str| {
            format!(r#"{{"preset":"fast","head":"o2o","conf":0,"tileSize":96,"scales":[0.75,1],{own}}}"#)
        };
        let single = |own: &str| f.detect(&det_o2o, from_json(&opts(own))).response.boxes;
        let all_o = single(r#""maxDet":1000"#);
        assert_eq!(single(r#""maxDet":4"#), all_o[..4]);
        let mut outranked = 0;
        for class in 0..3 {
            let of_c: Vec<_> = all_o.iter().filter(|b| b.class == class).cloned().collect();
            for n in [1, 4] {
                assert_eq!(single(&format!(r#""classes":[{class}],"maxDet":{n}"#)), of_c[..n]);
                outranked += usize::from(all_o[..n].iter().all(|b| b.class != class));
            }
            let own = format!(r#""classes":[{class}],"maxDet":1"#);
            for merged in [
                f.tiled(&det_o2o, from_json(&opts(&own))).response.boxes,
                f.tta(&det_o2o, from_json(&opts(&own))).response.boxes,
            ] {
                assert!(merged.len() == 1 && merged[0].class == class);
            }
        }
        assert!(outranked > 0);
        let want: Vec<_> =
            all_o.iter().filter(|b| b.class < 2).take(20).filter(|b| b.class == 1).cloned().collect();
        let more = all_o.iter().filter(|b| b.class == 1).count();
        assert!((1..20.min(more)).contains(&want.len()));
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
        let mut p2 = Predictor::from_detector(load_vision_det(varied_o2o_bytes(), gpu, false), cfg).unwrap();
        p2.set_per_class_conf(Some([(0, 1.0)].into())).unwrap();
        assert_eq!(pred_boxes(&p2, &f.rgb), want);
    }

    // Unknown classes & O2O agnosticNms note.
    let (det, f64) = (load_cpu(folo2_o2o_bytes(), 128), TestFrame::new(64, 64));
    let run = |json: &str| block_on(det.detect(&f64.img, 64, 64, from_json(json)));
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
    let about = |json: &str| {
        run(json)
            .unwrap()
            .response
            .effective
            .unwrap()
            .notes
            .iter()
            .filter(|n| n.contains("agnosticNms"))
            .count()
    };
    assert_eq!(
        (
            about(r#"{"head":"o2o","agnosticNms":true}"#),
            about(r#"{"head":"o2o"}"#),
            about(r#"{"head":"o2m","agnosticNms":true}"#)
        ),
        (1, 0, 0)
    );
}
