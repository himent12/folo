use super::super::test_util::{fake_pred, open_compare_sample, sbox};
use super::*;
use crate::api::Backend;
use crate::app::tests::drive;

fn fake_model(id: &str, name: &str, classes: &[&str]) -> Model {
    let mut m = crate::api::mock::MockBackend::new(4200, true).models().unwrap().remove(0);
    m.id = id.into();
    m.name = name.into();
    m.classes = classes.iter().map(|s| (*s).into()).collect();
    m
}

fn export_json(
    img: &str,
    iou: Option<f32>,
    iou_a: Option<f32>,
    iou_b: Option<f32>,
    s: &CompareSummary,
    pa: &PredictResponse,
    ra: &[&ScoredBox],
    pb: &PredictResponse,
    rb: &[&ScoredBox],
) -> serde_json::Value {
    let sa = CompareSideExport {
        model: "shapes-n",
        model_id: "m_a",
        iou: iou_a,
        per_class_conf: None,
        pred: pa,
        boxes: ra,
    };
    let sb = CompareSideExport {
        model: "shapes-s",
        model_id: "m_b",
        iou: iou_b,
        per_class_conf: None,
        pred: pb,
        boxes: rb,
    };
    serde_json::from_str(
        &compare_detections_json(img, (640, 480), 0.25, None, iou, None, s, Some(&sa), Some(&sb)).unwrap(),
    )
    .unwrap()
}

#[test]
fn default_model_b_prefers_same_classes_then_distinct_then_fallback() {
    let (a, b, c) = (
        fake_model("m_a", "shapes-n", &["circle", "square"]),
        fake_model("m_b", "coco-n", &["person"]),
        fake_model("m_c", "shapes-s", &["circle", "square"]),
    );
    assert_eq!(
        pick_default_model_b(Some(&a), &[a.clone(), b.clone(), c]).map(|m| m.id.as_str()),
        Some("m_c")
    );
    assert_eq!(pick_default_model_b(Some(&a), &[a.clone(), b]).map(|m| m.id.as_str()), Some("m_b"));
    assert_eq!(pick_default_model_b(Some(&a), std::slice::from_ref(&a)).map(|m| m.id.as_str()), Some("m_a"));
}

#[test]
fn summarize_comparison_computes_deltas_speedup_and_class_sets() {
    let a = vec![sbox(0, "circle", 0.9), sbox(1, "square", 0.8)];
    let b = vec![sbox(0, "circle", 0.95), sbox(0, "circle", 0.85), sbox(2, "triangle", 0.7)];
    let (pa, pb) = (fake_pred("m_a", 20.0, a.clone()), fake_pred("m_b", 10.0, b.clone()));
    let (ra, rb): (Vec<_>, Vec<_>) = (a.iter().collect(), b.iter().collect());

    let s = summarize_comparison(Some(&ra), Some(&rb), Some(&pa), Some(&pb));
    assert_eq!((s.count_a, s.count_b, s.count_delta), (Some(2), Some(3), Some(1)));
    assert_eq!(
        (format_signed_delta(s.count_delta).as_str(), format_latency_comparison(&s).as_str()),
        ("+1", "-10.0 ms · B 2.0× faster")
    );
    assert_eq!(s.shared_classes, vec!["circle"]);
    assert_eq!(s.only_a_classes, vec!["square"]);
    assert_eq!(s.only_b_classes, vec!["triangle"]);

    let p = summarize_comparison(Some(&ra), None, Some(&pa), None);
    assert_eq!((p.count_a, p.count_b, p.count_delta), (Some(2), None, None));
    assert_eq!(
        (
            format_signed_delta(p.count_delta).as_str(),
            format_latency_comparison(&p).as_str(),
            p.shared_classes.is_empty()
        ),
        ("—", "—", true)
    );
}

#[test]
fn compare_json_serializes_both_sides_and_partial_states() {
    let (a, b) = (vec![sbox(0, "circle", 0.91)], vec![sbox(0, "circle", 0.88), sbox(1, "square", 0.77)]);
    let (pa, pb) = (fake_pred("m_a", 12.0, a.clone()), fake_pred("m_b", 18.0, b.clone()));
    let (ra, rb): (Vec<_>, Vec<_>) = (a.iter().collect(), b.iter().collect());
    let s = summarize_comparison(Some(&ra), Some(&rb), Some(&pa), Some(&pb));
    let v = export_json("shapes / val_001.png", Some(0.7), Some(0.7), None, &s, &pa, &ra, &pb, &rb);
    assert_eq!(
        (
            &v["mode"],
            &v["comparison"]["count_delta"],
            &v["comparison"]["shared_classes"][0],
            &v["comparison"]["only_b_classes"][0]
        ),
        (
            &serde_json::json!("compare"),
            &serde_json::json!(1),
            &serde_json::json!("circle"),
            &serde_json::json!("square")
        )
    );
    assert!(v["a"]["model"] == "shapes-n" && v["a"]["cold"] == false && v["a"].get("iou").is_some());
    assert!(v["b"]["model"] == "shapes-s" && v["b"]["cold"] == false && v["b"].get("iou").is_none());
}

#[test]
fn cold_start_prediction_suppresses_speedup_claim_and_serializes_cold_flags() {
    let (a, b) = (vec![sbox(0, "circle", 0.91)], vec![sbox(0, "circle", 0.88)]);
    let (mut pa, pb) = (fake_pred("m_a", 2.0, a.clone()), fake_pred("m_b", 0.1, b.clone()));
    pa.cold = true;
    let (ra, rb): (Vec<_>, Vec<_>) = (a.iter().collect(), b.iter().collect());

    let s_a = summarize_comparison(Some(&ra), Some(&rb), Some(&pa), Some(&pb));
    assert_eq!(
        (s_a.cold_a, s_a.cold_b, s_a.speedup_ratio, format_latency_comparison(&s_a).as_str()),
        (Some(true), Some(false), None, "Warm-up (A)")
    );
    let (mut pa_warm, mut pb_cold) = (pa.clone(), pb.clone());
    (pa_warm.cold, pb_cold.cold) = (false, true);
    let s_both = summarize_comparison(Some(&ra), Some(&rb), Some(&pa), Some(&pb_cold));
    assert_eq!(s_both.speedup_ratio, None);
    assert_eq!(format_latency_comparison(&s_both), "Warm-up (A & B)");
    let s_b = summarize_comparison(Some(&ra), Some(&rb), Some(&pa_warm), Some(&pb_cold));
    assert_eq!(s_b.speedup_ratio, None);
    assert_eq!(format_latency_comparison(&s_b), "Warm-up (B)");

    let cap = compare_pane_caption_parts("A", "shapes-n", Some(1), Some(2.0), true);
    assert_eq!((cap.title.as_str(), cap.meta.as_str()), ("A · shapes-n", "1 det · 2.0 ms (cold)"));
    let v = export_json("val_001.png", None, None, None, &s_a, &pa, &ra, &pb, &rb);
    assert!(
        v["comparison"]["cold_a"] == true
            && v["comparison"]["cold_b"] == false
            && v["comparison"]["speedup_ratio"].is_null()
            && v["a"]["cold"] == true
            && v["b"]["cold"] == false
    );
}

#[test]
fn class_diff_status_filtering_and_json_payload_cover_both_only_a_and_only_b() {
    let a = vec![sbox(0, "circle", 0.90), sbox(1, "square", 0.80)];
    let b = vec![sbox(0, "circle", 0.95), sbox(0, "circle", 0.85), sbox(2, "triangle", 0.70)];
    let (pa, pb) = (fake_pred("m_a", 12.0, a.clone()), fake_pred("m_b", 10.0, b.clone()));
    let (ra, rb): (Vec<_>, Vec<_>) = (a.iter().collect(), b.iter().collect());

    let s = summarize_comparison(Some(&ra), Some(&rb), Some(&pa), Some(&pb));
    assert_eq!(s.filtered_classes(CompareClassFilter::All).len(), 3);
    for (f, name, st) in [
        (CompareClassFilter::Both, "circle", CompareClassStatus::Both),
        (CompareClassFilter::OnlyA, "square", CompareClassStatus::OnlyA),
        (CompareClassFilter::OnlyB, "triangle", CompareClassStatus::OnlyB),
    ] {
        let rows = s.filtered_classes(f);
        assert!(rows.len() == 1 && rows[0].name == name && rows[0].status == Some(st));
    }
    let both = s.filtered_classes(CompareClassFilter::Both)[0];
    assert!(
        (both.mean_score_a.unwrap() - 0.90).abs() < 1e-4 && (both.mean_score_b.unwrap() - 0.90).abs() < 1e-4
    );

    let v = export_json("val_001.png", Some(0.7), Some(0.7), Some(0.7), &s, &pa, &ra, &pb, &rb);
    assert!(
        v["comparison"]["class_diff"]["both"] == 1
            && v["comparison"]["class_diff"]["only_a"] == 1
            && v["comparison"]["class_diff"]["only_b"] == 1
    );
    let rows = v["comparison"]["classes"].as_array().unwrap();
    for (name, st) in [("circle", "both"), ("square", "only_a"), ("triangle", "only_b")] {
        assert!(rows.iter().any(|r| r["name"] == name && r["status"] == st));
    }
}

#[test]
fn playground_compare_renders_class_diff_filters_and_exports_ab_json() {
    let (mut app, window) = open_compare_sample(true);
    let dir = folo_test_support::TestDir::new("desktop-play-cmp-diff-ui");
    drive(&mut app, window, |this, _, cx| {
        let mid_a = this.play_shown_model().map(|m| m.id.clone()).unwrap_or_else(|| "m_a".into());
        let mid_b = this.play_shown_model_b().map(|m| m.id.clone()).unwrap_or_else(|| "m_b".into());
        this.play_pred =
            Load::Ready(fake_pred(&mid_a, 11.0, vec![sbox(0, "circle", 0.91), sbox(1, "square", 0.82)]));
        this.play_compare.pred_b =
            Load::Ready(fake_pred(&mid_b, 8.5, vec![sbox(0, "circle", 0.94), sbox(2, "triangle", 0.77)]));
        cx.notify();
    });
    app.frame(window.into());
    drive(&mut app, window, |this, _, _| {
        let keys: Vec<String> = this.focus.borrow().keys().map(|k| k.to_string()).collect();
        for expected in [
            "play-cmp-cls-all",
            "play-cmp-cls-both",
            "play-cmp-cls-a",
            "play-cmp-cls-b",
            "play-export-json",
            "play-copy-json",
        ] {
            assert!(keys.iter().any(|k| k == expected), "missing {expected} in {keys:?}");
        }
    });

    let out = dir.path().join("compare-ab.json");
    app.platform().answer_prompts(Some(vec![out.clone()]));
    drive(&mut app, window, |this, _, cx| this.export_play_json(cx));
    app.run_until_idle();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert!(
        v["mode"] == "compare"
            && v["comparison"]["class_diff"]["both"] == 1
            && v["comparison"]["class_diff"]["only_a"] == 1
            && v["comparison"]["class_diff"]["only_b"] == 1
    );
    drive(&mut app, window, |this, _, _| {
        assert!(this.toasts.iter().any(|t| t.title == "Exported A/B compare JSON"))
    });
}

#[test]
fn playground_compare_delta_ignores_stale_side_during_rerun_interval() {
    let (mut app, window) = open_compare_sample(false);
    drive(&mut app, window, |this, _, cx| {
        let (mid_a, mid_b) = (this.play_model.clone().unwrap(), this.play_compare.model_b.clone().unwrap());
        let image_gen = this.play_compare.pred_a_meta.as_ref().expect("pred_a_meta").image_gen;
        let (iou_bits, floor) = (this.play_iou.to_bits(), this.play_conf.min(crate::app::PLAY_CONF_FLOOR));
        let mk_meta = |model_id, target| {
            Some(PlayPredMeta {
                image_gen,
                model_id,
                iou_bits,
                target,
                floor,
                per_class_conf: BTreeMap::new(),
            })
        };
        this.play_pred_pending = false;
        this.play_compare.pred_b_pending = false;
        this.play_pred = Load::Ready(fake_pred(&mid_a, 9.0, vec![sbox(0, "circle", 0.91)]));
        this.play_compare.pred_a_meta = mk_meta(mid_a, this.play_target);
        let stale = Some(crate::local::Target::Cpu);
        assert_ne!(stale, this.play_target);
        this.play_compare.pred_b = Load::Ready(fake_pred(&mid_b, 12.0, vec![sbox(1, "square", 0.88)]));
        this.play_compare.pred_b_meta = mk_meta(mid_b, stale);
        this.focus.borrow_mut().clear();
        cx.notify();
    });
    app.frame(window.into());
    drive(&mut app, window, |this, _, _| {
        assert!(this.pred_a_is_fresh() && !this.pred_b_is_fresh());
        assert!(!this.focus.borrow().keys().any(|k| k.as_ref() == "play-cmp-cls-both"));
    });
}
