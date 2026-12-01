//! Deterministic tests for Benchmark Compare and External Predictions entry support.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;

use folo_test_support::TestDir;

use super::Route;
use super::test_helpers::AppHarness;
use crate::api::mock::MockBackend;
use crate::api::*;
use crate::bench::*;
use crate::store::Load;

fn mk_preds(imgs: &[BenchImage], score: f32) -> Vec<BenchPrediction> {
    imgs.iter()
        .map(|im| BenchPrediction {
            image: im.id.clone(),
            condition: None,
            severity: None,
            boxes: vec![BenchDetection { class: 0, score, x1: 8.0, y1: 8.0, x2: 32.0, y2: 32.0 }],
        })
        .collect()
}
fn write_preds(path: &std::path::Path, recs: Vec<BenchPrediction>) {
    std::fs::write(path, serde_json::to_string(&BenchPredictions { predictions: recs }).unwrap()).unwrap();
}
fn check_ext_path(h: &mut AppHarness, path: &std::path::Path) {
    let p = path.to_string_lossy().to_string();
    h.drive_settle(move |t, _, cx| {
        t.bench.external.as_ref().unwrap().file_path.update(cx, |i, cx| i.set_text(&p, cx));
        t.check_typed_external_file(cx);
    });
}

#[test]
fn compare_selection_caveats_intervals_and_route_lifecycle() {
    let api = MockBackend::new(4200, true);
    let benches = api.benches().unwrap();
    let bench = benches.iter().find(|b| b.id == "bn_3c90").unwrap();
    let entries = api.bench_entries(&bench.id).unwrap();

    let (defaults, pinned) =
        (default_compare_entries(&entries, None), default_compare_entries(&entries, Some("be_3c03")));
    assert!(
        defaults.len() == COMPARE_MAX
            && defaults[0] == "be_3c01"
            && pinned.len() == COMPARE_MAX
            && pinned[0] == "be_3c03"
            && reconcile_compare_entries(
                &["be_3c01".into(), "be_3c06".into(), "be_3c01".into(), "missing".into(), "be_3c02".into()],
                &entries
            ) == ["be_3c01", "be_3c02"]
    );

    let find = |id: &str| entries.iter().find(|e| e.id == id).unwrap().clone();
    let (lead, partial_cls, agent) = (find("be_3c01"), find("be_3c04"), find("be_3c05"));
    let mut old = lead.clone();
    (old.id, old.name, old.fingerprint) = ("be_old".into(), "older-run".into(), "old-fp".into());
    let cavs = compare_caveats(&[lead.clone(), partial_cls, agent, old], bench);
    assert!(
        ["earlier version", "Fewer images", "Conditions left out", "No confidences", "does not know"]
            .iter()
            .all(|n| cavs.iter().any(|c| c.contains(n)))
    );
    assert_eq!(
        (
            best_in_row(&[Some(80.0), Some(95.0), Some(80.04)], &[false, true, false], 1, true),
            best_in_row(&[Some(4.1), Some(2.3), None], &[false, false, false], 1, false),
        ),
        (vec![true, false, true], vec![false, true, false])
    );

    let (mut a, mut b_lo, mut b_ov) = (lead.clone(), lead.clone(), lead);
    (a.map50_95, a.ci95) = (Some(0.80), Some([0.75, 0.85]));
    (b_lo.id, b_lo.name, b_lo.map50_95, b_lo.ci95) =
        ("be_b".into(), "weaker".into(), Some(0.60), Some([0.55, 0.65]));
    (b_ov.id, b_ov.name, b_ov.map50_95, b_ov.ci95) =
        ("be_ov".into(), "close".into(), Some(0.78), Some([0.72, 0.84]));
    let dom = intervals_domain(&[a.clone(), b_lo.clone()]).unwrap();
    assert!(
        dom.0 < 0.55
            && dom.1 > 0.85
            && intervals_verdict(&[a.clone(), b_lo], bench).contains("non-overlapping")
            && intervals_verdict(&[a, b_ov], bench).contains("overlapping")
    );

    assert_eq!(
        (Route::parse("bench-compare:bn_3c90"), Route::parse("bench-compare:")),
        (Some(Route::BenchCompare("bn_3c90".into())), None)
    );
    let mut h = AppHarness::open();
    h.nav(Route::Bench("bn_3c90".into()));
    h.assert_keys(&["bench-compare-open", "bench-external-open"]);
    h.drive_settle(|t, w, cx| {
        t.open_bench_compare("bn_3c90", None, w, cx);
        assert_eq!(t.route, Route::BenchCompare("bn_3c90".into()));
    });
    h.drive_frame(|t, _, cx| {
        let cmp = t.bench.compare.get("bn_3c90").cloned().unwrap();
        assert_eq!(cmp.len(), 4);
        t.compare_make_baseline("bn_3c90", &cmp[1], cx);
        assert_eq!(t.bench.compare.get("bn_3c90").unwrap()[0], cmp[1]);
        let last = t.bench.compare.get("bn_3c90").unwrap()[3].clone();
        t.compare_remove_entry("bn_3c90", &last, cx);
        assert_eq!(t.bench.compare.get("bn_3c90").unwrap().len(), 3);
        t.compare_add_entry("bn_3c90", last, cx);
    });
    h.notify_frame(|t, _| {
        let cmp = t.bench.compare.get("bn_3c90").cloned().unwrap();
        t.bench.entries.get_mut("bn_3c90").and_then(|l| l.ready_mut()).unwrap().retain(|e| e.id != cmp[3]);
        t.bench.results.insert(
            ("bn_3c90".into(), cmp[2].clone()),
            Load::Failed(ApiError::new("not_found", "Result missing")),
        );
    });
    let (e0, e2) = h.read(|t| {
        let c = t.bench.compare.get("bn_3c90").unwrap();
        assert_eq!(c.len(), 3);
        (c[0].clone(), c[2].clone())
    });
    h.assert_keys(&["bench-cmp-add", &format!("bench-cmp-res-retry-{e2}")]);
    assert!(h.read(|t| t.bench.results.get(&("bn_3c90".into(), e0)).and_then(|l| l.ready()).is_some()));
    h.drive(|t, _, cx| {
        t.compare_add_entry("bn_3c90", "be_3c05".into(), cx);
        assert_eq!(t.bench.compare.get("bn_3c90").unwrap().len(), 4);
    });
}

#[test]
fn external_predictions_parse_validate_upload_and_inline_form_guards() {
    let api = MockBackend::new(4200, true);
    let bench = api.benches().unwrap().into_iter().find(|b| b.id == "bn_7a04").unwrap();
    let cat: Vec<_> = api.bench_catalog().unwrap().conditions.into_iter().map(|c| c.id).collect();
    let imgs = api.bench_images(&bench.id, 0, 1000, None).unwrap().images;
    let img_ids: Vec<_> = imgs.iter().map(|i| i.id.clone()).collect();

    for (raw, want) in [
        ("yolo26n-predictions.json", "yolo26n"),
        ("rtdetr_prediction.jsonl", "rtdetr"),
        ("predictions.json", "predictions"),
    ] {
        assert_eq!(suggest_external_name(raw), want);
    }

    let recs = mk_preds(&imgs, 0.82);
    let parsed = parse_predictions_text(
        &serde_json::to_string(&BenchPredictions { predictions: recs.clone() }).unwrap(),
    )
    .unwrap();
    assert!(parsed.has_scores);
    let checked = check_predictions(parsed, &bench, Some(&img_ids), &cat, true).unwrap();
    let jsonl = recs.iter().map(|r| serde_json::to_string(r).unwrap()).collect::<Vec<_>>().join("\n");
    assert!(
        checked.summary.images == imgs.len()
            && checked.summary.boxes == imgs.len()
            && checked.summary.conditions.is_empty()
            && check_predictions(parse_predictions_text(&jsonl).unwrap(), &bench, Some(&img_ids), &cat, true)
                .unwrap()
                .summary
                .images
                == imgs.len()
    );

    let id0 = &img_ids[0];
    for (raw, needles) in [
        (
            format!(
                r#"[{{"image":"{id0}","boxes":[{{"class":0,"score":0.9,"x1":50,"y1":10,"x2":10,"y2":40}}]}}]"#
            ),
            &["Record 1, box 1", "corners"][..],
        ),
        (
            format!(
                r#"[{{"image":"{id0}","boxes":[{{"class":999,"score":0.9,"x1":10,"y1":10,"x2":20,"y2":20}}]}}]"#
            ),
            &["class 999"][..],
        ),
        (format!(r#"[{{"image":"{id0}","boxes":[]}}]"#), &["unchanged record"][..]),
    ] {
        let err =
            check_predictions(parse_predictions_text(&raw).unwrap(), &bench, Some(&img_ids), &cat, true)
                .unwrap_err();
        assert!(needles.iter().all(|n| err.contains(n)), "{err}");
    }

    assert!(parts_of(&checked.predictions, &bench.plan, 256).len() > 1);
    let done = upload_external_predictions(
        &api,
        &bench.id,
        "yolo26n-ext".into(),
        true,
        &bench.plan,
        &checked.predictions,
        256,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(
        done.status == BenchEntryStatus::Done
            && done.contestant == BenchContestant::External
            && done.score.is_some()
            && api.bench_entry(&bench.id, &done.id).unwrap().name == "yolo26n-ext"
    );
    assert_eq!(
        upload_external_predictions(
            &api,
            &bench.id,
            "should-not-exist".into(),
            true,
            &bench.plan,
            &checked.predictions,
            256,
            &AtomicBool::new(true),
        )
        .unwrap_err()
        .code,
        "cancelled"
    );
    assert!(api.bench_entries(&bench.id).unwrap().iter().all(|e| e.name != "should-not-exist"));

    let dir = TestDir::new("folo-desktop-ext");
    let mut h = AppHarness::open();
    h.nav(Route::Bench("bn_7a04".into()));
    let (p1, p2, p_bad, p_over, p_dup) = (
        dir.path().join("yolo26s-predictions.json"),
        dir.path().join("second-predictions.json"),
        dir.path().join("malformed.jsonl"),
        dir.path().join("over-one-score.json"),
        dir.path().join("dup-diff-score.json"),
    );
    write_preds(&p1, mk_preds(&imgs, 0.77));
    write_preds(&p2, mk_preds(&imgs, 0.75));
    std::fs::write(&p_bad, "{ not valid jsonl").unwrap();
    write_preds(&p_over, mk_preds(&imgs, 2.0));
    let mut dup_recs = mk_preds(&imgs, 0.8);
    dup_recs.push(BenchPrediction {
        image: imgs[0].id.clone(),
        condition: None,
        severity: None,
        boxes: vec![BenchDetection { class: 0, score: 0.3, x1: 8.0, y1: 8.0, x2: 32.0, y2: 32.0 }],
    });
    write_preds(&p_dup, dup_recs);

    h.drive(|t, w, cx| {
        t.open_external_entry("bn_7a04", w, cx);
        assert_eq!(t.shown_bench_form(), Some(BenchForm::External));
        t.check_typed_external_file(cx);
        assert!(t.bench.external.as_ref().unwrap().check.as_ref().is_some_and(Result::is_err));
    });
    check_ext_path(&mut h, &p1);
    h.drive(|t, _, cx| {
        let f = t.bench.external.as_ref().unwrap();
        assert!(f.check.as_ref().is_some_and(Result::is_ok) && f.name.read(cx).text() == "yolo26s");
        f.name.update(cx, |i, cx| i.set_text("my-custom-detector", cx));
    });
    check_ext_path(&mut h, &p2);
    assert_eq!(
        h.drive(|t, _, cx| t.bench.external.as_ref().unwrap().name.read(cx).text().to_string()),
        "my-custom-detector"
    );

    let bad_s = p_bad.to_string_lossy().to_string();
    h.drive_settle(move |t, _, cx| {
        t.bench.external.as_ref().unwrap().file_path.update(cx, |i, cx| i.set_text(&bad_s, cx));
        t.submit_external_entry(cx);
    });
    h.read(|t| {
        assert!(
            t.bench
                .external
                .as_ref()
                .unwrap()
                .error
                .as_ref()
                .is_some_and(|e| e.message.contains("Check file"))
                && t.bench.entries.get("bn_7a04").and_then(|l| l.ready()).unwrap().is_empty()
        )
    });

    for (path, err_needle) in [(&p_over, "between 0 and 1"), (&p_dup, "different boxes")] {
        h.drive(|t, _, cx| t.set_external_scored(false, cx));
        check_ext_path(&mut h, path);
        h.drive_settle(|t, _, cx| {
            let f = t.bench.external.as_ref().unwrap();
            assert!(!f.scored && f.check.as_ref().is_some_and(Result::is_ok));
            t.set_external_scored(true, cx);
        });
        h.drive_settle(|t, _, cx| {
            assert!(
                t.bench
                    .external
                    .as_ref()
                    .unwrap()
                    .check
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .unwrap_err()
                    .contains(err_needle)
            );
            t.submit_external_entry(cx);
        });
        assert!(h.read(|t| t.bench.entries.get("bn_7a04").and_then(|l| l.ready()).unwrap().is_empty()));
    }

    let cancel_probe = Arc::new(AtomicBool::new(false));
    h.drive(|t, _, cx| t.set_external_scored(false, cx));
    check_ext_path(&mut h, &p_dup);
    let (orig, probe) = (p_dup.to_string_lossy().to_string(), cancel_probe.clone());
    h.drive(move |t, w, cx| {
        t.bench.external.as_ref().unwrap().file_path.update(cx, |i, cx| i.set_text("other.json", cx));
        t.set_external_scored(true, cx);
        t.bench.external.as_ref().unwrap().file_path.update(cx, |i, cx| i.set_text(&orig, cx));
        t.submit_external_entry(cx);
        let f = t.bench.external.as_mut().unwrap();
        assert!(f.error.as_ref().is_some_and(|e| e.message.contains("Check file")));
        f.cancel = Some(probe);
        t.navigate(Route::Bench("bn_3c90".into()), w, cx);
    });
    assert!(cancel_probe.load(Ordering::Relaxed));

    h.nav(Route::Bench("bn_7a04".into()));
    h.drive(|t, w, cx| t.open_external_entry("bn_7a04", w, cx));
    check_ext_path(&mut h, &p1);
    h.drive_settle(|t, _, cx| t.submit_external_entry(cx));
    h.read(|t| {
        assert!(
            t.bench.external.is_none()
                && t.bench
                    .entries
                    .get("bn_7a04")
                    .and_then(|l| l.ready())
                    .unwrap()
                    .iter()
                    .any(|e| e.name == "yolo26s" && e.contestant == BenchContestant::External)
        )
    });
}

#[test]
fn agent_calibration_parity_narrow_compare_viewports_and_immediate_sse_cleanup() {
    let api = MockBackend::new(4200, true);
    let started = api
        .start_bench_entry(
            "bn_3c90",
            &StartBenchEntry {
                contestant: BenchContestantSpec::Agent {
                    agent: LabelAgentId::Claude,
                    model: Some("sonnet".into()),
                    effort: Some(LabelEffort::Medium),
                },
                name: Some("Claude Code calibrated".into()),
                max_images: Some(16),
                conditions: Some(false),
            },
        )
        .unwrap();
    let bench = api.benches().unwrap().into_iter().find(|b| b.id == "bn_3c90").unwrap();
    let entries = api.bench_entries("bn_3c90").unwrap();
    let (lead, unscored) = (
        entries.iter().find(|e| e.id == "be_3c01").unwrap().clone(),
        entries.iter().find(|e| e.id == "be_3c05").unwrap().clone(),
    );
    assert!(
        started.scored
            && !unscored.scored
            && compare_caveats(&[lead.clone(), unscored.clone()], &bench)
                .iter()
                .any(|c| c.contains("No confidences"))
    );

    let model_res = api.bench_result("bn_3c90", "be_3c01").unwrap();
    let mut scored_agent = unscored;
    (scored_agent.id, scored_agent.name, scored_agent.scored) =
        ("be_agent_cal".into(), "Claude Code (calibrated)".into(), true);
    let mut score = model_res.entry.score.clone().unwrap();
    (score.total, score.partial) = (61.5, true);
    score.axes.iter_mut().filter(|a| a.axis == BenchAxis::Robustness).for_each(|a| a.value = None);
    scored_agent.score = Some(score);
    assert!(
        !compare_caveats(&[lead, scored_agent.clone()], &bench).iter().any(|c| c.contains("No confidences"))
    );

    for (w, ht) in [(780., 700.), (1120., 760.), (1440., 900.)] {
        let mut h = AppHarness::open_at(w, ht);
        let res = BenchResult {
            entry: scored_agent.clone(),
            accuracy: model_res.accuracy.clone(),
            robustness: None,
            calibration: model_res.calibration.clone(),
            localization: model_res.localization.clone(),
            self_labeling: model_res.self_labeling.clone(),
        };
        h.nav(Route::Bench("bn_3c90".into()));
        h.drive_frame(|t, w, cx| {
            t.bench
                .entries
                .get_mut("bn_3c90")
                .and_then(|l| l.ready_mut())
                .unwrap()
                .push(scored_agent.clone());
            t.bench.results.insert(("bn_3c90".into(), scored_agent.id.clone()), Load::Ready(res));
            t.navigate(Route::BenchEntry("bn_3c90".into(), scored_agent.id.clone()), w, cx);
        });
        h.nav(Route::BenchEntry("bn_3c90".into(), "be_3c05".into()));
        h.drive_settle(|t, w, cx| t.open_bench_compare("bn_3c90", Some(&scored_agent.id), w, cx));
    }

    let mut h = AppHarness::open();
    h.nav(Route::BenchCompare("bn_3c90".into()));
    let (_tx, rx) = channel::<BenchEvent>();
    let (sub, cancel) = BenchSubscription::new(rx);
    h.drive(|t, w, cx| {
        (t.bench.events, t.bench.sub_for) = (Some(("bn_3c90".into(), sub)), Some("bn_3c90".into()));
        t.navigate(Route::Overview, w, cx);
    });
    assert!(
        h.read(|t| t.bench.events.is_none() && t.bench.sub_for.is_none()) && cancel.load(Ordering::Relaxed)
    );
}
