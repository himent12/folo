//! Benchmarks: Compare & External Predictions, Agent Calibration parity, Entry Images error-analysis
//! filters & scroll anchor, `/api/system` error/unsupported/recovery, and narrow viewport layout checks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::channel;

use folo_test_support::TestDir;
use folo_ui::{point, px};

use super::Route;
use super::test_helpers::{
    AppHarness, assert_sprites_unclipped, delegate_backend_core, mk_box, mock, quads_in, rect_of, sp, span,
    sprites_in,
};
use crate::api::mock::MockBackend;
use crate::api::*;
use crate::bench::*;
use crate::screens::bench::{EntryImageFilter, EntryImageOrder, entry_image_matches_filter};
use crate::store::Load;
use crate::theme::Mode;

const B_CMP: &str = "bn_3c90";
const B_EXT: &str = "bn_7a04";

fn det(score: f32) -> BenchDetection {
    BenchDetection { class: 0, score, x1: 8.0, y1: 8.0, x2: 32.0, y2: 32.0 }
}
fn mk_preds(imgs: &[BenchImage], score: f32) -> Vec<BenchPrediction> {
    imgs.iter()
        .map(|im| BenchPrediction {
            image: im.id.clone(),
            condition: None,
            severity: None,
            boxes: vec![det(score)],
        })
        .collect()
}
fn write_preds(path: &std::path::Path, recs: Vec<BenchPrediction>) {
    std::fs::write(path, serde_json::to_string(&BenchPredictions { predictions: recs }).unwrap()).unwrap();
}
fn check_ext_path(h: &mut AppHarness, path: &std::path::Path) {
    let p = path.to_string_lossy().to_string();
    h.drive_settle(move |t, _, cx| {
        t.set_text(&t.bench.external.as_ref().unwrap().file_path, &p, cx);
        t.check_typed_external_file(cx);
    });
}
fn check_band_unclipped(h: &mut AppHarness, min_y: f32, min_x_any: f32, max_x: f32, ctx: &str) {
    let body = sprites_in(h.scene(), |s| sp(s.bounds.origin.y) >= min_y);
    assert!(body.iter().any(|s| sp(s.bounds.origin.x) >= min_x_any));
    assert_sprites_unclipped(body, Some(max_x), ctx);
}

#[test]
fn compare_grades_only_objects_from_the_submitted_images() {
    let api = mock();
    let bench = api.benches().unwrap().into_iter().find(|b| b.id == B_CMP).unwrap();
    let full = api.bench_result(B_CMP, "be_3c01").unwrap();
    let part = api.bench_result(B_CMP, "be_3c05").unwrap();
    assert!(part.entry.images < bench.images);
    let rows = compare_class_rows(&bench, &[Some(&full), Some(&part), None]);
    assert_eq!(rows.len(), bench.classes.len());
    for row in rows {
        let (_, graded) = row.values[1].unwrap();
        let result = part.accuracy.per_class.iter().find(|c| c.class == row.class).unwrap();
        assert_eq!(row.values[0].unwrap().1, row.truths);
        assert_eq!(graded, result.truths);
        assert!(graded > 0 && graded < row.truths);
        assert!(row.values[2].is_none());
    }
}

#[test]
fn compare_selection_caveats_intervals_agent_calibration_and_sse_cleanup() {
    let api = mock();
    let benches = api.benches().unwrap();
    let bench = benches.iter().find(|b| b.id == B_CMP).unwrap();
    let entries = api.bench_entries(&bench.id).unwrap();

    let (defaults, pinned) =
        (default_compare_entries(&entries, None), default_compare_entries(&entries, Some("be_3c03")));
    assert!(defaults.len() == COMPARE_MAX && defaults[0] == "be_3c01");
    assert!(pinned.len() == COMPARE_MAX && pinned[0] == "be_3c03");
    let raw_ids = ["be_3c01", "be_3c06", "be_3c01", "missing", "be_3c02"].map(str::to_string);
    assert_eq!(reconcile_compare_entries(&raw_ids, &entries), ["be_3c01", "be_3c02"]);

    let find = |id: &str| entries.iter().find(|e| e.id == id).unwrap().clone();
    let (lead, partial_cls, agent) = (find("be_3c01"), find("be_3c04"), find("be_3c05"));
    let mut old = lead.clone();
    (old.id, old.name, old.fingerprint) = ("be_old".into(), "older-run".into(), "old-fp".into());
    let cavs = compare_caveats(&[lead.clone(), partial_cls, agent.clone(), old], bench);
    for needle in
        ["earlier version", "Fewer images", "Conditions left out", "No confidences", "does not know"]
    {
        assert!(cavs.iter().any(|c| c.contains(needle)), "missing caveat {needle:?}");
    }
    assert_eq!(
        best_in_row(&[Some(80.0), Some(95.0), Some(80.04)], &[false, true, false], 1, true),
        [true, false, true]
    );
    assert_eq!(
        best_in_row(&[Some(4.1), Some(2.3), None], &[false, false, false], 1, false),
        [false, true, false]
    );

    let (mut a, mut b_lo, mut b_ov) = (lead.clone(), lead.clone(), lead.clone());
    (a.map50_95, a.ci95) = (Some(0.80), Some([0.75, 0.85]));
    (b_lo.id, b_lo.name, b_lo.map50_95, b_lo.ci95) =
        ("be_b".into(), "weaker".into(), Some(0.60), Some([0.55, 0.65]));
    (b_ov.id, b_ov.name, b_ov.map50_95, b_ov.ci95) =
        ("be_ov".into(), "close".into(), Some(0.78), Some([0.72, 0.84]));
    let dom = intervals_domain(&[a.clone(), b_lo.clone()]).unwrap();
    assert!(dom.0 < 0.55 && dom.1 > 0.85);
    let mut unscored = a.clone();
    unscored.scored = false;
    assert!(intervals_verdict(&[unscored, b_lo.clone()], bench).contains("confidence scores"));
    assert!(intervals_verdict(&[a.clone(), b_lo], bench).contains("non-overlapping"));
    assert!(intervals_verdict(&[a, b_ov], bench).contains("overlapping"));
    assert_eq!(
        (Route::parse("bench-compare:bn_3c90"), Route::parse("bench-compare:")),
        (Some(Route::BenchCompare(B_CMP.into())), None)
    );

    let mut h = AppHarness::open();
    h.nav(Route::Bench(B_CMP.into()));
    h.assert_keys(&["bench-compare-open", "bench-external-open", "bench-score-key"]);
    h.drive_settle(|t, w, cx| {
        t.open_bench_compare(B_CMP, None, w, cx);
        assert_eq!(t.route, Route::BenchCompare(B_CMP.into()));
    });
    let second = h.read(|t| t.bench.compare[B_CMP][1].clone());
    assert_eq!(h.read(|t| t.bench.styles[B_CMP].slot(&second)), 1);
    h.drive_frame(|t, _, cx| {
        let cmp = t.bench.compare[B_CMP].clone();
        assert_eq!(cmp.len(), 4);
        t.compare_make_baseline(B_CMP, &cmp[1], cx);
        assert_eq!(t.bench.compare[B_CMP][0], cmp[1]);
        let last = t.bench.compare[B_CMP][3].clone();
        t.compare_remove_entry(B_CMP, &last, cx);
        assert_eq!(t.bench.compare[B_CMP].len(), 3);
        t.compare_add_entry(B_CMP, last, cx);
    });
    assert_eq!(h.read(|t| t.bench.styles[B_CMP].slot(&second)), 1);
    h.notify_frame(|t, _| {
        let cmp = t.bench.compare[B_CMP].clone();
        t.bench_entries_mut(B_CMP).retain(|e| e.id != cmp[3]);
        t.bench.results.insert(
            (B_CMP.into(), cmp[2].clone()),
            Load::Failed(ApiError::new("not_found", "Result missing")),
        );
    });
    let (e0, e2) = h.read(|t| {
        let c = &t.bench.compare[B_CMP];
        assert_eq!(c.len(), 3);
        (c[0].clone(), c[2].clone())
    });
    h.assert_keys(&["bench-cmp-add", &format!("bench-cmp-res-retry-{e2}")]);
    h.check(|t| t.bench.results.get(&(B_CMP.into(), e0)).and_then(|l| l.ready()).is_some());
    h.drive(|t, _, cx| {
        t.compare_add_entry(B_CMP, "be_3c05".into(), cx);
        assert_eq!(t.bench.compare[B_CMP].len(), 4);
    });

    // Agent calibration parity, narrow/wide compare viewports, immediate SSE cleanup.
    let spec = BenchContestantSpec::Agent {
        agent: LabelAgentId::Claude,
        model: Some("sonnet".into()),
        effort: Some(LabelEffort::Medium),
    };
    let req = StartBenchEntry {
        contestant: spec,
        name: Some("Claude Code calibrated".into()),
        max_images: Some(16),
        conditions: Some(false),
    };
    let started = api.start_bench_entry(B_CMP, &req).unwrap();
    assert!(started.scored && !agent.scored);
    assert!(
        compare_caveats(&[lead.clone(), agent.clone()], bench).iter().any(|c| c.contains("No confidences"))
    );
    let model_res = api.bench_result(B_CMP, "be_3c01").unwrap();
    let mut scored_agent = agent;
    (scored_agent.id, scored_agent.name, scored_agent.scored) =
        ("be_agent_cal".into(), "Claude Code (calibrated)".into(), true);
    let mut score = model_res.entry.score.clone().unwrap();
    (score.total, score.partial) = (61.5, true);
    score.axes.iter_mut().filter(|a| a.axis == BenchAxis::Robustness).for_each(|a| a.value = None);
    scored_agent.score = Some(score);
    assert!(
        !compare_caveats(&[lead, scored_agent.clone()], bench).iter().any(|c| c.contains("No confidences"))
    );

    for (w, ht) in [(780., 700.), (1120., 760.), (1440., 900.)] {
        let mut h = AppHarness::open_at(w, ht);
        let res = BenchResult { entry: scored_agent.clone(), robustness: None, ..model_res.clone() };
        h.nav(Route::Bench(B_CMP.into()));
        h.drive_frame(|t, w, cx| {
            t.bench_entries_mut(B_CMP).push(scored_agent.clone());
            t.bench.results.insert((B_CMP.into(), scored_agent.id.clone()), Load::Ready(res));
            t.navigate(Route::BenchEntry(B_CMP.into(), scored_agent.id.clone()), w, cx);
        });
        h.nav(Route::BenchEntry(B_CMP.into(), "be_3c05".into()));
        h.drive_settle(|t, w, cx| t.open_bench_compare(B_CMP, Some(&scored_agent.id), w, cx));
    }

    let mut h = AppHarness::open();
    h.nav(Route::BenchCompare(B_CMP.into()));
    let (_tx, rx) = channel::<BenchEvent>();
    let (sub, cancel) = BenchSubscription::new(rx);
    h.drive(|t, w, cx| {
        (t.bench.events, t.bench.sub_for) = (Some((B_CMP.into(), sub)), Some(B_CMP.into()));
        t.navigate(Route::Overview, w, cx);
    });
    h.check(|t| t.bench.events.is_none() && t.bench.sub_for.is_none());
    assert!(cancel.load(Ordering::Relaxed));
}

#[test]
fn external_predictions_parse_validate_upload_and_inline_form_guards() {
    let api = mock();
    let bench = api.benches().unwrap().into_iter().find(|b| b.id == B_EXT).unwrap();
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
    assert_eq!((checked.summary.images, checked.summary.boxes), (imgs.len(), imgs.len()));
    assert!(checked.summary.conditions.is_empty());
    assert_eq!(
        check_predictions(parse_predictions_text(&jsonl).unwrap(), &bench, Some(&img_ids), &cat, true)
            .unwrap()
            .summary
            .images,
        imgs.len()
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
        &*api,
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
    );
    assert_eq!(api.bench_entry(&bench.id, &done.id).unwrap().name, "yolo26n-ext");
    let cancel_err = upload_external_predictions(
        &*api,
        &bench.id,
        "should-not-exist".into(),
        true,
        &bench.plan,
        &checked.predictions,
        256,
        &AtomicBool::new(true),
    )
    .unwrap_err();
    assert_eq!(cancel_err.code, "cancelled");
    assert!(api.bench_entries(&bench.id).unwrap().iter().all(|e| e.name != "should-not-exist"));

    let dir = TestDir::new("folo-desktop-ext");
    let mut h = AppHarness::open();
    h.nav(Route::Bench(B_EXT.into()));
    let [p1, p2, p_bad, p_over, p_dup] = [
        "yolo26s-predictions.json",
        "second-predictions.json",
        "malformed.jsonl",
        "over-one-score.json",
        "dup-diff-score.json",
    ]
    .map(|f| dir.path().join(f));
    write_preds(&p1, mk_preds(&imgs, 0.77));
    write_preds(&p2, mk_preds(&imgs, 0.75));
    std::fs::write(&p_bad, "{ not valid jsonl").unwrap();
    write_preds(&p_over, mk_preds(&imgs, 2.0));
    let mut dup_recs = mk_preds(&imgs, 0.8);
    dup_recs.push(BenchPrediction {
        image: imgs[0].id.clone(),
        condition: None,
        severity: None,
        boxes: vec![det(0.3)],
    });
    write_preds(&p_dup, dup_recs);

    h.drive(|t, w, cx| {
        t.open_external_entry(B_EXT, w, cx);
        assert_eq!(t.shown_bench_form(), Some(BenchForm::External));
        t.check_typed_external_file(cx);
        assert!(t.bench.external.as_ref().unwrap().check.as_ref().is_some_and(Result::is_err));
    });
    check_ext_path(&mut h, &p1);
    h.drive(|t, _, cx| {
        let f = t.bench.external.as_ref().unwrap();
        assert!(f.check.as_ref().is_some_and(Result::is_ok) && t.text_of(&f.name, cx) == "yolo26s");
        t.set_text(&f.name, "my-custom-detector", cx);
    });
    check_ext_path(&mut h, &p2);
    assert_eq!(h.text_of(|t| t.bench.external.as_ref().unwrap().name.clone()), "my-custom-detector");

    let bad_s = p_bad.to_string_lossy().to_string();
    h.drive_settle(move |t, _, cx| {
        t.set_text(&t.bench.external.as_ref().unwrap().file_path, &bad_s, cx);
        t.submit_external_entry(cx);
    });
    h.check(|t| {
        t.bench.external.as_ref().unwrap().error.as_ref().is_some_and(|e| e.message.contains("Check file"))
    });
    h.check(|t| t.bench_entries_of(B_EXT).is_empty());

    for (path, err_needle) in [(&p_over, "between 0 and 1"), (&p_dup, "different boxes")] {
        h.drive(|t, _, cx| t.set_external_scored(false, cx));
        check_ext_path(&mut h, path);
        h.drive_settle(|t, _, cx| {
            let f = t.bench.external.as_ref().unwrap();
            assert!(!f.scored && f.check.as_ref().is_some_and(Result::is_ok));
            t.set_external_scored(true, cx);
        });
        h.drive_settle(|t, _, cx| {
            let err = t.bench.external.as_ref().unwrap().check.as_ref().unwrap().as_ref().unwrap_err();
            assert!(err.contains(err_needle), "{err}");
            t.submit_external_entry(cx);
        });
        h.check(|t| t.bench_entries_of(B_EXT).is_empty());
    }

    let cancel_probe = Arc::new(AtomicBool::new(false));
    h.drive(|t, _, cx| t.set_external_scored(false, cx));
    check_ext_path(&mut h, &p_dup);
    let (orig, probe) = (p_dup.to_string_lossy().to_string(), cancel_probe.clone());
    h.drive(move |t, w, cx| {
        t.set_text(&t.bench.external.as_ref().unwrap().file_path, "other.json", cx);
        t.set_external_scored(true, cx);
        t.set_text(&t.bench.external.as_ref().unwrap().file_path, &orig, cx);
        t.submit_external_entry(cx);
        let f = t.bench.external.as_mut().unwrap();
        assert!(f.error.as_ref().is_some_and(|e| e.message.contains("Check file")));
        f.cancel = Some(probe);
        t.navigate(Route::Bench(B_CMP.into()), w, cx);
    });
    assert!(cancel_probe.load(Ordering::Relaxed));

    h.nav(Route::Bench(B_EXT.into()));
    h.drive(|t, w, cx| t.open_external_entry(B_EXT, w, cx));
    check_ext_path(&mut h, &p1);
    h.drive_settle(|t, _, cx| t.submit_external_entry(cx));
    h.check(|t| t.bench.external.is_none());
    h.check(|t| {
        t.bench_entries_of(B_EXT)
            .iter()
            .any(|e| e.name == "yolo26s" && e.contestant == BenchContestant::External)
    });
}

#[test]
fn benchmark_entry_images_error_analysis_and_system_unreachable_recovery() {
    let mut h = AppHarness::open_keys(1680., 1050., Mode::Dark);
    let bid = "bn_5e12";
    let eid = h.open_done_bench_entry(bid);
    let key = (bid.to_string(), eid.clone());
    h.assert_keys(&[
        "entry-img-sort",
        "eimg-filter-all",
        "eimg-filter-fn",
        "eimg-filter-fp",
        "eimg-filter-err",
        "eimg-grid-gt",
        "eimg-grid-preds",
    ]);

    let (scroll_before, grid_h) = (h.scroll_page_to_bottom(), h.read(|t| t.bench.entry_grid_height.get()));
    assert!(scroll_before < -100.0 && grid_h > 100.0);
    h.activate_enter("eimg-filter-fp");
    h.check(|t| {
        t.bench.entry_image_filter == EntryImageFilter::FalsePositives
            && (f32::from(t.page_scroll.offset().y) - scroll_before).abs() < 2.0
    });
    h.notify(|t, _| t.page_scroll.set_offset(point(px(0.), px(0.))));
    h.activate_enter("eimg-filter-fn");
    h.check(|t| {
        t.bench.entry_image_filter == EntryImageFilter::MissedGt && t.bench.entry_grid_min_h.is_none()
    });

    h.notify_frame(|t, _| {
        t.bench.entry_image_filter = EntryImageFilter::All;
        let imgs = &t.bench.entry_images[&key].page.ready().unwrap().images;
        let non_fp = imgs
            .iter()
            .find(|im| !entry_image_matches_filter(im, EntryImageFilter::FalsePositives))
            .unwrap()
            .image
            .id
            .clone();
        t.bench.selected_entry_image = Some((bid.into(), eid.clone(), non_fp));
    });
    let preview_scroll = h.scroll_page_to_bottom();
    h.activate_enter("eimg-filter-fp");
    h.drive(|t, w, cx| {
        assert!(
            t.bench.entry_image_filter == EntryImageFilter::FalsePositives
                && t.bench.selected_entry_image.is_none()
        );
        assert!((f32::from(t.page_scroll.offset().y) - preview_scroll).abs() < 2.0);
        t.navigate(Route::Bench(bid.into()), w, cx);
        assert!(t.bench.entry_grid_min_h.is_none());
        t.navigate(Route::BenchEntry(bid.into(), eid.clone()), w, cx);
        assert!(t.bench.entry_grid_min_h.is_none());
    });

    let first_img = h.read(|t| t.bench.entry_images[&key].page.ready().unwrap().images[0].image.id.clone());
    for (filter, order, err_only, hide_gt, hide_pred) in [
        (EntryImageFilter::HasErrors, EntryImageOrder::LowestIou, true, false, false),
        (EntryImageFilter::MissedGt, EntryImageOrder::MostFn, true, true, false),
        (EntryImageFilter::FalsePositives, EntryImageOrder::MostFp, true, false, true),
    ] {
        h.notify_frame(|t, _| {
            t.bench.selected_entry_image = Some((bid.into(), eid.clone(), first_img.clone()));
            (t.bench.entry_image_filter, t.bench.entry_image_order) = (filter, order);
            (
                t.bench.entry_inspect_errors_only,
                t.bench.entry_inspect_hide_truth,
                t.bench.entry_inspect_hide_preds,
            ) = (err_only, hide_gt, hide_pred);
        });
    }
    h.drive(|t, w, cx| {
        (t.bench.entry_image_order, t.bench.image_sort) = (EntryImageOrder::InOrder, ImageSort::Order);
        t.clear_bench();
        assert_eq!(
            (t.bench.entry_image_order, t.bench.image_sort),
            (EntryImageOrder::InOrder, ImageSort::Order)
        );
        let clean = BenchEntryImage {
            image: BenchImage {
                id: "clean_only".into(),
                file: "clean.jpg".into(),
                width: 64,
                height: 64,
                boxes: vec![mk_box(0, 0., 0., 10., 10.)],
            },
            detections: vec![BenchDetection { class: 0, score: 0.9, x1: 0., y1: 0., x2: 10., y2: 10. }],
            missed: 0,
            wrong: 0,
        };
        t.bench.entry_image_filter = EntryImageFilter::MissedGt;
        t.bench.selected_entry_image = Some((bid.into(), eid.clone(), "clean_only".into()));
        let page = Load::Ready(BenchEntryImagePage { total: 1, conf: Some(0.25), images: vec![clean] });
        t.bench.entry_images.insert(
            key.clone(),
            EntryImages { sort: ImageSort::Worst, page, more: false, more_error: None, seq: 1 },
        );
        assert!(!t.dismiss_bench_form(w, cx) && t.bench.selected_entry_image.is_none());
    });

    // Playtest r7: Benchmarks `/api/system` unreachable / unauthorized / not_folo / unsupported / recovery.
    const SYS_OK: u8 = 0;
    const SYS_UNREACH: u8 = 1;
    const SYS_UNAUTH: u8 = 2;
    const SYS_NOT_FOLO: u8 = 3;
    const SYS_NO_BENCH: u8 = 4;
    struct ToggleSystemBackend {
        inner: MockBackend,
        mode: Arc<AtomicU8>,
    }
    impl Backend for ToggleSystemBackend {
        delegate_backend_core!();
        fn health(&self) -> ApiResult<Health> {
            match self.mode.load(Ordering::Relaxed) {
                SYS_UNREACH => Err(ApiError::new("server_unreachable", "Could not reach folo serve")),
                SYS_NOT_FOLO => Err(ApiError::new("not_folo", "That address isn't folo serve")),
                _ => self.inner.health(),
            }
        }
        fn system(&self) -> ApiResult<SystemResponse> {
            match self.mode.load(Ordering::Relaxed) {
                SYS_UNREACH => Err(ApiError::new("server_unreachable", "Could not reach folo serve")),
                SYS_UNAUTH => Err(ApiError::new("unauthorized", "Server requires an API token")),
                SYS_NOT_FOLO => Err(ApiError::new("bad_response", "Unexpected response")),
                SYS_NO_BENCH => {
                    let mut r = self.inner.system()?;
                    r.features.retain(|f| f != FEATURE_VISION_BENCH);
                    Ok(r)
                }
                _ => self.inner.system(),
            }
        }
        fn export_model(&self, id: &str, fmt: &str) -> ApiResult<ExportResult> {
            self.inner.export_model(id, fmt)
        }
        fn benches(&self) -> ApiResult<Vec<Bench>> {
            self.inner.benches()
        }
        fn bench_catalog(&self) -> ApiResult<BenchCatalog> {
            self.inner.bench_catalog()
        }
        fn bench_entries(&self, b: &str) -> ApiResult<Vec<BenchEntry>> {
            self.inner.bench_entries(b)
        }
        fn bench_loops(&self, b: &str) -> ApiResult<Vec<BenchLoop>> {
            self.inner.bench_loops(b)
        }
    }

    let mode = Arc::new(AtomicU8::new(SYS_UNREACH));
    let api: Arc<dyn Backend> =
        Arc::new(ToggleSystemBackend { inner: MockBackend::new(4200, true), mode: mode.clone() });
    let mut h = AppHarness::open_scaled(api, 960., 640., 1.0);
    let retry_benches = |h: &mut AppHarness, m: u8| {
        mode.store(m, Ordering::Relaxed);
        h.drive_settle(|t, w, cx| {
            t.navigate(Route::Benches, w, cx);
            t.retry_all(cx);
        });
    };
    let routes = [
        (Route::Benches, "benches-retry", "benches-retry-settings"),
        (Route::Bench(B_CMP.into()), "bench-retry", "bench-retry-settings"),
        (
            Route::BenchEntry(B_CMP.into(), "be_3c01".into()),
            "bench-entry-retry",
            "bench-entry-retry-settings",
        ),
    ];
    for (route, rk, sk) in &routes {
        h.nav(route.clone());
        h.check(|t| t.bench_blocked_error().is_some() && !t.bench_discovering());
        assert!(h.is_mounted(rk) && h.is_mounted(sk));
    }
    for (m, code) in [(SYS_UNAUTH, "unauthorized"), (SYS_NOT_FOLO, "bad_response")] {
        retry_benches(&mut h, m);
        h.check_eq(|t| t.bench_blocked_error().map(|e| e.code.clone()), Some(code.into()));
        assert!(h.is_mounted("benches-retry"));
    }
    mode.store(SYS_NO_BENCH, Ordering::Relaxed);
    h.drive_settle(|t, _, cx| t.retry_all(cx));
    for (route, _, _) in &routes {
        h.nav(route.clone());
        h.check(|t| t.bench_unsupported() && t.bench_blocked_error().is_none());
        assert!(h.is_mounted("bench-settings"));
    }
    retry_benches(&mut h, SYS_UNREACH);
    mode.store(SYS_OK, Ordering::Relaxed);
    h.drive_settle(|t, _, cx| t.refresh_system(cx));
    h.check(|t| {
        t.bench_on()
            && t.bench_blocked_error().is_none()
            && t.bench.list.ready().is_some_and(|l| !l.is_empty())
    });
    mode.store(SYS_UNREACH, Ordering::Relaxed);
    h.drive_settle(|t, _, cx| t.refresh_system(cx));
    h.check(|t| t.bench.list.ready().is_some() && t.bench_blocked_error().is_none());
    assert!(!h.is_mounted("benches-retry"));
    h.drive_settle(|t, w, cx| {
        t.hold_loading = true;
        t.retry_all(cx);
        t.navigate(Route::Bench(B_CMP.into()), w, cx);
    });
    h.check(|t| t.bench_discovering() && t.bench_blocked_error().is_none());
    assert!(!h.is_mounted("bench-retry"));
}

#[test]
fn bench_narrow_viewports_leaderboard_plan_show_more_kpi_and_compare_headers() {
    let mut h = AppHarness::open_at(780.0, 580.0);
    h.nav(Route::Bench(B_CMP.into()));
    assert!(h.is_mounted("bench-sort-localization"));
    let done_id = h.read(|t| {
        t.bench_entries_of(B_CMP).iter().find(|e| e.status == BenchEntryStatus::Done).unwrap().id.clone()
    });
    assert!(
        h.is_mounted(&format!("bench-entry-{done_id}-pin"))
            && h.is_mounted(&format!("bench-entry-{done_id}-del"))
    );
    check_band_unclipped(&mut h, 200., 650., 780., "leaderboard 780×580");

    h.notify_settle(|t, _| t.bench.confirm_delete = Some((B_CMP.into(), Some(done_id.clone()))));
    assert!(
        h.is_mounted(&format!("bench-entry-{done_id}-keep"))
            && h.is_mounted(&format!("bench-entry-{done_id}-del-ok"))
    );
    let sc = h.scene();
    let confirm_quads = quads_in(sc, |q| {
        let (x, y, _, b) = rect_of(q.bounds);
        b - y == 28. && (300. ..=450.).contains(&y) && x >= 560.
    });
    assert!(confirm_quads.len() >= 2);
    let (row_top, _) = span(confirm_quads.iter().map(|q| sp(q.bounds.origin.y)));
    let (_, row_bottom) = span(confirm_quads.iter().map(|q| sp(q.bounds.bottom())));
    let (left_confirm, _) = span(confirm_quads.iter().map(|q| sp(q.bounds.origin.x)));
    let (_, loc_right) = span(
        sprites_in(sc, |s| {
            let (x, y, _, b) = rect_of(s.bounds);
            y >= row_top && b <= row_bottom && x < 620.
        })
        .iter()
        .map(|s| sp(s.bounds.right())),
    );
    assert!(
        loc_right.is_finite()
            && left_confirm > loc_right
            && confirm_quads.iter().all(|q| sp(q.bounds.right()) <= 780.5)
    );

    h.notify_settle(|t, _| (t.bench.confirm_delete, t.bench.tab) = (None, BenchTab::Plan));
    check_band_unclipped(&mut h, 200., 680., 780., "plan 780×580");

    h.nav(Route::BenchEntry(B_CMP.into(), done_id.clone()));
    h.notify_settle(|t, _| {
        if let Some(page) =
            t.bench.entry_images.get_mut(&(B_CMP.into(), done_id.clone())).and_then(|e| e.page.ready_mut())
        {
            page.total = page.images.len() as u64 + 12;
        }
    });
    let offset = h.scroll_page_to_bottom();
    assert!(offset < 0.0, "expected scrollable benchmark entry page, got offset {offset}");
    h.settle();
    assert!(h.is_mounted("entry-img-more"));
    let btn = quads_in(h.scene(), |q| {
        let (x, y, r, b) = rect_of(q.bounds);
        b - y == 28. && r - x >= 80. && y >= 480. && x >= 580.
    })[0]
        .bounds;
    let (bx, by, br, bb) = rect_of(btn);
    assert!(br <= 780. && bb <= 580.);
    let btn_sprites = sprites_in(h.scene(), |s| {
        let (x, y, _, b) = rect_of(s.bounds);
        x >= bx && y >= by && b <= bb
    });
    assert!(!btn_sprites.is_empty());
    assert_sprites_unclipped(btn_sprites, None, "Show more button");
    h.tap((bx + br) * 0.5, (by + bb) * 0.5);
    h.check(|t| {
        let e = &t.bench.entry_images[&(B_CMP.into(), done_id.clone())];
        e.more || e.page.ready().is_some_and(|p| p.images.len() > 24)
    });

    for (width, height, two_rows) in
        [(780.0_f32, 700.0_f32, true), (1120.0, 760.0, true), (1440.0, 900.0, false)]
    {
        let mut h = AppHarness::open_at(width, height);
        h.nav(Route::BenchEntry(B_CMP.into(), "be_3c05".into()));
        let body = sprites_in(h.scene(), |s| (140. ..=420.).contains(&sp(s.bounds.origin.y)));
        assert!(!body.is_empty());
        assert_sprites_unclipped(body, Some(width), &format!("bench entry {width}×{height}"));
        let kpi_h = quads_in(h.scene(), |q| {
            let (x, y, r, b) = rect_of(q.bounds);
            r - x >= 500. && (120. ..=220.).contains(&y) && b - y >= 80.
        })
        .into_iter()
        .min_by(|a, b| sp(a.bounds.origin.y).total_cmp(&sp(b.bounds.origin.y)))
        .map(|q| sp(q.bounds.size.height))
        .expect("KPI strip panel quad");
        assert!(if two_rows { kpi_h >= 180. } else { kpi_h <= 140. });
    }

    for (width, height) in [(780.0_f32, 700.0_f32), (1440.0, 900.0)] {
        let mut h = AppHarness::open_at(width, height);
        h.nav(Route::BenchCompare(B_CMP.into()));
        assert_eq!(h.is_mounted("bench-cmp-head-be_3c03"), width <= 800.);
        let scene = h.scene();
        let mut swatches = quads_in(scene, |q| {
            (sp(q.bounds.size.width) - 12.).abs() <= 1.
                && (sp(q.bounds.size.height) - 4.).abs() <= 1.
                && (260. ..=480.).contains(&sp(q.bounds.origin.y))
        });
        swatches.sort_by(|a, b| sp(a.bounds.origin.y).total_cmp(&sp(b.bounds.origin.y)));
        let mut head: Vec<_> = swatches.into_iter().take(4).collect();
        assert_eq!(head.len(), 4);
        head.sort_by(|a, b| sp(a.bounds.origin.x).total_cmp(&sp(b.bounds.origin.x)));
        let y0 = sp(head[0].bounds.origin.y);
        assert!(head.iter().all(|sw| (sp(sw.bounds.origin.y) - y0).abs() <= 1.5));
        // Measure the text beside each swatch. A window-wide strip also
        // catches sidebar icons and the tops of the baseline buttons below.
        let mut names = Vec::new();
        for (i, swatch) in head.iter().enumerate() {
            let left = sp(swatch.bounds.right());
            let right = head.get(i + 1).map_or(width, |s| sp(s.bounds.origin.x));
            let glyphs = sprites_in(scene, |s| {
                let (x, y, _, bottom) = rect_of(s.bounds);
                (left..right).contains(&x) && (y0 - 7. ..=y0 + 11.).contains(&((y + bottom) / 2.))
            });
            assert!(!glyphs.is_empty(), "missing entry name in column {i} at {width}×{height}");
            names.extend(glyphs);
        }
        let (min_y, _) = span(names.iter().map(|s| sp(s.bounds.origin.y)));
        let (_, max_b) = span(names.iter().map(|s| sp(s.bounds.bottom())));
        assert!(max_b - min_y <= 18., "compare names at {width}×{height} span {min_y} to {max_b}");
        assert_sprites_unclipped(names, Some(width), &format!("compare headers {width}×{height}"));
    }

    // Deleting a benchmark clears pinned entry, expanded errors, plan preview, and selected image.
    let mut h = AppHarness::open();
    h.nav(Route::Benches);
    let bid = h.read(|t| t.bench.list.ready().unwrap()[0].id.clone());
    h.drive(|t, _, cx| {
        t.bench.pinned_entry = Some((bid.clone(), "e1".into()));
        t.bench.expanded_errors.insert((bid.clone(), "e1".into()));
        t.bench.plan_preview_sev.insert((bid.clone(), "low_light".into()), 3);
        t.bench.selected_entry_image = Some((bid.clone(), "e1".into(), "img1".into()));
        t.bench.confirm_delete = Some((bid, None));
        t.confirm_bench_delete(cx);
    });
    h.check(|t| {
        t.bench.pinned_entry.is_none()
            && t.bench.expanded_errors.is_empty()
            && t.bench.plan_preview_sev.is_empty()
            && t.bench.selected_entry_image.is_none()
    });
}
