//! Benchmarks: Compare & External Predictions, Agent Calibration parity, Entry Images error-analysis
//! filters & scroll anchor, `/api/system` error/unsupported/recovery, and narrow viewport layout checks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::channel;

use folo_test_support::TestDir;
use folo_ui::{point, px};

use super::test_helpers::{
    AppHarness, api_err, assert_sprites_unclipped, delegate_backend_core, err_load, mk_box, mock, quad_rects,
    sp, span, sprite_in_rect, sprites_in,
};
use super::{FoloApp, Route};
use crate::api::mock::MockBackend;
use crate::api::*;
use crate::bench::*;
use crate::screens::bench::{EntryImageFilter, EntryImageOrder, entry_image_matches_filter};
use crate::store::Load;
use crate::theme::Mode;

const B_CMP: &str = "bn_3c90";
const B_EXT: &str = "bn_7a04";

#[test]
fn compare_grading_selection_caveats_intervals_agent_calibration_and_sse_cleanup() {
    let api = mock();
    let benches = api.benches().unwrap();
    let bench = benches.iter().find(|b| b.id == B_CMP).unwrap();
    let entries = api.bench_entries(&bench.id).unwrap();

    let (full, part) =
        (api.bench_result(B_CMP, "be_3c01").unwrap(), api.bench_result(B_CMP, "be_3c05").unwrap());
    assert!(part.entry.images < bench.images);
    let rows = compare_class_rows(bench, &[Some(&full), Some(&part), None]);
    assert_eq!(rows.len(), bench.classes.len());
    for row in rows {
        let (_, graded) = row.values[1].unwrap();
        let res = part.accuracy.per_class.iter().find(|c| c.class == row.class).unwrap();
        assert!(row.values[0].unwrap().1 == row.truths && graded == res.truths);
        assert!(graded > 0 && graded < row.truths && row.values[2].is_none());
    }

    let (defs, pinned) =
        (default_compare_entries(&entries, None), default_compare_entries(&entries, Some("be_3c03")));
    assert!(defs.len() == COMPARE_MAX && defs[0] == "be_3c01");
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
    // The stale 95 is excluded, and the two current scores both print as 80.0.
    assert_eq!(best_in_row(&[Some(80.), Some(95.), Some(80.04)], &[false, true, false], 1, true, None), None);
    assert_eq!(best_in_row(&[Some(0.); 3], &[false; 3], 2, true, None), None);
    assert_eq!(best_in_row(&[Some(4.1), Some(2.3), None], &[false; 3], 1, false, None), Some(1));
    assert_eq!(best_in_row(&[Some(0.5), None], &[false; 2], 2, true, None), None);

    let (mut a, mut b_lo, mut b_ov) = (lead.clone(), lead.clone(), lead.clone());
    (a.map50_95, a.ci95) = (Some(0.80), Some([0.75, 0.85]));
    (b_lo.id, b_lo.name, b_lo.map50_95, b_lo.ci95) =
        ("be_b".into(), "weaker".into(), Some(0.60), Some([0.55, 0.65]));
    (b_ov.id, b_ov.name, b_ov.map50_95, b_ov.ci95) =
        ("be_ov".into(), "close".into(), Some(0.78), Some([0.72, 0.84]));
    let mut peers = [b_lo.clone(), a.clone(), b_ov.clone()];
    let ap = peers.each_ref().map(|e| e.map50_95);
    assert_eq!(best_in_row(&ap, &[false; 3], 3, true, Some(&peers)), None);
    assert_eq!(best_in_row(&ap, &[false, false, true], 3, true, Some(&peers)), Some(1));
    peers[0].ci95 = Some([0.5000, 0.7002]);
    peers[1].ci95 = Some([0.7004, 0.8500]);
    assert_eq!(best_in_row(&ap, &[false, false, true], 3, true, Some(&peers)), None);
    assert!(intervals_verdict(&peers[..2], bench).contains("meet at the displayed precision"));
    peers[1].ci95 = Some([0.7006, 0.8500]);
    assert_eq!(best_in_row(&ap, &[false, false, true], 3, true, Some(&peers)), Some(1));
    peers[2].ci95 = None;
    assert_eq!(best_in_row(&ap, &[false; 3], 3, true, Some(&peers)), None);
    peers[1].ci95 = None;
    assert_eq!(best_in_row(&ap, &[false, false, true], 3, true, Some(&peers)), None);
    let dom = intervals_domain(&[a.clone(), b_lo.clone()]).unwrap();
    assert!(dom.0 < 0.55 && dom.1 > 0.85);
    let mut unscored = a.clone();
    unscored.scored = false;
    assert!(intervals_verdict(&[unscored, b_lo.clone()], bench).contains("confidence scores"));
    assert!(intervals_verdict(&[a.clone(), b_lo], bench).contains("non-overlapping"));
    assert!(intervals_verdict(&[a, b_ov], bench).contains("overlapping"));
    assert_eq!(Route::parse("bench-compare:bn_3c90"), Some(Route::BenchCompare(B_CMP.into())));
    assert_eq!(Route::parse("bench-compare:"), None);

    let mut h = AppHarness::on(Route::Bench(B_CMP.into()));
    h.assert_keys(&["bench-compare-open", "bench-external-open", "bench-score-key"]);
    h.drive_settle(|t, w, cx| {
        t.open_bench_compare(B_CMP, None, w, cx);
        assert_eq!(t.route, Route::BenchCompare(B_CMP.into()));
    });
    let second = h.read(|t| t.bench.compare[B_CMP][1].clone());
    h.check_eq(|t| t.bench.styles[B_CMP].slot(&second), 1);
    h.act_frame(|t, cx| {
        let cmp = t.bench.compare[B_CMP].clone();
        assert_eq!(cmp.len(), 4);
        t.compare_make_baseline(B_CMP, &cmp[1], cx);
        assert_eq!(t.bench.compare[B_CMP][0], cmp[1]);
        let last = t.bench.compare[B_CMP][3].clone();
        t.compare_remove_entry(B_CMP, &last, cx);
        assert_eq!(t.bench.compare[B_CMP].len(), 3);
        t.compare_add_entry(B_CMP, last, cx);
    });
    h.check_eq(|t| t.bench.styles[B_CMP].slot(&second), 1);
    h.mutate_frame(|t| {
        let cmp = t.bench.compare[B_CMP].clone();
        t.bench_entries_mut(B_CMP).retain(|e| e.id != cmp[3]);
        t.bench.results.insert((B_CMP.into(), cmp[2].clone()), err_load("not_found", "Result missing"));
    });
    let (e0, e2) = h.read(|t| {
        let c = &t.bench.compare[B_CMP];
        assert_eq!(c.len(), 3);
        (c[0].clone(), c[2].clone())
    });
    h.assert_keys(&["bench-cmp-add", &format!("bench-cmp-res-retry-{e2}")]);
    h.act(|t, cx| {
        assert!(t.bench.results.get(&(B_CMP.into(), e0)).and_then(|l| l.ready()).is_some());
        t.compare_add_entry(B_CMP, "be_3c05".into(), cx);
        assert_eq!(t.bench.compare[B_CMP].len(), 4);
    });

    let req = StartBenchEntry {
        contestant: BenchContestantSpec::Agent {
            agent: LabelAgentId::Claude,
            model: Some("sonnet".into()),
            effort: Some(LabelEffort::Medium),
        },
        name: Some("Claude Code calibrated".into()),
        max_images: Some(16),
        conditions: Some(false),
    };
    assert!(api.start_bench_entry(B_CMP, &req).unwrap().scored && !agent.scored);
    assert!(
        compare_caveats(&[lead.clone(), agent.clone()], bench).iter().any(|c| c.contains("No confidences"))
    );
    let mut scored_agent = agent;
    (scored_agent.id, scored_agent.name, scored_agent.scored) =
        ("be_agent_cal".into(), "Claude Code (calibrated)".into(), true);
    let mut score = full.entry.score.clone().unwrap();
    (score.total, score.partial) = (61.5, true);
    score.axes.iter_mut().filter(|a| a.axis == BenchAxis::Robustness).for_each(|a| a.value = None);
    scored_agent.score = Some(score);
    assert!(
        !compare_caveats(&[lead, scored_agent.clone()], bench).iter().any(|c| c.contains("No confidences"))
    );

    for (w, ht) in [(780., 700.), (1120., 760.), (1440., 900.)] {
        let mut h = AppHarness::at_on(w, ht, Route::Bench(B_CMP.into()));
        let res = BenchResult { entry: scored_agent.clone(), robustness: None, ..full.clone() };
        h.drive_frame(|t, w, cx| {
            t.bench_entries_mut(B_CMP).push(scored_agent.clone());
            t.bench.results.insert((B_CMP.into(), scored_agent.id.clone()), Load::Ready(res));
            t.navigate(Route::BenchEntry(B_CMP.into(), scored_agent.id.clone()), w, cx);
        });
        h.nav(Route::BenchEntry(B_CMP.into(), "be_3c05".into()));
        h.drive_settle(|t, w, cx| t.open_bench_compare(B_CMP, Some(&scored_agent.id), w, cx));
    }

    let mut h = AppHarness::on(Route::BenchCompare(B_CMP.into()));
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
    let mk_rec = |image: String, score| BenchPrediction {
        image,
        condition: None,
        severity: None,
        boxes: vec![BenchDetection { class: 0, score, x1: 8., y1: 8., x2: 32., y2: 32. }],
    };
    let mk_preds = |imgs: &[BenchImage], s| imgs.iter().map(|i| mk_rec(i.id.clone(), s)).collect::<Vec<_>>();
    let write_p = |p: &std::path::Path, recs| {
        std::fs::write(p, serde_json::to_string(&BenchPredictions { predictions: recs }).unwrap()).unwrap();
    };
    fn ext(t: &FoloApp) -> &ExternalEntryForm {
        t.bench.external.as_ref().unwrap()
    }
    let check_path = |h: &mut AppHarness, p: &std::path::Path| {
        let s = p.to_string_lossy().to_string();
        h.act_settle(move |t, cx| {
            t.set_text(&ext(t).file_path, &s, cx);
            t.check_typed_external_file(cx);
        });
    };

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
    let j_chk =
        check_predictions(parse_predictions_text(&jsonl).unwrap(), &bench, Some(&img_ids), &cat, true)
            .unwrap();
    assert_eq!(j_chk.summary.images, imgs.len());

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
    let upload = |name: &str, cancel: bool| {
        upload_external_predictions(
            &*api,
            &bench.id,
            name.into(),
            true,
            &bench.plan,
            &checked.predictions,
            256,
            &AtomicBool::new(cancel),
        )
    };
    let done = upload("yolo26n-ext", false).unwrap();
    assert!(
        done.status == BenchEntryStatus::Done
            && done.contestant == BenchContestant::External
            && done.score.is_some()
    );
    assert_eq!(api.bench_entry(&bench.id, &done.id).unwrap().name, "yolo26n-ext");
    assert_eq!(upload("should-not-exist", true).unwrap_err().code, "cancelled");
    assert!(api.bench_entries(&bench.id).unwrap().iter().all(|e| e.name != "should-not-exist"));

    let dir = TestDir::new("folo-desktop-ext");
    let mut h = AppHarness::on(Route::Bench(B_EXT.into()));
    let [p1, p2, p_bad, p_over, p_dup] = [
        "yolo26s-predictions.json",
        "second-predictions.json",
        "malformed.jsonl",
        "over-one-score.json",
        "dup-diff-score.json",
    ]
    .map(|f| dir.path().join(f));
    write_p(&p1, mk_preds(&imgs, 0.77));
    write_p(&p2, mk_preds(&imgs, 0.75));
    std::fs::write(&p_bad, "{ not valid jsonl").unwrap();
    write_p(&p_over, mk_preds(&imgs, 2.0));
    let mut dup_recs = mk_preds(&imgs, 0.8);
    dup_recs.push(mk_rec(imgs[0].id.clone(), 0.3));
    write_p(&p_dup, dup_recs);

    h.drive(|t, w, cx| {
        t.open_external_entry(B_EXT, w, cx);
        assert_eq!(t.shown_bench_form(), Some(BenchForm::External));
        t.check_typed_external_file(cx);
        assert!(ext(t).check.as_ref().is_some_and(Result::is_err));
    });
    check_path(&mut h, &p1);
    h.act(|t, cx| {
        assert!(ext(t).check.as_ref().is_some_and(Result::is_ok) && t.text_of(&ext(t).name, cx) == "yolo26s");
        t.set_text(&ext(t).name, "my-custom-detector", cx);
    });
    check_path(&mut h, &p2);
    assert_eq!(h.text_of(|t| ext(t).name.clone()), "my-custom-detector");

    let bad_s = p_bad.to_string_lossy().to_string();
    h.act_settle(move |t, cx| {
        t.set_text(&ext(t).file_path, &bad_s, cx);
        t.submit_external_entry(cx);
    });
    h.check(|t| ext(t).error.as_ref().is_some_and(|e| e.message.contains("Check file")));
    h.check(|t| t.bench_entries_of(B_EXT).is_empty());

    for (path, err_needle) in [(&p_over, "between 0 and 1"), (&p_dup, "different boxes")] {
        h.act(|t, cx| t.set_external_scored(false, cx));
        check_path(&mut h, path);
        h.act_settle(|t, cx| {
            assert!(!ext(t).scored && ext(t).check.as_ref().is_some_and(Result::is_ok));
            t.set_external_scored(true, cx);
        });
        h.act_settle(|t, cx| {
            let err = ext(t).check.as_ref().unwrap().as_ref().unwrap_err();
            assert!(err.contains(err_needle), "{err}");
            t.submit_external_entry(cx);
        });
        h.check(|t| t.bench_entries_of(B_EXT).is_empty());
    }

    let cancel_probe = Arc::new(AtomicBool::new(false));
    h.act(|t, cx| t.set_external_scored(false, cx));
    check_path(&mut h, &p_dup);
    let (orig, probe) = (p_dup.to_string_lossy().to_string(), cancel_probe.clone());
    h.drive(move |t, w, cx| {
        t.set_text(&ext(t).file_path, "other.json", cx);
        t.set_external_scored(true, cx);
        t.set_text(&ext(t).file_path, &orig, cx);
        t.submit_external_entry(cx);
        let f = t.bench.external.as_mut().unwrap();
        assert!(f.error.as_ref().is_some_and(|e| e.message.contains("Check file")));
        f.cancel = Some(probe);
        t.navigate(Route::Bench(B_CMP.into()), w, cx);
    });
    assert!(cancel_probe.load(Ordering::Relaxed));

    h.nav(Route::Bench(B_EXT.into()));
    h.drive(|t, w, cx| t.open_external_entry(B_EXT, w, cx));
    check_path(&mut h, &p1);
    h.act_settle(|t, cx| t.submit_external_entry(cx));
    h.check(|t| t.bench.external.is_none());
    h.check(|t| {
        t.bench_entries_of(B_EXT)
            .iter()
            .any(|e| e.name == "yolo26s" && e.contestant == BenchContestant::External)
    });
}

#[test]
fn benchmark_entry_images_error_analysis_and_system_unreachable_recovery() {
    fn eimgs<'a>(t: &'a FoloApp, k: &(String, String)) -> &'a [BenchEntryImage] {
        &t.bench.entry_images[k].page.ready().unwrap().images
    }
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
    h.check(|t| t.bench.entry_image_filter == EntryImageFilter::FalsePositives);
    h.check(|t| (f32::from(t.page_scroll.offset().y) - scroll_before).abs() < 2.0);
    h.mutate(|t| t.page_scroll.set_offset(point(px(0.), px(0.))));
    h.activate_enter("eimg-filter-fn");
    h.check(|t| {
        t.bench.entry_image_filter == EntryImageFilter::MissedGt && t.bench.entry_grid_min_h.is_none()
    });

    h.mutate_frame(|t| {
        t.bench.entry_image_filter = EntryImageFilter::All;
        let non_fp = eimgs(t, &key)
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

    let first_img = h.read(|t| eimgs(t, &key)[0].image.id.clone());
    for (filter, order, err_only, hide_gt, hide_pred) in [
        (EntryImageFilter::HasErrors, EntryImageOrder::LowestIou, true, false, false),
        (EntryImageFilter::MissedGt, EntryImageOrder::MostFn, true, true, false),
        (EntryImageFilter::FalsePositives, EntryImageOrder::MostFp, true, false, true),
    ] {
        h.mutate_frame(|t| {
            let b = &mut t.bench;
            b.selected_entry_image = Some((bid.into(), eid.clone(), first_img.clone()));
            (b.entry_image_filter, b.entry_image_order) = (filter, order);
            (b.entry_inspect_errors_only, b.entry_inspect_hide_truth, b.entry_inspect_hide_preds) =
                (err_only, hide_gt, hide_pred);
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
        delegate_backend_core! {
            fn export_model(&self, id: &str, fmt: &str) -> ApiResult<ExportResult>;
            fn benches(&self) -> ApiResult<Vec<Bench>>;
            fn bench_catalog(&self) -> ApiResult<BenchCatalog>;
            fn bench_entries(&self, b: &str) -> ApiResult<Vec<BenchEntry>>;
            fn bench_loops(&self, b: &str) -> ApiResult<Vec<BenchLoop>>;
        }

        fn health(&self) -> ApiResult<Health> {
            match self.mode.load(Ordering::Relaxed) {
                SYS_UNREACH => Err(api_err("server_unreachable", "Could not reach folo serve")),
                SYS_NOT_FOLO => Err(api_err("not_folo", "That address isn't folo serve")),
                _ => self.inner.health(),
            }
        }
        fn system(&self) -> ApiResult<SystemResponse> {
            match self.mode.load(Ordering::Relaxed) {
                SYS_UNREACH => Err(api_err("server_unreachable", "Could not reach folo serve")),
                SYS_UNAUTH => Err(api_err("unauthorized", "Server requires an API token")),
                SYS_NOT_FOLO => Err(api_err("bad_response", "Unexpected response")),
                SYS_NO_BENCH => self.inner.system().map(|mut r| {
                    r.features.retain(|f| f != FEATURE_VISION_BENCH);
                    r
                }),
                _ => self.inner.system(),
            }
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
        h.assert_mounted(&[rk, sk]);
    }
    for (m, code) in [(SYS_UNAUTH, "unauthorized"), (SYS_NOT_FOLO, "bad_response")] {
        retry_benches(&mut h, m);
        h.check_eq(|t| t.bench_blocked_error().map(|e| e.code.clone()), Some(code.into()));
        h.assert_mounted(&["benches-retry"]);
    }
    mode.store(SYS_NO_BENCH, Ordering::Relaxed);
    h.retry_all();
    for (route, _, _) in &routes {
        h.nav(route.clone());
        h.check(|t| t.bench_unsupported() && t.bench_blocked_error().is_none());
        h.assert_mounted(&["bench-settings"]);
    }
    retry_benches(&mut h, SYS_UNREACH);
    mode.store(SYS_OK, Ordering::Relaxed);
    h.act_settle(|t, cx| t.refresh_system(cx));
    h.check(|t| t.bench_on() && t.bench_blocked_error().is_none());
    h.check(|t| t.bench.list.ready().is_some_and(|l| !l.is_empty()));
    mode.store(SYS_UNREACH, Ordering::Relaxed);
    h.act_settle(|t, cx| t.refresh_system(cx));
    h.check(|t| t.bench.list.ready().is_some() && t.bench_blocked_error().is_none());
    h.assert_unmounted(&["benches-retry"]);
    h.drive_settle(|t, w, cx| {
        t.hold_loading = true;
        t.retry_all(cx);
        t.navigate(Route::Bench(B_CMP.into()), w, cx);
    });
    h.check(|t| t.bench_discovering() && t.bench_blocked_error().is_none());
    h.assert_unmounted(&["bench-retry"]);
}

#[test]
fn bench_narrow_viewports_leaderboard_plan_show_more_kpi_and_compare_headers() {
    let check_band = |h: &mut AppHarness, min_y, min_x_any, max_x, ctx: &str| {
        let body = sprites_in(h.scene(), |s| sp(s.bounds.origin.y) >= min_y);
        assert!(body.iter().any(|s| sp(s.bounds.origin.x) >= min_x_any));
        assert_sprites_unclipped(body, Some(max_x), ctx);
    };
    let mut h = AppHarness::at_on(780.0, 580.0, Route::Bench(B_CMP.into()));
    let done_id = h.read(|t| t.bench_done_entry(B_CMP));
    h.assert_mounted(&[
        "bench-sort-localization",
        &format!("bench-entry-{done_id}-pin"),
        &format!("bench-entry-{done_id}-del"),
    ]);
    check_band(&mut h, 200., 650., 780., "leaderboard 780×580");

    h.mutate_settle(|t| t.bench.confirm_delete = Some((B_CMP.into(), Some(done_id.clone()))));
    h.assert_mounted(&[&format!("bench-entry-{done_id}-keep"), &format!("bench-entry-{done_id}-del-ok")]);
    let sc = h.scene();
    let cr = quad_rects(sc, |_, (x, y, _, b)| b - y == 28. && (300. ..=450.).contains(&y) && x >= 560.);
    assert!(cr.len() >= 2);
    let (row_top, _) = span(cr.iter().map(|r| r.1));
    let (_, row_bot) = span(cr.iter().map(|r| r.3));
    let (left_c, _) = span(cr.iter().map(|r| r.0));
    let (_, loc_r) = span(
        sprite_in_rect(sc, |_, (x, y, _, b)| y >= row_top && b <= row_bot && x < 620.)
            .iter()
            .map(|s| sp(s.bounds.right())),
    );
    assert!(loc_r.is_finite() && left_c > loc_r && cr.iter().all(|r| r.2 <= 780.5));

    h.mutate_settle(|t| (t.bench.confirm_delete, t.bench.tab) = (None, BenchTab::Plan));
    check_band(&mut h, 200., 680., 780., "plan 780×580");

    h.nav(Route::BenchEntry(B_CMP.into(), done_id.clone()));
    h.mutate_settle(|t| {
        if let Some(p) =
            t.bench.entry_images.get_mut(&(B_CMP.into(), done_id.clone())).and_then(|e| e.page.ready_mut())
        {
            p.total = p.images.len() as u64 + 12;
        }
    });
    assert!(h.scroll_page_to_bottom() < 0.0);
    h.settle();
    h.assert_mounted(&["entry-img-more"]);
    let (bx, by, br, bb) =
        quad_rects(h.scene(), |_, (x, y, r, b)| b - y == 28. && r - x >= 80. && y >= 480. && x >= 580.)[0];
    assert!(br <= 780. && bb <= 580.);
    let btn_sp = sprite_in_rect(h.scene(), |_, (x, y, _, b)| x >= bx && y >= by && b <= bb);
    assert!(!btn_sp.is_empty());
    assert_sprites_unclipped(btn_sp, None, "Show more button");
    h.tap((bx + br) * 0.5, (by + bb) * 0.5);
    h.read(|t| {
        let e = &t.bench.entry_images[&(B_CMP.into(), done_id.clone())];
        assert!(e.more || e.page.ready().is_some_and(|p| p.images.len() > 24));
    });

    for (w, ht, two_rows) in [(780.0_f32, 700.0_f32, true), (1120.0, 760.0, true), (1440.0, 900.0, false)] {
        let mut h = AppHarness::at_on(w, ht, Route::BenchEntry(B_CMP.into(), "be_3c05".into()));
        let body = sprites_in(h.scene(), |s| (140. ..=420.).contains(&sp(s.bounds.origin.y)));
        assert!(!body.is_empty());
        assert_sprites_unclipped(body, Some(w), &format!("bench entry {w}×{ht}"));
        let kpi_h = quad_rects(h.scene(), |_, (x, y, r, b)| {
            r - x >= 500. && (120. ..=220.).contains(&y) && b - y >= 80.
        })
        .into_iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|r| r.3 - r.1)
        .unwrap();
        assert!(if two_rows { kpi_h >= 180. } else { kpi_h <= 140. });
    }

    for (w, ht) in [(780.0_f32, 700.0_f32), (1440.0, 900.0)] {
        let mut h = AppHarness::at_on(w, ht, Route::BenchCompare(B_CMP.into()));
        assert_eq!(h.is_mounted("bench-cmp-head-be_3c03"), w <= 800.);
        let sc = h.scene();
        let mut sw = quad_rects(sc, |_, (x, y, r, b)| {
            (r - x - 12.).abs() <= 1. && (b - y - 4.).abs() <= 1. && (260. ..=480.).contains(&y)
        });
        sw.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut head: Vec<_> = sw.into_iter().take(4).collect();
        assert_eq!(head.len(), 4);
        head.sort_by(|a, b| a.0.total_cmp(&b.0));
        let y0 = head[0].1;
        assert!(head.iter().all(|s| (s.1 - y0).abs() <= 1.5));
        let mut names = Vec::new();
        for (i, swatch) in head.iter().enumerate() {
            let (left, right) = (swatch.2, head.get(i + 1).map_or(w, |s| s.0));
            let glyphs = sprite_in_rect(sc, |_, (x, y, _, b)| {
                (left..right).contains(&x) && (y0 - 7. ..=y0 + 11.).contains(&((y + b) / 2.))
            });
            assert!(!glyphs.is_empty(), "missing entry name in column {i} at {w}×{ht}");
            names.extend(glyphs);
        }
        let (min_y, _) = span(names.iter().map(|s| sp(s.bounds.origin.y)));
        let (_, max_b) = span(names.iter().map(|s| sp(s.bounds.bottom())));
        assert!(max_b - min_y <= 18., "compare names at {w}×{ht} span {min_y} to {max_b}");
        assert_sprites_unclipped(names, Some(w), &format!("compare headers {w}×{ht}"));
    }

    let mut h = AppHarness::on(Route::Benches);
    let bid = h.read(|t| t.bench.list.ready().unwrap()[0].id.clone());
    h.act(|t, cx| {
        let b = &mut t.bench;
        b.pinned_entry = Some((bid.clone(), "e1".into()));
        b.expanded_errors.insert((bid.clone(), "e1".into()));
        b.plan_preview_sev.insert((bid.clone(), "low_light".into()), 3);
        b.selected_entry_image = Some((bid.clone(), "e1".into(), "img1".into()));
        b.confirm_delete = Some((bid, None));
        t.confirm_bench_delete(cx);
    });
    h.check(|t| t.bench.pinned_entry.is_none() && t.bench.expanded_errors.is_empty());
    h.check(|t| t.bench.plan_preview_sev.is_empty() && t.bench.selected_entry_image.is_none());
}
