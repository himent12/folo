//! Headless UI tests for Sprint 12 Desktop features: Playground Model A/B Visual Compare,
//! Annotated PNG & JSON file export, and Benchmark Entry Image error-analysis filters & scroll anchor.

use std::sync::Arc;

use folo_ui::{point, px};

use super::test_helpers::{AppHarness, mk_box, mk_pred, mk_scored};
use super::{PLAY_CONF_FLOOR, Route, ServerMode};
use crate::api::mock::MockBackend;
use crate::api::{BenchDetection, BenchEntryImage, BenchEntryImagePage, BenchImage, Head};
use crate::bench::{EntryImages, ImageSort};
use crate::screens::bench::{EntryImageFilter, EntryImageOrder, entry_image_matches_filter};
use crate::store::Load;
use crate::theme::Mode;
use crate::viz::{Fit, clamp_pan};

#[test]
fn playground_compare_ab_lifecycle_swap_cancellation_freshness_and_drag_pan() {
    let mut h = AppHarness::open();
    let (model_a, model_b) = h.stage_play_image();
    h.drive_frame(|t, _, cx| t.set_play_compare(true, cx));

    h.assert_keys(&[
        "play-mode",
        "play-model-b",
        "play-swap-ab",
        "play-export-png",
        "play-export-json",
        "stage-canvas-b",
    ]);
    h.read(|t| {
        assert!(
            t.play_compare.enabled
                && t.play_compare.pred_b.ready().is_some()
                && t.play_compare.model_b.as_deref() != Some(model_a.as_str())
        )
    });

    h.drive(|t, _, cx| t.pick_play_model_b(model_b.clone(), cx));
    h.drive(|t, _, cx| {
        assert_eq!(
            (t.play_model.as_deref(), t.play_compare.model_b.as_deref()),
            (Some(model_a.as_str()), Some(model_b.as_str()))
        );
        t.swap_play_models(cx);
        assert_eq!(
            (t.play_model.as_deref(), t.play_compare.model_b.as_deref()),
            (Some(model_b.as_str()), Some(model_a.as_str()))
        );
        assert!(t.play_pred.ready().is_some() && t.play_compare.pred_b.ready().is_some());

        // Stale async Model B response ignored; toggling off cancels; deleting B reconciles; backend resets.
        let stale_seq = t.play_compare.pred_b_seq;
        t.play_compare.pred_b_seq += 1;
        let before = t.play_compare.pred_b.ready().unwrap().boxes.len();
        let bogus = mk_pred("stale", 640, 480, vec![mk_scored(9, "bogus", 0.99, 0., 0., 10., 10.)]);
        t.play_pred_b_answered(stale_seq, (t.play_image_gen, "stale".into()), Ok(bogus));
        assert_eq!(t.play_compare.pred_b.ready().unwrap().boxes.len(), before);

        let seq0 = t.play_compare.pred_b_seq;
        t.set_play_compare(false, cx);
        assert!(!t.play_compare.enabled && t.play_compare.pred_b_seq > seq0);

        t.set_play_compare(true, cx);
        let gone_id = t.play_compare.model_b.clone().unwrap();
        t.store.models.ready_mut().unwrap().retain(|m| m.id != gone_id);
        t.reconcile_play_model(cx);
        assert!(
            t.play_compare.model_b.is_some() && t.play_compare.model_b.as_deref() != Some(gone_id.as_str())
        );

        t.set_backend(Arc::new(MockBackend::new(4200, true)), ServerMode::Local, cx);
        assert!(
            !t.play_compare.enabled
                && t.play_compare.model_b.is_none()
                && matches!(t.play_compare.pred_b, Load::Idle)
        );
    });

    // Freshness guards, class filter reset, IoU/O2m re-fetch, pending A null in JSON, floor reset.
    let mut h = AppHarness::open();
    h.drive(|t, w, cx| {
        t.navigate(Route::Playground, w, cx);
        t.play_model = Some("m_31aa".into());
        t.play_dataset_image("ds_3b91", "img_03417", cx);
    });
    h.drive(|t, _, cx| {
        assert!(t.play_pred.ready().is_some());
        t.play_class = Some(0);
        t.set_play_compare(true, cx);
        assert_eq!(t.play_class, None);
    });
    h.drive(|t, _, cx| {
        assert!(t.pred_a_is_fresh() && t.pred_b_is_fresh());
        let seq0 = t.play_compare.pred_b_seq;
        t.set_play_compare(false, cx);
        t.play_iou = 0.45;
        if let Some(mb_id) = t.play_compare.model_b.clone()
            && let Some(m) = t.store.models.ready_mut().unwrap().iter_mut().find(|m| m.id == mb_id)
        {
            m.head = Head::O2m;
        }
        assert!(!t.pred_b_is_fresh());
        t.set_play_compare(true, cx);
        assert!(t.play_compare.pred_b_seq > seq0);
    });
    h.drive(|t, _, cx| {
        assert!(t.pred_b_is_fresh());
        t.play_pred_pending = true;
        assert!(!t.pred_a_is_fresh());
        let v: serde_json::Value =
            serde_json::from_str(&t.build_play_export_json().unwrap().unwrap().0).unwrap();
        assert!(v["a"].is_null() && v["b"].is_object());
        t.play_pred_pending = false;

        t.play_compare.fetched_floor_b = 0.01;
        t.set_play_compare(false, cx);
        assert!((t.play_compare.fetched_floor_b - PLAY_CONF_FLOOR).abs() < 1e-6);
        t.set_play_compare(true, cx);
        let seq0 = t.play_compare.pred_b_seq;
        t.set_play_conf(0.02, cx);
        assert!(t.play_compare.pred_b_seq > seq0);
    });

    // Drag pan reverses immediately past clamp limit.
    h.notify_frame(|t, _| (t.play_zoom, t.play_pan) = (2.0, (0.0, 0.0)));
    let (x0, cy, max_x) = h.drive_frame(|t, _, cx| {
        let b = t.play_view.get().expect("Pane A bounds");
        let img = t.play_image.as_ref().unwrap();
        let max_x = clamp_pan(b, img.width as f32, img.height as f32, Fit::Contain, 2.0, (1e6, 0.0)).0;
        assert!(max_x > 30.0);
        t.play_pan = (max_x - 20.0, 0.0);
        cx.notify();
        (f32::from(b.origin.x + px(20.0)), f32::from(b.origin.y + b.size.height / 2.0), max_x)
    });
    h.mouse_down(x0, cy, 1);
    h.frame();
    h.mouse_move(x0 + 100.0, cy, true);
    h.frame();
    let clamped_x = h.read(|t| t.play_pan.0);
    assert!((clamped_x - max_x).abs() < 1.0);
    h.mouse_move(x0 + 85.0, cy, true);
    h.frame();
    assert!((h.read(|t| t.play_pan.0) - (clamped_x - 15.0)).abs() < 1.0);
}

#[test]
fn playground_exports_annotated_png_and_json_in_single_and_compare_modes() {
    let mut h = AppHarness::open();
    let dir = folo_test_support::TestDir::new("desktop-play-export-ui");
    let _ = h.stage_play_image();
    let (w, ht) = h.read(|t| {
        let im = t.play_image.as_ref().unwrap();
        (im.width, im.height)
    });

    let (single_png, single_json) = (dir.path().join("single-out.png"), dir.path().join("single-out.json"));
    h.save_prompt(&single_png, |t, cx| t.export_play_png(cx));
    assert_eq!(image::open(&single_png).unwrap().to_rgba8().dimensions(), (w, ht));

    h.save_prompt(&single_json, |t, cx| t.export_play_json(cx));
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&single_json).unwrap()).unwrap();
    assert!(v.get("detections").is_some());

    h.drive(|t, _, cx| t.set_play_compare(true, cx));
    assert!(h.read(|t| t.play_compare.pred_b.ready().is_some()));

    let (cmp_png, cmp_json) = (dir.path().join("compare-out.png"), dir.path().join("compare-out.json"));
    h.save_prompt(&cmp_png, |t, cx| t.export_play_png(cx));
    let cmp_img = image::open(&cmp_png).unwrap().to_rgba8();
    assert!(cmp_img.width() > w * 2 && cmp_img.height() > ht);

    h.save_prompt(&cmp_json, |t, cx| t.export_play_json(cx));
    let vc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cmp_json).unwrap()).unwrap();
    assert!(
        vc["mode"] == "compare"
            && vc["comparison"]["count_a"].is_number()
            && vc["comparison"]["count_b"].is_number()
            && vc["a"]["detections"].is_array()
            && vc["b"]["detections"].is_array()
    );
}

#[test]
fn benchmark_entry_images_error_analysis_filters_overlays_and_scroll_anchor() {
    let mut h = AppHarness::open_keys(1680., 1050., Mode::Dark);
    let bid = "bn_5e12";
    let eid = h.open_done_bench_entry(bid);
    h.assert_keys(&[
        "entry-img-sort",
        "eimg-filter-all",
        "eimg-filter-fn",
        "eimg-filter-fp",
        "eimg-filter-err",
        "eimg-grid-gt",
        "eimg-grid-preds",
    ]);

    // Scroll anchor at bottom survives FP filter switch and preview-closing switch.
    let (scroll_before, grid_h) = h.drive_frame(|t, _, cx| {
        let max_y = t.page_scroll.max_offset().height;
        assert!(f32::from(max_y) > 100.0);
        t.page_scroll.set_offset(point(px(0.), -max_y));
        cx.notify();
        (f32::from(-max_y), t.bench.entry_grid_height.get())
    });
    assert!(grid_h > 100.0);
    h.activate_enter("eimg-filter-fp");
    h.read(|t| {
        assert!(
            t.bench.entry_image_filter == EntryImageFilter::FalsePositives
                && (f32::from(t.page_scroll.offset().y) - scroll_before).abs() < 2.0
        )
    });
    h.notify(|t, _| t.page_scroll.set_offset(point(px(0.), px(0.))));
    h.activate_enter("eimg-filter-fn");
    h.read(|t| {
        assert!(
            t.bench.entry_image_filter == EntryImageFilter::MissedGt && t.bench.entry_grid_min_h.is_none()
        )
    });

    h.notify_frame(|t, _| {
        t.bench.entry_image_filter = EntryImageFilter::All;
        let non_fp = t
            .bench
            .entry_images
            .get(&(bid.into(), eid.clone()))
            .and_then(|x| x.page.ready())
            .unwrap()
            .images
            .iter()
            .find(|im| !entry_image_matches_filter(im, EntryImageFilter::FalsePositives))
            .unwrap()
            .image
            .id
            .clone();
        t.bench.selected_entry_image = Some((bid.into(), eid.clone(), non_fp));
    });
    let preview_scroll = h.drive_frame(|t, w, cx| {
        let max_y = t.page_scroll.max_offset().height;
        t.page_scroll.set_offset(point(px(0.), -max_y));
        t.focus_key("eimg-filter-fp", w, cx);
        cx.notify();
        f32::from(-max_y)
    });
    h.key_down("enter");
    h.drive(|t, w, cx| {
        assert!(
            t.bench.entry_image_filter == EntryImageFilter::FalsePositives
                && t.bench.selected_entry_image.is_none()
                && (f32::from(t.page_scroll.offset().y) - preview_scroll).abs() < 2.0
        );
        t.navigate(Route::Bench(bid.into()), w, cx);
        assert!(t.bench.entry_grid_min_h.is_none());
        t.navigate(Route::BenchEntry(bid.into(), eid.clone()), w, cx);
        assert!(t.bench.entry_grid_min_h.is_none());
    });

    // Render combinations, clear_bench sync, and dismiss_bench_form on hidden preview.
    let first_img = h.read(|t| {
        t.bench.entry_images.get(&(bid.into(), eid.clone())).and_then(|x| x.page.ready()).unwrap().images[0]
            .image
            .id
            .clone()
    });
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
        t.bench.entry_images.insert(
            (bid.into(), eid.clone()),
            EntryImages {
                sort: ImageSort::Worst,
                page: Load::Ready(BenchEntryImagePage { total: 1, conf: Some(0.25), images: vec![clean] }),
                more: false,
                more_error: None,
                seq: 1,
            },
        );
        assert!(!t.dismiss_bench_form(w, cx) && t.bench.selected_entry_image.is_none());
    });
}
