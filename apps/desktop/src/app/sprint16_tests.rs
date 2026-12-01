//! End-to-end UI tests for Sprint 16 Desktop capabilities: Labeling sequence accelerators
//! (`U`, `Ctrl+D`, `P`), Dataset Health Report & Curate CLI builder, and Playground Batch QA filter.

use crate::api::LabelImageStatus;
use crate::app::test_helpers::{AppHarness, mk_batch_done, mk_batch_ds, mk_box, mk_pred, mk_scored};
use crate::app::{DsTab, Route};
use crate::label::{LabelImageFilter, PendingImageSwitch, SelectedBox};
use crate::screens::datasets::{DatasetCliMode, DatasetTargetFormat};
use crate::screens::playground::{BatchItemStatus, BatchQaFilter};
use crate::store::Load;
use crate::theme::Mode;

#[test]
fn labeling_sequence_accelerators_end_to_end() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.nav(Route::LabelJob("lb_4f10".into()));

    let (id0, id1) = h.drive(|t, _, cx| {
        let list = t.label.images.get_mut("lb_4f10").and_then(|l| l.ready_mut()).unwrap();
        assert!(list.len() >= 3);
        (list[0].status, list[0].width, list[0].height) = (LabelImageStatus::Labeled, 640, 480);
        list[0].boxes = vec![mk_box(0, 50., 60., 150., 160.), mk_box(1, 540., 390., 635., 475.)];
        (list[1].status, list[1].width, list[1].height) = (LabelImageStatus::Pending, 1280, 960);
        list[1].boxes.clear();
        for im in &mut list[2..] {
            im.status = LabelImageStatus::Labeled;
            im.boxes.clear();
        }
        let ids = (list[0].id.clone(), list[1].id.clone());
        t.select_label_image(ids.0.clone(), cx);
        ids
    });
    h.settle();

    h.press("p");
    assert!(!h.read(|t| t.label.editor.is_dirty()));
    assert_eq!(h.last_toast().as_deref(), Some("No previous frame"));

    h.notify(|t, _| {
        let revision = t.label.editor.draft_revision();
        t.label.selected_box = Some(SelectedBox { image_id: id0.clone(), index: 1, revision });
    });
    h.settle();
    h.press("ctrl-d");
    h.read(|t| {
        assert!(t.label.editor.is_dirty_for("lb_4f10", &id0) && t.label.editor.draft.len() == 3);
        let d = t.label.editor.draft[2];
        assert!(d.x1 >= 0. && d.x2 <= 640. && d.y1 >= 0. && d.y2 <= 480. && d.x1 < 540. && d.y1 < 390.);
        assert_eq!(t.label.selected_box.as_ref().map(|s| s.index), Some(2));
    });
    h.assert_keys(&["label-next-unlabeled", "label-dup-box"]);

    h.press("u");
    h.read(|t| {
        assert_eq!(t.label.selected_image.as_deref(), Some(id0.as_str()));
        let want = PendingImageSwitch::JumpToImage { image_id: id1.clone(), clear_filters: false };
        assert_eq!(t.label.editor.pending_switch, Some(want));
    });

    h.press("ctrl-z");
    h.notify(|t, _| {
        assert!(!t.label.editor.is_dirty());
        t.label.img_filter = LabelImageFilter::Failed;
        t.reconcile_selected_label_image("lb_4f10");
    });
    h.settle();
    assert!(h.read(|t| t.label.selected_image.is_none()));
    h.assert_keys(&["label-next-unlabeled"]);

    h.press("u");
    assert_eq!(
        h.read(|t| (t.label.selected_image.clone(), t.label.img_filter)),
        (Some(id1.clone()), LabelImageFilter::All)
    );
    h.press("u");
    assert_eq!(h.last_toast().as_deref(), Some("Already on the only unlabeled image"));

    h.press("p");
    h.read(|t| {
        assert!(t.label.editor.is_dirty_for("lb_4f10", &id1) && t.label.editor.draft.len() == 2);
        assert_eq!(
            (t.label.editor.draft[0], t.label.editor.undo.len()),
            (mk_box(0, 100., 120., 300., 320.), 1)
        );
    });
    h.press("p");
    assert_eq!(
        (h.read(|t| t.label.editor.draft.len()), h.last_toast().as_deref()),
        (2, Some("Boxes already present"))
    );
    h.press("ctrl-z");
    assert!(h.read(|t| t.label.editor.draft.is_empty() && !t.label.editor.is_dirty()));

    h.notify(|t, _| {
        if let Some(list) = t.label.images.get_mut("lb_4f10").and_then(|l| l.ready_mut()) {
            list[1].status = LabelImageStatus::Labeled;
        }
    });
    h.settle();
    h.press("u");
    assert_eq!(h.last_toast().as_deref(), Some("All images are labeled"));
}

#[test]
fn dataset_health_report_export_and_curate_cli_builder_render_and_copy() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Dark);
    h.drive(|t, w, cx| {
        t.navigate(Route::Dataset("ds_3b91".into()), w, cx);
        t.ds_tab = DsTab::Statistics;
    });
    h.settle();
    h.assert_keys(&["ds-export-health-csv", "ds-export-health-json", "ds-cli-mode", "ds-cli-copy"]);

    h.notify(|t, _| {
        t.ds_cli.mode = DatasetCliMode::Convert;
        t.ds_cli.convert_to = DatasetTargetFormat::Voc;
    });
    h.settle();
    h.activate("ds-cli-copy");
    let cmd = h.clipboard();
    assert!(
        cmd.starts_with("folo dataset convert ")
            && cmd.contains(" --from coco ")
            && cmd.ends_with(" --to voc")
    );
}

#[test]
fn playground_batch_qa_filter_stepping_and_summary_csv_respect_active_filter() {
    let mut h = AppHarness::open_keys(1280., 800., Mode::Light);
    h.nav(Route::Playground);

    let mid = h.read(|t| t.play_model.clone().expect("default model"));
    let done = |boxes| mk_batch_done(&mid, 640, 480, 0.05, Default::default(), boxes);
    let circle = || vec![mk_scored(0, "circle", 0.91, 10., 10., 60., 60.)];
    let square = || vec![mk_scored(1, "square", 0.84, 20., 20., 80., 80.)];

    h.notify(|t, _| {
        t.play_batch.clear();
        t.play_batch.items = vec![
            mk_batch_ds("shapes / a.png", "ds_3b91", "img_00801", done(circle())),
            mk_batch_ds("shapes / b.png", "ds_3b91", "img_00802", done(vec![])),
            mk_batch_ds("shapes / c.png", "ds_3b91", "img_00803", done(square())),
        ];
        t.play_batch.active = 0;
    });
    h.settle();

    h.drive(|t, _, cx| {
        t.set_play_batch_qa_filter(BatchQaFilter::WithDetections, cx);
        let csv = t.build_play_batch_summary_csv().unwrap().0;
        let lines: Vec<&str> = csv.split("\r\n").filter(|l| !l.is_empty()).collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[1].starts_with("a.png,done,1,circle,0.9100,6.50,640,480,"));
        assert!(lines[2].starts_with("c.png,done,1,square,0.8400,6.50,640,480,"));
        t.step_play_batch(1, cx);
    });
    h.settle();
    assert_eq!(h.read(|t| t.play_batch.active), 2);

    h.drive(|t, _, cx| {
        t.play_class = Some(0);
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(1), cx);
        assert_eq!(t.play_class, None);
        t.play_class = Some(0);
        let csv = t.build_play_batch_summary_csv().unwrap().0;
        let lines: Vec<&str> = csv.split("\r\n").filter(|l| !l.is_empty()).collect();
        assert!(lines.len() == 2 && lines[1].starts_with("c.png,done,1,square,0.8400,6.50,640,480,"));
        t.play_class = None;
    });

    h.notify(|t, cx| t.set_play_batch_qa_filter(BatchQaFilter::ByClass(99), cx));
    h.settle();
    h.activate("play-batch-qa-reset");
    assert!(h.read(|t| t.play_batch.qa_filter == BatchQaFilter::All) && h.is_focused("play-batch-qa-all"));

    h.drive(|t, _, cx| {
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(1), cx);
        assert_eq!(t.play_batch.qa_filter, BatchQaFilter::ByClass(1));
        let other = t.store.models.ready().unwrap().iter().find(|m| m.id != mid).map(|m| m.id.clone());
        match other {
            Some(id) => t.pick_play_model(id, cx),
            None => t.invalidate_play_batch(),
        }
        assert_eq!(t.play_batch.qa_filter, BatchQaFilter::All);
    });

    h.drive(|t, _, cx| {
        t.play_model = Some(mid.clone());
        t.play_batch.items[0].status = done(circle());
        t.play_batch.items[1].status = done(vec![]);
        t.play_batch.items[2].status = done(square());
        t.set_play_batch_qa_filter(BatchQaFilter::Empty, cx);
    });
    h.settle();
    h.read(|t| {
        assert_eq!(t.play_batch.active, 1);
        let csv = t.build_play_batch_summary_csv().unwrap().0;
        let lines: Vec<&str> = csv.split("\r\n").filter(|l| !l.is_empty()).collect();
        assert!(lines.len() == 2 && lines[1].starts_with("b.png,done,0,,"));
    });
    h.assert_keys(&["play-batch-qa-empty", "play-batch-qa-cls-0"]);
}

#[test]
fn playtest_r16_playground_byclass_syncs_stage_rail_compare_confidence_and_focus() {
    let mut h = AppHarness::open_keys(960., 620., Mode::Light);
    h.nav(Route::Playground);

    let mid = h.read(|t| t.play_model.clone().expect("default model"));
    let done = |boxes| mk_batch_done(&mid, 640, 480, 0.05, Default::default(), boxes);
    let b0 = vec![
        mk_scored(0, "circle", 0.50, 10., 10., 50., 50.),
        mk_scored(1, "square", 0.92, 60., 10., 110., 60.),
    ];
    let b1 = vec![
        mk_scored(0, "circle", 0.90, 15., 15., 65., 65.),
        mk_scored(1, "square", 0.85, 70., 15., 120., 65.),
        mk_scored(2, "star", 0.88, 130., 15., 180., 65.),
    ];
    h.drive(|t, _, cx| {
        t.play_conf = 0.35;
        t.play_batch.clear();
        t.play_batch.items = vec![
            mk_batch_ds("shapes / img_0.jpg", "ds_3b91", "img_00801", done(b0)),
            mk_batch_ds("shapes / img_1.jpg", "ds_3b91", "img_00802", done(b1)),
        ];
        t.play_batch.active = 0;
        t.select_play_batch_item(0, cx);
    });
    h.settle();

    h.drive(|t, _, cx| {
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(0), cx);
        t.step_play_batch(1, cx);
    });
    h.settle();
    h.read(|t| {
        assert_eq!(t.play_batch.active, 1);
        let vis = t.visible_boxes(t.play_pred.ready().unwrap(), None);
        assert!(vis.len() == 1 && vis[0].class == 0);
        let v: serde_json::Value =
            serde_json::from_str(&t.build_play_export_json().unwrap().unwrap().0).unwrap();
        assert!(v["detections"].as_array().unwrap().len() == 1 && v["detections"][0]["name"] == "circle");
    });

    h.drive(|t, _, cx| t.set_play_compare(true, cx));
    h.settle();
    h.notify(|t, _| {
        let mb = t.play_compare.model_b.clone().unwrap_or_else(|| "m_b".into());
        let boxes = vec![
            mk_scored(7, "circle", 0.87, 20., 20., 70., 70.),
            mk_scored(0, "square", 0.91, 80., 20., 130., 70.),
        ];
        t.play_compare.pred_b = Load::Ready(mk_pred(&mb, 640, 480, boxes));
    });
    h.frame();
    h.read(|t| {
        let vis_b = t.visible_boxes_b(t.play_compare.pred_b.ready().unwrap(), None);
        assert!(vis_b.len() == 1 && vis_b[0].class == 7 && vis_b[0].label.as_deref() == Some("circle"));
    });
    h.assert_keys(&["play-cmp-class-clear"]);

    h.drive(|t, _, cx| {
        t.set_play_compare(false, cx);
        t.select_play_batch_item(0, cx);
    });
    h.settle();
    h.drive(|t, _, cx| {
        assert_eq!(t.play_batch.active, 0);
        t.set_play_conf(0.82, cx);
        assert!(t.play_batch.active == 1 && t.play_stage_excluded_by_qa() && !t.has_play_export_json());
    });
    h.settle();
    h.drive(|t, _, cx| {
        assert!(t.play_batch.active == 1 && !t.play_stage_excluded_by_qa() && !t.play_batch_qa_zero_match());
        t.set_play_conf(0.95, cx);
    });
    h.settle();
    h.notify(|t, _| {
        assert!(t.play_batch_qa_zero_match() && !t.has_play_export_json());
        t.play_pred = Load::Loading;
    });
    h.frame();

    h.drive(|t, _, cx| {
        t.set_play_conf(0.35, cx);
        t.play_class = Some(0);
        t.set_play_batch_qa_filter(BatchQaFilter::ByClass(0), cx);
        assert_eq!(t.play_class, None);
        t.set_play_batch_qa_filter(BatchQaFilter::All, cx);
        assert_eq!(t.play_effective_class(), None);

        t.play_batch.items[0].status = done(vec![mk_scored(1, "square", 0.9, 10., 10., 50., 50.)]);
        t.play_batch.items[1].status = done(vec![]);
        t.play_class = Some(0);
        t.select_play_batch_item(0, cx);
        t.set_play_batch_qa_filter(BatchQaFilter::Empty, cx);
        assert_eq!(t.play_batch.active, 0);
        t.set_play_compare(true, cx);
        assert_eq!(t.play_batch.active, 1);
        t.set_play_compare(false, cx);
    });
    h.settle();

    h.notify(|t, cx| {
        t.set_play_conf(0.25, cx);
        t.set_play_batch_qa_filter(BatchQaFilter::All, cx);
        t.play_batch.items[0].status = done(vec![mk_scored(9, "rare", 0.9, 10., 10., 40., 40.)]);
        t.play_batch.items[1].status = BatchItemStatus::Pending;
    });
    h.settle();
    h.focus("play-batch-qa-cls-9");
    assert!(h.is_focused("play-batch-qa-cls-9"));
    h.notify(|t, _| {
        let top8 = |extra| {
            let mut v: Vec<_> =
                (0..8u32).map(|c| mk_scored(c, &format!("c{c}"), 0.9, 10., 10., 40., 40.)).collect();
            v.extend(extra);
            v
        };
        t.play_batch.items[0].status = done(top8(Some(mk_scored(9, "rare", 0.9, 10., 10., 40., 40.))));
        t.play_batch.items[1].status = done(top8(None));
    });
    h.settle();
    assert!(h.is_focused("play-batch-qa-all"));
}

#[test]
fn playtest_r16_labeling_next_unlabeled_disabled_and_guarded_during_save() {
    let mut h = AppHarness::open_keys(960., 620., Mode::Light);
    h.nav(Route::LabelJob("lb_4f10".into()));

    let (id1, id2) = h.drive(|t, _, cx| {
        let list = t.label.images.get_mut("lb_4f10").and_then(|l| l.ready_mut()).unwrap();
        list[0].status = LabelImageStatus::Labeled;
        list[0].boxes = vec![mk_box(0, 20., 20., 120., 120.)];
        for im in &mut list[1..=2] {
            im.status = LabelImageStatus::Pending;
            im.boxes.clear();
        }
        let ids = (list[1].id.clone(), list[2].id.clone());
        t.select_label_image(ids.0.clone(), cx);
        ids
    });
    h.settle();

    h.press("p");
    assert!(h.read(|t| t.label.editor.is_dirty_for("lb_4f10", &id1)));
    h.focus("label-next-unlabeled");
    h.notify(|t, _| t.label.mutating = true);
    h.settle();
    assert!(h.is_focused("label-next-unlabeled-disabled"));
    h.press("u");
    assert_eq!(
        h.read(|t| (t.label.selected_image.clone(), t.label.editor.pending_switch.clone())),
        (Some(id1), None)
    );

    h.notify(|t, _| {
        t.label.mutating = false;
        t.label.editor.discard();
    });
    h.settle();
    assert!(h.is_focused("label-next-unlabeled"));
    h.press("u");
    assert_eq!(h.read(|t| t.label.selected_image.clone()), Some(id2));

    h.drive(|t, w, cx| {
        (t.label.img_filter, t.label.mutating) = (LabelImageFilter::Pending, true);
        t.focus_key("label-next-unlabeled-disabled", w, cx);
        if let Some(list) = t.label.images.get_mut("lb_4f10").and_then(|l| l.ready_mut()) {
            list.iter_mut().for_each(|im| im.status = LabelImageStatus::Labeled);
        }
        t.reconcile_selected_label_image("lb_4f10");
        t.label.mutating = false;
        cx.notify();
    });
    h.settle();
    assert!(h.is_focused("label-imgs-reset"));
}
