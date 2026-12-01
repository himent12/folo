//! Deterministic tests for interactive bounding-box editing in Agent Labeling:
//! click-drag drawing, move/resize, relabeling (hotkeys + >9-class picker), delete, undo/redo,
//! unsaved switch & route-exit guards, 409 conflict recovery, `Esc` precedence, and wheel zoom.

use std::sync::Arc;

use folo_ui::{Focusable, point, px};

use super::test_helpers::{AppHarness, mk_box, quads_in, sp};
use super::{FoloApp, Route};
use crate::api::mock::MockBackend;
use crate::api::{Backend, LabelImage, LabelImageStatus, LabelSource, UpdateLabelImage, label_box_revision};
use crate::label::{
    EditTool, LabelImageFilter, PendingImageSwitch, ResizeHandle, SelectedBox, TransformKind,
};
use crate::store::Load;
use crate::theme::Mode;
use crate::viz::{Fit, image_rect, to_image};

const JOB: &str = "lb_4f10";

fn label_img<'a>(t: &'a FoloApp, id: &str) -> &'a LabelImage {
    t.label.images.get(JOB).and_then(|l| l.ready()).unwrap().iter().find(|i| i.id == id).unwrap()
}

fn open_job(w: f32, h: f32, mode: Mode) -> (Arc<MockBackend>, AppHarness) {
    let api = Arc::new(MockBackend::new(4200, true));
    let mut harness = AppHarness::open_api_keys(api.clone(), w, h, mode);
    harness.nav(Route::LabelJob(JOB.into()));
    (api, harness)
}

fn pick_labeled(h: &mut AppHarness) -> LabelImage {
    h.drive_settle(|t, _, cx| {
        let im = t
            .label
            .images
            .get(JOB)
            .and_then(|l| l.ready())
            .unwrap()
            .iter()
            .find(|i| i.status == LabelImageStatus::Labeled && !i.boxes.is_empty())
            .unwrap()
            .clone();
        t.select_label_image(im.id.clone(), cx);
        im
    })
}

fn stage_xy(t: &FoloApp) -> (f32, f32, f32) {
    let b = t.label.stage_view.get().expect("stage bounds");
    (
        f32::from(b.origin.x + b.size.width * 0.5),
        f32::from(b.origin.y + b.size.height * 0.5),
        f32::from(b.origin.y),
    )
}

fn stage_pts(
    t: &FoloApp,
    d0: (f32, f32),
    d1: (f32, f32),
) -> (folo_ui::Bounds<folo_ui::Pixels>, folo_ui::Point<folo_ui::Pixels>, folo_ui::Point<folo_ui::Pixels>) {
    let b = t.label.stage_view.get().expect("stage bounds");
    (
        b,
        point(b.origin.x + px(d0.0), b.origin.y + px(d0.1)),
        point(b.origin.x + px(d1.0), b.origin.y + px(d1.1)),
    )
}

#[test]
fn interactive_draw_relabel_delete_undo_redo_discard_and_save_end_to_end() {
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let im = pick_labeled(&mut h);
    let (img_id, orig_len) = (im.id, im.boxes.len());

    h.press("d");
    assert_eq!(h.read(|t| t.label.editor.tool), EditTool::Draw);
    h.press("2");
    assert_eq!(h.read(|t| t.label.editor.draw_class), 1);

    h.drive_settle(|t, _, cx| {
        let (b, p0, p1) = stage_pts(t, (80., 60.), (210., 175.));
        let im = t.ensure_label_editor_synced(JOB, &img_id).unwrap();
        let dims = (im.width.max(1) as f32, im.height.max(1) as f32);
        let img_p0 = to_image(b, dims, Fit::Contain, t.label.zoom, t.label.pan, p0);
        t.label.editor.begin_draw(img_p0, (f32::from(p0.x), f32::from(p0.y)), 1);
        t.update_label_box_draw(p1, cx);
        assert!(t.label.editor.preview_box(dims.0, dims.1).is_some());
        t.finish_label_box_draw(cx);
    });
    h.assert_keys(&["label-save", "label-discard"]);
    h.read(|t| {
        let d = t.label.editor.draft.last().unwrap();
        assert!(
            t.label.editor.is_dirty_for(JOB, &img_id)
                && t.label.editor.draft.len() == orig_len + 1
                && d.class == 1
                && d.x2 > d.x1
                && d.y2 > d.y1
                && t.label.selected_box.as_ref().map(|s| s.index) == Some(orig_len)
        );
    });

    h.press("1");
    assert_eq!(h.read(|t| t.label.editor.draft.last().unwrap().class), 0);
    h.press("backspace");
    h.read(|t| {
        assert!(
            t.label.editor.draft.len() == orig_len
                && !t.label.editor.is_dirty_for(JOB, &img_id)
                && t.label.editor.can_undo()
        )
    });

    for (key, len, cls, dirty) in [
        ("ctrl-z", orig_len + 1, Some(0), true),
        ("ctrl-z", orig_len + 1, Some(1), true),
        ("ctrl-shift-z", orig_len + 1, Some(0), true),
        ("ctrl-y", orig_len, None, false),
        ("ctrl-z", orig_len + 1, Some(0), true),
    ] {
        h.press(key);
        h.read(|t| {
            assert_eq!((t.label.editor.draft.len(), t.label.editor.is_dirty_for(JOB, &img_id)), (len, dirty));
            if let Some(c) = cls {
                assert_eq!(t.label.editor.draft.last().unwrap().class, c);
            }
        });
    }
    h.drive(|t, _, cx| {
        t.discard_label_edits(JOB, &img_id, cx);
        assert!(t.label.editor.draft.len() == orig_len && !t.label.editor.is_dirty_for(JOB, &img_id));
    });
    h.press("ctrl-z");
    assert_eq!(h.read(|t| t.label.editor.draft.len()), orig_len + 1);

    h.press("ctrl-s");
    h.settle();
    h.read(|t| {
        let saved = label_img(t, &img_id);
        assert!(
            !t.label.editor.is_dirty_for(JOB, &img_id)
                && t.label.editor.can_undo()
                && (saved.boxes.len(), saved.source) == (orig_len + 1, Some(LabelSource::Manual))
        );
    });
    assert_eq!(h.read(|t| t.label.editor.tool), EditTool::Draw);
    h.press("escape");
    assert_eq!(
        h.read(|t| (t.label.editor.tool, t.route.clone())),
        (EditTool::Select, Route::LabelJob(JOB.into()))
    );
}

#[test]
fn unsaved_switch_guard_conflict_recovery_and_viewports() {
    let (api, mut h) = open_job(1120., 780., Mode::Light);
    let (first_id, second_id, orig_len) = h.drive_settle(|t, _, cx| {
        let all = t.label.images.get(JOB).and_then(|l| l.ready()).unwrap();
        let im0 = all.iter().find(|i| !i.boxes.is_empty()).unwrap();
        let im1 = all.iter().find(|i| i.id != im0.id).unwrap();
        let out = (im0.id.clone(), im1.id.clone(), im0.boxes.len());
        t.select_label_image(out.0.clone(), cx);
        out
    });

    h.drive_settle(|t, _, cx| {
        let rev = label_box_revision(&t.ensure_label_editor_synced(JOB, &first_id).unwrap().boxes);
        t.label.selected_box = Some(SelectedBox { image_id: first_id.clone(), index: 0, revision: rev });
        t.delete_selected_label_box(JOB, &first_id, cx);
    });

    h.press("right");
    h.read(|t| {
        assert_eq!(
            (t.label.selected_image.as_deref(), &t.label.editor.pending_switch),
            (Some(first_id.as_str()), &Some(PendingImageSwitch::Step(1)))
        )
    });
    h.press("escape");
    h.read(|t| assert!(t.label.editor.pending_switch.is_none() && t.route == Route::LabelJob(JOB.into())));

    h.drive_settle(|t, _, cx| {
        t.request_label_img_filter(JOB, LabelImageFilter::ToReview, cx);
        assert_eq!(
            t.label.editor.pending_switch,
            Some(PendingImageSwitch::SetFilter(LabelImageFilter::ToReview))
        );
        t.resolve_pending_label_switch(JOB, false, cx);
    });
    h.drive_settle(|t, _, cx| {
        assert_eq!(t.label.img_filter, LabelImageFilter::ToReview);
        t.label.img_filter = LabelImageFilter::All;
        t.select_label_image(first_id.clone(), cx);
    });

    // 409 conflict: concurrent server edit rejects plain Save, preserves draft, explicit Overwrite succeeds.
    h.drive_settle(|t, _, cx| {
        let im = t.ensure_label_editor_synced(JOB, &first_id).unwrap();
        let rev = label_box_revision(&im.boxes);
        t.label.selected_box = Some(SelectedBox { image_id: first_id.clone(), index: 0, revision: rev });
        t.delete_selected_label_box(JOB, &first_id, cx);
        let mut server_boxes = im.boxes.clone();
        server_boxes.push(mk_box(0, 5., 5., 45., 45.));
        api.update_label_image(
            JOB,
            &first_id,
            &UpdateLabelImage { boxes: Some(server_boxes), reviewed: Some(false), expect: None },
        )
        .unwrap();
        t.save_label_edits(JOB, &first_id, false, cx);
    });
    h.drive_settle(|t, _, cx| {
        assert_eq!(t.label.review_error.as_ref().map(|e| e.code.as_str()), Some("label_boxes_changed"));
        assert!(t.label.editor.draft.len() == orig_len - 1 && t.label.editor.changed_elsewhere);
        t.save_label_edits(JOB, &first_id, false, cx);
    });
    h.drive_settle(|t, _, cx| {
        assert_eq!(t.label.review_error.as_ref().map(|e| e.code.as_str()), Some("label_boxes_changed"));
        t.save_label_edits_overwrite(JOB, &first_id, cx);
    });
    h.read(|t| {
        assert!(
            t.label.review_error.is_none()
                && !t.label.editor.is_dirty_for(JOB, &first_id)
                && label_img(t, &first_id).boxes.len() == orig_len - 1
        )
    });

    // Save & continue flow + dark/light active-edit viewport renders.
    h.drive_settle(|t, _, cx| {
        t.label.editor.add_box(mk_box(0, 12., 12., 60., 60.));
        t.request_select_label_image(second_id.clone(), cx);
        assert_eq!(t.label.editor.pending_switch, Some(PendingImageSwitch::SelectImage(second_id.clone())));
        t.resolve_pending_label_switch(JOB, true, cx);
    });
    assert_eq!(h.read(|t| t.label.selected_image.clone()), Some(second_id));

    for (w, ht, mode) in [(1280., 800., Mode::Dark), (1120., 780., Mode::Light)] {
        let (_, mut s) = open_job(w, ht, mode);
        s.notify_settle(|t, _| {
            t.label.editor.tool = EditTool::Draw;
            t.label.editor.add_box(mk_box(0, 10., 10., 50., 50.));
        });
    }
}

#[test]
fn route_exit_guard_sse_filter_eviction_dirty_delete_and_many_classes() {
    let (_, mut h) = open_job(1280., 800., Mode::Dark);

    h.drive_settle(|t, w, cx| {
        t.label.editor.add_box(mk_box(0, 8., 8., 48., 48.));
        assert!(t.label.editor.is_dirty());
        t.navigate(Route::Overview, w, cx);
        assert_eq!(
            (&t.route, &t.label.editor.pending_switch),
            (&Route::LabelJob(JOB.into()), &Some(PendingImageSwitch::Navigate(Route::Overview)))
        );
        t.back(w, cx);
        assert_eq!(
            (&t.route, &t.label.editor.pending_switch),
            (&Route::LabelJob(JOB.into()), &Some(PendingImageSwitch::Back))
        );
        t.resolve_pending_label_switch(JOB, false, cx);
    });
    assert_eq!(h.read(|t| t.route.clone()), Route::Overview);

    // Concurrent SSE update marking dirty image reviewed keeps it selected; deleting dirty resets editor.
    h.nav(Route::LabelJob(JOB.into()));
    let dirty_id = h.drive_settle(|t, _, cx| {
        t.label.img_filter = LabelImageFilter::ToReview;
        t.reconcile_selected_label_image(JOB);
        let id = t.label.selected_image.clone().expect("unreviewed image");
        let _ = t.ensure_label_editor_synced(JOB, &id);
        t.label.editor.add_box(mk_box(0, 15., 15., 55., 55.));
        if let Some(im) = t
            .label
            .images
            .get_mut(JOB)
            .and_then(|l| l.ready_mut())
            .and_then(|v| v.iter_mut().find(|i| i.id == id))
        {
            im.reviewed = true;
        }
        t.reconcile_selected_label_image(JOB);
        cx.notify();
        id
    });
    h.read(|t| {
        assert!(
            t.label.selected_image.as_deref() == Some(dirty_id.as_str())
                && t.label.editor.is_dirty_for(JOB, &dirty_id)
        )
    });

    h.drive_settle(|t, _, cx| t.delete_label_image(JOB, &dirty_id, cx));
    h.read(|t| {
        assert!(!t.label.editor.is_dirty() && t.label.editor.image_id.as_deref() != Some(dirty_id.as_str()))
    });

    // >9 classes renders Select picker dropdown; conflict discard, should_close, export guard, missing job.
    h.notify_settle(|t, _| {
        t.label.img_filter = LabelImageFilter::All;
        if let Some(job) = t.label.jobs.ready_mut().and_then(|l| l.iter_mut().find(|j| j.id == JOB)) {
            job.classes = (0..12).map(|i| format!("defect_class_{i}")).collect();
        }
        t.reconcile_selected_label_image(JOB);
    });
    h.assert_keys(&["label-class-picker", "label-rm-img"]);

    h.drive(|t, w, cx| {
        let img_id = t.label.selected_image.clone().unwrap();
        let _ = t.ensure_label_editor_synced(JOB, &img_id);
        t.label.editor.add_box(mk_box(0, 6., 6., 40., 40.));
        t.label.editor.changed_elsewhere = true;
        t.discard_label_edits(JOB, &img_id, cx);
        assert!(!t.label.editor.can_undo());

        t.label.editor.add_box(mk_box(0, 6., 6., 40., 40.));
        assert!(
            !t.should_close(w, cx) && t.label.editor.pending_switch == Some(PendingImageSwitch::CloseWindow)
        );
        t.label.editor.pending_switch = None;

        let job = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&job, w, cx);
        t.submit_export_label_dataset(cx);
        assert_eq!(
            t.label.export_ds.as_ref().and_then(|f| f.error.as_ref()).map(|e| e.code.as_str()),
            Some("unsaved_edits")
        );
        t.close_export_label_dataset(w, cx);

        if let Some(jobs) = t.label.jobs.ready_mut() {
            jobs.retain(|j| j.id != JOB);
        }
        t.navigate(Route::LabelJobs, w, cx);
        assert_eq!(t.route, Route::LabelJobs);
    });
}

#[test]
fn playtest_r11_wheel_scroll_stage_stability_and_conflict_banner() {
    for (w, ht) in [(1280., 800.), (1200., 800.), (1120., 780.), (960., 620.)] {
        let (_, mut h) = open_job(w, ht, Mode::Dark);
        let y0 = h.read(|t| {
            assert!(!t.label.editor.is_dirty());
            stage_xy(t).2
        });
        h.notify_settle(|t, _| {
            t.label.editor.add_box(mk_box(0, 12., 12., 52., 52.));
        });
        let y1 = h.read(|t| {
            assert!(t.label.editor.is_dirty());
            stage_xy(t).2
        });
        assert!((y0 - y1).abs() < 0.5, "{w}x{ht}: {y0} -> {y1}");
    }

    // Focus transfers between disabled and enabled Save handle across redo/undo.
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    h.notify_settle(|t, _| {
        t.label.editor.add_box(mk_box(0, 10., 10., 50., 50.));
    });
    h.press("ctrl-z");
    h.focus("label-save-disabled");
    assert!(h.read(|t| !t.label.editor.is_dirty()) && h.is_focused("label-save-disabled"));
    h.press("ctrl-shift-z");
    assert!(h.read(|t| t.label.editor.is_dirty()) && h.is_focused("label-save"));
    h.press("ctrl-z");
    assert!(h.read(|t| !t.label.editor.is_dirty()) && h.is_focused("label-save-disabled"));

    // At 960x620: NaN ignored, wheel down at 1x scrolls page, wheel up zooms without scrolling, wheel down returns to 1x.
    let (_, mut h) = open_job(960., 620., Mode::Dark);
    let (cx, cy, y0) = h.read(|t| {
        assert!((t.label.zoom - 1.0).abs() < 1e-4);
        stage_xy(t)
    });
    h.wheel(cx, cy, f32::NAN);
    h.settle();
    assert!(h.read(|t| (t.label.zoom - 1.0).abs() < 1e-4));

    h.wheel(cx, cy, -120.);
    h.settle();
    let (cx2, cy2, y_pre_zoom) = h.read(|t| {
        assert!((t.label.zoom - 1.0).abs() < 1e-4 && stage_xy(t).2 < y0 - 1.0);
        stage_xy(t)
    });
    h.wheel(cx2, cy2, 120.);
    h.settle();
    assert!(h.read(|t| t.label.zoom > 1.05 && (stage_xy(t).2 - y_pre_zoom).abs() < 0.5));
    h.wheel(cx2, cy2, -240.);
    h.settle();
    assert!(h.read(|t| (t.label.zoom - 1.0).abs() < 1e-4 && (stage_xy(t).2 - y_pre_zoom).abs() < 0.5));

    // Conflict banner wraps within viewport and Enter on Load server boxes clears conflict.
    for (w, ht) in [(1280., 800.), (960., 620.)] {
        let (_, mut s) = open_job(w, ht, Mode::Dark);
        let y_no = s.read(|t| stage_xy(t).2);
        s.notify_settle(|t, _| {
            t.label.editor.add_box(mk_box(0, 8., 8., 40., 40.));
            t.label.editor.changed_elsewhere = true;
        });
        s.focus("label-load-server");
        s.assert_keys(&["label-overwrite-edits"]);
        assert!(s.is_focused("label-load-server") && s.read(|t| stage_xy(t).2) > y_no + 30.0);
        assert!(quads_in(s.scene(), |_| true).iter().all(|q| sp(q.bounds.right()) <= w + 2.0));
        s.press("enter");
        s.settle();
        s.read(|t| assert!(!t.label.editor.changed_elsewhere && !t.label.editor.is_dirty()));
    }
}

#[test]
fn labeling_box_move_resize_pointer_drag_hotkey_and_hidden_guards() {
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let im = pick_labeled(&mut h);
    let (img_id, orig_box) = (im.id, im.boxes[0]);

    let run_xform = |h: &mut AppHarness, d0: (f32, f32), d1: (f32, f32), kind: TransformKind| {
        h.drive(|t, _, cx| {
            let (b, p0, p1) = stage_pts(t, d0, d1);
            let im = t.ensure_label_editor_synced(JOB, &img_id).unwrap();
            let dims = (im.width.max(1) as f32, im.height.max(1) as f32);
            let img_p0 = to_image(b, dims, Fit::Contain, t.label.zoom, t.label.pan, p0);
            assert!(t.label.editor.begin_transform(0, img_p0, (f32::from(p0.x), f32::from(p0.y)), kind));
            t.update_label_box_transform(p1, cx);
            assert!(t.label.editor.preview_transform(dims.0, dims.1).is_some());
            t.finish_label_box_transform(cx);
            assert!(
                t.label.editor.is_dirty_for(JOB, &img_id)
                    && t.label.selected_box.as_ref().map(|s| s.revision.clone())
                        == Some(t.label.editor.draft_revision())
            );
            t.label.editor.draft[0]
        })
    };
    let moved = run_xform(&mut h, (100., 100.), (130., 120.), TransformKind::Move);
    let resized = run_xform(&mut h, (130., 120.), (180., 170.), TransformKind::Resize(ResizeHandle::Se));
    assert!(moved != orig_box && resized != moved);

    h.press("ctrl-z");
    assert_eq!(h.read(|t| t.label.editor.draft[0]), moved);
    h.press("ctrl-z");
    h.read(|t| assert!(t.label.editor.draft[0] == orig_box && !t.label.editor.is_dirty()));
    h.press("ctrl-y");
    assert_eq!(h.read(|t| t.label.editor.draft[0]), moved);

    // Numeric 1-9 hotkeys ignored while TextInput is focused, work once closed.
    h.drive_settle(|t, w, cx| {
        t.label.editor.draw_class = 0;
        let job = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&job, w, cx);
        let fh = t.label.export_ds.as_ref().unwrap().name.read(cx).focus_handle(cx);
        w.focus(&fh);
    });
    h.press("2");
    h.drive_settle(|t, w, cx| {
        assert_eq!(t.label.editor.draw_class, 0);
        t.close_export_label_dataset(w, cx);
    });
    h.press("2");
    assert_eq!(h.read(|t| t.label.editor.draw_class), 1);

    // Pointer drag Move -> Delete mid-drag -> hidden boxes guard -> SSE sync cancels transform.
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let (box_a, box_b) = (mk_box(0, 60., 60., 180., 180.), mk_box(1, 300., 120., 440., 260.));
    let img_id = h.drive_settle(|t, _, cx| {
        let Load::Ready(all) = t.label.images.get_mut(JOB).unwrap() else { panic!("not loaded") };
        let im = all.iter_mut().find(|i| i.status == LabelImageStatus::Labeled).unwrap();
        im.boxes = vec![box_a, box_b];
        let id = im.id.clone();
        t.select_label_image(id.clone(), cx);
        t.ensure_label_editor_synced(JOB, &id);
        t.label.selected_box = None;
        cx.notify();
        id
    });
    let ((ax, ay), (bx, by)) = h.read(|t| {
        let b = t.label.stage_view.get().expect("stage bounds");
        let im = label_img(t, &img_id);
        let dims = (im.width.max(1) as f32, im.height.max(1) as f32);
        let r = image_rect(b, dims.0, dims.1, Fit::Contain, t.label.zoom, t.label.pan);
        let (sx, sy) = (f32::from(r.size.width) / dims.0, f32::from(r.size.height) / dims.1);
        let a = (
            f32::from(r.left()) + (box_a.x1 + box_a.x2) * 0.5 * sx,
            f32::from(r.top()) + (box_a.y1 + box_a.y2) * 0.5 * sy,
        );
        assert!(b.contains(&point(px(a.0), px(a.1))));
        (a, (f32::from(r.left()) + box_b.x2 * sx, f32::from(r.top()) + box_b.y2 * sy))
    });

    h.mouse_down(ax, ay, 1);
    h.frame();
    h.mouse_move(ax + 40., ay + 30., true);
    h.frame();
    assert!(h.read(|t| t.label.editor.transforming.is_some()));
    h.press("delete");
    h.mouse_up(ax + 40., ay + 30., 1);
    h.frame();
    h.read(|t| assert!(t.label.editor.draft == vec![box_b] && t.label.editor.transforming.is_none()));

    h.notify_settle(|t, _| {
        t.label.selected_box = Some(SelectedBox {
            image_id: img_id.clone(),
            index: 0,
            revision: t.label.editor.draft_revision(),
        });
    });
    h.press("b");
    assert!(!h.read(|t| t.label.show_boxes));
    h.mouse_down(bx, by, 1);
    h.frame();
    assert!(h.read(|t| t.label.editor.transforming.is_none()));
    h.mouse_up(bx + 30., by + 30., 1);
    h.frame();
    assert_eq!(h.read(|t| t.label.editor.draft[0]), box_b);

    h.drive(|t, _, _| {
        (t.label.editor.base, t.label.editor.draft) = (vec![box_b], vec![box_b]);
        assert!(t.label.editor.begin_transform(0, (350., 180.), (350., 180.), TransformKind::Move));
        let mut sse_img = label_img(t, &img_id).clone();
        sse_img.boxes = vec![box_a];
        t.label.editor.sync_image(JOB, &sse_img, 3, false);
        assert!(t.label.editor.transforming.is_none() && t.label.editor.draft == vec![box_a]);
    });
}
