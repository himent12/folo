//! Interactive bounding-box editing in Agent Labeling: draw, move/resize, relabel, delete,
//! undo/redo, unsaved switch & route-exit guards, 409 conflicts, wheel zoom, stage stability,
//! and sequence accelerators (`U`, `Ctrl+D`, `P`) with save-time guards.

use std::sync::Arc;

use folo_ui::{Bounds, Focusable, Pixels, Point, point, px};

use super::test_helpers::{AppHarness, mk_box, mock, quads_in, sp};
use super::{FoloApp, Route};
use crate::api::mock::MockBackend;
use crate::api::{Backend, LabelImage, LabelImageStatus, LabelSource, UpdateLabelImage, label_box_revision};
use crate::label::{
    EditTool, LabelImageFilter, PendingImageSwitch, ResizeHandle, SelectedBox, TransformKind,
};
use crate::theme::Mode;
use crate::viz::{Fit, image_rect, to_image};

const JOB: &str = "lb_4f10";

fn open_job(w: f32, h: f32, mode: Mode) -> (Arc<MockBackend>, AppHarness) {
    let api = mock();
    let mut harness = AppHarness::open_api_keys(api.clone(), w, h, mode);
    harness.nav(Route::LabelJob(JOB.into()));
    (api, harness)
}
fn pick_labeled(h: &mut AppHarness) -> LabelImage {
    h.drive_settle(|t, _, cx| {
        let im = t
            .label_imgs(JOB)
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
fn stage_pts(t: &FoloApp, d0: (f32, f32), d1: (f32, f32)) -> (Bounds<Pixels>, Point<Pixels>, Point<Pixels>) {
    let b = t.label.stage_view.get().expect("stage bounds");
    (
        b,
        point(b.origin.x + px(d0.0), b.origin.y + px(d0.1)),
        point(b.origin.x + px(d1.0), b.origin.y + px(d1.1)),
    )
}
fn add_draft_box(t: &mut FoloApp, x1: f32, y1: f32, x2: f32, y2: f32) {
    t.label.editor.add_box(mk_box(0, x1, y1, x2, y2));
}
fn select_box(t: &mut FoloApp, img_id: &str, index: usize, rev: String) {
    t.label.selected_box = Some(SelectedBox { image_id: img_id.into(), index, revision: rev });
}
fn wheel_settle(h: &mut AppHarness, x: f32, y: f32, dy: f32) {
    h.wheel(x, y, dy);
    h.settle();
}

fn repeat_key(h: &mut AppHarness, key: &str) {
    use folo_ui::{KeyDownEvent, Keystroke, PlatformInput};
    h.app.simulate_input(
        h.window.into(),
        PlatformInput::KeyDown(KeyDownEvent { keystroke: Keystroke::parse(key).unwrap(), is_held: true }),
    );
    h.settle();
}

#[test]
#[cfg(windows)]
fn accessibility_class_actions_belong_to_one_selected_box() {
    let (_, mut h) = open_job(1280., 900., Mode::Dark);
    let im = pick_labeled(&mut h);
    h.drive_settle(|t, _, _| {
        let n = t.label.editor.draft.len();
        add_draft_box(t, 0., 0., 30., 30.);
        add_draft_box(t, 40., 40., 70., 70.);
        let revision = t.label.editor.draft_revision();
        select_box(t, &im.id, n, revision.clone());
        let first = t.control_scope();
        select_box(t, &im.id, n + 1, revision);
        assert_ne!(first, t.control_scope());
    });
}

#[test]
fn canvas_box_keys_are_scoped_and_group_auto_repeat() {
    let (_, mut h) = open_job(960., 620., Mode::Dark);
    let im = pick_labeled(&mut h);
    let n = im.boxes.len();
    h.press_all(&["2", "b"]);
    h.activate_settle("label-add-box");
    assert!(h.is_focused("label-stage"));
    let orig = h.read(|t| {
        let ed = &t.label.editor;
        assert!(t.label.show_boxes && ed.is_dirty() && ed.draft.len() == n + 1);
        assert_eq!(t.label.selected_box.as_ref().unwrap().index, n);
        assert_eq!(ed.draft[n].class, 1);
        ed.draft[n]
    });
    repeat_key(&mut h, "n");
    h.key_down("right");
    repeat_key(&mut h, "right");
    repeat_key(&mut h, "right");
    h.press_all(&["shift-up", "ctrl-left", "ctrl-shift-down"]);
    h.read(|t| {
        let ed = &t.label.editor;
        assert_eq!(ed.draft.len(), n + 1);
        assert_eq!(ed.undo.len(), 5);
        assert_eq!(ed.draft[n], mk_box(1, orig.x1 + 3., orig.y1 - 10., orig.x2 + 2., orig.y2));
        assert_eq!(t.label.selected_box.as_ref().unwrap().revision, ed.draft_revision());
    });
    h.press_all(&["ctrl-z", "ctrl-z", "ctrl-z", "ctrl-z"]);
    h.check_eq(|t| t.label.editor.draft[n], orig);
    h.press("[");
    h.check_eq(|t| t.label.selected_box.as_ref().unwrap().index, n);
    h.press("]");
    h.check_eq(|t| t.label.selected_box.as_ref().unwrap().index, 0);
    h.press_all(&["escape", "right"]);
    h.check_eq(|t| t.label.editor.pending_switch.clone(), Some(PendingImageSwitch::Step(1)));
    h.press_all(&["n", "left", "a"]);
    h.check(|t| {
        t.label.editor.pending_switch == Some(PendingImageSwitch::Step(1)) && t.label.editor.draft[n] == orig
    });
    h.press_all(&["escape", "ctrl-z"]);
    h.activate_settle("label-box-0");
    assert!(h.is_focused("label-stage"));
    h.press("n");
    h.check_eq(|t| t.label.editor.draft.len(), n + 1);
    h.press("alt-left");
    h.check(|t| t.label.editor.pending_switch == Some(PendingImageSwitch::Back));
}

#[test]
fn unavailable_pixels_block_approval_and_edits_until_retry_for_this_frame() {
    use crate::store::ImgKind;
    let (_, mut h) = open_job(960., 620., Mode::Dark);
    let im = pick_labeled(&mut h);
    h.activate_settle("label-unreview");
    let block = |h: &mut AppHarness| {
        h.notify_settle(|t, _| {
            t.store.images_px.clear();
            for kind in [ImgKind::Full, ImgKind::Thumb] {
                let key = crate::label::label_img_key(JOB, &im.id, kind);
                t.store.images_px.begin(&key);
                t.store.images_px.finish(key, None);
            }
        });
        assert!(h.is_mounted("label-retry-image"));
        assert!(h.is_mounted("label-approve-disabled"));
        assert!(h.is_mounted("label-add-box-disabled"));
    };
    let seq = h.read(|t| t.label.mutating_seq);
    block(&mut h);
    h.press_settle("a");
    h.drive_settle(|t, _, cx| t.approve_label_image(JOB, &im.id, cx));
    h.check(|t| t.label.mutating_seq == seq && !t.label_img(JOB, &im.id).reviewed);
    h.activate_settle("label-retry-image");
    h.check(|t| t.label_pixels_ready(JOB, &im.id));
    h.activate_settle("label-add-box");
    let draft = h.read(|t| t.label.editor.draft.clone());
    assert_eq!(draft.len(), im.boxes.len() + 1);
    block(&mut h);
    h.press_all(&["n", "ctrl-z", "delete", "ctrl-d", "ctrl-s", "a"]);
    h.drive_settle(|t, _, cx| t.save_label_edits(JOB, &im.id, true, cx));
    h.check(|t| t.label.mutating_seq == seq && t.label.editor.draft == draft);
    h.activate_settle("label-retry-image");
    h.check(|t| t.label.editor.is_dirty() && t.label.editor.draft == draft);
    h.press_settle("a");
    h.check(|t| t.label_img(JOB, &im.id).reviewed && t.label_img(JOB, &im.id).boxes == draft);
}

#[test]
fn keyboard_edit_guards_and_review_status_preserve_the_original_boxes() {
    let (_, mut h) = open_job(1200., 800., Mode::Light);
    let im = pick_labeled(&mut h);
    assert!(im.reviewed);
    let seq = h.read(|t| t.label.mutating_seq);
    h.activate_settle("label-approve");
    let next = h.read(|t| t.label.selected_image.clone());
    repeat_key(&mut h, "enter");
    repeat_key(&mut h, "a");
    h.check_eq(|t| t.label.selected_image.clone(), next);
    h.check(|t| t.label.mutating_seq == seq && t.label.selected_image.as_deref() != Some(&im.id));
    h.press_settle("left");
    h.activate_settle("label-unreview");
    h.read(|t| {
        let after = t.label_img(JOB, &im.id);
        assert!(!after.reviewed && after.boxes == im.boxes && after.source == im.source);
    });
    h.press_settle("a");
    h.check(|t| t.label_img(JOB, &im.id).reviewed);
    h.press_settle("left");
    h.activate_settle("label-add-box");
    let draft = h.read(|t| t.label.editor.draft.clone());
    assert!(h.is_mounted("label-unreview-disabled"));
    h.drive_settle(|t, _, cx| t.mark_label_not_reviewed(JOB, &im.id, cx));
    h.check(|t| t.label_img(JOB, &im.id).reviewed && t.label.editor.is_dirty());
    for block in ["busy", "locked", "conflict", "menu"] {
        h.notify_settle(|t, _| {
            t.label.mutating = block == "busy";
            t.label_imgs_mut(JOB)[0].status =
                if block == "locked" { LabelImageStatus::Labeling } else { im.status };
            t.label.editor.changed_elsewhere = block == "conflict";
            t.menu_open = (block == "menu").then_some("label-shortcuts");
        });
        if block != "menu" {
            assert!(h.is_mounted("label-add-box-disabled") && h.is_mounted("label-approve-disabled"));
        }
        h.press_all(&["n", "right", "ctrl-down", "a"]);
        h.check(|t| t.label.editor.draft == draft && t.label.editor.pending_switch.is_none());
    }
    h.press("escape");
    h.activate_settle("label-approve");
    h.check(|t| {
        t.label_img(JOB, &im.id).boxes == draft
            && t.label_img(JOB, &im.id).reviewed
            && t.label.selected_image.as_deref() != Some(&im.id)
    });
}

#[test]
fn compact_label_actions_fit_the_review_panel_with_and_without_edits() {
    let mut h = AppHarness::open_fonts(960., 620.);
    h.app.update(super::bind_keys);
    h.nav(Route::LabelJob(JOB.into()));
    h.notify_settle(|t, _| t.kb = true);
    for width in [960., 1120., 1200., 1240., 1280., 1680.] {
        h.resize(width, 620.);
        h.settle();
        let right = h.read(|t| f32::from(t.label.stage_view.get().unwrap().right()) + 12. + 216.);
        for key in ["label-unreview", "label-approve", "label-add-box", "label-save", "label-approve"] {
            h.focus(key);
            let theme = h.drive(|_, _, cx| crate::theme::theme(cx));
            let rings = quads_in(h.scene(), |q| {
                (q.border_color == theme.focus || q.border_color == theme.text_primary)
                    && sp(q.border_widths.top) >= 2.
                    && sp(q.bounds.size.width) > 40.
            });
            let r = rings.first().unwrap_or_else(|| panic!("missing ring at {width} for {key}")).bounds;
            assert!(sp(r.right()) <= right + 5. && sp(r.bottom()) < 620., "{width} {key}: {r:?}");
            assert_eq!(
                rings.iter().filter(|q| q.bounds == r).fold(rings[0].clip, |u, q| u.union(&q.clip)),
                r
            );
            if key == "label-add-box" {
                h.press_settle("enter");
            }
        }
        h.press_settle("ctrl-z");
    }
}

#[test]
fn compact_review_keeps_the_stage_visible_and_filter_and_shortcuts_operable() {
    let (_, mut h) = open_job(960., 620., Mode::Light);
    h.read(|t| {
        let stage = t.label.stage_view.get().unwrap();
        assert!(stage.size.width >= px(560.) && stage.bottom() < t.page_scroll.bounds().bottom());
    });
    h.activate_settle("label-shortcuts");
    h.check_eq(|t| t.menu_open, Some("label-shortcuts"));
    h.press_settle("escape");
    assert!(h.is_focused("label-shortcuts"));
    h.check_eq(|t| t.menu_open, None);
    assert!(h.read(|t| t.label.boxes_scroll.bounds().size.height >= px(4. * 30. + 3. * 2. + 12.)));
    h.activate_settle("label-class-picker");
    h.press_all(&["home", "down", "enter"]);
    h.check_eq(|t| t.label.editor.draw_class, 1);
    h.activate_settle("label-filter-class");
    h.press_all(&["down", "enter"]);
    h.check_eq(|t| t.label.class_filter, Some(0));
    h.activate_settle("label-filter-class");
    h.press_all(&["home", "enter"]);
    h.check_eq(|t| t.label.class_filter, None);
    h.activate_settle("label-jump-agent");
    assert!(h.is_focused("label-jump-review"));
    h.check(|t| t.page_scroll.offset().y < px(-100.));
    h.press_settle("enter");
    assert!(h.is_focused("label-jump-agent"));
    h.check_eq(|t| t.page_scroll.offset().y, px(0.));
}

#[test]
fn interactive_draw_relabel_delete_undo_redo_discard_and_save_end_to_end() {
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let im = pick_labeled(&mut h);
    let (img_id, orig_len) = (im.id, im.boxes.len());

    h.press("d");
    h.check_eq(|t| t.label.editor.tool, EditTool::Draw);
    h.press("2");
    h.check_eq(|t| t.label.editor.draw_class, 1);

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
        let e = &t.label.editor;
        let d = e.draft.last().unwrap();
        assert!(e.is_dirty_for(JOB, &img_id) && e.draft.len() == orig_len + 1 && d.class == 1);
        assert!(
            d.x2 > d.x1 && d.y2 > d.y1 && t.label.selected_box.as_ref().map(|s| s.index) == Some(orig_len)
        );
    });

    h.press("1");
    h.check_eq(|t| t.label.editor.draft.last().unwrap().class, 0);
    h.press("backspace");
    h.check(|t| {
        let e = &t.label.editor;
        e.draft.len() == orig_len && !e.is_dirty_for(JOB, &img_id) && e.can_undo()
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
            let e = &t.label.editor;
            assert_eq!((e.draft.len(), e.is_dirty_for(JOB, &img_id)), (len, dirty));
            if let Some(c) = cls {
                assert_eq!(e.draft.last().unwrap().class, c);
            }
        });
    }
    h.drive(|t, _, cx| {
        t.discard_label_edits(JOB, &img_id, cx);
        assert!(t.label.editor.draft.len() == orig_len && !t.label.editor.is_dirty_for(JOB, &img_id));
    });
    h.press("ctrl-z");
    h.check_eq(|t| t.label.editor.draft.len(), orig_len + 1);

    h.press_settle("ctrl-s");
    h.read(|t| {
        let saved = t.label_img(JOB, &img_id);
        assert!(!t.label.editor.is_dirty_for(JOB, &img_id) && t.label.editor.can_undo());
        assert_eq!((saved.boxes.len(), saved.source), (orig_len + 1, Some(LabelSource::Manual)));
    });
    h.check_eq(|t| t.label.editor.tool, EditTool::Draw);
    h.press("escape");
    h.check_eq(|t| (t.label.editor.tool, t.route.clone()), (EditTool::Select, Route::LabelJob(JOB.into())));
}

#[test]
fn unsaved_switch_guard_conflict_recovery_route_exit_sse_eviction_and_many_classes() {
    let (api, mut h) = open_job(1120., 780., Mode::Light);
    let (first_id, second_id, orig_len) = h.drive_settle(|t, _, cx| {
        let all = t.label_imgs(JOB);
        let im0 = all.iter().find(|i| !i.boxes.is_empty()).unwrap();
        let im1 = all.iter().find(|i| i.id != im0.id).unwrap();
        let out = (im0.id.clone(), im1.id.clone(), im0.boxes.len());
        t.select_label_image(out.0.clone(), cx);
        out
    });

    h.drive_settle(|t, _, cx| {
        let rev = label_box_revision(&t.ensure_label_editor_synced(JOB, &first_id).unwrap().boxes);
        select_box(t, &first_id, 0, rev);
        t.delete_selected_label_box(JOB, &first_id, cx);
    });
    h.press("right");
    h.check(|t| {
        t.label.selected_image.as_deref() == Some(first_id.as_str())
            && t.label.editor.pending_switch == Some(PendingImageSwitch::Step(1))
    });
    h.press("escape");
    h.check(|t| t.label.editor.pending_switch.is_none() && t.route == Route::LabelJob(JOB.into()));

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
        select_box(t, &first_id, 0, label_box_revision(&im.boxes));
        t.delete_selected_label_box(JOB, &first_id, cx);
        let mut server_boxes = im.boxes.clone();
        server_boxes.push(mk_box(0, 5., 5., 45., 45.));
        let upd = UpdateLabelImage { boxes: Some(server_boxes), reviewed: Some(false), expect: None };
        api.update_label_image(JOB, &first_id, &upd).unwrap();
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
    h.check(|t| {
        t.label.review_error.is_none()
            && !t.label.editor.is_dirty_for(JOB, &first_id)
            && t.label_img(JOB, &first_id).boxes.len() == orig_len - 1
    });

    // Save & continue flow + dark/light active-edit viewport renders.
    h.drive_settle(|t, _, cx| {
        add_draft_box(t, 12., 12., 60., 60.);
        t.request_select_label_image(second_id.clone(), cx);
        assert_eq!(t.label.editor.pending_switch, Some(PendingImageSwitch::SelectImage(second_id.clone())));
        t.resolve_pending_label_switch(JOB, true, cx);
    });
    h.check_eq(|t| t.label.selected_image.clone(), Some(second_id));
    for (w, ht, mode) in [(1280., 800., Mode::Dark), (1120., 780., Mode::Light)] {
        let (_, mut s) = open_job(w, ht, mode);
        s.notify_settle(|t, _| {
            t.label.editor.tool = EditTool::Draw;
            add_draft_box(t, 10., 10., 50., 50.);
        });
    }

    // Route exit guard, SSE filter eviction, dirty delete, >9-class Select picker, close & export guards.
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    h.drive_settle(|t, w, cx| {
        add_draft_box(t, 8., 8., 48., 48.);
        assert!(t.label.editor.is_dirty());
        t.navigate(Route::Overview, w, cx);
        assert_eq!(t.route, Route::LabelJob(JOB.into()));
        assert_eq!(t.label.editor.pending_switch, Some(PendingImageSwitch::Navigate(Route::Overview)));
        t.back(w, cx);
        assert_eq!(t.route, Route::LabelJob(JOB.into()));
        assert_eq!(t.label.editor.pending_switch, Some(PendingImageSwitch::Back));
        t.resolve_pending_label_switch(JOB, false, cx);
    });
    h.check_eq(|t| t.route.clone(), Route::Overview);

    h.nav(Route::LabelJob(JOB.into()));
    let dirty_id = h.drive_settle(|t, _, cx| {
        t.label.img_filter = LabelImageFilter::ToReview;
        t.reconcile_selected_label_image(JOB);
        let id = t.label.selected_image.clone().expect("unreviewed image");
        let _ = t.ensure_label_editor_synced(JOB, &id);
        add_draft_box(t, 15., 15., 55., 55.);
        if let Some(im) = t.label_imgs_mut(JOB).iter_mut().find(|i| i.id == id) {
            im.reviewed = true;
        }
        t.reconcile_selected_label_image(JOB);
        cx.notify();
        id
    });
    h.check(|t| {
        t.label.selected_image.as_deref() == Some(dirty_id.as_str())
            && t.label.editor.is_dirty_for(JOB, &dirty_id)
    });
    h.drive_settle(|t, _, cx| t.delete_label_image(JOB, &dirty_id, cx));
    h.check(|t| !t.label.editor.is_dirty() && t.label.editor.image_id.as_deref() != Some(dirty_id.as_str()));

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
        add_draft_box(t, 6., 6., 40., 40.);
        t.label.editor.changed_elsewhere = true;
        t.discard_label_edits(JOB, &img_id, cx);
        assert!(!t.label.editor.can_undo());

        add_draft_box(t, 6., 6., 40., 40.);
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
        h.notify_settle(|t, _| add_draft_box(t, 12., 12., 52., 52.));
        let y1 = h.read(|t| {
            assert!(t.label.editor.is_dirty());
            stage_xy(t).2
        });
        assert!((y0 - y1).abs() < 0.5, "{w}x{ht}: {y0} -> {y1}");
    }

    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    h.notify_settle(|t, _| add_draft_box(t, 10., 10., 50., 50.));
    h.press("ctrl-z");
    h.focus("label-save-disabled");
    assert!(h.read(|t| !t.label.editor.is_dirty()) && h.is_focused("label-save-disabled"));
    h.press("ctrl-shift-z");
    assert!(h.read(|t| t.label.editor.is_dirty()) && h.is_focused("label-save"));
    h.press("ctrl-z");
    assert!(h.read(|t| !t.label.editor.is_dirty()) && h.is_focused("label-save-disabled"));

    let (_, mut h) = open_job(960., 620., Mode::Dark);
    let (cx, cy, y0) = h.read(|t| {
        assert!((t.label.zoom - 1.0).abs() < 1e-4);
        stage_xy(t)
    });
    wheel_settle(&mut h, cx, cy, f32::NAN);
    h.check(|t| (t.label.zoom - 1.0).abs() < 1e-4);
    wheel_settle(&mut h, cx, cy, -120.);
    let (cx2, cy2, y_pre_zoom) = h.read(|t| {
        assert!((t.label.zoom - 1.0).abs() < 1e-4 && stage_xy(t).2 < y0 - 1.0);
        stage_xy(t)
    });
    wheel_settle(&mut h, cx2, cy2, 120.);
    h.check(|t| t.label.zoom > 1.05 && (stage_xy(t).2 - y_pre_zoom).abs() < 0.5);
    wheel_settle(&mut h, cx2, cy2, -240.);
    h.check(|t| (t.label.zoom - 1.0).abs() < 1e-4 && (stage_xy(t).2 - y_pre_zoom).abs() < 0.5);

    for (w, ht) in [(1280., 800.), (960., 620.)] {
        let (_, mut s) = open_job(w, ht, Mode::Dark);
        let y_no = s.read(|t| stage_xy(t).2);
        s.notify_settle(|t, _| {
            add_draft_box(t, 8., 8., 40., 40.);
            t.label.editor.changed_elsewhere = true;
        });
        s.focus("label-load-server");
        s.assert_keys(&["label-overwrite-edits"]);
        assert!(s.is_focused("label-load-server") && s.read(|t| stage_xy(t).2) > y_no + 30.0);
        assert!(quads_in(s.scene(), |_| true).iter().all(|q| sp(q.bounds.right()) <= w + 2.0));
        s.press_settle("enter");
        s.check(|t| !t.label.editor.changed_elsewhere && !t.label.editor.is_dirty());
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
            assert!(t.label.editor.is_dirty_for(JOB, &img_id));
            assert_eq!(
                t.label.selected_box.as_ref().map(|s| s.revision.clone()),
                Some(t.label.editor.draft_revision())
            );
            t.label.editor.draft[0]
        })
    };
    let moved = run_xform(&mut h, (100., 100.), (130., 120.), TransformKind::Move);
    let resized = run_xform(&mut h, (130., 120.), (180., 170.), TransformKind::Resize(ResizeHandle::Se));
    assert!(moved != orig_box && resized != moved);

    h.press("ctrl-z");
    h.check_eq(|t| t.label.editor.draft[0], moved);
    h.press("ctrl-z");
    h.check(|t| t.label.editor.draft[0] == orig_box && !t.label.editor.is_dirty());
    h.press("ctrl-y");
    h.check_eq(|t| t.label.editor.draft[0], moved);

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
    h.check_eq(|t| t.label.editor.draw_class, 1);

    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let (box_a, box_b) = (mk_box(0, 60., 60., 180., 180.), mk_box(1, 300., 120., 440., 260.));
    let img_id = h.drive_settle(|t, _, cx| {
        let im = t.label_imgs_mut(JOB).iter_mut().find(|i| i.status == LabelImageStatus::Labeled).unwrap();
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
        let im = t.label_img(JOB, &img_id);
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

    h.drag((ax, ay), (ax + 40., ay + 30.));
    h.check(|t| t.label.editor.transforming.is_some());
    h.press("delete");
    h.mouse_up(ax + 40., ay + 30., 1);
    h.frame();
    h.check(|t| t.label.editor.draft == vec![box_b] && t.label.editor.transforming.is_none());

    h.notify_settle(|t, _| select_box(t, &img_id, 0, t.label.editor.draft_revision()));
    h.press("b");
    h.check(|t| !t.label.show_boxes);
    h.mouse_down(bx, by, 1);
    h.frame();
    h.check(|t| t.label.editor.transforming.is_none());
    h.mouse_up(bx + 30., by + 30., 1);
    h.frame();
    h.check_eq(|t| t.label.editor.draft[0], box_b);

    h.drive(|t, _, _| {
        (t.label.editor.base, t.label.editor.draft) = (vec![box_b], vec![box_b]);
        assert!(t.label.editor.begin_transform(0, (350., 180.), (350., 180.), TransformKind::Move));
        let mut sse_img = t.label_img(JOB, &img_id).clone();
        sse_img.boxes = vec![box_a];
        t.label.editor.sync_image(JOB, &sse_img, 3, false);
        assert!(t.label.editor.transforming.is_none() && t.label.editor.draft == vec![box_a]);
    });
}

#[test]
fn labeling_sequence_accelerators_and_next_unlabeled_save_guards() {
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let (id0, id1) = h.drive_settle(|t, _, cx| {
        let list = t.label_imgs_mut(JOB);
        assert!(list.len() >= 3);
        (list[0].status, list[0].width, list[0].height) = (LabelImageStatus::Labeled, 640, 480);
        list[0].boxes = vec![mk_box(0, 50., 60., 150., 160.), mk_box(1, 540., 390., 635., 475.)];
        (list[1].status, list[1].width, list[1].height) = (LabelImageStatus::Pending, 1280, 960);
        list[1].boxes.clear();
        for im in &mut list[2..] {
            (im.status, im.boxes) = (LabelImageStatus::Labeled, Vec::new());
        }
        let ids = (list[0].id.clone(), list[1].id.clone());
        t.select_label_image(ids.0.clone(), cx);
        ids
    });

    h.press("p");
    assert!(!h.read(|t| t.label.editor.is_dirty()) && h.last_toast().as_deref() == Some("No previous frame"));

    h.notify_settle(|t, _| select_box(t, &id0, 1, t.label.editor.draft_revision()));
    h.press("ctrl-d");
    h.read(|t| {
        let d = t.label.editor.draft[2];
        assert!(t.label.editor.is_dirty_for(JOB, &id0) && t.label.editor.draft.len() == 3);
        assert!(d.x1 >= 0. && d.x2 <= 640. && d.y1 >= 0. && d.y2 <= 480. && d.x1 < 540. && d.y1 < 390.);
        assert_eq!(t.label.selected_box.as_ref().map(|s| s.index), Some(2));
    });
    h.assert_keys(&["label-next-unlabeled", "label-dup-box"]);

    h.press("u");
    h.check(|t| {
        t.label.selected_image.as_deref() == Some(id0.as_str())
            && t.label.editor.pending_switch
                == Some(PendingImageSwitch::JumpToImage { image_id: id1.clone(), clear_filters: false })
    });
    h.press("ctrl-z");
    h.notify_settle(|t, _| {
        assert!(!t.label.editor.is_dirty());
        t.label.img_filter = LabelImageFilter::Failed;
        t.reconcile_selected_label_image(JOB);
    });
    h.check(|t| t.label.selected_image.is_none());
    h.assert_keys(&["label-next-unlabeled"]);

    h.press("u");
    h.check_eq(
        |t| (t.label.selected_image.clone(), t.label.img_filter),
        (Some(id1.clone()), LabelImageFilter::All),
    );
    h.press("u");
    assert_eq!(h.last_toast().as_deref(), Some("Already on the only unlabeled image"));

    h.press("p");
    h.read(|t| {
        let e = &t.label.editor;
        assert!(e.is_dirty_for(JOB, &id1) && e.draft.len() == 2);
        assert_eq!((e.draft[0], e.undo.len()), (mk_box(0, 100., 120., 300., 320.), 1));
    });
    h.press("p");
    assert_eq!(
        (h.read(|t| t.label.editor.draft.len()), h.last_toast().as_deref()),
        (2, Some("Boxes already present"))
    );
    h.press("ctrl-z");
    h.check(|t| t.label.editor.draft.is_empty() && !t.label.editor.is_dirty());

    h.notify_settle(|t, _| t.label_imgs_mut(JOB)[1].status = LabelImageStatus::Labeled);
    h.press("u");
    assert_eq!(h.last_toast().as_deref(), Some("All images are labeled"));

    // Playtest r16: next-unlabeled disabled & guarded during save.
    let (_, mut h) = open_job(960., 620., Mode::Light);
    let (id1, id2) = h.drive_settle(|t, _, cx| {
        let list = t.label_imgs_mut(JOB);
        (list[0].status, list[0].boxes) = (LabelImageStatus::Labeled, vec![mk_box(0, 20., 20., 120., 120.)]);
        for im in &mut list[1..=2] {
            (im.status, im.boxes) = (LabelImageStatus::Pending, Vec::new());
        }
        let ids = (list[1].id.clone(), list[2].id.clone());
        t.select_label_image(ids.0.clone(), cx);
        ids
    });
    h.press("p");
    h.check(|t| t.label.editor.is_dirty_for(JOB, &id1));
    h.focus("label-next-unlabeled");
    h.notify_settle(|t, _| t.label.mutating = true);
    assert!(h.is_focused("label-next-unlabeled-disabled"));
    h.press("u");
    h.check_eq(
        |t| (t.label.selected_image.clone(), t.label.editor.pending_switch.clone()),
        (Some(id1), None),
    );

    h.notify_settle(|t, _| {
        t.label.mutating = false;
        t.label.editor.discard();
    });
    assert!(h.is_focused("label-next-unlabeled"));
    h.press("u");
    h.check_eq(|t| t.label.selected_image.clone(), Some(id2));

    h.drive_settle(|t, w, cx| {
        (t.label.img_filter, t.label.mutating) = (LabelImageFilter::Pending, true);
        t.focus_key("label-next-unlabeled-disabled", w, cx);
        t.label_imgs_mut(JOB).iter_mut().for_each(|im| im.status = LabelImageStatus::Labeled);
        t.reconcile_selected_label_image(JOB);
        t.label.mutating = false;
        cx.notify();
    });
    assert!(h.is_focused("label-imgs-reset"));
}
