//! Interactive bounding-box editing in Agent Labeling: draw, move/resize, relabel, delete,
//! undo/redo, unsaved switch & route-exit guards, 409 conflicts, wheel zoom, stage stability,
//! and sequence accelerators (`U`, `Ctrl+D`, `P`) with save-time guards.

use folo_ui::{Focusable, Pixels, Point, point, px};

use super::label_jobs_tests::{JOB, open_job};
use super::test_helpers::{AppHarness, assert_ring_unclipped, mk_box, quads_in, sp};
use super::{FoloApp, Route};
use crate::api::{Backend, LabelImage, LabelImageStatus, LabelSource, UpdateLabelImage, label_box_revision};
use crate::label::{
    EditTool, LabelEditor, LabelImageFilter, PendingImageSwitch, ResizeHandle, SelectedBox, TransformKind,
};
use crate::store::ImgKind;
use crate::theme::Mode;
use crate::viz::{Fit, image_rect, to_image};

fn pick_labeled(h: &mut AppHarness) -> LabelImage {
    h.act_settle(|t, cx| {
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
fn ed(t: &FoloApp) -> &LabelEditor {
    &t.label.editor
}
fn ed_mut(t: &mut FoloApp) -> &mut LabelEditor {
    &mut t.label.editor
}
fn sel_idx(t: &FoloApp) -> usize {
    t.label.selected_box.as_ref().unwrap().index
}
fn stage_xy(t: &FoloApp) -> (f32, f32, f32) {
    let b = t.label.stage_view.get().expect("stage bounds");
    (
        f32::from(b.origin.x + b.size.width * 0.5),
        f32::from(b.origin.y + b.size.height * 0.5),
        f32::from(b.origin.y),
    )
}
type StageGeom = ((f32, f32), (f32, f32), Point<Pixels>, (f32, f32));
fn stage_img(t: &mut FoloApp, img_id: &str, d0: (f32, f32), d1: (f32, f32)) -> StageGeom {
    let b = t.label.stage_view.get().expect("stage bounds");
    let (p0, p1) = (
        point(b.origin.x + px(d0.0), b.origin.y + px(d0.1)),
        point(b.origin.x + px(d1.0), b.origin.y + px(d1.1)),
    );
    let im = t.ensure_label_editor_synced(JOB, img_id).unwrap();
    let dims = (im.width.max(1) as f32, im.height.max(1) as f32);
    let ip0 = to_image(b, dims, Fit::Contain, t.label.zoom, t.label.pan, p0);
    (dims, ip0, p1, (f32::from(p0.x), f32::from(p0.y)))
}
fn add_box(t: &mut FoloApp, x1: f32, y1: f32, x2: f32, y2: f32) {
    ed_mut(t).add_box(mk_box(0, x1, y1, x2, y2));
}
fn select_box(t: &mut FoloApp, img_id: &str, index: usize, rev: String) {
    t.label.selected_box = Some(SelectedBox { image_id: img_id.into(), index, revision: rev });
}

#[test]
fn canvas_keys_pixel_blocks_review_guards_accessibility_and_compact_layout() {
    let (_, mut h) = open_job(960., 620., Mode::Dark);
    let im = pick_labeled(&mut h);
    let n = im.boxes.len();
    h.press_all(&["2", "b"]);
    h.activate_settle("label-add-box");
    h.assert_focused("label-stage");
    let orig = h.read(|t| {
        assert!(t.label.show_boxes && ed(t).is_dirty() && ed(t).draft.len() == n + 1);
        assert_eq!((sel_idx(t), ed(t).draft[n].class), (n, 1));
        ed(t).draft[n]
    });
    h.repeat_key("n");
    h.key_down("right");
    h.repeat_key("right");
    h.repeat_key("right");
    h.press_all(&["shift-up", "ctrl-left", "ctrl-shift-down"]);
    h.read(|t| {
        assert_eq!((ed(t).draft.len(), ed(t).undo.len()), (n + 1, 5));
        assert_eq!(ed(t).draft[n], mk_box(1, orig.x1 + 3., orig.y1 - 10., orig.x2 + 2., orig.y2));
        assert_eq!(t.label.selected_box.as_ref().unwrap().revision, ed(t).draft_revision());
    });
    h.press_all(&["ctrl-z", "ctrl-z", "ctrl-z", "ctrl-z"]);
    h.check_eq(|t| ed(t).draft[n], orig);
    h.check_press(&[("[", n), ("]", 0)], sel_idx);
    h.press_all(&["escape", "right"]);
    h.check_eq(|t| ed(t).pending_switch.clone(), Some(PendingImageSwitch::Step(1)));
    h.press_all(&["n", "left", "a"]);
    h.check(|t| ed(t).pending_switch == Some(PendingImageSwitch::Step(1)) && ed(t).draft[n] == orig);
    h.press_all(&["escape", "ctrl-z"]);
    h.activate_settle("label-box-0");
    h.assert_focused("label-stage");
    h.press("n");
    h.check_eq(|t| ed(t).draft.len(), n + 1);
    h.press("alt-left");
    h.check_eq(|t| ed(t).pending_switch.clone(), Some(PendingImageSwitch::Back));

    #[cfg(windows)]
    h.act_settle(|t, _| {
        ed_mut(t).pending_switch = None;
        let base = ed(t).draft.len();
        add_box(t, 0., 0., 30., 30.);
        add_box(t, 40., 40., 70., 70.);
        let rev = ed(t).draft_revision();
        select_box(t, &im.id, base, rev.clone());
        let first = t.control_scope();
        select_box(t, &im.id, base + 1, rev);
        assert_ne!(first, t.control_scope());
    });

    let (_, mut h) = open_job(960., 620., Mode::Dark);
    let im = pick_labeled(&mut h);
    h.activate_settle("label-unreview");
    let block = |h: &mut AppHarness| {
        h.mutate_settle(|t| {
            t.store.images_px.clear();
            for kind in [ImgKind::Full, ImgKind::Thumb] {
                let key = crate::label::label_img_key(JOB, &im.id, kind);
                t.store.images_px.begin(&key);
                t.store.images_px.finish(key, None);
            }
        });
        h.assert_mounted(&["label-retry-image", "label-approve-disabled", "label-add-box-disabled"]);
    };
    let seq = h.read(|t| t.label.mutating_seq);
    block(&mut h);
    h.press_settle("a");
    h.act_settle(|t, cx| t.approve_label_image(JOB, &im.id, cx));
    h.check(|t| t.label.mutating_seq == seq && !t.label_img(JOB, &im.id).reviewed);
    h.activate_settle("label-retry-image");
    h.check(|t| t.label_pixels_ready(JOB, &im.id));
    h.activate_settle("label-add-box");
    let draft = h.read(|t| ed(t).draft.clone());
    assert_eq!(draft.len(), im.boxes.len() + 1);
    block(&mut h);
    h.press_all(&["n", "ctrl-z", "delete", "ctrl-d", "ctrl-s", "a"]);
    h.act_settle(|t, cx| t.save_label_edits(JOB, &im.id, true, cx));
    h.check(|t| t.label.mutating_seq == seq && ed(t).draft == draft);
    h.activate_settle("label-retry-image");
    h.check(|t| ed(t).is_dirty() && ed(t).draft == draft);
    h.press_settle("a");
    h.check(|t| t.label_img(JOB, &im.id).reviewed && t.label_img(JOB, &im.id).boxes == draft);

    let (_, mut h) = open_job(1200., 800., Mode::Light);
    let im = pick_labeled(&mut h);
    assert!(im.reviewed);
    let seq = h.read(|t| t.label.mutating_seq);
    h.activate_settle("label-approve");
    let next = h.read(|t| t.label.selected_image.clone());
    h.repeat_key("enter");
    h.repeat_key("a");
    h.check(|t| t.label.selected_image == next && t.label.mutating_seq == seq);
    assert_ne!(next.as_deref(), Some(im.id.as_str()));
    h.press_settle("left");
    h.activate_settle("label-unreview");
    h.read(|t| {
        let a = t.label_img(JOB, &im.id);
        assert!(!a.reviewed && a.boxes == im.boxes && a.source == im.source);
    });
    h.press_settle("a");
    h.check(|t| t.label_img(JOB, &im.id).reviewed);
    h.press_settle("left");
    h.activate_settle("label-add-box");
    let draft = h.read(|t| ed(t).draft.clone());
    h.assert_mounted(&["label-unreview-disabled"]);
    h.act_settle(|t, cx| t.mark_label_not_reviewed(JOB, &im.id, cx));
    h.check(|t| t.label_img(JOB, &im.id).reviewed && ed(t).is_dirty());
    for block in ["busy", "locked", "conflict", "menu"] {
        h.mutate_settle(|t| {
            t.label.mutating = block == "busy";
            t.label_imgs_mut(JOB)[0].status =
                if block == "locked" { LabelImageStatus::Labeling } else { im.status };
            ed_mut(t).changed_elsewhere = block == "conflict";
            t.menu_open = (block == "menu").then_some("label-shortcuts");
        });
        if block != "menu" {
            h.assert_mounted(&["label-add-box-disabled", "label-approve-disabled"]);
        }
        h.press_all(&["n", "right", "ctrl-down", "a"]);
        h.check(|t| ed(t).draft == draft && ed(t).pending_switch.is_none());
    }
    h.press("escape");
    h.activate_settle("label-approve");
    h.read(|t| {
        let saved = t.label_img(JOB, &im.id);
        assert!(saved.boxes == draft && saved.reviewed && t.label_sel() != Some(im.id.as_str()));
    });

    let mut h = AppHarness::open_fonts(960., 620.);
    h.app.update(super::bind_keys);
    h.nav(Route::LabelJob(JOB.into()));
    h.mutate_settle(|t| t.kb = true);
    let (foc_c, pri_c) = h.theme(|t| (t.focus, t.text_primary));
    for width in [960., 1120., 1200., 1240., 1280., 1680.] {
        h.resize(width, 620.);
        h.settle();
        let right = h.read(|t| f32::from(t.label.stage_view.get().unwrap().right()) + 228.);
        for key in ["label-unreview", "label-approve", "label-add-box", "label-save", "label-approve"] {
            h.focus(key);
            let rings = quads_in(h.scene(), |q| {
                (q.border_color == foc_c || q.border_color == pri_c)
                    && sp(q.border_widths.top) >= 2.
                    && sp(q.bounds.size.width) > 40.
            });
            let r = assert_ring_unclipped(&rings, false, &format!("{width} {key}"));
            assert!(sp(r.right()) <= right + 5. && sp(r.bottom()) < 620., "{width} {key}: {r:?}");
            if key == "label-add-box" {
                h.press_settle("enter");
            }
        }
        h.press_settle("ctrl-z");
    }

    let (_, mut h) = open_job(960., 620., Mode::Light);
    h.read(|t| {
        let stage = t.label.stage_view.get().unwrap();
        assert!(stage.size.width >= px(560.) && stage.bottom() < t.page_scroll.bounds().bottom());
        assert!(t.label.boxes_scroll.bounds().size.height >= px(4. * 30. + 3. * 2. + 12.));
    });
    h.activate_settle("label-shortcuts");
    h.assert_menu(Some("label-shortcuts"));
    h.press_settle("escape");
    h.assert_focused("label-shortcuts");
    h.assert_menu(None);
    h.activate_settle("label-class-picker");
    h.press_all(&["home", "down", "enter"]);
    h.check_eq(|t| ed(t).draw_class, 1);
    for (keys, want) in [(&["down", "enter"][..], Some(0)), (&["home", "enter"][..], None)] {
        h.activate_settle("label-filter-class");
        h.press_all(keys);
        h.check_eq(|t| t.label.class_filter, want);
    }
    h.activate_settle("label-jump-agent");
    h.assert_focused("label-jump-review");
    h.check(|t| t.page_scroll_y() > 100.);
    h.press_settle("enter");
    h.assert_focused("label-jump-agent");
    h.check_eq(|t| t.page_scroll_y(), 0.);
}

#[test]
fn interactive_draw_relabel_delete_undo_redo_discard_save_and_conflict_guards() {
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let im = pick_labeled(&mut h);
    let (img_id, orig_len) = (im.id, im.boxes.len());

    h.press_all(&["d", "2"]);
    h.check_eq(|t| (ed(t).tool, ed(t).draw_class), (EditTool::Draw, 1));
    h.act_settle(|t, cx| {
        let (dims, ip0, p1, s0) = stage_img(t, &img_id, (80., 60.), (210., 175.));
        ed_mut(t).begin_draw(ip0, s0, 1);
        t.update_label_box_draw(p1, cx);
        assert!(ed(t).preview_box(dims.0, dims.1).is_some());
        t.finish_label_box_draw(cx);
    });
    h.assert_keys(&["label-save", "label-discard"]);
    h.read(|t| {
        let d = ed(t).draft.last().unwrap();
        assert!(ed(t).is_dirty_for(JOB, &img_id) && ed(t).draft.len() == orig_len + 1 && d.class == 1);
        assert!(d.x2 > d.x1 && d.y2 > d.y1 && sel_idx(t) == orig_len);
    });

    h.press("1");
    h.check_eq(|t| ed(t).draft.last().unwrap().class, 0);
    h.press("backspace");
    h.check(|t| ed(t).draft.len() == orig_len && !ed(t).is_dirty_for(JOB, &img_id) && ed(t).can_undo());

    for (key, len, cls, dirty) in [
        ("ctrl-z", orig_len + 1, Some(0), true),
        ("ctrl-z", orig_len + 1, Some(1), true),
        ("ctrl-shift-z", orig_len + 1, Some(0), true),
        ("ctrl-y", orig_len, None, false),
        ("ctrl-z", orig_len + 1, Some(0), true),
    ] {
        h.press(key);
        h.read(|t| {
            assert_eq!((ed(t).draft.len(), ed(t).is_dirty_for(JOB, &img_id)), (len, dirty));
            if let Some(c) = cls {
                assert_eq!(ed(t).draft.last().unwrap().class, c);
            }
        });
    }
    h.act(|t, cx| {
        t.discard_label_edits(JOB, &img_id, cx);
        assert!(ed(t).draft.len() == orig_len && !ed(t).is_dirty_for(JOB, &img_id));
    });
    h.press("ctrl-z");
    h.check_eq(|t| ed(t).draft.len(), orig_len + 1);

    h.press_settle("ctrl-s");
    h.read(|t| {
        let s = t.label_img(JOB, &img_id);
        assert!(!ed(t).is_dirty_for(JOB, &img_id) && ed(t).can_undo());
        assert_eq!(
            (s.boxes.len(), s.source, ed(t).tool),
            (orig_len + 1, Some(LabelSource::Manual), EditTool::Draw)
        );
    });
    h.press("escape");
    h.check_eq(|t| (ed(t).tool, t.route.clone()), (EditTool::Select, Route::LabelJob(JOB.into())));

    let (api, mut h) = open_job(1120., 780., Mode::Light);
    let (first_id, second_id, orig_len) = h.act_settle(|t, cx| {
        let all = t.label_imgs(JOB);
        let im0 = all.iter().find(|i| !i.boxes.is_empty()).unwrap();
        let im1 = all.iter().find(|i| i.id != im0.id).unwrap();
        let out = (im0.id.clone(), im1.id.clone(), im0.boxes.len());
        t.select_label_image(out.0.clone(), cx);
        out
    });
    h.act_settle(|t, cx| {
        let rev = label_box_revision(&t.ensure_label_editor_synced(JOB, &first_id).unwrap().boxes);
        select_box(t, &first_id, 0, rev);
        t.delete_selected_label_box(JOB, &first_id, cx);
    });
    h.press("right");
    h.check(|t| t.label_sel() == Some(first_id.as_str()));
    h.check_eq(|t| ed(t).pending_switch.clone(), Some(PendingImageSwitch::Step(1)));
    h.press("escape");
    h.check(|t| ed(t).pending_switch.is_none() && t.route == Route::LabelJob(JOB.into()));

    h.act_settle(|t, cx| {
        t.request_label_img_filter(JOB, LabelImageFilter::ToReview, cx);
        assert_eq!(ed(t).pending_switch, Some(PendingImageSwitch::SetFilter(LabelImageFilter::ToReview)));
        t.resolve_pending_label_switch(JOB, false, cx);
    });
    h.act_settle(|t, cx| {
        assert_eq!(t.label.img_filter, LabelImageFilter::ToReview);
        t.label.img_filter = LabelImageFilter::All;
        t.select_label_image(first_id.clone(), cx);
    });

    h.act_settle(|t, cx| {
        let im = t.ensure_label_editor_synced(JOB, &first_id).unwrap();
        select_box(t, &first_id, 0, label_box_revision(&im.boxes));
        t.delete_selected_label_box(JOB, &first_id, cx);
        let mut srv = im.boxes.clone();
        srv.push(mk_box(0, 5., 5., 45., 45.));
        let upd = UpdateLabelImage { boxes: Some(srv), reviewed: Some(false), expect: None };
        api.update_label_image(JOB, &first_id, &upd).unwrap();
        t.save_label_edits(JOB, &first_id, false, cx);
    });
    h.act_settle(|t, cx| {
        assert_eq!(t.label_err(), Some("label_boxes_changed"));
        assert!(ed(t).draft.len() == orig_len - 1 && ed(t).changed_elsewhere);
        t.save_label_edits(JOB, &first_id, false, cx);
    });
    h.act_settle(|t, cx| {
        assert_eq!(t.label_err(), Some("label_boxes_changed"));
        t.save_label_edits_overwrite(JOB, &first_id, cx);
    });
    h.check(|t| t.label.review_error.is_none() && !ed(t).is_dirty_for(JOB, &first_id));
    h.check_eq(|t| t.label_img(JOB, &first_id).boxes.len(), orig_len - 1);

    h.act_settle(|t, cx| {
        add_box(t, 12., 12., 60., 60.);
        t.request_select_label_image(second_id.clone(), cx);
        assert_eq!(ed(t).pending_switch, Some(PendingImageSwitch::SelectImage(second_id.clone())));
        t.resolve_pending_label_switch(JOB, true, cx);
    });
    h.check_eq(|t| t.label.selected_image.clone(), Some(second_id));
    for (w, ht, mode) in [(1280., 800., Mode::Dark), (1120., 780., Mode::Light)] {
        let (_, mut s) = open_job(w, ht, mode);
        s.mutate_settle(|t| {
            ed_mut(t).tool = EditTool::Draw;
            add_box(t, 10., 10., 50., 50.);
        });
    }

    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    h.drive_settle(|t, w, cx| {
        add_box(t, 8., 8., 48., 48.);
        assert!(ed(t).is_dirty());
        t.navigate(Route::Overview, w, cx);
        assert_eq!(t.route, Route::LabelJob(JOB.into()));
        assert_eq!(ed(t).pending_switch, Some(PendingImageSwitch::Navigate(Route::Overview)));
        t.back(w, cx);
        assert_eq!(t.route, Route::LabelJob(JOB.into()));
        assert_eq!(ed(t).pending_switch, Some(PendingImageSwitch::Back));
        t.resolve_pending_label_switch(JOB, false, cx);
    });
    h.assert_route(Route::Overview);

    h.nav(Route::LabelJob(JOB.into()));
    let dirty_id = h.act_settle(|t, cx| {
        t.label.img_filter = LabelImageFilter::ToReview;
        t.reconcile_selected_label_image(JOB);
        let id = t.label.selected_image.clone().expect("unreviewed image");
        let _ = t.ensure_label_editor_synced(JOB, &id);
        add_box(t, 15., 15., 55., 55.);
        if let Some(im) = t.label_imgs_mut(JOB).iter_mut().find(|i| i.id == id) {
            im.reviewed = true;
        }
        t.reconcile_selected_label_image(JOB);
        cx.notify();
        id
    });
    h.check(|t| t.label_sel() == Some(dirty_id.as_str()) && ed(t).is_dirty_for(JOB, &dirty_id));
    h.act_settle(|t, cx| t.delete_label_image(JOB, &dirty_id, cx));
    h.check(|t| !ed(t).is_dirty() && ed(t).image_id.as_deref() != Some(dirty_id.as_str()));

    h.mutate_settle(|t| {
        t.label.img_filter = LabelImageFilter::All;
        t.label_job_mut(JOB).classes = (0..12).map(|i| format!("defect_class_{i}")).collect();
        t.reconcile_selected_label_image(JOB);
    });
    h.assert_keys(&["label-class-picker", "label-rm-img"]);
    h.drive(|t, w, cx| {
        let img_id = t.label.selected_image.clone().unwrap();
        let _ = t.ensure_label_editor_synced(JOB, &img_id);
        add_box(t, 6., 6., 40., 40.);
        ed_mut(t).changed_elsewhere = true;
        t.discard_label_edits(JOB, &img_id, cx);
        assert!(!ed(t).can_undo());

        add_box(t, 6., 6., 40., 40.);
        assert!(!t.should_close(w, cx) && ed(t).pending_switch == Some(PendingImageSwitch::CloseWindow));
        ed_mut(t).pending_switch = None;

        let job = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&job, w, cx);
        t.submit_export_label_dataset(cx);
        let err = t.label.export_ds.as_ref().and_then(|f| f.error.as_ref()).map(|e| e.code.as_str());
        assert_eq!(err, Some("unsaved_edits"));
        t.close_export_label_dataset(w, cx);

        t.label.jobs.ready_mut().unwrap().retain(|j| j.id != JOB);
        t.navigate(Route::LabelJobs, w, cx);
        assert_eq!(t.route, Route::LabelJobs);
    });
}

#[test]
fn playtest_r11_wheel_scroll_stage_stability_conflict_banner_and_transforms() {
    for (w, ht) in [(1280., 800.), (1200., 800.), (1120., 780.), (960., 620.)] {
        let (_, mut h) = open_job(w, ht, Mode::Dark);
        let y0 = h.read(|t| {
            assert!(!ed(t).is_dirty());
            stage_xy(t).2
        });
        h.mutate_settle(|t| add_box(t, 12., 12., 52., 52.));
        let y1 = h.read(|t| {
            assert!(ed(t).is_dirty());
            stage_xy(t).2
        });
        assert!((y0 - y1).abs() < 0.5, "{w}x{ht}: {y0} -> {y1}");
    }

    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    h.mutate_settle(|t| add_box(t, 10., 10., 50., 50.));
    h.press("ctrl-z");
    h.focus("label-save-disabled");
    for (key, dirty, foc) in [
        ("", false, "label-save-disabled"),
        ("ctrl-shift-z", true, "label-save"),
        ("ctrl-z", false, "label-save-disabled"),
    ] {
        if !key.is_empty() {
            h.press(key);
        }
        h.check_eq(|t| ed(t).is_dirty(), dirty);
        h.assert_focused(foc);
    }

    let (_, mut h) = open_job(960., 620., Mode::Dark);
    let (cx, cy, y0) = h.read(|t| {
        assert!((t.label.zoom - 1.0).abs() < 1e-4);
        stage_xy(t)
    });
    h.wheel_settle(cx, cy, f32::NAN);
    h.check(|t| (t.label.zoom - 1.0).abs() < 1e-4);
    h.wheel_settle(cx, cy, -120.);
    let (cx2, cy2, y_pre_zoom) = h.read(|t| {
        assert!((t.label.zoom - 1.0).abs() < 1e-4 && stage_xy(t).2 < y0 - 1.0);
        stage_xy(t)
    });
    h.wheel_settle(cx2, cy2, 120.);
    h.check(|t| t.label.zoom > 1.05 && (stage_xy(t).2 - y_pre_zoom).abs() < 0.5);
    h.wheel_settle(cx2, cy2, -240.);
    h.check(|t| (t.label.zoom - 1.0).abs() < 1e-4 && (stage_xy(t).2 - y_pre_zoom).abs() < 0.5);

    for (w, ht) in [(1280., 800.), (960., 620.)] {
        let (_, mut s) = open_job(w, ht, Mode::Dark);
        let y_no = s.read(|t| stage_xy(t).2);
        s.mutate_settle(|t| {
            add_box(t, 8., 8., 40., 40.);
            ed_mut(t).changed_elsewhere = true;
        });
        s.focus("label-load-server");
        s.assert_keys(&["label-overwrite-edits"]);
        s.assert_focused("label-load-server");
        assert!(s.read(|t| stage_xy(t).2) > y_no + 30.0);
        assert!(quads_in(s.scene(), |_| true).iter().all(|q| sp(q.bounds.right()) <= w + 2.0));
        s.press_settle("enter");
        s.check(|t| !ed(t).changed_elsewhere && !ed(t).is_dirty());
    }

    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let im = pick_labeled(&mut h);
    let (img_id, orig_box) = (im.id, im.boxes[0]);
    let run_xform = |h: &mut AppHarness, d0, d1, kind| {
        h.act(|t, cx| {
            let (dims, ip0, p1, s0) = stage_img(t, &img_id, d0, d1);
            assert!(ed_mut(t).begin_transform(0, ip0, s0, kind));
            t.update_label_box_transform(p1, cx);
            assert!(ed(t).preview_transform(dims.0, dims.1).is_some());
            t.finish_label_box_transform(cx);
            assert!(ed(t).is_dirty_for(JOB, &img_id));
            assert_eq!(
                t.label.selected_box.as_ref().map(|s| s.revision.clone()),
                Some(ed(t).draft_revision())
            );
            ed(t).draft[0]
        })
    };
    let moved = run_xform(&mut h, (100., 100.), (130., 120.), TransformKind::Move);
    let resized = run_xform(&mut h, (130., 120.), (180., 170.), TransformKind::Resize(ResizeHandle::Se));
    assert!(moved != orig_box && resized != moved);
    let steps = [("ctrl-z", (moved, true)), ("ctrl-z", (orig_box, false)), ("ctrl-y", (moved, true))];
    h.check_press(&steps, |t| (ed(t).draft[0], ed(t).is_dirty()));

    h.drive_settle(|t, w, cx| {
        ed_mut(t).draw_class = 0;
        let job = t.label_job_by_id(JOB).unwrap().clone();
        t.open_export_label_dataset(&job, w, cx);
        w.focus(&t.label.export_ds.as_ref().unwrap().name.read(cx).focus_handle(cx));
    });
    h.press("2");
    h.drive_settle(|t, w, cx| {
        assert_eq!(ed(t).draw_class, 0);
        t.close_export_label_dataset(w, cx);
    });
    h.press("2");
    h.check_eq(|t| ed(t).draw_class, 1);

    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let (box_a, box_b) = (mk_box(0, 60., 60., 180., 180.), mk_box(1, 300., 120., 440., 260.));
    let img_id = h.act_settle(|t, cx| {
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
        let (rx, ry) = (f32::from(r.left()), f32::from(r.top()));
        let a = (rx + (box_a.x1 + box_a.x2) * 0.5 * sx, ry + (box_a.y1 + box_a.y2) * 0.5 * sy);
        assert!(b.contains(&point(px(a.0), px(a.1))));
        (a, (rx + box_b.x2 * sx, ry + box_b.y2 * sy))
    });
    h.drag((ax, ay), (ax + 40., ay + 30.));
    h.check(|t| ed(t).transforming.is_some());
    h.press("delete");
    h.mouse_up(ax + 40., ay + 30., 1);
    h.frame();
    h.check(|t| ed(t).draft == vec![box_b] && ed(t).transforming.is_none());

    h.mutate_settle(|t| select_box(t, &img_id, 0, ed(t).draft_revision()));
    h.press("b");
    h.check(|t| !t.label.show_boxes);
    h.mouse_down(bx, by, 1);
    h.frame();
    h.check(|t| ed(t).transforming.is_none());
    h.mouse_up(bx + 30., by + 30., 1);
    h.frame();
    h.check_eq(|t| ed(t).draft[0], box_b);

    h.act(|t, _| {
        (ed_mut(t).base, ed_mut(t).draft) = (vec![box_b], vec![box_b]);
        assert!(ed_mut(t).begin_transform(0, (350., 180.), (350., 180.), TransformKind::Move));
        let mut sse_img = t.label_img(JOB, &img_id).clone();
        sse_img.boxes = vec![box_a];
        ed_mut(t).sync_image(JOB, &sse_img, 3, false);
        assert!(ed(t).transforming.is_none() && ed(t).draft == vec![box_a]);
    });
}

#[test]
fn dragging_a_selected_duplicate_keeps_the_original_in_place() {
    let (_, mut h) = open_job(960., 620., Mode::Dark);
    // A 486 px short side requests a 12.15 px shift. Rounding each shifted edge independently
    // used to turn this 73.8 px box into a 73.9 px copy and give the original the smaller hit.
    let original = mk_box(0, 116.2, 80., 190., 200.);
    let id = h.act_settle(|t, cx| {
        let im = t.label_imgs_mut(JOB).iter_mut().find(|im| im.status == LabelImageStatus::Labeled).unwrap();
        (im.width, im.height, im.boxes) = (640, 486, vec![original]);
        let id = im.id.clone();
        t.select_label_image(id.clone(), cx);
        t.ensure_label_editor_synced(JOB, &id);
        select_box(t, &id, 0, ed(t).draft_revision());
        id
    });
    h.press("ctrl-d");
    let (copy, x, y) = h.read(|t| {
        assert_eq!(sel_idx(t), 1);
        let copy = ed(t).draft[1];
        let view = t.label.stage_view.get().unwrap();
        let rect = image_rect(view, 640., 486., Fit::Contain, t.label.zoom, t.label.pan);
        let x = f32::from(rect.left()) + (copy.x1 + copy.x2) * 0.5 * f32::from(rect.size.width) / 640.;
        let y = f32::from(rect.top()) + (copy.y1 + copy.y2) * 0.5 * f32::from(rect.size.height) / 486.;
        (copy, x, y)
    });
    h.hover(x, y);
    h.check(|t| t.label.hover_box == Some(1) && ed(t).hover_move);
    h.drag((x, y), (x + 30., y + 10.));
    h.mouse_up(x + 30., y + 10., 1);
    h.frame();
    h.read(|t| {
        assert_eq!(t.label_sel(), Some(id.as_str()));
        assert_eq!(sel_idx(t), 1);
        assert_eq!(ed(t).draft[0], original);
        assert!(ed(t).draft[1].x1 > copy.x1);
    });
    h.press("ctrl-z");
    h.check(|t| ed(t).draft == [original, copy]);
}

#[test]
fn labeling_sequence_accelerators_and_next_unlabeled_save_guards() {
    let (_, mut h) = open_job(1280., 800., Mode::Dark);
    let (id0, id1) = h.act_settle(|t, cx| {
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
    h.check(|t| !ed(t).is_dirty());
    h.assert_last_toast("No previous frame");

    h.mutate_settle(|t| select_box(t, &id0, 1, ed(t).draft_revision()));
    h.press("ctrl-d");
    h.read(|t| {
        let d = ed(t).draft[2];
        assert!(ed(t).is_dirty_for(JOB, &id0) && ed(t).draft.len() == 3 && sel_idx(t) == 2);
        assert!(d.x1 >= 0. && d.x2 <= 640. && d.y1 >= 0. && d.y2 <= 480. && d.x1 < 540. && d.y1 < 390.);
    });
    h.assert_keys(&["label-next-unlabeled", "label-dup-box"]);

    h.press("u");
    h.check(|t| t.label_sel() == Some(id0.as_str()));
    let jump = PendingImageSwitch::JumpToImage { image_id: id1.clone(), clear_filters: false };
    h.check_eq(|t| ed(t).pending_switch.clone(), Some(jump));
    h.press("ctrl-z");
    h.mutate_settle(|t| {
        assert!(!ed(t).is_dirty());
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
    h.assert_last_toast("Already on the only unlabeled image");

    h.press("p");
    h.read(|t| {
        assert!(ed(t).is_dirty_for(JOB, &id1) && ed(t).draft.len() == 2);
        assert_eq!((ed(t).draft[0], ed(t).undo.len()), (mk_box(0, 100., 120., 300., 320.), 1));
    });
    h.press("p");
    h.check_eq(|t| ed(t).draft.len(), 2);
    h.assert_last_toast("Boxes already present");
    h.press("ctrl-z");
    h.check(|t| ed(t).draft.is_empty() && !ed(t).is_dirty());

    h.mutate_settle(|t| t.label_imgs_mut(JOB)[1].status = LabelImageStatus::Labeled);
    h.press("u");
    h.assert_last_toast("All images are labeled");

    let (_, mut h) = open_job(960., 620., Mode::Light);
    let (id1, id2) = h.act_settle(|t, cx| {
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
    h.check(|t| ed(t).is_dirty_for(JOB, &id1));
    h.focus("label-next-unlabeled");
    h.mutate_settle(|t| t.label.mutating = true);
    h.assert_focused("label-next-unlabeled-disabled");
    h.press("u");
    h.check_eq(|t| (t.label.selected_image.clone(), ed(t).pending_switch.clone()), (Some(id1), None));

    h.mutate_settle(|t| {
        t.label.mutating = false;
        ed_mut(t).discard();
    });
    h.assert_focused("label-next-unlabeled");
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
    h.assert_focused("label-imgs-reset");
}

#[test]
fn keyboard_reference_survives_saving_or_discarding_box_edits() {
    for save in [true, false] {
        let (_, mut h) = open_job(1280., 800., Mode::Dark);
        h.mutate_settle(|t| add_box(t, 8., 8., 48., 48.));
        h.activate_settle("titlebar-shortcuts");
        h.assert_route(Route::LabelJob(JOB.into()));
        h.check_eq(|t| ed(t).pending_switch.clone(), Some(PendingImageSwitch::Shortcuts));
        h.act_settle(|t, cx| t.resolve_pending_label_switch(JOB, save, cx));
        h.assert_route(Route::Settings);
        assert!(h.is_focused("set-jump-Shortcuts"));
        assert!(h.read(|t| t.page_scroll.offset().y) < folo_ui::px(-400.));
    }
}

#[test]
fn blocked_save_and_continue_preserves_pending_switch_and_disables_save_controls() {
    for (w, ht, mode) in [(960., 620., Mode::Dark), (1440., 900., Mode::Light)] {
        let api = super::test_helpers::mock();
        let mut h = AppHarness::open_live(api.clone(), w, ht, mode);
        h.nav(Route::LabelJob(JOB.into()));
        h.mutate_settle(|t| t.kb = true);
        let foc_c = h.theme(|t| t.focus);
        let (first_id, second_id) = h.act_settle(|t, cx| {
            let all = t.label_imgs(JOB);
            let im0 = all.iter().find(|i| !i.boxes.is_empty()).unwrap();
            let im1 = all.iter().find(|i| i.id != im0.id).unwrap();
            let out = (im0.id.clone(), im1.id.clone());
            t.select_label_image(out.0.clone(), cx);
            out
        });

        // 1) Remote conflict (`changed_elsewhere`) blocks "Save" and "Save & continue"
        //    and keeps `pending_switch` intact if save-and-continue is invoked directly.
        h.act_settle(|t, cx| {
            add_box(t, 10., 10., 60., 60.);
            t.request_select_label_image(second_id.clone(), cx);
        });
        h.assert_mounted(&["label-save", "label-sw-save"]);
        h.focus("label-sw-save");
        h.mutate_settle(|t| ed_mut(t).changed_elsewhere = true);
        h.assert_mounted(&["label-save-disabled", "label-sw-save-disabled"]);
        h.assert_unmounted(&["label-save", "label-sw-save"]);
        h.assert_focused("label-sw-save-disabled");
        assert!(
            quads_in(h.scene(), |_| true).iter().all(|q| sp(q.bounds.right()) <= w + 2.0),
            "conflict + pending switch banners overflowed {w}x{ht}"
        );
        let rings = quads_in(h.scene(), |q| {
            q.border_color == foc_c && sp(q.border_widths.top) >= 2. && sp(q.bounds.size.width) > 40.
        });
        let ring = assert_ring_unclipped(&rings, false, &format!("{w}x{ht} label-sw-save-disabled"));
        assert!(sp(ring.right()) <= w + 1.0 && sp(ring.bottom()) < ht, "{w}x{ht}: {ring:?}");
        let seq = h.read(|t| t.label.mutating_seq);
        h.act_settle(|t, cx| t.resolve_pending_label_switch(JOB, true, cx));
        h.read(|t| {
            assert_eq!(t.label.mutating_seq, seq);
            assert_eq!(t.label_sel(), Some(first_id.as_str()));
            assert_eq!(ed(t).pending_switch, Some(PendingImageSwitch::SelectImage(second_id.clone())));
            assert!(ed(t).is_dirty() && ed(t).changed_elsewhere);
        });
        h.activate_settle("label-sw-discard");
        h.check(|t| {
            t.label_sel() == Some(second_id.as_str())
                && ed(t).pending_switch.is_none()
                && !ed(t).changed_elsewhere
        });

        // 2) Missing class in draft disables "Save", "Save & continue", and "Save & next",
        //    preserves `pending_switch`, clears stale `review_error` on discard, and re-enables
        //    once the invalid box is undone.
        h.act_settle(|t, cx| {
            t.select_label_image(first_id.clone(), cx);
        });
        h.act_settle(|t, cx| {
            let removed_class = t.label_job_by_id(JOB).unwrap().classes.len() as u32;
            ed_mut(t).add_box(mk_box(removed_class, 16., 16., 70., 70.));
            t.request_label_img_filter(JOB, LabelImageFilter::ToReview, cx);
        });
        h.assert_mounted(&["label-save-disabled", "label-sw-save-disabled", "label-approve-disabled"]);
        h.assert_unmounted(&["label-save", "label-sw-save", "label-approve"]);
        assert!(
            quads_in(h.scene(), |_| true).iter().all(|q| sp(q.bounds.right()) <= w + 2.0),
            "missing-class pending switch banner overflowed {w}x{ht}"
        );
        let seq = h.read(|t| t.label.mutating_seq);
        h.act_settle(|t, cx| t.resolve_pending_label_switch(JOB, true, cx));
        h.read(|t| {
            assert_eq!(t.label.mutating_seq, seq);
            assert_eq!(ed(t).pending_switch, Some(PendingImageSwitch::SetFilter(LabelImageFilter::ToReview)));
            assert_eq!(t.label_err(), Some("label_classes_changed"));
        });
        h.activate_settle("label-sw-discard");
        h.check(|t| t.label.img_filter == LabelImageFilter::ToReview && t.label.review_error.is_none());

        h.act_settle(|t, cx| {
            t.label.img_filter = LabelImageFilter::All;
            t.select_label_image(first_id.clone(), cx);
        });
        let orig_boxes = h.read(|t| t.label_img(JOB, &first_id).boxes.len());
        h.drive_settle(|t, w, cx| {
            let removed_class = t.label_job_by_id(JOB).unwrap().classes.len() as u32;
            add_box(t, 12., 12., 54., 54.);
            ed_mut(t).add_box(mk_box(removed_class, 16., 16., 70., 70.));
            t.navigate(Route::Overview, w, cx);
        });
        h.assert_mounted(&["label-save-disabled", "label-sw-save-disabled", "label-approve-disabled"]);
        h.press_settle("ctrl-z");
        h.assert_mounted(&["label-save", "label-sw-save"]);
        h.activate_settle("label-sw-save");
        h.assert_route(Route::Overview);
        h.check_eq(|t| t.label_img(JOB, &first_id).boxes.len(), orig_boxes + 1);

        // 3) Async 409 on "Save & continue" restores `pending_switch` and marks conflict immediately.
        h.nav(Route::LabelJob(JOB.into()));
        h.act_settle(|t, cx| {
            t.select_label_image(first_id.clone(), cx);
            let mut srv = t.label_img(JOB, &first_id).boxes.clone();
            srv.push(mk_box(0, 5., 5., 45., 45.));
            api.update_label_image(
                JOB,
                &first_id,
                &UpdateLabelImage { boxes: Some(srv), reviewed: Some(false), expect: None },
            )
            .unwrap();
            add_box(t, 20., 20., 64., 64.);
            t.request_select_label_image(second_id.clone(), cx);
        });
        h.activate_settle("label-sw-save");
        h.assert_mounted(&["label-save-disabled", "label-sw-save-disabled"]);
        h.read(|t| {
            assert_eq!(t.label_err(), Some("label_boxes_changed"));
            assert_eq!(ed(t).pending_switch, Some(PendingImageSwitch::SelectImage(second_id.clone())));
            assert!(ed(t).changed_elsewhere && ed(t).is_dirty());
        });
    }
}
