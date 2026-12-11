//! Image review workspace for Agent Labeling: status & class filters, interactive bounding-box
//! toolbar, conflict/unsaved-edit notices, stage + box rail, and image filmstrip.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{
    ScreenDivExt, empty_panel, hstack, panel_col, sm, sm_tnum, sync_disabled_focus, tip, vstack, w_fix,
};
use crate::api::{LabelImage, LabelImageStatus, LabelJob, LabelSource};
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::label::{EditTool, LabelImageFilter, filter_label_images, previous_labeled_frame};
use crate::screens::loading_rows;
use crate::theme::{Theme, radius};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;
use crate::viz::zoom_step;

impl FoloApp {
    fn label_shortcuts(&self, t: &Theme, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        const KEY: &str = "label-shortcuts";
        let open = self.menu_open == Some(KEY);
        let button = self.kit(window, cx).sec(KEY, "Shortcuts", Some("icons/keyboard.svg"), |this, _, cx| {
            let show = this.menu_open != Some(KEY);
            this.close_menus();
            if show {
                this.menu_open = Some(KEY);
            }
            cx.notify();
        });
        button
            .when(open, |button| {
                let group = |title: &str, rows: &[(&'static str, &'static str)]| {
                    vstack(8.).w(px(208.)).child(overline(t, title)).children(rows.iter().map(
                        |&(label, keys)| {
                            hstack(8.)
                                .justify_between()
                                .child(sm(t.text_secondary, label))
                                .child(kbd(t, keys))
                        },
                    ))
                };
                let help = hstack(24.)
                    .id("label-shortcuts-popup")
                    .occlude()
                    .items_start()
                    .p(px(16.))
                    .overlay_box(t, radius::MD)
                    .shadow(t.shadow_md())
                    .child(group(
                        "Review",
                        &[
                            ("Step without selection", "← / →"),
                            ("Skip", "S"),
                            ("Next unlabeled", "U"),
                            ("Approve, save or next", "A"),
                            ("Show boxes", "B"),
                            ("Show labels", "L"),
                            ("Zoom", "− / +"),
                            ("Fit image", "0"),
                        ],
                    ))
                    .child(group(
                        "Edit",
                        &[
                            ("Select / draw", "D"),
                            ("Set class", "1–9"),
                            ("Duplicate", "Ctrl D"),
                            ("Copy previous", "P"),
                            ("Delete box", "Del"),
                            ("Undo", "Ctrl Z"),
                            ("Redo", "Ctrl Shift Z"),
                            ("Save", "Ctrl S"),
                        ],
                    ))
                    .child(group(
                        "Focused canvas",
                        &[
                            ("Add box", "N"),
                            ("Select previous / next", "[ / ]"),
                            ("Clear selection", "Esc"),
                            ("Move box", "Arrows"),
                            ("Resize box", "Ctrl + arrows"),
                            ("Step by 10 pixels", "Hold Shift"),
                        ],
                    ));
                button
                    .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                        if this.menu_open == Some(KEY) {
                            this.close_menus();
                            cx.notify();
                        }
                    }))
                    .child(
                        div().absolute().right_0().top(px(36.)).w(px(706.)).child(
                            folo_ui::deferred(
                                folo_ui::anchored().snap_to_window_with_margin(px(8.)).child(help),
                            )
                            .with_priority(2),
                        ),
                    )
            })
            .into_any_element()
    }

    pub(super) fn label_review_workspace(
        &mut self,
        t: &Theme,
        job: &LabelJob,
        review_w: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let jid: SharedString = job.id.clone().into();
        let images_load = self.label.images.get(jid.as_ref());
        let Some(all_images) = images_load.and_then(|l| l.ready()).cloned() else {
            if let Some(err) = images_load.and_then(|l| l.error()).cloned() {
                let retry = self
                    .kit(window, cx)
                    .pri("label-imgs-retry", "Retry", Some("icons/refresh-cw.svg"), move |this, _, cx| {
                        this.retry_label_job(&jid, cx)
                    })
                    .into_any_element();
                return empty_panel(
                    t,
                    "icons/circle-alert.svg",
                    "Could not load images",
                    &err.message,
                    Tone::Danger,
                    Some(retry),
                );
            }
            return panel(t)
                .child(panel_header(t, "Images"))
                .child(loading_rows(t, "label-imgs", 5))
                .into_any_element();
        };

        if all_images.is_empty() {
            let cta = self
                .kit(window, cx)
                .pri(
                    "label-imgs-empty-add",
                    "Add folder",
                    Some("icons/folder-open.svg"),
                    move |this, w, cx| this.open_add_label_folder(&jid, w, cx),
                )
                .into_any_element();
            return empty_panel(
                t,
                "icons/images.svg",
                "No images in this job yet",
                "Add a folder of JPEG, PNG, BMP, or WebP images on the server's machine, then run an agent to generate draft boxes.",
                Tone::Neutral,
                Some(cta),
            );
        }

        let (mut to_review_n, mut reviewed_n, mut pending_n, mut failed_n) = (0usize, 0, 0, 0);
        for im in &all_images {
            match (im.status, im.reviewed) {
                (LabelImageStatus::Labeled, false) => to_review_n += 1,
                (LabelImageStatus::Labeled, true) => reviewed_n += 1,
                (LabelImageStatus::Pending | LabelImageStatus::Labeling, _) => pending_n += 1,
                (LabelImageStatus::Failed, _) => failed_n += 1,
            }
        }
        let buckets = [
            (LabelImageFilter::All, "All", all_images.len()),
            (LabelImageFilter::ToReview, "To review", to_review_n),
            (LabelImageFilter::Reviewed, "Reviewed", reviewed_n),
            (LabelImageFilter::Pending, "Pending", pending_n),
            (LabelImageFilter::Failed, "Failed", failed_n),
        ];
        let seg_labels: Vec<String> =
            buckets.iter().map(|(_, s, n)| format!("{s}\u{a0}{}", int(*n as u64))).collect();
        let seg_refs: Vec<&str> = seg_labels.iter().map(String::as_str).collect();
        let cur_bucket = buckets.iter().position(|(b, _, _)| *b == self.label.img_filter).unwrap_or(0);
        let class_filter = self.label.class_filter;
        let (status_seg, class_menu) = {
            let mut ui = self.kit(window, cx);
            let jf = jid.clone();
            let seg = ui.seg("label-img-filter", &seg_refs, cur_bucket, move |this, idx, cx| {
                this.request_label_img_filter(&jf, buckets[idx.min(buckets.len() - 1)].0, cx);
            });
            let mut options = vec![("All classes".into(), Some(int(all_images.len() as u64).into()))];
            let mut swatches = vec![None];
            for (ci, name) in job.classes.iter().enumerate() {
                let cls_idx = ci as u32;
                let count =
                    all_images.iter().filter(|im| im.boxes.iter().any(|b| b.class == cls_idx)).count();
                options.push((SharedString::from(name.clone()), Some(int(count as u64).into())));
                swatches.push(Some(cls_idx));
            }
            let jc = jid.clone();
            let selected = swatches.iter().position(|&s| s == class_filter).unwrap_or(0);
            let class_menu = self.class_select(
                "label-filter-class",
                options[selected].0.clone(),
                options,
                &swatches,
                selected,
                window,
                cx,
                Rc::new(move |this, idx, _, cx| {
                    this.request_label_class_filter(&jc, idx.checked_sub(1).map(|i| i as u32), cx);
                }),
            );
            (seg, class_menu)
        };

        let shown: Vec<LabelImage> =
            filter_label_images(&all_images, self.label.img_filter, self.label.class_filter)
                .into_iter()
                .cloned()
                .collect();
        let filter_bar = hstack(12.)
            .justify_between()
            .child(hstack(12.).grow().child(status_seg).child(div().grow().max_w(px(220.)).child(class_menu)))
            .child(self.label_shortcuts(t, window, cx));

        let dirty_outside = (self.label.editor.is_dirty()
            && self.label.editor.job_id.as_deref() == Some(jid.as_ref()))
        .then(|| {
            let dirty_id = self.label.editor.image_id.as_deref()?;
            (!shown.iter().any(|im| im.id == dirty_id))
                .then(|| all_images.iter().find(|im| im.id == dirty_id).cloned())
                .flatten()
        })
        .flatten();

        if shown.is_empty() && dirty_outside.is_none() {
            let busy = self.label.mutating;
            if pending_n + failed_n > 0 {
                sync_disabled_focus(self, "label-next-unlabeled", busy, window, cx);
            } else if self.fh("label-next-unlabeled", cx).is_focused(window)
                || self.fh("label-next-unlabeled-disabled", cx).is_focused(window)
            {
                window.focus(&self.fh("label-imgs-reset", cx));
            }
            let mut ui = self.kit(window, cx);
            let jr = jid.clone();
            let reset = ui.sec("label-imgs-reset", "Clear filters", None, move |this, _, cx| {
                this.label.img_filter = LabelImageFilter::All;
                this.label.class_filter = None;
                this.label.editor.pending_switch = None;
                this.reconcile_selected_label_image(&jr);
                cx.notify();
            });
            let jump_unlabeled = (pending_n + failed_n > 0).then(|| {
                let ju = jid.clone();
                ui.opt_tip(
                    "label-next-unlabeled",
                    "Next unlabeled",
                    Btn::Primary,
                    Some("icons/target.svg"),
                    busy.then_some("Saving…"),
                    ("Jump to the next pending or failed image in sequence", Some("U")),
                    move |this, _, cx| this.request_jump_next_unlabeled(&ju, cx),
                )
                .into_any_element()
            });
            return vstack(12.)
                .child(filter_bar)
                .child(empty_panel(
                    t,
                    "icons/list-filter.svg",
                    "No images match this filter",
                    "Switch status filter or clear the class filter to review other images.",
                    Tone::Neutral,
                    Some(hstack(8.).child(reset).children(jump_unlabeled).into_any_element()),
                ))
                .into_any_element();
        }

        let (cur_pos, active) = if let Some(dirty_im) = dirty_outside {
            (None, dirty_im)
        } else {
            let pos = self
                .label
                .selected_image
                .as_deref()
                .and_then(|sel| shown.iter().position(|im| im.id == sel))
                .unwrap_or(0);
            (Some(pos), shown[pos].clone())
        };
        if self.label.selected_image.as_deref() != Some(active.id.as_str()) {
            self.label.selected_image = Some(active.id.clone());
            self.label.selected_box = None;
        }
        self.label.editor.sync_image(&jid, &active, job.classes.len(), self.label.mutating);
        let (draft_boxes, draft_rev) = (self.label.editor.draft.clone(), self.label.editor.draft_revision());
        let (dirty, can_undo, can_redo) =
            (self.label.editor.is_dirty(), self.label.editor.can_undo(), self.label.editor.can_redo());
        let (changed_elsewhere, has_pending_switch) =
            (self.label.editor.changed_elsewhere, self.label.editor.pending_switch.is_some());

        let sel_box = self
            .label
            .selected_box
            .as_ref()
            .filter(|s| s.image_id == active.id && s.index < draft_boxes.len() && s.revision == draft_rev)
            .map(|s| s.index);
        if sel_box.is_none() && self.label.selected_box.is_some() {
            self.label.selected_box = None;
        }

        let counter: SharedString = match cur_pos {
            Some(pos) => format!("{} of {}", int(pos as u64 + 1), int(shown.len() as u64)).into(),
            None => "Outside filter".into(),
        };
        let (locked, busy) = (active.status == LabelImageStatus::Labeling, self.label.mutating);
        let reviewed = active.reviewed && active.status == LabelImageStatus::Labeled;
        let advance_off = self.label_edit_blocked(&jid, &active);
        let unreview_off =
            advance_off.or(dirty.then_some("Save or discard edits before changing review status"));
        if reviewed {
            sync_disabled_focus(self, "label-unreview", unreview_off.is_some(), window, cx);
            if self.fh("label-skip", cx).is_focused(window) {
                window.focus(&self.fh("label-stage", cx));
            }
        } else if self.fh("label-unreview", cx).is_focused(window)
            || self.fh("label-unreview-disabled", cx).is_focused(window)
        {
            window.focus(&self.fh("label-stage", cx));
        }
        let prev_labeled = previous_labeled_frame(&all_images, &active.id);
        let (undo_dis, redo_dis, dup_dis, copy_prev_dis, discard_dis, save_dis) = (
            !can_undo || locked || busy,
            !can_redo || locked || busy,
            sel_box.is_none() || locked || busy,
            prev_labeled.is_none() || locked || busy,
            !dirty || busy,
            !dirty || locked || busy,
        );
        for (key, disabled) in [
            ("label-undo", undo_dis),
            ("label-redo", redo_dis),
            ("label-next-unlabeled", busy),
            ("label-dup-box", dup_dis),
            ("label-copy-prev", copy_prev_dis),
            ("label-discard", discard_dis),
            ("label-save", save_dis),
            ("label-del-box", dup_dis),
            ("label-approve", advance_off.is_some()),
        ] {
            sync_disabled_focus(self, key, disabled, window, cx);
        }

        let (undo_depth, redo_depth) = (self.label.editor.undo.len(), self.label.editor.redo.len());
        let (tool_idx, show_boxes) =
            (usize::from(self.label.editor.tool == EditTool::Draw), self.label.show_boxes);
        let prev_file = prev_labeled.map(|p| p.file.clone()).unwrap_or_default();
        let approve_label = if dirty {
            "Save & next"
        } else if reviewed {
            "Next"
        } else {
            "Approve & next"
        };
        let locked_why = |other: &'static str| if locked { "Agent is labeling this image" } else { other };
        let locked_busy_why = |other: &'static str| {
            if locked {
                "Agent is labeling this image"
            } else if busy {
                "Saving…"
            } else {
                other
            }
        };
        let iid: SharedString = active.id.clone().into();
        let review_header = {
            let compact = review_w < 1024.;
            let mut ui = self.kit(window, cx);
            type ImgFn = fn(&mut FoloApp, &str, &str, &mut Context<FoloApp>);
            let mut img_opt = |k: &str,
                               l: &'static str,
                               kind: Btn,
                               ic: super::Opt,
                               off: super::Opt,
                               hint: (SharedString, super::Opt),
                               f: ImgFn| {
                let (j, i) = (jid.clone(), iid.clone());
                ui.opt_tip(k, l, kind, ic, off, hint, move |this, _, cx| f(this, &j, &i, cx))
            };
            let undo_off = undo_dis.then(|| locked_why("Nothing to undo (Ctrl+Z)"));
            let redo_off = redo_dis.then(|| locked_why("Nothing to redo (Ctrl+Shift+Z)"));
            let disc_off = discard_dis.then_some(if busy { "Saving…" } else { "No unsaved edits" });
            let save_off =
                save_dis.then(|| if !dirty { "No unsaved edits (Ctrl+S)" } else { locked_why("Saving…") });
            let dup_off = dup_dis.then(|| locked_busy_why("Select a box to duplicate (Ctrl+D)"));
            let prev_off =
                copy_prev_dis.then(|| locked_busy_why("No earlier labeled image with boxes to copy (P)"));
            let undo_btn = img_opt(
                "label-undo",
                "Undo",
                Btn::Secondary,
                None,
                undo_off,
                (format!("Undo ({undo_depth} available)").into(), Some("Ctrl Z")),
                FoloApp::undo_label_edit,
            );
            let redo_btn = img_opt(
                "label-redo",
                "Redo",
                Btn::Secondary,
                None,
                redo_off,
                (format!("Redo ({redo_depth} available)").into(), Some("Ctrl Shift Z")),
                FoloApp::redo_label_edit,
            );
            let discard_btn = img_opt(
                "label-discard",
                "Discard",
                Btn::Secondary,
                (!compact).then_some("icons/x.svg"),
                disc_off,
                ("Revert unsaved edits (undoable with Ctrl+Z)".into(), None),
                FoloApp::discard_label_edits,
            );
            let save_btn = img_opt(
                "label-save",
                if save_dis && busy { "Saving…" } else { "Save" },
                if dirty { Btn::Primary } else { Btn::Secondary },
                Some("icons/check.svg"),
                save_off,
                ("Save box edits and stay on this image".into(), Some("Ctrl S")),
                |this, j, i, cx| this.save_label_edits(j, i, false, cx),
            );
            let dup_box_btn = img_opt(
                "label-dup-box",
                "Duplicate",
                Btn::Secondary,
                (!compact).then_some("icons/copy.svg"),
                dup_off,
                ("Duplicate selected box with edge-aware offset".into(), Some("Ctrl D")),
                FoloApp::duplicate_selected_label_box,
            );
            let copy_prev_btn = img_opt(
                "label-copy-prev",
                "Copy prev",
                Btn::Secondary,
                (!compact).then_some("icons/layers.svg"),
                prev_off,
                (format!("Copy boxes from {prev_file} (scales if dimensions differ)").into(), Some("P")),
                FoloApp::copy_prev_frame_label_boxes,
            );
            let approve_tip = if dirty {
                "Save edits, mark reviewed, and open next image"
            } else if reviewed {
                "Open next image"
            } else {
                "Mark reviewed and open next image"
            };
            let unreview_btn = reviewed.then(|| {
                img_opt(
                    "label-unreview",
                    "Mark not reviewed",
                    Btn::Secondary,
                    None,
                    unreview_off,
                    ("Return this image to the review queue without changing boxes".into(), None),
                    FoloApp::mark_label_not_reviewed,
                )
            });
            let approve_btn = img_opt(
                "label-approve",
                approve_label,
                if !dirty { Btn::Primary } else { Btn::Secondary },
                Some(if reviewed && !dirty { "icons/arrow-right.svg" } else { "icons/check.svg" }),
                advance_off,
                (approve_tip.into(), Some("A")),
                FoloApp::approve_label_image,
            );
            let step_ico = |ui: &mut super::ScreenUi<'_, '_, '_, '_>, k, ic, h, d| {
                let j = jid.clone();
                ui.ico(k, ic, h, move |this, _, cx| this.request_step_label_image(&j, d, cx))
            };
            let prev_btn =
                step_ico(&mut ui, "label-prev", "icons/chevron-left.svg", "Previous image (←)", -1);
            let next_btn = step_ico(&mut ui, "label-next", "icons/chevron-right.svg", "Next image (→)", 1);
            let tool_seg = ui
                .seg("label-edit-tool", &["Select", "Draw"], tool_idx, |this, idx, cx| {
                    this.label.editor.cancel_draw();
                    this.label.editor.cancel_transform();
                    this.label.editor.tool = if idx == 1 { EditTool::Draw } else { EditTool::Select };
                    cx.notify();
                })
                .tooltip(tip("Select boxes or drag on empty space to draw; Draw mode lets you drag overlapping boxes (D)", None));
            let (j_unlab, j_skip) = (jid.clone(), jid.clone());
            let next_unlabeled_btn = ui.opt_tip(
                "label-next-unlabeled",
                "Next unlabeled",
                Btn::Secondary,
                Some("icons/target.svg"),
                busy.then_some("Saving…"),
                ("Jump to the next pending or failed image in sequence", Some("U")),
                move |this, _, cx| this.request_jump_next_unlabeled(&j_unlab, cx),
            );
            let skip_btn = (!reviewed).then(|| {
                ui.sec("label-skip", "Skip", Some("icons/arrow-right.svg"), move |this, _, cx| {
                    this.request_step_label_image(&j_skip, 1, cx)
                })
            });
            let boxes_btn = ui.ico(
                "label-toggle-boxes",
                if show_boxes { "icons/eye.svg" } else { "icons/eye-off.svg" },
                "Toggle boxes (B)",
                |this, _, cx| {
                    this.label.show_boxes = !this.label.show_boxes;
                    if !this.label.show_boxes {
                        this.label.editor.cancel_transform();
                    }
                    cx.notify();
                },
            );
            let [zoom_out, zoom_in] = [
                ("label-zoom-out", "icons/zoom-out.svg", "Zoom out (-)", 1.0 / 1.4),
                ("label-zoom-in", "icons/zoom-in.svg", "Zoom in (+)", 1.4),
            ]
            .map(|(k, ic, h, factor)| {
                ui.ico(k, ic, h, move |this, _, cx| {
                    (this.label.zoom, this.label.pan) = zoom_step(this.label.zoom, this.label.pan, factor);
                    cx.notify();
                })
            });
            let del_box_btn = match (sel_box, locked || busy) {
                (Some(_), false) => {
                    let (j, i) = (jid.clone(), iid.clone());
                    ui.btn(
                        "label-del-box",
                        "Delete box",
                        Btn::Danger,
                        (!compact).then_some("icons/trash-2.svg"),
                        move |this, _, cx| this.delete_selected_label_box(&j, &i, cx),
                    )
                }
                _ => ui.dis(
                    "label-del-box",
                    "Delete box",
                    Btn::Secondary,
                    (!compact).then_some("icons/trash-2.svg"),
                    "Select a box on the image or list to delete it",
                ),
            };
            let (st_label, st_tone) = match (active.status, active.reviewed, active.source) {
                (LabelImageStatus::Labeled, true, Some(LabelSource::Manual)) => {
                    ("Edited · Reviewed", Tone::Success)
                }
                (LabelImageStatus::Labeled, true, _) => ("Reviewed", Tone::Success),
                (LabelImageStatus::Labeled, false, _) => ("To review", Tone::Accent),
                (LabelImageStatus::Labeling, _, _) => ("Labeling…", Tone::Accent),
                (LabelImageStatus::Pending, _, _) => ("Pending", Tone::Neutral),
                (LabelImageStatus::Failed, _, _) => ("Failed", Tone::Danger),
            };
            vstack(8.)
                .pad_xy(12., 8.)
                .rule_b(t)
                .child(
                    hstack(8.)
                        .justify_between()
                        .child(
                            hstack(6.)
                                .grow()
                                .child(prev_btn)
                                .child(sm_tnum(t.text_secondary, counter).nw().flex_none())
                                .child(next_btn)
                                .child(
                                    div()
                                        .id("label-file")
                                        .grow()
                                        .max_w(px(264.))
                                        .tooltip(tip(active.file.clone(), None))
                                        .child(sm(t.text_primary, active.file.clone()).med().ellipsis()),
                                )
                                .child(div().flex_none().child(badge(t, st_label, st_tone)))
                                .children(
                                    dirty
                                        .then(|| div().flex_none().child(badge(t, "Unsaved", Tone::Warning))),
                                ),
                        )
                        .child(
                            hstack(6.)
                                .flex_none()
                                .child(next_unlabeled_btn)
                                .children(skip_btn)
                                .children(unreview_btn)
                                .child(approve_btn),
                        ),
                )
                .child(
                    hstack(8.)
                        .justify_between()
                        .child(
                            hstack(12.)
                                .flex_none()
                                .child(tool_seg)
                                .child(hstack(4.).child(undo_btn).child(redo_btn))
                                .child(hstack(4.).child(dup_box_btn).child(copy_prev_btn).child(del_box_btn))
                                .child(hstack(4.).child(boxes_btn).child(zoom_out).child(zoom_in)),
                        )
                        .child(hstack(4.).flex_none().child(discard_btn).child(save_btn)),
                )
        };

        let notices = self.label_review_notices(
            t,
            &jid,
            &active,
            changed_elsewhere,
            has_pending_switch,
            locked,
            busy,
            window,
            cx,
        );
        let stage = self.label_stage(t, job, &active, &draft_boxes, &draft_rev, sel_box, cx);
        let box_rail = self.label_box_list(
            t,
            job,
            &active,
            &draft_boxes,
            &draft_rev,
            sel_box,
            locked || busy,
            window,
            cx,
        );
        let filmstrip = self.label_filmstrip(t, &jid, &shown, &active.id, review_w, window, cx);
        let height = f32::from(window.viewport_size().height);
        let inset = if height < 700. { 8. } else { 12. };
        let stage_h = (height - 368.).clamp(280., 640.);
        let stage_focus = self.fh("label-stage", cx);
        if !stage_focus.is_focused(window) || sel_box.is_none() || advance_off.is_some() || !show_boxes {
            self.label.editor.end_nudge();
        }
        let canvas = div()
            .grow()
            .relative()
            .h(px(stage_h))
            .track_focus(&stage_focus)
            .on_key_down(cx.listener(Self::label_canvas_key))
            .child(stage)
            .when(self.ring(&stage_focus, window), |d| d.child(crate::app::focus_ring(t, radius::MD)));
        let stage_area = vstack(inset)
            .pad_xy(12., inset)
            .child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(12.))
                    .child(canvas)
                    .child(w_fix(216.).h(px(stage_h)).child(box_rail)),
            )
            .child(filmstrip);
        let stage_panel = panel_col(t)
            .id("label-review-panel")
            .capture_key_down(cx.listener(|this, ev: &folo_ui::KeyDownEvent, _, cx| {
                // Holding a button or A must not approve the next frame after a save completes.
                if ev.is_held
                    && this.menu_open.is_none()
                    && matches!(ev.keystroke.key.as_str(), "enter" | "space" | "a" | "A")
                {
                    cx.stop_propagation();
                }
            }))
            .child(review_header)
            .children(notices)
            .child(stage_area);
        vstack(12.).child(filter_bar).child(stage_panel).into_any_element()
    }
}
