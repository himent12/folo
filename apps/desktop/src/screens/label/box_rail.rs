//! Right-hand box list and class picker rail inside the Agent Labeling review workspace.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AccessibleRole, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{ScreenDivExt, cls_name, col, hstack, sm, sync_disabled_focus, vstack, xs, xs_tnum};
use crate::api::{BBox, LabelImage, LabelImageStatus, LabelJob};
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::theme::{Theme, radius};
use crate::ui::*;

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn label_box_list(
        &self,
        t: &Theme,
        job: &LabelJob,
        active: &LabelImage,
        draft_boxes: &[BBox],
        draft_rev: &str,
        sel_box: Option<usize>,
        disabled: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (jid, img_id) = (job.id.clone(), active.id.clone());
        let confirming_img = self.label.confirm_delete_image.as_ref() == Some(&(jid.clone(), img_id.clone()));
        let add_off = self.label_add_box_blocked(&jid, active);
        sync_disabled_focus(self, "label-add-box", add_off.is_some(), window, cx);
        let accessible = window.accessibility_requested();
        let short = window.viewport_size().height < px(700.);
        let mut ui = self.kit(window, cx);
        let add_box = ui.opt_tip(
            "label-add-box",
            "Add box",
            Btn::Secondary,
            Some("icons/plus.svg"),
            add_off,
            (
                "Add a box in the centre of the view. Move with arrows, resize with Ctrl + arrows.",
                Some("N on canvas"),
            ),
            FoloApp::add_label_box,
        );
        let remove_img_btn = if disabled {
            ui.dis("label-rm-img", "Remove image", Btn::Secondary, None, "Busy")
        } else {
            let (j, i) = (jid.clone(), img_id.clone());
            ui.btn(
                "label-rm-img",
                if confirming_img { "Confirm remove" } else { "Remove image" },
                if confirming_img { Btn::Danger } else { Btn::Secondary },
                Some("icons/trash-2.svg"),
                move |this, _, cx| {
                    if confirming_img {
                        this.delete_label_image(&j, &i, cx);
                    } else {
                        this.label.confirm_delete_image = Some((j.clone(), i.clone()));
                        cx.notify();
                    }
                },
            )
        };
        let rows: Vec<AnyElement> = draft_boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let is_sel = sel_box == Some(i);
                let coords = format!("{:.0}×{:.0}", (b.x2 - b.x1).max(0.0), (b.y2 - b.y1).max(0.0));
                let row = hstack(8.)
                    .id(("label-box", i))
                    .when(accessible, |d| {
                        let state = if is_sel { "selected" } else { "not selected" };
                        let value = format!("Class {}, {coords} pixels, {state}", u64::from(b.class) + 1);
                        d.accessible(
                            "Annotation",
                            AccessibleRole::IndexedButton { number: i + 1, value: value.into() },
                        )
                    })
                    .px(px(8.))
                    .h(px(30.))
                    .flex_none()
                    .rounded(px(radius::SM))
                    .cursor_pointer()
                    .when(is_sel, |d| d.bg(t.bg_active))
                    .when(!is_sel, |d| d.hover(|s| s.bg(t.bg_hover)))
                    .child(div().size(px(8.)).rounded(px(2.)).flex_none().bg(t.class(b.class)))
                    .child(
                        sm(
                            if is_sel { t.text_primary } else { t.text_secondary },
                            cls_name(&job.classes, b.class),
                        )
                        .font_weight(if is_sel { FontWeight::MEDIUM } else { FontWeight::NORMAL })
                        .grow()
                        .ellipsis(),
                    )
                    .child(xs_tnum(t.text_tertiary, coords));
                let (img_for_row, rev_for_row) = (img_id.clone(), draft_rev.to_string());
                ui.bind_any(row, &format!("label-box-{i}"), radius::SM, move |this, w, cx| {
                    this.toggle_label_box(img_for_row.clone(), i, rev_for_row.clone());
                    if this.label.selected_box.is_some() {
                        this.label.show_boxes = true;
                        this.label.editor.tool = crate::label::EditTool::Select;
                        this.focus_key_and_reveal("label-stage", w, cx);
                    }
                    cx.notify();
                })
            })
            .collect();

        let class_picker = (!disabled && !job.classes.is_empty()).then(|| {
            let active_cls = sel_box
                .and_then(|s| draft_boxes.get(s).map(|b| b.class))
                .unwrap_or_else(|| self.label.editor.clamped_draw_class(job.classes.len()))
                as usize;
            let heading = if sel_box.is_some() { "Reclassify" } else { "Draw class" };
            // Keep room for four full annotation rows at the minimum window height.
            if job.classes.len() <= 3 && !short {
                let rows = job.classes.iter().enumerate().map(|(ci, name)| {
                    let (j, i) = (jid.clone(), img_id.clone());
                    let key = format!("label-recls-{ci}");
                    let on = ci == active_cls;
                    let row = hstack(8.)
                        .id(SharedString::from(key.clone()))
                        .when(accessible, |d| {
                            let value = if on { "selected" } else { "not selected" };
                            d.accessible(
                                "Class",
                                AccessibleRole::IndexedButton { number: ci + 1, value: value.into() },
                            )
                        })
                        .h(px(28.))
                        .px(px(8.))
                        .rounded(px(radius::SM))
                        .cursor_pointer()
                        .when(on, |d| d.bg(t.bg_selected))
                        .hover(|s| s.bg(t.bg_hover))
                        .active(|s| s.bg(t.bg_active))
                        .child(class_swatch(t, ci as u32, 8.))
                        .child(sm(t.text_primary, name.clone()).grow().ellipsis())
                        .when(on, |d| d.child(icon("icons/check.svg", 14., t.text_primary)))
                        .child(kbd(t, (ci + 1).to_string()))
                        .tooltip(super::tip0(name.clone()));
                    ui.bind_any(row, &key, radius::SM, move |this, _, cx| {
                        this.set_label_draw_class(&j, &i, ci as u32, cx)
                    })
                });
                return vstack(4.).flex_none().p(px(8.)).rule_t(t).child(overline(t, heading)).children(rows);
            }
            let active_key_badge = (active_cls < 9).then(|| kbd(t, format!("{}", active_cls + 1)));
            let options = job
                .classes
                .iter()
                .enumerate()
                .map(|(ci, name)| {
                    (
                        SharedString::from(name.clone()),
                        (ci < 9).then(|| SharedString::from(format!("Key {}", ci + 1))),
                    )
                })
                .collect();
            let (j, i) = (jid.clone(), img_id.clone());
            let swatches: Vec<_> = (0..job.classes.len()).map(|i| Some(i as u32)).collect();
            let picker_body = self.class_select(
                "label-class-picker",
                cls_name(&job.classes, active_cls as u32).into(),
                options,
                &swatches,
                active_cls,
                window,
                ui.cx,
                std::rc::Rc::new(move |this, idx, _, cx| this.set_label_draw_class(&j, &i, idx as u32, cx)),
            );
            if short {
                return hstack(8.)
                    .flex_none()
                    .p(px(8.))
                    .rule_t(t)
                    .child(overline(t, heading).flex_none())
                    .child(div().flex_1().min_w_0().child(picker_body));
            }
            vstack(6.)
                .flex_none()
                .p(px(8.))
                .rule_t(t)
                .child(hstack(6.).justify_between().child(overline(t, heading)).children(active_key_badge))
                .child(picker_body)
        });

        col()
            .size_full()
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(t.line_subtle)
            .overflow_hidden()
            .child(
                div()
                    .px(px(10.))
                    .h(px(40.))
                    .flex_none()
                    .flex()
                    .items_center()
                    .justify_between()
                    .rule_b(t)
                    .child(
                        hstack(6.)
                            .child(overline(t, "Boxes"))
                            .child(xs_tnum(t.text_tertiary, draft_boxes.len().to_string())),
                    )
                    .child(add_box),
            )
            .child(
                vstack(2.)
                    .id("label-boxes-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .track_scroll(&self.label.boxes_scroll)
                    .p(px(6.))
                    .when(rows.is_empty(), |d| {
                        d.child(
                            div().p(px(12.)).child(
                                xs(
                                    t.text_tertiary,
                                    if active.status == LabelImageStatus::Labeled {
                                        "No boxes. Drag on the image to draw one."
                                    } else {
                                        "Not labeled yet. Drag on the image to draw a box, or run an agent."
                                    },
                                )
                                .wrap(),
                            ),
                        )
                    })
                    .children(rows),
            )
            .children(class_picker)
            .child(div().flex_none().p(px(6.)).rule_t(t).flex().justify_end().child(remove_img_btn))
            .into_any_element()
    }
}
