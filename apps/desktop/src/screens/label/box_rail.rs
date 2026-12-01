//! Right-hand box list and class picker rail inside the Agent Labeling review workspace.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{ScreenDivExt, cls_name, col, hstack, sm, tip, vstack, xs, xs_tnum};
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
        dirty: bool,
        disabled: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (jid, img_id) = (job.id.clone(), active.id.clone());
        let confirming_img = self.label.confirm_delete_image.as_ref() == Some(&(jid.clone(), img_id.clone()));
        let mut ui = self.kit(window, cx);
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
                    .px(px(8.))
                    .h(px(30.))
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
                ui.bind_any(row, &format!("label-box-{i}"), radius::SM, move |this, _, cx| {
                    this.toggle_label_box(img_for_row.clone(), i, rev_for_row.clone());
                    cx.notify();
                })
            })
            .collect();

        let class_picker = (!disabled && !job.classes.is_empty()).then(|| {
            let active_cls = sel_box
                .and_then(|s| draft_boxes.get(s).map(|b| b.class))
                .unwrap_or_else(|| self.label.editor.clamped_draw_class(job.classes.len()))
                as usize;
            let heading = if sel_box.is_some() { "Reclassify (1–9)" } else { "Draw class (1–9)" };
            let active_key_badge = (active_cls < 9).then(|| kbd(t, format!("{}", active_cls + 1)));
            let picker_body: AnyElement = if job.classes.len() > 9 {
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
                ui.select(
                    "label-class-picker",
                    cls_name(&job.classes, active_cls as u32).into(),
                    options,
                    active_cls,
                    move |this, idx, cx| this.set_label_draw_class(&j, &i, idx as u32, cx),
                )
            } else {
                const KEY_HINTS: [&str; 9] = ["1", "2", "3", "4", "5", "6", "7", "8", "9"];
                let chips: Vec<AnyElement> = job
                    .classes
                    .iter()
                    .enumerate()
                    .map(|(ci, name)| {
                        let (j, i, cls_u32) = (jid.clone(), img_id.clone(), ci as u32);
                        let tip_msg = if sel_box.is_some() {
                            format!("Relabel selected box to {name}")
                        } else {
                            format!("Switch draw class to {name}")
                        };
                        ui.chip(
                            &format!("label-recls-{ci}"),
                            format!("[{}] {name}", ci + 1),
                            active_cls == ci,
                            Some(cls_u32),
                            None,
                            move |this, _, cx| this.set_label_draw_class(&j, &i, cls_u32, cx),
                        )
                        .tooltip(tip(tip_msg, KEY_HINTS.get(ci).copied()))
                        .into_any_element()
                    })
                    .collect();
                div().flex().flex_wrap().gap(px(4.)).children(chips).into_any_element()
            };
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
                    .h(px(32.))
                    .flex_none()
                    .flex()
                    .items_center()
                    .justify_between()
                    .rule_b(t)
                    .child(overline(t, if dirty { "Boxes · edited" } else { "Boxes" }))
                    .child(xs_tnum(t.text_tertiary, draft_boxes.len().to_string())),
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
