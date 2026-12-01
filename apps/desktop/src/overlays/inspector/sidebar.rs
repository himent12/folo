//! Right-hand sidebar of the image inspector: file metadata, clickable label/prediction rows,
//! and keyboard shortcut legend.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::api::{ImageInfo, Label, ScoredBox};
use crate::app::{FoloApp, SampleView, act};
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

use super::super::vstack;

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    fn inspector_box_row(
        &self,
        t: &Theme,
        idx: usize,
        key: String,
        class: u32,
        coords: (f32, f32, f32, f32),
        score: Option<f32>,
        dims: (f32, f32),
        classes: &[String],
        hover: Option<usize>,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let hot = hover == Some(idx);
        let full_name = classes.get(class as usize).cloned().unwrap_or_default();
        let long = crate::ui::may_overflow(&full_name, ty::SM.size, 70.);
        let row = self
            .disclose(
                div().id(SharedString::from(key.clone())),
                &key,
                full_name.clone(),
                long,
                30.,
                false,
                window,
                cx,
            )
            .h(px(30.))
            .px(px(8.))
            .flex()
            .items_center()
            .gap(px(8.))
            .rounded(px(radius::SM))
            .cursor_pointer()
            .when(hot, |d| d.bg(t.bg_active).child(crate::ui::select_bar(t)))
            .hover(|s| s.bg(t.bg_hover))
            .active(|s| s.bg(t.bg_active))
            .on_hover(cx.listener(move |this, h: &bool, _, cx| {
                if let Some(insp) = this.inspector.as_mut() {
                    if *h {
                        insp.hover_from_stage = false;
                        if insp.hover_box != Some(idx) {
                            insp.hover_box = Some(idx);
                            cx.notify();
                        }
                    } else if !insp.hover_from_stage && insp.hover_box == Some(idx) {
                        insp.hover_box = None;
                        cx.notify();
                    }
                }
            }))
            .child(crate::ui::class_swatch(t, class, 8.))
            .child(text(ty::SM, t.text_primary).w(px(70.)).ellipsis().child(full_name))
            .when_some(score, |d, s| {
                d.child(text(ty::SM, t.text_primary).tnum().w(px(32.)).child(format!("{s:.2}")))
            })
            .child(
                text(ty::SM, if hot { t.text_secondary } else { t.text_tertiary })
                    .tnum()
                    .flex_1()
                    .text_right()
                    .child(format!(
                        "{:.0}, {:.0} · {:.0}×{:.0}",
                        coords.0,
                        coords.1,
                        coords.2 - coords.0,
                        coords.3 - coords.1
                    )),
            );
        self.bind(
            row,
            &key,
            radius::SM,
            window,
            cx,
            act(move |this, _, cx| this.focus_inspector_box(idx, dims, coords, cx)),
        )
        .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inspector_sidebar(
        &self,
        t: &Theme,
        meta: &ImageInfo,
        dims: (f32, f32),
        classes: &[String],
        show_truth: bool,
        preds: Option<&[ScoredBox]>,
        sample_view: Option<SampleView>,
        conf: f32,
        sample_line: Option<(String, String)>,
        hover: Option<usize>,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let n_labels = if show_truth { meta.boxes.len() } else { 0 };
        let mut box_order: Vec<(usize, &crate::api::BBox)> =
            if show_truth { meta.boxes.iter().enumerate().collect() } else { Vec::new() };
        box_order.sort_by(|(_, a), (_, b)| {
            let area = |x: &crate::api::BBox| (x.x2 - x.x1) * (x.y2 - x.y1);
            a.class.cmp(&b.class).then(area(b).total_cmp(&area(a)))
        });
        let insp_chrome = self.scroll_chrome(self.insp_list_scroll.clone(), t.bg_overlay, 0., 0., cx);
        let mut box_rows: Vec<AnyElement> = box_order
            .into_iter()
            .map(|(i, b)| {
                self.inspector_box_row(
                    t,
                    i,
                    format!("insp-box-{i}"),
                    b.class,
                    (b.x1, b.y1, b.x2, b.y2),
                    None,
                    dims,
                    classes,
                    hover,
                    window,
                    cx,
                )
            })
            .collect();
        if let Some(ps) = preds {
            if show_truth {
                if meta.boxes.is_empty() {
                    box_rows.push(
                        div()
                            .p(px(8.))
                            .child(text(ty::SM, t.text_tertiary).child("No labels: a background image."))
                            .into_any_element(),
                    );
                }
                box_rows.push(
                    div()
                        .px(px(8.))
                        .pt(px(12.))
                        .pb(px(4.))
                        .flex()
                        .justify_between()
                        .child(overline(t, "Predictions"))
                        .child(text(ty::SM, t.text_tertiary).child("score · x, y · w×h"))
                        .into_any_element(),
                );
            }
            if ps.is_empty() {
                box_rows.push(
                    div()
                        .p(px(8.))
                        .child(text(ty::SM, t.text_tertiary).child(format!("No predictions ≥ {conf:.2}.")))
                        .into_any_element(),
                );
            }
            for (j, p) in ps.iter().enumerate() {
                box_rows.push(self.inspector_box_row(
                    t,
                    n_labels + j,
                    format!("insp-pred-{j}"),
                    p.class,
                    (p.x1, p.y1, p.x2, p.y2),
                    Some(p.score),
                    dims,
                    classes,
                    hover,
                    window,
                    cx,
                ));
            }
        }
        let sample_view_seg = sample_view.map(|view| {
            let views = [SampleView::Both, SampleView::Predictions, SampleView::Truth];
            let sel = views.iter().position(|v| *v == view).unwrap_or(0);
            self.segmented_fill(
                "insp-sample-view",
                &["Both", "Predicted", "Truth"],
                sel,
                window,
                cx,
                Rc::new(move |this, i, _, cx| {
                    if let Some(insp) = this.inspector.as_mut()
                        && let Some((run, _)) = insp.sample.clone()
                    {
                        insp.sample = Some((run, views[i.min(views.len() - 1)]));
                        insp.hover_box = None;
                        insp.hover_from_stage = false;
                        insp.focused_box = None;
                        cx.notify();
                    }
                }),
            )
        });
        div()
            .w(px(300.))
            .flex_none()
            .flex()
            .flex_col()
            .bg(t.bg_overlay)
            .border_l_1()
            .border_color(t.line_subtle)
            .child(
                vstack(10.)
                    .p(px(16.))
                    .border_b_1()
                    .border_color(t.line_subtle)
                    .child({
                        let long = meta.file.chars().count() as f32 * 0.6 * ty::BASE.size > 268.;
                        self.disclose(
                            div().id("insp-file"),
                            "insp-file",
                            meta.file.clone(),
                            long,
                            24.,
                            true,
                            window,
                            cx,
                        )
                        .child(
                            text(ty::BASE, t.text_primary)
                                .font_family(crate::theme::MONO)
                                .ellipsis()
                                .child(meta.file.clone()),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(6.))
                            .child(badge(t, meta.split.label(), Tone::Neutral))
                            .child(badge(t, format!("{} × {}", meta.width, meta.height), Tone::Neutral))
                            .when(show_truth, |d| {
                                let label = if preds.is_some() {
                                    counted(meta.boxes.len() as u64, "label", "labels")
                                } else {
                                    counted(meta.boxes.len() as u64, "box", "boxes")
                                };
                                d.child(badge(t, label, Tone::Neutral))
                            })
                            .when_some(preds.map(<[ScoredBox]>::len), |d, m| {
                                d.child(badge(
                                    t,
                                    counted(m as u64, "prediction", "predictions"),
                                    Tone::Neutral,
                                ))
                            }),
                    )
                    .when_some(sample_line, |d, (run, how)| {
                        d.child(
                            vstack(6.)
                                .child(text(ty::SM, t.text_secondary).ellipsis().child(run))
                                .children(sample_view_seg)
                                .child(text(ty::SM, t.text_tertiary).whitespace_normal().child(how)),
                        )
                    }),
            )
            .child(
                div()
                    .px(px(16.))
                    .pt(px(12.))
                    .pb(px(4.))
                    .flex()
                    .justify_between()
                    .child(overline(t, if show_truth { "Labels" } else { "Predictions" }))
                    .child(text(ty::SM, t.text_tertiary).child(if show_truth {
                        "top-left x, y · w×h (px)"
                    } else {
                        "score · x, y · w×h"
                    })),
            )
            .child(
                div()
                    .relative()
                    .flex_shrink()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .id("insp-boxes")
                            .flex_shrink()
                            .min_h_0()
                            .overflow_y_scroll()
                            .track_scroll(&self.insp_list_scroll)
                            .px(px(8.))
                            .children(box_rows)
                            .when(show_truth && preds.is_none() && meta.boxes.is_empty(), |d| {
                                d.child(div().p(px(8.)).child(
                                    text(ty::SM, t.text_tertiary).child("No labels: a background image."),
                                ))
                            }),
                    )
                    .children(insp_chrome),
            )
            .child(inspector_key_hints(t))
            .into_any_element()
    }
}

fn inspector_key_hints(t: &Theme) -> AnyElement {
    let row = |keys: AnyElement, what: &'static str| {
        div()
            .flex()
            .items_center()
            .child(div().w(px(96.)).flex_none().flex().flex_wrap().items_center().gap(px(4.)).child(keys))
            .child(text(ty::SM, t.text_tertiary).flex_1().min_w_0().whitespace_normal().child(what))
    };
    vstack(6.)
        .p(px(12.))
        .border_t_1()
        .border_color(t.line_subtle)
        .child(row(
            vstack(4.)
                .child(shortcut(t, &["←", "→"]))
                .child(shortcut(t, &["PgUp", "PgDn"]))
                .into_any_element(),
            "previous / next",
        ))
        .child(row(
            div()
                .flex()
                .gap(px(4.))
                .child(kbd(t, "Scroll"))
                .child(shortcut(t, &["+", "−"]))
                .into_any_element(),
            "zoom",
        ))
        .child(row(kbd(t, "0").into_any_element(), "fit"))
        .child(row(shortcut(t, &["B", "L"]).into_any_element(), "boxes / labels"))
        .child(row(kbd(t, "Click").into_any_element(), "zoom to label (again to fit)"))
        .child(row(kbd(t, "Drag").into_any_element(), "pan (arrows too, when zoomed)"))
        .into_any_element()
}
