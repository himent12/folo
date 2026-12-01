//! Playground side rail extensions: Compare A/B Model B selector, export action bar, and
//! concise A vs B delta summary (detection count delta, latency A vs B, shared/unique classes,
//! and per-model detection tabs).

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::compare::{
    CompareClassFilter, CompareClassStatus, CompareSideTab, CompareSummary, format_latency_comparison,
    format_signed_delta, summarize_comparison,
};
use super::{
    BtnState, between, col, err_panel, label_med, muted_wrap, opt_tip, row, section_bar, surface, wrap_row,
};
use crate::api::Model;
use crate::app::{FoloApp, act};
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

impl FoloApp {
    /// Model B picker and Swap A/B button shown inside the Playground side rail when Compare mode is active.
    pub(super) fn play_model_b_controls(
        &mut self,
        t: &Theme,
        models: &[Model],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.ensure_play_model_b();
        let model_b = self.play_shown_model_b().cloned();
        let select_b = self.play_model_select(
            "play-model-b",
            models,
            model_b.as_ref(),
            "No models".into(),
            window,
            cx,
            |this, id, cx| this.pick_play_model_b(id, cx),
        );
        let same = self.play_model.is_some() && self.play_model == self.play_compare.model_b;
        let swap = self.sec_btn(
            "play-swap-ab",
            "Swap A/B",
            "icons/git-compare-arrows.svg",
            if same { BtnState::Off("Pick two different models to swap") } else { BtnState::Plain },
            window,
            cx,
            act(|this, _, cx| this.swap_play_models(cx)),
        );
        col(6.)
            .child(
                between(8.)
                    .child(row(6.).child(badge(t, "B", Tone::Info)).child(label_med(t, "Model B")))
                    .child(swap),
            )
            .child(select_b)
            .when_some(model_b.as_ref(), |d, m| d.child(self.play_model_meta(t, m)))
            .when(same && models.len() <= 1, |d| {
                d.child(muted_wrap(t, "Only one model in this workspace. Train another to compare."))
            })
            .into_any_element()
    }

    /// Export action bar (Export PNG, Export JSON, Copy JSON) shared between Single and Compare modes.
    pub(super) fn play_export_bar(
        &self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (has_img, has_json) = (self.play_image.is_some(), self.has_play_export_json());
        let (json_lbl, json_tip, copy_lbl, copy_tip) = if self.play_compare_on() {
            (
                "Export A/B JSON",
                "Save A/B comparison, per-class diff (Both / Only A / Only B), and detections as JSON",
                "Copy A/B JSON",
                "Copy A/B comparison and per-class diff as JSON",
            )
        } else {
            (
                "Export JSON",
                "Save detections payload as formatted JSON",
                "Copy JSON",
                "Copy visible detections as JSON",
            )
        };
        section_bar(t, 8.)
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(
                wrap_row(6.)
                    .child(self.sec_btn(
                        "play-export-png",
                        "Export PNG",
                        "icons/download.svg",
                        opt_tip(has_img, "Save annotated image as PNG", "Open an image first"),
                        window,
                        cx,
                        act(|this, _, cx| this.export_play_png(cx)),
                    ))
                    .child(self.sec_btn(
                        "play-export-json",
                        json_lbl,
                        "icons/file-text.svg",
                        opt_tip(has_json, json_tip, "Run a prediction first"),
                        window,
                        cx,
                        act(|this, _, cx| this.export_play_json(cx)),
                    ))
                    .child(self.sec_btn(
                        "play-copy-json",
                        copy_lbl,
                        "icons/copy.svg",
                        opt_tip(has_json, copy_tip, "Run a prediction first"),
                        window,
                        cx,
                        act(|this, _, cx| this.copy_play_json(cx)),
                    )),
            )
            .children(self.play_batch.is_active().then(|| self.play_batch_export_row(window, cx)))
            .into_any_element()
    }

    /// Compare A/B results section in the Playground side rail.
    pub(super) fn play_compare_results(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        if self.play_image.is_none() {
            return if self.play_batch.is_active() {
                section_bar(t, 8.).child(self.play_batch_export_row(window, cx)).into_any_element()
            } else {
                div().into_any_element()
            };
        }
        let eff_class = self.play_effective_class();
        let summary = {
            let fresh_a = self.pred_a_is_fresh().then(|| self.play_pred.ready()).flatten();
            let fresh_b = self.pred_b_is_fresh().then(|| self.play_compare.pred_b.ready()).flatten();
            let refs_a = fresh_a.map(|p| self.play_filter_a(&p.boxes, eff_class));
            let refs_b = fresh_b.map(|p| self.filter_detections_b(&p.boxes));
            summarize_comparison(refs_a.as_deref(), refs_b.as_deref(), fresh_a, fresh_b)
        };
        let class_scope_bar = eff_class.map(|cid| {
            let cname = self.play_class_name(cid).unwrap_or_else(|| format!("class {cid}"));
            let clear = self.sec_btn(
                "play-cmp-class-clear",
                "Clear",
                "",
                BtnState::Plain,
                window,
                cx,
                act(|this, w, cx| {
                    this.set_play_single_class(None, cx);
                    this.focus_key("play-boxes", w, cx);
                }),
            );
            section_bar(t, 6.)
                .bg(t.bg_inset)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.))
                .child(
                    row(6.).min_w_0().flex_1().child(class_swatch(t, cid, 8.)).child(
                        text(ty::XS, t.text_secondary)
                            .min_w_0()
                            .ellipsis()
                            .child(format!("Class filter: {cname} (A & B by name)")),
                    ),
                )
                .child(clear)
        });
        let tab_idx = match self.play_compare.side_tab {
            CompareSideTab::Summary => 0,
            CompareSideTab::ModelA => 1,
            CompareSideTab::ModelB => 2,
        };
        let fmt_cnt = |n: Option<usize>| n.map_or("—".into(), |v| v.to_string());
        let tabs = self.segmented_fill(
            "play-compare-tab",
            &[
                "Delta",
                &format!("A ({})", fmt_cnt(summary.count_a)),
                &format!("B ({})", fmt_cnt(summary.count_b)),
            ],
            tab_idx,
            window,
            cx,
            Rc::new(|this, i, _, cx| {
                this.play_compare.side_tab = match i {
                    1 => CompareSideTab::ModelA,
                    2 => CompareSideTab::ModelB,
                    _ => CompareSideTab::Summary,
                };
                cx.notify();
            }),
        );
        let body = match self.play_compare.side_tab {
            CompareSideTab::Summary => self.compare_summary_body(t, &summary, window, cx),
            CompareSideTab::ModelA => self.compare_side_list(t, false, window, cx),
            CompareSideTab::ModelB => self.compare_side_list(t, true, window, cx),
        };
        if eff_class.is_none() && self.fh("play-cmp-class-clear", cx).is_focused(window) {
            window.focus(&self.fh("play-boxes", cx));
        }
        let hdr = if self.play_pred_pending || self.play_compare.pred_b_pending {
            "Updating…".into()
        } else {
            format!("Δ {}", format_signed_delta(summary.count_delta))
        };
        div()
            .flex()
            .flex_col()
            .child(
                panel_header(t, "Compare A/B")
                    .h(px(32.))
                    .child(text(ty::SM, t.text_tertiary).tnum().child(hdr)),
            )
            .child(self.play_overlay_chips(t, false, window, cx))
            .children(class_scope_bar)
            .child(self.play_export_bar(t, window, cx))
            .child(div().px(px(12.)).py(px(8.)).child(tabs))
            .child(body)
            .into_any_element()
    }

    fn compare_summary_body(
        &mut self,
        t: &Theme,
        summary: &CompareSummary,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let fmt_opt = |n: Option<usize>| n.map_or("—".to_string(), |v| v.to_string());
        let fmt_lat = |ms: Option<f64>, cold: Option<bool>| {
            ms.map_or("—".into(), |v| {
                if cold == Some(true) { format!("{v:.1} ms (cold)") } else { format!("{v:.1} ms") }
            })
        };
        let delta_tone = match summary.count_delta {
            Some(d) if d > 0 => Tone::Success,
            Some(d) if d < 0 => Tone::Warning,
            _ => Tone::Neutral,
        };
        let lat_color = if summary.latency_delta_ms.is_some()
            && (summary.cold_a == Some(true) || summary.cold_b == Some(true))
        {
            t.warning_text
        } else {
            t.text_secondary
        };
        let active_filter = self.play_compare.class_filter;
        let both_ready = summary.count_a.is_some() && summary.count_b.is_some();
        let shown = if both_ready {
            summary.filtered_classes(active_filter)
        } else {
            summary.classes.iter().collect()
        };
        let class_rows: Vec<AnyElement> = shown
            .into_iter()
            .map(|r| {
                let d_color = match r.delta {
                    Some(d) if d > 0 => t.success_text,
                    Some(d) if d < 0 => t.warning_text,
                    _ => t.text_tertiary,
                };
                let pill = r.status.map(|st| {
                    badge(
                        t,
                        st.label(),
                        match st {
                            CompareClassStatus::Both => Tone::Neutral,
                            CompareClassStatus::OnlyA => Tone::Accent,
                            CompareClassStatus::OnlyB => Tone::Info,
                        },
                    )
                });
                row(6.)
                    .h(px(28.))
                    .px(px(6.))
                    .child(class_swatch(t, r.color_class, 8.))
                    .child(text(ty::SM, t.text_primary).flex_1().min_w_0().ellipsis().child(r.name.clone()))
                    .children(pill)
                    .child(
                        text(ty::SM, t.text_secondary)
                            .tnum()
                            .w(px(24.))
                            .text_right()
                            .child(fmt_opt(r.count_a)),
                    )
                    .child(
                        text(ty::SM, t.text_secondary)
                            .tnum()
                            .w(px(24.))
                            .text_right()
                            .child(fmt_opt(r.count_b)),
                    )
                    .child(
                        text(ty::SM, d_color)
                            .tnum()
                            .w(px(28.))
                            .text_right()
                            .child(format_signed_delta(r.delta)),
                    )
                    .into_any_element()
            })
            .collect();

        let pending = self.play_pred_pending || self.play_compare.pred_b_pending;
        let buckets = [
            ("play-cmp-cls-all", CompareClassFilter::All, "All", summary.classes.len()),
            ("play-cmp-cls-both", CompareClassFilter::Both, "Both", summary.shared_classes.len()),
            ("play-cmp-cls-a", CompareClassFilter::OnlyA, "Only A", summary.only_a_classes.len()),
            ("play-cmp-cls-b", CompareClassFilter::OnlyB, "Only B", summary.only_b_classes.len()),
        ];
        let filter_bar = if both_ready || pending {
            for (k, _, _, _) in buckets {
                let _ = self.passing_stop(k, true, cx);
            }
            let chips = buckets.into_iter().map(|(key, bucket, name, count)| {
                if both_ready {
                    self.chip(
                        key,
                        format!("{name} {count}"),
                        active_filter == bucket,
                        None,
                        None,
                        window,
                        cx,
                        act(move |this, _, cx| {
                            this.play_compare.class_filter = bucket;
                            cx.notify();
                        }),
                    )
                    .into_any_element()
                } else {
                    let fh = self.fh(key, cx);
                    let ring = self.ring(&fh, window);
                    let (bg, border, ink) = if active_filter == bucket {
                        (t.accent_muted, t.accent_line, t.accent_text)
                    } else {
                        (t.bg_raised, t.line_control, t.text_tertiary)
                    };
                    surface(bg, border, radius::FULL)
                        .id(SharedString::from(key))
                        .relative()
                        .h(px(26.))
                        .px(px(10.))
                        .flex()
                        .items_center()
                        .opacity(0.6)
                        .track_focus(&fh)
                        .tooltip(crate::controls::tip("Waiting for both models…", None))
                        .when(ring, |d| d.child(crate::app::focus_ring(t, radius::FULL)))
                        .child(text(ty::SM, ink).whitespace_nowrap().child(format!("{name} —")))
                        .into_any_element()
                }
            });
            Some(div().flex().flex_wrap().gap(px(5.)).children(chips).into_any_element())
        } else {
            let anchors: Vec<_> = buckets
                .into_iter()
                .filter_map(|(k, _, _, _)| self.passing_stop(k, false, cx))
                .map(|fh| div().track_focus(&fh).into_any_element())
                .collect();
            (!anchors.is_empty()).then(|| div().flex().children(anchors).into_any_element())
        };

        let retry_cards: Vec<AnyElement> = [
            (false, self.play_pred.error().map(|e| e.message.clone())),
            (true, self.play_compare.pred_b.error().map(|e| e.message.clone())),
        ]
        .into_iter()
        .filter_map(|(is_b, msg)| {
            let msg = msg?;
            let (key, lbl, side) = if is_b {
                ("play-cmp-retry-b", "Retry B", "B")
            } else {
                ("play-cmp-retry-a", "Retry A", "A")
            };
            let btn = self.sec_btn(
                key,
                lbl,
                "icons/refresh-cw.svg",
                BtnState::Plain,
                window,
                cx,
                act(move |this, _, cx| if is_b { this.rerun_predict_b(cx) } else { this.rerun_predict(cx) }),
            );
            Some(
                col(6.)
                    .p(px(10.))
                    .rounded(px(radius::MD))
                    .bg(t.danger_muted)
                    .child(
                        text(ty::SM, t.danger_text).whitespace_normal().child(format!("Model {side}: {msg}")),
                    )
                    .child(btn)
                    .into_any_element(),
            )
        })
        .collect();

        let no_filtered = !summary.classes.is_empty() && both_ready && class_rows.is_empty();
        let ab_row = |ink, a: String, b: String| {
            between(0.)
                .child(text(ty::SM, ink).tnum().child(format!("A: {a}")))
                .child(text(ty::SM, ink).tnum().child(format!("B: {b}")))
        };
        col(10.)
            .px(px(12.))
            .pb(px(12.))
            .children(retry_cards)
            .child(
                surface(t.bg_inset, t.line_subtle, radius::MD)
                    .p(px(10.))
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .child(between(0.).child(label_med(t, "Detections")).child(badge(
                        t,
                        format!("Δ {}", format_signed_delta(summary.count_delta)),
                        delta_tone,
                    )))
                    .child(ab_row(t.text_primary, fmt_opt(summary.count_a), fmt_opt(summary.count_b)))
                    .child(div().h(px(1.)).bg(t.line_subtle))
                    .child(
                        between(0.)
                            .child(label_med(t, "Latency"))
                            .child(text(ty::SM, lat_color).tnum().child(format_latency_comparison(summary))),
                    )
                    .child(ab_row(
                        t.text_tertiary,
                        fmt_lat(summary.latency_a_ms, summary.cold_a),
                        fmt_lat(summary.latency_b_ms, summary.cold_b),
                    )),
            )
            .children(filter_bar)
            .child(
                col(2.)
                    .when(!class_rows.is_empty(), |d| {
                        d.child(
                            row(6.)
                                .h(px(20.))
                                .px(px(6.))
                                .child(th(t, "Class").flex_1())
                                .child(th(t, "A").w(px(24.)).text_right())
                                .child(th(t, "B").w(px(24.)).text_right())
                                .child(th(t, "Δ").w(px(28.)).text_right()),
                        )
                    })
                    .children(class_rows)
                    .when(summary.classes.is_empty(), |d| {
                        let msg = if self.play_pred.is_loading() || self.play_compare.pred_b.is_loading() {
                            "Running both models…"
                        } else {
                            "No detections above the confidence threshold on either model."
                        };
                        d.child(muted_wrap(t, msg).px(px(4.)))
                    })
                    .when(no_filtered, |d| {
                        let msg = match active_filter {
                            CompareClassFilter::Both => "No classes detected by both models.",
                            CompareClassFilter::OnlyA => "No classes detected only by Model A.",
                            CompareClassFilter::OnlyB => "No classes detected only by Model B.",
                            CompareClassFilter::All => "No classes detected.",
                        };
                        d.child(muted_wrap(t, msg).px(px(4.)))
                    }),
            )
            .into_any_element()
    }

    fn compare_side_list(
        &self,
        t: &Theme,
        is_b: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        match if is_b { &self.play_compare.pred_b } else { &self.play_pred } {
            Load::Loading => loading_rows(t, if is_b { "detb" } else { "deta" }, 4).into_any_element(),
            Load::Failed(e) => {
                let retry = self.sec_btn(
                    if is_b { "play-retry-b" } else { "play-retry" },
                    "Retry",
                    "icons/refresh-cw.svg",
                    BtnState::Plain,
                    window,
                    cx,
                    act(
                        move |this, _, cx| {
                            if is_b { this.rerun_predict_b(cx) } else { this.rerun_predict(cx) }
                        },
                    ),
                );
                err_panel(t, 12., 8., e.message.clone(), e.hint.clone(), retry)
            }
            Load::Idle => div().into_any_element(),
            Load::Ready(p) => {
                let vis = if is_b {
                    self.filter_detections_b(&p.boxes)
                } else {
                    self.play_filter_a(&p.boxes, self.play_effective_class())
                };
                let active = if is_b { self.play_active_b(window, cx) } else { self.play_active(window, cx) };
                let (col_hdr, rows) = self.play_det_rows(t, is_b, &vis, active, 64., false, window, cx);
                col(1.)
                    .px(px(8.))
                    .pb(px(12.))
                    .children(col_hdr)
                    .children(rows)
                    .when(vis.is_empty(), |d| {
                        d.child(muted_wrap(t, "Nothing above the confidence threshold.").p(px(8.)))
                    })
                    .into_any_element()
            }
        }
    }
}
