//! Collapsible per-class confidence threshold controls for the Playground side rail:
//! individual class threshold adjustments, single-class & reset-all actions, and
//! `ThresholdCalibration` JSON import/copy/export.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Focusable, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px, relative,
};

use super::thresholds::{effective_conf, fmt_threshold, round_conf};
use super::{BtnState, col, hover_bg, row, surface, wrap_row};
use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

impl FoloApp {
    /// Compact inline toggle placed on the left of the row below the Confidence slider.
    pub(super) fn play_per_class_toggle(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (ov, expanded) = (self.play_thresholds.override_count(), self.play_thresholds.expanded);
        let el = hover_bg(t, row(4.).id("play-per-class-toggle").h(px(22.)).ml(px(-4.)).px(px(4.)))
            .tooltip(crate::controls::tip(
                "Adjust per-class confidence thresholds or import/export calibrated JSON",
                None,
            ))
            .child(icon(
                if expanded { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" },
                12.,
                t.text_tertiary,
            ))
            .child(
                text(ty::SM, if ov > 0 || expanded { t.text_primary } else { t.text_secondary })
                    .font_weight(FontWeight::MEDIUM)
                    .child("Per-class"),
            )
            .children((ov > 0).then(|| badge(t, ov.to_string(), Tone::Accent)));
        self.bind(
            el,
            "play-per-class-toggle",
            radius::SM,
            window,
            cx,
            act(|this, _, cx| {
                this.play_thresholds.expanded = !this.play_thresholds.expanded;
                cx.notify();
            }),
        )
        .into_any_element()
    }

    /// Expanded per-class threshold drawer (actions, JSON import/export, class list).
    pub(super) fn play_per_class_drawer(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.play_thresholds.expanded {
            return None;
        }
        let classes: Vec<String> = self.play_shown_model().map(|m| m.classes.clone()).unwrap_or_default();
        let (ov, import_open) = (self.play_thresholds.override_count(), self.play_thresholds.import_open);
        let tip = |s: &'static str| BtnState::Tip(s.into(), None);

        let actions = wrap_row(4.)
            .child(self.sec_btn(
                "play-thr-import",
                if import_open { "Hide import" } else { "Import" },
                "icons/file-text.svg",
                tip("Paste or load ThresholdCalibration JSON from `folo val --save-thresholds`"),
                window,
                cx,
                act(|this, w, cx| {
                    this.play_thresholds.import_open = !this.play_thresholds.import_open;
                    this.play_thresholds.import_error = None;
                    if this.play_thresholds.import_open {
                        let fh = this.play_thresh_json.read(cx).focus_handle(cx);
                        w.focus(&fh);
                    }
                    cx.notify();
                }),
            ))
            .child(self.sec_btn(
                "play-thr-copy",
                "Copy",
                "icons/copy.svg",
                tip("Copy ThresholdCalibration JSON (compatible with `folo predict --thresholds`)"),
                window,
                cx,
                act(|this, _, cx| this.copy_play_thresholds_json(cx)),
            ))
            .child(self.sec_btn(
                "play-thr-export",
                "Export",
                "icons/download.svg",
                tip("Save ThresholdCalibration JSON file for `folo predict --thresholds`"),
                window,
                cx,
                act(|this, _, cx| this.export_play_thresholds_json(cx)),
            ))
            .child(self.sec_btn(
                "play-thr-reset-all",
                "Reset all",
                "icons/refresh-cw.svg",
                if ov == 0 { BtnState::Off("No per-class overrides active") } else { BtnState::Plain },
                window,
                cx,
                act(|this, w, cx| {
                    this.reset_all_play_class_conf(cx);
                    this.focus_key("play-per-class-toggle", w, cx);
                }),
            ));

        let import_box = import_open.then(|| {
            surface(t.bg_inset, t.line_subtle, radius::MD)
                .p(px(8.))
                .flex()
                .flex_col()
                .gap(px(6.))
                .child(self.play_thresh_json.clone())
                .when_some(self.play_thresholds.import_error.clone(), |d, msg| {
                    d.child(text(ty::XS, t.danger_text).whitespace_normal().child(msg))
                })
                .child(
                    wrap_row(6.)
                        .child(self.play_btn(
                            "play-thr-apply",
                            "Apply",
                            Btn::Primary,
                            "",
                            BtnState::Plain,
                            window,
                            cx,
                            act(|this, w, cx| {
                                let raw = this.play_thresh_json.read(cx).text();
                                if this.apply_play_thresholds_json(&raw, cx) {
                                    this.focus_key("play-thr-import", w, cx);
                                }
                            }),
                        ))
                        .child(self.sec_btn(
                            "play-thr-load-file",
                            "Load .json",
                            "icons/folder-open.svg",
                            BtnState::Plain,
                            window,
                            cx,
                            act(|this, w, cx| this.pick_play_thresholds_file(w, cx)),
                        ))
                        .child(self.sec_btn(
                            "play-thr-cancel",
                            "Cancel",
                            "",
                            BtnState::Plain,
                            window,
                            cx,
                            act(|this, w, cx| {
                                this.play_thresh_import_seq += 1;
                                (this.play_thresholds.import_open, this.play_thresholds.import_error) =
                                    (false, None);
                                this.focus_key("play-thr-import", w, cx);
                                cx.notify();
                            }),
                        )),
                )
        });

        let note = self.play_thresholds.import_note.clone().map(|msg| {
            div()
                .px(px(8.))
                .py(px(5.))
                .rounded(px(radius::SM))
                .bg(t.accent_muted)
                .child(text(ty::XS, t.accent_text).whitespace_normal().child(msg))
        });
        let legacy_note = (!self.play_thresholds.per_class.is_empty() && self.play_target.is_none() && !self.store.supports_threshold_calibration()).then(|| {
            surface(t.bg_raised, t.line_subtle, radius::SM)
                .px(px(8.))
                .py(px(5.))
                .child(text(ty::XS, t.text_secondary).whitespace_normal().child("Desktop filters per-class overrides after the server's 300-box cap; switch to Local inference or update folo serve for exact pre-cap filtering."))
        });

        let filter_query = if classes.len() > 8 {
            self.play_thresh_filter.read(cx).text().trim().to_ascii_lowercase()
        } else {
            String::new()
        };
        let filter_box = (classes.len() > 8).then(|| div().child(self.play_thresh_filter.clone()));
        let mut class_ids: Vec<(u32, String)> =
            classes.iter().enumerate().map(|(i, n)| (i as u32, n.clone())).collect();
        class_ids.extend(
            self.play_thresholds
                .per_class
                .keys()
                .filter(|&&cid| (cid as usize) >= classes.len())
                .map(|&cid| (cid, format!("class {cid}"))),
        );
        if !filter_query.is_empty() {
            class_ids.retain(|(cid, name)| {
                name.to_ascii_lowercase().contains(&filter_query) || cid.to_string() == filter_query
            });
        }

        let global_conf = self.play_conf;
        let rows: Vec<AnyElement> = class_ids
            .into_iter()
            .map(|(cid, name)| {
                let overridden = self.play_thresholds.per_class.contains_key(&cid);
                let eff = effective_conf(global_conf, &self.play_thresholds.per_class, cid);
                let step_btn = |key: String,
                                glyph: &'static str,
                                tip_s: String,
                                delta: f32,
                                disabled: bool,
                                cx: &mut Context<Self>| {
                    let base = surface(
                        t.bg_raised,
                        if disabled { t.line_subtle } else { t.line_control },
                        radius::SM,
                    )
                    .id(SharedString::from(key.clone()))
                    .size(px(20.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .tooltip(crate::controls::tip(tip_s, None));
                    if disabled {
                        base.opacity(0.45)
                            .cursor_not_allowed()
                            .child(text(ty::XS, t.text_tertiary).child(glyph))
                            .into_any_element()
                    } else {
                        self.bind(
                            hover_bg(t, base).child(text(ty::XS, t.text_primary).child(glyph)),
                            &key,
                            radius::SM,
                            window,
                            cx,
                            act(move |this, _, cx| {
                                let cur =
                                    effective_conf(this.play_conf, &this.play_thresholds.per_class, cid);
                                this.set_play_class_conf(cid, round_conf((cur + delta).clamp(0.0, 1.0)), cx);
                            }),
                        )
                        .into_any_element()
                    }
                };
                let dec = step_btn(
                    format!("play-cls-thr-dec-{cid}"),
                    "−",
                    format!("Lower {name} threshold (−0.05)"),
                    -0.05,
                    false,
                    cx,
                );
                let at_max = eff >= 1.0 - 1e-6;
                let inc_tip = if at_max {
                    "Already at maximum threshold (1.00)".into()
                } else {
                    format!("Raise {name} threshold (+0.05)")
                };
                let inc = step_btn(format!("play-cls-thr-inc-{cid}"), "+", inc_tip, 0.05, at_max, cx);
                let rst = overridden.then(|| {
                    let rst_key = format!("play-cls-thr-rst-{cid}");
                    let el = hover_bg(
                        t,
                        div()
                            .id(SharedString::from(rst_key.clone()))
                            .size(px(20.))
                            .flex()
                            .items_center()
                            .justify_center(),
                    )
                    .tooltip(crate::controls::tip(
                        format!("Reset {name} to global ({})", fmt_threshold(global_conf)),
                        None,
                    ))
                    .child(icon("icons/x.svg", 11., t.text_tertiary));
                    self.bind(
                        el,
                        &rst_key,
                        radius::SM,
                        window,
                        cx,
                        act(move |this, w, cx| {
                            this.clear_play_class_conf(cid, cx);
                            let p = if this.play_conf >= 1.0 - 1e-6 {
                                "play-cls-thr-dec"
                            } else {
                                "play-cls-thr-inc"
                            };
                            this.focus_key(&format!("{p}-{cid}"), w, cx);
                        }),
                    )
                });
                let bar_c =
                    if overridden { t.class_on(cid, crate::theme::Surface::Panel) } else { t.text_tertiary };
                row(6.)
                    .h(px(28.))
                    .px(px(6.))
                    .rounded(px(radius::SM))
                    .when(overridden, |d| d.bg(t.bg_inset))
                    .child(class_swatch(t, cid, 8.))
                    .child(
                        text(ty::XS, if overridden { t.text_primary } else { t.text_secondary })
                            .w(px(68.))
                            .flex_none()
                            .ellipsis()
                            .child(name),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(24.))
                            .h(px(4.))
                            .rounded_full()
                            .bg(t.line_subtle)
                            .child(div().h_full().w(relative(eff.clamp(0.0, 1.0))).rounded_full().bg(bar_c)),
                    )
                    .child(dec)
                    .child(
                        text(ty::XS, if overridden { t.accent_text } else { t.text_tertiary })
                            .tnum()
                            .w(px(34.))
                            .text_right()
                            .flex_none()
                            .child(fmt_threshold(eff)),
                    )
                    .child(inc)
                    .children(rst)
                    .into_any_element()
            })
            .collect();

        let list_body = if rows.is_empty() {
            let msg = if classes.is_empty() {
                "Select a model to customize class thresholds."
            } else {
                "No classes match that filter."
            };
            div().px(px(4.)).py(px(4.)).child(text(ty::XS, t.text_tertiary).child(msg)).into_any_element()
        } else {
            col(2.)
                .id("play-thr-list")
                .max_h(px(210.))
                .overflow_y_scroll()
                .track_scroll(&self.play_thresh_scroll)
                .children(rows)
                .into_any_element()
        };

        Some(
            surface(t.bg_inset, t.line_subtle, radius::MD)
                .flex()
                .flex_col()
                .gap(px(8.))
                .p(px(8.))
                .child(actions)
                .children(import_box)
                .children(note)
                .children(legacy_note)
                .children(filter_box)
                .child(list_body)
                .into_any_element(),
        )
    }
}
