//! Playground batch UI: compact filmstrip, QA filter chips, failure banner, QA-excluded rail, and batch export bar.

use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::batch::{
    BatchItemStatus, BatchQaCounts, BatchQaFilter, batch_action_labels, batch_filmstrip_max_tiles,
    batch_tile_label,
};
use super::{BtnState, PlayDivExt, between, col, muted_wrap, opt_tip, row, section_bar, surface, wrap_row};
use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::theme::{Theme, alpha, radius, ty};
use crate::ui::*;

/// Maximum per-class QA filter chips displayed in the filmstrip before truncating (active class is always kept).
const MAX_QA_CLASS_CHIPS: usize = 8;

impl FoloApp {
    /// Persistent failure banner shown whenever the active batch item failed to load or decode.
    pub(super) fn play_batch_failed_banner(
        &self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        if !self.play_batch.is_active() {
            return None;
        }
        let idx = self.play_batch.active;
        let item = self.play_batch.items.get(idx)?;
        let BatchItemStatus::Failed(msg) = &item.status else { return None };
        if self.play_image.as_ref().and_then(|i| i.batch_ref) == Some((self.play_batch.batch_id, idx)) {
            return None;
        }
        let detail = match self.play_image.as_ref() {
            Some(prev) => format!(
                "{msg} · Showing previous image ({}) until you retry or switch.",
                batch_tile_label(prev.name.as_ref())
            ),
            None => msg.clone(),
        };
        let item_name = item.name.clone();
        let mut u = self.play_ctx(window, cx);
        let retry = u.retry("play-batch-retry-active", move |a, _, cx| a.select_play_batch_item(idx, cx));
        let next = u.sec("play-batch-skip-next", "Next image", "icons/chevron-right.svg", |a, _, cx| {
            a.step_play_batch(1, cx)
        });
        Some(
            surface(t.danger_muted, alpha(t.danger_fill, 0.35), radius::MD)
                .flex_none()
                .pad_xy(12., 8.)
                .flex()
                .items_center()
                .justify_between()
                .gap(px(10.))
                .child(
                    col(2.)
                        .grow_min0()
                        .child(text(ty::SM, t.danger_text).child(format!("Could not load {item_name}")))
                        .child(text(ty::XS, t.text_secondary).whitespace_normal().child(detail)),
                )
                .child(row(6.).flex_none().child(retry).child(next))
                .into_any_element(),
        )
    }

    /// Renders the **Batch JSON**, **Batch CSV**, and **Summary CSV** export buttons with focus continuity.
    pub(super) fn play_batch_export_row(&self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let has_batch = self.has_play_batch_export();
        let filtered_n = self.play_batch_filtered_indices().len();
        let has_summary = self.play_batch.is_active() && filtered_n > 0;
        let compare_on = self.play_compare_on();
        let (_, json_lbl, csv_lbl) = batch_action_labels(compare_on, false);
        let (summary_lbl, json_tip, csv_tip, dis_tip, tag) = if compare_on {
            (
                "Summary CSV (A)",
                "Save completed Model A batch detections as JSON",
                "Save completed Model A batch detections as CSV",
                "Run Model A on at least one batch image first",
                "Model A ",
            )
        } else {
            (
                "Summary CSV",
                "Save completed batch detections as JSON",
                "Save completed batch detections as CSV",
                "Run at least one batch image first",
                "",
            )
        };
        let summary_tip = if self.play_batch.qa_filter == BatchQaFilter::All {
            format!(
                "Save per-image {tag}batch summary CSV ({})",
                counted(filtered_n as u64, "image", "images")
            )
        } else {
            format!(
                "Save filtered per-image {tag}batch summary CSV ({} matching QA filter)",
                counted(filtered_n as u64, "image", "images")
            )
        };
        for (key, enabled) in [
            ("play-export-batch-json", has_batch),
            ("play-export-batch-csv", has_batch),
            ("play-export-batch-summary-csv", has_summary),
        ] {
            self.sync_disabled_focus(key, enabled, window, cx);
        }
        self.play_ctx(window, cx)
            .sec_bar(
                6.,
                [
                    (
                        "play-export-batch-json",
                        json_lbl,
                        "icons/file-text.svg",
                        opt_tip(has_batch, json_tip, dis_tip),
                        act(|a, _, cx| a.export_play_batch_json(cx)),
                    ),
                    (
                        "play-export-batch-csv",
                        csv_lbl,
                        "icons/download.svg",
                        opt_tip(has_batch, csv_tip, dis_tip),
                        act(|a, _, cx| a.export_play_batch_csv(cx)),
                    ),
                    (
                        "play-export-batch-summary-csv",
                        summary_lbl,
                        "icons/download.svg",
                        opt_tip(has_summary, summary_tip, "No batch images match the active QA filter"),
                        act(|a, _, cx| a.export_play_batch_summary_csv(cx)),
                    ),
                ],
            )
            .into_any_element()
    }

    /// Compact QA filter chip row rendered inside the Playground batch filmstrip.
    fn play_batch_qa_filter_row(
        &self,
        counts: &BatchQaCounts,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let cur = self.play_batch.qa_filter;
        let mut shown: Vec<(u32, String, usize)> =
            counts.by_class.iter().take(MAX_QA_CLASS_CHIPS).cloned().collect();
        if let BatchQaFilter::ByClass(active_cid) = cur
            && !shown.iter().any(|(cid, _, _)| *cid == active_cid)
            && let Some(found) = counts.by_class.iter().find(|(cid, _, _)| *cid == active_cid)
        {
            shown.push(found.clone());
        }
        let unmounting = self.focus.borrow().iter().any(|(k, fh)| {
            k.as_ref()
                .strip_prefix("play-batch-qa-cls-")
                .and_then(|s| s.parse::<u32>().ok())
                .is_some_and(|cid| fh.is_focused(window) && !shown.iter().any(|(sc, _, _)| *sc == cid))
        });
        if unmounting {
            window.focus(&self.fh("play-batch-qa-all", cx));
        }

        let mut u = self.play_ctx(window, cx);
        let mut chips: Vec<AnyElement> = Vec::with_capacity(3 + shown.len());
        for (key, label, target, count) in [
            ("play-batch-qa-all", "All", BatchQaFilter::All, counts.all),
            ("play-batch-qa-det", "With detections", BatchQaFilter::WithDetections, counts.with_detections),
            ("play-batch-qa-empty", "Empty", BatchQaFilter::Empty, counts.empty),
        ] {
            chips.push(u.chip(key, label, cur == target, None, Some(count as u64), move |this, _, cx| {
                let next = if target != BatchQaFilter::All && this.play_batch.qa_filter == target {
                    BatchQaFilter::All
                } else {
                    target
                };
                this.set_play_batch_qa_filter(next, cx);
            }));
        }
        for (idx, (cid, cname, n)) in shown.into_iter().enumerate() {
            let unmount = n == 0 || idx >= MAX_QA_CLASS_CHIPS;
            chips.push(u.chip(
                &format!("play-batch-qa-cls-{cid}"),
                cname,
                cur == BatchQaFilter::ByClass(cid),
                Some(cid),
                Some(n as u64),
                move |this, w, cx| {
                    let clearing = this.play_batch.qa_filter == BatchQaFilter::ByClass(cid);
                    this.set_play_batch_qa_filter(
                        if clearing { BatchQaFilter::All } else { BatchQaFilter::ByClass(cid) },
                        cx,
                    );
                    if clearing && unmount {
                        this.focus_key("play-batch-qa-all", w, cx);
                    }
                },
            ));
        }
        wrap_row(4.).children(chips).into_any_element()
    }

    /// Side-rail body shown when an active batch QA filter excludes the staged frame.
    pub(super) fn play_batch_qa_excluded_rail(
        &self,
        t: &Theme,
        title: &'static str,
        zero_match: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        const RAIL_KEYS: &[&str] = &[
            "play-boxes",
            "play-labels",
            "play-class-all",
            "play-class-clear",
            "play-cmp-class-clear",
            "play-export-png",
            "play-export-png-disabled",
            "play-export-json",
            "play-export-json-disabled",
            "play-copy-json",
            "play-copy-json-disabled",
        ];
        if self.focus.borrow().iter().any(|(k, fh)| {
            let s = k.as_ref();
            fh.is_focused(window)
                && (RAIL_KEYS.contains(&s) || s.starts_with("play-class-") || s.starts_with("det-"))
        }) {
            window.focus(&self.fh("play-batch-qa-all", cx));
        }
        let (badge_text, body_text) = if zero_match {
            (
                "0 matching",
                "No batch images match the active QA filter. Lower confidence or choose Show all in the filmstrip.",
            )
        } else if self.is_play_image_loading() {
            ("Loading…", "Loading the next batch image that matches the active QA filter…")
        } else {
            (
                "Unavailable",
                "The matching batch image could not be loaded. Use Retry or Next image on the stage.",
            )
        };
        div()
            .col()
            .flex_none()
            .child(panel_header(t, title).h(px(32.)).child(text(ty::SM, t.text_tertiary).child(badge_text)))
            .child(section_bar(t, 8.).child(self.play_batch_export_row(window, cx)))
            .child(div().pad(12.).child(muted_wrap(t, body_text)))
            .into_any_element()
    }

    /// Compact batch filmstrip rendered below the Playground stage when 2+ images are loaded.
    pub(super) fn play_batch_filmstrip(
        &mut self,
        t: &Theme,
        stage_w: f32,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let total = self.play_batch.items.len();
        let active = self.play_batch.active.min(total.saturating_sub(1));
        let (running, has_model, compare_on, e2e) =
            (self.play_batch.running, self.play_model.is_some(), self.play_compare_on(), self.play_e2e());
        let eff_class = self.play_batch.effective_class(self.play_class);
        let summary = self.play_batch_summary(e2e);

        let run_disabled = !running && !has_model;
        if running && self.fh("play-batch-run-all", cx).is_focused(window) {
            window.focus(&self.fh("play-batch-cancel", cx));
        } else if !running && self.fh("play-batch-cancel", cx).is_focused(window) {
            window.focus(
                &self.fh(if run_disabled { "play-batch-run-all-disabled" } else { "play-batch-run-all" }, cx),
            );
        } else if !running {
            self.sync_disabled_focus("play-batch-run-all", !run_disabled, window, cx);
        }

        let (prev_btn, next_btn, clear_btn, run_action) = {
            let mut u = self.play_ctx(window, cx);
            let prev = u.ico(
                "play-batch-prev",
                "icons/chevron-left.svg",
                "Previous image (← or [)",
                |a, _, cx| a.step_play_batch(-1, cx),
            );
            let next =
                u.ico("play-batch-next", "icons/chevron-right.svg", "Next image (→ or ])", |a, _, cx| {
                    a.step_play_batch(1, cx)
                });
            let clear = u.ico("play-batch-clear", "icons/x.svg", "Close batch strip", |a, _, cx| {
                a.clear_play_batch();
                cx.notify();
            });
            let act_btn = if running {
                u.btn(
                    "play-batch-cancel",
                    "Cancel",
                    Btn::Danger,
                    "icons/square.svg",
                    BtnState::Tip("Cancel remaining batch inference".into(), Some("Esc")),
                    |a, _, cx| {
                        a.cancel_play_batch();
                        a.toast(Tone::Neutral, "Batch run cancelled", None, cx);
                        cx.notify();
                    },
                )
            } else {
                let all_fresh = has_model && summary.done == total && summary.failed == 0;
                let (label, _, _) = batch_action_labels(compare_on, all_fresh);
                let tip = if compare_on {
                    "Run Model A sequentially across every batch image"
                } else {
                    "Run the active model sequentially across every batch image"
                };
                let kind = if all_fresh || !has_model { Btn::Secondary } else { Btn::Primary };
                u.btn(
                    "play-batch-run-all",
                    label,
                    kind,
                    "icons/play.svg",
                    opt_tip(has_model, tip, "Select a model first"),
                    move |a, _, cx| a.start_play_batch(all_fresh, cx),
                )
            };
            (prev, next, clear, act_btn)
        };

        let model_prefix = if compare_on { "Model A · " } else { "" };
        let status_label = if running {
            let cur = self
                .play_batch
                .items
                .iter()
                .position(|it| matches!(it.status, BatchItemStatus::Running))
                .map_or(summary.done + 1, |i| i + 1);
            format!("{model_prefix}Running {cur} / {total}…")
        } else if summary.failed > 0 {
            format!("{model_prefix}{} / {total} run · {} failed", summary.done, summary.failed)
        } else if summary.done > 0 {
            format!(
                "{model_prefix}{} / {total} run · {}",
                summary.done,
                plural(summary.total_detections, "det")
            )
        } else {
            format!("{total} images ready")
        };

        let qa_counts = self.play_batch_qa_counts(e2e);
        let filtered = self.play_batch_filtered_indices();
        let qa_filter_row = self.play_batch_qa_filter_row(&qa_counts, window, cx);
        let counter_label = if self.play_batch.qa_filter != BatchQaFilter::All {
            if filtered.is_empty() {
                format!("0 / 0 ({total} total)")
            } else if let Some(pos) = filtered.iter().position(|&i| i == active) {
                format!("{} / {} ({total} total)", pos + 1, filtered.len())
            } else {
                format!("{} / {total} · {} match", active + 1, filtered.len())
            }
        } else {
            format!("{} / {total}", active + 1)
        };
        if !filtered.is_empty() && self.fh("play-batch-qa-reset", cx).is_focused(window) {
            window.focus(&self.fh("play-batch-qa-all", cx));
        }

        let max_tiles = batch_filmstrip_max_tiles(stage_w);
        let tile_row = if filtered.is_empty() {
            let show_all =
                self.play_ctx(window, cx).sec("play-batch-qa-reset", "Show all", "", |a, w, cx| {
                    a.set_play_batch_qa_filter(BatchQaFilter::All, cx);
                    a.focus_key("play-batch-qa-all", w, cx);
                });
            row(8.)
                .h(px(32.))
                .child(text(ty::XS, t.text_tertiary).child("No batch images match this QA filter."))
                .child(show_all)
                .into_any_element()
        } else {
            let active_pos = filtered.iter().position(|&i| i == active).unwrap_or(0);
            let start =
                active_pos.saturating_sub(max_tiles / 2).min(filtered.len().saturating_sub(max_tiles));
            let tiles: Vec<AnyElement> = filtered[start..(start + max_tiles).min(filtered.len())]
                .iter()
                .map(|&idx| {
                    let item = &self.play_batch.items[idx];
                    let (is_cur, is_failed) =
                        (idx == active, matches!(item.status, BatchItemStatus::Failed(_)));
                    let (dot_color, count_str, tip_detail) = match &item.status {
                        BatchItemStatus::Pending => (t.text_disabled, "—".into(), "Not run yet".into()),
                        BatchItemStatus::Running => (t.accent_solid, "…".into(), "Detecting…".into()),
                        BatchItemStatus::Failed(err) => {
                            (t.danger_solid, "!".into(), format!("Failed: {err}"))
                        }
                        BatchItemStatus::Done(res) if self.play_res_is_fresh(res, e2e) => {
                            let n = self.play_filter_a(&res.pred.boxes, eff_class).len();
                            (t.success_solid, n.to_string(), plural(n, "detection"))
                        }
                        BatchItemStatus::Done(_) => {
                            (t.text_disabled, "—".into(), "Needs re-run for current settings".into())
                        }
                    };
                    let key = format!("play-batch-item-{idx}");
                    let el = surface(
                        if is_cur { t.bg_active } else { t.bg_raised },
                        if is_cur { t.accent_solid } else { alpha(t.line_default, 0.8) },
                        radius::SM,
                    )
                    .id(SharedString::from(key.clone()))
                    .tooltip(crate::controls::tip(format!("{} · {tip_detail}", item.name.as_ref()), None))
                    .w_fix(124.)
                    .h(px(32.))
                    .px(px(8.))
                    .cursor_pointer()
                    .hover(|s| s.border_color(if is_cur { t.accent_solid } else { t.line_strong }))
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(div().size(px(6.)).rounded_full().flex_none().bg(dot_color))
                    .child(
                        text(ty::XS, if is_cur { t.text_primary } else { t.text_secondary })
                            .mono()
                            .font_weight(if is_cur { FontWeight::MEDIUM } else { FontWeight::NORMAL })
                            .grow_min0()
                            .ellipsis()
                            .child(batch_tile_label(item.name.as_ref()).to_string()),
                    )
                    .child(
                        text(ty::XS, if is_failed { t.danger_text } else { t.text_tertiary })
                            .tnum()
                            .flex_none()
                            .child(count_str),
                    );
                    self.play_ctx(window, cx)
                        .bind(el, &key, radius::SM, move |a, _, cx| a.select_play_batch_item(idx, cx))
                        .into_any_element()
                })
                .collect();
            row(6.).overflow_hidden().children(tiles).into_any_element()
        };

        col(6.)
            .id("play-batch-strip")
            .flex_none()
            .bg(t.bg_panel)
            .rule_t(t)
            .pad_xy(12., 8.)
            .child(
                between(8.)
                    .child(
                        row(6.)
                            .min_w_0()
                            .child(prev_btn)
                            .child(text(ty::SM, t.text_primary).med().tnum().flex_none().child(counter_label))
                            .child(next_btn)
                            .child(
                                text(
                                    ty::XS,
                                    if summary.failed > 0 && !running {
                                        t.danger_text
                                    } else {
                                        t.text_tertiary
                                    },
                                )
                                .tnum()
                                .min_w_0()
                                .ellipsis()
                                .child(status_label),
                            ),
                    )
                    .child(row(6.).flex_none().child(run_action).child(clear_btn)),
            )
            .child(qa_filter_row)
            .child(tile_row)
            .into_any_element()
    }
}
