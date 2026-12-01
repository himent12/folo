//! Hyperparameter & outcome diff table for Multi-Run Compare (`Route::RunCompare`).

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::compare::{run_slot_color, slot_swatch};
use super::compare_data::{HyperparamRow, best_map_winners, hyperparam_rows_with_arch};
use super::{RunDivExt, delta_color, duration_of, hstack, hwrap, vstack};
use crate::api::{Run, time};
use crate::app::FoloApp;
use crate::controls::tip;
use crate::theme::{Theme, ty};
use crate::ui::*;

/// Badge label for the highest-mAP run in the comparison table.
pub(crate) fn compare_best_badge_label(same_ds: bool) -> &'static str {
    if same_ds { "best" } else { "best in dataset" }
}

impl FoloApp {
    pub(super) fn run_compare_table(
        &mut self,
        t: &Theme,
        chosen: &[Run],
        same_ds: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let now = self.store.api.now();
        let (lead_w, col_gap) = if self.content_width(window) < 880. { (120., 8.) } else { (164., 12.) };

        let mut head = div()
            .flex()
            .items_end()
            .gap(px(col_gap))
            .pad_xy(16., 10.)
            .rule_b(&t)
            .child(div().w_fix(lead_w).child(caption(&t, "Setting")));
        {
            let mut ui = self.ui_ctx(window, cx);
            for (slot, r) in chosen.iter().enumerate() {
                let role = if slot == 0 {
                    div()
                        .h(px(crate::theme::size::CONTROL_MD))
                        .flex()
                        .items_center()
                        .child(text(ty::SM, t.accent_text).child("Baseline"))
                        .into_any_element()
                } else {
                    let rid = r.id.clone();
                    ui.sec(&format!("run-cmp-base-{}", r.id), "Make baseline", None, move |this, _, cx| {
                        this.run_compare_make_baseline(&rid, cx)
                    })
                    .into_any_element()
                };
                head = head.child(
                    vstack(4.)
                        .flex_1()
                        .min_w(px(110.))
                        .items_end()
                        .child(
                            hstack(6.)
                                .justify_end()
                                .w_full()
                                .min_w_0()
                                .child(slot_swatch(run_slot_color(&t, slot), slot))
                                .child(
                                    text(ty::SM, t.text_primary)
                                        .med()
                                        .flex_shrink()
                                        .min_w_0()
                                        .ellipsis()
                                        .child(r.name.clone()),
                                ),
                        )
                        .child(role),
                );
            }
        }

        let row_frame =
            |label: &str, bold: bool, cells: Vec<AnyElement>| {
                hstack(col_gap)
                    .pad_xy(16., 10.)
                    .rule_b(&t)
                    .child(
                        text(ty::SM, if bold { t.text_primary } else { t.text_secondary })
                            .when(bold, |d| d.font_weight(FontWeight::SEMIBOLD))
                            .w_fix(lead_w)
                            .ellipsis()
                            .child(label.to_string()),
                    )
                    .children(cells.into_iter().map(|c| {
                        div().flex_1().min_w(px(110.)).overflow_hidden().flex().justify_end().child(c)
                    }))
            };

        let winners = best_map_winners(chosen);
        let base_best = chosen.first().and_then(|r| r.best.as_ref().map(|b| b.map50_95));
        let status_cells = chosen
            .iter()
            .map(|r| status_dot(&t, r, &format!("cmp-st-{}", r.id)).into_any_element())
            .collect();
        let best_cells = chosen
            .iter()
            .enumerate()
            .map(|(i, r)| match &r.best {
                None => text(ty::SM, t.text_tertiary).child("–").into_any_element(),
                Some(b) => {
                    let delta = (i > 0 && same_ds)
                        .then(|| {
                            base_best.map(|bv| {
                                let (s, dir) = score_delta(b.map50_95 - bv);
                                text(ty::XS, delta_color(&t, dir)).tnum().child(s)
                            })
                        })
                        .flatten();
                    let best_badge = winners[i].then(|| {
                        let tip_text = if same_ds {
                            format!("Highest mAP50-95 among compared runs ({})", f3(b.map50_95))
                        } else {
                            format!(
                                "Highest mAP50-95 among compared runs on {}",
                                self.store.run_dataset_name(r)
                            )
                        };
                        div()
                            .id(SharedString::from(format!("cmp-best-badge-{}", r.id)))
                            .flex_none()
                            .tooltip(tip(tip_text, None))
                            .child(badge(&t, compare_best_badge_label(same_ds), Tone::Success))
                    });
                    vstack(1.)
                        .items_end()
                        .child(
                            hwrap(6.).justify_end().children(best_badge).child(
                                text(ty::MD, t.text_primary)
                                    .tnum()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(f3(b.map50_95)),
                            ),
                        )
                        .child(
                            hstack(6.)
                                .children(delta)
                                .child(text(ty::XS, t.text_tertiary).tnum().child(format!("ep {}", b.epoch))),
                        )
                        .into_any_element()
                }
            })
            .collect();
        let pr_cells = chosen
            .iter()
            .map(|r| {
                let val = r.best.as_ref().and_then(|b| {
                    self.ready_run_data(&r.id)?
                        .metrics
                        .epochs
                        .iter()
                        .find(|e| e.epoch == b.epoch)
                        .map(|e| &e.val)
                });
                match val {
                    Some(v) => text(ty::SM, t.text_primary)
                        .tnum()
                        .child(format!("{} · {}", f3(v.precision), f3(v.recall)))
                        .into_any_element(),
                    None => text(ty::SM, t.text_tertiary).child("–").into_any_element(),
                }
            })
            .collect();
        let epoch_cells = chosen
            .iter()
            .map(|r| {
                text(ty::SM, t.text_primary)
                    .tnum()
                    .child(format!("{} / {}", r.epoch, r.epochs))
                    .into_any_element()
            })
            .collect();
        let dur_cells = chosen
            .iter()
            .map(|r| {
                text(ty::SM, t.text_secondary)
                    .tnum()
                    .child(duration_of(r, now).map_or_else(|| "–".into(), time::duration))
                    .into_any_element()
            })
            .collect();

        let all_hp = hyperparam_rows_with_arch(
            chosen,
            |r| self.store.run_dataset_name(r),
            |w| self.model_name_or_id(w),
            |r| self.store.run_arch(r),
        );
        let diff_rows: Vec<&HyperparamRow> = all_hp.iter().filter(|r| r.differs).collect();
        let same_rows: Vec<&HyperparamRow> = all_hp.iter().filter(|r| !r.differs).collect();
        let show_same = self.run_compare.show_identical;

        let hp_row = |hp: &HyperparamRow, show_diff: bool| {
            let is_sci = hp.label == "Learning rate";
            let cells = hp
                .values
                .iter()
                .enumerate()
                .map(|(i, val)| {
                    let off = show_diff && hp.off_base[i];
                    let col = if show_diff && (i == 0 || off) { t.text_primary } else { t.text_tertiary };
                    let value_el = if is_sci {
                        sci(ty::SM, col, val.clone()).when(off, |d| d.med()).min_w_0().into_any_element()
                    } else {
                        text(ty::SM, col)
                            .when(off, |d| d.med())
                            .min_w_0()
                            .tnum()
                            .ellipsis()
                            .child(val.clone())
                            .into_any_element()
                    };
                    div()
                        .id(SharedString::from(format!("cmp-hp-{}-{}", hp.label, chosen[i].id)))
                        .row_end()
                        .when(show_diff, |d| d.gap(px(6.)))
                        .min_w_0()
                        .when(val.chars().count() > 10, |d| d.tooltip(tip(val.clone(), None)))
                        .when(off, |d| {
                            d.child(div().size(px(6.)).flex_none().rounded_full().bg(t.accent_solid))
                        })
                        .child(value_el)
                        .into_any_element()
                })
                .collect();
            row_frame(hp.label, false, cells)
        };

        let mut rows = div()
            .col()
            .child(row_frame("Status", false, status_cells))
            .child(row_frame("Best mAP50-95", true, best_cells))
            .child(row_frame("Precision · recall", false, pr_cells))
            .child(row_frame("Epochs", false, epoch_cells))
            .child(row_frame("Duration", false, dur_cells))
            .children(diff_rows.iter().map(|hp| hp_row(hp, true)));

        if !same_rows.is_empty() {
            let n = same_rows.len();
            let lbl = format!(
                "{} {} identical {}",
                if show_same { "Hide" } else { "Show" },
                n,
                if n == 1 { "setting" } else { "settings" }
            );
            let ic = if show_same { "icons/chevron-up.svg" } else { "icons/chevron-down.svg" };
            let toggle = self.ui_ctx(window, cx).sec("run-cmp-same-toggle", lbl, Some(ic), |this, _, cx| {
                this.run_compare.show_identical = !this.run_compare.show_identical;
                cx.notify();
            });
            rows = rows
                .child(div().pad_xy(16., 6.).rule_b(&t).child(toggle))
                .when(show_same, |d| d.children(same_rows.iter().map(|hp| hp_row(hp, false))));
        }

        let diff_summary = format!(
            "{} {}",
            counted(diff_rows.len() as u64, "setting", "settings"),
            if diff_rows.len() == 1 { "differs" } else { "differ" }
        );
        panel(&t)
            .overflow_hidden()
            .child(
                panel_header(&t, "Hyperparameters & results")
                    .child(text(ty::SM, t.text_tertiary).child(diff_summary)),
            )
            .child(head)
            .child(rows)
            .into_any_element()
    }
}
