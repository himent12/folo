//! An entry's page: its header and its result on the five axes.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px, relative,
};

use super::cells::{bar_row, partial_badge};
use super::format::{
    axis_name, axis_text, calibration_none, calibration_why_not, contestant_line, entry_frac, partial_why,
    pct, prf_label,
};
use super::{
    Str, col, grow, hstack, id_div, pad, panel_card_sub, panel_sub, readiness_tone, sm, sm_tnum, tip0, vpad,
    vstack, wrap_gap,
};
use crate::api::{Bench, BenchAxis, BenchEntryStatus, BenchReadiness, BenchResult, Label, time};
use crate::app::FoloApp;
use crate::screens::{detail_header, loading_rows};
use crate::store::Load;
use crate::theme::{Theme, theme, ty};
use crate::ui::*;

fn kv_block<V: Str>(t: &Theme, rows: impl IntoIterator<Item = (SharedString, V)>) -> Div {
    pad(16., 8.).children(rows.into_iter().map(|(k, v)| kv(t, k.as_ref(), sm_tnum(t.text_primary, v))))
}

impl FoloApp {
    pub fn bench_entry_view(
        &mut self,
        bench: &str,
        entry: &str,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        self.ensure_bench(bench, cx);
        if self.bench_unsupported() {
            return self.bench_unsupported_page(&t, "Entry", w, cx);
        }
        let e = self
            .bench
            .entries
            .get(bench)
            .and_then(|l| l.ready())
            .and_then(|l| l.iter().find(|x| x.id == entry))
            .cloned();
        let (Some(e), Some(b)) = (e, self.bench_ready(bench).cloned()) else {
            return self.bench_missing_page(
                &t,
                "Entry",
                "bench-entry-retry",
                ("entry", 5),
                "Entry not found",
                Some(bench),
                w,
                cx,
            );
        };
        let now = self.store.api.now();
        let title = hstack(10.)
            .w_full()
            .min_w_0()
            .child(text(ty::X2XL, t.text_primary).min_w_0().ellipsis().child(e.name.clone()))
            .child(div().flex_none().child(status_badge_of(
                &t,
                StatusKind::of_entry(e.status),
                e.status.label(),
                format!("entry-{}", e.id),
            )))
            .when(e.score.as_ref().is_some_and(|s| s.partial), |d| {
                d.child(div().flex_none().child(partial_badge(
                    &t,
                    partial_why(&e, &b),
                    format!("entry-partial-{}", e.id),
                )))
            });
        let finished = e
            .finished
            .as_deref()
            .and_then(time::parse)
            .map_or(String::new(), |c| format!(" · finished {}", time::ago(c, now)));
        let subtitle = format!(
            "{} · on {} · {} · {} of {} conditions{finished}",
            contestant_line(&e),
            b.name,
            counted(e.images, "image", "images"),
            e.conditions_run,
            b.plan.conditions.len(),
        );
        let finished_count = self
            .bench
            .entries
            .get(bench)
            .and_then(|l| l.ready())
            .map_or(0, |l| l.iter().filter(|x| crate::bench::is_comparable(x)).count());
        let mut actions = Vec::new();
        {
            let mut u = self.bui(t, w, cx);
            if crate::bench::is_comparable(&e) && finished_count >= 2 {
                let (bid, eid) = (b.id.clone(), e.id.clone());
                actions.push(
                    u.btn(
                        "entry-compare",
                        "Compare",
                        Some("icons/git-compare-arrows.svg"),
                        move |this, w, cx| this.open_bench_compare(&bid, Some(&eid), w, cx),
                    )
                    .into_any_element(),
                );
            }
            actions.push(u.board_btn("entry-board", "Leaderboard", b.id.clone()).into_any_element());
        }
        let header = detail_header(&t, title, subtitle, actions);
        if e.status != BenchEntryStatus::Done {
            let msg = match e.status {
                BenchEntryStatus::Failed => e.error.clone().unwrap_or_else(|| "It failed.".into()),
                BenchEntryStatus::Stopped => {
                    "It was stopped before it finished, so nothing was scored.".into()
                }
                _ => format!("{} done. Its result shows here when it finishes.", pct(entry_frac(&e))),
            };
            let tone = if e.status == BenchEntryStatus::Failed { Tone::Danger } else { Tone::Neutral };
            return self.page_frame(
                &t,
                header,
                panel(&t).child(empty_state(&t, "icons/clock.svg", e.status.label(), &msg, tone)),
                cx,
            );
        }
        self.ensure_bench_result(bench, entry, cx);
        let result =
            self.bench.results.get(&(bench.to_string(), entry.to_string())).cloned().unwrap_or_default();
        let retry_anchor = self.retry_anchor("bench-result-retry", result.error().is_some(), cx);
        let body = match result {
            Load::Ready(r) => {
                let images = self.entry_images_panel(&t, &b, &e, &r.accuracy, w, cx);
                vstack(16.)
                    .child(div().children(retry_anchor).child(self.entry_result(&t, &b, &r, w)))
                    .child(images)
                    .into_any_element()
            }
            Load::Failed(err) => {
                let (bid, eid) = (b.id.clone(), e.id.clone());
                let empty = self.bui(t, w, cx).retry_empty(
                    "bench-result-retry",
                    "The result didn't load",
                    &err.message,
                    move |this, _, cx| this.retry_bench_result(&bid, &eid, cx),
                );
                panel(&t).child(empty).into_any_element()
            }
            _ => panel(&t).children(retry_anchor).child(loading_rows(&t, "result", 6)).into_any_element(),
        };
        self.page_frame(&t, header, body, cx)
    }

    fn entry_result(&self, t: &Theme, b: &Bench, r: &BenchResult, w: &Window) -> AnyElement {
        let (t, e, score, two_rows) = (*t, &r.entry, r.entry.score.as_ref(), self.content_width(w) < 960.);
        let kpi = |basis: f32, label: &str, value_el: AnyElement, note: SharedString| {
            let cell = pad(16., 14.).min_w_0().overflow_hidden().child(
                vstack(4.)
                    .min_w_0()
                    .child(kpi_label(&t, label).min_w_0().ellipsis())
                    .child(value_el)
                    .child(kpi_note(&t).ellipsis().child(note)),
            );
            if two_rows { cell.flex_1() } else { cell.flex_grow().flex_basis(relative(basis)) }
        };
        let mut tiles = Vec::with_capacity(6);
        tiles.push(kpi(
            0.2,
            "Score",
            metric(
                &t,
                score.map_or(SharedString::from("–"), |s| format!("{:.1}", s.total).into()),
                "/ 100",
                KPI_HEADLINE,
                KPI_UNIT,
            )
            .into_any_element(),
            if score.is_some_and(|s| s.partial) {
                "Partial: over what was measured"
            } else {
                "All five axes measured"
            }
            .into(),
        ));
        for a in BenchAxis::ALL {
            let s = score.and_then(|s| s.axes.iter().find(|x| x.axis == a)).copied();
            let detail: SharedString = match a {
                BenchAxis::Accuracy => format!("mAP50-95 {}", f3(r.accuracy.map50_95)).into(),
                BenchAxis::Robustness => r.robustness.as_ref().map_or("conditions not run".into(), |x| {
                    format!("{} accuracy kept", pct(x.retention)).into()
                }),
                BenchAxis::SelfLabeling => match r.self_labeling.readiness {
                    BenchReadiness::Ready => "ready to self-label".into(),
                    BenchReadiness::Partial => "partly ready".into(),
                    BenchReadiness::NotReady => "not ready".into(),
                },
                BenchAxis::Calibration => r
                    .calibration
                    .as_ref()
                    .map_or_else(|| calibration_none(e).into(), |c| format!("ECE {}", f3(c.ece)).into()),
                BenchAxis::Localization => r
                    .localization
                    .mean_iou
                    .map_or("nothing correct".into(), |m| format!("mean IoU {}", f3(m)).into()),
            };
            let val_el = div()
                .h(px(KPI_HEADLINE.line))
                .flex()
                .items_end()
                .child(
                    metric(&t, axis_text(s.and_then(|s| s.value)), "", KPI_VALUE, KPI_UNIT)
                        .pb(px(baseline_lift(KPI_HEADLINE, KPI_VALUE))),
                )
                .into_any_element();
            tiles.push(kpi(
                0.12,
                &format!("{} · {}", axis_name(a), pct(s.map_or(a.weight(), |s| s.weight))),
                val_el,
                detail,
            ));
        }
        let kpis = if two_rows {
            let mut it = tiles.into_iter();
            panel(&t)
                .flex()
                .flex_col()
                .child(div().flex().w_full().children(it.by_ref().take(3)))
                .child(div().flex().w_full().border_t_1().border_color(t.line_subtle).children(it))
        } else {
            panel(&t).flex().children(tiles)
        };

        let (acc, opt) =
            (&r.accuracy, |v: Option<f32>| v.map_or(SharedString::from("–"), |x| f3(x).into()));
        let mut acc_rows: Vec<(SharedString, String)> = vec![
            (
                "mAP50-95".into(),
                format!("{}  ({} – {}, 95%)", f3(acc.map50_95), f3(acc.ci95[0]), f3(acc.ci95[1])),
            ),
            ("mAP50 · mAP75".into(), format!("{} · {}", f3(acc.map50), f3(acc.map75))),
            (prf_label(acc).into(), format!("{} · {} · {}", f3(acc.precision), f3(acc.recall), f3(acc.f1))),
            (
                "Small · medium · large".into(),
                format!("{} · {} · {}", opt(acc.map_small), opt(acc.map_medium), opt(acc.map_large)),
            ),
        ];
        if let Some(s) = &e.speed {
            acc_rows.push((
                "Speed".into(),
                format!("{:.1} ms/image on {}", s.ms_per_image, device_label(&s.device)),
            ));
        }
        let accuracy =
            panel_card_sub(&t, 320., "Accuracy", "on the unchanged images").child(kv_block(&t, acc_rows));
        let sl = &r.self_labeling;
        let thr: SharedString = if !e.scored {
            "none (no confidences)".into()
        } else {
            sl.threshold.map_or_else(
                || "never reaches the target".into(),
                |c| format!("confidence {}", fmt_conf(c)).into(),
            )
        };
        let self_label = panel(&t)
            .flex_1()
            .min_w(px(320.))
            .child(panel_header(&t, "Self-labeling").child(badge(
                &t,
                sl.readiness.label(),
                readiness_tone(sl.readiness),
            )))
            .child(kv_block(
                &t,
                [
                    ("Threshold".into(), thr),
                    (
                        format!("Precision (target {})", pct(sl.target_precision)).into(),
                        pct(sl.precision).into(),
                    ),
                    ("Objects it labels".into(), pct(sl.recall).into()),
                    ("Labels per image".into(), format!("{:.1}", sl.labels_per_image).into()),
                    ("Mean IoU of right labels".into(), opt(sl.mean_iou)),
                ],
            ));

        let robustness = r.robustness.as_ref().map(|rob| {
            let rows = rob.conditions.iter().map(|c| {
                let sev = c
                    .points
                    .iter()
                    .map(|p| format!("S{} {}", p.severity, f3(p.map50_95)))
                    .collect::<Vec<_>>()
                    .join(" · ");
                let color = if c.retention >= 0.8 {
                    t.success_solid
                } else if c.retention >= 0.5 {
                    t.warning_solid
                } else {
                    t.danger_solid
                };
                col()
                    .py(px(4.))
                    .child(bar_row(
                        &t,
                        self.bench_condition_name(&c.condition),
                        c.retention,
                        pct(c.retention),
                        color,
                    ))
                    .child(div().pl(px(152.)).child(sm_tnum(t.text_tertiary, sev).ellipsis()))
            });
            panel_sub(
                &t,
                "Robustness",
                format!("keeps {} of its accuracy under the plan's conditions", pct(rob.retention)),
            )
            .child(pad(16., 8.).children(rows))
        });

        let classes = panel_card_sub(&t, 320., "Per class", "AP50-95")
            .child(pad(16., 8.).children(acc.per_class.iter().map(|c| {
                let name =
                    b.classes.get(c.class as usize).cloned().unwrap_or_else(|| format!("class {}", c.class));
                hstack(8.).child(class_swatch(&t, c.class, 10.)).child(grow().child(bar_row(
                    &t,
                    format!("{name} · {}", int(c.truths)),
                    c.map50_95,
                    f3(c.map50_95),
                    t.class_on(c.class, crate::theme::Surface::Panel),
                )))
            })))
            .when(!e.missing_classes.is_empty(), |d| {
                d.child(div().px(px(16.)).pb(px(10.)).child(sm(
                    t.warning_text,
                    format!("The model doesn't know {}: AP 0 on those.", e.missing_classes.join(", ")),
                )))
            });

        let calib_sub = r.calibration.as_ref().map_or(calibration_none(e), |c| {
            format!("ECE {} over {} detections", f3(c.ece), int(c.detections))
        });
        let calib = panel_card_sub(&t, 320., "Calibration", calib_sub);
        let calib = match &r.calibration {
            Some(c) => calib
                .child(pad(16., 8.).children(c.bins.iter().filter(|b| b.count > 0).map(|bin| {
                    let p = bin.precision.unwrap_or(0.);
                    let col = if bin.confidence.is_some_and(|c| (c - p).abs() <= 0.1) { t.success_solid } else { t.warning_solid };
                    bar_row(&t, format!("{:.1}–{:.1} · {}", bin.lo, bin.hi, int(bin.count)), p, pct(p), col)
                })))
                .child(div().px(px(16.)).pb(px(10.)).child(sm(t.text_tertiary, "Share right per confidence band: a trustworthy model is right about as often as it is sure.").whitespace_normal())),
            None => calib.child(pad(16., 12.).child(sm(t.text_tertiary, format!("{} Calibration is left out of the score.", calibration_why_not(e))).whitespace_normal())),
        };

        let loc = &r.localization;
        let (peak, bins) =
            (loc.histogram.iter().copied().max().unwrap_or(0).max(1), loc.histogram.len().max(1));
        let hist = div().h(px(64.)).flex().items_end().gap(px(3.)).children(
            loc.histogram.iter().enumerate().map(|(i, &n)| {
                id_div(format!("loc-bin-{i}"))
                    .flex_1()
                    .h_full()
                    .flex()
                    .flex_col()
                    .justify_end()
                    .rounded_t(px(2.))
                    .hover(|s| s.bg(t.bg_hover))
                    .tooltip(tip0(iou_bin_tooltip(i, bins, n, loc.matches)))
                    .child(
                        div()
                            .w_full()
                            .h(relative(n as f32 / peak as f32))
                            .min_h(px(1.))
                            .rounded_t(px(2.))
                            .bg(if n > 0 { t.accent_fill() } else { t.line_subtle }),
                    )
            }),
        );
        let localization = panel_card_sub(
            &t,
            320.,
            "Localization",
            loc.mean_iou.map_or("nothing correct".into(), |m| {
                format!("mean IoU {} over {} matches", f3(m), int(loc.matches))
            }),
        )
        .child(
            vpad(6., 16., 12.).child(hist).child(
                div()
                    .flex()
                    .justify_between()
                    .child(sm(t.text_tertiary, "IoU 0.5"))
                    .child(sm(t.text_tertiary, "1.0")),
            ),
        );

        vstack(16.)
            .child(kpis)
            .child(wrap_gap(16.).child(accuracy).child(self_label))
            .children(robustness)
            .child(
                wrap_gap(16.)
                    .child(classes)
                    .child(vstack(16.).flex_1().min_w(px(320.)).child(calib).child(localization)),
            )
            .into_any_element()
    }
}

/// Tooltip label for one IoU localization histogram bin spanning `0.50..=1.00`.
pub(crate) fn iou_bin_tooltip(index: usize, bins: usize, count: u64, total_matches: u64) -> String {
    let bins = bins.max(1);
    let (lo, hi) = (0.5 + 0.5 * (index as f32 / bins as f32), 0.5 + 0.5 * ((index + 1) as f32 / bins as f32));
    if total_matches > 0 {
        format!(
            "IoU {lo:.2}–{hi:.2} · {} ({:.0}%)",
            counted(count, "match", "matches"),
            (count as f64 / total_matches as f64) * 100.
        )
    } else {
        format!("IoU {lo:.2}–{hi:.2} · 0 matches")
    }
}

#[cfg(test)]
mod tests {
    use super::iou_bin_tooltip;

    #[test]
    fn iou_bin_tooltip_formats_range_count_and_share() {
        assert_eq!(iou_bin_tooltip(0, 10, 5, 20), "IoU 0.50–0.55 · 5 matches (25%)");
        assert_eq!(iou_bin_tooltip(9, 10, 1, 20), "IoU 0.95–1.00 · 1 match (5%)");
        assert_eq!(iou_bin_tooltip(3, 10, 0, 0), "IoU 0.65–0.70 · 0 matches");
    }
}
