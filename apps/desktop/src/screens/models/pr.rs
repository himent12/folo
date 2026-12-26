//! The precision-recall panel: the plot on the left seven twelfths, the per-class table on the right
//! five as its legend. Every class is a thin context line, the mean over all classes is in ink, and
//! a hovered or pinned class is drawn in its class hue (one rule at 3 classes and at 80).

use std::rc::Rc;
use std::sync::Arc;

use crate::screens::kit::prelude::*;
use folo_ui::AccessibleRole;

use super::{class_name, row, wrap_between, wrap_row};
use crate::api::{Model, ModelEval, PrCurve, Split};
use crate::app::FoloApp;
use crate::charts::{HoverFn, LineChart, Series, line_chart};
use crate::controls::{Btn, tip};
use crate::screens::playground::{calibrated_classes, fmt_threshold};
use crate::store::Load;
use crate::theme::{radius, theme};
use crate::ui::*;

const PLOT_H: f32 = 300.;

/// A curve without its zero tail: evaluators pad it with precision 0 up to recall 1, which no
/// detector reached.
pub(super) fn trim_tail(mut pts: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    let end = pts.iter().rposition(|p| p.1 > 0.).map_or(0, |i| i + 1);
    pts.truncate(end);
    pts
}

/// The mean precision-recall curve over every class: at each recall step of the shared grid, the
/// classes' mean precision (as Studio computes it from `/eval`).
pub(super) fn mean_curve(pr: &[PrCurve]) -> Vec<(f32, f32)> {
    let Some(first) = pr.first() else { return Vec::new() };
    let n = pr.len() as f32;
    let pts = first
        .recall
        .iter()
        .enumerate()
        .map(|(i, &x)| (x, pr.iter().map(|c| c.precision.get(i).copied().unwrap_or(0.)).sum::<f32>() / n))
        .collect();
    trim_tail(pts)
}

/// The operating points on the chart as (recall, precision, class; None for the whole model): each
/// lit class's from this evaluation, else the whole model's from its run's stored metrics.
pub(super) fn operating_dots(m: &Model, ev: &ModelEval, lit: &[u32]) -> Vec<(f32, f32, Option<u32>)> {
    let whole =
        super::detail::run_metrics(m).filter(|_| lit.is_empty()).map(|mm| (mm.recall, mm.precision, None));
    let classes = ev
        .per_class
        .iter()
        .filter(|c| lit.contains(&c.class))
        .map(|c| (c.recall, c.precision, Some(c.class)));
    whole.into_iter().chain(classes).collect()
}

// Describe the same values as the plotted legend without publishing private class names.
fn pr_readout(
    recall: Option<f32>,
    mean: &crate::charts::Points,
    curves: &[(u32, crate::charts::Points)],
    lit: &[u32],
) -> String {
    let Some(r) = recall else { return "Use the arrow keys to inspect precision at a recall value.".into() };
    let value = |p: &crate::charts::Points| {
        crate::charts::value_near(p, r, 1.).map_or("unavailable".to_string(), |x| format!("{x:.3}"))
    };
    let mut out = format!("Recall {r:.2}. All classes precision {}.", value(mean));
    for &id in lit {
        if let Some((_, points)) = curves.iter().find(|(c, _)| *c == id) {
            out.push_str(&format!(" Class {} precision {}.", u64::from(id) + 1, value(points)));
        }
    }
    out
}

impl FoloApp {
    /// Class id of the currently focused per-class table row (`pc-row-<class>`), if any.
    pub(super) fn focused_pc_class(&self, window: &Window, cx: &Context<Self>) -> Option<u32> {
        let active = window.focused(cx)?;
        self.focus.borrow().iter().find_map(|(k, fh)| {
            (fh == &active).then(|| k.as_ref().strip_prefix("pc-row-")?.parse::<u32>().ok()).flatten()
        })
    }

    /// The class isolated on the PR chart: the hovered row, else the focused one, else the pin.
    pub(super) fn pr_isolated(&self, ev: &ModelEval, focused_class: Option<u32>) -> Option<u32> {
        let focused = focused_class.filter(|c| ev.pr.iter().any(|p| p.class == *c));
        let lead = if self.kb { focused.or(self.pr_focus) } else { self.pr_focus.or(focused) };
        lead.or(self.pr_pin).filter(|c| ev.pr.iter().any(|p| p.class == *c))
    }

    pub(super) fn pr_panel(
        &mut self,
        m: &Model,
        ev: &Arc<ModelEval>,
        prepared: &Arc<super::eval_cache::PreparedEval>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let focused_class = self.focused_pc_class(window, cx);
        let iso = self.pr_isolated(ev, focused_class);
        let mut lit = Vec::new();
        for c in [self.pr_pin.filter(|c| ev.pr.iter().any(|p| p.class == *c)), iso].into_iter().flatten() {
            if !lit.contains(&c) {
                lit.push(c);
            }
        }
        let curves = &prepared.pr_curves;
        let mean = &prepared.pr_mean;
        let cached_names: Vec<folo_ui::SharedString> = self
            .model_eval_cache
            .confusion_labels(&m.classes, m.classes.len())
            .iter()
            .take(m.classes.len())
            .cloned()
            .collect();
        let name = |c: u32| -> folo_ui::SharedString {
            cached_names.get(c as usize).cloned().unwrap_or_else(|| class_name(&m.classes, c as usize).into())
        };
        let mut series: Vec<Series> = Vec::with_capacity(curves.len() + 1);
        for (c, pts) in curves {
            if !lit.contains(c) {
                series.push(Series::new(name(*c), t.chart_context, pts.clone()).width(1.));
            }
        }
        series.push(Series::new("All classes", t.text_primary, mean.clone()).width(2.));
        for &c in &lit {
            if let Some((_, pts)) = curves.iter().find(|(k, _)| *k == c) {
                series.push(Series::new(name(c), t.class_stroke(c), pts.clone()).width(2.));
            }
        }
        let view = cx.entity().downgrade();
        let on_hover: HoverFn = Rc::new(move |f, _, cx| {
            view.update(cx, |this, cx| {
                if this.pr_hover != f {
                    this.pr_hover = f;
                    cx.notify();
                }
            })
            .ok();
        });
        let mut chart = LineChart::new("pr-curve", series);
        (chart.x_range, chart.y_range, chart.x_ticks) = (Some((0., 1.)), Some((0., 1.)), Some(4));
        (chart.x_fmt, chart.x_name, chart.axis_titles) =
            (|v| format!("{v:.2}"), "recall", Some(("Recall", "Precision")));
        chart.dots = operating_dots(m, ev, &lit)
            .into_iter()
            .map(|(r, p, c)| (r, p, c.map_or(t.text_primary, |c| t.class_stroke(c))))
            .collect();
        chart.ease_key = crate::charts::ease_key(&m.id);
        // Leave room for the Recall axis, even when the operating point wraps in the KPI strip.
        let plot_h = (f32::from(window.viewport_size().height) - 396.).clamp(216., PLOT_H);
        (chart.height, chart.hover, chart.on_hover, chart.readout) =
            (plot_h, self.pr_hover, Some(on_hover), false);

        let hover = self.pr_hover;
        let reading =
            |label: folo_ui::SharedString, swatch: Div, pts: &crate::charts::Points, rest: Option<f32>| {
                let v = match hover {
                    Some(hx) => {
                        crate::charts::value_near(pts, hx, 1.).map_or("–".into(), |p| format!("P {p:.3}"))
                    }
                    None => rest.map_or("–".into(), |a| format!("AP50 {a:.3}")),
                };
                row(6.).child(swatch).child(sm(t.text_secondary, label)).child(sm_tnum(t.text_primary, v))
            };
        let mut legend = div().wrap_gaps(16., 4.).min_h(px(28.)).px(px(16.)).pt(px(8.)).child(reading(
            "All classes".into(),
            line_swatch(t.text_primary, false, false, 2.),
            mean,
            super::detail::run_metrics(m).map(|x| x.map50),
        ));
        for &c in &lit {
            if let Some((_, pts)) = curves.iter().find(|(k, _)| *k == c) {
                let ap = ev.pr.iter().find(|p| p.class == c).map(|p| p.ap50);
                legend =
                    legend.child(reading(name(c), line_swatch(t.class_stroke(c), false, false, 2.), pts, ap));
            }
        }
        if let Some(r) = hover {
            legend = legend.child(sm_tnum(t.text_tertiary, format!("at recall {r:.2}")));
        }
        let plot = div().col().min_w_0().child(legend).child(self.chart_group(
            "pr-chart",
            0.01,
            1.0,
            crate::controls::Cursor::Pr,
            div().pl(px(12.)).pr(px(8.)).py(px(8.)).child(line_chart(&t, chart))
                .when(window.accessibility_requested(), |d| d.accessible(
                    "Precision and recall",
                    AccessibleRole::Chart {
                        value: pr_readout(hover, mean, curves, &lit).into(),
                        help: "Left and Right change recall. Hold Shift for larger steps. Escape clears the reading.",
                    },
                )),
            window,
            cx,
        ));
        let stacked = self.content_width(window) < 940.;
        let table = self.class_table(m, ev, &lit, focused_class, !stacked, window, cx);
        let best_conf = super::recommended_conf(m, Some(ev));
        let cal_dataset = ev.dataset_id.clone().or_else(|| {
            m.run_id.as_deref().and_then(|rid| self.store.run(rid)).map(|r| r.config.dataset_id.clone())
        });
        let cal_split = ev.split.unwrap_or_else(|| {
            cal_dataset
                .as_deref()
                .and_then(|id| self.store.dataset_summary(id))
                .filter(|d| d.splits.val == 0)
                .map_or(Split::Val, |_| Split::Train)
        });
        let cal_state = self.store.calibrations.get(&m.id).cloned();
        let cal_loading = matches!(cal_state, Some(Load::Loading));
        let cal_ready = matches!(&cal_state, Some(Load::Ready(cal)) if super::useful_calibration(cal));

        let (cal_btn, open_pg_btn) = {
            let mut u = self.kit(window, cx);
            let cal_btn = (self.store.supports_threshold_calibration() && cal_dataset.is_some()).then(|| {
                let (mid, dsid) = (m.id.clone(), cal_dataset.clone().unwrap());
                if cal_loading {
                    u.dis(
                        "pr-calibrate-thresholds",
                        "Calibrating…",
                        Btn::Secondary,
                        "icons/sliders-horizontal.svg",
                        "Computing per-class optimal F1 thresholds",
                    )
                } else {
                    u.sec(
                        "pr-calibrate-thresholds",
                        if cal_ready { "Recalibrate" } else { "Calibrate thresholds" },
                        "icons/sliders-horizontal.svg",
                        move |t, _, cx| {
                            t.calibrate_model_thresholds(mid.clone(), dsid.clone(), cal_split, cx)
                        },
                    )
                    .tooltip(tip("Run per-class optimal F1 confidence sweep via POST /api/val", None))
                }
                .into_any_element()
            });
            let mid = m.id.clone();
            let open_pg_btn = (cal_ready || best_conf.is_some()).then(|| {
                u.btn(
                    "pr-open-playground",
                    if cal_ready { "Use calibrated cutoffs" } else { "Use best F1 cutoff" },
                    if cal_ready { Btn::Primary } else { Btn::Secondary },
                    "icons/scan-eye.svg",
                    move |t, w, cx| t.open_model_in_playground(mid.clone(), true, w, cx),
                )
                .tooltip(tip(
                    if cal_ready {
                        "Open in Playground with calibrated per-class thresholds applied"
                    } else {
                        "Open in Playground at this model's best F1 operating threshold"
                    },
                    None,
                ))
                .into_any_element()
            });
            (cal_btn, open_pg_btn)
        };

        let bar_style = |d: Div, bg: folo_ui::Hsla| d.pad_xy(16., 8.).rule_b(&t).bg(bg);
        let cal_bar: Option<AnyElement> = match cal_state {
            Some(Load::Ready(cal)) if !cal_ready => Some(
                bar_style(row(8.), t.bg_raised)
                    .child(muted_wrap(
                        &t,
                        if cal.is_empty() {
                            "No ground-truth boxes in this split to calibrate per-class thresholds."
                        } else {
                            "Calibration found no useful confidence threshold on this split."
                        },
                    ))
                    .into_any_element(),
            ),
            Some(Load::Ready(cal)) => {
                let mid_copy = m.id.clone();
                let copy_btn = self.kit(window, cx).sec(
                    "pr-copy-thresholds",
                    "Copy JSON",
                    "icons/copy.svg",
                    move |t, _, cx| t.copy_model_calibration_json(&mid_copy, cx),
                );
                let count = calibrated_classes(&cal).count();
                let extra = count.saturating_sub(6);
                let chips = calibrated_classes(&cal).take(6).map(|ct| {
                    row(4.)
                        .pad_xy(6., 2.)
                        .surface_box(t.bg_inset, t.line_subtle, radius::SM)
                        .child(div().size(px(6.)).rounded_full().bg(t.class_stroke(ct.class)))
                        .child(xs(t.text_secondary, name(ct.class)))
                        .child(xs_tnum(t.text_primary, fmt_threshold(ct.best_conf)))
                });
                Some(
                    bar_style(wrap_between(10.), t.bg_raised)
                        .child(
                            wrap_row(8.)
                                .child(
                                    sm_tnum(
                                        t.text_primary,
                                        format!(
                                            "Calibrated · global {} · macro F1 {:.3}",
                                            fmt_threshold(cal.global.best_conf),
                                            cal.macro_f1
                                        ),
                                    )
                                    .med(),
                                )
                                .children(chips)
                                .child_if(extra > 0, || xs(t.text_tertiary, format!("+{extra} more")))
                                .child_if(count < cal.per_class.len(), || {
                                    sm_wrap(t.text_secondary, "Classes with zero F1 use the global cutoff.")
                                }),
                        )
                        .child(copy_btn)
                        .into_any_element(),
                )
            }
            Some(Load::Failed(err)) => {
                let retry_btn = cal_dataset.map(|dsid| {
                    let mid = m.id.clone();
                    self.kit(window, cx).retry("pr-retry-calibrate", move |t, _, cx| {
                        t.calibrate_model_thresholds(mid.clone(), dsid.clone(), cal_split, cx)
                    })
                });
                Some(
                    bar_style(row(8.).justify_between(), t.danger_muted)
                        .child(
                            sm_wrap(t.danger_text, format!("Threshold calibration failed: {}", err.message))
                                .grow(),
                        )
                        .children(retry_btn)
                        .into_any_element(),
                )
            }
            _ => None,
        };

        let header_meta = match best_conf {
            Some(c) => format!("IoU 0.50 · best F1 @ {}", fmt_threshold(c)),
            None if ev.best_f1_conf.is_some() => "IoU 0.50 · no useful threshold".into(),
            None => "IoU 0.50".into(),
        };
        // The keyboard ring extends four pixels past the plot at the panel edges.
        panel(&t)
            .col()
            .grow()
            .child(
                panel_header(&t, "Precision–recall").child(
                    wrap_row(8.).child(caption(&t, &header_meta)).children(cal_btn).children(open_pg_btn),
                ),
            )
            .children(cal_bar)
            .child(if stacked {
                div().col().pair(plot, div().rule_t(&t).child(table))
            } else {
                div().flex().pair(
                    div().flex_grow().flex_basis(folo_ui::relative(7. / 12.)).min_w_0().child(plot),
                    div()
                        .flex_grow()
                        .flex_basis(folo_ui::relative(5. / 12.))
                        .min_w_0()
                        .col()
                        .rule_l(&t)
                        .child(table),
                )
            })
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, mock::MockBackend};

    #[test]
    fn keyboard_focus_surrounds_the_entire_precision_recall_chart() {
        use crate::app::Route;
        use crate::app::test_helpers::{AppHarness, mock, quads_in, rect_of, sp};

        for (width, height, scale) in [(960., 900., 1.), (1280., 800., 1.), (1280., 800., 1.5)] {
            let mut h = AppHarness::open_scaled(mock(), width, height, scale);
            h.nav(Route::Model("m_44c0".into()));
            h.drive_frame(|app, win, cx| {
                app.kb = true;
                app.focus_key("pr-chart", win, cx);
                cx.notify();
            });
            let focus = h.theme(|t| t.focus);
            let rings = quads_in(h.scene(), |q| {
                q.border_color == focus && sp(q.border_widths.top) >= 2. && sp(q.bounds.size.width) > 140.
            });
            // At fractional scale the four painted border bands can differ by an
            // f32 rounding error. Check their combined extent in device pixels.
            let ring = rings.first().expect("missing chart focus ring");
            let painted = rings.iter().fold(ring.clip, |clip, q| clip.union(&q.clip));
            let edges = |b| {
                let (x, y, right, bottom) = rect_of(b);
                [x, y, right, bottom].map(f32::round)
            };
            assert_eq!(edges(painted), edges(ring.bounds), "PR chart at {width} × {height} @{scale}");
        }
    }

    #[test]
    fn pr_curves_readout_operating_dots_and_recommended_conf() {
        let curve = |class, precision: &[f32]| PrCurve {
            class,
            recall: (0..precision.len()).map(|i| i as f32 / (precision.len() - 1) as f32).collect(),
            precision: precision.to_vec(),
            ap50: 0.,
        };
        let mean = Arc::new(vec![(0., 1.), (0.5, 0.67)]);
        assert_eq!(
            pr_readout(Some(0.5), &mean, &[(0, mean.clone()), (3, Arc::new(vec![(0.5, 0.25)]))], &[3]),
            "Recall 0.50. All classes precision 0.670. Class 4 precision 0.250."
        );
        let m = mean_curve(&[curve(0, &[1., 0.8, 0.6, 0.]), curve(1, &[0.6, 0.4, 0., 0.])]);
        assert!(
            m.len() == 3
                && (m[0].1 - 0.8).abs() < 1e-6
                && (m[2].1 - 0.3).abs() < 1e-6
                && mean_curve(&[]).is_empty()
        );
        assert_eq!(trim_tail(vec![(0., 1.), (0.5, 0.5), (1., 0.)]), vec![(0., 1.), (0.5, 0.5)]);
        assert!(trim_tail(vec![(0., 0.), (1., 0.)]).is_empty());

        let api = MockBackend::new(4200, true);
        let run_model = api.models().unwrap().into_iter().find(|m| m.run_id.is_some()).unwrap();
        let mut ev = api.model_eval(&run_model.id).unwrap();
        let mm = run_model.metrics.unwrap();
        assert_eq!(operating_dots(&run_model, &ev, &[]), vec![(mm.recall, mm.precision, None)]);
        let file = Model { run_id: None, ..run_model.clone() };
        let c = &ev.per_class[0];
        assert!(
            operating_dots(&file, &ev, &[]).is_empty()
                && operating_dots(&file, &ev, &[c.class]) == vec![(c.recall, c.precision, Some(c.class))]
        );
        ev.best_f1_conf = Some(1.);
        assert_eq!(super::super::recommended_conf(&run_model, Some(&ev)), Some(1.));
        for c in &mut ev.per_class {
            (c.precision, c.recall) = (0., 0.);
        }
        assert_eq!(super::super::recommended_conf(&run_model, Some(&ev)), None);
    }
}
