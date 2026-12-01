//! A run's Per class panel: each class's AP50-95 at the latest validated epoch and its change since
//! the epoch before, from the run's `epoch` events (`ValMetrics.per_class`).

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement, Styled,
    Window, div, px,
};

use super::{RunDivExt, flex_panel, hstack, scroll_key_offset};
use crate::api::{Epoch, Run};
use crate::app::FoloApp;
use crate::screens::{loading_rows, th};
use crate::store::{Load, RunData};
use crate::theme::{radius, theme, ty};
use crate::ui::*;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct ClassRow {
    pub class: u32,
    pub ap: f32,
    pub delta: Option<f32>,
}

pub(super) fn class_rows(epochs: &[Epoch]) -> Vec<ClassRow> {
    super::export::build_latest_per_class(epochs, &[])
        .into_iter()
        .map(|r| ClassRow { class: r.class, ap: r.map50_95, delta: r.delta_prev })
        .collect()
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum PerClass {
    Loading,
    Failed(String),
    NoEval,
    NoMetrics(u32),
    Rows(u32, Vec<ClassRow>),
}

pub(super) fn per_class_state(load: Option<&Load<RunData>>) -> PerClass {
    match load {
        Some(Load::Ready(d)) => match d.metrics.epochs.last() {
            None => PerClass::NoEval,
            Some(last) => match class_rows(&d.metrics.epochs) {
                rows if rows.is_empty() => PerClass::NoMetrics(last.epoch),
                rows => PerClass::Rows(last.epoch, rows),
            },
        },
        Some(Load::Failed(e)) => PerClass::Failed(e.message.clone()),
        _ => PerClass::Loading,
    }
}

pub(super) fn delta_text(d: f32) -> String {
    let shown = (d * 1000.).round() / 1000.;
    if shown > 0. {
        format!("▲{shown:.3}")
    } else if shown < 0. {
        format!("▼{:.3}", -shown)
    } else {
        "0.000".into()
    }
}

const AP_W: f32 = 64.;
const DELTA_W: f32 = 64.;
const ROW: f32 = 32.;
const HEAD: f32 = 32.;
const BESIDE_ROWS: usize = 8;

fn beside_min_h(rows: usize) -> f32 {
    HEAD + rows.min(BESIDE_ROWS) as f32 * ROW
}

impl FoloApp {
    pub(super) fn per_class_panel(
        &mut self,
        r: &Run,
        beside: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let names = self.run_classes(r);
        let state = per_class_state(self.store.run_data.get(&r.id));
        let epoch = match &state {
            PerClass::NoMetrics(e) | PerClass::Rows(e, _) => Some(*e),
            _ => None,
        };
        let empty = |title, msg, tone| empty_state(&t, "icons/chart-line.svg", title, msg, tone);
        let body = match state {
            PerClass::Failed(message) => {
                let retry = self.ui_ctx(window, cx).sec(
                    "per-class-retry",
                    "Retry",
                    Some("icons/refresh-cw.svg"),
                    |this, _, cx| this.retry_all(cx),
                );
                empty("Per-class metrics unavailable", &message, Tone::Danger).child(retry).into_any_element()
            }
            PerClass::NoEval => {
                empty("No evaluation yet", "Each class's AP appears after the first epoch.", Tone::Neutral)
                    .into_any_element()
            }
            PerClass::NoMetrics(_) => {
                empty("No per-class metrics", "The server sent none with this run's epochs.", Tone::Neutral)
                    .into_any_element()
            }
            PerClass::Rows(_, rows) => self.per_class_list(&rows, &names, beside, window, cx),
            PerClass::Loading => loading_rows(&t, "per-class", 6).into_any_element(),
        };
        let export_footer = self.ready_run_data(&r.id).filter(|d| !d.metrics.epochs.is_empty()).map(|d| {
            self.run_metrics_export_footer(
                r,
                d.metrics.epochs.len(),
                d.metrics.epochs.last().is_some_and(|e| !e.val.per_class.is_empty()),
                window,
                cx,
            )
        });
        flex_panel(&t)
            .overflow_hidden()
            .child(panel_header(&t, "Per class").when_some(epoch, |d, e| {
                d.child(text(ty::SM, t.text_tertiary).tnum().child(format!("epoch {e}")))
            }))
            .child(body)
            .children(export_footer)
            .into_any_element()
    }

    fn per_class_list(
        &mut self,
        rows: &[ClassRow],
        names: &[String],
        beside: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let fh = self.fh("per-class-scroll", cx);
        let ring = self.ring(&fh, window);
        if ring {
            self.hint_keys("↑ ↓ a row · PgUp / PgDn a screen · Home / End the first and last classes");
        }
        let head = hstack(12.)
            .h(px(HEAD))
            .flex_none()
            .px(px(16.))
            .rule_b(&t)
            .child(div().grow_min0().child(th(&t, "Class")))
            .child(div().w_fix(AP_W).flex().justify_end().child(th(&t, "AP50-95")))
            .child(div().w_fix(DELTA_W).flex().justify_end().child(th(&t, "Δ prev")));
        let row = |c: &ClassRow| {
            let name = names.get(c.class as usize).cloned().unwrap_or_else(|| format!("class {}", c.class));
            hstack(12.)
                .h(px(ROW))
                .px(px(16.))
                .rule_b(&t)
                .child(
                    hstack(8.)
                        .grow_min0()
                        .child(class_swatch(&t, c.class, 8.))
                        .child(text(ty::BASE, t.text_primary).med().min_w_0().ellipsis().child(name)),
                )
                .child(text(ty::BASE, t.text_primary).med().tnum().w_fix(AP_W).text_right().child(f3(c.ap)))
                .child(
                    text(ty::SM, t.text_secondary)
                        .tnum()
                        .w_fix(DELTA_W)
                        .text_right()
                        .child(c.delta.map_or("–".into(), delta_text)),
                )
        };
        let scroll = self.per_class_scroll.clone();
        let list = div()
            .id("per-class-scroll")
            .track_focus(&fh)
            .on_key_down(cx.listener(|this, ev: &folo_ui::KeyDownEvent, _, cx| {
                if scroll_key_offset(&this.per_class_scroll, ROW, &ev.keystroke.key).is_some() {
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .overflow_y_scroll()
            .track_scroll(&scroll)
            .when(beside, |d| d.flex_1().flex_basis(px(0.)).min_h(px(0.)))
            .when(!beside, |d| d.max_h(px(360.)))
            .children(rows.iter().map(row));
        div()
            .relative()
            .flex_1()
            .min_h(px(if beside { beside_min_h(rows.len()) } else { 0. }))
            .col()
            .child(head)
            .child(list)
            .when(ring, |d| d.child(crate::app::focus_ring(&t, radius::SM)))
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, ClassMetrics, mock::MockBackend};

    fn epoch(n: u32, aps: &[(u32, f32)]) -> Epoch {
        let mut e = MockBackend::new(4200, true).metrics("run_52e8").unwrap().epochs.remove(0);
        e.epoch = n;
        e.val.per_class = aps
            .iter()
            .map(|&(class, ap)| ClassMetrics { class, map50: ap, map50_95: ap, precision: 0.5, recall: 0.5 })
            .collect();
        e
    }

    #[test]
    fn classes_state_layout_and_delta_formatting() {
        let rows = class_rows(&[epoch(1, &[(0, 0.5), (1, 0.4), (2, 0.3)]), epoch(2, &[(0, 0.49), (1, 0.6)])]);
        assert_eq!(rows.iter().map(|r| r.class).collect::<Vec<_>>(), [1, 0]);
        assert!((rows[0].delta.unwrap() - 0.2).abs() < 1e-6 && (rows[1].delta.unwrap() + 0.01).abs() < 1e-6);

        assert_eq!(class_rows(&[epoch(1, &[(0, 0.5)])]), [ClassRow { class: 0, ap: 0.5, delta: None }]);
        let rows = class_rows(&[epoch(1, &[(0, 0.5)]), epoch(2, &[(0, 0.5), (3, 0.2)])]);
        assert_eq!((&rows[1], rows[0].delta), (&ClassRow { class: 3, ap: 0.2, delta: None }, Some(0.)));
        assert!(class_rows(&[]).is_empty() && class_rows(&[epoch(4, &[])]).is_empty());

        let down = crate::api::ApiError::new("server_unreachable", "Could not reach folo serve");
        assert_eq!(
            per_class_state(Some(&Load::Failed(down))),
            PerClass::Failed("Could not reach folo serve".into())
        );
        assert_eq!(
            (per_class_state(Some(&Load::Loading)), per_class_state(None)),
            (PerClass::Loading, PerClass::Loading)
        );
        let m = MockBackend::new(4200, true).metrics("run_52e8").unwrap();
        let last = m.epochs.last().unwrap().epoch;
        let PerClass::Rows(e, rows) = per_class_state(Some(&Load::Ready(RunData::new(m, 1)))) else {
            panic!("rows")
        };
        assert!(e == last && !rows.is_empty());

        for (n, want) in [(3, HEAD + 3. * ROW), (0, HEAD), (80, HEAD + BESIDE_ROWS as f32 * ROW)] {
            assert_eq!(beside_min_h(n), want);
        }
        for (d, want) in [(0.0031, "▲0.003"), (-0.013, "▼0.013"), (0.0002, "0.000"), (-0.0004, "0.000")] {
            assert_eq!(delta_text(d), want);
        }
    }

    #[test]
    fn legacy_run_with_empty_dataset_snapshot_resolves_classes_for_table_and_exports() {
        use crate::app::Route;
        use crate::app::tests::{drive, open};

        let (mut app, window) = open();
        let dir = folo_test_support::TestDir::new("desktop-legacy-run-classes");
        let rid = "run_52e8";
        drive(&mut app, window, |this, w, cx| {
            if let Some(runs) = this.store.runs.ready_mut()
                && let Some(r) = runs.iter_mut().find(|r| r.id == rid)
                && let Some(snap) = r.dataset.as_mut()
            {
                snap.classes.clear();
            }
            this.navigate(Route::Run(rid.into()), w, cx);
        });
        for _ in 0..3 {
            app.frame(window.into());
            app.run_until_idle();
        }
        let pc_path = dir.path().join("legacy-classes.csv");
        app.platform().answer_prompts(Some(vec![pc_path.clone()]));
        drive(&mut app, window, |this, _, cx| {
            let r = this.store.run(rid).unwrap().clone();
            assert!(r.dataset.as_ref().unwrap().classes.is_empty());
            let resolved = this.run_classes(&r);
            assert!(!resolved.is_empty() && !resolved[0].starts_with("class "), "{resolved:?}");
            this.export_run_per_class_csv(rid, cx);
        });
        app.run_until_idle();
        let pc_csv = std::fs::read_to_string(&pc_path).expect("per-class CSV written");
        assert!(!pc_csv.contains(",class 0,"), "{pc_csv}");
        drive(&mut app, window, |this, _, _| {
            assert!(this.toasts.iter().any(|t| {
                t.title == "Exported per-class AP CSV"
                    && t.body.as_deref().is_some_and(|b| b.contains("classes") && !b.contains("classs"))
            }));
        });

        let json_path = dir.path().join("legacy-metrics.json");
        app.platform().answer_prompts(Some(vec![json_path.clone()]));
        drive(&mut app, window, |this, _, cx| this.export_run_metrics_json(rid, cx));
        app.run_until_idle();
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert!(!v["latest_per_class"][0]["name"].as_str().unwrap().starts_with("class "));
    }
}
