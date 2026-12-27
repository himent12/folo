//! A run's Per class panel: each class's AP50-95 at the latest validated epoch and its change since
//! the epoch before, from the run's `epoch` events (`ValMetrics.per_class`).

use crate::screens::kit::prelude::*;

use super::{flex_panel, right_tnum, scroll_key_offset, tnum_sm};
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
    super::export::latest_per_class_ranked(
        epochs,
        |c, delta| ClassRow { class: c.class, ap: c.map50_95, delta },
        |r| (r.ap, r.class),
    )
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
        let empty = |title, msg, tone| toned_empty_state(&t, "icons/chart-line.svg", title, msg, tone);
        let body = match state {
            PerClass::Failed(message) => {
                let retry = self.kit(window, cx).retry("per-class-retry", |this, _, cx| this.retry_all(cx));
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
            .pair(
                panel_header(&t, "Per class")
                    .child_some(epoch, |e| tnum_sm(t.text_tertiary, format!("epoch {e}"))),
                body,
            )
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
            .child(flex_cell(th(&t, "Class")))
            .child(right_cell(AP_W, th(&t, "AP50-95")))
            .child(right_cell(DELTA_W, th(&t, "Δ prev")));
        let row = |c: &ClassRow| -> AnyElement {
            let name = names.get(c.class as usize).cloned().unwrap_or_else(|| format!("class {}", c.class));
            hstack(12.)
                .h(px(ROW))
                .flex_none()
                .px(px(16.))
                .rule_b(&t)
                .child(hstack(8.).grow().pair(
                    class_swatch(&t, c.class, 8.),
                    text(ty::BASE, t.text_primary).med().min_w_0().ellipsis().child(name),
                ))
                .child(text(ty::BASE, t.text_primary).med().tnum().w_fix(AP_W).text_right().child(f3(c.ap)))
                .child(right_tnum(t.text_secondary, DELTA_W, c.delta.map_or("–".into(), delta_text)))
                .into_any_element()
        };
        let scroll = self.per_class_scroll.clone();
        let vlist = crate::screens::kit::VirtualList { row_h: ROW, gap: 0., pad: 0., overscan: 2 };
        let accessible = window.accessibility_requested();
        let fallback_h = if beside { f32::from(window.viewport_size().height).min(480.) } else { 360. };
        let vis = vlist.window_for(rows.len(), &scroll, fallback_h, accessible);
        let children = vlist.mount_ranges(rows.len(), [vis.clone()], |idx| row(&rows[idx]));
        let sync = vlist.sync_viewport(rows.len(), &scroll, vis, accessible);
        let list = div()
            .id("per-class-scroll")
            .relative()
            .col()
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
            .children(children)
            .children(sync);
        div()
            .relative()
            .flex_1()
            .min_h(px(if beside { beside_min_h(rows.len()) } else { 0. }))
            .col()
            .pair(head, list)
            .child_if(ring, || crate::app::focus_ring(&t, radius::SM))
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
        use crate::app::{Route, test_helpers::AppHarness};

        let mut h = AppHarness::open();
        let dir = folo_test_support::TestDir::new("desktop-legacy-run-classes");
        let rid = "run_52e8";
        h.drive_settle(|this, w, cx| {
            if let Some(r) = this.store.runs.ready_mut().and_then(|v| v.iter_mut().find(|r| r.id == rid))
                && let Some(snap) = r.dataset.as_mut()
            {
                snap.classes.clear();
            }
            this.navigate(Route::Run(rid.into()), w, cx);
        });
        let pc_path = dir.path().join("legacy-classes.csv");
        h.app.platform().answer_prompts(Some(vec![pc_path.clone()]));
        h.act_settle(|this, cx| {
            let r = this.store.run(rid).unwrap().clone();
            let resolved = this.run_classes(&r);
            assert!(
                r.dataset.as_ref().unwrap().classes.is_empty()
                    && !resolved.is_empty()
                    && !resolved[0].starts_with("class ")
            );
            this.export_run_per_class_csv(rid, cx);
        });
        assert!(!std::fs::read_to_string(&pc_path).unwrap().contains(",class 0,"));
        h.read(|t| assert!(t.toasts.iter().any(|x| x.title == "Exported per-class AP CSV")));
        let json_path = dir.path().join("legacy-metrics.json");
        h.app.platform().answer_prompts(Some(vec![json_path.clone()]));
        h.act_settle(|this, cx| this.export_run_metrics_json(rid, cx));
        let v: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert!(!v["latest_per_class"][0]["name"].as_str().unwrap().starts_with("class "));
    }

    #[test]
    fn virtualised_per_class_list_preserves_scroll_height_and_culls_offscreen_rows() {
        use crate::app::{Route, test_helpers::AppHarness};

        let mut h = AppHarness::open();
        let rid = "run_52e8";
        let classes: Vec<String> = (0..80).map(|i| format!("part_{i:02}")).collect();
        let metrics: Vec<ClassMetrics> = (0..80)
            .map(|i| ClassMetrics {
                class: i,
                map50: 0.9 - i as f32 * 0.005,
                map50_95: 0.8 - i as f32 * 0.005,
                precision: 0.85,
                recall: 0.8,
            })
            .collect();
        h.drive_settle(|this, w, cx| {
            this.navigate(Route::Run(rid.into()), w, cx);
        });
        h.drive_settle(|this, _w, cx| {
            if let Some(r) = this.store.runs.ready_mut().and_then(|v| v.iter_mut().find(|r| r.id == rid))
                && let Some(snap) = r.dataset.as_mut()
            {
                snap.classes = classes.clone();
            }
            if let Some(Load::Ready(d)) = this.store.run_data.get_mut(rid)
                && let Some(last) = d.metrics.epochs.last_mut()
            {
                last.val.per_class = metrics.clone();
            }
            cx.notify();
        });
        let (viewport_h, max_off, top_children) = h.read(|t| {
            (
                f32::from(t.per_class_scroll.bounds().size.height),
                f32::from(t.per_class_scroll.max_offset().height),
                t.per_class_scroll.children_count(),
            )
        });
        assert!(viewport_h > 0.0, "per_class_scroll should be laid out");
        assert!(
            top_children > 0 && top_children < 40,
            "expected off-screen rows to be culled at top, mounted {top_children} children for 80 classes"
        );
        let expected_max = (80.0 * ROW - viewport_h).max(0.0);
        assert!(
            (max_off - expected_max).abs() <= 1.0,
            "virtualised scroll height mismatch: max_off={max_off} expected={expected_max} (viewport_h={viewport_h})"
        );

        // Scroll to the bottom and ensure offset clamps cleanly, height is unchanged, and rows stay culled.
        h.drive_settle(|this, _w, cx| {
            this.per_class_scroll.set_offset(folo_ui::point(px(0.), px(-expected_max)));
            cx.notify();
        });
        let (scrolled_y, after_max, bottom_children) = h.read(|t| {
            (
                f32::from(-t.per_class_scroll.offset().y),
                f32::from(t.per_class_scroll.max_offset().height),
                t.per_class_scroll.children_count(),
            )
        });
        assert!((scrolled_y - expected_max).abs() <= 1.0, "scrolled_y={scrolled_y} expected={expected_max}");
        assert!((after_max - expected_max).abs() <= 1.0, "after_max={after_max} expected={expected_max}");
        assert!(
            bottom_children > 0 && bottom_children < 40,
            "expected off-screen rows to stay culled at bottom, mounted {bottom_children} children for 80 classes"
        );
    }
}
