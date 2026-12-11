//! A benchmark's page: its header and its tabs.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use super::format::{is_generated_bench, source_line};
use super::{hstack, vstack};
use crate::api::time;
use crate::app::FoloApp;
use crate::bench::BenchTab;
use crate::controls::{Btn, Tab};
use crate::screens::detail_header;
use crate::theme::{theme, ty};
use crate::ui::*;

impl FoloApp {
    pub fn bench_view(&mut self, id: &str, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_bench(id, cx);
        if self.bench_unsupported() {
            return self.bench_unsupported_page(&t, "Benchmark", w, cx);
        }
        let Some(b) = self.bench_ready(id).cloned() else {
            return self.bench_missing_page(
                &t,
                "Benchmark",
                "bench-retry",
                ("bench", 5),
                "Benchmark not found",
                None,
                w,
                cx,
            );
        };
        let created = time::parse(&b.created).map_or(String::new(), |c| time::ago(c, self.store.api.now()));
        let title = hstack(10.)
            .w_full()
            .min_w_0()
            .child(text(ty::X2XL, t.text_primary).min_w_0().ellipsis().child(b.name.clone()))
            .when(is_generated_bench(&b), |d| {
                d.child(div().flex_none().child(badge(&t, "Generated", Tone::Info)))
            })
            .when(b.active, |d| {
                d.child(div().flex_none().child(status_badge_of(
                    &t,
                    StatusKind::Running,
                    "Running",
                    format!("bench-hdr-{}", b.id),
                )))
            });
        let subtitle = format!(
            "{} · {} · {} · {} · created {created}",
            source_line(&b),
            counted(b.images, "image", "images"),
            counted(b.boxes, "box", "boxes"),
            plural(b.plan.conditions.len(), "condition"),
        );
        let confirming = self.is_confirming(&b.id, None);
        let entries = self.bench.entries.get(id).cloned().unwrap_or_default();
        let loops = self.bench.loops.get(id).cloned().unwrap_or_default();
        let tab = self.bench.tab;
        let (actions, tabs) = {
            let mut u = self.bui(t, w, cx);
            let actions: Vec<AnyElement> = if confirming {
                vec![
                    u.plain("bench-del-cancel", "Keep it", |this, w, cx| {
                        this.bench.confirm_delete = None;
                        this.focus_key("bench-del", w, cx);
                        cx.notify();
                    })
                    .into_any_element(),
                    u.opt(
                        "bench-del-confirm",
                        "Delete benchmark and entries",
                        Btn::DangerCommit,
                        Some("icons/trash-2.svg"),
                        None,
                        |this, _, cx| this.confirm_bench_delete(cx),
                    )
                    .into_any_element(),
                ]
            } else {
                let bid = b.id.clone();
                vec![
                    u.opt(
                        "bench-del",
                        "Delete",
                        Btn::Secondary,
                        Some("icons/trash-2.svg"),
                        b.active.then_some("Stop its running entries and loops first"),
                        move |this, w, cx| {
                            this.bench.confirm_delete = Some((bid.clone(), None));
                            this.focus_key("bench-del-cancel", w, cx);
                            cx.notify();
                        },
                    )
                    .into_any_element(),
                ]
            };
            let n_entries = entries.ready().map_or(b.entries as usize, |l| l.len());
            let tabs = u.app.tabs(
                "bench-tab",
                vec![
                    Tab::new("Leaderboard", Some(n_entries.to_string())),
                    Tab::new("Plan", Some(b.plan.conditions.len().to_string())),
                    Tab::new("Loops", loops.ready().map(|l| l.len().to_string())),
                ],
                tab as usize,
                u.w,
                u.cx,
                std::rc::Rc::new(|this, i, _, _| {
                    let next = [BenchTab::Leaderboard, BenchTab::Plan, BenchTab::Loops][i.min(2)];
                    if this.bench.tab != next {
                        this.bench.tab = next;
                        if matches!(this.bench.confirm_delete, Some((_, Some(_)))) {
                            this.bench.confirm_delete = None;
                        }
                    }
                }),
            );
            (actions, tabs)
        };
        let header = detail_header(&t, title, subtitle, actions);
        let description = (!b.description.is_empty())
            .then(|| text(ty::BASE, t.text_secondary).max_w(px(820.)).child(b.description.clone()));
        let content = match tab {
            BenchTab::Leaderboard => self.bench_leaderboard(&t, &b, &entries, w, cx),
            BenchTab::Plan => self.bench_plan(&t, &b, w, cx),
            BenchTab::Loops => self.bench_loops(&t, &b, &loops, w, cx),
        };
        self.page_frame(
            &t,
            header,
            vstack(16.).children(description).child(div().flex().child(tabs)).child(content),
            cx,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use folo_ui::{KeyDownEvent, Keystroke, PlatformInput, SpriteKind};

    use crate::api::mock::MockBackend;
    use crate::api::{ApiError, BenchEntryStatus};
    use crate::app::Route;
    use crate::app::test_helpers::{AppHarness, sp, sprites_in};
    use crate::bench::{BenchTab, EntryImages, ImageSort};
    use crate::store::Load;

    #[test]
    fn routes_round_trip() {
        assert_eq!(Route::parse("benchmarks"), Some(Route::Benches));
        assert_eq!(Route::parse("bench:bn_1"), Some(Route::Bench("bn_1".into())));
        assert_eq!(
            Route::parse("bench-entry:bn_1/be_2"),
            Some(Route::BenchEntry("bn_1".into(), "be_2".into()))
        );
        assert_eq!(Route::parse("bench-entry:bn_1"), None);
        assert_eq!(Route::BenchEntry("b".into(), "e".into()).section(), crate::app::Section::Benchmarks);
    }

    #[test]
    fn a_benchmark_opens_on_three_underline_tabs() {
        let mut h = AppHarness::open();
        h.nav(Route::Bench("bn_3c90".into()));
        h.assert_keys(&["bench-tab-0", "bench-tab-1", "bench-tab-2"]);
    }

    #[test]
    fn leaderboard_draws_sort_headers_pin_and_expandable_failed_error() {
        let mut h = AppHarness::open_icons(Arc::new(MockBackend::new(4200, true)), 1280., 800.);
        let bid = "bn_3c90";
        h.nav(Route::Bench(bid.into()));

        let (done_id, failed_id) = h.drive_frame(|this, _, cx| {
            let list = this.bench.entries.get_mut(bid).and_then(|l| l.ready_mut()).unwrap();
            let done_id = list.iter().find(|e| e.status == BenchEntryStatus::Done).unwrap().id.clone();
            let mut fail = list[0].clone();
            (fail.id, fail.name, fail.status, fail.score, fail.error) = (
                "be_fail_1".into(),
                "broken-model".into(),
                BenchEntryStatus::Failed,
                None,
                Some("CUDA out of memory while evaluating severity 3".into()),
            );
            list.push(fail);
            this.focus.borrow_mut().clear();
            cx.notify();
            (done_id, "be_fail_1".to_string())
        });

        let mut pts: Vec<(f32, f32)> = sprites_in(h.scene(), |s| {
            s.kind == SpriteKind::Svg && sp(s.bounds.origin.x) >= 1100. && sp(s.bounds.size.width) >= 14.
        })
        .into_iter()
        .map(|s| {
            (
                sp(s.bounds.origin.x) + sp(s.bounds.size.width) / 2.,
                sp(s.bounds.origin.y) + sp(s.bounds.size.height) / 2.,
            )
        })
        .collect();
        pts.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
        let (mut row_actions, mut i) = (Vec::new(), 0);
        while i < pts.len() {
            let (start, y0) = (i, pts[i].1);
            while i < pts.len() && (pts[i].1 - y0).abs() < 8. {
                i += 1;
            }
            let mut band = pts[start..i].to_vec();
            band.sort_by(|a, b| a.0.total_cmp(&b.0));
            if let Some(pair) = band.windows(2).find(|w| (24.0..=40.0).contains(&(w[1].0 - w[0].0))) {
                row_actions.push(pair[0]);
            }
        }
        assert!(row_actions.len() >= 2, "{row_actions:?}");
        let (pin_pt, chevron_pt) = (row_actions[0], *row_actions.last().unwrap());

        let (pin_key, err_toggle, err_copy) = (
            format!("bench-entry-{done_id}-pin"),
            format!("bench-entry-{failed_id}-err-toggle"),
            format!("bench-entry-{failed_id}-err-copy"),
        );
        h.assert_keys(&[
            "bench-sort-score",
            "bench-sort-accuracy",
            "bench-sort-robustness",
            "bench-sort-self_labeling",
            "bench-sort-calibration",
            "bench-sort-localization",
            &pin_key,
            &err_toggle,
        ]);
        h.assert_no_keys(&[&err_copy]);

        h.tap(pin_pt.0, pin_pt.1);
        h.read(|t| {
            assert!(
                t.route == Route::Bench(bid.into())
                    && t.bench.pinned_entry == Some((bid.into(), done_id.clone()))
            )
        });

        h.tap(chevron_pt.0, chevron_pt.1);
        h.notify_frame(|this, _| {
            assert!(this.bench.expanded_errors.contains(&(bid.into(), failed_id.clone())));
            this.bench.leaderboard_sort = Some(("accuracy", true));
            this.focus.borrow_mut().clear();
        });
        h.assert_keys(&["bench-pin-clear", "bench-sort-reset", &err_copy]);

        h.tap(chevron_pt.0, chevron_pt.1);
        h.drive(|this, w, cx| {
            assert!(!this.bench.expanded_errors.contains(&(bid.into(), failed_id.clone())));
            this.navigate(Route::Benches, w, cx);
            assert_eq!(this.bench.leaderboard_sort, None);
        });
    }

    #[test]
    fn bench_list_filter_plan_severity_chips_and_entry_image_inspector() {
        let mut h = AppHarness::open();
        h.nav(Route::Benches);
        h.assert_keys(&[
            "bench-filter",
            "bench-list-sort-images",
            "bench-list-sort-entries",
            "bench-list-sort-leader",
        ]);
        h.drive_frame(|this, _, cx| {
            this.bench_search.update(cx, |i, cx| i.set_text("zz-no-match-zz", cx));
            this.focus.borrow_mut().clear();
        });
        h.assert_keys(&["bench-empty-reset"]);
        h.activate_enter("bench-empty-reset");
        assert!(h.drive(|t, _, cx| t.bench_search.read(cx).text().is_empty()));

        let bid = "bn_5e12";
        h.drive_settle(|this, w, cx| {
            this.navigate(Route::Bench(bid.into()), w, cx);
            this.ensure_bench(bid, cx);
            this.bench.tab = BenchTab::Plan;
        });
        let (cond_id, sev) = h.read(|t| {
            let c = t.bench.list.ready().unwrap().iter().find(|b| b.id == bid).unwrap().plan.conditions[0]
                .clone();
            (c.condition, c.severities[0])
        });
        h.activate_enter(&format!("plan-sev-{cond_id}-{sev}"));
        assert_eq!(h.read(|t| t.bench.plan_preview_sev.get(&(bid.into(), cond_id)).copied()), Some(sev));

        let eid = h.open_done_bench_entry(bid);
        let (first_img, second_img) = h.read(|t| {
            let p =
                t.bench.entry_images.get(&(bid.into(), eid.clone())).and_then(|x| x.page.ready()).unwrap();
            (p.images[0].image.id.clone(), p.images[1].image.id.clone())
        });
        h.activate_enter(&format!("eimg-open-{first_img}"));
        h.frame();
        assert_eq!(
            h.read(|t| t.bench.selected_entry_image.clone()),
            Some((bid.into(), eid.clone(), first_img))
        );
        assert!(h.is_focused("eimg-prev"));
        h.activate_enter("eimg-toggle-truth");
        assert!(h.read(|t| t.bench.entry_inspect_hide_truth));
        h.activate_enter("eimg-next");
        assert_eq!(
            h.read(|t| t.bench.selected_entry_image.clone()),
            Some((bid.into(), eid.clone(), second_img.clone()))
        );
        h.activate_enter("eimg-close");
        h.frame();
        assert_eq!(h.read(|t| t.bench.selected_entry_image.clone()), None);
        assert!(h.is_focused(&format!("eimg-open-{second_img}")));
    }

    #[test]
    fn benchmark_error_panels_render_and_trigger_retry() {
        let err = || ApiError {
            status: Some(500),
            code: "internal".into(),
            message: "Temporary failure".into(),
            hint: None,
        };
        let mut h = AppHarness::open();
        let bid = "bn_3c90";

        h.nav(Route::Bench(bid.into()));
        h.notify_frame(|t, _| {
            t.bench.entries.insert(bid.into(), Load::Failed(err()));
        });
        h.focus("bench-board-retry");
        h.app.simulate_input(
            h.window.into(),
            PlatformInput::KeyDown(KeyDownEvent {
                keystroke: Keystroke { key: "enter".into(), ..Default::default() },
                is_held: false,
            }),
        );
        h.frame();
        assert!(h.is_focused("bench-board-retry"));
        h.app.run_until_idle();
        h.frame();
        let eid = h.drive(|t, w, cx| {
            assert!(t.fh("bench-board-retry", cx).is_focused(w));
            w.focus_next();
            assert!(t.fh("bench-sort-score", cx).is_focused(w));
            t.bench
                .entries
                .get(bid)
                .and_then(|l| l.ready())
                .unwrap()
                .iter()
                .find(|e| e.status == BenchEntryStatus::Done)
                .unwrap()
                .id
                .clone()
        });

        h.notify_frame(|t, _| {
            t.bench.tab = BenchTab::Loops;
            t.bench.loops.insert(bid.into(), Load::Failed(err()));
        });
        h.activate_enter("bench-loops-retry");
        assert!(h.read(|t| t.bench.loops.get(bid).and_then(|l| l.ready()).is_some()));

        h.nav(Route::BenchEntry(bid.into(), eid.clone()));
        h.notify_frame(|t, _| {
            t.bench.results.insert((bid.into(), eid.clone()), Load::Failed(err()));
        });
        h.activate_enter("bench-result-retry");
        assert!(
            h.read(|t| t.bench.results.get(&(bid.into(), eid.clone())).and_then(|l| l.ready()).is_some())
        );

        h.notify_frame(|t, _| {
            t.bench.entry_images.insert(
                (bid.into(), eid.clone()),
                EntryImages {
                    sort: ImageSort::Worst,
                    page: Load::Failed(err()),
                    more: false,
                    more_error: None,
                    seq: 999,
                },
            );
        });
        h.activate_enter("bench-entry-images-retry");
        assert!(h.read(|t| {
            t.bench.entry_images.get(&(bid.into(), eid.clone())).and_then(|x| x.page.ready()).is_some()
        }));
    }
}
