//! The benchmark list, and the panel for a server without benchmarks.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Focusable, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::cells::{num_cell, tnum_cell};
use super::format::source_line;
use super::{
    BenchUi, cmp_opt, cmp_opt_f32, hrow, hstack, hwrap, id_div, sm, sm_tnum, table_head, tip0, vstack, w_fix,
};
use crate::api::{Bench, time};
use crate::app::{FoloApp, Route};
use crate::bench::BenchListFilter;
use crate::controls::Btn;
use crate::screens::{loading_rows, page_header, th};
use crate::theme::{Theme, theme, ty};
use crate::ui::*;

/// Filters benchmarks by status (`All`, `Running`, `Scored`) and a case-insensitive substring match
/// across name, id, source label, and current leader name.
pub(crate) fn filter_benches<'a>(list: &'a [Bench], filter: BenchListFilter, query: &str) -> Vec<&'a Bench> {
    let q = query.trim().to_lowercase();
    list.iter()
        .filter(|b| match filter {
            BenchListFilter::All => true,
            BenchListFilter::Running => b.active,
            BenchListFilter::Scored => b.best.is_some(),
        })
        .filter(|b| {
            q.is_empty()
                || b.name.to_lowercase().contains(&q)
                || b.id.to_lowercase().contains(&q)
                || source_line(b).to_lowercase().contains(&q)
                || b.best.as_ref().is_some_and(|best| best.name.to_lowercase().contains(&q))
        })
        .collect()
}

/// Sorts benchmark rows by `(column_key, descending)`. Missing leader scores or timestamps always
/// sort last in both directions; ties preserve deterministic name/id order.
pub(crate) fn sort_benches(rows: &mut [&Bench], sort: Option<(&'static str, bool)>) {
    let Some((key, desc)) = sort else { return };
    rows.sort_by(|a, b| {
        let ord_u64 = |x: u64, y: u64| if desc { y.cmp(&x) } else { x.cmp(&y) };
        let primary = match key {
            "images" => ord_u64(a.images, b.images),
            "entries" => ord_u64(a.entries, b.entries),
            "leader" => cmp_opt_f32(a.best.as_ref().map(|x| x.score), b.best.as_ref().map(|x| x.score), desc),
            "created" => cmp_opt(time::parse(&a.created), time::parse(&b.created), desc, Ord::cmp),
            _ => std::cmp::Ordering::Equal,
        };
        primary.then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())).then_with(|| a.id.cmp(&b.id))
    });
}

#[allow(clippy::too_many_arguments)]
fn bench_list_row(
    u: &mut BenchUi<'_, '_, '_, '_>,
    shown: &[&Bench],
    i: usize,
    c: BenchCols,
    name_w: f32,
    leader_w: f32,
    now: i64,
) -> AnyElement {
    let (t, b) = (u.t, shown[i]);
    let (key, id) = (format!("bench-row-{}", b.id), b.id.clone());
    let (prev_id, next_id) =
        (i.checked_sub(1).map(|j| shown[j].id.clone()), shown.get(i + 1).map(|x| x.id.clone()));
    let (home_id, end_id) = (
        (i > 0).then(|| shown[0].id.clone()),
        (i + 1 < shown.len()).then(|| shown[shown.len() - 1].id.clone()),
    );
    let leader = match &b.best {
        Some(best) => hstack(8.)
            .min_w_0()
            .child(
                sm_tnum(t.text_primary, format!("{:.1}", best.score))
                    .font_weight(FontWeight::MEDIUM)
                    .flex_none(),
            )
            .child(sm(t.text_secondary, best.name.clone()).ellipsis().min_w_0())
            .when(best.partial, |d| d.child(badge(&t, "partial", Tone::Neutral))),
        None => sm(t.text_tertiary, if b.active { "Running…" } else { "No finished entry" }),
    };
    let active_w = if b.active { 14. } else { 0. };
    let name = hstack(6.)
        .id(SharedString::from(format!("bench-name-{}", b.id)))
        .flex_1()
        .min_w(px(name_w))
        .when(may_overflow(&b.name, ty::SM.size, name_w - active_w), |d| d.tooltip(tip0(b.name.clone())))
        .child(
            sm(t.text_primary, b.name.clone())
                .font_weight(FontWeight::MEDIUM)
                .max_w(px(name_w - active_w))
                .ellipsis(),
        )
        .when(b.active, |d| {
            d.child(
                id_div(format!("bench-live-{}", b.id)).tooltip(tip0("An entry or loop is running")).child(
                    status_mark(StatusKind::Running, StatusKind::Running.hue(&t), format!("bench-{}", b.id)),
                ),
            )
        });
    let row = hrow(&t, 16., 16.)
        .id(SharedString::from(key.clone()))
        .h(px(36.))
        .cursor_pointer()
        .hover(|s| s.bg(t.bg_hover))
        .active(|s| s.bg(t.bg_active))
        .on_key_down(u.cx.listener(move |this, ev: &folo_ui::KeyDownEvent, w, cx| {
            let m = &ev.keystroke.modifiers;
            if m.control || m.alt || m.platform || m.shift {
                return;
            }
            let target = match ev.keystroke.key.as_str() {
                "down" => next_id.as_deref(),
                "up" => prev_id.as_deref(),
                "home" => home_id.as_deref(),
                "end" => end_id.as_deref(),
                _ => return,
            };
            if let Some(id) = target {
                this.focus_key_and_reveal(&format!("bench-row-{id}"), w, cx);
                cx.stop_propagation();
            }
        }))
        .child(name)
        .child(sm(t.text_secondary, source_line(b)).w(px(FROM_W)).flex_none().ellipsis())
        .child(tnum_cell(72., t.text_secondary, int(b.images)))
        .when(c.classes, |d| d.child(tnum_cell(64., t.text_secondary, b.classes.len().to_string())))
        .when(c.conditions, |d| {
            d.child(tnum_cell(84., t.text_secondary, b.plan.conditions.len().to_string()))
        })
        .child(tnum_cell(64., t.text_secondary, b.entries.to_string()))
        .child(w_fix(leader_w).min_w_0().child(leader))
        .when(c.created, |d| {
            let ago = time::parse(&b.created).map_or(String::new(), |ts| time::ago(ts, now));
            d.child(num_cell(84., sm_tnum(t.text_tertiary, ago).whitespace_nowrap()))
        });
    u.bind(row, &key, 0., move |this, w, cx| this.navigate(Route::Bench(id.clone()), w, cx))
        .into_any_element()
}

impl FoloApp {
    fn reset_bench_list_filters(&mut self, focus_search: bool, w: &mut Window, cx: &mut Context<Self>) {
        (self.bench.list_filter, self.bench.list_sort) = (BenchListFilter::All, None);
        self.bench_search.update(cx, |i, cx| i.set_text("", cx));
        if focus_search {
            w.focus(&self.bench_search.read(cx).focus_handle(cx));
        }
        cx.notify();
    }

    /// Without `vision_bench`: what the section needs, in place of its content.
    pub(super) fn bench_unsupported_panel(
        &self,
        t: &Theme,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let settings = self.bui(*t, w, cx).btn(
            "bench-settings",
            "Connection settings",
            Some("icons/settings.svg"),
            |this, w, cx| this.navigate(Route::Settings, w, cx),
        );
        panel(t)
            .child(
                empty_state(
                    t, "icons/lock.svg", "This server has no vision benchmarks",
                    "Benchmarks need a real folo serve: the demo server (folo serve --mock) has none. Start folo serve without --mock, connect to another server, or use the built-in demo.",
                    Tone::Neutral,
                )
                .child(settings),
            )
            .into_any_element()
    }

    pub fn benches(&mut self, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_benches(cx);
        if std::mem::take(&mut self.bench.list_stale) && self.bench.list.ready().is_some() {
            self.refresh_benches(cx);
        }
        let list = self.bench.list.ready().cloned();
        let list_err = self
            .bench
            .list
            .error()
            .or_else(|| list.is_none().then(|| self.bench_blocked_error()).flatten())
            .cloned();
        let subtitle = if self.bench_unsupported() {
            "Not available on this server".into()
        } else {
            match (&list, &list_err) {
                (Some(l), _) => {
                    let running = l.iter().filter(|b| b.active).count();
                    let mut facts = vec![plural(l.len(), "benchmark")];
                    if running > 0 {
                        facts.push(format!("{running} running"));
                    }
                    facts.push(counted(l.iter().map(|b| b.images).sum(), "image", "images"));
                    facts.join(" · ")
                }
                (None, Some(_)) => "The benchmark list didn't load".into(),
                _ => "Loading…".into(),
            }
        };
        let actions: Vec<AnyElement> = (self.bench_on() && self.bench.new_bench.is_none())
            .then(|| {
                self.bui(t, w, cx)
                    .opt(
                        "bench-new",
                        "New benchmark",
                        Btn::Primary,
                        Some("icons/plus.svg"),
                        None,
                        |this, w, cx| this.open_new_bench(w, cx),
                    )
                    .into_any_element()
            })
            .into_iter()
            .collect();
        let header = page_header(&t, "Benchmarks", subtitle, actions);
        if self.bench_unsupported() {
            return self.page_frame(&t, header, self.bench_unsupported_panel(&t, w, cx), cx);
        }
        if let Some(e) = list_err {
            return self.page_frame(&t, header, self.error_panel(&e, "benches-retry", w, cx), cx);
        }
        let form = self.bench.new_bench.is_some().then(|| self.new_bench_form(&t, w, cx));
        let content = self.content_width(w);
        let c = BenchCols::fit(content);
        let name_w = (content - c.fixed() - BENCH_SLACK).clamp(BENCH_NAME_MIN, 480.);
        let name_need = list
            .iter()
            .flat_map(|l| l.iter())
            .map(|b| {
                (f32::from(crate::charts::text_width(w, &b.name, ty::SM.size)) * 1.05).ceil()
                    + if b.active { 20. } else { 0. }
            })
            .fold(BENCH_NAME_FLOOR, f32::max);
        let (leader_w, name_w) = (LEADER_W + (name_w - name_need).max(0.).floor(), name_w.min(name_need));
        let (now, query, filter) =
            (self.store.api.now(), self.bench_search.read(cx).text().to_string(), self.bench.list_filter);
        let filters_active =
            filter != BenchListFilter::All || !query.trim().is_empty() || self.bench.list_sort.is_some();

        let (toolbar, table) = {
            let mut u = self.bui(t, w, cx);
            let mut sort_col = |key: &'static str, label: &'static str, cw: f32, right: bool| {
                u.app.sort_th_on(
                    u.app.bench.list_sort,
                    |a| &mut a.bench.list_sort,
                    "bench-list-sort",
                    key,
                    label,
                    cw,
                    right,
                    u.w,
                    u.cx,
                )
            };
            let head = table_head(&t, 16., 16.)
                .child(th(&t, "Benchmark").flex_1().min_w(px(name_w)))
                .child(th(&t, "Images from").w(px(FROM_W)).flex_none())
                .child(sort_col("images", "Images", 72., true))
                .when(c.classes, |d| d.child(num_cell(64., th(&t, "Classes"))))
                .when(c.conditions, |d| d.child(num_cell(84., th(&t, "Conditions"))))
                .child(sort_col("entries", "Entries", 64., true))
                .child(sort_col("leader", "Leader", leader_w, false))
                .when(c.created, |d| d.child(sort_col("created", "Created", 84., true)));
            let toolbar =
                list.as_ref().filter(|l| !l.is_empty()).map(|l| {
                    let labels = [
                        format!("All\u{a0}{}", int(l.len() as u64)),
                        format!("Running\u{a0}{}", int(l.iter().filter(|b| b.active).count() as u64)),
                        format!("Scored\u{a0}{}", int(l.iter().filter(|b| b.best.is_some()).count() as u64)),
                    ];
                    let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                    let filters = [BenchListFilter::All, BenchListFilter::Running, BenchListFilter::Scored];
                    let seg = u.seg(
                        "bench-filter",
                        &refs,
                        filters.iter().position(|f| *f == filter).unwrap_or(0),
                        move |this, i, cx| {
                            this.bench.list_filter = filters[i.min(2)];
                            cx.notify();
                        },
                    );
                    let search = u.app.search_field(
                        "bench-search",
                        u.app.bench_search.clone(),
                        if u.w.viewport_size().width < px(1120.) { 180. } else { 220. },
                        u.w,
                        u.cx,
                    );
                    let reset_stop = u.app.passing_stop("bench-filter-reset", filters_active, u.cx);
                    let search_wrap =
                        div().flex().flex_none().items_center().child(search).when(!filters_active, |d| {
                            d.children(reset_stop.map(|fh| div().track_focus(&fh)))
                        });
                    let reset_btn = filters_active.then(|| {
                        u.plain("bench-filter-reset", "Reset", |this, w, cx| {
                            this.reset_bench_list_filters(false, w, cx)
                        })
                        .tooltip(tip0("Reset filter, search and sort"))
                    });
                    hwrap(8.).child(seg).child(div().flex_1()).child(search_wrap).children(reset_btn)
                });
            let table = match list {
                None => panel(&t).child(head).child(loading_rows(&t, "benches", 3)).into_any_element(),
                Some(l) if l.is_empty() => panel(&t)
                    .child(empty_state(
                        &t, "icons/target.svg", "No benchmarks yet",
                        "A benchmark copies a dataset split, freezes it, and grades any model on it: accuracy, how much survives low light, blur or haze, whether its confidences can be trusted, and whether it could label new images by itself.",
                        Tone::Neutral,
                    ))
                    .into_any_element(),
                Some(l) => {
                    let mut shown = filter_benches(&l, filter, &query);
                    sort_benches(&mut shown, u.app.bench.list_sort);
                    if shown.is_empty() {
                        let reset = u.plain("bench-empty-reset", "Reset filters", |this, w, cx| this.reset_bench_list_filters(true, w, cx));
                        panel(&t).overflow_hidden().child(head).child(empty_state(&t, "icons/list-filter.svg", "No benchmarks match", "Try another status filter or search term.", Tone::Neutral).child(reset)).into_any_element()
                    } else {
                        let rows: Vec<_> = (0..shown.len()).map(|i| bench_list_row(&mut u, &shown, i, c, name_w, leader_w, now)).collect();
                        panel(&t).overflow_hidden().child(head).children(rows).into_any_element()
                    }
                }
            };
            (toolbar, table)
        };
        self.page_frame(&t, header, vstack(16.).children(form).children(toolbar).child(table), cx)
    }
}

const BENCH_NAME_MIN: f32 = 140.;
const BENCH_NAME_FLOOR: f32 = 96.;
const BENCH_SLACK: f32 = 32. + 2. + 8.;
const FROM_W: f32 = 140.;
const LEADER_W: f32 = 180.;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BenchCols {
    conditions: bool,
    classes: bool,
    created: bool,
}

type Flag = fn(&mut BenchCols) -> &mut bool;
impl BenchCols {
    const BASE: [f32; 4] = [FROM_W, 72., 64., LEADER_W];
    fn fit(content: f32) -> Self {
        let mut c = Self::default();
        for (flag, w) in [(|c| &mut c.conditions, 84.), (|c| &mut c.classes, 64.), (|c| &mut c.created, 84.)]
            as [(Flag, f32); 3]
        {
            if c.fixed() + w + 16. + BENCH_NAME_MIN + BENCH_SLACK > content {
                break;
            }
            *flag(&mut c) = true;
        }
        c
    }
    fn fixed(&self) -> f32 {
        let opt = [(self.conditions, 84.), (self.classes, 64.), (self.created, 84.)];
        Self::BASE.iter().map(|w| w + 16.).sum::<f32>()
            + opt.iter().filter(|(on, _)| *on).map(|(_, w)| w + 16.).sum::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::{BenchCols, filter_benches, sort_benches};
    use crate::api::{Backend, Bench, BenchBest, mock::MockBackend};
    use crate::app::Route;
    use crate::app::test_helpers::AppHarness;
    use crate::bench::BenchListFilter;
    use crate::store::Load;

    fn bench_ids<'a>(v: &[&'a Bench]) -> Vec<&'a str> {
        v.iter().map(|x| x.id.as_str()).collect()
    }

    #[test]
    fn every_column_at_1280_and_whole_columns_drop_below() {
        assert_eq!(BenchCols::fit(1000.), BenchCols { conditions: true, classes: true, created: true });
        assert_eq!(BenchCols::fit(872.), BenchCols { conditions: true, classes: false, created: false });
    }

    #[test]
    fn bench_list_filters_and_sorts_missing_leaders_last() {
        let base = MockBackend::new(4200, true).benches().unwrap().remove(0);
        let mk = |id: &str,
                  name: &str,
                  images,
                  entries,
                  active,
                  best: Option<(&str, &str, f32)>,
                  created: &str| Bench {
            id: id.into(),
            name: name.into(),
            images,
            entries,
            active,
            created: created.into(),
            best: best.map(|(eid, n, score)| BenchBest {
                entry_id: eid.into(),
                name: n.into(),
                score,
                partial: false,
            }),
            ..base.clone()
        };
        let all = [
            mk(
                "bn_a",
                "Alpha street",
                200,
                3,
                true,
                Some(("e1", "folo-s-best", 82.4)),
                "2026-11-10T10:00:00Z",
            ),
            mk("bn_b", "Beta lab", 50, 1, false, None, "invalid-ts"),
            mk(
                "bn_c",
                "Gamma indoor",
                400,
                5,
                false,
                Some(("e2", "folo-n-fast", 64.0)),
                "2026-11-12T10:00:00Z",
            ),
            mk(
                "bn_d",
                "Delta nan",
                100,
                2,
                false,
                Some(("e3", "folo-nan", f32::NAN)),
                "2026-11-11T10:00:00Z",
            ),
        ];
        assert_eq!(bench_ids(&filter_benches(&all, BenchListFilter::Running, "")), ["bn_a"]);
        assert_eq!(bench_ids(&filter_benches(&all, BenchListFilter::Scored, "")), ["bn_a", "bn_c", "bn_d"]);
        assert_eq!(bench_ids(&filter_benches(&all, BenchListFilter::All, "folo-n")), ["bn_c", "bn_d"]);

        let mut refs: Vec<&Bench> = all.iter().collect();
        for (desc, top) in [(true, ("bn_a", "bn_c")), (false, ("bn_c", "bn_a"))] {
            sort_benches(&mut refs, Some(("leader", desc)));
            assert_eq!((refs[0].id.as_str(), refs[1].id.as_str()), top);
            assert!(refs[2..].iter().all(|x| matches!(x.id.as_str(), "bn_b" | "bn_d")));
        }
        for (sort, want) in [
            (("created", true), ["bn_c", "bn_d", "bn_a", "bn_b"]),
            (("created", false), ["bn_a", "bn_d", "bn_c", "bn_b"]),
            (("images", true), ["bn_c", "bn_a", "bn_d", "bn_b"]),
            (("entries", false), ["bn_b", "bn_d", "bn_a", "bn_c"]),
        ] {
            sort_benches(&mut refs, Some(sort));
            assert_eq!(bench_ids(&refs), want);
        }
    }

    #[test]
    fn bench_rows_navigate_with_up_and_down_arrow_keys() {
        let mut h = AppHarness::open();
        h.nav(Route::Benches);
        let (first, second) = h.drive_frame(|this, _, cx| {
            let mut list = this.bench.list.ready().cloned().unwrap();
            assert!(!list.is_empty());
            if list.len() < 2 {
                list.push(Bench {
                    id: "bn_second".into(),
                    name: "Second benchmark".into(),
                    ..list[0].clone()
                });
            }
            let ids = (list[0].id.clone(), list[1].id.clone());
            this.bench.list = Load::Ready(list);
            cx.notify();
            ids
        });
        h.focus(&format!("bench-row-{first}"));
        h.key_down("down");
        assert!(h.is_focused(&format!("bench-row-{second}")));
        h.key_down("up");
        assert!(h.is_focused(&format!("bench-row-{first}")));

        let last_id = h.drive_frame(|this, _, cx| {
            let base = this.bench.list.ready().unwrap()[0].clone();
            let list: Vec<Bench> = (0..30)
                .map(|i| Bench {
                    id: format!("bn_tall_{i:02}"),
                    name: format!("Benchmark {i:02}"),
                    ..base.clone()
                })
                .collect();
            let last = list.last().unwrap().id.clone();
            this.bench.list = Load::Ready(list);
            cx.notify();
            last
        });
        h.focus("bench-row-bn_tall_00");
        for _ in 0..29 {
            h.key_down("down");
        }
        assert!(h.is_focused(&format!("bench-row-{last_id}")));
        assert!(h.read(|t| t.page_scroll.offset().y < folo_ui::px(0.)));
    }
}
