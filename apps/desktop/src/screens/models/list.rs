//! The model list: the models grouped by what they were evaluated on, and the sortable column
//! headers.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Focusable, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::class_table::num_cell;
use super::groups::{best_mark, best_word, eval_set, group_models, same_as_best};
use super::{
    ModelDivExt, col, fit_prefix, fixed_cols_width, fmt_pair, hover_bg, muted, row, row_rule, sm, sm_tnum,
    wrap_row,
};
use crate::api::{Arch, Model, time};
use crate::app::{FoloApp, Route, act};
use crate::arch::ArchFamily;
use crate::controls::{Btn, focus_tip, tip};
use crate::screens::{FirstStep, loading_rows, page_header, th};
use crate::theme::{Theme, theme, ty};
use crate::ui::*;

/// Filters `models` by optional architecture family, optional scale, and case-insensitive substring
/// query across model name, id, architecture (`folo-*` / `folo2-*`), source run name, evaluation
/// group label, and class names.
pub fn filter_models_with_family<'a>(
    store: &crate::store::Store,
    models: &'a [Model],
    family: Option<ArchFamily>,
    arch: Option<Arch>,
    query: &str,
) -> Vec<&'a Model> {
    let q = query.trim().to_lowercase();
    models
        .iter()
        .filter(|m| {
            let ma = store.model_arch(m);
            family.is_none_or(|f| ma.family == f)
                && arch.is_none_or(|a| ma.scale == a)
                && (q.is_empty()
                    || m.name.to_lowercase().contains(&q)
                    || m.id.to_lowercase().contains(&q)
                    || ma.matches_query(&q)
                    || m.classes.iter().any(|c| c.to_lowercase().contains(&q))
                    || m.run_id
                        .as_deref()
                        .and_then(|id| store.run(id))
                        .is_some_and(|r| r.name.to_lowercase().contains(&q))
                    || eval_set(store, m).label.to_lowercase().contains(&q))
        })
        .collect()
}

/// Filters `models` by optional architecture and case-insensitive substring query.
#[cfg(test)]
pub fn filter_models<'a>(
    store: &crate::store::Store,
    models: &'a [Model],
    arch: Option<Arch>,
    query: &str,
) -> Vec<&'a Model> {
    filter_models_with_family(store, models, None, arch, query)
}

impl FoloApp {
    pub fn models(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let models = self.store.models.ready().cloned();
        let groups = models.as_ref().map(|m| group_models(&self.store, m, self.models_sort));
        let subtitle = match (&models, &groups, self.store.models.error()) {
            (Some(m), Some(g), _) => {
                let ranked = g.iter().filter(|g| g.set.ranked).count();
                let mut facts = vec![plural(m.len(), "model")];
                if ranked > 0 {
                    facts.push(counted(ranked as u64, "evaluation dataset", "evaluation datasets"));
                }
                facts.push(fmt_pair(bytes(m.iter().map(|m| m.bytes).sum())));
                facts.join(" · ")
            }
            (None, _, Some(_)) => "The model list didn't load".into(),
            _ => "Loading…".into(),
        };
        let query = self.model_search.read(cx).text().to_string();
        let is_filtered = self.models_family_filter.is_some()
            || self.models_arch_filter.is_some()
            || !query.trim().is_empty();
        let filtered: Vec<_> = filter_models_with_family(
            &self.store,
            models.as_deref().unwrap_or_default(),
            self.models_family_filter,
            self.models_arch_filter,
            &query,
        )
        .into_iter()
        .cloned()
        .collect();
        let selection = is_filtered.then(|| {
            super::compare::data::default_compare_models(
                &self.store,
                &filtered,
                filtered.first().filter(|_| filtered.len() == 1).map(|m| m.id.as_str()),
            )
        });
        let mut header_actions = Vec::new();
        {
            let mut u = self.mctx(window, cx);
            if models.as_ref().is_some_and(|m| m.len() >= 2) {
                header_actions.push(
                    u.opt(
                        "models-compare",
                        "Compare models",
                        Btn::Secondary,
                        Some("icons/git-compare-arrows.svg"),
                        filtered.is_empty().then_some("Clear filters to compare models"),
                        move |t, w, cx| {
                            if let Some(ids) = &selection {
                                t.model_compare.ids.clone_from(ids);
                            }
                            t.open_model_compare(None, w, cx);
                        },
                    )
                    .into_any_element(),
                );
            }
            header_actions.push(
                u.sec("models-open", "Open Playground", Some("icons/scan-eye.svg"), |t, w, cx| {
                    t.navigate(Route::Playground, w, cx)
                })
                .into_any_element(),
            );
        }
        let header = page_header(&t, "Models", subtitle, header_actions);
        if let Some(e) = self.store.models.error().cloned() {
            let err = self.error_panel(&e, "models-retry", window, cx);
            return self.page_frame(&t, header, err, cx);
        }
        let now = self.store.api.now();
        let content = self.content_width(window);
        let c = ModelCols::fit(content);
        let name_w = (content - c.fixed() - MODEL_SLACK).clamp(MODEL_NAME_MIN, 520.);
        let head = row_rule(&t, 16.)
            .bg(t.bg_hover)
            .h(px(36.))
            .child(th(&t, "Model").flex_1().min_w(px(MODEL_NAME_MIN)))
            .child(th(&t, "Architecture").w_fix(ARCH_W))
            .when(c.classes, |d| d.child(self.sort_th("classes", "Classes", 64., true, window, cx)))
            .child(self.sort_th("size", "Size", 84., true, window, cx))
            .child(self.sort_th("map", "mAP50-95", MAP_W, true, window, cx))
            .when(c.map50, |d| d.child(self.sort_th("map50", "mAP50", 72., true, window, cx)))
            .when(c.source, |d| d.child(th(&t, "Source run").w_fix(SOURCE_W)))
            .child(self.sort_th("created", "Created", 84., true, window, cx));
        let strong = |key: &str| self.models_sort.map_or("map", |s| s.0) == key;
        let body = match models {
            None => panel(&t).child(head).child(loading_rows(&t, "models", 4)).into_any_element(),
            Some(l) if l.is_empty() => {
                let step = self.next_first_step();
                let msg = match step {
                    FirstStep::AddDataset => {
                        "Models come from training runs, and a run needs a dataset first."
                    }
                    FirstStep::NewRun => {
                        "Train a run: when it finishes, its best weights appear here, ready to evaluate, export or try in the Playground."
                    }
                    FirstStep::Wait => {
                        "When a run finishes, its best weights appear here, ready to evaluate, export or try in the Playground."
                    }
                };
                let first = self.first_step_button("models-first", step, window, cx);
                panel(&t)
                    .child(
                        empty_state(&t, "icons/box.svg", "No models yet", msg, Tone::Neutral).children(first),
                    )
                    .into_any_element()
            }
            Some(l) => {
                let total = l.len();
                let mut sc = [0usize; 5];
                let (mut v1_n, mut v2_n, mut sc_all) = (0, 0, 0);
                for m in &l {
                    let ma = self.store.model_arch(m);
                    *(if ma.is_v2() { &mut v2_n } else { &mut v1_n }) += 1;
                    if self.models_family_filter.is_none_or(|f| ma.family == f) {
                        sc_all += 1;
                        let idx = match ma.scale {
                            Arch::N => 0,
                            Arch::S => 1,
                            Arch::M => 2,
                            Arch::L => 3,
                            Arch::X => 4,
                        };
                        sc[idx] += 1;
                    }
                }
                let (fam_seg, arch_seg) = {
                    let mut u = self.mctx(window, cx);
                    (
                        u.count_seg(
                            "models-family-filter",
                            &[
                                (None, "All", total),
                                (Some(ArchFamily::Folo), "v1", v1_n),
                                (Some(ArchFamily::Folo2), "v2", v2_n),
                            ],
                            self.models_family_filter,
                            |this, f, cx| {
                                this.models_family_filter = f;
                                cx.notify();
                            },
                        ),
                        u.count_seg(
                            "models-arch-filter",
                            &[
                                (None, "All", sc_all),
                                (Some(Arch::N), "n", sc[0]),
                                (Some(Arch::S), "s", sc[1]),
                                (Some(Arch::M), "m", sc[2]),
                                (Some(Arch::L), "l", sc[3]),
                                (Some(Arch::X), "x", sc[4]),
                            ],
                            self.models_arch_filter,
                            |this, a, cx| {
                                this.models_arch_filter = a;
                                cx.notify();
                            },
                        ),
                    )
                };
                let search = self.search_field("models-search", self.model_search.clone(), 240., window, cx);
                let toolbar = wrap_row(12.)
                    .child(fam_seg)
                    .child(arch_seg)
                    .child(div().flex_1().min_w(px(8.)))
                    .when(is_filtered, |d| {
                        d.child(
                            sm_tnum(
                                t.text_tertiary,
                                format!("{} of {}", filtered.len(), plural(total, "model")),
                            )
                            .whitespace_nowrap(),
                        )
                    })
                    .child(search);

                let table = if filtered.is_empty() {
                    let clear = self.mctx(window, cx).sec(
                        "models-filter-clear",
                        "Clear filters",
                        None,
                        |this, w, cx| {
                            (this.models_family_filter, this.models_arch_filter) = (None, None);
                            this.model_search.update(cx, |i, cx| i.set_text("", cx));
                            w.focus(&this.model_search.read(cx).focus_handle(cx));
                            cx.notify();
                        },
                    );
                    panel(&t)
                        .overflow_hidden()
                        .child(head)
                        .child(
                            empty_state(
                                &t,
                                "icons/list-filter.svg",
                                "No models match",
                                "Try another architecture or clear the search filter.",
                                Tone::Neutral,
                            )
                            .child(clear),
                        )
                        .into_any_element()
                } else {
                    let filtered_groups = if is_filtered {
                        group_models(&self.store, &filtered, self.models_sort)
                    } else {
                        groups.unwrap_or_default()
                    };
                    let ids: Rc<[String]> =
                        filtered_groups.iter().flat_map(|g| g.rows.iter().map(|m| m.id.clone())).collect();
                    let (mut out, mut i) = (Vec::new(), 0usize);
                    for g in filtered_groups {
                        let same_flags: Vec<bool> =
                            g.rows.iter().map(|m| same_as_best(&self.store, m)).collect();
                        let contenders: Vec<Option<f32>> = g
                            .rows
                            .iter()
                            .zip(&same_flags)
                            .map(|(m, &same)| (!same).then(|| m.metrics.map(|x| x.map50_95)).flatten())
                            .collect();
                        let mark = g.set.ranked.then(|| best_mark(&contenders, 3, 6));
                        out.push(group_head(&t, &g.set.label, g.rows.len(), g.set.ranked).into_any_element());
                        for (j, (m, same)) in g.rows.iter().zip(same_flags).enumerate() {
                            let word = mark.as_ref().and_then(|b| {
                                if b.best.contains(&j) {
                                    Some(best_word(b))
                                } else {
                                    same.then_some("same as best")
                                }
                            });
                            let decimals = mark.as_ref().map_or(3, |b| b.decimals);
                            out.push(
                                self.model_row(
                                    m, i, &ids, word, decimals, &c, name_w, now, &strong, window, cx,
                                ),
                            );
                            i += 1;
                        }
                    }
                    panel(&t).overflow_hidden().child(head).children(out).into_any_element()
                };
                col(12.).child(toolbar).child(table).into_any_element()
            }
        };
        self.page_frame(&t, header, body, cx)
    }

    #[allow(clippy::too_many_arguments)]
    fn model_row(
        &self,
        m: &Model,
        i: usize,
        ids: &Rc<[String]>,
        best: Option<&'static str>,
        decimals: usize,
        c: &ModelCols,
        name_w: f32,
        now: i64,
        strong: &dyn Fn(&str) -> bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let published = m.source == Some(crate::api::ModelSource::Published);
        let run = m.run_id.as_ref().and_then(|r| self.store.run(r)).map(|r| r.name.clone());
        let (id, key, ids_k) = (m.id.clone(), format!("model-row-{}", m.id), Rc::clone(ids));
        let e2e = self.model_e2e(m);
        let about = m.about.as_deref().filter(|_| published);
        let full = about.map_or_else(|| m.name.clone(), |a| format!("{} · {a}", m.name));
        let focus_text = self.ring(&self.fh(key.clone(), cx), window).then(|| {
            let base = time::parse(&m.created)
                .map_or_else(|| full.clone(), |c| format!("{full} · created {}", time::local_datetime(c)));
            if e2e { base + " · end-to-end head: predicts without NMS" } else { base }
        });
        let score = |v: Option<f32>, d: usize, on: bool| match v {
            Some(v) => sm_tnum(if on { t.text_primary } else { t.text_secondary }, format!("{v:.d$}"))
                .when(on, ModelDivExt::med),
            None => muted(&t, "–"),
        };
        let (ma, at) = (self.store.model_arch(m), time::parse(&m.created));
        let el = row_rule(&t, 16.)
            .id(SharedString::from(key.clone()))
            .when_some(focus_text, |d, s| d.child(focus_tip(&t, s, 36.)))
            .h(px(36.))
            .cursor_pointer()
            .hover(|s| s.bg(t.bg_hover))
            .active(|s| s.bg(t.bg_active))
            .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, w, cx| {
                let m = &ev.keystroke.modifiers;
                if m.control || m.alt || m.platform || m.shift {
                    return;
                }
                let next = match ev.keystroke.key.as_str() {
                    "down" => i + 1,
                    "up" if i > 0 => i - 1,
                    "home" if i > 0 => 0,
                    "end" if i + 1 < ids_k.len() => ids_k.len() - 1,
                    _ => return,
                };
                if let Some(id) = ids_k.get(next) {
                    this.focus_key_and_reveal(&format!("model-row-{id}"), w, cx);
                    cx.stop_propagation();
                }
            }))
            .child(
                div()
                    .id(SharedString::from(format!("m-name-{}", m.id)))
                    .flex_1()
                    .min_w(px(MODEL_NAME_MIN))
                    .when(about.is_some() || may_overflow(&m.name, ty::SM.size, name_w), |d| {
                        d.tooltip(tip(full.clone(), None))
                    })
                    .child(sm(t.text_primary, m.name.clone()).med().w(px(name_w)).ellipsis()),
            )
            .child(
                row(5.)
                    .w_fix(ARCH_W)
                    .child(
                        sm(if ma.is_v2() { t.accent_text } else { t.text_secondary }, ma.as_str())
                            .whitespace_nowrap(),
                    )
                    .when(ma.is_v2() && !e2e, |d| d.child(badge(&t, "v2", Tone::Accent)))
                    .when(e2e, |d| d.child(e2e_tag(&t, format!("e2e-m-{}", m.id)))),
            )
            .when(c.classes, |d| {
                d.child(num_cell(64., sm_tnum(t.text_secondary, m.classes.len().to_string())))
            })
            .child(num_cell(
                84.,
                div()
                    .id(SharedString::from(format!("m-size-{}", m.id)))
                    .when_some(model_storage(m), |d, s| d.tooltip(tip(format!("Stored as {s}"), None)))
                    .child(sm_tnum(t.text_secondary, fmt_pair(bytes(m.bytes))).whitespace_nowrap()),
            ))
            .child(num_cell(
                MAP_W,
                row(8.).children(best.map(|w| muted(&t, w).whitespace_nowrap())).child(score(
                    m.metrics.map(|x| x.map50_95),
                    decimals,
                    strong("map"),
                )),
            ))
            .when(c.map50, |d| d.child(num_cell(72., score(m.metrics.map(|x| x.map50), 3, strong("map50")))))
            .when(c.source, |d| {
                d.child(
                    sm(
                        if run.is_some() { t.text_secondary } else { t.text_tertiary },
                        run.unwrap_or_else(|| "—".into()),
                    )
                    .w_fix(SOURCE_W)
                    .ellipsis(),
                )
            })
            .child(num_cell(
                84.,
                sm_tnum(t.text_tertiary, at.map_or(String::new(), |c| time::ago(c, now)))
                    .id(SharedString::from(format!("mc-{}", m.id)))
                    .when_some(at, |d, c| d.tooltip(tip(time::local_datetime(c), None)))
                    .whitespace_nowrap(),
            ));
        self.bind(
            el,
            &key,
            0.,
            window,
            cx,
            act(move |this, w, cx| this.navigate(Route::Model(id.clone()), w, cx)),
        )
        .into_any_element()
    }

    fn sort_th(
        &self,
        key: &'static str,
        label: &'static str,
        w: f32,
        right: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.sort_th_on(self.models_sort, |a| &mut a.models_sort, "sort", key, label, w, right, window, cx)
    }

    /// A sortable column header: click or Enter/Space sorts by it (descending first, then flips).
    #[allow(clippy::too_many_arguments)]
    pub fn sort_th_on(
        &self,
        current: Option<(&'static str, bool)>,
        field: fn(&mut Self) -> &mut Option<(&'static str, bool)>,
        prefix: &str,
        key: &'static str,
        label: &'static str,
        w: f32,
        right: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let on = current.filter(|s| s.0 == key);
        let mark = || match on {
            Some((_, desc)) => icon(
                if desc { "icons/chevron-down.svg" } else { "icons/chevron-up.svg" },
                12.,
                t.text_primary,
            ),
            None => icon("icons/chevrons-up-down.svg", 12., t.text_disabled),
        };
        let id = format!("{prefix}-{key}");
        let el = hover_bg(&t, row(2.).id(SharedString::from(id.clone())))
            .w_fix(w)
            .h(px(24.))
            .when(right, |d| d.justify_end())
            .tooltip(tip(format!("Sort by {label}"), None))
            .when(right, |d| d.child(mark()))
            .child(
                sm(if on.is_some() { t.text_primary } else { t.text_secondary }, label)
                    .med()
                    .whitespace_nowrap(),
            )
            .when(!right, |d| d.child(mark()));
        self.mctx(window, cx)
            .bind_sm(el, &id, move |this, _, cx| {
                let sort = field(this);
                *sort = match *sort {
                    Some((k, desc)) if k == key => Some((key, !desc)),
                    _ => Some((key, true)),
                };
                cx.notify();
            })
            .into_any_element()
    }
}

const MODEL_NAME_MIN: f32 = 160.;
const MODEL_SLACK: f32 = 32. + 2. + 8.;
const ARCH_W: f32 = 100.;
const MAP_W: f32 = 130.;
const SOURCE_W: f32 = 150.;

fn group_head(t: &Theme, label: &str, n: usize, ranked: bool) -> folo_ui::Div {
    row_rule(t, 8.)
        .h(px(32.))
        .bg(t.bg_raised)
        .child(sm(t.text_secondary, label.to_string()).med().ellipsis())
        .child(sm_tnum(t.text_tertiary, n.to_string()))
        .when(!ranked, |d| d.child(muted(t, "not ranked").whitespace_nowrap()))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ModelCols {
    map50: bool,
    classes: bool,
    source: bool,
}

impl ModelCols {
    const BASE: [f32; 4] = [ARCH_W, 84., MAP_W, 84.];

    fn fit(content: f32) -> Self {
        let n = fit_prefix(content, &Self::BASE, &[72., 64., SOURCE_W], MODEL_NAME_MIN + MODEL_SLACK);
        Self { map50: n >= 1, classes: n >= 2, source: n >= 3 }
    }

    fn fixed(&self) -> f32 {
        fixed_cols_width(&Self::BASE, &[(self.map50, 72.), (self.classes, 64.), (self.source, SOURCE_W)])
    }
}
