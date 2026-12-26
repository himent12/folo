//! The Recent runs and Best models tables.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{col, hstack, ov_panel, ov_table_head, ov_table_row, sm, sm_tnum, tip0, vstack, w_fix};
use crate::api::{Run, time};
use crate::app::{FoloApp, Route};
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

impl FoloApp {
    pub(super) fn recent_runs(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let RecentCols { name: name_w, meta: meta_col, created } = RecentCols::fit(self.main_w(window));
        let meta_w = meta_col.unwrap_or(0.);
        let now = self.store.api.now();
        let all = self.view_all("ov-runs-all", "All runs", Route::Runs, window, cx);
        let heads = ov_table_head(&t)
            .child(th(&t, "Run").w_fix(name_w))
            .child_if(meta_col.is_some(), || th(&t, "Architecture · dataset").w_fix(meta_w))
            .child(th(&t, "Status").w_fix(STATUS_W))
            .child(th(&t, "Progress").w_fix(PROG_W))
            .child(div().flex_1())
            .child(right_cell(BEST_W, th(&t, "Best mAP50-95")))
            .child_if(created, || right_cell(WHEN_W, th(&t, "Created")));
        let body = match &self.store.runs {
            Load::Ready(runs) if runs.is_empty() => div()
                .child(empty_state(
                    &t,
                    "icons/activity.svg",
                    "No runs yet",
                    "Runs you start appear here with their progress and best mAP.",
                    Tone::Neutral,
                ))
                .into_any_element(),
            Load::Ready(runs) => {
                let runs: Vec<Run> = runs.iter().take(5).cloned().collect();
                col()
                    .pb(px(4.))
                    .child(heads)
                    .children(runs.into_iter().map(|r| {
                        let created_at = time::parse(&r.created);
                        let stale = self.store.run_is_stale(&r);
                        let progress_el = w_fix(PROG_W).map(|d| {
                            if r.status == crate::api::RunStatus::Queued {
                                d.child(
                                    sm(
                                        t.text_tertiary,
                                        if stale { "Queued".into() } else { waiting_text(&r) },
                                    )
                                    .nw(),
                                )
                            } else {
                                d.child(run_progress_cell(&t, &r, stale, 56.))
                            }
                        });
                        let best = right_cell(
                            BEST_W,
                            sm_tnum(
                                if r.best.is_some() { t.text_primary } else { t.text_tertiary },
                                r.best
                                    .as_ref()
                                    .map_or_else(|| SharedString::from("–"), |b| f3(b.map50_95).into()),
                            ),
                        );
                        let (id, key, e2e) = (
                            r.id.clone(),
                            format!("ov-run-{}", r.id),
                            r.config.head == crate::api::Head::O2o,
                        );
                        let focus_text = self.ring(&self.fh(key.clone(), cx), window).then(|| {
                            let who = format!("{} · {}", r.name, self.run_meta(&r));
                            let base = created_at.map_or(who.clone(), |c| {
                                format!("{who} · created {}", time::local_datetime(c))
                            });
                            if e2e { base + " · end-to-end head: predicts without NMS" } else { base }
                        });
                        let row = ov_table_row(&t, &key, focus_text)
                            .child(
                                w_fix(name_w)
                                    .id(SharedString::from(format!("ov-rn-{}", r.id)))
                                    .map(|d| {
                                        if meta_col.is_none() {
                                            d.tooltip(tip0(format!("{} · {}", r.name, self.run_meta(&r))))
                                        } else if may_overflow(&r.name, ty::SM.size, name_w) {
                                            d.tooltip(tip0(r.name.clone()))
                                        } else {
                                            d
                                        }
                                    })
                                    .child(sm(t.text_primary, r.name.clone()).med().w_full().ellipsis()),
                            )
                            .when(meta_col.is_some(), |d| {
                                let ds_name = self.store.run_dataset_name(&r);
                                d.child(fixed_cell(
                                    meta_w,
                                    meta_row(
                                        ty::SM,
                                        t.text_tertiary,
                                        self.store.run_arch(&r).as_str(),
                                        e2e.then(|| e2e_tag(&t, format!("e2e-ovr-{}-{meta_w}", r.id))),
                                        std::slice::from_ref(&ds_name),
                                    ),
                                ))
                            })
                            .child(fixed_cell(STATUS_W, status_dot(&t, &r, &format!("ov-{}", r.id), stale)))
                            .child(progress_el)
                            .child(div().flex_1())
                            .child(best)
                            .when(created, |d| {
                                let when = created_at.map_or(String::new(), |c| time::ago(c, now));
                                d.child(right_cell(
                                    WHEN_W,
                                    sm_tnum(t.text_tertiary, when)
                                        .id(SharedString::from(format!("ov-rc-{}", r.id)))
                                        .when_some(created_at, |d, c| {
                                            d.tooltip(tip0(time::local_datetime(c)))
                                        })
                                        .nw(),
                                ))
                            });
                        self.kit(window, cx).bind_any(row, &key, radius::MD, move |this, w, cx| {
                            this.navigate(Route::Run(id.clone()), w, cx)
                        })
                    }))
                    .into_any_element()
            }
            _ => loading_rows(&t, "ov-runs", 5).into_any_element(),
        };
        ov_panel(&t).pair(panel_header(&t, "Recent runs").child(all), body).into_any_element()
    }

    pub(super) fn top_models(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let all = self.view_all("ov-models-all", "All models", Route::Models, window, cx);
        let body = match &self.store.models {
            Load::Ready(models) if models.is_empty() => div()
                .child(empty_state(
                    &t,
                    "icons/box.svg",
                    "No models yet",
                    "Finished runs save their best weights here.",
                    Tone::Neutral,
                ))
                .into_any_element(),
            Load::Ready(models) => 'card: {
                let mut best: Vec<(String, crate::api::Model)> = Vec::new();
                for m in models.iter().filter(|m| m.metrics.is_some()) {
                    let Some(ds) = self.store.model_dataset(m).map(str::to_string) else { continue };
                    match best.iter_mut().find(|(d, _)| *d == ds) {
                        Some((_, b)) if crate::store::better_model(m, b).is_lt() => *b = m.clone(),
                        Some(_) => {}
                        None => best.push((ds, m.clone())),
                    }
                }
                let name_of = |ds: &str| self.store.dataset_name(ds);
                best.sort_by_key(|(ds, _)| name_of(ds));
                let models: Vec<(String, crate::api::Model)> =
                    best.into_iter().map(|(ds, m)| (name_of(&ds), m)).collect();
                if models.is_empty() {
                    let msg = if self.store.runs.error().is_some() {
                        "Runs didn't load, so the datasets models were trained on aren't known: retry above."
                    } else if self.store.runs.ready().is_none() {
                        "Waiting for runs to say which dataset each model was trained on."
                    } else {
                        "Evaluated models trained here show up per dataset."
                    };
                    break 'card div()
                        .child(empty_state(&t, "icons/box.svg", "Nothing to compare yet", msg, Tone::Neutral))
                        .into_any_element();
                }
                let wide = !self.tables_beside(window);
                let panel_w = if wide { self.content_width(window) } else { self.side_w(window) };
                let fixed = if wide { 120. + 64. + 64. + 80. } else { 64. };
                let free = panel_w - BEST_ROW_EXTRA - fixed - COL_GAP * if wide { 5. } else { 2. };
                let shown = &models[..models.len().min(5)];
                let tw = |w: &mut Window, s: &str| f32::from(crate::charts::text_width(w, s, ty::SM.size));
                let ds_widths: Vec<f32> = shown.iter().map(|(ds, _)| tw(window, ds)).collect();
                let ds_need = ds_widths.iter().copied().fold(tw(window, "Dataset"), f32::max);
                let name_need = shown.iter().map(|(_, m)| tw(window, &m.name) * 1.05).fold(0., f32::max);
                let ds_w = best_dataset_w(free, ds_need, name_need);
                let now = self.store.api.now();
                let heads = ov_table_head(&t)
                    .pair(th(&t, "Dataset").w_fix(ds_w), th(&t, "Best model").flex_1())
                    .child_if(wide, || th(&t, "Architecture").w_fix(120.))
                    .child(right_cell(64., th(&t, "mAP50-95")))
                    .when(wide, |d| {
                        d.pair(right_cell(64., th(&t, "mAP50")), right_cell(80., th(&t, "Created")))
                    });
                col()
                    .pb(px(4.))
                    .child(heads)
                    .children(models.into_iter().zip(ds_widths).map(|((ds_name, m), ds_text_w)| {
                        let (id, key) = (m.id.clone(), format!("ov-model-{}", m.id));
                        let map = m.metrics.as_ref().map_or(0., |m| m.map50_95);
                        let focus_text = self
                            .ring(&self.fh(key.clone(), cx), window)
                            .then(|| format!("{} · {ds_name}", m.name));
                        let row = ov_table_row(&t, &key, focus_text)
                            .child(
                                w_fix(ds_w)
                                    .id(SharedString::from(format!("ov-md-{}", m.id)))
                                    .when(ds_w < ds_text_w.ceil() + 1., |d| d.tooltip(tip0(ds_name.clone())))
                                    .child(sm(t.text_secondary, ds_name.clone()).w_full().ellipsis()),
                            )
                            .child(
                                hstack(6.)
                                    .id(SharedString::from(format!("ov-mn-{}", m.id)))
                                    .tooltip(tip0(format!("{} · {ds_name}", m.name)))
                                    .grow()
                                    .child(sm(t.text_primary, m.name.clone()).med().min_w_0().ellipsis()),
                            )
                            .when(wide, |d| {
                                let arch = format!("{} · {} px", self.store.model_arch(&m).as_str(), m.imgsz);
                                d.child(sm_tnum(t.text_secondary, arch).w_fix(120.).ellipsis())
                            })
                            .child(right_cell(64., sm_tnum(t.text_secondary, f3(map))))
                            .when(wide, |d| {
                                let map50 = m
                                    .metrics
                                    .as_ref()
                                    .map_or_else(|| SharedString::from("–"), |m| f3(m.map50).into());
                                let created =
                                    time::parse(&m.created).map_or(String::new(), |c| time::ago(c, now));
                                d.pair(
                                    right_cell(64., sm_tnum(t.text_tertiary, map50)),
                                    right_cell(80., sm(t.text_tertiary, created).nw()),
                                )
                            });
                        self.kit(window, cx).bind_any(row, &key, radius::MD, move |this, w, cx| {
                            this.navigate(Route::Model(id.clone()), w, cx)
                        })
                    }))
                    .into_any_element()
            }
            Load::Failed(e) => {
                let retry = self.kit(window, cx).sec(
                    "ov-models-retry",
                    "Retry",
                    Some("icons/refresh-cw.svg"),
                    |this, _, cx| this.retry_models(cx),
                );
                vstack(8.)
                    .p(px(16.))
                    .items_start()
                    .pair(sm(t.danger_text, e.message.clone()).wrap(), retry)
                    .into_any_element()
            }
            _ => loading_rows(&t, "ov-models", 5).into_any_element(),
        };
        ov_panel(&t).pair(panel_header(&t, "Best models").child(all), body).into_any_element()
    }
}

const STATUS_W: f32 = 96.;
const PROG_W: f32 = 120.;
const BEST_W: f32 = 96.;
const WHEN_W: f32 = 80.;
const META_W: f32 = 150.;
const NAME_MIN: f32 = 140.;
const COL_GAP: f32 = 12.;
const BEST_ROW_EXTRA: f32 = 8. + 24. + 2. + 4.;
const DS_MIN: f32 = 56.;
const ROW_EXTRA: f32 = 8. + 24. + 2. + 24.;

pub(super) fn best_dataset_w(free: f32, ds_need: f32, name_need: f32) -> f32 {
    let ds_need = ds_need.ceil() + 1.;
    ds_need.min((free - name_need.ceil()).max(DS_MIN.min(ds_need))).floor()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RecentCols {
    pub name: f32,
    pub meta: Option<f32>,
    pub created: bool,
}

impl RecentCols {
    pub fn fit(list_w: f32) -> Self {
        let mut need = NAME_MIN + STATUS_W + PROG_W + BEST_W + 4. * COL_GAP + ROW_EXTRA;
        let created = list_w >= need + WHEN_W + COL_GAP;
        if created {
            need += WHEN_W + COL_GAP;
        }
        let meta = created && list_w >= need + META_W + COL_GAP;
        if meta {
            need += META_W + COL_GAP;
        }
        let spare = (list_w - need).max(0.);
        if meta {
            let [name, meta_w] = share_spare(spare, [(NAME_MIN, 2., 280.), (META_W, 1., 240.)]);
            RecentCols { name, meta: Some(meta_w), created }
        } else {
            RecentCols { name: (NAME_MIN + spare).min(280.).floor(), meta: None, created }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::page::side_width;
    use super::{DS_MIN, RecentCols, best_dataset_w};

    #[test]
    fn best_models_cut_the_dataset_before_the_model_name() {
        assert_eq!(best_dataset_w(400., 90., 150.), 91.);
        assert_eq!(best_dataset_w(206., 104., 140.), 66.);
        assert_eq!(best_dataset_w(206., 104., 200.), DS_MIN);
        assert_eq!(best_dataset_w(100., 40., 200.), 41.);
    }

    #[test]
    fn best_models_take_a_third_of_the_row_but_at_least_380_px() {
        assert_eq!(side_width(1000.), 380.);
        assert_eq!(side_width(1392.), 458.);
    }

    #[test]
    fn recent_runs_drop_whole_columns_beside_best_models() {
        let at_1280 = RecentCols::fit(1000. - 16. - side_width(1000.));
        assert!(!at_1280.created && at_1280.meta.is_none() && at_1280.name >= 140., "{at_1280:?}");
        for w in [872., 1392. - 16. - side_width(1392.)] {
            let c = RecentCols::fit(w);
            assert!(c.created && c.meta.is_some(), "{w}: {c:?}");
        }
        let narrow = RecentCols::fit(520.);
        assert!(!narrow.created && narrow.meta.is_none());
    }
}
