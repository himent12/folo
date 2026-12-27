//! Side-by-side model comparison (`Route::ModelCompare` / Versus) with summary metrics, per-class
//! AP deltas, and copy/save CSV & Markdown export.

pub(crate) mod data;
mod evaluation;
mod table;
#[cfg(test)]
mod tests;

use std::rc::Rc;

use crate::screens::kit::prelude::*;

use super::{arch_badge, col, fmt_pair, panel_col, row, row_rule, wrap_row};
use crate::api::{Head, Model};
use crate::app::{FoloApp, Route};
use crate::arch::ModelArch;
use crate::controls::Btn;
use crate::screens::kit::{compare_make_baseline, loading_panel};
use crate::screens::{loading_rows, page_header};
use crate::theme::{Theme, radius, theme};
use crate::ui::*;
pub(crate) use evaluation::ModelCompareState;
use table::Comparison;

use data::{
    MODEL_COMPARE_MAX, build_model_compare_csv, build_model_compare_markdown, fmt_signed_delta,
    fmt_signed_delta2, model_compare_filename, reconcile_compare_models,
};

struct CompareExportInputs {
    models: Vec<Model>,
    archs: Vec<ModelArch>,
    comparison: Comparison,
}

fn duplicate_names(all: &[Model]) -> std::collections::HashSet<&str> {
    let mut seen = std::collections::HashSet::new();
    all.iter().map(|m| m.name.as_str()).filter(|s| !seen.insert(*s)).collect()
}

fn disambiguate(chosen: &mut [Model], all: &[Model]) {
    let duplicates = duplicate_names(all);
    for model in chosen {
        if duplicates.contains(model.name.as_str()) {
            model.name = format!("{} · {}", model.id, model.name);
        }
    }
}

// In a narrow closed picker the end of a run name is often hidden. Lead with the
// checkpoint kind on the trigger while keeping raw model names in menu options (for
// run-name typeahead), reports, and table headings.
fn picker_title(model: &Model, duplicate: bool) -> String {
    use crate::api::ModelSource;
    if model.run_id.is_some() && !matches!(model.source, Some(ModelSource::File | ModelSource::Published)) {
        for (suffix, kind) in [("-last", "Last"), ("-best", "Best")] {
            if let Some(run) = model.name.strip_suffix(suffix).filter(|name| !name.is_empty()) {
                return if duplicate {
                    format!("{kind} · {} · {run}", model.id)
                } else {
                    format!("{kind} · {run}")
                };
            }
        }
    }
    if duplicate { format!("{} · {}", model.id, model.name) } else { model.name.clone() }
}

fn compact_trigger_titles(all: &[Model]) -> std::collections::HashMap<&str, SharedString> {
    let raw: Vec<(&Model, String)> = all.iter().map(|m| (m, picker_title(m, false))).collect();
    let mut counts: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::with_capacity(raw.len());
    for (_, title) in &raw {
        *counts.entry(title.as_str()).or_default() += 1;
    }
    raw.iter()
        .map(|(m, title)| {
            let text = if counts[title.as_str()] > 1 { picker_title(m, true) } else { title.clone() };
            (m.id.as_str(), text.into())
        })
        .collect()
}

fn missing_delta(t: &Theme, slot: usize) -> Option<Div> {
    (slot > 0).then(|| xs(t.text_tertiary, "—").w_fix(46.).text_right())
}

fn delta_span(t: &Theme, d: f32, decimals: usize, dir: bool) -> Div {
    let eps = if decimals == 2 { 0.005 } else { 0.0005 };
    let ink = if !dir || d.abs() <= eps {
        t.text_tertiary
    } else if d > eps {
        t.success_text
    } else {
        t.danger_text
    };
    xs_tnum(ink, if decimals == 2 { fmt_signed_delta2(d) } else { fmt_signed_delta(d) })
        .w_fix(46.)
        .text_right()
}

// Keep enough room for the score and signed difference on a four-model laptop view.
fn score_bar(t: &Theme, slot: usize, value: Option<f32>, count: usize, lead: f32) -> Option<Div> {
    let width = match (count, lead < 150.) {
        (2, _) => 96.,
        (3, false) => 54.,
        _ => return None,
    };
    Some(fixed_cell(width, progress(t, value?, t.chart_series[slot], 4.)))
}

fn compare_table_head(
    t: &Theme,
    lead_w: f32,
    lead_label: &str,
    primary_names: bool,
    chosen: &[Model],
) -> Div {
    let mut head = row_rule(t, 12.).py(px(10.)).child(fixed_cell(lead_w, caption(t, lead_label)));
    for (slot, m) in chosen.iter().enumerate() {
        head = head.child(
            row(6.)
                .grow()
                .justify_end()
                .child(
                    sm(if primary_names { t.text_primary } else { t.text_secondary }, m.name.clone())
                        .when(primary_names, LayoutExt::med)
                        .ellipsis(),
                )
                .child_if(slot == 0, || badge(t, "base", Tone::Accent)),
        );
    }
    head
}

impl FoloApp {
    /// Opens side-by-side Model Compare (`Route::ModelCompare`), optionally seeding `seed` as
    /// baseline slot 0. Preserves `seed` when `store.models` is not loaded yet.
    pub fn open_model_compare(&mut self, seed: Option<String>, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(sid) = seed {
            self.model_compare.ids.retain(|id| id != &sid);
            self.model_compare.ids.insert(0, sid);
        }
        self.model_compare.from_filter = None;
        self.navigate(Route::ModelCompare, window, cx);
    }

    pub fn model_compare_add(&mut self, id: String, cx: &mut Context<Self>) {
        if self.model_compare.ids.len() < MODEL_COMPARE_MAX && !self.model_compare.ids.contains(&id) {
            self.model_compare.ids.push(id);
            cx.notify();
        }
    }

    pub fn model_compare_remove(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.model_compare.ids.len() > 2 {
            self.model_compare.ids.retain(|x| x != id);
            cx.notify();
        }
    }

    pub fn model_compare_make_baseline(&mut self, id: &str, cx: &mut Context<Self>) {
        if compare_make_baseline(&mut self.model_compare.ids, id) {
            cx.notify();
        }
    }

    fn model_compare_export_inputs(&self) -> Option<CompareExportInputs> {
        if !self.comparison_context_settled() {
            return None;
        }
        let all = self.store.models.ready()?;
        let mut ids = self.model_compare.ids.clone();
        reconcile_compare_models(&mut ids, &self.store, all);
        let mut models: Vec<Model> =
            ids.iter().filter_map(|id| all.iter().find(|m| m.id == *id).cloned()).collect();
        if models.len() < 2 || self.model_compare.pending() || ids != self.model_compare.ids {
            return None;
        }
        let archs = models.iter().map(|m| self.store.model_arch(m)).collect();
        let refs = models.iter().collect::<Vec<_>>();
        let comparison = Comparison::new(&self.store, &self.model_compare, &refs);
        disambiguate(&mut models, all);
        Some(CompareExportInputs { models, archs, comparison })
    }

    pub(super) fn export_model_compare(&mut self, md: bool, save: bool, cx: &mut Context<Self>) {
        let Some(inp) = self.model_compare_export_inputs() else {
            self.toast(Tone::Neutral, "Comparison is not ready yet", None, cx);
            return;
        };
        let m_refs: Vec<&Model> = inp.models.iter().collect();
        let content = if md {
            build_model_compare_markdown(&m_refs, &inp.archs, &inp.comparison)
        } else {
            build_model_compare_csv(&m_refs, &inp.archs, &inp.comparison)
        };
        if save {
            let (kind, ext) = if md { ("Markdown", "md") } else { ("CSV", "csv") };
            let filename = model_compare_filename(&m_refs, ext);
            self.save_text_export(
                Ok((content, filename, String::new())),
                format!("Saved comparison {kind}"),
                format!("Couldn't save comparison {kind}"),
                cx,
            );
        } else {
            let (title, detail) = if md {
                ("Copied comparison Markdown", "compared with GFM summary & per-class AP tables.")
            } else {
                ("Copied comparison CSV", "compared with summary & per-class AP deltas.")
            };
            self.copy_toast(
                content,
                Tone::Success,
                title,
                Some(format!("{} {detail}", plural(inp.models.len(), "model")).into()),
                cx,
            );
        }
    }

    fn comparison_context_settled(&self) -> bool {
        (self.store.runs.ready().is_some() || self.store.runs.error().is_some())
            && (self.store.datasets.ready().is_some() || self.store.datasets.error().is_some())
    }

    pub fn model_compare_view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let partial = self.store.runs.error().is_some() || self.store.datasets.error().is_some();
        let all_models = self.store.models.ready().filter(|_| self.comparison_context_settled());
        let back_btn = self
            .kit(window, cx)
            .nav_sec("model-cmp-back", "All models", "icons/arrow-left.svg", Route::Models)
            .into_any_element();

        let Some(all) = all_models else {
            let header = page_header(&t, "Compare models", "Loading…", vec![back_btn]);
            if let Some(e) = self
                .store
                .models
                .error()
                .or_else(|| self.store.runs.error())
                .or_else(|| self.store.datasets.error())
            {
                let err = self.error_panel_for(
                    Some("Could not load comparison details"),
                    e,
                    "model-cmp-retry",
                    window,
                    cx,
                );
                return self.page_frame(&t, header, err, cx);
            }
            return self.page_frame(&t, header, loading_panel(&t, "model-cmp", 4), cx);
        };

        if let Some(ids) = self.model_compare.from_filter.take() {
            let candidates =
                ids.iter().filter_map(|id| all.iter().find(|m| m.id == *id).cloned()).collect::<Vec<_>>();
            self.model_compare.ids = data::default_compare_models(
                &self.store,
                &candidates,
                candidates.first().filter(|_| candidates.len() == 1).map(|m| m.id.as_str()),
            );
        }
        reconcile_compare_models(&mut self.model_compare.ids, &self.store, all);
        let mut chosen: Vec<Model> = self
            .model_compare
            .ids
            .iter()
            .filter_map(|id| all.iter().find(|m| m.id == *id).cloned())
            .collect();
        self.ensure_comparison(&chosen, cx);

        if chosen.len() < 2 {
            let header = page_header(
                &t,
                "Compare models",
                "Need at least 2 trained models to compare side by side",
                vec![back_btn],
            );
            let empty = panel(&t).child(empty_state(
                &t,
                "icons/git-compare-arrows.svg",
                "Need 2 models to compare",
                "Finish at least two training runs to compare summary metrics and per-class AP deltas.",
                Tone::Neutral,
            ));
            return self.page_frame(&t, header, empty, cx);
        }

        if let Some(all) = self.store.models.ready() {
            disambiguate(&mut chosen, all);
        }
        let off = self.model_compare.pending().then_some("Waiting for evaluations");
        let mut actions: Vec<AnyElement> = {
            let mut u = self.kit(window, cx);
            [
                ("model-cmp-copy-csv", "Copy CSV", Btn::Secondary, "icons/copy.svg", false, false),
                ("model-cmp-save-csv", "Save CSV", Btn::Secondary, "icons/download.svg", false, true),
                ("model-cmp-copy-md", "Copy Markdown", Btn::Secondary, "icons/file-text.svg", true, false),
                ("model-cmp-save-md", "Save Markdown", Btn::Secondary, "icons/download.svg", true, true),
            ]
            .into_iter()
            .map(|(k, lbl, kind, ic, md, save)| {
                u.opt(k, lbl, kind, ic, off, move |t, _, cx| t.export_model_compare(md, save, cx))
                    .into_any_element()
            })
            .collect()
        };
        actions.push(back_btn);
        let header = page_header(
            &t,
            "Compare models",
            format!("{} of {MODEL_COMPARE_MAX} selected · B to cycle baseline", chosen.len()),
            actions,
        );

        let refs: Vec<&Model> = chosen.iter().collect();
        let archs: Vec<ModelArch> = chosen.iter().map(|m| self.store.model_arch(m)).collect();
        let comparison = Comparison::new(&self.store, &self.model_compare, &refs);
        let lead_w = if self.content_width(window) < 880. { 130. } else { 164. };
        let (summary_panel, details) = self.model_compare_summary(&t, &chosen, &archs, &comparison, lead_w);
        let per_class_panel = self.model_compare_per_class(&t, &chosen, &comparison, lead_w, window, cx);
        let chips = self.model_compare_chips(&t, &chosen, &archs, window, cx);

        let caveat = (!comparison.warnings.is_empty()).then(|| {
            row(8.)
                .pad_xy(14., 10.)
                .surface_box(t.warning_muted, t.warning_muted, radius::MD)
                .child(icon("icons/triangle-alert.svg", 14., t.warning_solid))
                .child(sm_wrap(t.warning_text, comparison.warnings.join(" ")).grow())
        });
        let retry = partial.then(|| {
            row(12.).pair(
                sm_wrap(t.text_secondary, "Run or dataset details are unavailable. Check the score sources.")
                    .grow(),
                self.kit(window, cx).retry("model-cmp-retry", |app, _, cx| app.retry_all(cx)),
            )
        });
        self.page_frame(
            &t,
            header,
            col(16.)
                .child(chips)
                .children(retry)
                .children(caveat)
                .child(summary_panel)
                .child(per_class_panel)
                .child(details),
            cx,
        )
    }

    /// Options in the same order as the visible menu. Each slot owns its current model.
    pub(crate) fn comparison_options(&self, slot: Option<usize>) -> Vec<&Model> {
        let Some(all) = self.store.models.ready() else { return Vec::new() };
        let current = slot.and_then(|i| self.model_compare.ids.get(i));
        all.iter().filter(|m| current == Some(&m.id) || !self.model_compare.ids.contains(&m.id)).collect()
    }

    fn comparison_labels(
        &self,
    ) -> std::collections::HashMap<&str, (SharedString, SharedString, Option<SharedString>)> {
        let all = self.store.models.ready().map(Vec::as_slice).unwrap_or_default();
        let duplicates = duplicate_names(all);
        let triggers = compact_trigger_titles(all);
        all.iter()
            .map(|m| {
                let arch = self.store.model_arch(m).as_str();
                let detail = m
                    .metrics
                    .as_ref()
                    .map_or_else(|| arch.into(), |x| format!("{arch} · mAP {}", f3(x.map50_95)));
                let menu_label = if duplicates.contains(m.name.as_str()) {
                    format!("{} · {}", m.id, m.name)
                } else {
                    m.name.clone()
                };
                let trigger =
                    triggers.get(m.id.as_str()).cloned().unwrap_or_else(|| picker_title(m, false).into());
                (m.id.as_str(), (trigger, menu_label.into(), Some(detail.into())))
            })
            .collect()
    }

    fn model_compare_chips(
        &self,
        t: &Theme,
        chosen: &[Model],
        archs: &[ModelArch],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        const SLOT_KEYS: [&str; MODEL_COMPARE_MAX] =
            ["model-cmp-slot-0", "model-cmp-slot-1", "model-cmp-slot-2", "model-cmp-slot-3"];
        let can_remove = chosen.len() > 2;
        let mut bar = wrap_row(8.);
        // Each slot has a different filter, but the same trigger title and menu entry for an ID.
        let labels = self.comparison_labels();
        let trigger_for = |model: &Model| {
            labels
                .get(model.id.as_str())
                .map(|(trigger, _, _)| trigger.clone())
                .unwrap_or_else(|| picker_title(model, false).into())
        };
        let options_for = |models: &[&Model]| {
            models
                .iter()
                .map(|model| {
                    labels
                        .get(model.id.as_str())
                        .map(|(_, option, detail)| (option.clone(), detail.clone()))
                        .unwrap_or_else(|| (model.name.clone().into(), None))
                })
                .collect::<Vec<_>>()
        };

        for (slot, (m, &arch)) in chosen.iter().zip(archs).enumerate() {
            let is_base = slot == 0;
            let candidates = self.comparison_options(Some(slot));
            let title = trigger_for(m);
            let picker = if candidates.len() > 1 {
                let index = candidates.iter().position(|c| c.id == m.id).unwrap_or(0);
                let ids: Vec<_> = candidates.iter().map(|c| c.id.clone()).collect();
                let selected = m.id.clone();
                let menu = self.kit(window, cx).select(
                    SLOT_KEYS[slot],
                    title,
                    options_for(&candidates),
                    index,
                    move |app, i, cx| {
                        if let Some(id) = ids.get(i)
                            && app.model_compare.ids.get(slot) == Some(&selected)
                            && !app.model_compare.ids.contains(id)
                            && app.store.model(id).is_some()
                        {
                            app.model_compare.ids[slot].clone_from(id);
                            cx.notify();
                        }
                    },
                );
                div().w(px(if chosen.len() >= 3 { 138. } else { 188. })).child(menu)
            } else {
                sm(t.text_primary, title).med().max_w(px(180.)).ellipsis()
            };
            let (open_btn, base_btn, rm_btn) = {
                let mut u = self.kit(window, cx);
                let mid_open = m.id.clone();
                let open_btn = u.ico(
                    &format!("model-cmp-open-{}", m.id),
                    "icons/arrow-up-right.svg",
                    "Open model",
                    move |t, w, cx| t.navigate(Route::Model(mid_open.clone()), w, cx),
                );
                let base_btn = (!is_base).then(|| {
                    let mid_base = m.id.clone();
                    u.plain(&format!("model-cmp-base-{}", m.id), "Set baseline", move |t, w, cx| {
                        t.model_compare_make_baseline(&mid_base, cx);
                        t.focus_key_and_reveal(&format!("model-cmp-open-{mid_base}"), w, cx);
                    })
                });
                let rm_btn = can_remove.then(|| {
                    let mid_rm = m.id.clone();
                    let fallback_focus = chosen
                        .get(slot.saturating_sub(1))
                        .filter(|c| c.id != m.id)
                        .or_else(|| chosen.get(slot + 1))
                        .map(|c| c.id.clone());
                    u.ico(
                        &format!("model-cmp-rm-{}", m.id),
                        "icons/x.svg",
                        "Remove from comparison",
                        move |t, w, cx| {
                            t.model_compare_remove(&mid_rm, cx);
                            if let Some(next_id) = fallback_focus.as_deref() {
                                w.focus(&t.fh(format!("model-cmp-open-{next_id}"), cx));
                            }
                        },
                    )
                });
                (open_btn, base_btn, rm_btn)
            };
            bar = bar.child(
                row(8.)
                    .pad_xy(10., 6.)
                    .surface_box(t.bg_raised, if is_base { t.accent_line } else { t.line_subtle }, radius::MD)
                    .child(picker)
                    .child_if(chosen.len() == 2, || arch_badge(t, arch))
                    .child_if(is_base, || badge(t, "Baseline", Tone::Accent))
                    .children(base_btn)
                    .child(open_btn)
                    .children(rm_btn),
            );
        }

        let candidates = self.comparison_options(None);
        if chosen.len() < MODEL_COMPARE_MAX && !candidates.is_empty() {
            let cand_ids: Vec<String> = candidates.iter().map(|c| c.id.clone()).collect();
            let options = options_for(&candidates);
            let adder = self.select(
                "model-cmp-add",
                "Add model…".into(),
                options,
                candidates.len(),
                window,
                cx,
                Rc::new(move |this, i, w, cx| {
                    if let Some(mid) = cand_ids.get(i).cloned() {
                        let will_unmount =
                            this.model_compare.ids.len() + 1 >= MODEL_COMPARE_MAX || cand_ids.len() <= 1;
                        this.model_compare_add(mid.clone(), cx);
                        if will_unmount {
                            w.focus(&this.fh(format!("model-cmp-open-{mid}"), cx));
                        }
                    }
                }),
            );
            bar = bar.child(div().w(px(if chosen.len() >= 3 { 132. } else { 220. })).child(adder));
        }
        bar.into_any_element()
    }

    fn model_compare_summary(
        &self,
        t: &Theme,
        chosen: &[Model],
        archs: &[ModelArch],
        comparison: &Comparison,
        lead_w: f32,
    ) -> (AnyElement, AnyElement) {
        let same_set = !self.model_compare.pending()
            && comparison.warnings.is_empty()
            && chosen[0].run_id.is_some()
            && chosen.iter().all(|m| m.run_id == chosen[0].run_id);
        let row_frame = |label: &'static str, cells: Vec<AnyElement>| {
            let mut r = row_rule(t, 12.)
                .min_h(px(36.))
                .py(px(6.))
                .child(fixed_cell(lead_w, sm(t.text_secondary, label)));
            for cell in cells {
                r = r.child(div().grow().row().justify_end().child(cell));
            }
            r
        };
        let tnum_row = |label: &'static str, f: fn(&Model) -> String| {
            row_frame(
                label,
                chosen.iter().map(|m| sm_tnum(t.text_secondary, f(m)).into_any_element()).collect(),
            )
        };
        let metric_cells = |extract: fn(&Model) -> Option<f32>, d: usize, hi: bool, dir: bool| {
            let eps = if d == 2 { 0.005 } else { 0.0005 };
            let vals: Vec<Option<f32>> =
                chosen.iter().map(|m| extract(m).filter(|v| v.is_finite())).collect();
            let base = vals.first().copied().flatten();
            let best = (hi && same_set).then(|| vals.iter().copied().flatten().reduce(f32::max)).flatten();
            vals.into_iter()
                .enumerate()
                .map(|(i, val)| {
                    let is_best = best.is_some_and(|b| val.is_some_and(|v| (v - b).abs() < eps));
                    let main = match val {
                        Some(v) => {
                            sm_tnum(if is_best { t.accent_text } else { t.text_primary }, format!("{v:.d$}"))
                                .when(is_best, |el| el.font_weight(FontWeight::SEMIBOLD))
                        }
                        None => sm(t.text_tertiary, "—"),
                    };
                    let delta = (i > 0)
                        .then(|| val.zip(base))
                        .flatten()
                        .map(|(v, b)| delta_span(t, v - b, d, dir && same_set))
                        .or_else(|| missing_delta(t, i));
                    row(8.)
                        .children(score_bar(t, i, val.filter(|_| dir), chosen.len(), lead_w))
                        .child(main)
                        .children(delta)
                        .into_any_element()
                })
                .collect()
        };

        let mut p = panel_col(t)
            .overflow_hidden()
            .child(panel_header(t, "Saved metrics"))
            .child(compare_table_head(t, lead_w, "Metric", true, chosen))
            .child(row_frame(
                "Score source",
                comparison
                    .saved
                    .iter()
                    .map(|label| sm_wrap(t.text_secondary, label.clone()).into_any_element())
                    .collect(),
            ));
        for (label, extract, d, hi, dir) in data::SUMMARY_METRICS {
            p = p.child(row_frame(label, metric_cells(extract, d, hi, dir)));
        }
        let summary = p.into_any_element();
        let mut p = panel_col(t)
            .overflow_hidden()
            .child(panel_header(t, "Model details"))
            .child(compare_table_head(t, lead_w, "Detail", false, chosen))
            .child(row_frame(
                "Architecture",
                archs.iter().map(|ma| sm(t.text_primary, ma.as_str()).into_any_element()).collect(),
            ))
            .child(row_frame(
                "Family",
                archs.iter().map(|ma| sm(t.text_secondary, ma.family.label()).into_any_element()).collect(),
            ))
            .child(tnum_row("Input size", |m| format!("{} px", m.imgsz)))
            .child(row_frame(
                "Head",
                chosen
                    .iter()
                    .map(|m| {
                        sm(t.text_secondary, if m.head == Head::O2o { "end-to-end" } else { "NMS (o2m)" })
                            .into_any_element()
                    })
                    .collect(),
            ));
        for (label, f) in [
            ("Parameters", (|m: &Model| fmt_pair(count_si(m.params))) as fn(&Model) -> String),
            ("Compute", |m| format!("{:.1} GFLOPs", m.flops_g)),
            ("File size", |m| fmt_pair(bytes(m.bytes))),
        ] {
            p = p.child(tnum_row(label, f));
        }
        (summary, p.into_any_element())
    }

    fn model_compare_per_class(
        &self,
        t: &Theme,
        chosen: &[Model],
        comparison: &Comparison,
        lead_w: f32,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let ap50 = self.model_compare.ap50;
        let selector =
            self.kit(window, cx).seg("model-cmp-ap", &["AP50-95", "AP50"], usize::from(ap50), |app, i, _| {
                app.model_compare.ap50 = i == 1
            });
        let header = panel_header(t, "Per-class AP").child(selector);
        let mut p = panel_col(t)
            .overflow_hidden()
            .pair(header, compare_table_head(t, lead_w, "Class", false, chosen));
        let mut source =
            row_rule(t, 12.).py(px(8.)).child(fixed_cell(lead_w, sm(t.text_secondary, "Evaluation")));
        for (slot, m) in chosen.iter().enumerate() {
            let failed = self.model_compare.reply(&m.id).is_some_and(|l| l.error().is_some());
            let mut cell = col(4.).grow().items_end().child(sm_wrap(
                if failed { t.warning_text } else { t.text_secondary },
                comparison.current[slot].clone(),
            ));
            if failed {
                let id = m.id.clone();
                cell = cell.child(self.kit(window, cx).retry(
                    &format!("model-cmp-retry-{id}"),
                    move |app, w, cx| {
                        if app
                            .model_compare
                            .reply(&id)
                            .and_then(|r| r.error())
                            .is_some_and(|e| e.code == "model_not_found")
                        {
                            app.model_compare.clear_reports();
                            app.retry_models(cx);
                            w.focus(&app.fh("model-cmp-back", cx));
                        } else if let Some(model) = app.store.model(&id).cloned() {
                            app.read_comparison(&model, cx);
                            w.focus(&app.fh(format!("model-cmp-open-{id}"), cx));
                        }
                    },
                ));
            }
            source = source.child(cell);
        }
        p = p.child(source);
        if comparison.rows.is_empty() {
            let empty = if self.model_compare.pending() {
                loading_rows(t, "model-cmp-pc", 4)
            } else {
                empty_state(
                    t,
                    "icons/bar-chart-3.svg",
                    "No per-class scores available",
                    "Only classes with labeled examples in the evaluation split have scores.",
                    Tone::Neutral,
                )
            };
            return p.child(empty).into_any_element();
        }
        for pc in &comparison.rows {
            let mut r = row_rule(t, 12.)
                .min_h(px(34.))
                .py(px(6.))
                .child(fixed_cell(lead_w, sm_wrap(t.text_primary, pc.name.clone())));
            let pick = |(avg, half): (f32, f32)| if ap50 { half } else { avg };
            let base = pc.cells[0].map(pick);
            for (i, cell) in pc.cells.iter().enumerate() {
                let score = cell.map(pick);
                let main = match score {
                    Some(ap) => sm_tnum(t.text_primary, f3(ap)),
                    None => sm(t.text_tertiary, "—"),
                };
                let delta = score
                    .zip(base)
                    .filter(|_| i > 0 && comparison.comparable[i])
                    .map(|(v, b)| {
                        delta_span(
                            t,
                            v - b,
                            3,
                            !self.model_compare.pending() && comparison.warnings.is_empty(),
                        )
                    })
                    .or_else(|| missing_delta(t, i));
                r = r.child(
                    div()
                        .grow()
                        .row()
                        .justify_end()
                        .gap(px(8.))
                        .children(score_bar(t, i, score, chosen.len(), lead_w))
                        .child(main)
                        .children(delta),
                );
            }
            p = p.child(r);
        }
        p.into_any_element()
    }
}
