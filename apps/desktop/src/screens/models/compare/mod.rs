//! Side-by-side model comparison (`Route::ModelCompare` / Versus) with summary metrics, per-class
//! AP deltas, and copy/save CSV & Markdown export.

pub(crate) mod data;
#[cfg(test)]
mod tests;

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, FontWeight, IntoElement, ParentElement, SharedString, Styled, Window, div, px,
};

use super::groups::eval_set_with_report;
use super::{
    ModelDivExt, arch_badge, col, fmt_pair, model_eval, panel_col, row, row_rule, sm, sm_tnum, wrap_row,
};
use crate::api::{Head, Model, ModelEval};
use crate::app::{FoloApp, Route, act, export_default_dir, picked_save};
use crate::arch::ModelArch;
use crate::controls::Btn;
use crate::screens::playground::write_export_bytes;
use crate::screens::{loading_rows, page_header};
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;

pub use data::{
    MODEL_COMPARE_MAX, ModelCompareState, build_model_compare_csv, build_model_compare_markdown,
    build_per_class_rows, fmt_signed_delta, fmt_signed_delta2, model_compare_filename,
    reconcile_compare_models, same_eval_set_with_evals,
};

struct CompareExportInputs {
    models: Vec<Model>,
    archs: Vec<ModelArch>,
    sets: Vec<String>,
    evals: Vec<Option<ModelEval>>,
    same: bool,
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
    text(ty::XS, ink).tnum().child(if decimals == 2 { fmt_signed_delta2(d) } else { fmt_signed_delta(d) })
}

fn compare_table_head(
    t: &Theme,
    lead_w: f32,
    lead_label: &str,
    primary_names: bool,
    chosen: &[Model],
) -> Div {
    let mut head = row_rule(t, 12.).py(px(10.)).child(div().w_fix(lead_w).child(caption(t, lead_label)));
    for (slot, m) in chosen.iter().enumerate() {
        head = head.child(
            row(6.)
                .grow_min0()
                .justify_end()
                .child(
                    sm(if primary_names { t.text_primary } else { t.text_secondary }, m.name.clone())
                        .when(primary_names, ModelDivExt::med)
                        .ellipsis(),
                )
                .when(slot == 0, |d| d.child(badge(t, "base", Tone::Accent))),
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
        if let Some(models) = self.store.models.ready().cloned() {
            reconcile_compare_models(&mut self.model_compare.ids, &self.store, &models);
        }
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
        if let Some(pos) = self.model_compare.ids.iter().position(|x| x == id) {
            let item = self.model_compare.ids.remove(pos);
            self.model_compare.ids.insert(0, item);
            cx.notify();
        }
    }

    fn model_compare_export_inputs(&self) -> Option<CompareExportInputs> {
        let all = self.store.models.ready()?;
        let mut ids = self.model_compare.ids.clone();
        reconcile_compare_models(&mut ids, &self.store, all);
        let models: Vec<Model> =
            ids.iter().filter_map(|id| all.iter().find(|m| m.id == *id).cloned()).collect();
        if models.is_empty() {
            return None;
        }
        let archs: Vec<ModelArch> = models.iter().map(|m| self.store.model_arch(m)).collect();
        let evals: Vec<Option<ModelEval>> =
            models.iter().map(|m| model_eval(&self.store, &m.id).cloned()).collect();
        let sets: Vec<String> = models
            .iter()
            .zip(evals.iter())
            .map(|(m, ev)| eval_set_with_report(&self.store, m, ev.as_ref()).label)
            .collect();
        let refs: Vec<&Model> = models.iter().collect();
        let e_refs: Vec<Option<&ModelEval>> = evals.iter().map(Option::as_ref).collect();
        let same = same_eval_set_with_evals(&self.store, &refs, &e_refs);
        Some(CompareExportInputs { models, archs, sets, evals, same })
    }

    pub(super) fn export_model_compare(&mut self, md: bool, save: bool, cx: &mut Context<Self>) {
        let Some(inp) = self.model_compare_export_inputs() else {
            self.toast(Tone::Neutral, "No models to compare yet", None, cx);
            return;
        };
        let m_refs: Vec<&Model> = inp.models.iter().collect();
        let e_refs: Vec<Option<&ModelEval>> = inp.evals.iter().map(Option::as_ref).collect();
        let content = if md {
            build_model_compare_markdown(&m_refs, &inp.archs, &inp.sets, &e_refs, inp.same)
        } else {
            build_model_compare_csv(&m_refs, &inp.archs, &inp.sets, &e_refs, inp.same)
        };
        if save {
            let (kind, ext) = if md { ("Markdown", "md") } else { ("CSV", "csv") };
            let filename = model_compare_filename(&m_refs, ext);
            self.save_model_compare_file(kind, filename, content.into_bytes(), cx);
        } else {
            cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(content));
            let (title, detail) = if md {
                ("Copied comparison Markdown", "compared with GFM summary & per-class AP tables.")
            } else {
                ("Copied comparison CSV", "compared with summary & per-class AP deltas.")
            };
            self.toast(
                Tone::Success,
                title,
                Some(format!("{} {detail}", plural(inp.models.len(), "model")).into()),
                cx,
            );
        }
    }

    fn save_model_compare_file(
        &mut self,
        kind: &'static str,
        filename: String,
        bytes: Vec<u8>,
        cx: &mut Context<Self>,
    ) {
        let rx = cx.prompt_for_new_path(&export_default_dir(), Some(&filename));
        cx.spawn(async move |this, cx| {
            let Some(path) = picked_save(&this, rx.await, cx) else { return };
            let written = cx
                .background_executor()
                .spawn(async move { write_export_bytes(&path, &bytes).map(|()| path) })
                .await;
            this.update(cx, |this, cx| match written {
                Ok(saved) => {
                    let reveal = saved.clone();
                    this.toast_with(
                        Tone::Success,
                        format!("Saved comparison {kind}"),
                        Some(saved.display().to_string().into()),
                        Some(("Show in folder".into(), act(move |_, _, cx| cx.reveal_path(&reveal)))),
                        cx,
                    );
                }
                Err(e) => this.toast(
                    Tone::Danger,
                    format!("Couldn't save comparison {kind}"),
                    Some(e.to_string().into()),
                    cx,
                ),
            })
            .ok();
        })
        .detach();
    }

    pub fn model_compare_view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let all_models = self.store.models.ready().cloned();
        let back_btn = self
            .mctx(window, cx)
            .sec("model-cmp-back", "All models", Some("icons/arrow-left.svg"), |t, w, cx| {
                t.navigate(Route::Models, w, cx)
            })
            .into_any_element();

        let Some(all) = all_models else {
            let header = page_header(&t, "Compare models", "Loading…", vec![back_btn]);
            if let Some(e) = self.store.models.error().cloned() {
                let err = self.error_panel(&e, "model-cmp-retry", window, cx);
                return self.page_frame(&t, header, err, cx);
            }
            return self.page_frame(&t, header, panel(&t).child(loading_rows(&t, "model-cmp", 4)), cx);
        };

        reconcile_compare_models(&mut self.model_compare.ids, &self.store, &all);
        let chosen: Vec<Model> = self
            .model_compare
            .ids
            .iter()
            .filter_map(|id| all.iter().find(|m| m.id == *id).cloned())
            .collect();
        for m in &chosen {
            self.ensure_eval(&m.id, cx);
        }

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

        let mut actions: Vec<AnyElement> = {
            let mut u = self.mctx(window, cx);
            [
                ("model-cmp-copy-csv", "Copy CSV", Btn::Secondary, "icons/copy.svg", false, false),
                ("model-cmp-save-csv", "Save CSV", Btn::Secondary, "icons/download.svg", false, true),
                ("model-cmp-copy-md", "Copy Markdown", Btn::Secondary, "icons/file-text.svg", true, false),
                ("model-cmp-save-md", "Save Markdown", Btn::Primary, "icons/download.svg", true, true),
            ]
            .into_iter()
            .map(|(k, lbl, kind, ic, md, save)| {
                u.btn(k, lbl, kind, Some(ic), move |t, _, cx| t.export_model_compare(md, save, cx))
                    .into_any_element()
            })
            .collect()
        };
        actions.push(back_btn);
        let header = page_header(
            &t,
            "Compare models",
            format!("{} · baseline: {}", plural(chosen.len(), "model"), chosen[0].name),
            actions,
        );

        let refs: Vec<&Model> = chosen.iter().collect();
        let archs: Vec<ModelArch> = chosen.iter().map(|m| self.store.model_arch(m)).collect();
        let eval_refs: Vec<Option<&ModelEval>> =
            chosen.iter().map(|m| model_eval(&self.store, &m.id)).collect();
        let same_set = same_eval_set_with_evals(&self.store, &refs, &eval_refs);
        let lead_w = if self.content_width(window) < 880. { 130. } else { 164. };
        let summary_panel = self.model_compare_summary(&t, &chosen, &archs, &eval_refs, same_set, lead_w);
        let per_class_panel = self.model_compare_per_class(&t, &chosen, &refs, &eval_refs, lead_w);
        let chips = self.model_compare_chips(&t, &chosen, &archs, &all, window, cx);

        let caveat = (!same_set).then(|| {
            row(8.)
                .pad_xy(14., 10.)
                .surface_box(t.warning_muted, t.warning_muted, radius::MD)
                .child(icon("icons/triangle-alert.svg", 14., t.warning_solid))
                .child(sm(
                    t.warning_text,
                    "Compared models come from different evaluation sets or unranked splits — compare mAP deltas with caution.",
                ))
        });
        self.page_frame(
            &t,
            header,
            col(16.).child(chips).children(caveat).child(summary_panel).child(per_class_panel),
            cx,
        )
    }

    fn model_compare_chips(
        &mut self,
        t: &Theme,
        chosen: &[Model],
        archs: &[ModelArch],
        all: &[Model],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let can_remove = chosen.len() > 2;
        let mut bar = wrap_row(8.);

        for (slot, (m, &arch)) in chosen.iter().zip(archs).enumerate() {
            let is_base = slot == 0;
            let (open_btn, base_btn, rm_btn) = {
                let mut u = self.mctx(window, cx);
                let mid_open = m.id.clone();
                let open_btn = u.ico(
                    &format!("model-cmp-open-{}", m.id),
                    "icons/arrow-up-right.svg",
                    "Open model",
                    move |t, w, cx| t.navigate(Route::Model(mid_open.clone()), w, cx),
                );
                let base_btn = (!is_base).then(|| {
                    let mid_base = m.id.clone();
                    u.sec(&format!("model-cmp-base-{}", m.id), "Baseline", None, move |t, w, cx| {
                        t.model_compare_make_baseline(&mid_base, cx);
                        w.focus(&t.fh(format!("model-cmp-open-{mid_base}"), cx));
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
                    .child(sm(t.text_primary, m.name.clone()).med().max_w(px(180.)).ellipsis())
                    .child(arch_badge(t, arch))
                    .when(is_base, |d| d.child(badge(t, "baseline", Tone::Accent)))
                    .children(base_btn)
                    .child(open_btn)
                    .children(rm_btn),
            );
        }

        let candidates: Vec<&Model> = all.iter().filter(|m| !chosen.iter().any(|c| c.id == m.id)).collect();
        if chosen.len() < MODEL_COMPARE_MAX && !candidates.is_empty() {
            let cand_ids: Vec<String> = candidates.iter().map(|c| c.id.clone()).collect();
            let options: Vec<(SharedString, Option<SharedString>)> = candidates
                .iter()
                .map(|c| {
                    let arch = self.store.model_arch(c).as_str();
                    let detail = c
                        .metrics
                        .as_ref()
                        .map_or_else(|| arch.into(), |x| format!("{arch} · mAP {}", f3(x.map50_95)));
                    (c.name.clone().into(), Some(detail.into()))
                })
                .collect();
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
            bar = bar.child(div().w(px(220.)).child(adder));
        }
        bar.into_any_element()
    }

    fn model_compare_summary(
        &self,
        t: &Theme,
        chosen: &[Model],
        archs: &[ModelArch],
        evals: &[Option<&ModelEval>],
        same_set: bool,
        lead_w: f32,
    ) -> AnyElement {
        let row_frame = |label: &'static str, cells: Vec<AnyElement>| {
            let mut r = row_rule(t, 12.)
                .min_h(px(36.))
                .py(px(6.))
                .child(div().w_fix(lead_w).child(sm(t.text_secondary, label)));
            for cell in cells {
                r = r.child(div().grow_min0().flex().items_center().justify_end().child(cell));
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
                    let delta =
                        (i > 0).then(|| val.zip(base)).flatten().map(|(v, b)| delta_span(t, v - b, d, dir));
                    div().flex().items_baseline().gap(px(6.)).child(main).children(delta).into_any_element()
                })
                .collect()
        };

        let mut p = panel_col(t)
            .overflow_hidden()
            .child(panel_header(t, "Summary metrics"))
            .child(compare_table_head(t, lead_w, "Metric", true, chosen))
            .child(row_frame(
                "Architecture",
                archs
                    .iter()
                    .map(|&ma| {
                        row(6.)
                            .child(sm(t.text_primary, ma.as_str()).font_family(crate::theme::MONO))
                            .when(ma.is_v2(), |d| d.child(badge(t, "v2", Tone::Accent)))
                            .into_any_element()
                    })
                    .collect(),
            ))
            .child(row_frame(
                "Evaluation set",
                chosen
                    .iter()
                    .zip(evals)
                    .map(|(m, &ev)| {
                        sm(t.text_secondary, eval_set_with_report(&self.store, m, ev).label)
                            .ellipsis()
                            .into_any_element()
                    })
                    .collect(),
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
        for (label, extract, d, hi, dir) in data::SUMMARY_METRICS {
            p = p.child(row_frame(label, metric_cells(extract, d, hi, dir)));
        }
        p.into_any_element()
    }

    fn model_compare_per_class(
        &self,
        t: &Theme,
        chosen: &[Model],
        refs: &[&Model],
        eval_refs: &[Option<&ModelEval>],
        lead_w: f32,
    ) -> AnyElement {
        let any_loading = chosen.iter().any(|m| self.store.evals.get(&m.id).is_some_and(|l| l.is_loading()));
        let any_failed =
            chosen.iter().any(|m| self.store.evals.get(&m.id).is_some_and(|l| l.error().is_some()));
        let rows = build_per_class_rows(refs, eval_refs);
        let status_hint = if any_loading {
            "AP50-95 · signed Δ vs baseline · loading evals…"
        } else if any_failed {
            "AP50-95 · signed Δ vs baseline · some evals failed to load"
        } else {
            "AP50-95 · signed Δ vs baseline"
        };
        let mut p = panel_col(t).overflow_hidden().child(panel_header(t, "Per-class AP deltas").child(sm(
            if any_failed && !any_loading { t.warning_text } else { t.text_tertiary },
            status_hint,
        )));

        if rows.is_empty() {
            let empty = if any_loading {
                loading_rows(t, "model-cmp-pc", 4)
            } else {
                let (title, desc, tone) = if any_failed {
                    (
                        "Couldn't load per-class evaluation",
                        "Evaluation reports for the selected models failed to load from the server.",
                        Tone::Warning,
                    )
                } else {
                    (
                        "No per-class evaluation yet",
                        "Per-class AP deltas appear once models have saved evaluation reports.",
                        Tone::Neutral,
                    )
                };
                empty_state(t, "icons/bar-chart-3.svg", title, desc, tone)
            };
            return p.child(empty).into_any_element();
        }

        p = p.child(compare_table_head(t, lead_w, "Class", false, chosen));
        for pc in rows {
            let mut r = row_rule(t, 12.)
                .min_h(px(34.))
                .py(px(6.))
                .child(div().w_fix(lead_w).child(sm(t.text_primary, pc.name).ellipsis()));
            for (i, cell) in pc.cells.iter().enumerate() {
                let main = match cell {
                    Some((ap, _)) => sm_tnum(t.text_primary, f3(*ap)),
                    None => sm(t.text_tertiary, "—"),
                };
                let delta = pc.deltas_50_95.get(i).copied().flatten().map(|d| delta_span(t, d, 3, true));
                r = r.child(
                    div()
                        .grow_min0()
                        .flex()
                        .items_baseline()
                        .justify_end()
                        .gap(px(6.))
                        .child(main)
                        .children(delta),
                );
            }
            p = p.child(r);
        }
        p.into_any_element()
    }
}
