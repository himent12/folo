//! A model's page: its header, metrics and evaluation layout, and the export menu.

use crate::screens::kit::prelude::*;

use super::{arch_badge, col, eval_dataset_split, hover_bg, model_eval, row, run_dataset_split};
use crate::api::{Model, ModelEval, ModelMetrics, time};
use crate::screens::{detail_header, page_header};
use crate::store::is_detector;

impl FoloApp {
    pub fn model_view(&mut self, id: &str, window: &mut Window, cx: &mut Cx<'_>) -> El {
        let t = theme(cx);
        let Some(m) = self.store.model(id).cloned() else {
            let header = page_header(&t, "Model", "", vec![]);
            let missing = |title: &str, msg: &str, tone: Tone, btn: AnyElement| {
                panel(&t)
                    .pair(
                        toned_empty_state(&t, "icons/circle-alert.svg", title, msg, tone),
                        div().pb(px(24.)).flex().justify_center().child(btn),
                    )
                    .any()
            };
            let body = if self.store.models.is_loading() {
                loading_panel(&t, "model", 5)
            } else if let Some(e) = self.store.models.error().cloned() {
                let btn = self.kit(window, cx).retry("model-retry", |t, _, cx| t.retry_models(cx));
                missing("Models didn't load", &e.message, Tone::Danger, btn.any())
            } else {
                let btn = self.kit(window, cx).nav_sec(
                    "model-all",
                    "All models",
                    "icons/arrow-left.svg",
                    Route::Models,
                );
                missing("Model not found", "It may have been deleted or moved.", Tone::Neutral, btn.any())
            };
            return self.page_frame(&t, header, body, cx);
        };
        let detects = is_detector(&m);
        if detects {
            self.ensure_eval(id, cx);
        }
        let now = self.store.api.now();
        let run = m.run_id.as_ref().and_then(|r| self.store.run(r)).cloned();
        let created = time::parse(&m.created).map_or(String::new(), |c| time::ago(c, now));

        let export_btn = self.export_menu(&m, window, cx);
        let (e2e, ma) = (self.model_e2e(&m), self.store.model_arch(&m));
        let title = row(10.)
            .full_min0()
            .pair(
                text(ty::X2XL, t.text_primary).min_w_0().ellipsis().child(m.name.clone()),
                unshrunk(arch_badge(&t, ma)),
            )
            .child_if(e2e, || unshrunk(e2e_tag(&t, "e2e-model-head")));
        let mut subtitle = row(6.).child(text(ty::BASE, t.text_secondary).child(format!(
            "{} px · {}{}{} · created {created}",
            m.imgsz,
            counted(m.classes.len() as u64, "class", "classes"),
            model_storage(&m).map_or(String::new(), |s| format!(" · {s} weights")),
            if m.trained_with.is_some_and(|w| w.amp) { " · trained in f16" } else { "" },
        )));
        if run.is_none() && m.source == Some(crate::api::ModelSource::Published) {
            subtitle = subtitle.child(
                div()
                    .id("model-about")
                    .when_some(m.about.clone(), |d, a| d.tip(a))
                    .child(text(ty::BASE, t.text_tertiary).child("· published weights")),
            );
        }
        if let Some(r) = run {
            let rid = r.id.clone();
            let link = hover_bg(&t, row(4.).id("model-run-link").px(px(4.)).ml(px(-6.))).trio(
                text(ty::BASE, t.text_tertiary).child("· from"),
                text(ty::BASE, t.text_primary).child(r.name),
                icon("icons/arrow-up-right.svg", 12., t.text_tertiary),
            );
            subtitle =
                subtitle.child(self.kit(window, cx).bind_sm(link, "model-run-link", move |t, w, cx| {
                    t.navigate(Route::Run(rid.clone()), w, cx)
                }));
        }
        let header_actions = if detects {
            let has_cmp = self.store.detectors().nth(1).is_some();
            let rl_on = self.rl_on();
            let mut u = self.kit(window, cx);
            let mut acts = Vec::with_capacity(4);
            if has_cmp {
                let cmp_id = m.id.clone();
                acts.push(
                    u.sec("model-compare", "Compare", "icons/git-compare-arrows.svg", move |t, w, cx| {
                        t.open_model_compare(Some(cmp_id.clone()), w, cx)
                    })
                    .any(),
                );
            }
            if rl_on {
                let rl_id = m.id.clone();
                acts.push(
                    u.sec("model-rl", "RL this model", "icons/zap.svg", move |t, w, cx| {
                        t.open_rl_for_base(format!("detect:{rl_id}"), w, cx)
                    })
                    .tip("Generate RL environments and train a policy from this detector")
                    .any(),
                );
            }
            let mid = m.id.clone();
            let try_btn = u
                .pri("model-try", "Try in Playground", "icons/scan-eye.svg", move |t, w, cx| {
                    t.open_model_in_playground(mid.clone(), false, w, cx);
                })
                .tip("Inspect predictions with the current Playground settings")
                .any();
            acts.extend([export_btn, try_btn]);
            acts
        } else {
            Vec::new()
        };
        let header = detail_header(&t, title, subtitle, header_actions);

        let mm = m.metrics;
        let head_ds = headline_source(
            &m,
            model_eval(&self.store, &m.id),
            run_dataset_split(&self.store, &m).map(|(_, name, split)| (name, split)),
        );
        let op_point = pr_caption(
            mm.as_ref().and_then(|x| operating_conf(x.best_f1_conf, x.precision, x.recall)),
            "",
            true,
        );
        let lift = baseline_lift(KPI_HEADLINE, KPI_VALUE);
        let tile = |basis: f32, label: &str, body: Div, note: Div| {
            div()
                .flex_grow()
                .flex_basis(folo_ui::relative(basis))
                .min_w_0()
                .pad_xy(16., 14.)
                .child(col(4.).min_w_0().trio(kpi_label(&t, label), body, note))
        };
        let aligned =
            |inner: Div| div().h(px(KPI_HEADLINE.line)).flex().items_end().child(inner.pb(px(lift)));
        let small = |basis: f32, label: &str, value: String, unit: &str, note: SharedString| {
            tile(
                basis,
                label,
                aligned(metric(&t, value, unit, KPI_VALUE, KPI_UNIT)),
                kpi_note(&t).child(note),
            )
        };
        let ((p, pu), (b, bu)) = (count_si(m.params), bytes(m.bytes));
        let kpis = panel(&t)
            .flex()
            .trio(
                tile(
                    0.255,
                    "mAP50-95",
                    text(KPI_HEADLINE, t.text_primary)
                        .h(px(KPI_HEADLINE.line))
                        .tnum()
                        .child(mm.as_ref().map_or("–".into(), |x| f3(x.map50_95))),
                    kpi_note(&t).nw().ellipsis().child(match &head_ds {
                        Some((d, split)) => format!("IoU 0.50–0.95 · {}", split_label(d, split, None)),
                        None => "IoU 0.50–0.95".into(),
                    }),
                ),
                vline(&t),
                small(0.144, "mAP50", mm.as_ref().map_or("–".into(), |x| f3(x.map50)), "", "IoU 0.50".into()),
            )
            .trio(
                vline(&t),
                tile(
                    0.235,
                    "Precision / Recall",
                    aligned(metric_pair(
                        &t,
                        KPI_VALUE,
                        mm.as_ref().map_or("–".into(), |x| format!("{:.3}", x.precision)),
                        mm.as_ref().map_or("–".into(), |x| format!("{:.3}", x.recall)),
                    )),
                    kpi_note(&t).wrap().child(op_point),
                ),
                vline(&t),
            )
            .trio(
                small(0.144, "Parameters", p, pu, format!("{:.1} GFLOPs", m.flops_g).into()),
                vline(&t),
                small(0.144, "File size", b, bu, ".folo".into()),
            );

        let export_cli = detects.then(|| self.export_cli_panel(&m, window, cx));
        let eval = self.store.evals.get(id).cloned();
        let details = self.details_panel(
            &m,
            eval.as_ref().and_then(Load::ready).map(std::sync::Arc::as_ref),
            window,
            cx,
        );
        let mid: Vec<AnyElement> = match eval {
            _ if !detects => vec![
                panel(&t)
                    .child(empty_state(
                        &t,
                        "icons/chart-line.svg",
                        "Not evaluated",
                        &format!(
                            "Its task is {}. The server can run, evaluate, export and train detectors only.",
                            m.task.as_deref().unwrap_or_default()
                        ),
                    ))
                    .any(),
            ],
            Some(Load::Ready(ev)) => {
                let prepared = self.model_eval_cache.get_or_build(&ev);
                let pr = self.pr_panel(&m, &ev, &prepared, window, cx);
                let cm = self.confusion_panel(&m, &ev, &prepared, window, cx);
                elems![div().flex().child(pr), div().flex().child(cm)]
            }
            Some(Load::Failed(e)) if e.code == "not_supported" => vec![
                panel(&t)
                    .child(empty_state(
                        &t,
                        "icons/chart-line.svg",
                        "Evaluation isn't available on this server",
                        "Its PR curves and confusion matrix need a server that evaluates models. `folo val` prints its metrics in a terminal.",
                    ))
                    .any(),
            ],
            Some(Load::Failed(e)) => vec![self.error_panel(&e, "eval-retry", window, cx)],
            _ => vec![div().h(px(360.)).child(skeleton(&t, "eval")).any()],
        };
        self.page_frame(
            &t,
            header,
            col(16.).child(kpis).children(mid).child(details).children(export_cli),
            cx,
        )
    }

    fn export_menu(&mut self, m: &Model, window: &mut Window, cx: &mut Cx<'_>) -> El {
        let t = theme(cx);
        let open = self.export_open;
        let any_busy = self.exporting.iter().any(|(id, _)| id == &m.id);
        let ((half, hu), (onnx, ou)) = (bytes(m.params * 2), bytes(m.params * 4));
        let options = [
            ("folo-f16", "FOLO · f16", format!("≈ {half} {hu} · half-precision weights for GPU inference")),
            ("onnx", "ONNX", format!("≈ {onnx} {ou} · f32, opset 17, for other runtimes")),
        ];
        let is_busy = |fmt: &'static str| self.exporting.iter().any(|(id, f)| id == &m.id && *f == fmt);
        let (n, fmts) = (options.len(), [options[0].0, options[1].0]);
        let enabled = fmts.map(|fmt| !is_busy(fmt));
        let usable: Vec<usize> = (0..n).filter(|&i| enabled[i]).collect();
        let (first_usable, last_usable) =
            (usable.first().copied().unwrap_or(0), usable.last().copied().unwrap_or(0));
        let highlighted = move |i: usize| if enabled.get(i) == Some(&true) { i } else { first_usable };
        let hl = highlighted(self.export_hl);
        let step = move |i, delta| Self::menu_step(&usable, i, delta);
        let open_menu = |this: &mut Self, opening: bool, hl: usize| {
            this.export_open = opening;
            this.menu_trigger.set(None);
            this.menu_typeahead.reset_scroll_anchor();
            if opening {
                this.menu_open = None;
                this.menu_typeahead.clear();
            }
            this.export_hl = hl;
        };
        let close_export = |this: &mut Self| {
            this.export_open = false;
            this.menu_trigger.set(None);
        };
        let mid = m.id.clone();
        let trigger = self
            .kit(window, cx)
            .sec(
                "model-export",
                if any_busy { "Exporting…" } else { "Export" },
                "icons/download.svg",
                move |this, _, _| open_menu(this, !this.export_open, first_usable),
            )
            .capture_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, _, cx| {
                if this.export_open && matches!(ev.keystroke.key.as_str(), "enter" | "space") {
                    let visible = this.menu_trigger_visible();
                    if !enabled.contains(&true) || !visible {
                        this.close_menus();
                    } else {
                        let pick = highlighted(this.export_hl);
                        if let Some(&fmt) = fmts.get(pick)
                            && !this.exporting.contains(&(mid.clone(), fmt))
                        {
                            this.export_model(mid.clone(), fmt, cx);
                        }
                    }
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .when(open, |d| d.child(self.menu_anchor()))
            .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, _, cx| {
                let open = this.export_open;
                match ev.keystroke.key.as_str() {
                    "down" | "up" if !open => open_menu(this, true, first_usable),
                    "down" => this.export_hl = step(this.export_hl.min(n - 1), 1),
                    "up" => this.export_hl = step(this.export_hl.min(n - 1), -1),
                    "home" if open => this.export_hl = first_usable,
                    "end" if open => this.export_hl = last_usable,
                    "escape" if open => close_export(this),
                    "tab" if open => {
                        close_export(this);
                        cx.notify();
                        return;
                    }
                    _ => return,
                }
                cx.stop_propagation();
                cx.notify();
            }));
        let export_w = (f32::from(window.viewport_size().width) - 16.).clamp(0., 300.);
        let export_want = options.len() as f32 * 52. + 10.;
        let (export_up, _) = self.menu_placement(window, open, export_want);
        let menu = (open && self.menu_trigger_visible()).then(|| {
            let mid = m.id.clone();
            folo_ui::deferred(
                col(1.)
                    .absolute()
                    .when(!export_up, |d| d.top(px(34.)))
                    .when(export_up, |d| d.bottom(px(34.)))
                    .right_0()
                    .w(px(export_w))
                    .occlude()
                    .on_mouse_down_out(cx.listener(move |this, ev: &folo_ui::MouseDownEvent, _, cx| {
                        if this.export_open
                            && !this.menu_trigger.get().is_some_and(|b| b.contains(&ev.position))
                        {
                            close_export(this);
                            cx.notify();
                        }
                    }))
                    .pad(4.)
                    .surface_box(t.bg_overlay, t.line_default, radius::LG)
                    .shadow(t.shadow_lg())
                    .children(options.into_iter().enumerate().map(|(i, (fmt, label, detail))| {
                        let (id, busy) = (mid.clone(), is_busy(fmt));
                        col(2.)
                            .id(format!("export-{fmt}"))
                            .pad_xy(10., 8.)
                            .rad(radius::MD)
                            .when(busy, |d| d.cursor_not_allowed().opacity(0.65))
                            .when(!busy, |d| {
                                d.cursor_pointer()
                                    .when(i == hl, |d| d.bg(t.bg_hover))
                                    .hover(|s| s.bg(t.bg_hover))
                                    .active(|s| s.bg(t.bg_active))
                                    .on_mouse_move(cx.listener(
                                        move |this, _: &folo_ui::MouseMoveEvent, _, cx| {
                                            if this.export_hl != i {
                                                this.export_hl = i;
                                                cx.notify();
                                            }
                                        },
                                    ))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.export_model(id.clone(), fmt, cx)
                                    }))
                            })
                            .pair(
                                text(ty::BASE, if busy { t.text_tertiary } else { t.text_primary })
                                    .med()
                                    .child(if busy {
                                        SharedString::from(format!("{label} · Exporting…"))
                                    } else {
                                        label.into()
                                    }),
                                sm_tnum(t.text_tertiary, detail),
                            )
                            .any()
                    })),
            )
            .with_priority(2)
        });
        div().relative().child(trigger).children(menu).any()
    }
}

crate::impl_fns! {
    /// The dataset and split the headline (the model's stored metrics) was measured on: the evaluation's
    /// as it reports them, else the run's dataset. None for a model no run made (an imported or published
    /// file): its stored numbers do not say what they were measured on, and this server's evaluation
    /// (picked by class match, maybe on another dataset) is not theirs (Studio's KpiSummary `fromFile`).
    pub(super) fn headline_source(m: &Model, ev: Option<&ModelEval>, run_ds: Option<(String, &'static str)>) -> Option<(String, &'static str)> => { m.run_id.as_ref()?; ev.and_then(eval_dataset_split).or(run_ds) };
    /// The stored metrics shown among this server's evaluation (the "All classes" row and legend): a
    /// run's own only. A file's stored numbers may be on another dataset than the curves beside them.
    pub(super) fn run_metrics(m: &Model) -> Option<&ModelMetrics> => m.run_id.as_ref().and(m.metrics.as_ref());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, Split, mock::MockBackend};
    use crate::app::test_helpers::AppHarness;

    #[test]
    fn a_files_stored_metrics_never_take_the_evaluations_dataset() {
        let api = MockBackend::new(4200, true);
        let run_model = api.models().unwrap().into_iter().find(|m| m.run_id.is_some()).unwrap();
        let file = Model { run_id: None, ..run_model.clone() };
        let ev = ModelEval {
            dataset_name: Some("other".into()),
            split: Some(Split::Val),
            ..api.model_eval(&run_model.id).unwrap()
        };
        let run_ds = || Some(("shapes".to_string(), "val"));
        assert_eq!(headline_source(&run_model, Some(&ev), run_ds()), Some(("other".into(), "val")));
        assert_eq!(headline_source(&run_model, None, run_ds()), Some(("shapes".into(), "val")));
        assert!(run_metrics(&run_model).is_some());
        assert_eq!(headline_source(&file, Some(&ev), None), None);
        assert!(file.metrics.is_some() && run_metrics(&file).is_none());
    }

    #[test]
    fn model_page_sorts_per_class_links_run_and_dataset_and_guards_export() {
        let mut h = AppHarness::open();
        let (mid, rid, dsid) = h.drive_settle(|this, w, cx| {
            let m = this.model_list().iter().find(|m| m.run_id.is_some()).unwrap().clone();
            let rid = m.run_id.clone().unwrap();
            let dsid = this.store.run(&rid).unwrap().config.dataset_id.clone();
            this.navigate(Route::Model(m.id.clone()), w, cx);
            (m.id, rid, dsid)
        });
        h.activate("pc-sort-map50");
        assert_eq!(h.read(|t| t.class_table_sort), Some(("map50", true)));
        h.press("enter");
        assert_eq!(h.read(|t| t.class_table_sort), Some(("map50", false)));

        let before = h.act(|this, cx| {
            let before = this.toasts.len();
            this.hold_loading = true;
            this.export_model(mid.clone(), "onnx", cx);
            assert!(this.exporting.is_empty(), "hold_loading drops export without stranding flag");
            this.hold_loading = false;
            this.exporting.insert((mid.clone(), "onnx"));
            this.export_model(mid.clone(), "onnx", cx);
            before
        });
        h.notify_frame(|this, _| {
            assert_eq!(this.toasts.len(), before, "in-flight export blocked duplicate async request");
            assert!(this.exporting.contains(&(mid.clone(), "onnx")), "sentinel still present");
            this.exporting.remove(&(mid.clone(), "onnx"));
            this.exporting.insert((mid.clone(), "folo-f16"));
        });
        h.activate("model-export");
        h.act(|this, cx| {
            assert!(this.export_open && this.export_hl == 1, "menu skips busy folo-f16 and highlights onnx");
            this.export_open = false;
            this.exporting.clear();
            this.export_model(mid.clone(), "onnx", cx);
        });
        h.read(|this| {
            assert!(this.exporting.is_empty() && this.toasts.len() == before + 1);
        });

        h.activate("model-details-run-link");
        h.read(|this| assert!(this.route == Route::Run(rid.clone()) && this.class_table_sort.is_none()));
        h.nav(Route::Model(mid));
        h.activate("model-details-train-ds-link");
        assert_eq!(h.read(|t| t.route.clone()), Route::Dataset(dsid));
    }
}
