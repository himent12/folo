//! Playground side panel: model selector, Run on target, thresholds, validation samples, detections, and latency.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px, relative,
};

use super::page::{offered_conf, pick_val_samples, sample_tile_tip};
use super::{
    PlayDivExt, between, col, err_panel, hover_bg, label_med, muted_wrap, rail_width, row, section_bar,
    surface, wrap_row,
};
use crate::api::{PredictResponse, ScoredBox, SystemInfo};
use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::screens::{image_canvas, loading_rows};
use crate::store::{ImgKind, Load};
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;
use crate::viz::Fit;

/// "gpu:0" as the adapter's name ("RTX 4080 SUPER"), "cpu" as "CPU"; anything else as given.
fn device_name(device: &str, system: Option<&SystemInfo>) -> String {
    if let Some(name) = device.strip_prefix("local:") {
        return format!("{name} in this app");
    }
    if device == "cpu" {
        return "CPU".into();
    }
    device
        .strip_prefix("gpu:")
        .and_then(|n| n.parse::<u32>().ok())
        .and_then(|n| system?.gpus.iter().find(|g| g.ordinal == n))
        .map_or_else(|| device.to_string(), |g| short_gpu(&g.name))
}

/// Latency breakdown strip at the foot of the Playground side rail.
fn play_timing_panel(
    t: &Theme,
    p: &PredictResponse,
    system: Option<&SystemInfo>,
    simulated: bool,
    e2e: bool,
) -> AnyElement {
    let total = p.timing.total_ms.max(0.001);
    let seg = |v: f64, c| {
        let frac = if v.is_finite() { (v / total).clamp(0.0, 1.0) as f32 } else { 0.0 };
        div().h_full().w(relative(frac)).bg(c)
    };
    let (c_pre, c_model, c_nms) = (
        crate::theme::alpha(t.text_tertiary, if t.is_dark() { 0.7 } else { 0.8 }),
        t.text_secondary,
        crate::theme::alpha(t.text_tertiary, 0.3),
    );
    let post_tip = if e2e { "Postprocess · box decoding" } else { "Postprocess · box decoding and NMS" };
    let subtitle = if simulated {
        "one image".to_string()
    } else {
        format!("{} · one image", device_name(&p.device, system))
    };
    col(8.)
        .w_full()
        .pad_xy(16., 12.)
        .rule_t(t)
        .child(
            div()
                .flex()
                .justify_between()
                .items_start()
                .gap(px(8.))
                .child(
                    col(2.)
                        .grow_min0()
                        .child(label_med(t, if simulated { "Simulated latency" } else { "Latency" }))
                        .child(muted_wrap(t, subtitle).tnum())
                        .when_some(p.effective.as_deref(), |d, eff| {
                            d.child(muted_wrap(t, super::format_effective_summary(eff)).tnum())
                        }),
                )
                .child(metric(t, format!("{:.1}", p.timing.total_ms), "ms", ty::LG, ty::SM)),
        )
        .child(
            div()
                .flex()
                .h(px(6.))
                .gap(px(2.))
                .rounded_full()
                .overflow_hidden()
                .child(seg(p.timing.preprocess_ms, c_pre))
                .child(seg(p.timing.inference_ms, c_model))
                .child(seg(p.timing.postprocess_ms, c_nms).border_1().border_color(t.text_tertiary)),
        )
        .child(
            div().flex().flex_wrap().gap_x(px(12.)).gap_y(px(4.)).children(
                [
                    ("Pre", "Preprocess", p.timing.preprocess_ms, c_pre),
                    ("Infer", "Inference", p.timing.inference_ms, c_model),
                    ("Post", post_tip, p.timing.postprocess_ms, c_nms),
                ]
                .into_iter()
                .map(|(n, full, v, c)| {
                    row(5.)
                        .id(SharedString::from(format!("lat-{n}")))
                        .tooltip(crate::controls::tip(full, None))
                        .flex_none()
                        .whitespace_nowrap()
                        .child(
                            swatch(c, 8.).when(n == "Post", |d| d.border_1().border_color(t.text_tertiary)),
                        )
                        .child(text(ty::SM, t.text_tertiary).child(n))
                        .child(text(ty::SM, t.text_secondary).tnum().child(format!("{v:.1} ms")))
                }),
            ),
        )
        .into_any_element()
}

impl FoloApp {
    /// Server / Local GPU / Local CPU, with what each means here.
    fn run_on(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        use crate::local::Target;
        let t = theme(cx);
        if self.simulated_predictions() {
            return muted_wrap(&t, "Demo predictions · Connect to run locally").w_full().into_any_element();
        }
        let gpu_why = match &self.local_gpu {
            Load::Ready(_) => None,
            Load::Failed(_) => Some("No GPU this app can use was found".into()),
            _ => Some("Looking for a GPU…".into()),
        };
        let selected = match self.play_target {
            None => 0,
            Some(Target::Gpu) => 1,
            Some(Target::Cpu) => 2,
        };
        let control = self.segmented_fill_with(
            "play-target",
            &["Server", "Local GPU", "Local CPU"],
            selected,
            &[None, gpu_why, None],
            window,
            cx,
            Rc::new(|this, i, _, cx| {
                this.set_play_target(
                    match i {
                        1 => Some(Target::Gpu),
                        2 => Some(Target::Cpu),
                        _ => None,
                    },
                    cx,
                );
            }),
        );
        let help = self.help_icon(
            "help-run-on",
            "Local runs download the model's weights once (f16, checked for changes before each run) and run them in this app, leaving the server's GPU to training.",
            window,
            cx,
        );
        let note = match (self.play_target, &self.local_gpu) {
            (None, _) => format!("On folo serve at {}", self.store.api.describe()),
            (Some(Target::Gpu), Load::Ready(name)) => format!("In this app, on {}", short_gpu(name)),
            (Some(Target::Gpu), _) => "In this app, on this PC's GPU".into(),
            (Some(Target::Cpu), _) => "In this app, on the CPU".into(),
        };
        col(6.)
            .child(row(4.).child(label_med(&t, "Run on")).child(help))
            .child(control)
            .child(muted_wrap(&t, note).w_full())
            .into_any_element()
    }

    pub(super) fn play_side(
        &mut self,
        comparison: Option<&super::compare::CompareSummary>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let models = self.store.models.ready().cloned().unwrap_or_default();
        let model = self.play_shown_model().cloned();
        let e2e = model.as_ref().is_some_and(|m| self.model_e2e(m));
        let best_conf = model.as_ref().and_then(|m| m.metrics.as_ref()).and_then(offered_conf);
        let simulated = self.play_target.is_none() && self.simulated_predictions();
        let empty_lbl = if self.store.models.error().is_some() { "Models didn't load" } else { "No models" };

        // Keep display options and both ends of the comparison rail one click
        // away, even when per-class settings or a long results list are open.
        let qa_zero_match = self.play_batch_qa_zero_match();
        let stage_excluded = qa_zero_match || self.play_stage_excluded_by_qa();
        // Changing a method should not move the controls out from under the pointer.
        let pin_single = comparison.is_none() && self.play_inference.expanded;
        let tools = ((comparison.is_some() || pin_single) && self.play_image.is_some() && !stage_excluded)
            .then(|| {
                let options = self.play_overlay_chips(&t, false, window, cx);
                let mut jump = |k: &'static str, lbl: &'static str, to_bottom: bool, focus: &'static str| {
                    if to_bottom && pin_single && self.play_pred.ready().is_none() {
                        return self
                            .button_disabled(
                                k,
                                lbl,
                                Btn::Secondary,
                                None,
                                "Results appear after the prediction finishes.",
                                window,
                                cx,
                            )
                            .px(px(6.))
                            .h(px(24.));
                    }
                    self.button(
                        k,
                        lbl,
                        Btn::Secondary,
                        None,
                        window,
                        cx,
                        act(move |a, w, cx| {
                            if to_bottom {
                                a.play_side_scroll.scroll_to_bottom();
                            } else {
                                a.play_side_scroll.set_offset(Default::default());
                            }
                            a.focus_key_and_reveal(focus, w, cx);
                        }),
                    )
                    .px(px(6.))
                    .h(px(24.))
                };
                let setup = jump("play-jump-setup", "Setup", false, "play-model");
                let focus = if pin_single { "play-export-png" } else { "play-compare-tab" };
                let results = jump("play-jump-results", "Results", true, focus);
                options.flex_none().px(px(10.)).child(div().flex_1()).child(setup).child(results)
            });
        let select = self.play_model_select(
            "play-model",
            &models,
            model.as_ref(),
            empty_lbl.into(),
            window,
            cx,
            |this, id, cx| this.pick_play_model(id, cx),
        );
        let conf = self.slider(
            "play-conf",
            self.play_conf,
            crate::app::PLAY_CONF_FLOOR.min(self.play_conf),
            0.95f32.max(self.play_conf),
            0.01,
            window,
            cx,
        );
        let iou = self.slider("play-iou", self.play_iou, 0.3, 0.95, 0.01, window, cx);
        let conf_help = self.help_icon(
            "help-conf",
            "Hide lower scores. With class overrides, changing confidence can rerun inference.",
            window,
            cx,
        );
        let iou_help = self.help_icon(
            "help-iou",
            "Non-max suppression drops a weaker box that overlaps a stronger one by more than this. Changing it reruns the model.",
            window,
            cx,
        );
        // Leave the first detection rows visible below the effective settings on laptop screens.
        let tight = window.viewport_size().height < px(900.);
        let field = |label: &str, value: String, control: AnyElement, help: AnyElement| {
            row(10.)
                .child(row(4.).w_fix(92.).child(label_med(&t, label.to_string())).child(help))
                .child(div().grow_min0().child(control))
                .child(
                    div()
                        .w_fix(32.)
                        .flex()
                        .justify_end()
                        .child(text(ty::SM, t.text_primary).tnum().child(value)),
                )
        };
        let no_models = models.is_empty() && self.store.models.ready().is_some();
        let compare_on = comparison.is_some();
        let model_b_block = compare_on.then(|| self.play_model_b_controls(&t, &models, window, cx));
        let e2e_b = self.play_shown_model_b().is_some_and(|m| self.model_e2e(m));
        let e2e_controls = if compare_on { e2e && e2e_b } else { e2e };
        let per_class_toggle = (!no_models).then(|| self.play_per_class_toggle(&t, window, cx));
        let per_class_drawer = if !no_models { self.play_per_class_drawer(&t, window, cx) } else { None };
        let run_on = self.run_on(window, cx);
        let controls = col(if tight { 4. } else { 8. })
            .pad_xy(16., if tight { 10. } else { 16. })
            .child(
                col(if tight { 4. } else { 8. })
                    .child(
                        row(6.)
                            .when(compare_on, |d| d.child(badge(&t, "A", Tone::Accent)))
                            .child(label_med(&t, if compare_on { "Model A" } else { "Model" })),
                    )
                    .child(if no_models {
                        surface(t.bg_inset, t.line_subtle, radius::MD)
                            .h(px(32.))
                            .px(px(10.))
                            .flex()
                            .items_center()
                            .child(text(ty::SM, t.text_disabled).child("No trained models"))
                            .into_any_element()
                    } else {
                        select
                    })
                    .when_some(model.as_ref(), |d, m| d.child(self.play_model_meta(&t, m)))
                    .when(no_models, |d| {
                        d.child(
                            text(ty::SM, t.text_tertiary)
                                .child("No models yet. Finished runs add their best weights here."),
                        )
                    }),
            )
            .children(model_b_block)
            .when(!no_models, |d| {
                let best_el = best_conf.map(|c| {
                    // A supplies the suggested operating point for both models.
                    let source = if compare_on { "A’s best F1" } else { "best F1" };
                    if (c - self.play_conf).abs() < 0.0005 {
                        text(ty::SM, t.text_tertiary)
                            .child(format!("At {source} ({})", fmt_conf(c)))
                            .into_any_element()
                    } else {
                        self.play_ctx(window, cx).link(
                            &t,
                            "play-best-conf",
                            format!("Use {source} ({})", fmt_conf(c)),
                            -4.,
                            move |this, w, cx| {
                                this.set_play_conf(c, cx);
                                this.focus_key("play-conf", w, cx);
                                cx.notify();
                            },
                        )
                    }
                });
                let nms_row = if e2e_controls {
                    between(10.)
                        .h(px(20.))
                        .child(label_med(&t, "NMS"))
                        .child(text(ty::SM, t.text_tertiary).child("Not used · end-to-end model"))
                } else {
                    field("NMS IoU", format!("{:.2}", self.play_iou), iou.into_any_element(), iou_help)
                };
                let iou_note = (!e2e_controls)
                    .then(|| {
                        if self.play_iou_override {
                            Some(
                                between(6.)
                                    .h(px(20.))
                                    .child(text(ty::XS, t.text_tertiary).child("Manual IoU override"))
                                    .child(self.play_ctx(window, cx).link(
                                        &t,
                                        "play-iou-reset",
                                        "Reset to preset",
                                        -4.,
                                        |this, w, cx| {
                                            this.reset_play_iou_override(cx);
                                            this.focus_key("play-iou", w, cx);
                                        },
                                    ))
                                    .into_any_element(),
                            )
                        } else {
                            self.play_iou_hint().map(|hint| {
                                text(ty::XS, t.text_tertiary).tnum().child(hint).into_any_element()
                            })
                        }
                    })
                    .flatten();
                let preset_controls = self.play_preset_controls(window, cx);
                d.child(run_on)
                    .child(preset_controls)
                    .child(self.play_inference_controls(window, cx))
                    .when(
                        self.prediction_truncated(false)
                            || (self.play_compare_on() && self.prediction_truncated(true)),
                        |d| {
                            d.child(muted_wrap(
                                &t,
                                "Candidate limit reached. Some detections may be missing.",
                            ))
                        },
                    )
                    .child(field("Confidence", fmt_conf(self.play_conf), conf.into_any_element(), conf_help))
                    .child(between(6.).h(px(22.)).children(per_class_toggle).children(best_el))
                    .children(per_class_drawer)
                    .child(nms_row)
                    .children(iou_note)
            });

        let active = self.play_active(window, cx);
        let mut timing: Option<AnyElement> = None;
        let detections = if stage_excluded {
            self.play_batch_qa_excluded_rail(
                &t,
                if compare_on { "Compare A/B" } else { "Detections" },
                qa_zero_match,
                window,
                cx,
            )
        } else if let Some(summary) = comparison {
            self.play_compare_results(&t, summary, window, cx)
        } else {
            match &self.play_pred {
                Load::Ready(p) => {
                    let eff_class = self.play_effective_class();
                    let above_conf: Vec<&ScoredBox> = self.play_filter_a(&p.boxes, None);
                    let below_conf = p.boxes.len() - above_conf.len();
                    let vis: Vec<&ScoredBox> = match eff_class {
                        Some(cid) => above_conf.iter().copied().filter(|b| b.class == cid).collect(),
                        None => above_conf.clone(),
                    };
                    let mut class_counts: std::collections::BTreeMap<u32, (String, u64)> = Default::default();
                    for b in &above_conf {
                        class_counts
                            .entry(b.class)
                            .and_modify(|(_, c)| *c += 1)
                            .or_insert_with(|| (b.name.clone(), 1));
                    }
                    let distinct_above = class_counts.len();
                    if let Some(cid) = eff_class
                        && !class_counts.contains_key(&cid)
                    {
                        class_counts.insert(
                            cid,
                            (self.play_class_name(cid).unwrap_or_else(|| format!("class {cid}")), 0),
                        );
                    }
                    let class_bar = (distinct_above >= 2 || eff_class.is_some()).then(|| {
                        let mut u = self.play_ctx(window, cx);
                        let mut chips: Vec<AnyElement> = Vec::with_capacity(class_counts.len() + 1);
                        chips.push(u.chip(
                            "play-class-all",
                            "All",
                            eff_class.is_none(),
                            None,
                            Some(above_conf.len() as u64),
                            move |this, w, cx| {
                                this.set_play_single_class(None, cx);
                                if this.play_stage_excluded_by_qa() {
                                    this.focus_key("play-batch-qa-all", w, cx);
                                } else if distinct_above < 2 {
                                    this.focus_key("play-boxes", w, cx);
                                }
                            },
                        ));
                        for (cid, (cname, cnt)) in class_counts {
                            chips.push(u.chip(
                                &format!("play-class-{cid}"),
                                cname,
                                eff_class == Some(cid),
                                Some(cid),
                                Some(cnt),
                                move |this, w, cx| {
                                    let clearing = this.play_effective_class() == Some(cid);
                                    this.set_play_single_class((!clearing).then_some(cid), cx);
                                    if this.play_stage_excluded_by_qa() {
                                        this.focus_key("play-batch-qa-all", w, cx);
                                    } else if clearing && distinct_above < 2 {
                                        this.focus_key("play-boxes", w, cx);
                                    } else if clearing && cnt == 0 {
                                        this.focus_key("play-class-all", w, cx);
                                    }
                                },
                            ));
                        }
                        wrap_row(6.).pad_xy(12., 6.).rule_b(&t).children(chips)
                    });
                    let clear_class = (eff_class.is_some() && vis.is_empty()).then(|| {
                        self.play_ctx(window, cx).sec(
                            "play-class-clear",
                            "Show all classes",
                            "",
                            move |this, w, cx| {
                                this.set_play_single_class(None, cx);
                                let target = if this.play_stage_excluded_by_qa() {
                                    "play-batch-qa-all"
                                } else if distinct_above >= 2 {
                                    "play-class-all"
                                } else {
                                    "play-boxes"
                                };
                                this.focus_key(target, w, cx);
                            },
                        )
                    });
                    let (col_hdr, rows) = self.play_det_rows(&t, false, &vis, active, 68., true, window, cx);
                    let count_str = if self.play_pred_pending {
                        "Updating…".into()
                    } else if eff_class.is_some() && below_conf > 0 {
                        format!("{} of {} · {below_conf} below threshold", vis.len(), above_conf.len())
                    } else if eff_class.is_some() {
                        format!("{} of {}", vis.len(), above_conf.len())
                    } else if below_conf > 0 {
                        format!("{} shown · {below_conf} below threshold", vis.len())
                    } else {
                        vis.len().to_string()
                    };
                    timing = Some(play_timing_panel(&t, p, self.store.system.ready(), simulated, e2e));
                    div()
                        .col()
                        .flex_none()
                        .child(panel_header(&t, "Detections").h(px(32.)).child(text(ty::SM, t.text_tertiary).tnum().child(count_str)))
                        .when(!pin_single, |d| d.child(self.play_overlay_chips(&t, true, window, cx)))
                        .child(self.play_export_bar(&t, window, cx))
                        .children(class_bar)
                        .child(
                            col(1.)
                                .when(self.play_pred_dim && self.play_pred_pending, |d| d.opacity(0.5))
                                .pad_xy(8., 4.)
                                .children(col_hdr)
                                .children(rows)
                                .when(vis.is_empty(), |d| {
                                    let msg = if eff_class.is_some() {
                                        "No detections of this class above the threshold."
                                    } else {
                                        "Nothing above the threshold. Lower the confidence to see weaker detections."
                                    };
                                    d.child(col(8.).pad(10.).items_start().child(muted_wrap(&t, msg)).children(clear_class))
                                }),
                        )
                        .into_any_element()
                }
                Load::Failed(e) => {
                    let oom_gpu =
                        e.code == "gpu_out_of_memory" && self.play_target == Some(crate::local::Target::Gpu);
                    let (msg, hint) = (e.message.clone(), e.hint.clone());
                    let mut u = self.play_ctx(window, cx);
                    let retry = u.retry("play-retry", |a, _, cx| a.rerun_predict(cx));
                    let to_cpu = oom_gpu.then(|| {
                        u.sec("play-to-cpu", "Run on Local CPU", "", |a, _, cx| {
                            a.set_play_target(Some(crate::local::Target::Cpu), cx)
                        })
                    });
                    err_panel(
                        &t,
                        16.,
                        6.,
                        msg,
                        hint,
                        div().pt(px(4.)).flex().gap(px(8.)).child(retry).children(to_cpu).into_any_element(),
                    )
                }
                Load::Loading => div()
                    .flex_none()
                    .child(
                        panel_header(&t, "Detections")
                            .h(px(32.))
                            .child(text(ty::SM, t.text_tertiary).child("Detecting…")),
                    )
                    .child(loading_rows(&t, "det", 4))
                    .into_any_element(),
                Load::Idle => div().into_any_element(),
            }
        };

        let mut thumbs: Vec<AnyElement> = Vec::new();
        if let Some(ds_id) = self.play_sample_dataset() {
            self.ensure_dataset(&ds_id, cx);
            let samples = self
                .store
                .images
                .get(&ds_id)
                .and_then(|l| l.ready())
                .map(|v| pick_val_samples(v, 4))
                .unwrap_or_default();
            for m in &samples {
                let img = self.image(&ds_id, &m.id, ImgKind::Thumb, cx);
                let failed = img.is_none() && self.thumb_unavailable(&ds_id, &m.id);
                let (key, d, i) = (format!("play-sample-{}", m.id), ds_id.clone(), m.id.clone());
                let painted = image_canvas(
                    &t,
                    img,
                    (m.width as f32, m.height as f32),
                    Vec::new(),
                    Fit::Cover,
                    false,
                    false,
                );
                let el = div()
                    .id(SharedString::from(key.clone()))
                    .tooltip(crate::controls::tip(sample_tile_tip(m), None))
                    .flex_1()
                    .h(px(48.))
                    .rounded(px(radius::SM))
                    .cursor_pointer()
                    .border_1()
                    .border_color(folo_ui::transparent_black())
                    .hover(|s| s.border_color(t.line_strong))
                    .active(|s| s.border_color(t.text_tertiary))
                    .child(div().size_full().rounded(px(radius::SM)).overflow_hidden().bg(t.bg_inset).child(
                        if failed { crate::screens::unavailable_over(&t, painted, false) } else { painted },
                    ));
                thumbs.push(
                    self.play_ctx(window, cx)
                        .bind(el, &key, radius::SM, move |a, _, cx| a.play_dataset_image(&d, &i, cx))
                        .into_any_element(),
                );
            }
        }
        let fold = window.viewport_size().height < px(900.);
        let picker_open = !fold || self.play_picker_open;
        let heading = if fold {
            let el = hover_bg(&t, between(0.).id("play-picker-toggle").h(px(24.)).mx(px(-4.)).px(px(4.)))
                .child(label_med(&t, "Try a validation image"))
                .child(icon(
                    if picker_open { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" },
                    14.,
                    t.text_tertiary,
                ));
            self.play_ctx(window, cx)
                .bind(el, "play-picker-toggle", radius::SM, |a, _, cx| {
                    a.play_picker_open = !a.play_picker_open;
                    cx.notify();
                })
                .into_any_element()
        } else {
            label_med(&t, "Try a validation image").into_any_element()
        };
        let batch_link = (thumbs.len() >= 2 && !no_models).then(|| {
            let lbl =
                if self.server_mode == crate::app::ServerMode::Mock { "Demo batch" } else { "Load batch" };
            self.play_ctx(window, cx)
                .link(&t, "play-load-val-batch", lbl, 0., |a, w, cx| a.load_play_demo_batch(w, cx))
        });
        let picker = (!thumbs.is_empty() && !no_models).then(|| {
            col(8.)
                .pad_xy(16., if fold { 10. } else { 12. })
                .rule_t(&t)
                .child(between(8.).child(heading).children(batch_link))
                .when(picker_open, |d| d.child(div().flex().gap(px(6.)).children(thumbs)))
        });
        let standalone_batch_exports = (!compare_on
            && !stage_excluded
            && self.play_batch.is_active()
            && !matches!(self.play_pred, Load::Ready(_)))
        .then(|| section_bar(&t, 8.).child(self.play_batch_export_row(window, cx)));

        panel(&t)
            .relative()
            .w_fix(rail_width(window))
            .overflow_hidden()
            .col()
            .children(tools)
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .col()
                    .child(
                        div()
                            .id("play-side")
                            .flex_1()
                            .min_h_0()
                            .mb(px(1.))
                            .overflow_y_scroll()
                            .track_scroll(&self.play_side_scroll)
                            .on_scroll_wheel(cx.listener(|this, _, window, cx| {
                                if window.default_prevented() && this.close_menus() {
                                    cx.notify();
                                }
                            }))
                            .child(
                                div()
                                    .col()
                                    .child(controls)
                                    .children(picker)
                                    .child(
                                        div()
                                            .col()
                                            .rule_t(&t)
                                            .children(standalone_batch_exports)
                                            .child(detections),
                                    )
                                    .children(timing)
                                    .child(div().h(px(8.))),
                            ),
                    )
                    .children(self.scroll_chrome(
                        self.play_side_scroll.clone(),
                        t.bg_panel,
                        0.,
                        radius::LG - 1.,
                        cx,
                    )),
            )
            .into_any_element()
    }
}
