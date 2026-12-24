//! Playground inference presets (`Fast` / `Balanced` / `Accurate`), effective settings readout,
//! and automatic device/model latency-budget profiler.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AccessibleRole, AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{
    BtnState, PlayDivExt, between, card_box, col, hover_bg, label_med, muted_wrap, row, surface, tnum_xs,
    wrap_row,
};
use crate::api::{
    EffectiveInference, InferencePreset, InferenceProfileReport, InferenceProfileRequest, InferenceTask,
    Label, PredictInput, PresetProfileEntry,
};
use crate::app::{FoloApp, set_input};
use crate::controls::{Btn, tip};
use crate::store::Load;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::{StyledExt, Tone, badge, icon, text};

const QUICK_BUDGETS: [(&str, &str); 3] = [("16.7 ms", "16.7"), ("33.3 ms", "33.3"), ("100 ms", "100")];

/// IoU request identity plus the checkpoint-specific threshold returned by the engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayIou {
    slider: f32,
    iou_override: bool,
    effective: f32,
}

impl PlayIou {
    pub(crate) fn new(slider: f32, iou_override: bool) -> Self {
        Self { slider, iou_override, effective: slider }
    }

    pub(crate) fn resolved(mut self, pred: &crate::api::PredictResponse) -> Self {
        if let Some(e) = &pred.effective {
            self.effective = e.iou;
        }
        self
    }

    pub(crate) fn matches(self, current: Self) -> bool {
        self.iou_override == current.iou_override
            && self.slider == current.slider
            && (!current.iou_override || (self.effective - current.slider).abs() < 1e-4)
    }
}

/// Transient UI and request state for the Playground latency-budget auto-profiler.
pub struct PlayProfileState {
    pub expanded: bool,
    pub report: Load<InferenceProfileReport>,
    pub input_error: Option<String>,
    submitted_budget: Option<String>,
    pub seq: u64,
    pub line: Arc<AtomicU64>,
}

impl Default for PlayProfileState {
    fn default() -> Self {
        Self {
            expanded: false,
            report: Load::Idle,
            input_error: None,
            submitted_budget: None,
            seq: 0,
            line: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl PlayProfileState {
    /// Cancels any in-flight profile run and discards cached measurements.
    pub fn clear(&mut self) {
        self.seq += 1;
        let _ = crate::local::Ticket::take(&self.line);
        self.report = Load::Idle;
        self.input_error = None;
        self.submitted_budget = None;
    }

    /// A queued edit notification can arrive after a submission in the same UI update.
    pub(crate) fn budget_changed(&mut self, text: &str) {
        if self.submitted_budget.as_deref().is_some_and(|submitted| submitted != text) {
            self.clear();
        }
    }

    /// Resets transient profiling state when switching backend sources.
    pub fn reset_for_backend(&mut self) {
        self.clear();
        self.expanded = false;
    }
}

/// Parses an optional positive latency budget in milliseconds from user text input.
pub fn parse_budget_ms(raw: &str) -> Result<Option<f64>, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let v: f64 = trimmed.parse().map_err(|_| "Latency budget must be a positive number in milliseconds.")?;
    if !v.is_finite() || v <= 0.0 {
        return Err("Latency budget must be a positive number in milliseconds.");
    }
    Ok(Some(v))
}

/// Compact human-readable summary of resolved [`EffectiveInference`] settings (matching Studio).
pub fn format_effective_summary(eff: &EffectiveInference) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(6);
    parts.push(eff.preset.as_ref().map_or("Custom", Label::label).to_string());
    if !eff.checkpoint_profile.is_empty() {
        let prof = match eff.checkpoint_profile.as_str() {
            "coco_o2m" => "COCO o2m",
            "custom_o2m" => "Custom o2m",
            "iou_head" => "IoU-head",
            "o2o" => "o2o",
            "non_standard" => "Non-standard",
            other => other,
        };
        parts.push(prof.to_string());
    }
    if eff.head == "o2o" {
        parts.push("NMS-free top-k".into());
    } else {
        if eff.fusion != "none" {
            parts.push(eff.fusion.to_ascii_uppercase());
        }
        if eff.score != "none" {
            parts.push(eff.score.clone());
        }
        if eff.nms_kind != "standard" {
            parts.push(match eff.nms_sigma {
                Some(sigma) => format!("{} σ={sigma:.2}", eff.nms_kind),
                None => eff.nms_kind.clone(),
            });
        }
        if eff.refine_edges {
            parts.push("edge refine".into());
        }
        parts.push(format!("IoU {:.2}", eff.iou));
    }
    parts.join(" · ")
}

fn preset_index(preset: InferencePreset) -> usize {
    match preset {
        InferencePreset::Fast => 0,
        InferencePreset::Balanced | InferencePreset::Unknown => 1,
        InferencePreset::Accurate => 2,
    }
}

fn preset_from_index(i: usize) -> InferencePreset {
    match i {
        0 => InferencePreset::Fast,
        2 => InferencePreset::Accurate,
        _ => InferencePreset::Balanced,
    }
}

fn render_effective_card(t: &Theme, eff: &EffectiveInference) -> AnyElement {
    let summary = format_effective_summary(eff);
    col(0.)
        .child(text(ty::XS, t.text_primary).tnum().whitespace_normal().child(summary))
        .when(!eff.overrides.is_empty(), |d| {
            d.child(
                text(ty::XS, t.text_tertiary)
                    .whitespace_normal()
                    .child(format!("Overrides: {}", eff.overrides.join(", "))),
            )
        })
        .children(
            eff.notes
                .iter()
                .map(|n| text(ty::XS, t.text_tertiary).whitespace_normal().child(format!("• {n}"))),
        )
        .into_any_element()
}

impl FoloApp {
    pub(crate) fn play_iou_setting(&self) -> PlayIou {
        PlayIou::new(self.play_iou, self.play_iou_override)
    }

    /// A shared slider can match one checkpoint's default and still override the other.
    pub(crate) fn play_differing_ious(&self) -> [Option<f32>; 2] {
        let b = self.play_compare.enabled.then(|| self.play_compare.pred_b.ready()).flatten();
        [self.play_pred.ready(), b].map(|pred| {
            pred.and_then(|p| p.effective.as_ref())
                .filter(|e| e.head != "o2o" && e.iou < 1. && (e.iou - self.play_iou).abs() > 1e-4)
                .map(|e| e.iou)
        })
    }

    pub(super) fn play_iou_hint(&self) -> Option<String> {
        let label = match self.play_differing_ious() {
            [Some(a), Some(b)] => format!("IoU A {a:.2} / B {b:.2}"),
            [Some(a), None] if self.play_compare.enabled => format!("Model A uses IoU {a:.2}"),
            [Some(a), None] => format!("Preset uses IoU {a:.2}"),
            [None, Some(b)] => format!("Model B uses IoU {b:.2}"),
            [None, None] => return None,
        };
        Some(format!("{label} · drag slider to override"))
    }

    pub(crate) fn clear_play_iou_override(&mut self) {
        self.play_iou_override = false;
        self.play_iou = 0.7;
        self.play_iou_committed = self.play_iou;
    }

    pub(crate) fn reconcile_play_preset(&mut self) -> bool {
        if !self.play_server_lacks_presets() || self.play_inference.preset == InferencePreset::Fast {
            return false;
        }
        self.play_inference.preset = InferencePreset::Fast;
        self.clear_play_iou_override();
        true
    }

    /// Returns a reason string when `Balanced`/`Accurate` presets cannot run on the active target.
    pub(crate) fn play_presets_unavailable(&self) -> Option<&'static str> {
        if self.play_target.is_some() || !self.store.api.local_inference() {
            None
        } else if self.store.health.ready().is_none() {
            Some(if self.store.health.error().is_some() {
                "Cannot confirm server preset support. Check the connection."
            } else {
                "Checking server preset support…"
            })
        } else if self.store.supports_inference_presets() {
            None
        } else if self.store.system.needs_fetch() || self.store.system.is_loading() {
            Some("Checking server preset support…")
        } else {
            Some(
                "This server does not advertise inference presets. Choose Local CPU or GPU, or upgrade folo serve.",
            )
        }
    }

    /// Returns a reason string when automatic preset profiling cannot run on the active target.
    pub(crate) fn play_profile_unavailable(&self) -> Option<&'static str> {
        if self.play_inference.active().is_some() {
            Some("Auto-profile measures a single pass. Switch Inference to Standard to profile.")
        } else if self.play_target.is_some() || !self.store.api.local_inference() {
            None
        } else if self.store.health.ready().is_none() {
            Some(if self.store.health.error().is_some() {
                "Cannot confirm server profiling support. Check the connection."
            } else {
                "Checking server profiling support…"
            })
        } else if self.store.supports_inference_profile() {
            None
        } else if self.store.system.needs_fetch() || self.store.system.is_loading() {
            Some("Checking server profiling support…")
        } else {
            Some(
                "This server does not support preset profiling. Choose Local CPU or GPU, or upgrade folo serve.",
            )
        }
    }

    /// True when connected to an older live server that finished `/system` without `inference_presets`.
    pub(crate) fn play_server_lacks_presets(&self) -> bool {
        self.play_target.is_none()
            && self.store.api.local_inference()
            && self.store.system.ready().is_some()
            && !self.store.supports_inference_presets()
    }

    /// Selects a Playground inference preset (`Fast`, `Balanced`, or `Accurate`) and reruns inference.
    pub fn set_play_preset(&mut self, preset: InferencePreset, cx: &mut Context<Self>) {
        if self.play_presets_unavailable().is_some() && preset != InferencePreset::Fast {
            return;
        }
        if self.play_inference.preset != preset || self.play_iou_override {
            self.play_inference.preset = preset;
            self.clear_play_iou_override();
            self.refresh_play_inference(cx);
        }
        cx.notify();
    }

    /// Clears a manual NMS IoU override so the active preset's checkpoint-aware IoU applies again.
    pub fn reset_play_iou_override(&mut self, cx: &mut Context<Self>) {
        if self.play_iou_override {
            self.clear_play_iou_override();
            self.refresh_play_inference(cx);
        }
        cx.notify();
    }

    /// Cancels an active device/model profiling run.
    pub fn cancel_play_profile(&mut self, cx: &mut Context<Self>) {
        self.play_profile.seq += 1;
        let _ = crate::local::Ticket::take(&self.play_profile.line);
        if matches!(self.play_profile.report, Load::Loading) {
            self.play_profile.report = Load::Idle;
        }
        cx.notify();
    }

    /// Measures `Fast`, `Balanced`, and `Accurate` on the active device and model against the budget.
    pub fn run_play_profile(&mut self, cx: &mut Context<Self>) {
        let Some(model_id) = self.play_model.clone() else { return };
        if self.play_profile_unavailable().is_some() {
            return;
        }
        let raw_budget = self.play_profile_budget.read(cx).text().to_string();
        let parsed = parse_budget_ms(&raw_budget);
        self.play_profile.clear();
        self.play_profile.submitted_budget = Some(raw_budget);
        let budget_ms = match parsed {
            Ok(v) => v,
            Err(msg) => {
                self.play_profile.input_error = Some(msg.to_string());
                cx.notify();
                return;
            }
        };
        let seq = self.play_profile.seq;
        let target = self.play_target;
        let (dataset_id, image_id) = match (target, self.play_image.as_ref().map(|i| &i.input)) {
            (None, Some(PredictInput::Dataset { dataset_id, image_id })) => {
                (Some(dataset_id.clone()), Some(image_id.clone()))
            }
            _ => (None, None),
        };
        let probe = self.play_image.as_ref().map(|i| i.predict_input(target.is_some()));
        let req = InferenceProfileRequest {
            budget_ms,
            task: Some(InferenceTask::Predict),
            dataset_id,
            image_id,
            ..Default::default()
        };
        let generation = crate::local::generation();
        let ticket = crate::local::Ticket::take(&self.play_profile.line);
        self.play_profile.report = Load::Loading;
        self.fetch(
            cx,
            move |api| match target {
                Some(t) => {
                    crate::local::profile(api, &model_id, probe.as_ref(), &req, t, generation, &ticket)
                }
                None => api.profile_model(&model_id, &req),
            },
            move |this, res, cx| {
                if seq != this.play_profile.seq {
                    return;
                }
                this.note_unreachable(&res);
                this.play_profile.report = res.into();
                cx.notify();
            },
        );
    }

    fn render_profile_row(
        &self,
        t: &Theme,
        entry: &PresetProfileEntry,
        report: &InferenceProfileReport,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let preset = entry.preset;
        let is_rec = preset == report.recommended;
        let over = is_rec && report.meets_budget == Some(false);
        let is_active = self.play_inference.preset == preset;
        let key = format!("play-profile-{}", preset.as_str());
        let status = entry.meets_budget.filter(|_| !over).map(|ok| {
            let color = if ok { t.success_text } else { t.warning_text };
            text(ty::XS, color).med().child(if ok { "OK" } else { "Over" })
        });
        let row_el = hover_bg(
            t,
            surface(
                if is_active { t.accent_muted } else { t.bg_panel },
                if is_active { t.accent_text } else { t.line_subtle },
                radius::SM,
            )
            .id(SharedString::from(key.clone()))
            .pad_xy(8., 5.)
            .flex()
            .items_center()
            .gap(px(6.)),
        )
        .tooltip(tip(
            format!(
                "Pre {:.2} ms · Infer {:.2} ms · Post {:.2} ms (click to select {})",
                entry.preprocess_ms,
                entry.inference_ms,
                entry.postprocess_ms,
                preset.label()
            ),
            None,
        ))
        .child(
            row(4.)
                .grow_min0()
                .child(text(ty::SM, t.text_primary).med().child(preset.label()))
                .when(is_rec && !over, |d| d.child(badge(t, "Rec", Tone::Success)))
                .when(over, |d| d.child(badge(t, "Fastest (over)", Tone::Warning)))
                .when(is_active && !is_rec, |d| d.child(badge(t, "Override", Tone::Warning))),
        )
        .child(tnum_xs(t.text_primary, format!("{:.2} ms", entry.median_ms)))
        .child(tnum_xs(t.text_tertiary, format!("p90 {:.2}", entry.p90_ms)))
        .children(status);
        self.play_ctx(window, cx)
            .bind(row_el, &key, radius::SM, move |app, _, cx| app.set_play_preset(preset, cx))
            .into_any_element()
    }

    pub(super) fn play_preset_controls(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let presets_reason = self.play_presets_unavailable();
        let why_preset = presets_reason.map(SharedString::from);
        let shown_preset =
            if presets_reason.is_some() { InferencePreset::Fast } else { self.play_inference.preset };
        let preset_seg = self.segmented_fill_with(
            "play-preset",
            &["Fast", "Balanced", "Accurate"],
            preset_index(shown_preset),
            &[None, why_preset.clone(), why_preset],
            window,
            cx,
            Rc::new(|app, i, _, cx| app.set_play_preset(preset_from_index(i), cx)),
        );
        let eff = self.play_pred.ready().and_then(|p| p.effective.as_deref()).cloned();
        let eff_tip = eff.as_ref().map(|e| format!("Effective: {}", format_effective_summary(e)));
        let eff_card = eff.as_ref().map(|e| render_effective_card(&t, e));

        let expanded = self.play_profile.expanded;
        let rec_badge = self.play_profile.report.ready().map(|r| {
            badge(
                &t,
                r.recommended.label(),
                if r.meets_budget == Some(false) { Tone::Warning } else { Tone::Accent },
            )
        });
        let toggle_el = hover_bg(&t, row(4.).id("play-profile-toggle").h(px(22.)).px(px(4.)))
            .accessible("Auto-profile latency budget", AccessibleRole::Toggle { on: expanded })
            .when_some(eff_tip, |d, summary| d.tooltip(tip(summary, None)))
            .child(icon(
                if expanded { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" },
                11.,
                t.text_tertiary,
            ))
            .child(text(ty::XS, t.text_secondary).child("Auto-profile"))
            .children(rec_badge);
        let toggle =
            self.play_ctx(window, cx).bind(toggle_el, "play-profile-toggle", radius::SM, |app, _, cx| {
                app.play_profile.expanded = !app.play_profile.expanded;
                cx.notify();
            });

        let profiler_body = expanded.then(|| {
            let prof_unavail = self.play_profile_unavailable();
            let loading = matches!(self.play_profile.report, Load::Loading);
            let cur_budget = self.play_profile_budget.read(cx).text().trim().to_string();
            let budget_input = self.play_profile_budget.clone();
            let action_btn = {
                let mut u = self.play_ctx(window, cx);
                if loading {
                    u.sec("play-profile-cancel", "Cancel", "", |app, _, cx| app.cancel_play_profile(cx))
                } else {
                    let st = match (self.play_model.is_some(), prof_unavail) {
                        (false, _) => BtnState::Off("Select a model to profile."),
                        (true, Some(why)) => BtnState::Off(why),
                        (true, None) => BtnState::Tip(
                            "Warm up and measure Fast, Balanced, and Accurate on this device".into(),
                            None,
                        ),
                    };
                    u.btn("play-profile-run", "Profile device", Btn::Primary, "", st, |app, _, cx| {
                        app.run_play_profile(cx);
                    })
                }
            };
            let chips = {
                let mut u = self.play_ctx(window, cx);
                let mut out: Vec<AnyElement> = Vec::with_capacity(QUICK_BUDGETS.len() + 1);
                for (lbl, val) in QUICK_BUDGETS {
                    let key = format!("play-budget-{val}");
                    let on = cur_budget == val;
                    out.push(u.chip(&key, lbl, on, None, None, move |app, _, cx| {
                        let input = app.play_profile_budget.clone();
                        set_input(&input, val, cx);
                        cx.notify();
                    }));
                }
                out.push(u.chip(
                    "play-budget-none",
                    "No cap",
                    cur_budget.is_empty(),
                    None,
                    None,
                    |app, _, cx| {
                        let input = app.play_profile_budget.clone();
                        set_input(&input, "", cx);
                        cx.notify();
                    },
                ));
                wrap_row(4.).children(out)
            };
            let report_box = match &self.play_profile.report {
                Load::Ready(rep) => {
                    let rep = rep.clone();
                    let meta = format!(
                        "{} · {} · {}×{} ({}) · {}w/{}r",
                        rep.device,
                        rep.precision,
                        rep.probe_size.width,
                        rep.probe_size.height,
                        rep.probe_source,
                        rep.warmup,
                        rep.repeats
                    );
                    let rows: Vec<AnyElement> = rep
                        .presets
                        .iter()
                        .map(|e| self.render_profile_row(&t, e, &rep, window, cx))
                        .collect();
                    let is_overridden = self.play_inference.preset != rep.recommended;
                    let rec = rep.recommended;
                    let apply_btn = {
                        let mut u = self.play_ctx(window, cx);
                        let lbl = if is_overridden {
                            format!("Apply {}", rec.label())
                        } else {
                            format!("Using {}", rec.label())
                        };
                        let st = if is_overridden {
                            BtnState::Plain
                        } else {
                            BtnState::Off("Recommended preset is already active")
                        };
                        u.sec_st("play-profile-apply", lbl, "", st, move |app, _, cx| {
                            app.set_play_preset(rec, cx);
                        })
                    };
                    Some(
                        card_box(t.bg_inset, t.line_subtle, 8., 6.)
                            .child(tnum_xs(t.text_tertiary, meta))
                            .child(col(4.).children(rows))
                            .child(
                                text(
                                    ty::XS,
                                    if rep.meets_budget == Some(false) {
                                        t.warning_text
                                    } else {
                                        t.text_secondary
                                    },
                                )
                                .whitespace_normal()
                                .child(rep.reason)
                                .w_full(),
                            )
                            .child(div().flex().justify_end().child(apply_btn))
                            .into_any_element(),
                    )
                }
                Load::Loading => Some(
                    muted_wrap(&t, "Warming up and measuring Fast, Balanced, and Accurate…")
                        .into_any_element(),
                ),
                Load::Failed(err) => Some(
                    text(ty::XS, t.danger_text)
                        .whitespace_normal()
                        .child(err.message.clone())
                        .into_any_element(),
                ),
                Load::Idle => None,
            };

            col(6.)
                .pt(px(4.))
                .rule_t(&t)
                .child(row(6.).items_center().child(div().grow_min0().child(budget_input)).child(action_btn))
                .child(chips)
                .when_some(prof_unavail, |d, why| {
                    d.child(text(ty::XS, t.warning_text).whitespace_normal().child(why))
                })
                .when_some(self.play_profile.input_error.clone(), |d, msg| {
                    d.child(text(ty::XS, t.danger_text).whitespace_normal().child(msg))
                })
                .children(report_box)
        });

        col(4.)
            .child(between(6.).items_center().child(label_med(&t, "Preset")).child(toggle))
            .child(preset_seg)
            .children(eff_card)
            .when_some(presets_reason, |d, why| {
                d.child(text(ty::XS, t.warning_text).whitespace_normal().child(why))
            })
            .children(profiler_body)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::http::HttpBackend;
    use crate::app::{Route, test_helpers::AppHarness};

    #[test]
    fn budget_parsing_and_effective_summary_formatting() {
        assert_eq!(parse_budget_ms(""), Ok(None));
        assert_eq!(parse_budget_ms("  33.3 "), Ok(Some(33.3)));
        assert!(parse_budget_ms("0").is_err());
        assert!(parse_budget_ms("-2").is_err());
        assert!(parse_budget_ms("abc").is_err());

        let eff = EffectiveInference {
            preset: Some(InferencePreset::Balanced),
            task: InferenceTask::Predict,
            imgsz: 640,
            rect: true,
            conf: 0.25,
            iou: 0.78,
            max_det: 300,
            multi_label: false,
            head: "o2m".into(),
            fusion: "sebf".into(),
            fusion_iou: 0.75,
            score: "dfl-rank".into(),
            nms_kind: "standard".into(),
            nms_sigma: None,
            iou_alpha: 0.5,
            refine_edges: false,
            checkpoint_profile: "coco_o2m".into(),
            overrides: Vec::new(),
            notes: Vec::new(),
        };
        assert_eq!(format_effective_summary(&eff), "Balanced · COCO o2m · SEBF · dfl-rank · IoU 0.78");
        for kind in ["soft_gaussian", "matrix_gaussian", "diou"] {
            let e = EffectiveInference {
                nms_kind: kind.into(),
                nms_sigma: (kind != "diou").then_some(0.5),
                ..eff.clone()
            };
            let label = if kind == "diou" { kind.into() } else { format!("{kind} σ=0.50") };
            assert!(format_effective_summary(&e).contains(&label));
        }
        let o2o = EffectiveInference {
            preset: Some(InferencePreset::Fast),
            head: "o2o".into(),
            checkpoint_profile: "o2o".into(),
            ..eff
        };
        assert_eq!(format_effective_summary(&o2o), "Fast · o2o · NMS-free top-k");
    }

    #[test]
    fn budget_edits_discard_reports_and_do_not_clear_new_validation_errors() {
        let (api, mut h) = AppHarness::open_mock();
        h.stage_play("m_31aa", "ds_3b91", "img_03417");
        let budget = |app: &FoloApp| app.play_profile_budget.clone();
        h.set_input(budget, "100");
        h.act_settle(|app, cx| app.run_play_profile(cx));
        h.check(|app| app.play_profile.report.ready().unwrap().budget_ms == Some(100.));
        h.set_input(budget, "0.01");
        h.check(|app| matches!(app.play_profile.report, Load::Idle));
        h.act_settle(|app, cx| app.run_play_profile(cx));
        h.check(|app| app.play_profile.report.ready().unwrap().meets_budget == Some(false));
        for invalid in ["0", "-1", "bad"] {
            h.act_settle(|app, cx| {
                set_input(&budget(app), invalid, cx);
                app.run_play_profile(cx);
            });
            h.check(|app| {
                matches!(app.play_profile.report, Load::Idle) && app.play_profile.input_error.is_some()
            });
        }
        h.set_input(budget, "100");
        h.check(|app| app.play_profile.input_error.is_none());
        let held = h.hold_step(&api, "profile", |app, _, cx| app.run_play_profile(cx));
        h.step_cx(1, |app, cx| set_input(&budget(app), "0.01", cx));
        h.release_settle(held);
        h.check(|app| matches!(app.play_profile.report, Load::Idle));
    }

    #[test]
    fn late_profiles_are_discarded_on_swap_image_replacement_and_batch_navigation() {
        use std::sync::atomic::Ordering;
        let (api, mut h) = AppHarness::open_mock();
        h.stage_play("m_31aa", "ds_3b91", "img_03417");
        h.act_settle(|app, cx| app.set_play_compare(true, cx));
        for change in ["swap", "image", "batch"] {
            if change == "batch" {
                h.act_settle(|app, cx| app.set_play_compare(false, cx));
                h.load_demo_batch();
                h.act_settle(|app, cx| app.start_play_batch(false, cx));
            }
            let before =
                h.read(|app| (app.play_model.clone(), app.play_image.as_ref().unwrap().name.clone()));
            let held = h.hold_step(&api, "profile", |app, _, cx| app.run_play_profile(cx));
            let ticket = h.step_read(1, |app| {
                assert!(matches!(app.play_profile.report, Load::Loading));
                app.play_profile.line.load(Ordering::SeqCst)
            });
            h.step_cx(1, |app, cx| match change {
                "swap" => app.swap_play_models(cx),
                "image" => app.play_dataset_image("ds_8f2c", "img_00801", cx),
                _ => app.step_play_batch(1, cx),
            });
            h.step_read(1, |app| {
                assert_ne!(before, (app.play_model.clone(), app.play_image.as_ref().unwrap().name.clone()));
                assert!(app.play_profile.line.load(Ordering::SeqCst) > ticket);
                assert!(matches!(app.play_profile.report, Load::Idle));
            });
            h.release_settle(held);
            h.check(|app| matches!(app.play_profile.report, Load::Idle));
        }
    }

    #[test]
    fn committing_a_matching_slider_value_overrides_the_other_checkpoint() {
        let mut h = AppHarness::open();
        h.stage_play("m_7c12", "ds_3b91", "img_03417");
        h.act_settle(|app, cx| {
            app.set_play_preset(InferencePreset::Accurate, cx);
            app.pick_play_model_b("m_31aa".into(), cx);
            app.set_play_compare(true, cx);
        });
        let ious = |app: &FoloApp| {
            [app.play_pred.ready(), app.play_compare.pred_b.ready()]
                .map(|p| p.unwrap().effective.as_ref().unwrap().iou)
        };
        h.check_eq(ious, [0.70, 0.78]);
        h.act_settle(|app, cx| {
            assert_eq!(app.play_iou, 0.70);
            assert_eq!(
                app.play_iou_hint().as_deref(),
                Some("Model B uses IoU 0.78 · drag slider to override")
            );
            app.set_accessible_slider("play-iou", &folo_ui::AccessibleValue::Range(0.70), cx);
        });
        h.check(|app| app.play_iou_override);
        h.check_eq(ious, [0.70, 0.70]);
    }

    #[test]
    fn playground_presets_profiler_and_legacy_fallback() {
        let mut h = AppHarness::open();
        h.drive_settle(|app, w, cx| {
            app.navigate(Route::Playground, w, cx);
            app.pick_play_model("m_31aa".into(), cx);
            let ds = app.play_sample_dataset().expect("sample dataset");
            app.play_dataset_image(&ds, "img_00801", cx);
        });
        h.check(|app| {
            app.play_inference.preset == InferencePreset::Balanced && app.play_pred.ready().is_some()
        });
        h.check(|app| {
            app.play_pred
                .ready()
                .and_then(|p| p.effective.as_ref())
                .is_some_and(|e| e.preset == Some(InferencePreset::Balanced))
        });

        // Accurate resolves to 0.78 for this custom o2m checkpoint while the slider shows 0.70.
        h.act_settle(|app, cx| app.set_play_preset(InferencePreset::Accurate, cx));
        h.act_settle(|app, cx| {
            assert_eq!(app.play_differing_ious(), [Some(0.78), None]);
            let cached = app.play_iou_setting().resolved(app.play_pred.ready().unwrap());
            assert!(cached.matches(app.play_iou_setting()));
            app.on_play_iou_changed(cx);
            assert!(app.play_iou_override);
            assert!(!cached.matches(app.play_iou_setting()));
        });

        h.act_settle(|app, cx| app.set_play_preset(InferencePreset::Balanced, cx));
        // Switching preset to Accurate updates effective settings and clears any manual IoU override.
        h.act_settle(|app, cx| {
            app.play_iou = 0.55;
            app.on_play_iou_changed(cx);
            app.reset_play_iou_override(cx);
            assert_eq!((app.play_iou, app.play_iou_committed, app.play_iou_override), (0.7, 0.7, false));
            app.play_iou = 0.55;
            app.on_play_iou_changed(cx);
            assert!(app.play_iou_override);
            app.set_play_preset(InferencePreset::Accurate, cx);
        });
        h.check(|app| {
            app.play_inference.preset == InferencePreset::Accurate
                && !app.play_iou_override
                && app
                    .play_pred
                    .ready()
                    .and_then(|p| p.effective.as_ref())
                    .is_some_and(|e| e.preset == Some(InferencePreset::Accurate))
        });

        // Open profiler, run against a 50ms budget, apply recommended, and override to Fast.
        h.activate_settle("play-profile-toggle");
        h.act_settle(|app, cx| {
            let input = app.play_profile_budget.clone();
            set_input(&input, "50", cx);
            app.run_play_profile(cx);
        });
        h.check(|app| {
            app.play_profile.report.ready().is_some_and(|r| r.presets.len() == 3 && r.budget_ms == Some(50.0))
        });
        h.act_settle(|app, cx| app.set_play_preset(InferencePreset::Fast, cx));
        h.check(|app| app.play_inference.preset == InferencePreset::Fast);

        // Legacy live server lacking inference_presets/inference_profile falls back cleanly.
        h.upd_cx(|app, cx| {
            let original = app.store.api.clone();
            let mut health = app.store.health.ready().unwrap().clone();
            let system = app.store.system.ready().unwrap().clone();
            app.store.api = Arc::new(HttpBackend::new("http://127.0.0.1:1"));
            app.store.features.clear();
            health.mock = false;
            health.features.clear();
            app.store.health = Load::Ready(health);
            app.store.system = Load::Ready(system);
            app.play_inference.preset = InferencePreset::Accurate;
            app.reconcile_play_capabilities(cx);
            assert!(app.play_presets_unavailable().is_some());
            assert!(app.play_profile_unavailable().is_some());
            assert_eq!(app.play_inference.preset, InferencePreset::Fast);
            // Switching to Local CPU re-enables presets and profiling immediately.
            app.play_target = Some(crate::local::Target::Cpu);
            assert!(app.play_presets_unavailable().is_none());
            assert!(app.play_profile_unavailable().is_none());
            app.play_inference.preset = InferencePreset::Accurate;
            app.set_play_target(None, cx);
            assert_eq!(app.play_inference.preset, InferencePreset::Fast);
            app.store.api = original;
        });
    }
}
