//! The New run dialog's footer: time/memory estimate, cloud cost, Cancel/Start, and frame.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::api::RunStatus;
use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::theme::{Theme, radius, ty};
use crate::ui::*;

use super::{hstack, vstack};

fn rough_duration(secs: f64) -> String {
    if secs.round() < 60. {
        return format!("{:.0} s", secs.max(1.));
    }
    let m = (secs / 60.).round() as u64;
    if m < 60 { format!("{m} min") } else { format!("{} h {} min", m / 60, m % 60) }
}

fn limit_text(price: Option<f64>, hours: f32, hours_bad: bool) -> String {
    match price {
        _ if hours_bad => "—".to_string(),
        Some(p) => format!("{} at {}", fmt_cost(p * hours as f64), fmt_hours(hours)),
        None => fmt_hours(hours),
    }
}

fn rough_range(lo: f64, hi: f64) -> String {
    let (lo, hi) = (lo.min(hi).max(0.), lo.max(hi));
    if hi < 60. {
        format!("{:.0}–{:.0} s", lo.max(1.), hi.max(1.))
    } else if hi < 3600. {
        format!("{}–{} min", (lo / 60.).round().max(1.) as u64, (hi / 60.).round().max(1.) as u64)
    } else {
        format!("{:.1}–{:.1} h", lo / 3600., hi / 3600.)
    }
}

fn estimate_text(point: f64, lo: f64, hi: f64) -> (String, String) {
    let (lo, hi) = (lo.min(hi).max(0.), lo.max(hi));
    let p = point.clamp(lo, hi);
    (if hi >= 60. && p < 60. { "1 min".to_string() } else { rough_duration(p) }, rough_range(lo, hi))
}

#[cfg(test)]
pub fn estimate(arch: usize, epochs: f32, batch: u32, imgsz: u32, images: u32) -> (f64, f32) {
    let ma = crate::arch::ModelArch::ALL_V1[arch.min(crate::arch::ModelArch::ALL_V1.len() - 1)];
    estimate_arch(ma, epochs, batch, imgsz, images)
}

/// Rough training cost of any canonical architecture (`folo-*` or `folo2-*`): (seconds, VRAM GiB).
pub fn estimate_arch(
    arch: crate::arch::ModelArch,
    epochs: f32,
    batch: u32,
    imgsz: u32,
    images: u32,
) -> (f64, f32) {
    const GFLOPS_V1: [f32; 5] = [6.6, 21.5, 48.0, 104.0, 165.0];
    const ACT_MB_V1: [f32; 5] = [45., 80., 140., 210., 300.];
    let idx = crate::app::ARCHS.iter().position(|a| *a == arch.scale).unwrap_or(1);
    let (gf, act_mb) = if arch.is_v2() {
        let v1_ref = crate::arch::ModelArch::v1(arch.scale);
        (
            GFLOPS_V1[idx] * (arch.gflops_640() / v1_ref.gflops_640()) as f32,
            ACT_MB_V1[idx] * (arch.act_mib_640() / v1_ref.act_mib_640()) as f32,
        )
    } else {
        (GFLOPS_V1[idx], ACT_MB_V1[idx])
    };
    let scale = (imgsz as f32 / 640.).powi(2);
    let ips = 12_900. / (gf * scale);
    (epochs as f64 * images as f64 / ips as f64 * 1.08, 0.8 + batch as f32 * scale * act_mb / 1024.)
}

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nr_preset_seg(
        &mut self,
        key: &'static str,
        presets: &'static [u32],
        val: u32,
        custom: Option<u32>,
        window: &mut Window,
        cx: &mut Context<Self>,
        fields: fn(&mut crate::app::NewRunForm) -> (&mut usize, &mut Option<u32>),
    ) -> AnyElement {
        let mut vals: Vec<u32> = presets.to_vec();
        if let Some(cv) = custom
            && !vals.contains(&cv)
        {
            vals.push(cv);
            vals.sort_unstable();
        }
        let sel = vals.iter().position(|&v| v == val).unwrap_or(0);
        let labels: Vec<String> = vals.iter().map(u32::to_string).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        self.segmented_fill(
            key,
            &refs,
            sel,
            window,
            cx,
            Rc::new(move |this, i, _, _| {
                if let Some(f) = this.new_run.as_mut()
                    && let Some(&v) = vals.get(i)
                {
                    let (idx_slot, custom_slot) = fields(f);
                    match presets.iter().position(|&p| p == v) {
                        Some(pi) => {
                            *idx_slot = pi;
                            *custom_slot = None;
                        }
                        None => *custom_slot = Some(v),
                    }
                }
            }),
        )
        .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn frame_new_run(
        &mut self,
        t: Theme,
        body: Div,
        ds: Option<crate::api::Dataset>,
        cloud: Option<crate::api::CloudConnection>,
        cloud_offer: Option<crate::api::CloudOffer>,
        amp_why: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let f = self.new_run.as_ref().unwrap();
        let (model_arch, epochs, batch, imgsz, device, amp, submitting) = (
            f.model_arch(),
            f.epochs,
            f.batch_value(),
            f.imgsz_value(),
            f.device_value().to_string(),
            f.amp,
            f.submitting,
        );
        let (epochs_bad, lr_bad, close_bad, opt_unknown, hours_bad) = (
            f.epochs_invalid,
            f.lr_invalid && f.optimizer != 0,
            f.close_invalid,
            f.optimizer_unknown,
            f.hours_invalid && cloud.is_some(),
        );
        self.ensure_estimate(cx);
        let images = ds.as_ref().map_or(0, |d| d.splits.train);
        let cpu = device == "cpu" && cloud.is_none();
        let (compute_blocked, dataset_blocked, weights_gone, device_gone, arch_probe_pending, folo2_blocked) = (
            self.compute_blocked(),
            self.dataset_blocked().is_some(),
            self.nr_weights_gone().is_some(),
            self.nr_device_gone(cx),
            self.nr_arch_probe_pending(),
            self.nr_folo2_blocked(),
        );
        enum Est {
            Server(Box<crate::api::RunEstimate>, bool),
            Local,
            Msg(SharedString, SharedString, Option<String>),
        }
        let msg = |h: &'static str, b: &'static str, n: Option<String>| Est::Msg(h.into(), b.into(), n);
        let same_kind = |e: &crate::api::RunEstimate| {
            (e.device == "cpu") == cpu && (e.device == "cloud") == cloud.is_some()
        };
        let est = if ds.is_none() {
            msg("No estimate without a dataset", "", None)
        } else if device_gone.is_some() {
            msg("No estimate for this device", "Pick an available device", device_gone.clone())
        } else if arch_probe_pending {
            msg("Estimating…", "", None)
        } else if let Some(why) = folo2_blocked {
            msg("No estimate for this config", "The server couldn't estimate it", Some(why.into()))
        } else if epochs_bad || lr_bad || close_bad || opt_unknown || hours_bad {
            msg("No estimate while a value is invalid", "", None)
        } else if !self.store.features.iter().any(|f| f == "run_estimate") {
            Est::Local
        } else if compute_blocked.is_some() {
            msg("Estimating…", "", None)
        } else {
            match &self.nr_estimate {
                Some((_, crate::store::Load::Ready(e))) => Est::Server(Box::new(e.clone()), false),
                Some((_, crate::store::Load::Failed(e))) if no_estimator(&e.code, amp && cloud.is_none()) => {
                    Est::Local
                }
                Some((_, crate::store::Load::Failed(e))) if e.code == "not_supported" => msg(
                    "Mixed precision isn't available",
                    "Turn it off to train on this device",
                    Some(e.message.clone()),
                ),
                Some((_, crate::store::Load::Failed(e))) => msg(
                    "No estimate for this config",
                    "The server couldn't estimate it",
                    Some(e.message.clone()),
                ),
                _ => match &self.nr_estimate_last {
                    Some(e) if same_kind(e) => Est::Server(Box::new(e.clone()), true),
                    _ => msg("Estimating…", "", None),
                },
            }
        };
        let (local_secs, mut local_vram) = estimate_arch(model_arch, epochs, batch, imgsz, images as u32);
        let f16 = amp && amp_why.is_none();
        if f16 {
            local_vram *= 0.58;
        }
        let gib = (1u64 << 30) as f32;
        let on_cpu = match &est {
            Est::Server(e, _) => e.device == "cpu",
            _ => cpu,
        };
        let vram = match &est {
            Est::Server(e, _) => e.est_peak_vram_bytes.map(|b| b as f32 / gib),
            _ => (!on_cpu).then_some(local_vram),
        };
        let gpu_gb = match (&cloud, &cloud_offer) {
            (Some(_), Some(o)) => o.vram_bytes as f32 / gib,
            (Some(_), None) => 0.0,
            _ => self.nr_selected_gpu(&device).map_or(0.0, |g| g.memory_bytes as f32 / gib),
        };
        let fits = !matches!(est, Est::Server(_, false) | Est::Local)
            || on_cpu
            || gpu_gb <= 0.0
            || vram.is_none_or(|v| v <= gpu_gb * 0.97);
        let (headline, basis, note): (SharedString, SharedString, Option<String>) = match &est {
            Est::Msg(h, b, n) => (h.clone(), b.clone(), n.clone()),
            Est::Local if cpu => {
                ("CPU selected · no time estimate".into(), "Expect many times slower than a GPU".into(), None)
            }
            _ if !fits => {
                let on_gpu = match &cloud_offer {
                    Some(o) if cloud.is_some() => format!("on the {}", o.gpu),
                    _ => "on this GPU".to_string(),
                };
                (
                    format!("≈ {:.0} GiB needed, {gpu_gb:.0} GiB {on_gpu}", vram.unwrap_or(0.)).into(),
                    if cloud.is_some() {
                        "Pick a larger GPU, or lower the batch or image size"
                    } else {
                        "Lower the batch or image size"
                    }
                    .into(),
                    None,
                )
            }
            Est::Server(e, updating) => {
                let (point, range) = estimate_text(e.est_total_s, e.est_total_s_low, e.est_total_s_high);
                let headline = match vram {
                    Some(v) => format!("≈ {point} ({range}) · ≈ {v:.1} GiB GPU memory"),
                    None => format!("≈ {point} ({range}) on the CPU"),
                };
                let conf = match e.confidence {
                    crate::api::Confidence::High => "high",
                    crate::api::Confidence::Medium => "medium",
                    crate::api::Confidence::Low => "low",
                };
                let basis = if *updating {
                    "Updating for the new settings…".into()
                } else {
                    match e.source {
                        crate::api::ThroughputSource::Measured => format!(
                            "Measured on this {} · {conf} confidence",
                            if on_cpu { "CPU" } else { "GPU" }
                        )
                        .into(),
                        crate::api::ThroughputSource::Reference if e.device == "cloud" => {
                            format!("The reference machine's rates · {conf} confidence").into()
                        }
                        crate::api::ThroughputSource::Reference => {
                            format!("Reference rates, not measured here · {conf} confidence").into()
                        }
                    }
                };
                (headline.into(), basis, Some(e.basis.note.clone()))
            }
            Est::Local => (
                format!("≈ {} · ≈ {local_vram:.1} GiB GPU memory", rough_duration(local_secs)).into(),
                if f16 {
                    "Reference estimate in f16, not measured on this GPU"
                } else {
                    "Reference estimate, not measured on this GPU"
                }
                .into(),
                None,
            ),
        };
        let estimate_line = hstack(8.)
            .id("nr-estimate")
            .when_some(note, |d, n| d.tooltip(crate::controls::tip(n, None)))
            .min_w_0()
            .child(icon(
                if fits { "icons/timer.svg" } else { "icons/triangle-alert.svg" },
                14.,
                if fits { t.text_tertiary } else { t.warning_solid },
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .min_w_0()
                    .child(
                        text(ty::SM, if fits { t.text_secondary } else { t.warning_text })
                            .tnum()
                            .whitespace_nowrap()
                            .child(headline),
                    )
                    .when(!basis.is_empty(), |d| {
                        d.child(text(ty::SM, t.text_tertiary).whitespace_nowrap().child(basis))
                    }),
            );
        let close = act(|this, w, cx| this.close_new_run(w, cx));
        let cancel = self.button("nr-cancel", "Cancel", Btn::Secondary, None, window, cx, close.clone());
        let busy_with = self
            .store
            .runs
            .ready()
            .and_then(|rs| rs.iter().find(|r| r.status.is_active() && r.status != RunStatus::Queued))
            .map(|r| r.name.clone())
            .filter(|_| cloud.is_none());
        let (go, going, go_icon) = if busy_with.is_some() {
            ("Queue training", "Queuing…", "icons/clock.svg")
        } else {
            ("Start training", "Starting…", "icons/play.svg")
        };
        let start_blocked = if submitting {
            Some("Creating the run…")
        } else if ds.is_none() {
            Some("Pick a dataset first")
        } else if dataset_blocked {
            Some("Pick a dataset with training images")
        } else if weights_gone {
            Some("Pick what to start from")
        } else if device_gone.is_some() {
            Some("Pick an available device")
        } else if epochs_bad || lr_bad || close_bad {
            Some("Fix the highlighted fields first")
        } else if opt_unknown {
            Some("Pick an optimizer first")
        } else if arch_probe_pending {
            Some("Checking model architecture…")
        } else {
            folo2_blocked.or(compute_blocked)
        };
        let start = self.action_button(
            "nr-start",
            if submitting { going } else { go },
            Btn::Primary,
            Some(go_icon),
            start_blocked,
            window,
            cx,
            act(|this, w, cx| this.submit_new_run(w, cx)),
        );
        let runs_on = cloud.as_ref().map(|c| {
            let provider = self.provider_name(&c.provider);
            cloud_offer.as_ref().map_or(provider.clone(), |o| format!("{provider} · {}", o.gpu))
        });
        let cost_facts = runs_on.clone().map(|on| {
            let price = cloud_offer.as_ref().and_then(|o| o.price_per_hour);
            let (hours, hours_bad) = self
                .new_run
                .as_ref()
                .map_or((folo_api::DEFAULT_MAX_HOURS, false), |f| (f.max_hours, f.hours_invalid));
            let est_cost: SharedString = match (&est, price) {
                (_, None) => "not billed".into(),
                (Est::Server(e, _), Some(_)) => {
                    e.cost.as_ref().map_or("—".into(), |c| fmt_cost_range(c.est_usd_low, c.est_usd_high).into())
                }
                _ => "…".into(),
            };
            let fact = |name: &'static str, value: SharedString| {
                hstack(6.)
                    .flex_none()
                    .child(text(ty::SM, t.text_tertiary).whitespace_nowrap().child(name))
                    .child(text(ty::SM, t.text_primary).font_weight(FontWeight::MEDIUM).tnum().whitespace_nowrap().child(value))
            };
            hstack(24.)
                .pb(px(10.))
                .mb(px(2.))
                .border_b_1()
                .border_color(t.line_subtle)
                .child(fact("Runs on", on.into()))
                .child(fact("Est. cost", est_cost).child(
                    div().size(px(20.)).flex_none().flex().items_center().justify_center().child(
                        self.help_icon(
                            "nr-help-cost",
                            "Training only, from the time estimate: booting the instance and uploading the data come on top.",
                            window,
                            cx,
                        ),
                    ),
                ))
                .child(fact("Limit", limit_text(price, hours, hours_bad).into()))
        });
        let footer = vstack(10.)
            .px(px(20.))
            .py(px(14.))
            .border_t_1()
            .border_color(t.line_subtle)
            .bg(t.bg_raised)
            .rounded_b(px(radius::XL - 1.))
            .children(cost_facts)
            .child(hstack(12.).justify_between().child(estimate_line.flex_1()).child(
                hstack(8.).flex_none().child(cancel).child(start).child(shortcut(&t, &["Ctrl", "Enter"])),
            ));
        let subtitle: SharedString = match (&busy_with, &runs_on) {
            (_, Some(on)) => format!("Trains on {on} and streams metrics into the run dashboard.").into(),
            (Some(n), None) => {
                format!("{n} is training; this run queues and starts when it finishes.").into()
            }
            (None, None) => "Trains on this machine and streams metrics into the run dashboard.".into(),
        };
        self.dialog_frame(
            &t,
            "new-run",
            720.,
            "New training run",
            Some(subtitle),
            body,
            footer,
            window,
            cx,
            close,
        )
    }
}

fn no_estimator(code: &str, local_amp: bool) -> bool {
    code == "not_supported" && !local_amp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_amp_refusal_is_said_and_not_taken_for_a_missing_estimator() {
        assert!(no_estimator("not_supported", false));
        assert!(!no_estimator("not_supported", true), "this machine cannot train these settings");
        assert!(!no_estimator("invalid_config", false));
    }

    #[test]
    fn rough_durations() {
        assert_eq!(rough_duration(576.), "10 min");
        assert_eq!(rough_duration(25.), "25 s");
        assert_eq!(rough_duration(5100.), "1 h 25 min");
    }

    #[test]
    fn a_point_estimate_stays_inside_its_range() {
        assert_eq!(estimate_text(5., 50., 170.), ("1 min".into(), "1–3 min".into()));
        assert_eq!(estimate_text(900., 420., 600.), ("10 min".into(), "7–10 min".into()));
        assert_eq!(estimate_text(576., 420., 900.), ("10 min".into(), "7–15 min".into()));
        assert_eq!(estimate_text(20., 10., 40.), ("20 s".into(), "10–40 s".into()));
        assert_eq!(estimate_text(36., 32., 39.), ("36 s".into(), "32–39 s".into()));
        assert_eq!((rough_duration(45.), rough_duration(59.6)), ("45 s".into(), "1 min".into()));
    }

    #[test]
    fn the_limit_is_not_shown_for_a_stop_after_being_corrected() {
        assert_eq!(
            limit_text(Some(0.17), 12., false),
            format!("{} at {}", fmt_cost(0.17 * 12.), fmt_hours(12.))
        );
        assert_eq!(limit_text(Some(0.17), 100., true), "—");
        assert_eq!(limit_text(None, 100., true), "—");
        assert_eq!(limit_text(None, 8., false), fmt_hours(8.));
    }

    #[test]
    fn estimates_flag_oversized_configs() {
        assert!(estimate(2, 100., 32, 640, 3200).1 < 8.0);
        assert!(estimate(3, 100., 64, 1024, 3200).1 > 16.0, "the failed fixture run should not fit");
        let (s1, _) = estimate(0, 100., 16, 640, 800);
        let (s2, _) = estimate(0, 200., 16, 640, 800);
        assert!((s2 / s1 - 2.0).abs() < 1e-6);
    }
}
