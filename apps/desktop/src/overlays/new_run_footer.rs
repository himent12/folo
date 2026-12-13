//! The New run dialog's Compute rows (cloud connections, GPU offers, Stop after), time/memory
//! estimation, cost summary, Cancel/Start footer, and outer frame.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::api::RunStatus;
use crate::app::{FoloApp, Route, act};
use crate::controls::Btn;
use crate::store::Load;
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;

use super::{danger_wrap, field_label, help_wrap, hstack, muted_box, two_col, vstack};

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
        let v1 = crate::arch::ModelArch::v1(arch.scale);
        (
            GFLOPS_V1[idx] * (arch.gflops_640() / v1.gflops_640()) as f32,
            ACT_MB_V1[idx] * (arch.act_mib_640() / v1.act_mib_640()) as f32,
        )
    } else {
        (GFLOPS_V1[idx], ACT_MB_V1[idx])
    };
    let scale = (imgsz as f32 / 640.).powi(2);
    let ips = 12_900. / (gf * scale);
    (epochs as f64 * images as f64 / ips as f64 * 1.08, 0.8 + batch as f32 * scale * act_mb / 1024.)
}

fn no_estimator(code: &str, local_amp: bool) -> bool {
    code == "not_supported" && !local_amp
}

impl FoloApp {
    pub(super) fn nr_compute_rows(
        &mut self,
        cloud: Option<&crate::api::CloudConnection>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        use crate::cloud::ComputeField;
        let t = theme(cx);
        let Some(f) = self.new_run.as_ref() else { return div().into_any_element() };
        let width = self.colab_swarm_size();
        let (offer_id, hours, hours_input, hours_bad, compute_error) =
            (f.offer.clone(), f.max_hours, f.hours_input.clone(), f.hours_invalid, f.compute_error.clone());
        let error_on =
            |c: ComputeField| compute_error.as_ref().filter(|(k, _)| *k == c).map(|(_, m)| m.clone());
        let connections = self.cloud.connections.ready().cloned().unwrap_or_default();
        let here = self
            .store
            .system
            .ready()
            .and_then(|s| s.gpus.first())
            .map_or_else(|| "this PC".to_string(), |g| crate::ui::short_gpu(&g.name));
        let (mut options, mut disabled) =
            (vec![(SharedString::from("This machine"), Some(SharedString::from(here)))], vec![None]);
        for c in &connections {
            let failed = c.status == crate::api::CloudConnectionStatus::Error;
            options.push((
                c.name.clone().into(),
                Some(if failed {
                    "check failed".into()
                } else {
                    c.account.clone().unwrap_or_default().into()
                }),
            ));
            disabled.push(
                failed.then(|| c.error.clone().unwrap_or_else(|| "Its last check failed".into()).into()),
            );
        }
        let selected = cloud.and_then(|c| connections.iter().position(|x| x.id == c.id)).map_or(0, |i| i + 1);
        let ids: Vec<String> = connections.iter().map(|c| c.id.clone()).collect();
        let run_on = self.select_with(
            "nr-run-on",
            cloud.map_or("This machine".into(), |c| c.name.clone().into()),
            options,
            selected,
            &disabled,
            window,
            cx,
            Rc::new(move |this, i, _, cx| {
                if let Some(f) = this.new_run.as_mut() {
                    f.run_on = i.checked_sub(1).and_then(|i| ids.get(i).cloned());
                    f.swarm_size = 1;
                    (f.offer, f.want_offer, f.compute_error) = (None, None, None);
                }
                this.sync_compute(cx);
            }),
        );
        let provisions = cloud.is_some_and(|c| self.cloud_provisions(c));
        let run_on_help: SharedString = match cloud {
            None => "Trains here on the device selected below".into(),
            Some(c) if c.provider == "colab" => "Each runtime uses Colab compute units".into(),
            Some(c) if provisions => {
                format!("A GPU rented from {} for this run, by the hour", self.provider_name(&c.provider))
                    .into()
            }
            Some(_) => "That server trains it, in its own queue".into(),
        };
        let left = vstack(8.).child(field_label(&t, "Run on")).child(run_on).child(
            match error_on(ComputeField::RunOn) {
                Some(e) => danger_wrap(&t, e),
                None => help_wrap(&t, run_on_help),
            },
        );
        let Some(conn) = cloud else {
            let right = self.cloud.connections.ready().is_some_and(|l| l.is_empty()).then(|| {
                let link = div()
                    .id("nr-cloud-settings")
                    .mt(px(24.))
                    .px(px(4.))
                    .mx(px(-4.))
                    .rounded(px(radius::SM))
                    .cursor_pointer()
                    .hover(|s| s.bg(t.bg_hover))
                    .child(
                        hstack(4.)
                            .child(
                                text(ty::SM, t.text_secondary)
                                    .whitespace_normal()
                                    .child("Connect a cloud in Settings to train on a rented GPU."),
                            )
                            .child(icon("icons/chevron-right.svg", 12., t.text_secondary)),
                    );
                self.bind(
                    link,
                    "nr-cloud-settings",
                    radius::SM,
                    window,
                    cx,
                    act(|this, w, cx| {
                        this.close_new_run(w, cx);
                        this.navigate(Route::Settings, w, cx);
                    }),
                )
            });
            return two_col(left, div().children(right)).into_any_element();
        };
        let offers = self.cloud.offers.get(&conn.id).cloned().unwrap_or(Load::Loading);
        let offer =
            offers.ready().and_then(|l| l.offers.iter().find(|o| Some(&o.id) == offer_id.as_ref()).cloned());
        let gpu: AnyElement = match &offers {
            Load::Ready(list) => {
                let shown = crate::cloud::menu_order(&list.offers);
                let opts = shown
                    .iter()
                    .map(|o| {
                        let price = if conn.provider == "colab" {
                            "Colab compute units".into()
                        } else {
                            fmt_price(o.price_per_hour)
                        };
                        let detail = match o.availability {
                            crate::api::CloudAvailability::None => format!("none available now · {price}"),
                            crate::api::CloudAvailability::Low => format!("low stock · {price}"),
                            _ => price,
                        };
                        (SharedString::from(offer_line(o)), Some(SharedString::from(detail)))
                    })
                    .collect();
                let off: Vec<Option<SharedString>> = shown
                    .iter()
                    .map(|o| {
                        (o.availability == crate::api::CloudAvailability::None)
                            .then(|| "None available now: launching would be refused".into())
                    })
                    .collect();
                let picked = offer
                    .as_ref()
                    .and_then(|o| shown.iter().position(|x| x.id == o.id))
                    .unwrap_or(shown.len());
                let ids: Vec<String> = shown.iter().map(|o| o.id.clone()).collect();
                self.select_with(
                    "nr-gpu",
                    offer.as_ref().map_or("Choose a GPU".into(), |o| crate::ui::offer_summary(o).into()),
                    opts,
                    picked,
                    &off,
                    window,
                    cx,
                    Rc::new(move |this, i, _, _| {
                        if let Some(f) = this.new_run.as_mut() {
                            f.offer = ids.get(i).cloned();
                            f.compute_error.take_if(|(c, _)| *c == ComputeField::Gpu);
                        }
                    }),
                )
            }
            Load::Failed(e) => {
                let id = conn.id.clone();
                hstack(8.)
                    .h(px(crate::theme::size::CONTROL_LG))
                    .justify_between()
                    .child(text(ty::SM, t.danger_text).flex_1().min_w_0().ellipsis().child(e.message.clone()))
                    .child(self.button(
                        "nr-offers-retry",
                        "Retry",
                        Btn::Secondary,
                        Some("icons/refresh-cw.svg"),
                        window,
                        cx,
                        act(move |this, _, cx| this.ensure_offers(&id, true, cx)),
                    ))
                    .into_any_element()
            }
            _ => muted_box(
                &t,
                crate::theme::size::CONTROL_LG,
                10.,
                text(ty::BASE, t.text_tertiary).child("Loading offers…"),
            )
            .bg(t.bg_inset)
            .border_color(t.line_default)
            .into_any_element(),
        };
        let gpu_help = match (error_on(ComputeField::Gpu), &offer) {
            (Some(e), _) => danger_wrap(&t, e),
            (None, Some(_)) if conn.provider == "colab" => {
                help_wrap(&t, "Subject to Colab capacity and account limits")
            }
            (None, Some(o)) if o.price_per_hour.is_none() => help_wrap(&t, "Not billed: a machine of yours"),
            (None, Some(o)) if o.availability == crate::api::CloudAvailability::Low => {
                help_wrap(&t, "Low stock: the provider may refuse to start it")
            }
            _ => help_wrap(&t, "Billed by the hour while its instance exists"),
        };
        let right = vstack(8.).child(field_label(&t, "GPU")).child(gpu).child(gpu_help);
        let bad = hours_bad || error_on(ComputeField::StopAfter).is_some();
        let hours_box = self
            .dialog_input_box(
                &t,
                hours_input,
                crate::theme::size::CONTROL_MD,
                8.,
                ty::SM.size,
                bad,
                window,
                cx,
            )
            .w(px(84.))
            .flex_none();
        let price = offer.as_ref().and_then(|o| o.price_per_hour);
        let limit: SharedString = match (provisions, price) {
            _ if width > 1 => format!("One wall-clock limit for all {width} runtimes, including setup.").into(),
            (true, Some(p)) => format!(
                "At this limit, FOLO requests shutdown and release (estimated cost {}). Billing can continue until release is confirmed.",
                fmt_cost(p * hours as f64)
            ).into(),
            (true, None) => "At this limit, FOLO requests shutdown and release. Billing can continue until release is confirmed.".into(),
            (false, _) => "FOLO requests a stop at this time. You manage the remote server.".into(),
        };
        let stop_after = hstack(12.)
            .child(field_label(&t, "Stop after").flex_none())
            .child(
                hstack(6.).flex_none().child(hours_box).child(text(ty::SM, t.text_secondary).child("hours")),
            )
            .child(match error_on(ComputeField::StopAfter) {
                Some(e) => danger_wrap(&t, e).flex_1().min_w_0(),
                None if hours_bad => danger_wrap(&t, "Enter hours from 0.25 to 720").flex_1().min_w_0(),
                None => help_wrap(&t, limit).flex_1().min_w_0(),
            });
        let swarm = self.colab_swarm_available().then(|| {
            let label = |n| if n == 1 { "1 GPU".to_owned() } else { format!("{n} GPUs") };
            let choices = (1..=folo_api::MAX_SWARM_SIZE).map(|n| (label(n).into(), None)).collect();
            let pick = self.select(
                "nr-swarm",
                label(width).into(),
                choices,
                width.saturating_sub(1) as usize,
                window,
                cx,
                Rc::new(|this, i, _, _| {
                    if let Some(f) = this.new_run.as_mut() {
                        f.swarm_size = i as u32 + 1;
                    }
                }),
            );
            let help = if width == 1 {
                "Multiple GPUs train one model and require a positive paid compute-unit balance."
            } else {
                "Each GPU trains a different shard at the batch size above. Each runtime uses paid units."
            };
            hstack(12.)
                .child(field_label(&t, "GPU swarm").flex_none())
                .child(div().w(px(120.)).flex_none().child(pick))
                .child(help_wrap(&t, help).flex_1().min_w_0())
        });
        let recovery = self.preemption_retries().map(|count| {
            let label = |n| match n {
                0 => "Off".to_owned(),
                1 => "1 retry".to_owned(),
                _ => format!("{n} retries"),
            };
            let pick = self.select(
                "nr-preempt",
                label(count).into(),
                (0..=crate::cloud::MAX_RETRIES).map(|n| (label(n).into(), None)).collect(),
                count as usize,
                window,
                cx,
                Rc::new(|this, i, _, _| {
                    if let Some(f) = this.new_run.as_mut() {
                        f.preempt_retries = i as u32;
                        f.compute_error.take_if(|(c, _)| *c == ComputeField::Retries);
                    }
                }),
            );
            let help = match (count, width) {
                (0, _) => "If the provider removes a GPU, the run ends.",
                (_, 1) => "If the GPU is reclaimed, resume from the last synced checkpoint within the time limit.",
                _ => "If a GPU is reclaimed, restart the group from the last synced checkpoint within the time limit.",
            };
            let name = if width > 1 { "Swarm retries" } else { "Spot auto-resume" };
            hstack(12.)
                .child(field_label(&t, name).flex_none())
                .child(div().w(px(120.)).flex_none().child(pick))
                .child(match error_on(ComputeField::Retries) {
                    Some(e) => danger_wrap(&t, e).flex_1().min_w_0(),
                    None => help_wrap(&t, help).flex_1().min_w_0(),
                })
        });
        vstack(if window.viewport_size().height < px(760.) { 8. } else { 12. })
            .child(two_col(left, right))
            .children(swarm)
            .child(stop_after)
            .children(recovery)
            .into_any_element()
    }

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
        let mut vals = presets.to_vec();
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
                        Some(pi) => (*idx_slot, *custom_slot) = (pi, None),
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
        let width = self.colab_swarm_size();
        let colab = cloud.as_ref().is_some_and(|c| c.provider == "colab");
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
        let (images, cpu) = (ds.as_ref().map_or(0, |d| d.splits.train), device == "cpu" && cloud.is_none());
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
                Some((_, Load::Ready(e))) => Est::Server(Box::new(e.clone()), false),
                Some((_, Load::Failed(e))) if no_estimator(&e.code, amp && cloud.is_none()) => Est::Local,
                Some((_, Load::Failed(e))) if e.code == "not_supported" => msg(
                    "Mixed precision isn't available",
                    "Turn it off to train on this device",
                    Some(e.message.clone()),
                ),
                Some((_, Load::Failed(e))) => msg(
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
            _ if width > 1 => (
                format!("{width} paid Colab GPUs").into(),
                "Time depends on setup, averaging and the slowest GPU".into(),
                None,
            ),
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
        let start_blocked = [
            (submitting, "Creating the run…"),
            (ds.is_none(), "Pick a dataset first"),
            (dataset_blocked, "Pick a dataset with training images"),
            (weights_gone, "Pick what to start from"),
            (device_gone.is_some(), "Pick an available device"),
            (epochs_bad || lr_bad || close_bad, "Fix the highlighted fields first"),
            (opt_unknown, "Pick an optimizer first"),
            (arch_probe_pending, "Checking model architecture…"),
        ]
        .into_iter()
        .find_map(|(cond, msg)| cond.then_some(msg))
        .or(folo2_blocked)
        .or(compute_blocked);
        let start = self.action_button(
            "nr-start",
            if submitting {
                going.to_owned()
            } else if width > 1 {
                format!("Start on {width} GPUs")
            } else {
                go.to_owned()
            },
            Btn::Primary,
            Some(go_icon),
            start_blocked,
            window,
            cx,
            act(|this, w, cx| this.submit_new_run(w, cx)),
        );
        let runs_on = cloud.as_ref().map(|c| {
            let provider = self.provider_name(&c.provider);
            cloud_offer.as_ref().map_or(provider.clone(), |o| {
                if width > 1 { format!("{width} × {}", o.gpu) } else { format!("{provider} · {}", o.gpu) }
            })
        });
        let cost_facts = runs_on.clone().map(|on| {
            let price = cloud_offer.as_ref().and_then(|o| o.price_per_hour);
            let (hours, hours_bad) = self.new_run.as_ref().map_or((folo_api::DEFAULT_MAX_HOURS, false), |f| (f.max_hours, f.hours_invalid));
            let est_cost: SharedString = match (&est, price) {
                _ if colab => "Compute units".into(),
                (_, None) => "not billed".into(),
                (Est::Server(e, _), Some(_)) => e.cost.as_ref().map_or("—".into(), |c| fmt_cost_range(c.est_usd_low, c.est_usd_high).into()),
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
                .child(fact(if colab { "Billing" } else { "Est. cost" }, est_cost).child(
                    div().size(px(20.)).flex_none().flex().items_center().justify_center().child(self.help_icon(
                        "nr-help-cost",
                        if colab { "Each runtime uses compute units throughout setup and training." }
                        else { "Training only, from the time estimate: booting the instance and uploading the data come on top." },
                        window,
                        cx,
                    )),
                ))
                .child(fact(if price.is_some() { "Est. at limit" } else { "Stop after" }, limit_text(price, hours, hours_bad).into()))
        });
        let short = window.viewport_size().height < px(760.);
        let footer = vstack(if short { 6. } else { 10. })
            .px(px(20.))
            .py(px(if short { 8. } else { 14. }))
            .flex_none()
            .border_t_1()
            .border_color(t.line_subtle)
            .bg(t.bg_raised)
            .rounded_b(px(radius::XL - 1.))
            .children(cost_facts)
            .child(hstack(12.).justify_between().child(estimate_line.flex_1()).child(
                hstack(8.).flex_none().child(cancel).child(start).child(shortcut(&t, &["Ctrl", "Enter"])),
            ));
        let target = match (&busy_with, &runs_on) {
            (_, Some(on)) => on.clone(),
            (Some(n), None) => format!("Queues after {n}"),
            (None, None) => "This machine".to_owned(),
        };
        let subtitle = format!("{}  ·  {imgsz} px  ·  Batch {batch}  ·  {target}", model_arch.as_str());
        self.dialog_frame(
            &t,
            "new-run",
            720.,
            "New training run",
            Some(subtitle.into()),
            body,
            footer,
            window,
            cx,
            close,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_duration_range_limit_and_amp_helpers() {
        assert!(
            no_estimator("not_supported", false)
                && !no_estimator("not_supported", true)
                && !no_estimator("invalid_config", false)
        );
        assert_eq!(
            (rough_duration(576.), rough_duration(25.), rough_duration(5100.)),
            ("10 min".into(), "25 s".into(), "1 h 25 min".into())
        );
        assert_eq!((rough_duration(45.), rough_duration(59.6)), ("45 s".into(), "1 min".into()));
        for ((p, lo, hi), want) in [
            ((5., 50., 170.), ("1 min", "1–3 min")),
            ((900., 420., 600.), ("10 min", "7–10 min")),
            ((576., 420., 900.), ("10 min", "7–15 min")),
            ((20., 10., 40.), ("20 s", "10–40 s")),
            ((36., 32., 39.), ("36 s", "32–39 s")),
        ] {
            assert_eq!(estimate_text(p, lo, hi), (want.0.into(), want.1.into()));
        }
        assert_eq!(
            limit_text(Some(0.17), 12., false),
            format!("{} at {}", fmt_cost(0.17 * 12.), fmt_hours(12.))
        );
        assert_eq!(
            (limit_text(Some(0.17), 100., true), limit_text(None, 100., true), limit_text(None, 8., false)),
            ("—".into(), "—".into(), fmt_hours(8.))
        );
        assert!(estimate(2, 100., 32, 640, 3200).1 < 8.0 && estimate(3, 100., 64, 1024, 3200).1 > 16.0);
        let (s1, s2) = (estimate(0, 100., 16, 640, 800).0, estimate(0, 200., 16, 640, 800).0);
        assert!((s2 / s1 - 2.0).abs() < 1e-6);
    }
}
