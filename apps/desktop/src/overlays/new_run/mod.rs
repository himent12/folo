//! The New run dialog: name and dataset, where it trains (`new_run_compute`), the model, the
//! schedule and the Advanced group (`advanced`). Its footer and frame are `new_run_footer`'s.

mod advanced;

use std::rc::Rc;

use crate::api::SplitsExt;
use folo_ui::Focusable;
use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    Styled, Window, div, px,
};

use crate::app::{ARCHS, BATCHES, FoloApp, IMGSZ, act, device_label, gpu_index};
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;

use super::{error_note, field_label, hstack, muted_box, two_col, vstack};

pub(super) const OPT_LABELS: [&str; 4] = ["Auto", "SGD", "AdamW", "MuSGD"];

pub(super) fn nr_field(
    t: &Theme,
    name: &'static str,
    control: AnyElement,
    help: Option<SharedString>,
) -> Div {
    vstack(8.).w_full().min_w_0().child(field_label(t, name)).child(control).when_some(help, |d, h| {
        d.child(text(ty::SM, t.text_tertiary).w_full().min_w_0().tnum().whitespace_normal().child(h))
    })
}

pub(super) fn nr_typed(
    t: &Theme,
    name: &'static str,
    field_el: AnyElement,
    control: AnyElement,
    bad: Option<&'static str>,
) -> Div {
    vstack(8.)
        .child(field_label(t, name))
        .child(hstack(12.).child(div().flex_1().min_w_0().child(control)).child(field_el))
        .when_some(bad, |d, msg| d.child(text(ty::SM, t.danger_text).child(msg)))
}

impl FoloApp {
    pub(super) fn nr_selected_gpu(&self, device: &str) -> Option<crate::api::GpuInfo> {
        self.store
            .system
            .ready()
            .and_then(|s| match gpu_index(device) {
                Some(i) => s.gpus.get(i),
                None if device == "auto" => s.gpus.first(),
                None => None,
            })
            .cloned()
    }

    pub(super) fn cloud_provisions(&self, c: &crate::api::CloudConnection) -> bool {
        self.cloud.providers.ready().is_some_and(|ps| ps.iter().any(|p| p.id == c.provider && p.provisions))
    }

    pub(super) fn nr_number_box(
        &self,
        t: &Theme,
        input: folo_ui::Entity<crate::input::TextInput>,
        bad: bool,
        window: &Window,
        cx: &Context<Self>,
    ) -> AnyElement {
        self.dialog_input_box(t, input, crate::theme::size::CONTROL_MD, 8., ty::SM.size, bad, window, cx)
            .w(px(84.))
            .font_family(crate::theme::SANS)
            .into_any_element()
    }

    fn start_from_select(&self, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let choices = self.nr_start_choices();
        let selected = self.nr_start_selected(&choices).unwrap_or(choices.len());
        let shown: SharedString = choices
            .get(selected)
            .map_or_else(|| "Pick what to start from".into(), |c| c.label.clone().into());
        let options = choices
            .iter()
            .map(|c| (SharedString::from(c.label.clone()), c.detail.clone().map(SharedString::from)))
            .collect();
        self.select(
            "nr-weights",
            shown,
            options,
            selected,
            window,
            cx,
            Rc::new(move |this, i, _, cx| {
                if let Some(c) = choices.get(i) {
                    this.pick_start(c, cx);
                }
            }),
        )
    }

    pub(super) fn new_run_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.sync_compute(cx);
        let cloud_on = self.cloud_on();
        let cloud = self
            .new_run
            .as_ref()
            .and_then(|f| f.run_on.clone())
            .filter(|_| cloud_on)
            .and_then(|id| self.connection(&id).cloned());
        let cloud_offer = cloud.as_ref().and_then(|c| {
            let id = self.new_run.as_ref()?.offer.clone()?;
            self.cloud.offers.get(&c.id)?.ready()?.offers.iter().find(|o| o.id == id).cloned()
        });
        let compute_rows = cloud_on.then(|| self.nr_compute_rows(cloud.as_ref(), window, cx));
        let datasets = self.store.datasets.ready().cloned().unwrap_or_default();
        let (ds, ds_gone, gone_name) =
            (self.nr_dataset().cloned(), self.nr_dataset_gone(), self.nr_gone_name());
        let f = self.new_run.as_ref().unwrap();
        let ds_i = datasets.iter().position(|d| d.id == f.dataset);
        let (model_arch, arch_family, arch, epochs) = (f.model_arch(), f.arch_family, f.arch, f.epochs);
        let (batch_val, imgsz_val, custom_batch, custom_imgsz) =
            (f.batch_value(), f.imgsz_value(), f.custom_batch, f.custom_imgsz);
        let (device, device_val, custom_device) =
            (f.device, f.device_value().to_string(), f.custom_device.clone());
        let (opt, lr0, opt_unknown, mosaic, close_mosaic, amp) =
            (f.optimizer, f.lr0, f.optimizer_unknown, f.mosaic, f.close_mosaic, f.amp);
        let (name_input, epochs_input, close_input) =
            (f.name.clone(), f.epochs_input.clone(), f.close_input.clone());
        let (epochs_bad, lr_bad, close_bad) = (f.epochs_invalid, f.lr_invalid && opt != 0, f.close_invalid);
        let (error, note) = (f.error.clone(), f.note.clone());
        let adv_summary = {
            let mut changed: Vec<String> = Vec::new();
            if f.e2e {
                changed.push("end-to-end".into());
            }
            if opt_unknown {
                changed.push("unknown optimizer".into());
            } else if opt != 0 {
                changed.push(format!("{} at {}", OPT_LABELS[opt], crate::ui::fmt_lr(lr0 as f64)));
            }
            if amp {
                changed.push("mixed precision".into());
            }
            if mosaic != 1.0 || f.mixup != 0.0 || f.fliplr != 0.5 || f.scale != 0.5 {
                changed.push("custom augmentation".into());
            }
            if changed.is_empty() { "Defaults".to_string() } else { changed.join(" · ") }
        };
        let adv_open = f.advanced || lr_bad || opt_unknown;
        let amp_why = if cloud.is_some() { None } else { self.amp_blocked(&device_val) };
        if amp_why.is_some() && self.focus.borrow().get("nr-amp").is_some_and(|f| f.is_focused(window)) {
            let prev = if opt == 0 {
                self.fh("nr-opt", cx)
            } else {
                self.new_run.as_ref().unwrap().lr_input.read(cx).focus_handle(cx)
            };
            window.focus(&prev);
        }
        let name_box = self
            .dialog_input_box(&t, name_input, 32., 10., ty::BASE.size, false, window, cx)
            .into_any_element();
        let ds_ids: Vec<String> = datasets.iter().map(|d| d.id.clone()).collect();
        let ds_select = self.select(
            "nr-dataset",
            match &ds {
                Some(d) => SharedString::from(d.name.clone()),
                None if ds_gone => "Pick a dataset".into(),
                None => "No datasets".into(),
            },
            datasets
                .iter()
                .map(|d| {
                    (
                        SharedString::from(d.name.clone()),
                        Some(SharedString::from(counted(d.splits.total(), "image", "images"))),
                    )
                })
                .collect(),
            ds_i.unwrap_or(datasets.len()),
            window,
            cx,
            Rc::new(move |this, i, _, cx| {
                if let Some(f) = this.new_run.as_mut()
                    && let Some(id) = ds_ids.get(i)
                {
                    f.dataset = id.clone();
                    this.resuggest_run_name(cx);
                    this.nr_recheck_dataset(cx);
                }
            }),
        );
        let folo2_supported = self.store.system.ready().is_none() || self.store.supports_folo2();
        let (arch_probe_pending, folo2_blocked) = (self.nr_arch_probe_pending(), self.nr_folo2_blocked());
        let fam_off = [
            None,
            (!folo2_supported).then(|| SharedString::from("Connected server does not advertise folo2_arch")),
        ];
        let arch_fam_seg = self.segmented_fill_with(
            "nr-arch-fam",
            &["FOLO v1", "FOLO v2"],
            usize::from(arch_family.is_v2()),
            &fam_off,
            window,
            cx,
            Rc::new(|this, i, _, cx| {
                let fam = if i == 1 { crate::arch::ArchFamily::Folo2 } else { crate::arch::ArchFamily::Folo };
                this.nr_set_arch_family(fam, cx);
            }),
        );
        let arch_seg = vstack(6.)
            .w_full()
            .child(arch_fam_seg)
            .child(div().w_full().font_family(crate::theme::MONO).child(self.segmented_fill(
                "nr-arch",
                &["n", "s", "m", "l", "x"],
                arch,
                window,
                cx,
                Rc::new(|this, i, _, cx| this.nr_set_arch(i, cx)),
            )))
            .when(arch_probe_pending, |d| {
                d.child(text(ty::SM, t.text_tertiary).child("Checking model architecture…"))
            })
            .when_some(folo2_blocked.filter(|_| !arch_probe_pending), |d, why| {
                d.child(text(ty::SM, t.danger_text).child(why))
            })
            .into_any_element();
        let (start_select, start_hint) = (self.start_from_select(window, cx), self.nr_start_hint());
        let (weights_gone, no_train) = (self.nr_weights_gone(), self.dataset_blocked());
        let no_val = self.dataset_val_note().filter(|_| !ds_gone);
        let batch_seg = self.nr_preset_seg("nr-batch", &BATCHES, batch_val, custom_batch, window, cx, |f| {
            (&mut f.batch, &mut f.custom_batch)
        });
        let size_seg = self.nr_preset_seg("nr-imgsz", &IMGSZ, imgsz_val, custom_imgsz, window, cx, |f| {
            (&mut f.imgsz, &mut f.custom_imgsz)
        });
        let device_gone = self.nr_device_gone(cx);
        let no_gpu = self.nr_no_gpu().map(SharedString::from);
        let has_custom_dev = custom_device.is_some();
        let custom_lbl = custom_device.as_deref().map(device_label);
        let mut dev_labels = vec!["Auto", "GPU 0"];
        let mut dev_off = vec![None, no_gpu];
        if let Some(lbl) = custom_lbl.as_deref() {
            dev_labels.push(lbl);
            dev_off.push(device_gone.clone().map(SharedString::from));
        }
        dev_labels.push("CPU");
        dev_off.push(None);
        let device_ctl = self.segmented_fill_with(
            "nr-device",
            &dev_labels,
            if has_custom_dev { 2 } else { device },
            &dev_off,
            window,
            cx,
            Rc::new(move |this, i, _, _| {
                if let Some(f) = this.new_run.as_mut() {
                    if has_custom_dev {
                        if let Some(d) = [Some(0), Some(1), None, Some(2)].get(i).copied().flatten() {
                            f.pick_device(d);
                        }
                    } else {
                        f.pick_device(i);
                    }
                }
            }),
        );
        let device_seg = vstack(6.)
            .child(device_ctl)
            .when_some(device_gone.clone(), |d, why| d.child(text(ty::SM, t.danger_text).child(why)))
            .into_any_element();
        let epochs_slider = self
            .slider("nr-epochs", epochs, 10f32.min(epochs), 300f32.max(epochs), 5., window, cx)
            .into_any_element();
        let close_slider = self
            .slider("nr-close", close_mosaic, 0., 30f32.max(close_mosaic), 1., window, cx)
            .into_any_element();
        let short = window.viewport_size().height < px(700.);
        let selected_gpu_idx = gpu_index(&device_val);
        let gpu_name = self.nr_selected_gpu(&device_val).map(|g| crate::ui::short_gpu(&g.name));
        let section = |title: &'static str| {
            div()
                .mt(px(if short { 0. } else { 6. }))
                .pt(px(if short { 8. } else { 14. }))
                .border_t_1()
                .border_color(t.line_subtle)
                .child(text(ty::MD, t.text_primary).font_weight(FontWeight::SEMIBOLD).child(title))
        };
        let epochs_box = self.nr_number_box(&t, epochs_input, epochs_bad, window, cx);
        let close_box = self.nr_number_box(&t, close_input, close_bad, window, cx);
        let device_help_text: SharedString = match (device_val.as_str(), selected_gpu_idx, &gpu_name) {
            ("auto", _, Some(g)) => format!("{g} when available, else CPU").into(),
            ("auto", _, None) => "GPU when available, else CPU".into(),
            ("cpu", _, _) => "Trains on the CPU (much slower)".into(),
            (_, Some(idx), Some(g)) if device_gone.is_none() => format!("GPU {idx}: {g}").into(),
            (d, _, _) => device_label(d).into(),
        };
        let mut help_field = |name: &'static str,
                              help_key: &'static str,
                              tip: &'static str,
                              long_help: SharedString,
                              control: AnyElement|
         -> AnyElement {
            if short {
                let h = self.help_icon(help_key, tip, window, cx);
                vstack(8.)
                    .w_full()
                    .min_w_0()
                    .child(hstack(4.).h(px(16.)).child(field_label(&t, name)).child(h))
                    .child(control)
                    .into_any_element()
            } else {
                nr_field(&t, name, control, Some(long_help)).into_any_element()
            }
        };
        let size_col = help_field(
            "Image size",
            "nr-help-size",
            "Pixels; images are letterboxed to a square.",
            "Pixels; images are letterboxed to a square".into(),
            size_seg,
        );
        let batch_col = help_field(
            "Batch size",
            "nr-help-batch",
            "Images per training step.",
            "Images per step".into(),
            batch_seg,
        );
        let device_col = match &cloud {
            Some(c) => {
                let fact = muted_box(
                    &t,
                    crate::theme::size::CONTROL_MD,
                    8.,
                    text(ty::SM, t.text_secondary).child(if self.cloud_provisions(c) {
                        "The instance's GPU"
                    } else {
                        "The server's device"
                    }),
                )
                .into_any_element();
                nr_field(&t, "Device", fact, (!short).then(|| "The worker picks it (sent as auto)".into()))
                    .into_any_element()
            }
            None => help_field(
                "Device",
                "nr-help-device",
                "Auto uses the GPU when one is available, else the CPU.",
                device_help_text,
                device_seg,
            ),
        };
        let adv_section = adv_open.then(|| {
            self.nr_advanced_section(
                t,
                short,
                ds.as_ref(),
                model_arch,
                amp_why.clone(),
                cloud.is_some(),
                window,
                cx,
            )
        });
        let dataset_col = {
            let summary = ds.as_ref().map(|d| {
                format!(
                    "{} · train {} · val {}",
                    counted(d.classes.len() as u64, "class", "classes"),
                    int(d.splits.train),
                    int(d.splits.val)
                )
            });
            vstack(8.)
                .child(
                    div()
                        .flex()
                        .items_baseline()
                        .justify_between()
                        .gap(px(8.))
                        .child(field_label(&t, "Dataset"))
                        .children(summary.map(|s| text(ty::SM, t.text_tertiary).tnum().ellipsis().child(s))),
                )
                .child(ds_select)
                .when(ds_gone, |d| {
                    d.child(
                        text(ty::SM, t.danger_text).child(format!("{gone_name} was removed. Pick another.")),
                    )
                })
                .when_some(no_train, |d, why| d.child(text(ty::SM, t.danger_text).child(why)))
                .when_some(no_val, |d, note| {
                    d.child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(6.))
                            .child(div().pt(px(3.)).child(icon("icons/info.svg", 14., t.text_tertiary)))
                            .child(
                                text(ty::SM, t.text_secondary)
                                    .flex_1()
                                    .min_w_0()
                                    .whitespace_normal()
                                    .child(note),
                            ),
                    )
                })
        };
        let body = vstack(if short { 8. } else { 14. })
            .px(px(20.))
            .pb(px(36.))
            .when_some(error, |d, e| d.child(error_note(&t, e.message, e.hint)))
            .child(two_col(nr_field(&t, "Name", name_box, None), dataset_col))
            .when_some(compute_rows, |d, rows| d.child(section("Compute")).child(rows))
            .child(section("Model"))
            .child(two_col(
                nr_field(&t, "Architecture", arch_seg, Some(arch_caption(model_arch, imgsz_val).into())),
                size_col,
            ))
            .child(two_col(batch_col, device_col))
            .child(two_col(
                nr_field(
                    &t,
                    "Start from",
                    vstack(8.)
                        .w_full()
                        .child(start_select)
                        .when_some(weights_gone.clone(), |d, why| {
                            d.child(text(ty::SM, t.danger_text).child(why))
                        })
                        .into_any_element(),
                    weights_gone.is_none().then(|| start_hint.into()),
                ),
                div(),
            ))
            .child(section("Schedule"))
            .child(two_col(
                vstack(8.)
                    .child(nr_typed(
                        &t,
                        "Epochs",
                        epochs_box,
                        epochs_slider,
                        epochs_bad.then_some("Enter a whole number from 1 to 10,000"),
                    ))
                    .child(text(ty::SM, t.text_tertiary).child(match ds.as_ref() {
                        Some(d) => SharedString::from(format!(
                            "One epoch = one pass over {}",
                            counted(d.splits.train, "training image", "training images")
                        )),
                        None => "One epoch = one pass over the training images".into(),
                    })),
                vstack(8.)
                    .child(nr_typed(
                        &t,
                        "Final epochs without mosaic",
                        close_box,
                        close_slider,
                        close_bad.then_some("Enter a whole number up to the epoch count"),
                    ))
                    .when(!epochs_bad && !close_bad, |d| {
                        let (last, asked) = (epochs.round().max(1.) as u32, close_mosaic.round() as u32);
                        let n = crate::api::capped_close_mosaic(asked, last);
                        let capped = if n < asked { " (capped at half the run)" } else { "" };
                        let desc: SharedString = match n {
                            _ if mosaic <= 0. => "Mosaic is off: every epoch trains on whole images".into(),
                            0 if asked == 0 => "Off: mosaic all the way through".into(),
                            0 => "Too short a run: mosaic all the way through".into(),
                            1 => format!("Epoch {last} trains on whole images{capped}").into(),
                            _ => {
                                format!("Epochs {}–{last} train on whole images{capped}", last - n + 1).into()
                            }
                        };
                        d.child(text(ty::SM, t.text_tertiary).child(desc))
                    }),
            ))
            .child({
                let hdr = hstack(8.)
                    .id("nr-adv")
                    .py(px(4.))
                    .border_t_1()
                    .border_color(t.line_subtle)
                    .pt(px(14.))
                    .cursor_pointer()
                    .child(icon(
                        if adv_open { "icons/chevron-down.svg" } else { "icons/chevron-right.svg" },
                        14.,
                        t.text_secondary,
                    ))
                    .child(text(ty::MD, t.text_primary).font_weight(FontWeight::SEMIBOLD).child("Advanced"))
                    .child(text(ty::SM, t.text_tertiary).min_w_0().ellipsis().child(adv_summary));
                self.bind(
                    hdr,
                    "nr-adv",
                    radius::SM,
                    window,
                    cx,
                    act(|this, _, cx| {
                        if let Some(f) = this.new_run.as_mut()
                            && !(f.lr_invalid && f.optimizer != 0)
                            && !f.optimizer_unknown
                        {
                            f.advanced = !f.advanced;
                            cx.notify();
                        }
                    }),
                )
            })
            .children(adv_section)
            .when_some(note, |d, n| {
                d.child(
                    hstack(8.)
                        .p(px(10.))
                        .rounded(px(radius::MD))
                        .bg(t.info_muted)
                        .child(icon("icons/info.svg", 14., t.info_solid))
                        .child(text(ty::SM, t.text_primary).child(n)),
                )
            });
        self.frame_new_run(t, body, ds, cloud, cloud_offer, amp_why, window, cx)
    }
}

fn arch_caption(arch: crate::arch::ModelArch, imgsz: u32) -> String {
    const SIZE_NAMES: [&str; 5] = ["nano", "small", "medium", "large", "extra large"];
    const PARAMS_V1: [&str; 5] = ["2.62 M", "9.46 M", "20.1 M", "25.4 M", "57.0 M"];
    const PARAMS_V2: [&str; 5] = ["1.98 M", "7.18 M", "18.2 M", "25.1 M", "47.2 M"];
    let idx = ARCHS.iter().position(|a| *a == arch.scale).unwrap_or(0);
    let params = if arch.is_v2() { PARAMS_V2[idx] } else { PARAMS_V1[idx] };
    let gflops = arch.gflops_640() * (imgsz as f64 / 640.0).powi(2);
    let gf = if gflops >= 100.0 { format!("{gflops:.0}") } else { format!("{gflops:.1}") };
    format!("{}, {} · {params} params · {gf} GFLOPs at {imgsz} px", arch.as_str(), SIZE_NAMES[idx])
}

#[cfg(test)]
mod tests {
    use super::arch_caption;
    use crate::api::Arch;
    use crate::arch::ModelArch;

    #[test]
    fn arch_caption_scales_gflops_with_image_size() {
        for (arch, imgsz, want) in [
            (ModelArch::v1(Arch::N), 640, "folo-n, nano · 2.62 M params · 6.5 GFLOPs at 640 px"),
            (ModelArch::v1(Arch::N), 64, "folo-n, nano · 2.62 M params · 0.1 GFLOPs at 64 px"),
            (ModelArch::v1(Arch::N), 1024, "folo-n, nano · 2.62 M params · 16.7 GFLOPs at 1024 px"),
            (ModelArch::v1(Arch::M), 640, "folo-m, medium · 20.1 M params · 68.1 GFLOPs at 640 px"),
            (ModelArch::v1(Arch::L), 640, "folo-l, large · 25.4 M params · 87.2 GFLOPs at 640 px"),
            (ModelArch::v1(Arch::X), 640, "folo-x, extra large · 57.0 M params · 195 GFLOPs at 640 px"),
            (ModelArch::v1(Arch::X), 1024, "folo-x, extra large · 57.0 M params · 500 GFLOPs at 1024 px"),
            (ModelArch::v2(Arch::S), 640, "folo2-s, small · 7.18 M params · 18.2 GFLOPs at 640 px"),
            (ModelArch::v2(Arch::N), 640, "folo2-n, nano · 1.98 M params · 5.4 GFLOPs at 640 px"),
        ] {
            assert_eq!(arch_caption(arch, imgsz), want);
        }
    }
}
