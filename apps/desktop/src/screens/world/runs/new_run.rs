//! Inline New World Training Run form: rectangular W×H presets & inputs, SOTA memory/BPTT/
//! self-forcing/terminal-oversample/RAM-cache/flip-augment/VAE controls, and cloud compute picker.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::api::*;
use crate::app::{FoloApp, Route, act};
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, space};
use crate::ui::*;
use crate::world::{
    WORLD_ARCHS, WORLD_BPTT_OPTIONS, WORLD_EPOCHS_OPTIONS, WORLD_MEMORY_OPTIONS, WORLD_SELF_FORCING_OPTIONS,
    WORLD_SIZE_PRESETS, WORLD_SOLVERS, WORLD_TERMINAL_OVERSAMPLE_OPTIONS,
};

use super::super::world_field;

impl FoloApp {
    pub(super) fn world_new_run_form_panel(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        self.world_sync_compute(cx);
        let cloud_on = self.cloud_on();
        let f = self.world.new_run_form.as_ref()?;
        let datasets = self.world.datasets.ready().map(|l| l.datasets.clone()).unwrap_or_default();
        let latent_models: Vec<WorldModel> = self
            .world
            .models
            .ready()
            .map(|l| l.models.iter().filter(|m| m.latent_space).cloned().collect())
            .unwrap_or_default();
        let (
            name_input,
            ds_idx,
            arch_idx,
            ep_idx,
            width,
            height,
            width_input,
            height_input,
            width_invalid,
            height_invalid,
            solver_idx,
            amp,
        ) = (
            f.name.clone(),
            f.dataset_idx.min(datasets.len().saturating_sub(1)),
            f.arch_idx,
            f.epochs_idx,
            f.width,
            f.height,
            f.width_input.clone(),
            f.height_input.clone(),
            f.width_invalid,
            f.height_invalid,
            f.solver_idx,
            f.amp,
        );
        let (
            memory_idx,
            bptt_idx,
            sf_idx,
            term_idx,
            cache_ram,
            flip_augment,
            vae_input,
            run_on,
            offer_id,
            max_hours,
            hours_input,
            hours_invalid,
            submitting,
            err,
        ) = (
            f.memory_idx,
            f.bptt_idx,
            f.self_forcing_idx,
            f.terminal_oversample_idx,
            f.cache_ram,
            f.flip_augment,
            f.vae_id.clone(),
            f.run_on.clone(),
            f.offer.clone(),
            f.max_hours,
            f.hours_input.clone(),
            f.hours_invalid,
            f.submitting,
            f.error.clone(),
        );
        let is_cloud = cloud_on && run_on.is_some();
        let amp_available = self.world_amp_available() || is_cloud;
        let amp_on = amp && amp_available;
        sync_disabled_focus(self, "world-run-amp", !amp_available, window, cx);

        let cur_ds = datasets.get(ds_idx).map_or_else(|| "Select dataset".into(), |d| d.name.clone());
        let ds_opts: SelOpts = datasets
            .iter()
            .map(|d| {
                (SharedString::from(d.name.clone()), Some(SharedString::from(format!("{} ep", d.episodes))))
            })
            .collect();
        let name_box =
            text_box(t, self, name_input, false, tsize::CONTROL_LG, window, cx).w(px(tsize::SIDEBAR));
        let width_box =
            text_box(t, self, width_input, width_invalid, tsize::CONTROL_MD, window, cx).w(px(72.));
        let height_box =
            text_box(t, self, height_input, height_invalid, tsize::CONTROL_MD, window, cx).w(px(72.));
        let vae_text = vae_input.read(cx).text().trim().to_string();
        let vae_box = text_box(t, self, vae_input, false, tsize::CONTROL_MD, window, cx).w(px(196.));

        let amp_switch: AnyElement = if amp_available {
            self.switch(
                "world-run-amp",
                amp_on,
                window,
                cx,
                act(|this, _, cx| {
                    if let Some(f) = this.world.new_run_form.as_mut() {
                        f.amp = !f.amp;
                        cx.notify();
                    }
                }),
            )
            .into_any_element()
        } else {
            let reason = self
                .amp_blocked("auto")
                .unwrap_or_else(|| "Mixed precision isn't available on this server".into());
            self.switch_disabled("world-run-amp", cx).tooltip(tip0(reason)).into_any_element()
        };
        let amp_control = hstack(space::S_2).h(px(tsize::CONTROL_MD)).child(amp_switch).child(sm(
            if amp_available { t.text_secondary } else { t.text_tertiary },
            if !amp_available {
                "Unavailable"
            } else if amp_on {
                "On"
            } else {
                "Off"
            },
        ));
        let cache_ram_ctl = hstack(space::S_2)
            .h(px(tsize::CONTROL_MD))
            .child(self.switch(
                "world-run-cache-ram",
                cache_ram,
                window,
                cx,
                act(|this, _, cx| {
                    if let Some(f) = this.world.new_run_form.as_mut() {
                        f.cache_ram = !f.cache_ram;
                        cx.notify();
                    }
                }),
            ))
            .child(sm(t.text_secondary, if cache_ram { "On" } else { "Off" }));
        let flip_aug_ctl = hstack(space::S_2)
            .h(px(tsize::CONTROL_MD))
            .child(self.switch(
                "world-run-flip-augment",
                flip_augment,
                window,
                cx,
                act(|this, _, cx| {
                    if let Some(f) = this.world.new_run_form.as_mut() {
                        f.flip_augment = !f.flip_augment;
                        cx.notify();
                    }
                }),
            ))
            .child(sm(t.text_secondary, if flip_augment { "On" } else { "Off" }));

        let size_preset_idx = WORLD_SIZE_PRESETS
            .iter()
            .position(|&(pw, ph)| !width_invalid && !height_invalid && pw == width && ph == height)
            .unwrap_or(WORLD_SIZE_PRESETS.len());

        let vae_picker = if latent_models.is_empty() {
            vae_box.into_any_element()
        } else {
            let mut vae_opts: SelOpts = vec![("Pixel space (none)".into(), None)];
            let mut vae_ids: Vec<String> = vec![String::new()];
            for m in &latent_models {
                vae_opts.push((SharedString::from(m.name.clone()), Some(SharedString::from(m.id.clone()))));
                vae_ids.push(m.id.clone());
            }
            let picked = if vae_text.is_empty() {
                0
            } else {
                vae_ids.iter().position(|id| id == &vae_text).unwrap_or(vae_ids.len())
            };
            let shown: SharedString =
                if vae_text.is_empty() { "Pixel space (none)".into() } else { vae_text.clone().into() };
            let vae_sel = self.select(
                "world-run-vae-sel",
                shown,
                vae_opts,
                picked,
                window,
                cx,
                Rc::new(move |this, i, _, cx| {
                    if let Some(id) = vae_ids.get(i).cloned()
                        && let Some(f) = this.world.new_run_form.as_ref()
                    {
                        let inp = f.vae_id.clone();
                        inp.update(cx, |ti, cx| ti.set_text(id, cx));
                    }
                    cx.notify();
                }),
            );
            hstack(space::S_2).child(div().w(px(180.)).child(vae_sel)).child(vae_box).into_any_element()
        };

        let compute_section = cloud_on.then(|| {
            self.world_compute_section(t, run_on, offer_id, max_hours, hours_input, hours_invalid, window, cx)
        });

        let mut ui = self.kit(window, cx);
        let ds_sel =
            ui.select("world-run-ds-sel", SharedString::from(cur_ds), ds_opts, ds_idx, |this, i, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.dataset_idx = i;
                }
                cx.notify();
            });
        let arch_seg = ui.seg(
            "world-run-arch",
            &["folo-world-n", "folo-world-s", "folo-world-m"],
            arch_idx,
            |this, i, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.arch_idx = i % WORLD_ARCHS.len();
                }
                cx.notify();
            },
        );
        let ep_seg = ui.seg("world-run-epochs", &["10", "25", "50"], ep_idx, |this, i, cx| {
            if let Some(f) = this.world.new_run_form.as_mut() {
                f.epochs_idx = i % WORLD_EPOCHS_OPTIONS.len();
            }
            cx.notify();
        });
        let size_seg = ui.seg(
            "world-run-size-preset",
            &["64×64", "128×72", "128×128", "256×144", "256×256"],
            size_preset_idx,
            |this, i, cx| {
                if let Some(&(pw, ph)) = WORLD_SIZE_PRESETS.get(i) {
                    this.world_apply_size_preset(pw, ph, cx);
                }
            },
        );
        let solver_seg =
            ui.seg("world-run-solver", &["Euler", "Midpoint", "Heun"], solver_idx, |this, i, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.solver_idx = i % WORLD_SOLVERS.len();
                }
                cx.notify();
            });
        let mem_seg =
            ui.seg("world-run-memory", &["Off", "16 ch", "32 ch", "64 ch"], memory_idx, |this, i, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.memory_idx = i % WORLD_MEMORY_OPTIONS.len();
                }
                cx.notify();
            });
        let bptt_seg = ui.seg("world-run-bptt", &["1", "2", "4", "8"], bptt_idx, |this, i, cx| {
            if let Some(f) = this.world.new_run_form.as_mut() {
                f.bptt_idx = i % WORLD_BPTT_OPTIONS.len();
            }
            cx.notify();
        });
        let sf_seg = ui.seg(
            "world-run-self-forcing",
            &["Auto", "0.0", "0.25", "0.50", "0.75"],
            sf_idx,
            |this, i, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.self_forcing_idx = i % WORLD_SELF_FORCING_OPTIONS.len();
                }
                cx.notify();
            },
        );
        let term_seg =
            ui.seg("world-run-terminal", &["Auto", "2×", "4×", "8×"], term_idx, |this, i, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.terminal_oversample_idx = i % WORLD_TERMINAL_OVERSAMPLE_OPTIONS.len();
                }
                cx.notify();
            });
        let cancel = ui.sec("world-run-cancel", "Cancel", None, |this, _, cx| {
            this.world_close_new_run_form(cx);
        });
        let submit = ui.opt(
            "world-run-submit",
            if submitting { "Starting…" } else { "Start Training" },
            Btn::Primary,
            Some("icons/play.svg"),
            submitting.then_some("Submitting world run"),
            |this, _, cx| this.world_submit_new_run_form(cx),
        );

        let size_control = vstack(space::S_1)
            .child(
                hstack(space::S_2)
                    .child(size_seg)
                    .child(width_box)
                    .child(sm(t.text_tertiary, "×"))
                    .child(height_box),
            )
            .when(width_invalid || height_invalid, |d| {
                d.child(sm(t.danger_text, "Width and height must be multiples of 8 (8–512)"))
            });

        Some(
            panel_col(t)
                .child(
                    panel_header(t, "New World Training Run")
                        .child(hstack(space::S_2).child(cancel).child(submit)),
                )
                .when_some(err, |d, e| {
                    d.child(
                        div().pad_xy(space::S_4, space::S_2).rule_b(t).child(sm(t.danger_text, e.message)),
                    )
                })
                .child(
                    hwrap(space::S_4)
                        .pad_xy(space::S_4, space::S_3)
                        .rule_b(t)
                        .child(div().w(px(tsize::SIDEBAR)).child(world_field(t, "Dataset", ds_sel)))
                        .child(world_field(t, "Run Name", name_box))
                        .child(world_field(t, "Architecture", arch_seg))
                        .child(world_field(t, "Epochs", ep_seg))
                        .child(world_field(t, "ODE Solver", solver_seg))
                        .child(world_field(t, "Frame Resolution (W × H)", size_control)),
                )
                .child(
                    hwrap(space::S_4)
                        .pad_xy(space::S_4, space::S_3)
                        .when(compute_section.is_some(), |d| d.rule_b(t))
                        .child(world_field(t, "Recurrent Memory", mem_seg))
                        .child(world_field(t, "BPTT Steps", bptt_seg))
                        .child(world_field(t, "Self-Forcing Prob", sf_seg))
                        .child(world_field(t, "Terminal Oversample", term_seg))
                        .child(world_field(t, "RAM Cache", cache_ram_ctl))
                        .child(world_field(t, "Flip Augment", flip_aug_ctl))
                        .child(world_field(t, "Mixed Precision", amp_control))
                        .child(world_field(t, "Spatial VAE (vae_id)", vae_picker)),
                )
                .children(compute_section)
                .into_any_element(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn world_compute_section(
        &mut self,
        t: &Theme,
        run_on: Option<String>,
        offer_id: Option<String>,
        max_hours: f32,
        hours_input: folo_ui::Entity<crate::input::TextInput>,
        hours_invalid: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let connections = self.cloud.connections.ready().cloned().unwrap_or_default();
        let cloud = run_on.as_deref().and_then(|id| connections.iter().find(|c| c.id == id).cloned());
        let here = self
            .store
            .system
            .ready()
            .and_then(|s| s.gpus.first())
            .map_or_else(|| "this PC".to_string(), |g| short_gpu(&g.name));
        let (mut options, mut disabled) =
            (vec![(SharedString::from("This machine"), Some(SharedString::from(here)))], vec![None]);
        for c in &connections {
            let failed = c.status == CloudConnectionStatus::Error;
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
        let selected =
            cloud.as_ref().and_then(|c| connections.iter().position(|x| x.id == c.id)).map_or(0, |i| i + 1);
        let ids: Vec<String> = connections.iter().map(|c| c.id.clone()).collect();
        let run_on_sel = self.select_with(
            "world-run-on",
            cloud.as_ref().map_or("This machine".into(), |c| c.name.clone().into()),
            options,
            selected,
            &disabled,
            window,
            cx,
            Rc::new(move |this, i, _, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.run_on = i.checked_sub(1).and_then(|idx| ids.get(idx).cloned());
                    f.offer = None;
                }
                this.world_sync_compute(cx);
                cx.notify();
            }),
        );

        let mut row = hwrap(space::S_4)
            .pad_xy(space::S_4, space::S_3)
            .child(div().w(px(tsize::SIDEBAR)).child(world_field(t, "Run on", run_on_sel)));

        let Some(conn) = cloud else {
            if self.cloud.connections.ready().is_some_and(|l| l.is_empty()) {
                let link = div()
                    .id("world-cloud-settings")
                    .px(px(space::S_2))
                    .py(px(space::S_1))
                    .rounded(px(radius::SM))
                    .cursor_pointer()
                    .hover(|s| s.bg(t.bg_hover))
                    .child(
                        hstack(space::S_1)
                            .child(sm(
                                t.text_secondary,
                                "Connect a cloud in Settings to train on a rented GPU.",
                            ))
                            .child(icon("icons/chevron-right.svg", 12., t.text_secondary)),
                    );
                let bound = self.bind(
                    link,
                    "world-cloud-settings",
                    radius::SM,
                    window,
                    cx,
                    act(|this, w, cx| this.navigate(Route::Settings, w, cx)),
                );
                row = row.child(div().pt(px(20.)).child(bound));
            }
            return row.into_any_element();
        };

        let offers = self.cloud.offers.get(&conn.id).cloned().unwrap_or(Load::Loading);
        let offer =
            offers.ready().and_then(|l| l.offers.iter().find(|o| Some(&o.id) == offer_id.as_ref()).cloned());
        let gpu_ctl: AnyElement = match &offers {
            Load::Ready(list) => {
                let shown = crate::cloud::menu_order(&list.offers);
                let opts = shown
                    .iter()
                    .map(|o| {
                        let price = fmt_price(o.price_per_hour);
                        let detail = match o.availability {
                            CloudAvailability::None => format!("none available now · {price}"),
                            CloudAvailability::Low => format!("low stock · {price}"),
                            _ => price,
                        };
                        (SharedString::from(offer_line(o)), Some(SharedString::from(detail)))
                    })
                    .collect();
                let off: Vec<Option<SharedString>> = shown
                    .iter()
                    .map(|o| {
                        (o.availability == CloudAvailability::None)
                            .then(|| "None available now: launching would be refused".into())
                    })
                    .collect();
                let picked = offer
                    .as_ref()
                    .and_then(|o| shown.iter().position(|x| x.id == o.id))
                    .unwrap_or(shown.len());
                let oids: Vec<String> = shown.iter().map(|o| o.id.clone()).collect();
                self.select_with(
                    "world-run-gpu",
                    offer.as_ref().map_or("Choose a GPU".into(), |o| offer_summary(o).into()),
                    opts,
                    picked,
                    &off,
                    window,
                    cx,
                    Rc::new(move |this, i, _, cx| {
                        if let Some(f) = this.world.new_run_form.as_mut() {
                            f.offer = oids.get(i).cloned();
                        }
                        cx.notify();
                    }),
                )
            }
            Load::Failed(e) => {
                let id = conn.id.clone();
                hstack(space::S_2)
                    .child(sm(t.danger_text, e.message.clone()))
                    .child(self.button(
                        "world-offers-retry",
                        "Retry",
                        Btn::Secondary,
                        Some("icons/refresh-cw.svg"),
                        window,
                        cx,
                        act(move |this, _, cx| this.ensure_offers(&id, true, cx)),
                    ))
                    .into_any_element()
            }
            _ => sm(t.text_tertiary, "Loading GPU offers…").into_any_element(),
        };

        let hours_box =
            text_box(t, self, hours_input, hours_invalid, tsize::CONTROL_MD, window, cx).w(px(76.));
        let cap_note = if hours_invalid {
            sm(t.danger_text, "Enter 0.25–720 h")
        } else if let Some(price) = offer.as_ref().and_then(|o| o.price_per_hour) {
            sm_tnum(t.text_tertiary, format!("cap {}", fmt_cost(price * max_hours as f64)))
        } else {
            sm(t.text_tertiary, "hours")
        };

        row.child(div().w(px(tsize::SIDEBAR + 40.)).child(world_field(t, "Cloud GPU", gpu_ctl)))
            .child(world_field(t, "Stop after (h)", hstack(space::S_2).child(hours_box).child(cap_note)))
            .into_any_element()
    }
}
