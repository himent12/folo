//! Inline New World Training Run form: rectangular W×H presets & inputs, SOTA memory/BPTT/
//! self-forcing/terminal-oversample/RAM-cache/flip-augment/VAE controls, and cloud compute picker.

use crate::screens::kit::prelude::*;

use crate::app::{FoloApp, Route};
use crate::screens::kit::*;
use crate::store::Load;
use crate::theme::{Theme, size as tsize, space};
use crate::ui::*;
use crate::world::{
    WORLD_ARCHS, WORLD_BPTT_OPTIONS, WORLD_EPOCHS_OPTIONS, WORLD_MEMORY_OPTIONS, WORLD_SELF_FORCING_OPTIONS,
    WORLD_SIZE_PRESETS, WORLD_SOLVERS, WORLD_TERMINAL_OVERSAMPLE_OPTIONS, WorldNewRunForm,
};

fn numeric_box(
    t: &Theme,
    app: &FoloApp,
    input: folo_ui::Entity<crate::input::TextInput>,
    invalid: bool,
    width: f32,
    window: &Window,
    cx: &Context<FoloApp>,
) -> folo_ui::Div {
    text_box(t, app, input, false, tsize::CONTROL_MD, window, cx)
        .w(px(width))
        .tnum()
        .when(invalid, |d| d.border_color(t.danger_solid))
}

impl ScreenUi<'_, '_, '_, '_> {
    fn run_switch(
        &mut self,
        t: &Theme,
        key: &'static str,
        on: bool,
        disabled: Option<String>,
        slot: fn(&mut WorldNewRunForm) -> &mut bool,
    ) -> folo_ui::Div {
        let (switch, color, label) = if let Some(reason) = disabled {
            (self.app.switch_disabled(key, self.cx).tooltip(tip0(reason)), t.text_tertiary, "Unavailable")
        } else {
            let switch = self.switch(key, on, move |app, _, cx| {
                if let Some(form) = app.world.new_run_form.as_mut() {
                    let value = slot(form);
                    *value = !*value;
                    cx.notify();
                }
            });
            (switch, t.text_secondary, if on { "On" } else { "Off" })
        };
        hstack(space::S_2).h(px(tsize::CONTROL_MD)).pair(switch, sm(color, label))
    }
}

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
        let ds_idx = f.dataset_idx.min(datasets.len().saturating_sub(1));
        let is_cloud = cloud_on && f.run_on.is_some();
        let amp_available = self.world_amp_available() || is_cloud;
        let amp_on = f.amp && amp_available;
        sync_disabled_focus(self, "world-run-amp", !amp_available, window, cx);

        let cur_ds = datasets.get(ds_idx).map_or_else(|| "Select dataset".into(), |d| d.name.clone());
        let ds_opts: SelOpts = datasets
            .iter()
            .map(|d| {
                (SharedString::from(d.name.clone()), Some(SharedString::from(format!("{} ep", d.episodes))))
            })
            .collect();
        let name_box =
            text_box(t, self, f.name.clone(), false, tsize::CONTROL_LG, window, cx).w(px(tsize::SIDEBAR));
        let width_box = numeric_box(t, self, f.width_input.clone(), f.width_invalid, 72., window, cx);
        let height_box = numeric_box(t, self, f.height_input.clone(), f.height_invalid, 72., window, cx);
        let vae_control: AnyElement = if is_cloud {
            div()
                .h(px(tsize::CONTROL_MD))
                .row()
                .child(sm(t.text_tertiary, "Local only (cloud runs train in pixel space)"))
                .into_any_element()
        } else {
            let vae_ids: Vec<String> = self
                .world
                .models
                .ready()
                .map(|l| {
                    l.models.iter().filter(|m| crate::world::is_world_vae(m)).map(|m| m.id.clone()).collect()
                })
                .unwrap_or_default();
            let box_el =
                text_box(t, self, f.vae_id.clone(), false, tsize::CONTROL_MD, window, cx).w(px(300.));
            if vae_ids.is_empty() {
                box_el.into_any_element()
            } else {
                vstack(space::S_1)
                    .pair(box_el, sm(t.text_tertiary, format!("Registered VAEs: {}", vae_ids.join(", "))))
                    .into_any_element()
            }
        };

        let size_preset_idx = WORLD_SIZE_PRESETS
            .iter()
            .position(|&(pw, ph)| !f.width_invalid && !f.height_invalid && pw == f.width && ph == f.height)
            .unwrap_or(WORLD_SIZE_PRESETS.len());
        let compute_section = cloud_on.then(|| self.world_compute_section(t, f, window, cx));
        let amp_reason = (!amp_available).then(|| {
            self.amp_blocked("auto")
                .unwrap_or_else(|| "Mixed precision isn't available on this server".into())
        });

        let mut ui = self.kit(window, cx);
        let amp_control = ui.run_switch(t, "world-run-amp", amp_on, amp_reason, |f| &mut f.amp);
        let cache_ram_ctl = ui.run_switch(t, "world-run-cache-ram", f.cache_ram, None, |f| &mut f.cache_ram);
        let flip_aug_ctl =
            ui.run_switch(t, "world-run-flip-augment", f.flip_augment, None, |f| &mut f.flip_augment);

        let change = |len, slot| super::super::form_index(|app| app.world.new_run_form.as_mut(), len, slot);
        let ds_sel = ui.select("world-run-ds-sel", cur_ds.into(), ds_opts, ds_idx, |app, i, cx| {
            if let Some(form) = app.world.new_run_form.as_mut() {
                form.dataset_idx = i;
            }
            cx.notify();
        });
        let arch_seg = ui.seg(
            "world-run-arch",
            &["folo-world-n", "folo-world-s", "folo-world-m"],
            f.arch_idx,
            change(WORLD_ARCHS.len(), |f| &mut f.arch_idx),
        );
        let ep_seg = ui.seg(
            "world-run-epochs",
            &["10", "25", "50"],
            f.epochs_idx,
            change(WORLD_EPOCHS_OPTIONS.len(), |f| &mut f.epochs_idx),
        );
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
        let solver_seg = ui.seg(
            "world-run-solver",
            &super::super::WORLD_SOLVER_LABELS,
            f.solver_idx,
            change(WORLD_SOLVERS.len(), |f| &mut f.solver_idx),
        );
        let mem_seg = ui.seg(
            "world-run-memory",
            &["Off", "16 ch", "32 ch", "64 ch"],
            f.memory_idx,
            change(WORLD_MEMORY_OPTIONS.len(), |f| &mut f.memory_idx),
        );
        let bptt_seg = ui.seg(
            "world-run-bptt",
            &["1", "2", "4", "8"],
            f.bptt_idx,
            change(WORLD_BPTT_OPTIONS.len(), |f| &mut f.bptt_idx),
        );
        let sf_seg = ui.seg(
            "world-run-self-forcing",
            &["Auto", "0.0", "0.25", "0.50", "0.75"],
            f.self_forcing_idx,
            change(WORLD_SELF_FORCING_OPTIONS.len(), |f| &mut f.self_forcing_idx),
        );
        let term_seg = ui.seg(
            "world-run-terminal",
            &["Auto", "2×", "4×", "8×"],
            f.terminal_oversample_idx,
            change(WORLD_TERMINAL_OVERSAMPLE_OPTIONS.len(), |f| &mut f.terminal_oversample_idx),
        );
        let cancel = ui.plain("world-run-cancel", "Cancel", |this, _, cx| this.world_close_new_run_form(cx));
        let submit = ui.opt_pri(
            "world-run-submit",
            if f.submitting { "Starting…" } else { "Start Training" },
            "icons/play.svg",
            f.submitting.then_some("Submitting world run"),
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
            .child_if(f.width_invalid || f.height_invalid, || {
                sm(t.danger_text, "Width and height must be multiples of 8 (8–512)")
            });

        Some(
            panel_col(t)
                .child(
                    panel_header(t, "New World Training Run").child(hstack(space::S_2).pair(cancel, submit)),
                )
                .child_some(f.error.clone(), |e| {
                    div().pad_xy(space::S_4, space::S_2).rule_b(t).child(sm(t.danger_text, e.message))
                })
                .child(
                    hwrap(space::S_4)
                        .pad_xy(space::S_4, space::S_3)
                        .rule_b(t)
                        .child(div().w(px(tsize::SIDEBAR)).child(form_field(t, "Dataset", ds_sel)))
                        .child(form_field(t, "Run Name", name_box))
                        .child(form_field(t, "Architecture", arch_seg))
                        .child(form_field(t, "Epochs", ep_seg))
                        .child(form_field(t, "ODE Solver", solver_seg))
                        .child(form_field(t, "Frame Resolution (W × H)", size_control)),
                )
                .child(
                    hwrap(space::S_4)
                        .pad_xy(space::S_4, space::S_3)
                        .when(compute_section.is_some(), |d| d.rule_b(t))
                        .child(form_field(t, "Recurrent Memory", mem_seg))
                        .child(form_field(t, "BPTT Steps", bptt_seg))
                        .child(form_field(t, "Self-Forcing Prob", sf_seg))
                        .child(form_field(t, "Terminal Oversample", term_seg))
                        .child(form_field(t, "RAM Cache", cache_ram_ctl))
                        .child(form_field(t, "Flip Augment", flip_aug_ctl))
                        .child(form_field(t, "Mixed Precision", amp_control))
                        .child(form_field(t, "Spatial VAE (vae_id)", vae_control)),
                )
                .children(compute_section)
                .into_any_element(),
        )
    }

    fn world_compute_section(
        &self,
        t: &Theme,
        f: &WorldNewRunForm,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let connections = self.cloud.connections.ready().cloned().unwrap_or_default();
        let cloud = f.run_on.as_deref().and_then(|id| connections.iter().find(|c| c.id == id).cloned());
        let run_on_sel = self.kit(window, cx).cloud_run_on_select(
            "world-run-on",
            &connections,
            cloud.as_ref(),
            |this, id, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.run_on = id;
                    f.offer = None;
                }
                this.world_sync_compute(cx);
                cx.notify();
            },
        );

        let mut row = hwrap(space::S_4)
            .pad_xy(space::S_4, space::S_3)
            .child(div().w(px(tsize::SIDEBAR)).child(form_field(t, "Run on", run_on_sel)));

        let Some(conn) = cloud else {
            if self.cloud.connections.ready().is_some_and(|l| l.is_empty()) {
                let link = hover_bg(t, div().id("world-cloud-settings").pad_xy(space::S_2, space::S_1))
                    .child(hstack(space::S_1).pair(
                        sm(t.text_secondary, "Connect a cloud in Settings to train on a rented GPU."),
                        icon("icons/chevron-right.svg", 12., t.text_secondary),
                    ));
                let bound = self.kit(window, cx).bind_sm(link, "world-cloud-settings", |this, w, cx| {
                    this.navigate(Route::Settings, w, cx)
                });
                row = row.child(div().pt(px(20.)).child(bound));
            }
            return row.into_any_element();
        };

        let offers = self.cloud.offers.get(&conn.id).cloned().unwrap_or(Load::Loading);
        let offer =
            offers.ready().and_then(|l| l.offers.iter().find(|o| Some(&o.id) == f.offer.as_ref()).cloned());
        let gpu_ctl: AnyElement = match &offers {
            Load::Ready(list) => self.kit(window, cx).cloud_gpu_offer_select(
                "world-run-gpu",
                &conn.provider,
                &list.offers,
                offer.as_ref(),
                |this, id, cx| {
                    if let Some(f) = this.world.new_run_form.as_mut() {
                        f.offer = id;
                    }
                    cx.notify();
                },
            ),
            Load::Failed(e) => {
                let id = conn.id.clone();
                let retry = self
                    .kit(window, cx)
                    .retry("world-offers-retry", move |this, _, cx| this.ensure_offers(&id, true, cx));
                hstack(space::S_2).pair(sm(t.danger_text, e.message.clone()), retry).into_any_element()
            }
            _ => sm(t.text_tertiary, "Loading GPU offers…").into_any_element(),
        };

        let hours_box = numeric_box(t, self, f.hours_input.clone(), f.hours_invalid, 76., window, cx);
        let stop_note = if f.hours_invalid {
            sm(t.danger_text, "Enter 0.25–720 h")
        } else if let Some(price) = offer.as_ref().and_then(|o| o.price_per_hour) {
            sm_tnum(t.text_tertiary, format!("est. {} at limit", fmt_cost(price * f.max_hours as f64)))
        } else {
            sm(t.text_tertiary, "hours")
        };

        row.child(div().w(px(tsize::SIDEBAR + 40.)).child(form_field(t, "Cloud GPU", gpu_ctl)))
            .child(form_field(t, "Stop after (h)", hstack(space::S_2).pair(hours_box, stop_note)))
            .into_any_element()
    }
}
