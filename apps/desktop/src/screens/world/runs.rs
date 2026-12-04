//! World Runs tab: world training runs table with status badges, inline New World Run form,
//! Stop/Delete actions, and selected run metrics summary.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, IntoElement, ParentElement, SharedString, StatefulInteractiveElement, Styled,
    Window, div, px,
};

use crate::api::*;
use crate::app::{FoloApp, act};
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, space, ty};
use crate::ui::*;
use crate::world::{WORLD_ARCHS, WORLD_EPOCHS_OPTIONS, WORLD_RES_OPTIONS, WORLD_SOLVERS};

use super::{fmt_opt_f32, fmt_pct, world_field, world_table_head, world_table_row};

impl FoloApp {
    pub(super) fn world_runs_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let has_datasets = self.world.datasets.ready().is_some_and(|l| !l.datasets.is_empty());
        let new_btn = self
            .kit(window, cx)
            .opt(
                "world-run-new-open",
                "New World Run",
                Btn::Primary,
                Some("icons/plus.svg"),
                self.world
                    .new_run_form
                    .is_some()
                    .then_some("New run form is already open")
                    .or((!has_datasets).then_some("Create a world dataset first")),
                |this, w, cx| this.world_open_new_run_form(w, cx),
            )
            .into_any_element();

        let new_run_form = self.world_new_run_form_panel(t, window, cx);

        let table_panel = match &self.world.runs {
            Load::Loading | Load::Idle => panel_col(t)
                .child(panel_header(t, "World Training Runs").child(new_btn))
                .child(loading_rows(t, "world-runs-load", 3))
                .into_any_element(),
            Load::Failed(e) => self.error_panel(e, "world-runs-retry", window, cx),
            Load::Ready(list) if list.runs.is_empty() => panel_col(t)
                .child(panel_header(t, "World Training Runs").child(new_btn))
                .child(empty_state(
                    t,
                    "icons/activity.svg",
                    "No world training runs",
                    "Start a flow-matching training run on one of your episode datasets.",
                    Tone::Neutral,
                ))
                .into_any_element(),
            Load::Ready(list) => {
                let runs = list.runs.clone();
                let selected_id = self.world.selected_run_id.clone();
                let busy = self.world.busy_runs.clone();
                let head = world_table_head(t)
                    .child(div().grow().child(th(t, "Run")))
                    .child(w_fix(space::S_16 * 1.5).child(th(t, "Arch")))
                    .child(w_fix(space::S_16 * 1.75).child(th(t, "Dataset")))
                    .child(w_fix(space::S_16 * 1.75).child(th(t, "Status")))
                    .child(r_cell(space::S_16 + space::S_4, th(t, "Epoch")))
                    .child(r_cell(space::S_16 + space::S_4, th(t, "PSNR")))
                    .child(r_cell(space::S_16 + space::S_8, th(t, "Action")));

                let rows: Vec<AnyElement> = runs
                    .into_iter()
                    .map(|run| {
                        let is_sel = selected_id.as_deref() == Some(run.id.as_str());
                        let is_busy = busy.contains(&run.id);
                        let (sel_id, act_id) = (run.id.clone(), run.id.clone());
                        let ds_name =
                            run.dataset_name.clone().unwrap_or_else(|| run.config.dataset_id.clone());
                        let psnr = run
                            .best
                            .and_then(|b| b.val_psnr_1step)
                            .map_or_else(|| "–".into(), |p| format!("{p:.1} dB"));
                        let status = status_badge_of(
                            t,
                            StatusKind::of_run(run.status),
                            run.status.label(),
                            format!("wrun-st-{}", run.id),
                        );
                        let mut ui = self.kit(window, cx);
                        let action_btn = if run.status.is_active() {
                            ui.opt(
                                &format!("world-run-stop-{}", run.id),
                                if is_busy { "Stopping…" } else { "Stop" },
                                Btn::Danger,
                                Some("icons/stop.svg"),
                                is_busy.then_some("Stopping run"),
                                move |this, _, cx| this.world_stop_run(act_id.clone(), cx),
                            )
                        } else {
                            ui.opt(
                                &format!("world-run-del-{}", run.id),
                                if is_busy { "Deleting…" } else { "Delete" },
                                Btn::Secondary,
                                Some("icons/trash-2.svg"),
                                is_busy.then_some("Deleting run"),
                                move |this, _, cx| this.world_delete_run(act_id.clone(), cx),
                            )
                        };
                        let row_el = world_table_row(t, format!("world-run-row-{}", run.id), is_sel)
                            .child(
                                div()
                                    .grow()
                                    .child(text(ty::BASE, t.text_primary).med().ellipsis().child(run.name)),
                            )
                            .child(
                                w_fix(space::S_16 * 1.5)
                                    .child(sm(t.text_secondary, run.config.arch.as_str())),
                            )
                            .child(w_fix(space::S_16 * 1.75).child(sm(t.text_secondary, ds_name).ellipsis()))
                            .child(w_fix(space::S_16 * 1.75).child(status))
                            .child(r_cell(
                                space::S_16 + space::S_4,
                                sm_tnum(t.text_secondary, format!("{} / {}", run.epoch, run.epochs)),
                            ))
                            .child(r_cell(space::S_16 + space::S_4, sm_tnum(t.text_primary, psnr)))
                            .child(r_cell(space::S_16 + space::S_8, action_btn));
                        ui.bind_any(
                            row_el,
                            &format!("world-run-row-{}", run.id),
                            radius::MD,
                            move |this, _, cx| {
                                this.world_select_run(sel_id.clone(), cx);
                            },
                        )
                    })
                    .collect();

                panel_col(t)
                    .child(panel_header(t, "World Training Runs").child(new_btn))
                    .child(head)
                    .child(vstack(space::S_0_5).py(px(space::S_1)).children(rows))
                    .into_any_element()
            }
        };

        let metrics_panel = self.world_run_metrics_panel(t);

        vstack(space::S_4)
            .children(new_run_form)
            .child(table_panel)
            .children(metrics_panel)
            .into_any_element()
    }

    fn world_new_run_form_panel(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let f = self.world.new_run_form.as_ref()?;
        let datasets = self.world.datasets.ready().map(|l| l.datasets.clone()).unwrap_or_default();
        let (name_input, ds_idx, arch_idx, ep_idx, sz_idx, solver_idx, amp, submitting, err) = (
            f.name.clone(),
            f.dataset_idx.min(datasets.len().saturating_sub(1)),
            f.arch_idx,
            f.epochs_idx,
            f.imgsz_idx,
            f.solver_idx,
            f.amp,
            f.submitting,
            f.error.clone(),
        );
        let amp_available = self.world_amp_available();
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
        let amp_control = hstack(space::S_2).h(px(tsize::CONTROL_LG)).child(amp_switch).child(sm(
            if amp_available { t.text_secondary } else { t.text_tertiary },
            if !amp_available {
                "Unavailable"
            } else if amp_on {
                "On"
            } else {
                "Off"
            },
        ));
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
        let sz_seg = ui.seg("world-run-imgsz", &["64", "128"], sz_idx, |this, i, cx| {
            if let Some(f) = this.world.new_run_form.as_mut() {
                f.imgsz_idx = i % WORLD_RES_OPTIONS.len();
            }
            cx.notify();
        });
        let solver_seg =
            ui.seg("world-run-solver", &["Euler", "Midpoint", "Heun"], solver_idx, |this, i, cx| {
                if let Some(f) = this.world.new_run_form.as_mut() {
                    f.solver_idx = i % WORLD_SOLVERS.len();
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
                        .child(div().w(px(tsize::SIDEBAR)).child(world_field(t, "Dataset", ds_sel)))
                        .child(world_field(t, "Run Name", name_box))
                        .child(world_field(t, "Architecture", arch_seg))
                        .child(world_field(t, "Epochs", ep_seg))
                        .child(world_field(t, "Resolution", sz_seg))
                        .child(world_field(t, "ODE Solver", solver_seg))
                        .child(world_field(t, "Mixed Precision", amp_control)),
                )
                .into_any_element(),
        )
    }

    fn world_run_metrics_panel(&self, t: &Theme) -> Option<AnyElement> {
        let run_id = self.world.selected_run_id.as_ref()?;
        let run = self.world.runs.ready()?.runs.iter().find(|r| &r.id == run_id)?;
        let header = panel_header(t, &format!("Run Metrics · {}", run.name)).child(sm_tnum(
            t.text_tertiary,
            format!(
                "{} · {}×{} · {} solver",
                run.config.arch.as_str(),
                run.config.imgsz,
                run.config.imgsz,
                run.config.solver.label()
            ),
        ));
        let body: AnyElement = match self.world.run_metrics.get(run_id) {
            None | Some(Load::Idle | Load::Loading) => loading_rows(t, "world-rm-load", 2).into_any_element(),
            Some(Load::Failed(e)) => {
                div().p(px(space::S_4)).child(sm(t.danger_text, e.message.clone())).into_any_element()
            }
            Some(Load::Ready(m)) => match m.epochs.last() {
                None => div()
                    .p(px(space::S_4))
                    .child(sm(t.text_tertiary, "Waiting for first completed epoch."))
                    .into_any_element(),
                Some(ep) => vstack(space::S_3)
                    .pad_xy(space::S_4, space::S_3)
                    .child(
                        hstack(space::S_6)
                            .child(div().grow().child(stat_at(
                                t,
                                "Flow Loss",
                                format!("{:.4}", ep.train_loss.flow),
                                "",
                                None,
                                KPI_VALUE,
                            )))
                            .child(div().grow().child(stat_at(
                                t,
                                "1-Step PSNR",
                                fmt_opt_f32(ep.val_psnr_1step, 2),
                                "dB",
                                None,
                                KPI_VALUE,
                            )))
                            .child(div().grow().child(stat_at(
                                t,
                                "1-Step SSIM",
                                format!("{:.3}", ep.val_ssim_1step),
                                "",
                                None,
                                KPI_VALUE,
                            )))
                            .child(div().grow().child(stat_at(
                                t,
                                "ACS Accuracy",
                                fmt_pct(ep.acs_acc),
                                "",
                                None,
                                KPI_VALUE,
                            )))
                            .child(div().grow().child(stat_at(
                                t,
                                "Δ Copy-Last",
                                fmt_opt_f32(ep.copy_last_delta_psnr, 2),
                                "dB",
                                None,
                                KPI_VALUE,
                            ))),
                    )
                    .into_any_element(),
            },
        };
        Some(panel_col(t).child(header).child(body).into_any_element())
    }
}
