//! World Runs tab: world training runs table with status/resolution/cloud/memory badges,
//! quick mid-run checkpoint Playground launch, inline New World Run form (`new_run.rs`),
//! and selected run rollout/ACS diagnostic charts (`diagnostics.rs`).

mod diagnostics;
mod new_run;

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use crate::api::Label;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, space, ty};
use crate::ui::*;

use super::{fmt_world_size, world_arch_meta_badges, world_cloud_badge, world_table_head, world_table_row};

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
                    .child(w_fix(space::S_16 + space::S_4).child(th(t, "Size")))
                    .child(w_fix(space::S_16 * 1.5).child(th(t, "Dataset")))
                    .child(w_fix(space::S_16 * 1.5).child(th(t, "Status")))
                    .child(r_cell(space::S_16, th(t, "Epoch")))
                    .child(r_cell(space::S_16, th(t, "PSNR")))
                    .child(r_cell(space::S_16 * 2.25, th(t, "Actions")));

                let rows: Vec<AnyElement> = runs
                    .into_iter()
                    .map(|run| {
                        let is_sel = selected_id.as_deref() == Some(run.id.as_str());
                        let is_busy = busy.contains(&run.id);
                        let (sel_id, act_id, play_id) = (run.id.clone(), run.id.clone(), run.id.clone());
                        let ds_name =
                            run.dataset_name.clone().unwrap_or_else(|| run.config.dataset_id.clone());
                        let size_str = fmt_world_size(run.config.width, run.config.height, run.config.imgsz);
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
                        let can_play = run.has_best || run.has_checkpoint || run.model_id.is_some();
                        let meta_badges = world_arch_meta_badges(
                            t,
                            run.config.memory_channels,
                            run.config.vae_id.is_some(),
                        );
                        let cloud_tag = run.cloud.as_ref().map(|c| world_cloud_badge(t, c));
                        let mut ui = self.kit(window, cx);
                        let play_btn = can_play.then(|| {
                            ui.btn(
                                &format!("world-run-play-{}", run.id),
                                "Play",
                                Btn::Secondary,
                                Some("icons/play.svg"),
                                move |this, _, cx| {
                                    this.world_open_run_in_playground(play_id.clone(), None, cx);
                                },
                            )
                        });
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
                                hstack(space::S_2)
                                    .grow()
                                    .min_w_0()
                                    .child(text(ty::BASE, t.text_primary).med().ellipsis().child(run.name))
                                    .children(meta_badges)
                                    .children(cloud_tag),
                            )
                            .child(
                                w_fix(space::S_16 * 1.5)
                                    .child(sm(t.text_secondary, run.config.arch.as_str())),
                            )
                            .child(w_fix(space::S_16 + space::S_4).child(sm_tnum(t.text_secondary, size_str)))
                            .child(w_fix(space::S_16 * 1.5).child(sm(t.text_secondary, ds_name).ellipsis()))
                            .child(w_fix(space::S_16 * 1.5).child(status))
                            .child(r_cell(
                                space::S_16,
                                sm_tnum(t.text_secondary, format!("{} / {}", run.epoch, run.epochs)),
                            ))
                            .child(r_cell(space::S_16, sm_tnum(t.text_primary, psnr)))
                            .child(r_cell(
                                space::S_16 * 2.25,
                                hstack(space::S_1_5).children(play_btn).child(action_btn),
                            ));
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

        let metrics_panel = self.world_run_metrics_panel(t, window, cx);

        vstack(space::S_4)
            .children(new_run_form)
            .child(table_panel)
            .children(metrics_panel)
            .into_any_element()
    }
}
