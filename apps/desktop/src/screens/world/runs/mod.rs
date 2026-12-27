//! World Runs tab: world training runs table with status/resolution/cloud/memory badges,
//! quick mid-run checkpoint Playground launch, inline New World Run form (`new_run.rs`),
//! and selected run rollout/ACS diagnostic charts (`diagnostics.rs`).

mod diagnostics;
mod new_run;

#[cfg(test)]
pub(crate) use diagnostics::{is_eval_world_epoch, latest_eval_world_epoch, world_acs_eval_points};

use crate::screens::kit::prelude::*;

use crate::api::Label;
use crate::app::FoloApp;
use crate::screens::overview::kit::*;
use crate::screens::th;
use crate::store::Load;
use crate::theme::{Theme, radius, space, ty};
use crate::ui::*;

use super::{fmt_world_size, world_arch_meta_badges, world_cloud_badge};

struct WorldRunCols {
    gap: f32,
    show: [bool; 4], // psnr, size, arch, dataset
    w: [f32; 4],
    status_w: f32,
    epoch_w: f32,
    actions_w: f32,
}

impl WorldRunCols {
    fn fit(content: f32) -> Self {
        let wide = content >= 980.;
        let (gap, status_w, epoch_w, actions_w) =
            if wide { (space::S_3, 96., 64., 172.) } else { (space::S_2, 88., 56., 172.) };
        let w = if wide { [64., 80., 96., 96.] } else { [58., 72., 88., 96.] };
        let show = fit_cols(content, 34., 168. + status_w + epoch_w + actions_w + gap * 3., gap, w);
        Self { gap, show, w, status_w, epoch_w, actions_w }
    }
}

impl FoloApp {
    pub(super) fn world_runs_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let has_datasets = self.world.datasets.ready().is_some_and(|l| !l.datasets.is_empty());
        let needs_dataset = self.world.datasets.ready().is_some_and(|l| l.datasets.is_empty());
        let new_btn = if needs_dataset {
            self.world_setup_action(window, cx)
        } else {
            self.kit(window, cx)
                .opt_pri(
                    "world-run-new-open",
                    "New World Run",
                    "icons/plus.svg",
                    self.world
                        .new_run_form
                        .is_some()
                        .then_some("New run form is already open")
                        .or((!has_datasets).then_some("Create a world dataset first")),
                    FoloApp::world_open_new_run_form,
                )
                .into_any_element()
        };

        let new_run_form = self.world_new_run_form_panel(t, window, cx);
        let incomplete = self.world.runs_stale.then(|| {
            if self.world.runs_polling {
                return sm(t.text_secondary, "Refreshing run history…").into_any_element();
            }
            let retry = self.kit(window, cx).retry("world-runs-retry", |this, _, cx| {
                this.refresh_world_runs(cx);
                cx.notify();
            });
            hwrap(space::S_2)
                .pair(
                    sm(t.danger_text, "Couldn’t refresh run history. Some runs may be missing.").wrap(),
                    retry,
                )
                .into_any_element()
        });
        let hdr = || panel_header(t, "World Training Runs").child(new_btn);
        let table_panel = match &self.world.runs {
            Load::Loading | Load::Idle => titled_loading_panel(t, hdr(), "world-runs-load", 3),
            Load::Failed(e) => self.error_panel(e, "world-runs-retry", window, cx),
            Load::Ready(list) if list.runs.is_empty() => panel_col(t)
                .pair(
                    hdr(),
                    empty_state(
                        t,
                        "icons/activity.svg",
                        if self.world.runs_stale { "No cached runs" } else { "No world training runs" },
                        if needs_dataset {
                            "Generate an episode dataset before starting your first training run."
                        } else {
                            "Train a world model on one of your episode datasets."
                        },
                        Tone::Neutral,
                    ),
                )
                .into_any_element(),
            Load::Ready(list) => {
                let runs = list.runs.clone();
                let selected_id = self.world.selected_run_id.clone();
                let busy = self.world.busy_runs.clone();
                let c = WorldRunCols::fit(self.content_width(window));
                let head = dense_table_row(t, c.gap)
                    .child(flex_cell(th(t, "Run")))
                    .child_if(c.show[2], || fixed_cell(c.w[2], th(t, "Arch")))
                    .child_if(c.show[1], || fixed_cell(c.w[1], th(t, "Size")))
                    .child_if(c.show[3], || fixed_cell(c.w[3], th(t, "Dataset")))
                    .child(fixed_cell(c.status_w, th(t, "Status")))
                    .child(right_cell(c.epoch_w, th(t, "Epoch")))
                    .child_if(c.show[0], || right_cell(c.w[0], th(t, "PSNR")))
                    .child(action_cell(c.actions_w, th(t, "Actions")));

                let rows: Vec<AnyElement> = runs
                    .into_iter()
                    .map(|run| {
                        let is_sel = selected_id.as_deref() == Some(run.id.as_str());
                        let is_busy = busy.contains(&run.id);
                        let (sel_id, play_id) = (run.id.clone(), run.id.clone());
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
                            ui.sec(
                                &format!("world-run-play-{}", run.id),
                                "Play",
                                "icons/play.svg",
                                move |this, _, cx| {
                                    this.world_open_run_in_playground(play_id.clone(), None, cx);
                                },
                            )
                        });
                        let action_btn = if run.status.is_active() {
                            ui.stop_run_btn("world-run-stop", &run.id, is_busy, Self::world_stop_run)
                        } else {
                            ui.delete_btn(
                                "world-run-del",
                                &run.id,
                                is_busy,
                                "Deleting run",
                                Self::world_delete_run,
                            )
                        };
                        let row_key = format!("world-run-row-{}", run.id);
                        let row_el = selectable_row(t, c.gap, row_key.clone(), is_sel)
                            .child(
                                hstack(space::S_2)
                                    .grow()
                                    .child(text(ty::BASE, t.text_primary).med().ellipsis().child(run.name))
                                    .children(meta_badges)
                                    .children(cloud_tag),
                            )
                            .child_if(c.show[2], || {
                                fixed_cell(c.w[2], sm(t.text_secondary, run.config.arch.as_str()).ellipsis())
                            })
                            .child_if(c.show[1], || fixed_cell(c.w[1], sm_tnum(t.text_secondary, size_str)))
                            .child_if(c.show[3], || {
                                fixed_cell(c.w[3], sm(t.text_secondary, ds_name).ellipsis())
                            })
                            .child(fixed_cell(c.status_w, status))
                            .child(tnum_cell(
                                c.epoch_w,
                                t.text_secondary,
                                format!("{} / {}", run.epoch, run.epochs),
                            ))
                            .child_if(c.show[0], || tnum_cell(c.w[0], t.text_primary, psnr))
                            .child(action_cell(
                                c.actions_w,
                                hstack(space::S_1_5).children(play_btn).child(action_btn),
                            ));
                        ui.bind_any(row_el, &row_key, radius::MD, move |this, _, cx| {
                            this.world_select_run(sel_id.clone(), cx);
                        })
                    })
                    .collect();

                dense_table_panel(t, hdr(), head, rows)
            }
        };

        let metrics_panel = self.world_run_metrics_panel(t, window, cx);

        vstack(space::S_4)
            .children(new_run_form)
            .children(incomplete)
            .child(table_panel)
            .children(metrics_panel)
            .into_any_element()
    }
}
