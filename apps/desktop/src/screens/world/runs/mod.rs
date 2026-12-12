//! World Runs tab: world training runs table with status/resolution/cloud/memory badges,
//! quick mid-run checkpoint Playground launch, inline New World Run form (`new_run.rs`),
//! and selected run rollout/ACS diagnostic charts (`diagnostics.rs`).

mod diagnostics;
mod new_run;

#[cfg(test)]
pub(crate) use diagnostics::{is_eval_world_epoch, latest_eval_world_epoch, world_acs_eval_points};

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Styled, Window, div, px};

use crate::api::Label;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, space, ty};
use crate::ui::*;

use super::{fmt_world_size, world_arch_meta_badges, world_cloud_badge};

/// Responsive column visibility and widths for the World Training Runs table so every row badge
/// and action button stays visible and unclipped down to narrow sidebar widths (including 1120px).
struct WorldRunCols {
    gap: f32,
    arch: bool,
    size: bool,
    dataset: bool,
    psnr: bool,
    arch_w: f32,
    size_w: f32,
    dataset_w: f32,
    status_w: f32,
    epoch_w: f32,
    psnr_w: f32,
    actions_w: f32,
}

impl WorldRunCols {
    fn fit(content: f32) -> Self {
        let wide = content >= 980.;
        let gap = if wide { space::S_3 } else { space::S_2 };
        let arch_w = if wide { 96. } else { 88. };
        let size_w = if wide { 80. } else { 72. };
        let dataset_w = 96.;
        let status_w = if wide { 96. } else { 88. };
        let epoch_w = if wide { 64. } else { 56. };
        let psnr_w = if wide { 64. } else { 58. };
        let actions_w = 172.;
        // Inner row width: subtract outer mx(4)*2 + px(12)*2 + panel border (2).
        let inner = (content - 34.).max(0.);
        let run_min = 168.;
        let mut used = run_min + status_w + epoch_w + actions_w + gap * 3.;
        let mut take = |w: f32| {
            if used + w + gap <= inner {
                used += w + gap;
                true
            } else {
                false
            }
        };
        let psnr = take(psnr_w);
        let size = take(size_w);
        let arch = take(arch_w);
        let dataset = take(dataset_w);
        Self {
            gap,
            arch,
            size,
            dataset,
            psnr,
            arch_w,
            size_w,
            dataset_w,
            status_w,
            epoch_w,
            psnr_w,
            actions_w,
        }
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
                .into_any_element()
        };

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
                    if needs_dataset {
                        "Generate an episode dataset before starting your first training run."
                    } else {
                        "Train a world model on one of your episode datasets."
                    },
                    Tone::Neutral,
                ))
                .into_any_element(),
            Load::Ready(list) => {
                let runs = list.runs.clone();
                let selected_id = self.world.selected_run_id.clone();
                let busy = self.world.busy_runs.clone();
                let cols = WorldRunCols::fit(self.content_width(window));
                let head = hstack(cols.gap)
                    .h(px(tsize::ROW_DENSE))
                    .mx(px(space::S_1))
                    .px(px(space::S_3))
                    .rule_b(t)
                    .child(div().grow().child(th(t, "Run")))
                    .when(cols.arch, |d| d.child(w_fix(cols.arch_w).child(th(t, "Arch"))))
                    .when(cols.size, |d| d.child(w_fix(cols.size_w).child(th(t, "Size"))))
                    .when(cols.dataset, |d| d.child(w_fix(cols.dataset_w).child(th(t, "Dataset"))))
                    .child(w_fix(cols.status_w).child(th(t, "Status")))
                    .child(r_cell(cols.epoch_w, th(t, "Epoch")))
                    .when(cols.psnr, |d| d.child(r_cell(cols.psnr_w, th(t, "PSNR"))))
                    .child(
                        div()
                            .min_w(px(cols.actions_w))
                            .flex_none()
                            .flex()
                            .justify_end()
                            .child(th(t, "Actions")),
                    );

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
                        let base_row = hstack(cols.gap)
                            .id(folo_ui::SharedString::from(format!("world-run-row-{}", run.id)))
                            .h(px(tsize::ROW))
                            .mx(px(space::S_1))
                            .px(px(space::S_3))
                            .rounded(px(radius::MD));
                        let row_el = (if is_sel {
                            base_row.bg(t.bg_selected).cursor_pointer()
                        } else {
                            base_row.click_bg(t)
                        })
                        .child(
                            hstack(space::S_2)
                                .grow()
                                .min_w_0()
                                .child(text(ty::BASE, t.text_primary).med().ellipsis().child(run.name))
                                .children(meta_badges)
                                .children(cloud_tag),
                        )
                        .when(cols.arch, |d| {
                            d.child(
                                w_fix(cols.arch_w)
                                    .child(sm(t.text_secondary, run.config.arch.as_str()).ellipsis()),
                            )
                        })
                        .when(cols.size, |d| {
                            d.child(w_fix(cols.size_w).child(sm_tnum(t.text_secondary, size_str)))
                        })
                        .when(cols.dataset, |d| {
                            d.child(w_fix(cols.dataset_w).child(sm(t.text_secondary, ds_name).ellipsis()))
                        })
                        .child(w_fix(cols.status_w).child(status))
                        .child(r_cell(
                            cols.epoch_w,
                            sm_tnum(t.text_secondary, format!("{} / {}", run.epoch, run.epochs)),
                        ))
                        .when(cols.psnr, |d| d.child(r_cell(cols.psnr_w, sm_tnum(t.text_primary, psnr))))
                        .child(
                            div()
                                .min_w(px(cols.actions_w))
                                .flex_none()
                                .flex()
                                .justify_end()
                                .child(hstack(space::S_1_5).children(play_btn).child(action_btn)),
                        );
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
