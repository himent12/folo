//! World Run diagnostics panel: rectangular/memory/latent/cloud status header, one-click mid-run
//! checkpoint Playground launch (`best` / `last`), per-horizon rollout PSNR & SSIM decay charts,
//! counterfactual ACS accuracy over epochs chart, and per-horizon breakdown table.

use std::sync::Arc;

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use crate::api::*;
use crate::app::FoloApp;
use crate::charts::{LineChart, Series, line_chart};
use crate::screens::kit::*;
use crate::screens::loading_rows;
use crate::store::Load;
use crate::theme::{Theme, space, ty};
use crate::ui::*;

use super::super::{
    fmt_opt_f32, fmt_pct, fmt_world_size, world_arch_meta_badges, world_cloud_badge, world_horizon_rows,
    world_kpi_row,
};

fn horizon_tick(v: f32) -> String {
    format!("+{}", v.round().max(0.) as u32)
}

fn pct_tick(v: f32) -> String {
    format!("{:.0}%", v)
}

/// True when `e` ran validation / rollout evaluation (`eval_every > 1` skips non-eval epochs).
pub(crate) fn is_eval_world_epoch(e: &WorldEpoch) -> bool {
    e.val_psnr_1step.is_some() || !e.rollout.is_empty()
}

/// Latest epoch that ran validation / rollout evaluation, if any.
pub(crate) fn latest_eval_world_epoch(metrics: &WorldRunMetrics) -> Option<&WorldEpoch> {
    metrics.epochs.iter().rev().find(|e| is_eval_world_epoch(e))
}

/// Counterfactual ACS accuracy trend points `(epoch, pct)` filtered to evaluated epochs only.
pub(crate) fn world_acs_eval_points(metrics: &WorldRunMetrics) -> Vec<(f32, f32)> {
    metrics
        .epochs
        .iter()
        .filter(|e| is_eval_world_epoch(e) && e.acs_acc.is_finite())
        .map(|e| (e.epoch as f32, e.acs_acc * 100.0))
        .collect()
}

impl FoloApp {
    pub(super) fn world_run_metrics_panel(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let run_id = self.world.selected_run_id.as_ref()?.clone();
        let run = self.world.runs.ready()?.runs.iter().find(|r| r.id == run_id)?.clone();

        let size_str = fmt_world_size(run.config.width, run.config.height, run.config.imgsz);
        let meta_badges = world_arch_meta_badges(t, run.config.memory_channels, run.config.vae_id.is_some());
        let cloud_badge = run.cloud.as_ref().map(|c| world_cloud_badge(t, c));
        let can_play = run.has_best || run.has_checkpoint || run.model_id.is_some();

        let play_controls: Option<AnyElement> = can_play.then(|| {
            let mut ui = self.kit(window, cx);
            if run.has_best && run.has_checkpoint {
                let (id_best, id_last) = (run.id.clone(), run.id.clone());
                let best_btn = ui.pri(
                    "world-run-test-best",
                    "Test best in Playground",
                    "icons/play.svg",
                    move |this, _, cx| {
                        this.world_open_run_in_playground(id_best.clone(), Some("best"), cx);
                    },
                );
                let last_btn =
                    ui.sec("world-run-test-last", "Test last", "icons/play.svg", move |this, _, cx| {
                        this.world_open_run_in_playground(id_last.clone(), Some("last"), cx);
                    });
                hstack(space::S_2).pair(best_btn, last_btn).into_any_element()
            } else {
                let id_any = run.id.clone();
                let ckpt = if run.has_best {
                    Some("best")
                } else if run.has_checkpoint {
                    Some("last")
                } else {
                    None
                };
                ui.pri(
                    "world-run-test-ckpt",
                    "Test checkpoint in Playground",
                    "icons/play.svg",
                    move |this, _, cx| {
                        this.world_open_run_in_playground(id_any.clone(), ckpt, cx);
                    },
                )
                .into_any_element()
            }
        });

        let header = panel_header(t, &format!("Run Diagnostics · {}", run.name)).children(play_controls);

        let meta_strip = hwrap(space::S_2)
            .pad_xy(space::S_4, space::S_2)
            .rule_b(t)
            .child(sm_tnum(
                t.text_tertiary,
                format!("{} · {size_str} · {} solver", run.config.arch.as_str(), run.config.solver.label()),
            ))
            .children(meta_badges)
            .children(cloud_badge);

        let cloud_strip = run.cloud.as_ref().map(|c| {
            let provider = self.provider_name(&c.provider);
            let cost =
                crate::cloud::panel_cost(c, self.released_instance(c), self.released_instance_unknown(c));
            let limit = fmt_hours(c.max_hours);
            hwrap(space::S_4)
                .pad_xy(space::S_4, space::S_2)
                .rule_b(t)
                .child(badge(t, format!("{provider} · {}", c.offer.gpu), Tone::Info))
                .child(sm(t.text_secondary, format!("Phase: {}", c.phase.label())))
                .child(sm_tnum(t.text_secondary, format!("Cost: {cost}")))
                .child(sm_tnum(t.text_tertiary, format!("Limit: {limit}")))
        });

        let body: AnyElement = match self.world.run_metrics.get(&run_id) {
            None | Some(Load::Idle | Load::Loading) => loading_rows(t, "world-rm-load", 2).into_any_element(),
            Some(Load::Failed(e)) => {
                let retry_id = run_id.clone();
                let msg = e.message.clone();
                let retry = self.kit(window, cx).retry("world-rm-retry", move |this, _, cx| {
                    this.retry_world_run_metrics(&retry_id, cx);
                });
                hwrap(space::S_2)
                    .p(px(space::S_4))
                    .pair(sm(t.danger_text, msg).wrap(), retry)
                    .into_any_element()
            }
            Some(Load::Ready(m)) => match m.epochs.last() {
                None => div()
                    .p(px(space::S_4))
                    .child(sm(t.text_tertiary, "Waiting for first completed epoch."))
                    .into_any_element(),
                Some(ep) => {
                    let eval_ep = latest_eval_world_epoch(m);
                    let kpis = world_kpi_row(
                        t,
                        &[
                            ("Flow Loss", format!("{:.4}", ep.train_loss.flow), ""),
                            ("1-Step PSNR", fmt_opt_f32(eval_ep.and_then(|e| e.val_psnr_1step), 2), "dB"),
                            (
                                "1-Step SSIM",
                                eval_ep.map_or_else(|| "–".into(), |e| format!("{:.3}", e.val_ssim_1step)),
                                "",
                            ),
                            ("ACS Accuracy", eval_ep.map_or_else(|| "–".into(), |e| fmt_pct(e.acs_acc)), ""),
                            (
                                "Δ Copy-Last",
                                fmt_opt_f32(eval_ep.and_then(|e| e.copy_last_delta_psnr), 2),
                                "dB",
                            ),
                        ],
                    );

                    let charts_row = self.world_run_diagnostic_charts(t, &run.id, m, eval_ep);
                    let rollout_table = eval_ep.filter(|e| !e.rollout.is_empty()).map(|e| {
                        let (head, rows) = world_horizon_rows(t, &e.rollout);
                        panel_col(t).child(head).children(rows).into_any_element()
                    });

                    vstack(space::S_4)
                        .pad_xy(space::S_4, space::S_3)
                        .pair(kpis, charts_row)
                        .children(rollout_table)
                        .into_any_element()
                }
            },
        };

        let stale = self.world.metrics_stale.contains(&run_id).then(|| {
            let pending = self.world.metrics_polling.contains(&run_id);
            let retry = (!pending).then(|| {
                self.kit(window, cx).retry("world-rm-retry", move |this, _, cx| {
                    this.retry_world_run_metrics(&run_id, cx);
                })
            });
            let message = if pending {
                "Refreshing diagnostics…"
            } else {
                "Couldn’t refresh diagnostics. Showing the last available metrics."
            };
            hwrap(space::S_2)
                .pad_xy(space::S_4, space::S_2)
                .child(sm(if pending { t.text_secondary } else { t.danger_text }, message).wrap())
                .children(retry)
        });
        Some(
            panel_col(t)
                .pair(header, meta_strip)
                .children(cloud_strip)
                .children(stale)
                .child(body)
                .into_any_element(),
        )
    }

    fn world_run_diagnostic_charts(
        &self,
        t: &Theme,
        run_id: &str,
        metrics: &WorldRunMetrics,
        eval_ep: Option<&WorldEpoch>,
    ) -> AnyElement {
        let rollout = eval_ep.map_or(&[][..], |e| e.rollout.as_slice());

        // 1. Per-horizon rollout PSNR decay (dB)
        let psnr_pts: Vec<(f32, f32)> = rollout
            .iter()
            .filter_map(|h| h.psnr.filter(|v| v.is_finite()).map(|p| (h.horizon as f32, p)))
            .collect();
        let ssim_pts: Vec<(f32, f32)> =
            rollout.iter().filter(|h| h.ssim.is_finite()).map(|h| (h.horizon as f32, h.ssim)).collect();
        let max_h = rollout.iter().map(|h| h.horizon).max().unwrap_or(1).max(2) as f32;

        let psnr_txt = rollout
            .last()
            .and_then(|h| h.psnr)
            .map_or_else(|| "–".into(), |p| format!("{p:.1} dB @ +{}", rollout.last().unwrap().horizon));
        let ssim_txt =
            rollout.last().map_or_else(|| "–".into(), |h| format!("{:.3} @ +{}", h.ssim, h.horizon));
        let min_ssim = ssim_pts.iter().map(|&(_, y)| y).fold(0.0f32, f32::min).max(-1.0);
        let acs_pts = world_acs_eval_points(metrics);
        let max_ep = metrics.epochs.last().map_or(1, |e| e.epoch).max(2) as f32;
        let acs_txt =
            eval_ep.map_or_else(|| "–".into(), |e| format!("{} (ep {})", fmt_pct(e.acs_acc), e.epoch));

        row(space::S_3)
            .child(world_diag_chart(
                t,
                "Rollout PSNR",
                &psnr_txt,
                format!("world-rollout-psnr-{run_id}"),
                "PSNR (dB)",
                t.chart_series[0],
                psnr_pts,
                (1.0, max_h),
                None,
                horizon_tick,
                None,
                "horizon",
                "Need ≥ 2 rollout horizons",
            ))
            .child(world_diag_chart(
                t,
                "Rollout SSIM",
                &ssim_txt,
                format!("world-rollout-ssim-{run_id}"),
                "SSIM",
                t.chart_series[1],
                ssim_pts,
                (1.0, max_h),
                Some((min_ssim, 1.0)),
                horizon_tick,
                None,
                "horizon",
                "Need ≥ 2 rollout horizons",
            ))
            .child(world_diag_chart(
                t,
                "ACS Accuracy",
                &acs_txt,
                format!("world-acs-epochs-{run_id}"),
                "ACS Acc (%)",
                t.chart_series[2],
                acs_pts,
                (1.0, max_ep),
                Some((0.0, 100.0)),
                epoch_tick,
                Some(pct_tick),
                "epoch",
                "Need ≥ 2 eval epochs",
            ))
            .into_any_element()
    }
}

#[allow(clippy::too_many_arguments)]
fn world_diag_chart(
    t: &Theme,
    title: &str,
    value: &str,
    id: String,
    series_name: &'static str,
    color: folo_ui::Hsla,
    pts: Vec<(f32, f32)>,
    x_range: (f32, f32),
    y_range: Option<(f32, f32)>,
    x_fmt: fn(f32) -> String,
    y_fmt: Option<fn(f32) -> String>,
    x_name: &'static str,
    empty_msg: &'static str,
) -> AnyElement {
    let chart: AnyElement = if pts.len() >= 2 {
        let mut spec =
            LineChart::new(id, vec![Series::new(series_name, color, Arc::new(pts)).area().width(1.75)]);
        spec.x_range = Some(x_range);
        spec.y_range = y_range;
        spec.x_int = true;
        spec.x_fmt = x_fmt;
        spec.y_fmt = y_fmt;
        spec.x_name = x_name;
        spec.height = 148.;
        spec.y_ticks = 4;
        spec.readout = false;
        line_chart(t, spec)
    } else {
        div().h(px(148.)).center().child(sm(t.text_tertiary, empty_msg)).into_any_element()
    };
    panel(t)
        .grow()
        .pad_xy(space::S_3, space::S_2)
        .child(
            vstack(space::S_2).pair(
                hstack(space::S_2)
                    .justify_between()
                    .min_w_0()
                    .child(text(ty::SM, t.text_primary).med().ellipsis().child(title.to_string()))
                    .child(sm_tnum(t.text_secondary, value.to_string()).flex_none()),
                chart,
            ),
        )
        .into_any_element()
}
