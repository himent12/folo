//! World Run diagnostics panel: rectangular/memory/latent/cloud status header, one-click mid-run
//! checkpoint Playground launch (`best` / `last`), per-horizon rollout PSNR & SSIM decay charts,
//! counterfactual ACS accuracy over epochs chart, and per-horizon breakdown table.

use std::sync::Arc;

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use crate::api::*;
use crate::app::FoloApp;
use crate::charts::{LineChart, Series, line_chart};
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, size as tsize, space, ty};
use crate::ui::*;

use super::super::{
    fmt_opt_f32, fmt_pct, fmt_world_size, world_arch_meta_badges, world_cloud_badge, world_table_head,
};

fn horizon_tick(v: f32) -> String {
    format!("+{}", v.round().max(0.) as u32)
}

fn epoch_tick(v: f32) -> String {
    format!("{}", v.round().max(0.) as u32)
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
                let best_btn = ui.btn(
                    "world-run-test-best",
                    "Test best in Playground",
                    Btn::Primary,
                    Some("icons/play.svg"),
                    move |this, _, cx| {
                        this.world_open_run_in_playground(id_best.clone(), Some("best"), cx);
                    },
                );
                let last_btn = ui.btn(
                    "world-run-test-last",
                    "Test last",
                    Btn::Secondary,
                    Some("icons/play.svg"),
                    move |this, _, cx| {
                        this.world_open_run_in_playground(id_last.clone(), Some("last"), cx);
                    },
                );
                hstack(space::S_2).child(best_btn).child(last_btn).into_any_element()
            } else {
                let id_any = run.id.clone();
                let ckpt = if run.has_best {
                    Some("best")
                } else if run.has_checkpoint {
                    Some("last")
                } else {
                    None
                };
                ui.btn(
                    "world-run-test-ckpt",
                    "Test checkpoint in Playground",
                    Btn::Primary,
                    Some("icons/play.svg"),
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
                div().p(px(space::S_4)).child(sm(t.danger_text, e.message.clone())).into_any_element()
            }
            Some(Load::Ready(m)) => match m.epochs.last() {
                None => div()
                    .p(px(space::S_4))
                    .child(sm(t.text_tertiary, "Waiting for first completed epoch."))
                    .into_any_element(),
                Some(ep) => {
                    let eval_ep = latest_eval_world_epoch(m);
                    let kpis = hstack(space::S_6)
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
                            fmt_opt_f32(eval_ep.and_then(|e| e.val_psnr_1step), 2),
                            "dB",
                            None,
                            KPI_VALUE,
                        )))
                        .child(div().grow().child(stat_at(
                            t,
                            "1-Step SSIM",
                            eval_ep.map_or_else(|| "–".into(), |e| format!("{:.3}", e.val_ssim_1step)),
                            "",
                            None,
                            KPI_VALUE,
                        )))
                        .child(div().grow().child(stat_at(
                            t,
                            "ACS Accuracy",
                            eval_ep.map_or_else(|| "–".into(), |e| fmt_pct(e.acs_acc)),
                            "",
                            None,
                            KPI_VALUE,
                        )))
                        .child(div().grow().child(stat_at(
                            t,
                            "Δ Copy-Last",
                            fmt_opt_f32(eval_ep.and_then(|e| e.copy_last_delta_psnr), 2),
                            "dB",
                            None,
                            KPI_VALUE,
                        )));

                    let charts_row = self.world_run_diagnostic_charts(t, &run.id, m, eval_ep);
                    let rollout_table =
                        eval_ep.filter(|e| !e.rollout.is_empty()).map(|e| world_rollout_table(t, &e.rollout));

                    vstack(space::S_4)
                        .pad_xy(space::S_4, space::S_3)
                        .child(kpis)
                        .child(charts_row)
                        .children(rollout_table)
                        .into_any_element()
                }
            },
        };

        Some(
            panel_col(t).child(header).child(meta_strip).children(cloud_strip).child(body).into_any_element(),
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

        let psnr_card = {
            let latest_txt = rollout
                .last()
                .and_then(|h| h.psnr)
                .map_or_else(|| "–".into(), |p| format!("{p:.1} dB @ +{}", rollout.last().unwrap().horizon));
            let chart: AnyElement = if psnr_pts.len() >= 2 {
                let mut spec = LineChart::new(
                    format!("world-rollout-psnr-{run_id}"),
                    vec![Series::new("PSNR (dB)", t.chart_series[0], Arc::new(psnr_pts)).area().width(1.75)],
                );
                spec.x_range = Some((1.0, max_h));
                spec.x_int = true;
                spec.x_fmt = horizon_tick;
                spec.x_name = "horizon";
                spec.height = 148.;
                spec.y_ticks = 4;
                spec.readout = false;
                line_chart(t, spec)
            } else {
                div()
                    .h(px(148.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(sm(t.text_tertiary, "Need ≥ 2 rollout horizons"))
                    .into_any_element()
            };
            world_chart_box(t, "Rollout PSNR", &latest_txt, chart)
        };

        // 2. Per-horizon rollout SSIM decay (0..1)
        let ssim_card = {
            let latest_txt =
                rollout.last().map_or_else(|| "–".into(), |h| format!("{:.3} @ +{}", h.ssim, h.horizon));
            let chart: AnyElement = if ssim_pts.len() >= 2 {
                let min_ssim = ssim_pts.iter().map(|&(_, y)| y).fold(0.0f32, f32::min).max(-1.0);
                let mut spec = LineChart::new(
                    format!("world-rollout-ssim-{run_id}"),
                    vec![Series::new("SSIM", t.chart_series[1], Arc::new(ssim_pts)).area().width(1.75)],
                );
                spec.x_range = Some((1.0, max_h));
                spec.y_range = Some((min_ssim, 1.0));
                spec.x_int = true;
                spec.x_fmt = horizon_tick;
                spec.x_name = "horizon";
                spec.height = 148.;
                spec.y_ticks = 4;
                spec.readout = false;
                line_chart(t, spec)
            } else {
                div()
                    .h(px(148.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(sm(t.text_tertiary, "Need ≥ 2 rollout horizons"))
                    .into_any_element()
            };
            world_chart_box(t, "Rollout SSIM", &latest_txt, chart)
        };

        // 3. Counterfactual ACS accuracy over evaluated epochs (%)
        let acs_pts = world_acs_eval_points(metrics);
        let max_ep = metrics.epochs.last().map_or(1, |e| e.epoch).max(2) as f32;
        let acs_card = {
            let acs_txt =
                eval_ep.map_or_else(|| "–".into(), |e| format!("{} (ep {})", fmt_pct(e.acs_acc), e.epoch));
            let chart: AnyElement = if acs_pts.len() >= 2 {
                let mut spec = LineChart::new(
                    format!("world-acs-epochs-{run_id}"),
                    vec![Series::new("ACS Acc (%)", t.chart_series[2], Arc::new(acs_pts)).area().width(1.75)],
                );
                spec.x_range = Some((1.0, max_ep));
                spec.y_range = Some((0.0, 100.0));
                spec.x_int = true;
                spec.x_fmt = epoch_tick;
                spec.y_fmt = Some(pct_tick);
                spec.x_name = "epoch";
                spec.height = 148.;
                spec.y_ticks = 4;
                spec.readout = false;
                line_chart(t, spec)
            } else {
                div()
                    .h(px(148.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(sm(t.text_tertiary, "Need ≥ 2 eval epochs"))
                    .into_any_element()
            };
            world_chart_box(t, "ACS Accuracy", &acs_txt, chart)
        };

        row(space::S_3).child(psnr_card).child(ssim_card).child(acs_card).into_any_element()
    }
}

fn world_chart_box(t: &Theme, title: &str, value: &str, chart: AnyElement) -> AnyElement {
    panel(t)
        .grow()
        .min_w_0()
        .pad_xy(space::S_3, space::S_2)
        .child(
            vstack(space::S_2)
                .child(
                    hstack(space::S_2)
                        .justify_between()
                        .min_w_0()
                        .child(text(ty::SM, t.text_primary).med().ellipsis().child(title.to_string()))
                        .child(sm_tnum(t.text_secondary, value.to_string()).flex_none()),
                )
                .child(chart),
        )
        .into_any_element()
}

fn world_rollout_table(t: &Theme, rollout: &[WorldHorizonMetric]) -> AnyElement {
    let head = world_table_head(t)
        .child(w_fix(space::S_16 * 1.5).child(th(t, "Horizon")))
        .child(r_cell(space::S_16 * 1.5, th(t, "PSNR (dB)")))
        .child(r_cell(space::S_16 * 1.5, th(t, "SSIM")))
        .child(r_cell(space::S_16 * 1.5, th(t, "MSE")))
        .child(r_cell(space::S_16 * 1.5, th(t, "Δ L1")));
    let rows = rollout.iter().map(|h| {
        hstack(space::S_3)
            .h(px(tsize::ROW_DENSE))
            .mx(px(space::S_1))
            .px(px(space::S_3))
            .rule_b(t)
            .child(w_fix(space::S_16 * 1.5).child(sm_tnum(t.text_primary, format!("Step +{}", h.horizon))))
            .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_primary, fmt_opt_f32(h.psnr, 2))))
            .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_secondary, format!("{:.3}", h.ssim))))
            .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_secondary, format!("{:.4}", h.mse))))
            .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_secondary, format!("{:.4}", h.delta_l1))))
    });
    panel_col(t).child(head).children(rows).into_any_element()
}
