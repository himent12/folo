//! World Models tab: trained world models table, on-demand Evaluate showing PSNR/SSIM/ACS/FPS and
//! horizon decay metrics, Export (`folo-f16` / `folo-f32`), and Open in Playground action.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, InteractiveElement, IntoElement, ParentElement, Styled, Window, div, px};

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, space, ty};
use crate::ui::*;
use crate::world::is_world_vae;

use super::{
    action_space_summary, fmt_opt_f32, fmt_pct, fmt_world_size, world_arch_meta_badges, world_table_head,
};

/// Responsive column visibility and widths for the Trained World Models table so all model
/// operations stay visible and unclipped down to narrow sidebar widths (including 1120px).
struct WorldModelCols {
    gap: f32,
    arch: bool,
    actions: bool,
    psnr: bool,
    ssim: bool,
    fps: bool,
    arch_w: f32,
    actions_w: f32,
    psnr_w: f32,
    ssim_w: f32,
    fps_w: f32,
    ops_w: f32,
}

impl WorldModelCols {
    fn fit(content: f32) -> Self {
        let wide = content >= 980.;
        let gap = if wide { space::S_3 } else { space::S_2 };
        let arch_w = if wide { 92. } else { 84. };
        let actions_w = 104.;
        let psnr_w = if wide { 64. } else { 52. };
        let ssim_w = if wide { 60. } else { 52. };
        let fps_w = 46.;
        let ops_w = 352.;
        // Inner row width: subtract outer mx(4)*2 + px(12)*2 + panel border (2).
        let inner = (content - 34.).max(0.);
        let model_min = 148.;
        let mut used = model_min + ops_w + gap;
        let mut take = |w: f32| {
            if used + w + gap <= inner {
                used += w + gap;
                true
            } else {
                false
            }
        };
        let arch = take(arch_w);
        let psnr = take(psnr_w);
        let fps = take(fps_w);
        let ssim = take(ssim_w);
        let actions = take(actions_w);
        Self { gap, arch, actions, psnr, ssim, fps, arch_w, actions_w, psnr_w, ssim_w, fps_w, ops_w }
    }
}

impl FoloApp {
    pub(super) fn world_models_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let table_panel = match &self.world.models {
            Load::Loading | Load::Idle => panel_col(t)
                .child(panel_header(t, "Trained World Models"))
                .child(loading_rows(t, "world-models-load", 3))
                .into_any_element(),
            Load::Failed(e) => self.error_panel(e, "world-models-retry", window, cx),
            Load::Ready(list) if list.models.is_empty() => panel_col(t)
                .child(panel_header(t, "Trained World Models"))
                .child(empty_state(
                    t,
                    "icons/box.svg",
                    "No trained world models yet",
                    "Complete a world training run in the Runs tab to produce interactive world weights.",
                    Tone::Neutral,
                ))
                .into_any_element(),
            Load::Ready(list) => {
                let models = list.models.clone();
                let selected_id = self.world.selected_model_detail_id.clone();
                let eval_loading: Vec<String> = self
                    .world
                    .eval_reports
                    .iter()
                    .filter(|(_, l)| l.is_loading())
                    .map(|(k, _)| k.clone())
                    .collect();
                let exporting = self.world.exporting_models.clone();

                let cols = WorldModelCols::fit(self.content_width(window));
                let head = hstack(cols.gap)
                    .h(px(tsize::ROW_DENSE))
                    .mx(px(space::S_1))
                    .px(px(space::S_3))
                    .rule_b(t)
                    .child(div().grow().child(th(t, "Model")))
                    .when(cols.arch, |d| d.child(w_fix(cols.arch_w).child(th(t, "Arch"))))
                    .when(cols.actions, |d| d.child(w_fix(cols.actions_w).child(th(t, "Actions"))))
                    .when(cols.psnr, |d| d.child(r_cell(cols.psnr_w, th(t, "PSNR"))))
                    .when(cols.ssim, |d| d.child(r_cell(cols.ssim_w, th(t, "SSIM"))))
                    .when(cols.fps, |d| d.child(r_cell(cols.fps_w, th(t, "FPS"))))
                    .child(
                        div()
                            .min_w(px(cols.ops_w))
                            .flex_none()
                            .flex()
                            .justify_end()
                            .child(th(t, "Operations")),
                    );

                let rows: Vec<AnyElement> = models
                    .into_iter()
                    .map(|m| {
                        let is_vae = is_world_vae(&m);
                        let is_sel = selected_id.as_deref() == Some(m.id.as_str());
                        let evaluating = eval_loading.iter().any(|id| id == &m.id);
                        let exp_f16 = exporting.contains(&format!("{}:folo-f16", m.id));
                        let exp_f32 = exporting.contains(&format!("{}:folo-f32", m.id));
                        let psnr = m
                            .eval
                            .as_ref()
                            .and_then(|e| e.psnr_1step)
                            .map_or_else(|| "–".into(), |p| format!("{p:.1}"));
                        let ssim =
                            m.eval.as_ref().map_or_else(|| "–".into(), |e| format!("{:.3}", e.ssim_1step));
                        let fps = m.eval.as_ref().map_or_else(|| "–".into(), |e| format!("{:.0}", e.fps));
                        let (sel_id, eval_id, f16_id, f32_id, play_id) =
                            (m.id.clone(), m.id.clone(), m.id.clone(), m.id.clone(), m.id.clone());

                        let mut ui = self.kit(window, cx);
                        let eval_btn = ui.opt(
                            &format!("world-model-eval-{}", m.id),
                            if evaluating { "Evaluating…" } else { "Evaluate" },
                            Btn::Secondary,
                            Some("icons/gauge.svg"),
                            if is_vae {
                                Some("Spatial VAE codec — use in New World Run")
                            } else if evaluating {
                                Some("Evaluation running")
                            } else {
                                None
                            },
                            move |this, _, cx| this.world_eval_model(eval_id.clone(), cx),
                        );
                        let f16_btn = ui.opt(
                            &format!("world-model-f16-{}", m.id),
                            "f16",
                            Btn::Secondary,
                            Some("icons/download.svg"),
                            if is_vae {
                                Some("Spatial VAE codec")
                            } else if exp_f16 {
                                Some("Exporting f16")
                            } else {
                                None
                            },
                            move |this, _, cx| {
                                this.world_export_model(f16_id.clone(), WorldExportFormat::FoloF16, cx);
                            },
                        );
                        let f32_btn = ui.opt(
                            &format!("world-model-f32-{}", m.id),
                            "f32",
                            Btn::Secondary,
                            Some("icons/download.svg"),
                            if is_vae {
                                Some("Spatial VAE codec")
                            } else if exp_f32 {
                                Some("Exporting f32")
                            } else {
                                None
                            },
                            move |this, _, cx| {
                                this.world_export_model(f32_id.clone(), WorldExportFormat::FoloF32, cx);
                            },
                        );
                        let play_btn = ui.opt(
                            &format!("world-model-play-{}", m.id),
                            "Playground",
                            if is_sel && !is_vae { Btn::Primary } else { Btn::Secondary },
                            Some("icons/play.svg"),
                            is_vae.then_some("Spatial VAE codec — select as Spatial VAE in New World Run"),
                            move |this, _, cx| this.world_open_model_in_playground(play_id.clone(), cx),
                        );

                        let base_row = hstack(cols.gap)
                            .id(folo_ui::SharedString::from(format!("world-model-row-{}", m.id)))
                            .h(px(tsize::ROW))
                            .mx(px(space::S_1))
                            .px(px(space::S_3))
                            .rounded(px(radius::MD));
                        let meta_badges = world_arch_meta_badges(t, m.memory_channels, m.latent_space);
                        let row_el = (if is_sel {
                            base_row.bg(t.bg_selected).cursor_pointer()
                        } else {
                            base_row.click_bg(t)
                        })
                        .child(
                            hstack(space::S_2)
                                .grow()
                                .min_w_0()
                                .child(text(ty::BASE, t.text_primary).med().ellipsis().child(m.name))
                                .children(meta_badges),
                        )
                        .when(cols.arch, |d| {
                            d.child(
                                w_fix(cols.arch_w).child(sm(t.text_secondary, m.arch.as_str()).ellipsis()),
                            )
                        })
                        .when(cols.actions, |d| {
                            d.child(w_fix(cols.actions_w).child(
                                sm(t.text_secondary, action_space_summary(&m.action_space)).ellipsis(),
                            ))
                        })
                        .when(cols.psnr, |d| d.child(r_cell(cols.psnr_w, sm_tnum(t.text_primary, psnr))))
                        .when(cols.ssim, |d| d.child(r_cell(cols.ssim_w, sm_tnum(t.text_secondary, ssim))))
                        .when(cols.fps, |d| d.child(r_cell(cols.fps_w, sm_tnum(t.text_secondary, fps))))
                        .child(
                            div().min_w(px(cols.ops_w)).flex_none().flex().justify_end().child(
                                hstack(space::S_1_5)
                                    .child(eval_btn)
                                    .child(f16_btn)
                                    .child(f32_btn)
                                    .child(play_btn),
                            ),
                        );
                        ui.bind_any(
                            row_el,
                            &format!("world-model-row-{}", m.id),
                            radius::MD,
                            move |this, _, cx| {
                                this.world.selected_model_detail_id = Some(sel_id.clone());
                                cx.notify();
                            },
                        )
                    })
                    .collect();

                panel_col(t)
                    .child(panel_header(t, "Trained World Models"))
                    .child(head)
                    .child(vstack(space::S_0_5).py(px(space::S_1)).children(rows))
                    .into_any_element()
            }
        };

        let eval_panel = self.world_model_eval_panel(t);

        vstack(space::S_4).child(table_panel).children(eval_panel).into_any_element()
    }

    fn world_model_eval_panel(&self, t: &Theme) -> Option<AnyElement> {
        let models = &self.world.models.ready()?.models;
        let model = self
            .world
            .selected_model_detail_id
            .as_deref()
            .and_then(|id| models.iter().find(|m| m.id == id))
            .or_else(|| models.iter().find(|m| !is_world_vae(m)))?;
        if is_world_vae(model) {
            return None;
        }

        let report = match self.world.eval_reports.get(&model.id) {
            Some(Load::Loading) => {
                return Some(
                    panel_col(t)
                        .child(panel_header(t, &format!("Evaluation · {}", model.name)))
                        .child(loading_rows(t, "world-eval-load", 3))
                        .into_any_element(),
                );
            }
            Some(Load::Ready(r)) => r,
            _ => model.eval.as_ref()?,
        };

        let (size_val, size_unit) = bytes(model.bytes);
        let kpis = hstack(space::S_6)
            .child(div().grow().child(stat_at(
                t,
                "1-Step PSNR",
                fmt_opt_f32(report.psnr_1step, 2),
                "dB",
                None,
                KPI_VALUE,
            )))
            .child(div().grow().child(stat_at(
                t,
                "1-Step SSIM",
                format!("{:.3}", report.ssim_1step),
                "",
                None,
                KPI_VALUE,
            )))
            .child(div().grow().child(stat_at(
                t,
                "ACS Accuracy",
                fmt_pct(report.acs_acc),
                "",
                None,
                KPI_VALUE,
            )))
            .child(div().grow().child(stat_at(
                t,
                "Interactive Speed",
                format!("{:.1}", report.fps),
                "fps",
                None,
                KPI_VALUE,
            )))
            .child(div().grow().child(stat_at(
                t,
                "Step Latency",
                format!("{:.1}", report.step_ms),
                "ms",
                None,
                KPI_VALUE,
            )));

        let horizon_head = world_table_head(t)
            .child(w_fix(space::S_16 * 1.5).child(th(t, "Horizon")))
            .child(r_cell(space::S_16 * 1.5, th(t, "PSNR (dB)")))
            .child(r_cell(space::S_16 * 1.5, th(t, "SSIM")))
            .child(r_cell(space::S_16 * 1.5, th(t, "MSE")))
            .child(r_cell(space::S_16 * 1.5, th(t, "Δ L1")));

        let horizon_rows = report.rollout.iter().map(|h| {
            hstack(space::S_3)
                .h(px(tsize::ROW_DENSE))
                .mx(px(space::S_1))
                .px(px(space::S_3))
                .rule_b(t)
                .child(
                    w_fix(space::S_16 * 1.5).child(sm_tnum(t.text_primary, format!("Step +{}", h.horizon))),
                )
                .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_primary, fmt_opt_f32(h.psnr, 2))))
                .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_secondary, format!("{:.3}", h.ssim))))
                .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_secondary, format!("{:.4}", h.mse))))
                .child(r_cell(space::S_16 * 1.5, sm_tnum(t.text_secondary, format!("{:.4}", h.delta_l1))))
        });

        let size_str = fmt_world_size(model.width, model.height, model.imgsz);
        let eval_meta_badges = world_arch_meta_badges(t, model.memory_channels, model.latent_space);
        Some(
            panel_col(t)
                .child(
                    panel_header(t, &format!("Evaluation & Horizon Decay · {}", model.name)).child(
                        hstack(space::S_2)
                            .child(sm_tnum(
                                t.text_tertiary,
                                format!("{} · {size_str} · {size_val} {size_unit}", model.arch.as_str()),
                            ))
                            .children(eval_meta_badges),
                    ),
                )
                .child(div().pad_xy(space::S_4, space::S_3).rule_b(t).child(kpis))
                .child(horizon_head)
                .children(horizon_rows)
                .into_any_element(),
        )
    }
}
