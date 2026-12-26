//! World Models tab: trained world models table, on-demand Evaluate showing PSNR/SSIM/ACS/FPS and
//! horizon decay metrics, Export (`folo-f16` / `folo-f32`), and Open in Playground action.

use crate::screens::kit::prelude::*;

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::overview::kit::*;
use crate::screens::th;
use crate::store::Load;
use crate::theme::{Theme, radius, space, ty};
use crate::ui::*;
use crate::world::is_world_vae;

use super::{
    action_space_summary, fmt_opt_f32, fmt_pct, fmt_world_size, world_arch_meta_badges, world_horizon_rows,
    world_kpi_row,
};

struct WorldModelCols {
    gap: f32,
    show: [bool; 5], // arch, psnr, fps, ssim, actions
    w: [f32; 5],
    ops_w: f32,
}

impl WorldModelCols {
    fn fit(content: f32) -> Self {
        let wide = content >= 980.;
        let (gap, ops_w) = (if wide { space::S_3 } else { space::S_2 }, 480.);
        let w = if wide { [92., 64., 46., 60., 104.] } else { [84., 52., 46., 52., 104.] };
        let show = fit_cols(content, 34., 148. + ops_w + gap, gap, w);
        Self { gap, show, w, ops_w }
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
            Load::Loading | Load::Idle => {
                titled_loading_panel(t, panel_header(t, "Trained World Models"), "world-models-load", 3)
            }
            Load::Failed(e) => self.error_panel(e, "world-models-retry", window, cx),
            Load::Ready(list) if list.models.is_empty() => self.world_setup(t, window, cx),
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

                let c = WorldModelCols::fit(self.content_width(window));
                let head = dense_table_row(t, c.gap)
                    .child(flex_cell(th(t, "Model")))
                    .child_if(c.show[0], || fixed_cell(c.w[0], th(t, "Arch")))
                    .child_if(c.show[4], || fixed_cell(c.w[4], th(t, "Actions")))
                    .child_if(c.show[1], || right_cell(c.w[1], th(t, "PSNR")))
                    .child_if(c.show[3], || right_cell(c.w[3], th(t, "SSIM")))
                    .child_if(c.show[2], || right_cell(c.w[2], th(t, "FPS")))
                    .child(action_cell(c.ops_w, th(t, "Operations")));

                let rows: Vec<AnyElement> = models
                    .into_iter()
                    .map(|m| {
                        let is_vae = is_world_vae(&m);
                        let is_sel = selected_id.as_deref() == Some(m.id.as_str());
                        let evaluating = eval_loading.iter().any(|id| id == &m.id);
                        let psnr = m
                            .eval
                            .as_ref()
                            .and_then(|e| e.psnr_1step)
                            .map_or_else(|| "–".into(), |p| format!("{p:.1}"));
                        let ssim =
                            m.eval.as_ref().map_or_else(|| "–".into(), |e| format!("{:.3}", e.ssim_1step));
                        let fps = m.eval.as_ref().map_or_else(|| "–".into(), |e| format!("{:.0}", e.fps));
                        let (sel_id, eval_id, play_id, rl_id) =
                            (m.id.clone(), m.id.clone(), m.id.clone(), m.id.clone());
                        let rl_on = self.rl_on();

                        let mut ui = self.kit(window, cx);
                        let eval_btn = ui.opt_sec(
                            &format!("world-model-eval-{}", m.id),
                            if evaluating { "Evaluating…" } else { "Evaluate" },
                            "icons/gauge.svg",
                            is_vae
                                .then_some("Spatial VAE codec — use in New World Run")
                                .or(evaluating.then_some("Evaluation running")),
                            move |this, _, cx| this.world_eval_model(eval_id.clone(), cx),
                        );
                        let [f16_btn, f32_btn] = [
                            ("f16", "folo-f16", "Exporting f16", WorldExportFormat::FoloF16),
                            ("f32", "folo-f32", "Exporting f32", WorldExportFormat::FoloF32),
                        ]
                        .map(|(tag, key_sfx, busy_msg, fmt)| {
                            let mid = m.id.clone();
                            let busy = exporting.contains(&format!("{}:{key_sfx}", m.id));
                            ui.opt_sec(
                                &format!("world-model-{tag}-{}", m.id),
                                tag,
                                "icons/download.svg",
                                is_vae.then_some("Spatial VAE codec").or(busy.then_some(busy_msg)),
                                move |this, _, cx| this.world_export_model(mid.clone(), fmt, cx),
                            )
                        });
                        let play_btn = ui.opt(
                            &format!("world-model-play-{}", m.id),
                            "Playground",
                            if is_sel && !is_vae { Btn::Primary } else { Btn::Secondary },
                            "icons/play.svg",
                            is_vae.then_some("Spatial VAE codec — select as Spatial VAE in New World Run"),
                            move |this, _, cx| this.world_open_model_in_playground(play_id.clone(), cx),
                        );
                        let rl_btn = ui.opt_sec(
                            &format!("world-model-rl-{}", m.id),
                            "RL this model",
                            "icons/zap.svg",
                            is_vae
                                .then_some("Spatial VAE codec")
                                .or((!rl_on).then_some("Server does not advertise RL")),
                            move |this, w, cx| this.open_rl_for_base(format!("world:{rl_id}"), w, cx),
                        );

                        let row_key = format!("world-model-row-{}", m.id);
                        let meta_badges = world_arch_meta_badges(t, m.memory_channels, m.latent_space);
                        let row_el = selectable_row(t, c.gap, row_key.clone(), is_sel)
                            .child(
                                hstack(space::S_2)
                                    .grow()
                                    .child(text(ty::BASE, t.text_primary).med().ellipsis().child(m.name))
                                    .children(meta_badges),
                            )
                            .child_if(c.show[0], || {
                                fixed_cell(c.w[0], sm(t.text_secondary, m.arch.as_str()).ellipsis())
                            })
                            .child_if(c.show[4], || {
                                fixed_cell(
                                    c.w[4],
                                    sm(t.text_secondary, action_space_summary(&m.action_space)).ellipsis(),
                                )
                            })
                            .child_if(c.show[1], || tnum_cell(c.w[1], t.text_primary, psnr))
                            .child_if(c.show[3], || tnum_cell(c.w[3], t.text_secondary, ssim))
                            .child_if(c.show[2], || tnum_cell(c.w[2], t.text_secondary, fps))
                            .child(action_cell(
                                c.ops_w,
                                hstack(space::S_1_5)
                                    .child(eval_btn)
                                    .child(f16_btn)
                                    .child(f32_btn)
                                    .child(rl_btn)
                                    .child(play_btn),
                            ));
                        ui.bind_any(row_el, &row_key, radius::MD, move |this, _, cx| {
                            this.world.selected_model_detail_id = Some(sel_id.clone());
                            cx.notify();
                        })
                    })
                    .collect();

                dense_table_panel(t, panel_header(t, "Trained World Models"), head, rows)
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
                return Some(titled_loading_panel(
                    t,
                    panel_header(t, &format!("Evaluation · {}", model.name)),
                    "world-eval-load",
                    3,
                ));
            }
            Some(Load::Ready(r)) => r,
            _ => model.eval.as_ref()?,
        };

        let size_bytes = fmt_pair(bytes(model.bytes));
        let kpis = world_kpi_row(
            t,
            &[
                ("1-Step PSNR", fmt_opt_f32(report.psnr_1step, 2), "dB"),
                ("1-Step SSIM", format!("{:.3}", report.ssim_1step), ""),
                ("ACS Accuracy", fmt_pct(report.acs_acc), ""),
                ("Interactive Speed", format!("{:.1}", report.fps), "fps"),
                ("Step Latency", format!("{:.1}", report.step_ms), "ms"),
            ],
        );
        let (horizon_head, horizon_rows) = world_horizon_rows(t, &report.rollout);

        let size_str = fmt_world_size(model.width, model.height, model.imgsz);
        let eval_meta_badges = world_arch_meta_badges(t, model.memory_channels, model.latent_space);
        Some(
            panel_col(t)
                .child(
                    panel_header(t, &format!("Evaluation & Horizon Decay · {}", model.name)).child(
                        hstack(space::S_2)
                            .child(sm_tnum(
                                t.text_tertiary,
                                format!("{} · {size_str} · {size_bytes}", model.arch.as_str()),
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
