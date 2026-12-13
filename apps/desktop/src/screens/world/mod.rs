//! World Models screen: feature check, header, sub-tabs (`Playground | Datasets | Runs | Models`),
//! and shared layout helpers strictly backed by `design/tokens.json` tokens.

mod datasets;
mod episodes;
mod models;
mod playground;
mod rl;
mod runs;

#[cfg(test)]
pub(crate) use runs::{is_eval_world_epoch, latest_eval_world_epoch, world_acs_eval_points};

use std::rc::Rc;

use folo_ui::{
    AnyElement, Context, Div, InteractiveElement, IntoElement, ParentElement, Styled, Window, div, px,
};

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Tab;
use crate::screens::overview::kit::*;
use crate::screens::page_header;
use crate::theme::{Theme, radius, size as tsize, space, theme, ty};
use crate::ui::*;
use crate::world::WorldTab;

pub(super) fn action_space_summary(space: &WorldActionSpace) -> String {
    match space {
        WorldActionSpace::Discrete { names } => format!("Discrete ({})", names.len()),
        WorldActionSpace::Continuous { dim, .. } => format!("Continuous ({dim}D)"),
        WorldActionSpace::Unknown => "Unknown".into(),
    }
}

pub(super) fn fmt_world_size(width: Option<u32>, height: Option<u32>, imgsz: u32) -> String {
    let w = width.unwrap_or(imgsz);
    let h = height.unwrap_or(imgsz);
    format!("{w}×{h}")
}

pub(super) fn world_arch_meta_badges(t: &Theme, memory_channels: u32, latent_space: bool) -> Vec<AnyElement> {
    let mut out = Vec::new();
    if memory_channels > 0 {
        out.push(badge(t, format!("Mem {memory_channels}ch"), Tone::Info).into_any_element());
    }
    if latent_space {
        out.push(badge(t, "Latent VAE", Tone::Accent).into_any_element());
    }
    out
}

pub(super) fn world_cloud_badge(t: &Theme, cloud: &RunCloud) -> AnyElement {
    let tone = match cloud.phase {
        CloudPhase::Training => Tone::Accent,
        CloudPhase::Released => Tone::Neutral,
        CloudPhase::Unknown => Tone::Warning,
        _ => Tone::Info,
    };
    badge(t, format!("Cloud · {}", cloud.phase.label()), tone).into_any_element()
}

pub(super) fn fmt_opt_f32(v: Option<f32>, digits: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.digits$}"),
        _ => "–".into(),
    }
}

pub(super) fn fmt_pct(v: f32) -> String {
    if v.is_finite() { format!("{:.1}%", v * 100.0) } else { "–".into() }
}

pub(super) fn world_table_head(t: &Theme) -> Div {
    hstack(space::S_3).h(px(tsize::ROW_DENSE)).mx(px(space::S_1)).px(px(space::S_3)).rule_b(t)
}

pub(super) fn world_table_row(t: &Theme, key: String, selected: bool) -> folo_ui::Stateful<Div> {
    let row = hstack(space::S_3)
        .id(folo_ui::SharedString::from(key))
        .h(px(tsize::ROW))
        .mx(px(space::S_1))
        .px(px(space::S_3))
        .rounded(px(radius::MD));
    if selected { row.bg(t.bg_selected).cursor_pointer() } else { row.click_bg(t) }
}

pub(super) fn world_field(t: &Theme, label: &'static str, control: impl IntoElement) -> Div {
    vstack(space::S_1).child(text(ty::SM, t.text_secondary).med().child(label)).child(control)
}

pub(super) fn world_kpi_row(t: &Theme, items: &[(&str, String, &str)]) -> Div {
    hstack(space::S_6).children(
        items.iter().map(|(l, v, u)| div().grow().child(stat_at(t, l, v.clone(), u, None, KPI_VALUE))),
    )
}

pub(super) fn world_horizon_rows(t: &Theme, rollout: &[WorldHorizonMetric]) -> (Div, Vec<Div>) {
    let w = space::S_16 * 1.5;
    let head = world_table_head(t)
        .child(w_fix(w).child(crate::screens::th(t, "Horizon")))
        .child(r_cell(w, crate::screens::th(t, "PSNR (dB)")))
        .child(r_cell(w, crate::screens::th(t, "SSIM")))
        .child(r_cell(w, crate::screens::th(t, "MSE")))
        .child(r_cell(w, crate::screens::th(t, "Δ L1")));
    let rows = rollout
        .iter()
        .map(|h| {
            hstack(space::S_3)
                .h(px(tsize::ROW_DENSE))
                .mx(px(space::S_1))
                .px(px(space::S_3))
                .rule_b(t)
                .child(w_fix(w).child(sm_tnum(t.text_primary, format!("Step +{}", h.horizon))))
                .child(r_cell(w, sm_tnum(t.text_primary, fmt_opt_f32(h.psnr, 2))))
                .child(r_cell(w, sm_tnum(t.text_secondary, format!("{:.3}", h.ssim))))
                .child(r_cell(w, sm_tnum(t.text_secondary, format!("{:.4}", h.mse))))
                .child(r_cell(w, sm_tnum(t.text_secondary, format!("{:.4}", h.delta_l1))))
        })
        .collect();
    (head, rows)
}

impl FoloApp {
    /// Open the next useful setup form without discarding a draft from another tab.
    fn world_setup_action(&self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let ready = self.world.datasets.ready().map(|list| !list.datasets.is_empty());
        let (label, key) = match ready {
            Some(true) => ("New world run", "world-first-train"),
            Some(false) => ("Generate dataset", "world-first-generate"),
            None => ("View datasets", "world-first-datasets"),
        };
        self.kit(window, cx)
            .pri(key, label, Some("icons/arrow-right.svg"), move |this, w, cx| {
                if ready == Some(true) {
                    this.world_set_tab(WorldTab::Runs, cx);
                    if this.world.new_run_form.is_none() {
                        this.world_open_new_run_form(w, cx);
                    }
                } else {
                    this.world_set_tab(WorldTab::Datasets, cx);
                    if ready.is_some() && this.world.synth_form.is_none() {
                        this.world_open_synth_form(w, cx);
                    }
                }
            })
            .into_any_element()
    }

    fn world_setup(&self, t: &Theme, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let help = if self.world.datasets.ready().is_some_and(|list| !list.datasets.is_empty()) {
            "Train on an episode dataset, then open the model here to try different actions."
        } else {
            "Generate episodes in Arena, Breakout or Drive, then train a model to predict what happens next."
        };
        empty_panel(
            t,
            "icons/layers.svg",
            "No playable world models yet",
            help,
            Tone::Neutral,
            Some(self.world_setup_action(window, cx)),
        )
    }

    /// Root World Models screen (`Route::World`).
    pub fn world_screen(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_world(cx);

        if self.store.system.ready().is_some() && !self.world_on() {
            return self.world_unsupported_frame(&t, window, cx);
        }
        if let Some(err) = self.store.system.error().cloned()
            && self.world.models.ready().is_none()
            && self.world.datasets.ready().is_none()
        {
            let header = page_header(&t, "World Models", "Action-conditioned video world models", vec![]);
            let body = self.error_panel(&err, "world-retry", window, cx);
            return self.page_frame(&t, header, body, cx);
        }

        let ds_count = self.world.datasets.ready().map(|l| l.datasets.len().to_string());
        let run_count = self.world.runs.ready().map(|l| l.runs.len().to_string());
        let model_count = self.world.models.ready().map(|l| l.models.len().to_string());

        let tab_bar = self.tabs(
            "world-tabs",
            vec![
                Tab::new("Playground", None),
                Tab::new("Datasets", ds_count),
                Tab::new("Runs", run_count),
                Tab::new("Models", model_count),
                Tab::new("RL Lab", None),
            ],
            self.world.tab.index(),
            window,
            cx,
            Rc::new(|this, idx, _, cx| this.world_set_tab(WorldTab::from_index(idx), cx)),
        );

        let subtitle = match self.world.tab {
            WorldTab::Playground => "Step an interactive world model and compare counterfactual rollouts.",
            WorldTab::Datasets => "Episode datasets from built-in environments or local recordings.",
            WorldTab::Runs => "Flow-matching world model training runs and rollout quality metrics.",
            WorldTab::Models => "Evaluate, export, and launch trained world models in the Playground.",
            WorldTab::Rl => {
                "Train a policy in a learned world and compare it on held-out simulator episodes."
            }
        };

        let header = page_header(&t, "World Models", subtitle, vec![]);
        let tab_content = match self.world.tab {
            WorldTab::Playground => self.world_playground_tab(&t, window, cx),
            WorldTab::Datasets => self.world_datasets_tab(&t, window, cx),
            WorldTab::Runs => self.world_runs_tab(&t, window, cx),
            WorldTab::Models => self.world_models_tab(&t, window, cx),
            WorldTab::Rl => self.rl_tab(&t, window, cx),
        };

        let body = vstack(space::S_4).child(div().w_full().rule_b(&t).child(tab_bar)).child(tab_content);
        self.page_frame(&t, header, body, cx)
    }

    fn world_unsupported_frame(&self, t: &Theme, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        self.unsupported_frame(
            t,
            "World Models",
            "world-settings",
            "This server does not support world models",
            "World Models require a `folo serve` advertising the `world_models` feature, or the built-in demo. Upgrade `folo serve` or switch data source in Settings.",
            window,
            cx,
        )
    }
}
