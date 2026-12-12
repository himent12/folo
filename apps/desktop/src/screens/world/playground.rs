//! Interactive World Playground tab: model/env/seed/solver/denoise controls, crisp rendered frame
//! stage, discrete action pad & continuous axis steppers, non-mutating counterfactual rollout
//! comparison, and live KPI strip with latency sparkline.

use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use crate::api::*;
use crate::app::FoloApp;
use crate::charts::sparkline;
use crate::controls::Btn;
use crate::screens::image_canvas;
use crate::screens::overview::kit::*;
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, space, ty};
use crate::ui::*;
use crate::viz::Fit;
use crate::world::{WORLD_DENOISE_STEPS, WORLD_ENV_OPTIONS, WORLD_SOLVERS, is_world_vae};

use super::{fmt_world_size, world_arch_meta_badges, world_field};

// Match only the built-in directional vocabulary. Every other action set keeps its own
// names and ordering. In particular a custom action must never disappear into an empty cell.
const PAD_ACTIONS: [(&str, &str); 9] = [
    ("up_left", "Up left"),
    ("up", "Up"),
    ("up_right", "Up right"),
    ("left", "Left"),
    ("noop", "No-op"),
    ("right", "Right"),
    ("down_left", "Down left"),
    ("down", "Down"),
    ("down_right", "Down right"),
];

fn action_pad(names: &[String]) -> Option<[Option<usize>; 9]> {
    let mut pad = [None; 9];
    for (idx, name) in names.iter().enumerate() {
        let slot = PAD_ACTIONS.iter().position(|(key, _)| name == key)?;
        if pad[slot].replace(idx).is_some() {
            return None;
        }
    }
    [1, 3, 4, 5, 7].iter().all(|&i| pad[i].is_some()).then_some(pad)
}

impl FoloApp {
    pub(super) fn world_playground_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let has_run_or_session = self.world.active_run_source.is_some() || self.world.session.is_some();
        let models = match &self.world.models {
            Load::Loading | Load::Idle if !has_run_or_session => {
                return panel_col(t)
                    .child(panel_header(t, "World Playground"))
                    .child(crate::screens::loading_rows(t, "world-play-load", 4))
                    .into_any_element();
            }
            Load::Failed(err) if !has_run_or_session => {
                let err = err.clone();
                return self.error_panel(&err, "world-models-retry", window, cx);
            }
            Load::Ready(list) => {
                let runnable: Vec<WorldModel> =
                    list.models.iter().filter(|m| !is_world_vae(m)).cloned().collect();
                if runnable.is_empty() && !has_run_or_session {
                    return self.world_setup(t, window, cx);
                }
                runnable
            }
            _ => Vec::new(),
        };

        let active_model = self.world.active_model().cloned().or_else(|| models.first().cloned());
        let active_run_source = self.world.active_run_source.clone();
        let active_run = active_run_source.as_ref().and_then(|(rid, _)| {
            self.world.runs.ready().and_then(|l| l.runs.iter().find(|r| r.id == *rid)).cloned()
        });
        let active_run_label = active_run_source.as_ref().map(|(rid, ckpt)| {
            let rname = active_run.as_ref().map_or_else(|| rid.clone(), |r| r.name.clone());
            format!("{rname} ({ckpt} ckpt)")
        });
        let selected_idx =
            active_model.as_ref().and_then(|am| models.iter().position(|m| m.id == am.id)).unwrap_or(0);
        let env_idx =
            WORLD_ENV_OPTIONS.iter().position(|&e| e == self.world.selected_env.as_str()).unwrap_or(0);
        let solver_idx = WORLD_SOLVERS.iter().position(|&s| s == self.world.solver).unwrap_or(0);
        let denoise_idx =
            WORLD_DENOISE_STEPS.iter().position(|&d| d == self.world.denoise_steps).unwrap_or(2);
        let seed_val = self.world.seed;
        let has_session = self.world.session.is_some();
        let busy = self.world.session_busy;
        let rollout_busy = self.world.rollout_busy;

        // Keep the frame and directional controls in reach on short laptop windows. The
        // fields can still wrap when a long seed or the model menu needs more space.
        let content_width = self.content_width(window);
        let compact = content_width < 968.;
        // Allow for the header, tabs, one settings row and bottom scroll fade. Keep the
        // complete frame and Compare branches visible together at the minimum height.
        let height = f32::from(window.viewport_size().height);
        // On larger screens grow the stage with the window while leaving
        // the telemetry strip visible below it.
        let frame_height = if compact || height <= 832. {
            (height - 396.).clamp(224., 320.)
        } else {
            (height - 512.).min(600.)
        };
        let short = frame_height < 288.;
        // Reserve one row for the segmented controls, seed stepper and their gaps.
        let model_width = (content_width - 704.).clamp(136., tsize::SIDEBAR);
        let model_opts: SelOpts = models
            .iter()
            .map(|m| {
                let sz = fmt_world_size(m.width, m.height, m.imgsz);
                let mut detail = format!("{} · {sz}", m.arch.as_str());
                if m.memory_channels > 0 {
                    detail.push_str(&format!(" · {}ch", m.memory_channels));
                }
                if m.latent_space {
                    detail.push_str(" · VAE");
                }
                (SharedString::from(m.name.clone()), Some(SharedString::from(detail)))
            })
            .collect();
        let model_ids: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
        let model_shown: SharedString = active_run_label
            .clone()
            .or_else(|| active_model.as_ref().map(|m| m.name.clone()))
            .unwrap_or_else(|| "Run checkpoint".into())
            .into();

        let controls_panel = {
            let mut ui = self.kit(window, cx);
            let model_sel = ui.select(
                "world-model-select",
                model_shown,
                model_opts,
                if active_run_source.is_some() { models.len() } else { selected_idx },
                move |this, i, cx| {
                    if let Some(id) = model_ids.get(i).cloned() {
                        this.world_select_model(id, cx);
                    }
                },
            );
            let env_seg = ui.seg("world-env-seg", &["Arena", "Breakout", "Drive"], env_idx, |this, i, cx| {
                this.world.selected_env = WORLD_ENV_OPTIONS[i % WORLD_ENV_OPTIONS.len()].into();
                cx.notify();
            });
            let solver_seg =
                ui.seg("world-solver-seg", &["Euler", "Midpoint", "Heun"], solver_idx, |this, i, cx| {
                    this.world.solver = WORLD_SOLVERS[i % WORLD_SOLVERS.len()];
                    cx.notify();
                });
            let denoise_seg = ui.seg("world-denoise-seg", &["1", "2", "4"], denoise_idx, |this, i, cx| {
                this.world.denoise_steps = WORLD_DENOISE_STEPS[i % WORLD_DENOISE_STEPS.len()];
                cx.notify();
            });
            let seed_dec = ui.sec("world-seed-dec", "−", None, |this, _, cx| {
                this.world.seed = this.world.seed.saturating_sub(1);
                cx.notify();
            });
            let seed_inc = ui.sec("world-seed-inc", "+", None, |this, _, cx| {
                this.world.seed = this.world.seed.saturating_add(1);
                cx.notify();
            });
            let seed_rand =
                ui.ico("world-seed-rand", "icons/repeat.svg", "Next seed (+17)", |this, _, cx| {
                    this.world.seed = this.world.seed.wrapping_add(17) % 10_000;
                    cx.notify();
                });
            let start_label = if has_session { "Restart with settings" } else { "Start session" };
            let start_btn = ui.opt(
                "world-start-session",
                start_label,
                Btn::Primary,
                Some("icons/play.svg"),
                busy.then_some("Session request in flight"),
                |this, _, cx| this.world_start_session(cx),
            );
            let reset_btn = ui.opt(
                "world-reset-session",
                "Reset to seed",
                Btn::Secondary,
                Some("icons/refresh-cw.svg"),
                (!has_session).then_some("Start a session first").or(busy.then_some("Busy")),
                |this, _, cx| this.world_reset_session(cx),
            );

            panel_col(t)
                .child(
                    panel_header(t, "Session settings")
                        .child(hstack(space::S_2).child(reset_btn).child(start_btn)),
                )
                .child(
                    hwrap(if compact { space::S_2 } else { space::S_4 })
                        .pad_xy(if compact { space::S_3 } else { space::S_4 }, space::S_3)
                        .child(w_fix(model_width).child(world_field(t, "Model", model_sel)))
                        .child(world_field(t, "Environment", env_seg))
                        .child(world_field(
                            t,
                            "Seed",
                            hstack(space::S_1)
                                .child(seed_dec)
                                .child(
                                    div()
                                        .h(px(tsize::CONTROL_MD))
                                        .min_w(px(space::S_12))
                                        .px(px(space::S_2))
                                        .rounded(px(radius::MD))
                                        .bg(t.bg_inset)
                                        .border_1()
                                        .border_color(t.line_subtle)
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .child(sm_tnum(t.text_primary, seed_val.to_string())),
                                )
                                .child(seed_inc)
                                .child(seed_rand),
                        ))
                        .child(world_field(t, "ODE solver", solver_seg))
                        .child(world_field(t, "Denoise steps", denoise_seg)),
                )
        };

        // Live KPI strip + latency sparkline
        let step_str = self.world.session.as_ref().map_or_else(|| "–".into(), |s| int(s.step));
        let lat_str = self.world.last_latency_ms.map_or_else(|| "–".into(), |ms| format!("{ms:.1}"));
        let step_rate = self
            .world
            .last_latency_ms
            .filter(|&ms| ms > 0.0)
            .map_or_else(|| "–".into(), |ms| format!("{:.1}", 1000.0 / ms));
        let reward_str = self.world.last_reward.map_or_else(|| "–".into(), |r| format!("{r:+.2}"));
        let done_str = match self.world.last_done {
            Some(true) => "Yes",
            Some(false) => "No",
            None => "–",
        };
        let live_readout = (short && has_session).then(|| {
            let state = match self.world.last_done {
                Some(true) => "Episode ended",
                Some(false) => "In progress",
                None => "Ready",
            };
            sm(
                t.text_secondary,
                format!("Step {step_str}  ·  Reward {reward_str}  ·  {lat_str} ms  ·  {state}"),
            )
            .tnum()
        });
        let lat_points = Arc::new(self.world.latency_history.clone());

        let kpi_strip = panel(t).pad_xy(space::S_4, space::S_3).child(
            hstack(space::S_6)
                .child(div().grow().child(stat_at(t, "Step", step_str, "", None, KPI_VALUE)))
                .child(div().grow().child(stat_at(t, "Latency", lat_str, "ms", None, KPI_VALUE)))
                .child(div().grow().child(stat_at(t, "Est. steps/s", step_rate, "", None, KPI_VALUE)))
                .child(div().grow().child(stat_at(t, "Reward", reward_str, "", None, KPI_VALUE)))
                .child(div().grow().child(stat_at(t, "Done", done_str, "", None, KPI_VALUE)))
                .child(
                    div().w(px(space::S_16 * 2.5)).flex_none().child(
                        vstack(space::S_1).child(kpi_label(t, "Latency history")).child(
                            div()
                                .w_full()
                                .h(px(tsize::CONTROL_LG))
                                .rounded(px(radius::SM))
                                .bg(t.bg_inset)
                                .px(px(space::S_1))
                                .flex()
                                .items_center()
                                .child(if lat_points.len() >= 2 {
                                    sparkline(
                                        t,
                                        lat_points,
                                        t.chart_series[0],
                                        tsize::CONTROL_MD,
                                        has_session,
                                    )
                                } else {
                                    sm(t.text_tertiary, "Step to plot").into_any_element()
                                }),
                        ),
                    ),
                ),
        );

        // Main interactive stage + Action Pad
        let session_snap = self.world.session.clone();
        let frame_img = self.world.session_frame.as_ref().map(|frame| frame.image.clone());
        let displayed_step = self.world.session_frame.as_ref().map(|frame| frame.step);
        let missing_frame = has_session && displayed_step.is_none();
        let previous =
            self.world.session.as_ref().is_some_and(|s| displayed_step.is_some_and(|n| n != s.step));
        let session_err = self.world.session_error.clone();
        let needs_frame = missing_frame || previous;
        let retryable = needs_frame
            && session_snap
                .as_ref()
                .and_then(|s| s.frame.url.as_deref())
                .and_then(crate::world::frame_key_from_url)
                .is_some();
        let retry = (retryable && session_err.is_some()).then(|| {
            self.kit(window, cx).opt(
                "world-retry-frame",
                if busy { "Retrying…" } else { "Retry frame" },
                Btn::Secondary,
                Some("icons/refresh-cw.svg"),
                (busy || rollout_busy).then_some("Session request in flight"),
                |this, window, cx| {
                    this.focus_key("world-rollout-btn", window, cx);
                    this.world_retry_frame(cx);
                },
            )
        });
        let (stage_w, stage_h) = match &session_snap {
            Some(s) => (
                s.width.unwrap_or(s.frame.width.max(s.resolution)).max(8) as f32,
                s.height.unwrap_or(s.frame.height.max(s.resolution)).max(8) as f32,
            ),
            None => match &active_run {
                Some(r) => {
                    let [w, h] = r.config.resolved_size();
                    (w.max(8) as f32, h.max(8) as f32)
                }
                None => active_model.as_ref().map_or((64.0, 64.0), |m| {
                    (m.width.unwrap_or(m.imgsz).max(8) as f32, m.height.unwrap_or(m.imgsz).max(8) as f32)
                }),
            },
        };
        let stage_meta_badges = match &session_snap {
            Some(s) => world_arch_meta_badges(t, s.memory_channels, s.latent_space),
            None => match &active_run {
                Some(r) => world_arch_meta_badges(t, r.config.memory_channels, r.config.vae_id.is_some()),
                None => active_model
                    .as_ref()
                    .map(|m| world_arch_meta_badges(t, m.memory_channels, m.latent_space))
                    .unwrap_or_default(),
            },
        };
        let ckpt_badge = active_run_label.map(|lbl| badge(t, format!("Checkpoint · {lbl}"), Tone::Info));
        let frame_title = if !has_session {
            "Preview"
        } else if missing_frame {
            "Frame unavailable"
        } else if previous {
            "Previous frame"
        } else {
            "Live frame"
        };
        let stage_badge = match (&session_snap, busy) {
            (Some(s), _) if previous => badge(
                t,
                if short {
                    format!("Showing step {}", displayed_step.unwrap_or_default())
                } else {
                    format!("Showing step {} · current {}", displayed_step.unwrap_or_default(), s.step)
                },
                Tone::Warning,
            ),
            (Some(s), _) if missing_frame => badge(t, format!("Step {}", s.step), Tone::Warning),
            (_, true) => badge(t, "Stepping…", Tone::Accent),
            (Some(s), false) => {
                let sz = fmt_world_size(s.width, s.height, s.resolution);
                badge(t, format!("{} · {sz} · step {}", s.solver.label(), s.step), Tone::Success)
            }
            (None, false) => badge(t, "Idle", Tone::Neutral),
        };

        let stage_canvas: AnyElement = if let Some(img) = frame_img {
            image_canvas(t, Some(img), (stage_w, stage_h), Vec::new(), Fit::Contain, false, false)
        } else if missing_frame {
            empty_state(
                t,
                "icons/play.svg",
                "No image for this step",
                if retryable {
                    "Retry to see the current step without advancing."
                } else {
                    "Choose an action or reset the session."
                },
                Tone::Warning,
            )
            .into_any_element()
        } else {
            empty_state(
                t,
                "icons/play.svg",
                "Ready to simulate",
                "Start a session, then choose an action to advance one frame.",
                Tone::Neutral,
            )
            .into_any_element()
        };

        let active_run_action_space = active_run.as_ref().and_then(|r| {
            self.world
                .datasets
                .ready()
                .and_then(|l| l.datasets.iter().find(|d| d.id == r.config.dataset_id))
                .map(|d| d.action_space.clone())
        });
        let action_space = session_snap
            .as_ref()
            .map(|s| s.action_space.clone())
            .or(active_run_action_space)
            .or_else(|| active_model.as_ref().map(|m| m.action_space.clone()))
            .unwrap_or(WorldActionSpace::Unknown);
        let continuous_vals = self.world.continuous_values.clone();

        let pad = match &action_space {
            WorldActionSpace::Discrete { names } if content_width >= 720. => action_pad(names),
            _ => None,
        };
        let action_controls: AnyElement = match action_space {
            WorldActionSpace::Discrete { names } => {
                let mut ui = self.kit(window, cx);
                let mut action_button = |idx: usize, label: SharedString| {
                    ui.opt(
                        &format!("world-act-{idx}"),
                        label,
                        Btn::Secondary,
                        None,
                        (!has_session).then_some("Start a session first").or(busy.then_some("Stepping")),
                        move |this, _, cx| this.world_step(WorldAction::Discrete(idx as u32), cx),
                    )
                };
                if let Some(slots) = pad {
                    let mut grid = vstack(space::S_2);
                    for row in 0..3 {
                        let mut line = hstack(space::S_2);
                        for col in 0..3 {
                            let i = row * 3 + col;
                            line =
                                match slots[i] {
                                    Some(idx) => line.child(
                                        action_button(idx, PAD_ACTIONS[i].1.into())
                                            .w(px(96.))
                                            .h(px(if short { 36. } else { 48. })),
                                    ),
                                    None => line.child(w_fix(96.)),
                                };
                        }
                        grid = grid.child(line);
                    }
                    grid.into_any_element()
                } else {
                    hwrap(space::S_2)
                        .children(
                            names.into_iter().enumerate().map(|(idx, name)| action_button(idx, name.into())),
                        )
                        .into_any_element()
                }
            }
            WorldActionSpace::Continuous { dim, names, low, high } => {
                let n = dim as usize;
                let mut ui = self.kit(window, cx);
                let mut rows = Vec::with_capacity(n);
                for axis in 0..n {
                    let lo = low.get(axis).copied().unwrap_or(-1.0);
                    let hi = high.get(axis).copied().unwrap_or(1.0);
                    let cur = continuous_vals.get(axis).copied().unwrap_or(0.0).clamp(lo, hi);
                    let label = names.get(axis).cloned().unwrap_or_else(|| format!("Axis {axis}"));
                    let dec =
                        ui.sec(&format!("world-cont-dec-{axis}"), "−0.25", None, move |this, _, cx| {
                            if let Some(slot) = this.world.continuous_values.get_mut(axis) {
                                *slot = (*slot - 0.25).clamp(lo, hi);
                            }
                            cx.notify();
                        });
                    let zero = ui.sec(&format!("world-cont-zero-{axis}"), "0", None, move |this, _, cx| {
                        if let Some(slot) = this.world.continuous_values.get_mut(axis) {
                            *slot = 0.0f32.clamp(lo, hi);
                        }
                        cx.notify();
                    });
                    let inc = ui.sec(&format!("world-cont-inc-{axis}"), "+0.25", None, move |this, _, cx| {
                        if let Some(slot) = this.world.continuous_values.get_mut(axis) {
                            *slot = (*slot + 0.25).clamp(lo, hi);
                        }
                        cx.notify();
                    });
                    rows.push(
                        hstack(space::S_2)
                            .child(div().w(px(space::S_16 + space::S_6)).child(sm(t.text_secondary, label)))
                            .child(dec)
                            .child(zero)
                            .child(inc)
                            .child(sm_tnum(t.text_primary, format!("{cur:+.2}")))
                            .into_any_element(),
                    );
                }
                let step_btn = ui.opt(
                    "world-act-cont-step",
                    "Step action",
                    Btn::Secondary,
                    Some("icons/play.svg"),
                    (!has_session).then_some("Start a session first").or(busy.then_some("Stepping")),
                    |this, _, cx| {
                        let vals = this.world.continuous_values.clone();
                        this.world_step(WorldAction::Continuous(vals), cx);
                    },
                );
                vstack(space::S_2)
                    .children(rows)
                    .child(div().pt(px(space::S_1)).child(step_btn))
                    .into_any_element()
            }
            WorldActionSpace::Unknown => sm(t.text_tertiary, "Unsupported action space").into_any_element(),
        };

        let compare_btn = self
            .kit(window, cx)
            .opt(
                "world-rollout-btn",
                if rollout_busy { "Comparing…" } else { "Compare branches" },
                Btn::Secondary,
                Some("icons/git-compare-arrows.svg"),
                (!has_session)
                    .then_some("Start a session first")
                    .or(busy.then_some("Session request in flight"))
                    .or(rollout_busy.then_some("Rollout in flight")),
                |this, _, cx| this.world_compare_counterfactuals(cx),
            )
            .into_any_element();

        let frame = div()
            .h(px(if short && session_err.is_some() { (frame_height - 44.).max(188.) } else { frame_height }))
            .bg(t.bg_inset)
            .p(px(if short { space::S_2 } else { space::S_3 }))
            .child(stage_canvas);
        let stage = if pad.is_some() {
            let title = text(ty::MD, t.text_primary).med().child("Actions");
            let controls = if short {
                vstack(space::S_3)
                    .child(hstack(space::S_2).justify_between().child(title).child(compare_btn))
                    .child(action_controls)
            } else {
                vstack(space::S_4)
                    .child(title)
                    .child(action_controls)
                    .child(hstack(space::S_2).justify_center().child(compare_btn))
            };
            div()
                .flex()
                .child(frame.grow())
                .child(controls.rule_l(t).p(px(if short { space::S_3 } else { space::S_5 })).justify_center())
        } else {
            vstack(0.).child(frame.w_full()).child(
                div().rule_t(t).pad_xy(space::S_4, space::S_3).child(
                    vstack(space::S_2)
                        .child(
                            hstack(space::S_2)
                                .justify_between()
                                .child(overline(t, "Actions"))
                                .child(compare_btn),
                        )
                        .child(action_controls),
                ),
            )
        };
        let stage_panel = panel_col(t)
            .grow()
            .child(
                panel_header(t, frame_title).child(
                    hstack(space::S_2)
                        .children(live_readout)
                        .children(ckpt_badge)
                        .children(stage_meta_badges)
                        .child(stage_badge),
                ),
            )
            .when_some(session_err, |d, e| {
                let message = if needs_frame && !retryable {
                    "This step has no frame URL. Choose an action or reset the session.".into()
                } else {
                    e.message
                };
                d.child(
                    hstack(space::S_3)
                        .pad_xy(space::S_4, space::S_2)
                        .rule_b(t)
                        .child(sm(t.danger_text, message).grow().wrap())
                        .children(retry),
                )
            })
            .child(stage);

        // Counterfactual comparison panel (non-mutating branches)
        let rollout_panel = self.world_rollout_panel(t);

        vstack(space::S_4)
            .child(controls_panel)
            .child(stage_panel)
            .child(kpi_strip)
            .children(rollout_panel)
            .into_any_element()
    }

    fn world_rollout_panel(&self, t: &Theme) -> Option<AnyElement> {
        if let Some(err) = &self.world.rollout_error {
            return Some(
                panel_col(t)
                    .child(panel_header(t, "Counterfactual branches"))
                    .child(div().p(px(space::S_4)).child(sm(t.danger_text, err.message.clone())))
                    .into_any_element(),
            );
        }
        let view = self.world.rollout.as_ref()?;
        let cards: Vec<AnyElement> = view
            .branches
            .iter()
            .map(|br| {
                let (bw, bh) = br
                    .frames
                    .last()
                    .map_or((64.0, 64.0), |f| (f.width.max(1) as f32, f.height.max(1) as f32));
                let preview =
                    image_canvas(t, br.decoded.clone(), (bw, bh), Vec::new(), Fit::Contain, false, false);
                let rew =
                    br.cumulative_reward.map_or_else(|| "Reward —".into(), |r| format!("Reward {r:+.2}"));
                let done_badge = if br.any_done {
                    badge(t, "Terminal", Tone::Warning)
                } else {
                    badge(t, format!("+{} steps", br.frames.len()), Tone::Neutral)
                };
                div()
                    .grow()
                    .bg(t.bg_raised)
                    .border_1()
                    .border_color(t.line_subtle)
                    .rounded(px(radius::MD))
                    .overflow_hidden()
                    .child(
                        div()
                            .w_full()
                            .h(px(space::S_16 * 2.5))
                            .bg(t.bg_inset)
                            .p(px(space::S_2))
                            .child(preview),
                    )
                    .child(
                        vstack(space::S_1)
                            .pad_xy(space::S_3, space::S_2)
                            .child(text(ty::SM, t.text_primary).med().ellipsis().child(br.label.clone()))
                            .child(
                                hstack(space::S_2)
                                    .justify_between()
                                    .child(sm_tnum(t.text_secondary, rew))
                                    .child(done_badge),
                            ),
                    )
                    .into_any_element()
            })
            .collect();

        Some(
            panel_col(t)
                .child(panel_header(t, "Counterfactual branches").child(sm_tnum(
                    t.text_tertiary,
                    format!("From step {} · {:.1} ms", view.start_step, view.latency_ms),
                )))
                .child(row(space::S_3).p(px(space::S_4)).children(cards))
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::action_pad;

    #[test]
    fn controller_keeps_original_action_ids_and_never_hides_an_action() {
        let mut names = ["right", "up", "noop", "left", "down"].map(String::from).to_vec();
        assert_eq!(
            action_pad(&names),
            Some([None, Some(1), None, Some(3), Some(2), Some(0), None, Some(4), None])
        );
        names.extend(["up_left", "down_left", "up_right", "down_right"].map(String::from));
        assert_eq!(action_pad(&names), Some([5, 1, 7, 3, 2, 0, 6, 4, 8].map(Some)));
        names.push("fire".into());
        assert_eq!(action_pad(&names), None);
        names[9] = "up".into();
        assert_eq!(action_pad(&names), None);
        assert_eq!(action_pad(&names[..3]), None);
    }
}
