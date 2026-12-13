//! RL Studio tab: base model selector, coding-agent RL environment generator (Claude Code, Codex,
//! Antigravity), selectable RL environment grid with previews, and training launch + live monitor.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString, Styled, Window, div,
    px,
};

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::rl::{RL_DIFFICULTY_SPREADS, RL_ENV_COUNTS, RL_PRESETS};
use crate::screens::overview::kit::*;
use crate::screens::{image_canvas, loading_rows};
use crate::store::Load;
use crate::theme::{Theme, radius, space, ty};
use crate::ui::*;
use crate::viz::Fit;

use super::{
    base_kind_tone, difficulty_tone, rl_action_space_summary, rl_field, rl_usage_summary, run_status_tone,
    source_tone,
};

impl FoloApp {
    pub(super) fn rl_studio_tab(
        &mut self,
        t: &Theme,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let base_card = self.rl_base_model_card(t, window, cx);
        let gen_card = self.rl_agent_generator_card(t, window, cx);
        let envs_card = self.rl_envs_card(t, window, cx);
        let train_card = self.rl_train_and_monitor_card(t, window, cx);

        vstack(space::S_4)
            .child(base_card)
            .child(gen_card)
            .child(envs_card)
            .child(train_card)
            .into_any_element()
    }

    fn rl_base_model_card(&self, t: &Theme, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let body: AnyElement = match &self.rl.base_models {
            Load::Idle | Load::Loading => loading_rows(t, "rl-base-load", 2).into_any_element(),
            Load::Failed(e) => self.error_panel(e, "rl-base-retry", window, cx),
            Load::Ready(models) if models.is_empty() => empty_state(
                t,
                "icons/box.svg",
                "No base models available",
                "Train a detector or world model first, or register a `.folo` checkpoint via the API.",
                Tone::Neutral,
            )
            .into_any_element(),
            Load::Ready(models) => {
                let selected = self.rl.selected_base().cloned().unwrap_or_else(|| models[0].clone());
                let sel_idx = models.iter().position(|m| m.id == selected.id).unwrap_or(0);
                let opts: SelOpts = models
                    .iter()
                    .map(|m| {
                        (
                            format!("[{}] {}", m.kind.label(), m.name).into(),
                            Some(format!("{} · {}×{}", m.arch, m.resolution[0], m.resolution[1]).into()),
                        )
                    })
                    .collect();
                let ids: Vec<String> = models.iter().map(|m| m.id.clone()).collect();
                let cur_label: SharedString = format!("[{}] {}", selected.kind.label(), selected.name).into();
                let mut ui = self.kit(window, cx);
                let base_sel = ui.select("rl-base-select", cur_label, opts, sel_idx, move |this, i, cx| {
                    if let Some(id) = ids.get(i) {
                        this.rl.selected_base_id = Some(id.clone());
                        this.rl.on_base_model_changed();
                        this.rl.gen_error = None;
                        this.rl.run_error = None;
                        cx.notify();
                    }
                });
                let classes_text = if selected.classes.is_empty() {
                    "No explicit classes".to_string()
                } else {
                    selected.classes.join(", ")
                };
                let (transfer_tone, transfer_note) = if selected.ready_for_direct_rl {
                    (
                        Tone::Success,
                        "Ready for direct RL — weights load straight into the Omni actor-critic model.",
                    )
                } else {
                    (
                        Tone::Info,
                        "Auto-transfer enabled — FOLO adapts the backbone/world weights and initializes RL heads during Preparing base.",
                    )
                };
                let (sz_val, sz_unit) = bytes(selected.size_bytes);
                vstack(space::S_3)
                    .p(px(space::S_4))
                    .child(
                        hwrap(space::S_3)
                            .child(div().w(px(320.)).max_w_full().child(rl_field(t, "Base model", base_sel)))
                            .child(badge(t, selected.kind.label(), base_kind_tone(selected.kind)))
                            .child(badge(t, selected.arch.clone(), Tone::Neutral))
                            .child(badge(
                                t,
                                format!("{}×{}", selected.resolution[0], selected.resolution[1]),
                                Tone::Neutral,
                            ))
                            .when_some(selected.action_space.as_ref(), |d, sp| {
                                d.child(badge(t, rl_action_space_summary(sp), Tone::Neutral))
                            })
                            .child(sm_tnum(t.text_tertiary, format!("{sz_val} {sz_unit}"))),
                    )
                    .child(
                        hstack(space::S_2)
                            .child(xs(t.text_tertiary, "Classes:").med())
                            .child(xs(t.text_secondary, classes_text).wrap()),
                    )
                    .child(
                        hstack(space::S_2)
                            .p(px(space::S_2))
                            .rounded(px(radius::MD))
                            .bg(if transfer_tone == Tone::Success { t.success_muted } else { t.bg_raised })
                            .border_1()
                            .border_color(t.line_subtle)
                            .child(badge(
                                t,
                                if selected.ready_for_direct_rl { "Direct RL" } else { "Auto-transfer" },
                                transfer_tone,
                            ))
                            .child(xs(t.text_secondary, transfer_note).wrap()),
                    )
                    .into_any_element()
            }
        };
        panel_col(t).child(panel_header(t, "1 · Base Model")).child(body).into_any_element()
    }

    fn rl_agent_generator_card(&self, t: &Theme, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let agents = self.rl.agents.ready().map(Vec::as_slice);
        let selected_agent = self.rl.selected_agent();
        let has_base = self.rl.selected_base().is_some();
        let why_disabled = if self.rl.generating {
            Some("Generating environments…")
        } else if !has_base {
            Some("Select a base model first")
        } else if agents.is_none() {
            Some("Checking coding agents…")
        } else if !selected_agent.is_some_and(|a| a.available) {
            Some("Install Claude Code, Codex, or Antigravity on the server")
        } else {
            None
        };

        let mut ui = self.kit(window, cx);
        let mut top_controls = hwrap(space::S_3).items_end();

        if let Some(list) = agents {
            let a_opts: SelOpts = list
                .iter()
                .map(|a| (a.name.clone().into(), (!a.available).then(|| "unavailable".into())))
                .collect();
            let a_idx = selected_agent.and_then(|s| list.iter().position(|a| a.id == s.id)).unwrap_or(0);
            let a_label = a_opts.get(a_idx).map(|(l, _)| l.clone()).unwrap_or_else(|| "Agent".into());
            let agent_meta: Vec<(LabelAgentId, LabelEffort)> =
                list.iter().map(|a| (a.id, a.default_effort)).collect();
            let agent_sel = ui.select("rl-agent-select", a_label, a_opts, a_idx, move |this, i, cx| {
                if let Some(&(id, eff)) = agent_meta.get(i) {
                    this.rl.agent_id = id;
                    this.rl.model_idx = 0;
                    this.rl.effort = eff;
                    this.rl.fast = false;
                    cx.notify();
                }
            });
            top_controls = top_controls.child(div().w(px(180.)).child(rl_field(t, "Agent", agent_sel)));

            if let Some(a) = selected_agent
                && !a.models.is_empty()
            {
                let mut m_opts: SelOpts = vec![(
                    a.default_model
                        .as_ref()
                        .map_or_else(|| "Default".into(), |d| format!("Default ({d})").into()),
                    None,
                )];
                m_opts.extend(a.models.iter().map(|m| (m.label.clone().into(), None)));
                let cur_m = self.rl.model_idx.min(m_opts.len() - 1);
                let cur_m_label =
                    m_opts.get(cur_m).map(|(l, _)| l.clone()).unwrap_or_else(|| "Default".into());
                let model_sel = ui.select("rl-model-select", cur_m_label, m_opts, cur_m, |this, i, cx| {
                    this.rl.model_idx = i;
                    cx.notify();
                });
                top_controls = top_controls.child(div().w(px(210.)).child(rl_field(t, "Model", model_sel)));
            }
        }

        let efforts = [LabelEffort::Low, LabelEffort::Medium, LabelEffort::High];
        let eff_idx = efforts.iter().position(|e| *e == self.rl.effort).unwrap_or(1);
        let effort_seg = ui.seg("rl-effort", &["Low", "Medium", "High"], eff_idx, move |this, i, cx| {
            this.rl.effort = efforts[i.min(2)];
            cx.notify();
        });
        top_controls = top_controls.child(rl_field(t, "Effort", effort_seg));

        if self.rl.supports_fast() {
            let fast_sw = ui.switch("rl-fast", self.rl.fast, |this, _, cx| {
                this.rl.fast = !this.rl.fast;
                cx.notify();
            });
            top_controls = top_controls.child(rl_field(t, "Fast", fast_sw));
        }

        let count_idx = RL_ENV_COUNTS.iter().position(|&c| c == self.rl.count).unwrap_or(1);
        let count_seg = ui.seg("rl-env-count", &["2", "4", "6", "8"], count_idx, |this, i, cx| {
            if let Some(&c) = RL_ENV_COUNTS.get(i) {
                this.rl.count = c;
                cx.notify();
            }
        });
        let spread_idx = RL_DIFFICULTY_SPREADS
            .iter()
            .position(|(k, _)| *k == self.rl.difficulty_spread.as_str())
            .unwrap_or(0);
        let spread_labels: Vec<&str> = RL_DIFFICULTY_SPREADS.iter().map(|(_, l)| *l).collect();
        let spread_seg = ui.seg("rl-diff-spread", &spread_labels, spread_idx, |this, i, cx| {
            if let Some(&(k, _)) = RL_DIFFICULTY_SPREADS.get(i) {
                this.rl.difficulty_spread = k.to_string();
                cx.notify();
            }
        });

        let gen_btn = ui.opt(
            "rl-generate-envs",
            if self.rl.generating { "Generating…" } else { "Generate environments" },
            Btn::Primary,
            Some("icons/sparkles.svg"),
            why_disabled,
            |this, _, cx| this.rl_generate_envs(cx),
        );

        let goal_box = text_box(t, self, self.rl_goal_input.clone(), false, 34., window, cx);
        let unavailable_hint = selected_agent.filter(|a| !a.available).and_then(|a| a.hint.clone());

        let body = vstack(space::S_3)
            .p(px(space::S_4))
            .child(top_controls)
            .when_some(unavailable_hint, |d, hint| d.child(xs(t.warning_text, hint).wrap()))
            .when_some(self.rl.agents.error().cloned(), |d, e| d.child(xs(t.danger_text, e.message).wrap()))
            .child(rl_field(t, "Training goal / curriculum prompt", goal_box))
            .child(
                hwrap(space::S_3)
                    .items_end()
                    .child(rl_field(t, "Count", count_seg))
                    .child(rl_field(t, "Difficulty spread", spread_seg))
                    .child(div().flex_1())
                    .child(gen_btn),
            )
            .when_some(self.rl.gen_error.clone(), |d, err| {
                d.child(
                    div()
                        .p(px(space::S_2))
                        .rounded(px(radius::MD))
                        .bg(t.danger_muted)
                        .child(xs(t.danger_text, err).wrap()),
                )
            })
            .when(self.rl.last_rationale.is_some() || self.rl.last_usage.is_some(), |d| {
                d.child(
                    vstack(space::S_1)
                        .p(px(space::S_3))
                        .rounded(px(radius::MD))
                        .bg(t.bg_raised)
                        .border_1()
                        .border_color(t.line_subtle)
                        .when_some(self.rl.last_rationale.clone(), |col, r| {
                            col.child(sm(t.text_primary, r).wrap())
                        })
                        .when_some(self.rl.last_usage.as_ref(), |col, u| {
                            col.child(xs_tnum(
                                t.text_tertiary,
                                format!("Agent usage: {}", rl_usage_summary(u)),
                            ))
                        }),
                )
            });

        panel_col(t)
            .child(
                panel_header(t, "2 · Agent RL Environment Generator")
                    .child(xs(t.text_tertiary, "Claude Code · Codex · Antigravity")),
            )
            .child(body)
            .into_any_element()
    }

    fn rl_envs_card(&self, t: &Theme, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let selected_count = self.rl.selected_env_ids.len();
        let has_envs = self.rl.envs.ready().is_some_and(|l| !l.is_empty());
        let mut ui = self.kit(window, cx);
        let select_all = ui.opt(
            "rl-env-select-all",
            "Select all",
            Btn::Secondary,
            None,
            (!has_envs).then_some("No environments loaded"),
            |this, _, cx| {
                this.rl.select_all_envs();
                cx.notify();
            },
        );
        let clear_sel = ui.opt(
            "rl-env-clear",
            "Clear",
            Btn::Secondary,
            None,
            (selected_count == 0).then_some("Nothing selected"),
            |this, _, cx| {
                this.rl.clear_env_selection();
                cx.notify();
            },
        );
        let head = panel_header(t, "3 · RL Environments").child(
            hstack(space::S_2)
                .child(badge(
                    t,
                    format!("{selected_count} selected"),
                    if selected_count > 0 { Tone::Accent } else { Tone::Neutral },
                ))
                .child(select_all)
                .child(clear_sel),
        );

        let body: AnyElement = match &self.rl.envs {
            Load::Idle | Load::Loading => loading_rows(t, "rl-envs-load", 3).into_any_element(),
            Load::Failed(e) => self.error_panel(e, "rl-envs-retry", window, cx),
            Load::Ready(envs) if envs.is_empty() => empty_state(
                t,
                "icons/sparkles.svg",
                "No RL environments yet",
                "Use the coding-agent generator above to synthesize procedural environments for your base model.",
                Tone::Neutral,
            )
            .into_any_element(),
            Load::Ready(envs) => {
                let rows: Vec<AnyElement> = envs
                    .iter()
                    .map(|env| self.rl_env_row(t, env, window, cx))
                    .collect();
                vstack(space::S_2).p(px(space::S_3)).children(rows).into_any_element()
            }
        };

        panel_col(t).child(head).child(body).into_any_element()
    }

    fn rl_env_row(&self, t: &Theme, env: &RlEnv, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let checked = self.rl.selected_env_ids.contains(&env.id);
        let preview = self.rl.preview_images.get(&env.id).cloned();
        let deleting = self.rl.busy_envs.contains(&env.id);
        let toggle_id = env.id.clone();
        let del_id = env.id.clone();
        let key = format!("rl-env-row-{}", env.id);

        let mut ui = self.kit(window, cx);
        let del_btn = (env.source != RlEnvSource::Builtin).then(|| {
            ui.opt(
                &format!("rl-env-del-{}", env.id),
                if deleting { "Deleting…" } else { "Delete" },
                Btn::Secondary,
                Some("icons/trash-2.svg"),
                deleting.then_some("Deleting environment"),
                move |this, _, cx| this.rl_delete_env(del_id.clone(), cx),
            )
        });

        let checkbox = div()
            .size(px(18.))
            .flex_none()
            .rounded(px(radius::SM))
            .border_1()
            .border_color(if checked { t.accent_solid } else { t.line_strong })
            .bg(if checked { t.accent_fill() } else { t.bg_raised })
            .flex()
            .items_center()
            .justify_center()
            .when(checked, |d| d.child(icon("icons/check.svg", 12., t.on_accent_fill())));

        let thumb = div()
            .size(px(64.))
            .flex_none()
            .rounded(px(radius::MD))
            .overflow_hidden()
            .border_1()
            .border_color(t.line_subtle)
            .bg(t.bg_app)
            .child(image_canvas(
                t,
                preview,
                (env.resolution[0] as f32, env.resolution[1] as f32),
                Vec::new(),
                Fit::Contain,
                false,
                false,
            ));

        let meta_line = format!(
            "{}×{} · {} steps · {}",
            env.resolution[0],
            env.resolution[1],
            env.max_steps,
            rl_action_space_summary(&env.action_space),
        );
        let provenance = env.generated_by.as_ref().map(|g| match &g.model {
            Some(m) => format!("Generated by {} ({m})", g.agent.display_name()),
            None => format!("Generated by {}", g.agent.display_name()),
        });

        let info = vstack(space::S_1)
            .grow()
            .child(
                hwrap(space::S_2)
                    .child(text(ty::BASE, t.text_primary).med().child(env.name.clone()))
                    .child(badge(t, env.source.label(), source_tone(env.source)))
                    .child(badge(t, env.difficulty.label(), difficulty_tone(env.difficulty)))
                    .child(xs_tnum(t.text_tertiary, meta_line)),
            )
            .when(!env.description.is_empty(), |d| {
                d.child(sm(t.text_secondary, env.description.clone()).wrap())
            })
            .when_some(env.rationale.clone(), |d, rat| {
                d.child(xs(t.text_tertiary, format!("Rationale: {rat}")).wrap())
            })
            .when_some(provenance, |d, p| d.child(xs(t.accent_text, p)));

        let row = hstack(space::S_3)
            .id(SharedString::from(key.clone()))
            .p(px(space::S_3))
            .rounded(px(radius::MD))
            .border_1()
            .border_color(if checked { t.accent_line } else { t.line_subtle })
            .bg(if checked { t.bg_selected } else { t.bg_raised })
            .cursor_pointer()
            .hover(|s| s.border_color(t.line_strong))
            .child(checkbox)
            .child(thumb)
            .child(info)
            .children(del_btn);

        ui.bind_any(row, &key, radius::MD, move |this, _, cx| {
            this.rl.toggle_env(&toggle_id);
            cx.notify();
        })
    }

    fn rl_train_and_monitor_card(&self, t: &Theme, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let preset_idx = RL_PRESETS.iter().position(|&p| p == self.rl.preset).unwrap_or(1);
        let preset_labels: Vec<&str> = RL_PRESETS.iter().map(|p| p.label()).collect();
        let has_base = self.rl.selected_base().is_some();
        let env_count = self.rl.selected_env_ids.len();
        let why_disabled = if self.rl.starting_run {
            Some("Starting RL run…")
        } else if !has_base {
            Some("Select a base model first")
        } else if env_count == 0 {
            Some("Select at least one RL environment")
        } else {
            None
        };

        let mut ui = self.kit(window, cx);
        let preset_seg = ui.seg("rl-preset", &preset_labels, preset_idx, |this, i, cx| {
            if let Some(&p) = RL_PRESETS.get(i) {
                this.rl.apply_preset(p);
                cx.notify();
            }
        });
        let start_btn = ui.opt(
            "rl-start-run",
            if self.rl.starting_run { "Starting…" } else { "Start RL training" },
            Btn::Primary,
            Some("icons/zap.svg"),
            why_disabled,
            |this, _, cx| this.rl_start_run(cx),
        );

        let budget = format!(
            "{} iters · {} eps/env · {} Dyna rounds · horizon {} · adapt {} ep",
            self.rl.iterations,
            self.rl.episodes_per_env,
            self.rl.dyna_rounds,
            self.rl.horizon,
            self.rl.adapt_epochs,
        );

        let live_monitor =
            self.rl.active_run().cloned().map(|run| self.rl_live_run_panel(t, &run, window, cx));

        let bar = vstack(space::S_3)
            .p(px(space::S_4))
            .child(
                hwrap(space::S_3)
                    .items_end()
                    .child(rl_field(t, "Recipe preset", preset_seg))
                    .child(
                        vstack(space::S_1)
                            .child(xs(t.text_tertiary, "Budget").med())
                            .child(sm_tnum(t.text_secondary, budget)),
                    )
                    .child(div().flex_1())
                    .child(start_btn),
            )
            .when_some(self.rl.run_error.clone(), |d, err| {
                d.child(
                    div()
                        .p(px(space::S_2))
                        .rounded(px(radius::MD))
                        .bg(t.danger_muted)
                        .child(xs(t.danger_text, err).wrap()),
                )
            })
            .children(live_monitor);

        panel_col(t).child(panel_header(t, "4 · Train & Monitor")).child(bar).into_any_element()
    }

    pub(super) fn rl_live_run_panel(
        &self,
        t: &Theme,
        run: &RlRun,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let ratio = if run.total_iterations > 0 {
            (run.iteration as f32 / run.total_iterations as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let active = !run.status.is_terminal();
        let busy = self.rl.busy_runs.contains(&run.id);
        let stop_id = run.id.clone();
        let stop_btn = active.then(|| {
            self.kit(window, cx).opt(
                &format!("rl-stop-{}", run.id),
                if busy { "Stopping…" } else { "Stop" },
                Btn::Danger,
                Some("icons/stop.svg"),
                busy.then_some("Stopping run"),
                move |this, _, cx| this.rl_stop_run(stop_id.clone(), cx),
            )
        });

        let mean_str = run.mean_return.map_or_else(|| "–".into(), |v| format!("{v:.2}"));
        let best_str = run.best_return.map_or_else(|| "–".into(), |v| format!("{v:.2}"));

        vstack(space::S_3)
            .p(px(space::S_3))
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .border_color(t.line_default)
            .child(
                hwrap(space::S_2)
                    .child(text(ty::BASE, t.text_primary).med().child(run.name.clone()))
                    .child(badge(t, run.status.label(), run_status_tone(run.status)))
                    .child(badge(t, run.phase.label(), Tone::Neutral))
                    .child(badge(t, run.base_model_kind.label(), base_kind_tone(run.base_model_kind)))
                    .child(sm(t.text_secondary, run.base_model_name.clone()))
                    .child(div().flex_1())
                    .children(stop_btn),
            )
            .when_some(run.phase_detail.clone(), |d, detail| d.child(xs(t.text_secondary, detail).wrap()))
            .when_some(run.transfer.as_ref(), |d, xfer| {
                let summary = format!(
                    "Transfer ({}): {}/{} tensors{}",
                    xfer.source_task,
                    xfer.loaded_tensors,
                    xfer.total_tensors,
                    xfer.note.as_ref().map_or(String::new(), |n| format!(" · {n}")),
                );
                d.child(xs(t.text_tertiary, summary).wrap())
            })
            .child(
                vstack(space::S_1)
                    .child(
                        hstack(space::S_3)
                            .justify_between()
                            .child(sm_tnum(
                                t.text_secondary,
                                format!("Iteration {} / {}", run.iteration, run.total_iterations),
                            ))
                            .child(sm_tnum(
                                t.text_primary,
                                format!("Mean return {mean_str} · Best {best_str}"),
                            )),
                    )
                    .child(progress(t, ratio, t.accent_fill(), 5.)),
            )
            .when(!run.env_scores.is_empty(), |d| {
                d.child(hwrap(space::S_2).children(run.env_scores.iter().map(|sc| {
                    hstack(space::S_1_5)
                        .px(px(space::S_2))
                        .py(px(space::S_1))
                        .rounded(px(radius::SM))
                        .bg(t.bg_panel)
                        .border_1()
                        .border_color(t.line_subtle)
                        .child(xs(t.text_secondary, sc.env_name.clone()))
                        .child(xs_tnum(t.text_primary, format!("{:.2}", sc.mean_return)).med())
                })))
            })
            .when_some(run.error.clone(), |d, err| d.child(xs(t.danger_text, err).wrap()))
            .into_any_element()
    }
}
