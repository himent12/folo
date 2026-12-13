//! RL Lab keeps measured simulator rewards beside the actual replay. The learning
//! curve has its own axis and labels because imagined returns are estimates.

use std::rc::Rc;
use std::sync::Arc;

use folo_ui::{AnyElement, Context, Div, IntoElement, ParentElement, Styled, Window, div, px, relative};

use super::world_field;
use crate::api::*;
use crate::app::FoloApp;
use crate::charts::{LineChart, Series, line_chart};
use crate::controls::Btn;
use crate::screens::image_canvas;
use crate::screens::kit::*;
use crate::theme::{Theme, radius, size as tsize, ty};
use crate::ui::*;
use crate::viz::Fit;
use crate::world::rl::METRICS;

fn phase_label(phase: WorldRlPhase) -> &'static str {
    match phase {
        WorldRlPhase::Collecting => "Collecting episodes",
        WorldRlPhase::WorldTraining => "Training the world model",
        WorldRlPhase::Baseline => "Measuring baselines",
        WorldRlPhase::ActorTraining => "Training the policy",
        WorldRlPhase::Evaluating => "Testing the policy",
        WorldRlPhase::Cancelling => "Stopping",
        WorldRlPhase::Cancelled => "Stopped",
        WorldRlPhase::Completed => "Completed",
        WorldRlPhase::Failed => "Experiment failed",
        WorldRlPhase::Unknown => "Unknown phase",
    }
}

fn env_name(value: WorldRlEnvironment) -> &'static str {
    match value {
        WorldRlEnvironment::Arena => "Arena",
        WorldRlEnvironment::Breakout => "Breakout",
    }
}

impl FoloApp {
    pub(super) fn rl_tab(&mut self, t: &Theme, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        self.ensure_rl_lab(cx);
        let mut body = vstack(16.).child(self.rl_setup(t, w, cx));
        let lab = &self.world.rl;
        if let Some(error) = &lab.error {
            let retry = (lab.running() || lab.recovering())
                .then(|| self.kit(w, cx).retry("rl-retry", |app, _, cx| app.rl_poll(cx)));
            let message = if lab.recovering() {
                "Checking whether the experiment started. Retrying automatically.".to_owned()
            } else if lab.running() && error.code == "server_unreachable" {
                "Updates paused. Retrying automatically.".to_owned()
            } else {
                error.message.clone()
            };
            body = body.child(hwrap(8.).child(sm(t.danger_text, message)).children(retry));
        }
        if lab.recovering() {
            return body.into_any_element();
        }
        let Some(run) = lab.current.clone() else {
            return body.into_any_element();
        };
        let (label, tone) = if lab.example {
            ("Recorded example", Tone::Info)
        } else {
            (
                phase_label(run.phase),
                match run.phase {
                    WorldRlPhase::Completed => Tone::Success,
                    WorldRlPhase::Failed => Tone::Danger,
                    _ => Tone::Neutral,
                },
            )
        };
        let export = run.report.is_some().then(|| {
            self.kit(w, cx)
                .sec("rl-export", "Export JSON", Some("icons/download.svg"), |app, _, cx| app.rl_export(cx))
        });
        let cfg = run.config;
        body = body.child(
            hstack(8.)
                .child(badge(t, label, tone))
                .child(text(ty::LG, t.text_primary).med().child(env_name(cfg.environment)))
                .child(sm(t.text_secondary, format!("Seed {} · {} iterations", cfg.seed, cfg.iterations)))
                .child(div().grow())
                .children(export),
        );
        if let Some(report) = &run.report {
            let stage_w = (0.4 * (self.content_width(w) - 16.)).clamp(280., 480.);
            body = body.child(row(16.).child(w_fix(stage_w).child(self.rl_replay(t, report, w, cx))).child(
                vstack(16.).grow().min_w_0().child(returns(t, report)).child(self.rl_curve(t, &run, w, cx)),
            ));
        } else {
            if lab.running() {
                let iteration = if run.phase == WorldRlPhase::ActorTraining {
                    format!("{} / {} iterations", run.curve.len(), cfg.iterations)
                } else {
                    phase_label(run.phase).to_string()
                };
                body =
                    body.child(
                        vstack(8.)
                            .child(hstack(8.).justify_between().child(sm(t.text_primary, iteration)).child(
                                sm_tnum(t.text_secondary, format!("{}%", (100. * run.progress).floor())),
                            ))
                            .child(progress(t, run.progress, t.accent_line, 4.)),
                    );
            }
            if let Some(error) = &run.error {
                body = body.child(sm(t.danger_text, error.clone()));
            }
            if !run.world_losses.is_empty() {
                body = body.child(self.rl_curve(t, &run, w, cx));
            }
        }
        body.into_any_element()
    }

    fn rl_setup(&self, t: &Theme, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        if !self.rl_available() {
            return vstack(4.)
                .child(text(ty::LG, t.text_primary).med().child("Reinforcement learning"))
                .child(sm(t.text_secondary, "Explore a recorded experiment. To train your own policy, connect to a FOLO server with RL Lab enabled."))
                .into_any_element();
        }
        let lab = &self.world.rl;
        let setup = panel_col(t)
            .child(panel_header(t, "Train a policy").child(sm(t.text_secondary, "Omni · Server CPU")));
        let seed = lab.seed.clone().expect("RL Lab initializes the seed input on entry");
        let invalid = lab.seed_value(cx).is_none();
        let busy = lab.busy();
        let input = if busy {
            hstack(0.)
                .h(px(tsize::CONTROL_LG))
                .px(px(10.))
                .rounded(px(radius::MD))
                .border_1()
                .border_color(t.line_control)
                .bg(t.bg_inset)
                .child(sm_tnum(t.text_secondary, seed.read(cx).text().to_owned()))
        } else {
            text_box(t, self, seed, false, tsize::CONTROL_LG, w, cx)
        }
        .w(px(124.));
        let breakout = lab.environment == WorldRlEnvironment::Breakout;
        let disabled = [(); 4].map(|_| busy.then(|| "Wait for this experiment to finish".into()));
        let env = self.segmented_with(
            "rl-env",
            &["Arena", "Breakout"],
            usize::from(breakout),
            &disabled[..2],
            w,
            cx,
            Rc::new(|app, i, _, cx| {
                app.world.rl.environment =
                    if i == 0 { WorldRlEnvironment::Arena } else { WorldRlEnvironment::Breakout };
                cx.notify();
            }),
        );
        let iterations = self.segmented_with(
            "rl-budget",
            &["4", "8", "16", "32"],
            lab.budget,
            &disabled,
            w,
            cx,
            Rc::new(|app, i, _, cx| {
                app.world.rl.budget = i;
                cx.notify();
            }),
        );
        let mut ui = self.kit(w, cx);
        let run = if lab.running() {
            ui.opt(
                "rl-stop",
                if lab.stopping() { "Stopping…" } else { "Stop experiment" },
                Btn::Secondary,
                Some("icons/square.svg"),
                lab.stopping().then_some("Waiting for the worker to stop"),
                |app, _, cx| app.rl_cancel(cx),
            )
        } else if lab.recovering() {
            ui.dis("rl-checking", "Checking start…", Btn::Primary, None, "Looking up the original request")
        } else if busy {
            ui.dis("rl-starting", "Starting…", Btn::Primary, None, "Creating the experiment")
        } else {
            ui.opt(
                "rl-start",
                "Start experiment",
                Btn::Primary,
                Some("icons/play.svg"),
                invalid.then_some("Enter a seed from 0 to 4294967295"),
                |app, _, cx| app.rl_start(cx),
            )
        };
        let row = hwrap(16.)
            .p(px(16.))
            .items_end()
            .child(world_field(t, "Environment", env))
            .child(world_field(t, "Iterations", iterations))
            .child(world_field(t, "Seed", input))
            .child(div().grow())
            .child(run);
        let hint = if invalid {
            "Enter a seed from 0 to 4294967295."
        } else if breakout {
            "Keep the ball in play. The actor can move left, stay still or move right. Each run starts from scratch."
        } else {
            "Collect stars and avoid hazards. The actor chooses from nine moves. Each run starts from scratch."
        };
        setup
            .child(row)
            .child(
                div()
                    .px(px(16.))
                    .pb(px(12.))
                    .child(sm(if invalid { t.danger_text } else { t.text_secondary }, hint)),
            )
            .into_any_element()
    }

    fn rl_replay(&self, t: &Theme, report: &WorldRlReport, w: &mut Window, cx: &mut Context<Self>) -> Div {
        let lab = &self.world.rl;
        let count = lab.frames.len();
        let index = lab.index;
        let moves = lab.distinct_actions;
        let episode = match moves {
            0 => "Episode 1".to_owned(),
            1 => "Episode 1 · One move only".to_owned(),
            _ => format!("Episode 1 · {moves} unique moves"),
        };
        let panel = panel_col(t).child(panel_header(t, "Policy replay").child(sm(t.text_secondary, episode)));
        let (Some(image), Some(frame)) = (lab.frames.get(index), report.replay.get(index)) else {
            return panel
                .child(div().p(px(16.)).child(sm(t.text_secondary, "No replay frames were recorded.")));
        };
        let size = image.size(0);
        let mut action = frame.action.replace('_', " ");
        if let Some(first) = action.get_mut(..1) {
            first.make_ascii_uppercase();
        }
        let stage = image_canvas(
            t,
            Some(image.clone()),
            (size.width.0 as f32, size.height.0 as f32),
            vec![],
            Fit::Contain,
            false,
            false,
        );
        let slider = self.slider("rl-step", (index + 1) as f32, 1., count as f32, 1., w, cx);
        let mut ui = self.kit(w, cx);
        let previous = ui.opt(
            "rl-prev",
            "Previous",
            Btn::Secondary,
            Some("icons/chevron-left.svg"),
            (index == 0).then_some("First step"),
            |app, _, cx| {
                app.world.rl.seek(app.world.rl.index.saturating_sub(1));
                cx.notify();
            },
        );
        let end = index + 1 == count;
        let toggle = ui.opt(
            "rl-play",
            if lab.playing {
                "Pause"
            } else if end {
                "Replay"
            } else {
                "Play"
            },
            Btn::Secondary,
            Some(if lab.playing { "icons/pause.svg" } else { "icons/play.svg" }),
            (count < 2).then_some("Only one frame"),
            |app, _, cx| {
                app.world.rl.toggle_play();
                cx.notify();
            },
        );
        let next = ui.opt(
            "rl-next",
            "Next",
            Btn::Secondary,
            Some("icons/chevron-right.svg"),
            end.then_some("Final step"),
            |app, _, cx| {
                app.world.rl.seek(app.world.rl.index + 1);
                cx.notify();
            },
        );
        let reward_jump = ui.opt(
            "rl-next-reward",
            "Next reward",
            Btn::Secondary,
            None,
            lab.next_reward().is_none().then_some("No other steps with reward"),
            |app, _, cx| {
                let lab = &mut app.world.rl;
                if let Some(next) = lab.next_reward() {
                    lab.seek(next);
                    cx.notify();
                }
            },
        );
        let marks =
            hstack(1.).flex_1().min_w_0().children(report.replay.iter().enumerate().map(|(i, step)| {
                let (offset, height, color) = if step.reward > 0. {
                    (0., 8., t.success_text)
                } else if step.reward < 0. {
                    (8., 8., t.danger_text)
                } else {
                    (7., 2., t.line_strong)
                };
                div()
                    .flex_1()
                    .h(px(20.))
                    .pt(px(offset))
                    .border_b_2()
                    .border_color(if i == index { t.text_primary } else { folo_ui::transparent_black() })
                    .child(div().h(px(height)).w_full().rounded(px(1.)).bg(color))
            }));
        let readout = |name, value: String| {
            vstack(4.)
                .child(sm(t.text_secondary, name))
                .child(text(ty::MD, t.text_primary).med().tnum().child(value))
        };
        panel
            .child(div().h(px(264.)).bg(t.bg_inset).p(px(12.)).child(stage))
            .child(
                vstack(4.)
                    .p(px(16.))
                    .rule_b(t)
                    .child(
                        hstack(8.)
                            .justify_between()
                            .child(sm(t.text_secondary, "Step"))
                            .child(sm_tnum(t.text_primary, format!("{} / {count}", index + 1))),
                    )
                    .child(slider)
                    .child(hstack(12.).child(marks).child(reward_jump))
                    .child(hstack(8.).mt(px(8.)).justify_center().child(previous).child(toggle).child(next)),
            )
            .child(
                hstack(12.)
                    .p(px(16.))
                    .justify_between()
                    .child(readout("Action", action))
                    .child(readout("Reward", signed(frame.reward)))
                    .child(readout("Total", signed(report.replay[..=index].iter().map(|f| f.reward).sum())))
                    .child(readout("Done", if frame.done { "Yes" } else { "No" }.to_string())),
            )
    }

    fn rl_curve(&self, t: &Theme, run: &WorldRlExperiment, w: &Window, cx: &mut Context<Self>) -> Div {
        let metric = if run.curve.is_empty() { 4 } else { self.world.rl.metric };
        let label = METRICS[metric];
        let world = metric == 4;
        let points: Vec<_> = if world {
            run.world_losses.iter().enumerate().map(|(i, &v)| ((i + 1) as f32, v)).collect()
        } else {
            run.curve
                .iter()
                .map(|p| {
                    (
                        p.iteration as f32,
                        match metric {
                            1 => p.actor_loss,
                            2 => p.critic_loss,
                            3 => p.entropy,
                            _ => p.imagined_return,
                        },
                    )
                })
                .collect()
        };
        let disabled = METRICS.map(|name| {
            (name != METRICS[4] && run.curve.is_empty())
                .then(|| "Available after the first policy update".into())
        });
        let picker = self.select_full(
            "rl-metric",
            label.into(),
            METRICS.iter().map(|&name| (name.into(), None)).collect(),
            metric,
            &disabled,
            &[],
            true,
            w,
            cx,
            Rc::new(|app, i, _, cx| {
                app.world.rl.metric = i;
                cx.notify();
            }),
        );
        let latest = points.last().map_or_else(|| "–".to_string(), |p| format!("{:.4}", p.1));
        let mut chart = LineChart::new(
            "rl-learning",
            vec![Series::new(label, t.chart_series[0], Arc::new(points)).width(1.75)],
        );
        // A finished report must show its final point immediately, even when the
        // preceding poll was still animating a shorter series.
        chart.ease_key = crate::charts::ease_key(&run.id) ^ u64::from(run.phase.is_terminal());
        if run.phase.is_terminal()
            && let Some(&(x, y)) = chart.series[0].points.last()
        {
            chart.dots.push((x, y, t.chart_series[0]));
        }
        chart.x_int = true;
        chart.x_fmt = |x| format!("{x:.0}");
        chart.value_fmt = Some(|y| format!("{y:.4}"));
        chart.x_name = if world { "Update" } else { "Iteration" };
        chart.height = 156.;
        chart.y_ticks = 4;
        let note = match metric {
            0 => "Model estimate with a curiosity bonus and critic values.",
            1 => "The objective used to update the policy.",
            2 => "Error in the critic’s return predictions.",
            3 => "Higher entropy means less predictable actions.",
            _ => "Error in the world model’s predictions.",
        };
        let steps = run.report.as_ref().map(|r| {
            sm_tnum(
                t.text_secondary,
                format!(
                    "{} world · {} actor · {} critic updates",
                    r.world_steps, r.actor_steps, r.critic_steps
                ),
            )
        });
        panel_col(t).child(panel_header(t, "Learning curve").child(w_fix(168.).child(picker))).child(
            vstack(8.)
                .p(px(16.))
                .child(legend_value(t, label, t.chart_series[0], false, Some(latest)))
                .child(line_chart(t, chart))
                .child(hwrap(8.).justify_between().child(sm(t.text_secondary, note).wrap()).children(steps)),
        )
    }
}

fn signed(x: f32) -> String {
    if x > 0. { format!("+{x:.3}") } else { format!("{x:.3}") }
}

fn returns(t: &Theme, r: &WorldRlReport) -> Div {
    let rows = [
        ("Trained policy", r.trained_return),
        ("Before training", r.baseline_return),
        ("Random", r.random_return),
    ];
    let delta = r.trained_return - r.baseline_return;
    let tone = if delta > 0. {
        Tone::Success
    } else if delta < 0. {
        Tone::Warning
    } else {
        Tone::Neutral
    };
    let min = rows.iter().map(|p| p.1).fold(0_f32, f32::min);
    let max = rows.iter().map(|p| p.1).fold(0_f32, f32::max);
    let scale = |x: f32| if max == min { 0. } else { (x - min) / (max - min) };
    let zero = scale(0.);
    let bars = rows.into_iter().enumerate().map(|(i, (name, value))| {
        let ink = if i == 0 { t.text_primary } else { t.text_secondary };
        let fill = if i == 0 { t.chart_series[0] } else { t.text_tertiary };
        hstack(8.)
            .child(w_fix(104.).child(text(ty::BASE, ink).child(name)))
            .child(
                div()
                    .grow()
                    .relative()
                    .h(px(8.))
                    .rounded(px(radius::SM))
                    .bg(t.bg_active)
                    .child(
                        div()
                            .absolute()
                            .left(relative(zero.min(scale(value))))
                            .top_0()
                            .h_full()
                            .w(relative((scale(value) - zero).abs()))
                            .rounded(px(radius::SM))
                            .bg(fill),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(relative(zero))
                            .top(px(-2.))
                            .h(px(12.))
                            .w(px(1.))
                            .bg(t.line_strong),
                    ),
            )
            .child(r_cell(72., text(ty::BASE, ink).tnum().child(signed(value))))
    });
    panel_col(t)
        .child(panel_header(t, "Simulator returns").child(badge(
            t,
            if delta == 0. { "No change".to_owned() } else { format!("{} vs. start", signed(delta)) },
            tone,
        )))
        .child(vstack(12.).p(px(16.)).children(bars).child(sm(
            t.text_secondary,
            format!(
                "Mean total reward from the same {} unseen starts, up to {} steps each. Higher is better.",
                r.episodes, r.max_steps
            ),
        ).wrap()))
}
