//! Right rail of the Agent Labeling job screen: agent/model/effort selection, live run progress,
//! last run outcome & token usage, job classes/instructions, and live job logs.

use crate::screens::kit::prelude::*;

use super::{
    agent_unavailable_reason, class_pill, field_xs, format_usage, panel_col, passing_anchor,
    run_agent_summary, unlabeled_count,
};
use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::store::Load;
use crate::theme::{Theme, radius};
use crate::ui::*;

impl FoloApp {
    pub(super) fn label_agent_rail(
        &self,
        t: &Theme,
        job: &LabelJob,
        stacked: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let agent = self.label_agent_card(t, job, stacked, window, cx);
        let details =
            vstack(12.).pair(self.label_info_card(t, job), self.label_logs_card(t, &job.id, window, cx));
        if stacked {
            super::row(16.).items_start().pair(flex_cell(agent), details.grow())
        } else {
            vstack(12.).pair(agent, details)
        }
        .into_any_element()
    }

    fn label_agent_card(
        &self,
        t: &Theme,
        job: &LabelJob,
        stacked: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let agents = self.label.agents.ready().map(Vec::as_slice);
        let section = if job.status.is_active()
            && let Some(run) = &job.run
        {
            let ratio = if run.total > 0 {
                ((run.done + run.failed) as f32 / run.total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let stopping = job.status == LabelJobStatus::Stopping || self.label.busy.contains(&job.id);
            let jid = job.id.clone();
            let stop_btn = self.kit(window, cx).opt(
                "label-stop",
                if stopping { "Stopping…" } else { "Stop labeling" },
                Btn::Danger,
                (!stopping).then_some("icons/square.svg"),
                stopping.then_some("Stopping run"),
                move |this, _, cx| this.stop_label_run(&jid, cx),
            );
            vstack(10.)
                .p(px(14.))
                .child(
                    div()
                        .row()
                        .justify_between()
                        .child(
                            sm_tnum(
                                t.text_primary,
                                format!("{} of {} labeled", int(run.done), int(run.total)),
                            )
                            .med(),
                        )
                        .child_if(run.failed > 0, || {
                            xs_tnum(t.danger_text, format!("{} failed", int(run.failed)))
                        }),
                )
                .child(progress(t, ratio, t.accent_fill(), 4.))
                .child(xs(
                    t.text_secondary,
                    format!("{} · {} effort", run_agent_summary(run, agents), run.effort.as_str()),
                ))
                .child(stop_btn)
        } else {
            let selected_agent = agents.and_then(|list| {
                self.label
                    .agent_id
                    .and_then(|id| list.iter().find(|a| a.id == id))
                    .or_else(|| list.iter().find(|a| a.available))
                    .or_else(|| list.first())
            });
            let to_label = unlabeled_count(job);
            let scope =
                if to_label == 0 && job.counts.images > 0 { LabelScope::All } else { self.label.scope };
            let why_disabled = (job.counts.images == 0)
                .then_some("Add images to this job first")
                .or_else(|| agent_unavailable_reason(agents, selected_agent, "Checking installed agents…"))
                .or(self.label.starting.then_some("Starting agent run…"));
            let start_label: SharedString = if self.label.starting {
                "Starting…".into()
            } else if scope == LabelScope::All {
                format!("Label all {} again", counted(job.counts.images, "image", "images")).into()
            } else {
                format!("Label {}", counted(to_label, "image", "images")).into()
            };
            let mut ui = self.kit(window, cx);
            let jid = job.id.clone();
            let start_btn = ui.opt(
                "label-start",
                start_label,
                if why_disabled.is_none() && scope == LabelScope::All {
                    Btn::Secondary
                } else {
                    Btn::Primary
                },
                "icons/sparkles.svg",
                why_disabled,
                move |this, _, cx| this.start_label_run(&jid, scope, cx),
            );
            let mut run_col = vstack(10.).p(px(14.));
            if let Some(run) = &job.run
                && run.outcome == Some(LabelOutcome::Failed)
            {
                run_col = run_col.child(
                    vstack(4.)
                        .p(px(10.))
                        .rounded(px(radius::MD))
                        .bg(t.danger_muted)
                        .child(sm(t.danger_text, format!("{} stopped", run.agent.display_name())).med())
                        .child_some(run.error.clone(), |e| xs(t.danger_text, e).wrap())
                        .child_some(run.hint.clone(), |h| xs(t.text_secondary, h).wrap()),
                );
            }
            if let Some(list) = agents {
                let agent_sel =
                    ui.agent_select("label-agent", list, selected_agent, "missing", |app, id, effort| {
                        app.label.agent_id = Some(id);
                        app.label.model_idx = 0;
                        app.label.effort = effort;
                        app.label.fast = false;
                    });
                run_col = run_col.child(field_xs(t, "Agent", agent_sel));
                if let Some(a) = selected_agent {
                    if !a.available
                        && let Some(hint) = &a.hint
                    {
                        run_col = run_col.child(xs(t.warning_text, hint.clone()).whitespace_normal());
                    }
                    if !a.models.is_empty() {
                        let model_sel = ui.agent_model("label-model", a, self.label.model_idx, |app, i| {
                            app.label.model_idx = i
                        });
                        run_col = run_col.child(field_xs(t, "Model", model_sel));
                    }
                    let eff_seg = ui.agent_effort("label-effort", self.label.effort, 0, |app, value| {
                        app.label.effort = value
                    });
                    run_col = run_col.child(field_xs(t, "Reasoning effort", eff_seg));
                    let can_fast = if self.label.model_idx == 0 {
                        a.fast
                    } else {
                        a.models.get(self.label.model_idx - 1).is_some_and(|m| m.fast)
                    };
                    if can_fast {
                        let fast_sw = ui.switch("label-fast", self.label.fast, |this, _, cx| {
                            this.label.fast = !this.label.fast;
                            cx.notify();
                        });
                        run_col = run_col.child(
                            hstack(8.)
                                .justify_between()
                                .pair(xs(t.text_secondary, "Fast mode").med(), fast_sw),
                        );
                    }
                    if to_label > 0 && job.counts.labeled > 0 {
                        let scope_seg = ui.seg(
                            "label-scope",
                            &["Unlabeled", "All"],
                            usize::from(self.label.scope == LabelScope::All),
                            |this, i, cx| {
                                this.label.scope =
                                    if i == 1 { LabelScope::All } else { LabelScope::Unlabeled };
                                cx.notify();
                            },
                        );
                        run_col = run_col.child(field_xs(t, "Scope", scope_seg));
                    }
                }
            } else if let Some(err) = self.label.agents.error() {
                run_col = run_col.child(xs(t.danger_text, err.message.clone()).wrap());
            } else {
                run_col = run_col.child(xs(t.text_tertiary, "Checking installed agents…"));
            }
            run_col = run_col.child(start_btn);
            if let Some(err) = &self.label.start_error {
                run_col = run_col.child(
                    div()
                        .p(px(8.))
                        .rounded(px(radius::SM))
                        .bg(t.danger_muted)
                        .child(xs(t.danger_text, err.message.clone()).wrap()),
                );
            }
            if job.usage.calls > 0 {
                run_col =
                    run_col.child(xs_tnum(t.text_tertiary, format!("Usage: {}", format_usage(&job.usage))));
            }
            run_col
        };
        let back = stacked.then(|| {
            self.kit(window, cx).sec(
                "label-jump-review",
                "Back to review",
                "icons/chevron-up.svg",
                |this, w, cx| {
                    this.page_scroll.set_offset(Default::default());
                    this.focus_key("label-jump-agent", w, cx);
                    cx.notify();
                },
            )
        });
        panel_col(t).pair(panel_header(t, "Agent").children(back), section).into_any_element()
    }

    fn label_info_card(&self, t: &Theme, job: &LabelJob) -> AnyElement {
        let empty = job.instructions.is_empty();
        let instr: SharedString = if empty {
            "No extra instructions — the agent uses class names alone.".into()
        } else {
            job.instructions.clone().into()
        };
        panel_col(t)
            .pair(
                panel_header(t, "Classes & instructions"),
                vstack(10.).p(px(14.)).pair(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(5.))
                        .children(job.classes.iter().enumerate().map(|(i, c)| class_pill(t, i, c))),
                    xs(if empty { t.text_tertiary } else { t.text_secondary }, instr).wrap(),
                ),
            )
            .into_any_element()
    }

    fn label_logs_card(
        &self,
        t: &Theme,
        job_id: &str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let empty = |msg| div().p(px(12.)).child(xs(t.text_tertiary, msg)).into_any_element();
        let logs = self.label.logs.get(job_id);
        let retry_anchor =
            passing_anchor(self, "label-logs-retry", logs.is_some_and(|l| l.error().is_some()), cx);
        let body: AnyElement = match logs {
            Some(Load::Failed(err)) => {
                let jid = job_id.to_string();
                let retry = self
                    .kit(window, cx)
                    .retry("label-logs-retry", move |this, _, cx| this.retry_label_logs(&jid, cx));
                vstack(8.)
                    .p(px(12.))
                    .pair(xs(t.danger_text, err.message.clone()).wrap(), div().row().child(retry))
                    .into_any_element()
            }
            Some(Load::Ready(list)) if list.is_empty() => empty("No log entries yet."),
            Some(Load::Ready(list)) => vstack(4.)
                .id("label-logs-scroll")
                .max_h(px(160.))
                .overflow_y_scroll()
                .track_scroll(&self.label.logs_scroll)
                .p(px(10.))
                .children(list.iter().rev().take(40).rev().map(|line| {
                    let color = match line.level {
                        LogLevel::Error => t.danger_text,
                        LogLevel::Warn => t.warning_text,
                        LogLevel::Info => t.text_secondary,
                        LogLevel::Debug => t.text_tertiary,
                    };
                    xs(color, line.message.clone()).mono().wrap()
                }))
                .into_any_element(),
            None | Some(Load::Idle | Load::Loading) => empty("Loading logs…"),
        };
        panel_col(t)
            .child(panel_header(t, "Activity log"))
            .children(retry_anchor)
            .child(body)
            .into_any_element()
    }
}
