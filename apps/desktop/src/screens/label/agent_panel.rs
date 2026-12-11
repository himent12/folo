//! Right rail of the Agent Labeling job screen: agent/model/effort selection, live run progress,
//! last run outcome & token usage, job classes/instructions, and live job logs.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{
    ScreenDivExt, SelOpts, class_pill, field_xs, format_usage, hstack, panel_col, run_agent_summary, sm,
    sm_tnum, unlabeled_count, vstack, xs, xs_tnum,
};
use crate::api::*;
use crate::app::FoloApp;
use crate::controls::Btn;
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
        let details = vstack(12.).child(self.label_info_card(t, job)).child(self.label_logs_card(t, &job.id));
        if stacked {
            super::row(16.).items_start().child(div().grow().child(agent)).child(details.grow())
        } else {
            vstack(12.).child(agent).child(details)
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
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            sm_tnum(
                                t.text_primary,
                                format!("{} of {} labeled", int(run.done), int(run.total)),
                            )
                            .med(),
                        )
                        .when(run.failed > 0, |d| {
                            d.child(xs_tnum(t.danger_text, format!("{} failed", int(run.failed))))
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
            let why_disabled = if job.counts.images == 0 {
                Some("Add images to this job first")
            } else if agents.is_none() {
                Some("Checking installed agents…")
            } else if !selected_agent.is_some_and(|a| a.available) {
                Some("Install Claude Code, Codex, or Antigravity on the server")
            } else if self.label.starting {
                Some("Starting agent run…")
            } else {
                None
            };
            let start_label: SharedString = if self.label.starting {
                "Starting…".into()
            } else if scope == LabelScope::All {
                format!("Label all {} again", counted(job.counts.images, "image", "images")).into()
            } else {
                format!("Label {}", counted(to_label, "image", "images")).into()
            };
            let mut ui = self.kit(window, cx);
            let start_btn = match why_disabled {
                Some(why) => {
                    ui.dis("label-start", start_label, Btn::Primary, Some("icons/sparkles.svg"), why)
                }
                None => {
                    let jid = job.id.clone();
                    ui.btn(
                        "label-start",
                        start_label,
                        if scope == LabelScope::All { Btn::Secondary } else { Btn::Primary },
                        Some("icons/sparkles.svg"),
                        move |this, _, cx| this.start_label_run(&jid, scope, cx),
                    )
                }
            };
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
                        .when_some(run.error.clone(), |d, e| d.child(xs(t.danger_text, e).wrap()))
                        .when_some(run.hint.clone(), |d, h| d.child(xs(t.text_secondary, h).wrap())),
                );
            }
            if let Some(list) = agents {
                let opts: SelOpts = list
                    .iter()
                    .map(|a| (a.name.clone().into(), (!a.available).then(|| "missing".into())))
                    .collect();
                let sel_idx =
                    selected_agent.and_then(|s| list.iter().position(|a| a.id == s.id)).unwrap_or(0);
                let cur_label = opts.get(sel_idx).map(|(l, _)| l.clone()).unwrap_or_else(|| "Agent".into());
                let agent_ids: Vec<(LabelAgentId, LabelEffort)> =
                    list.iter().map(|a| (a.id, a.default_effort)).collect();
                let agent_sel = ui.select("label-agent", cur_label, opts, sel_idx, move |this, i, cx| {
                    if let Some(&(id, eff)) = agent_ids.get(i) {
                        this.label.agent_id = Some(id);
                        this.label.model_idx = 0;
                        this.label.effort = eff;
                        this.label.fast = false;
                        cx.notify();
                    }
                });
                run_col = run_col.child(field_xs(t, "Agent", agent_sel));
                if let Some(a) = selected_agent {
                    if !a.available
                        && let Some(hint) = &a.hint
                    {
                        run_col = run_col.child(xs(t.warning_text, hint.clone()).whitespace_normal());
                    }
                    if !a.models.is_empty() {
                        let mut m_opts: SelOpts = vec![(
                            a.default_model
                                .as_ref()
                                .map_or_else(|| "Default".into(), |d| format!("Default ({d})").into()),
                            None,
                        )];
                        m_opts.extend(a.models.iter().map(|m| (m.label.clone().into(), None)));
                        let cur_m = self.label.model_idx.min(m_opts.len() - 1);
                        let cur_m_label =
                            m_opts.get(cur_m).map(|(l, _)| l.clone()).unwrap_or_else(|| "Default".into());
                        let model_sel =
                            ui.select("label-model", cur_m_label, m_opts, cur_m, |this, i, cx| {
                                this.label.model_idx = i;
                                cx.notify();
                            });
                        run_col = run_col.child(field_xs(t, "Model", model_sel));
                    }
                    let efforts = [LabelEffort::Low, LabelEffort::Medium, LabelEffort::High];
                    let eff_idx = efforts.iter().position(|e| *e == self.label.effort).unwrap_or(0);
                    let eff_seg =
                        ui.seg("label-effort", &["Low", "Medium", "High"], eff_idx, move |this, i, cx| {
                            this.label.effort = efforts[i.min(2)];
                            cx.notify();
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
                                .child(xs(t.text_secondary, "Fast mode").med())
                                .child(fast_sw),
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
                Some("icons/chevron-up.svg"),
                |this, w, cx| {
                    this.page_scroll.set_offset(Default::default());
                    this.focus_key("label-jump-agent", w, cx);
                    cx.notify();
                },
            )
        });
        panel_col(t).child(panel_header(t, "Agent").children(back)).child(section).into_any_element()
    }

    fn label_info_card(&self, t: &Theme, job: &LabelJob) -> AnyElement {
        let empty = job.instructions.is_empty();
        let instr: SharedString = if empty {
            "No extra instructions — the agent uses class names alone.".into()
        } else {
            job.instructions.clone().into()
        };
        panel_col(t)
            .child(panel_header(t, "Classes & instructions"))
            .child(
                vstack(10.)
                    .p(px(14.))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(5.))
                            .children(job.classes.iter().enumerate().map(|(i, c)| class_pill(t, i, c))),
                    )
                    .child(xs(if empty { t.text_tertiary } else { t.text_secondary }, instr).wrap()),
            )
            .into_any_element()
    }

    fn label_logs_card(&self, t: &Theme, job_id: &str) -> AnyElement {
        let body: AnyElement = match self.label.logs.get(job_id).and_then(|l| l.ready()) {
            None => div().p(px(12.)).child(xs(t.text_tertiary, "Loading logs…")).into_any_element(),
            Some(list) if list.is_empty() => {
                div().p(px(12.)).child(xs(t.text_tertiary, "No log entries yet.")).into_any_element()
            }
            Some(list) => vstack(4.)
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
                    xs(color, line.message.clone()).font_family(crate::theme::MONO).wrap()
                }))
                .into_any_element(),
        };
        panel_col(t).child(panel_header(t, "Activity log")).child(body).into_any_element()
    }
}
