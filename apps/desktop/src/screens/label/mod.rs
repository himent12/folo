//! Agent labeling screens: job list (`list.rs`), job detail (`page.rs`), image review workspace
//! (`review.rs`, `notices.rs`, `filmstrip.rs`, `stage.rs`, `box_rail.rs`), agent runner rail
//! (`agent_panel.rs`), and inline forms (`forms.rs`).

mod agent_panel;
mod box_rail;
mod filmstrip;
mod forms;
mod list;
mod notices;
mod page;
mod review;
mod stage;

#[cfg(test)]
pub(crate) use filmstrip::filmstrip_max_tiles;

use folo_ui::{AnyElement, Context, Div, IntoElement, Styled, Window, div, px};

use crate::api::*;
use crate::app::FoloApp;
pub(super) use crate::screens::overview::kit::*;
use crate::theme::{Theme, radius};
use crate::ui::*;

pub(super) fn cls_name(classes: &[String], cls: u32) -> String {
    class_name(classes, cls as usize)
}
pub(super) fn class_pill(t: &Theme, idx: usize, name: &str) -> Div {
    hstack(5.).h(px(22.)).px(px(8.)).rounded(px(radius::SM)).bg(t.bg_active).pair(
        div().size(px(7.)).rounded(px(2.)).bg(t.class(idx as u32)),
        xs(t.text_primary, name.to_string()),
    )
}
pub(super) fn field_sm(t: &Theme, label: &'static str, ctl: impl IntoElement) -> Div {
    vstack(4.).pair(sm(t.text_secondary, label).med(), ctl)
}
pub(super) fn field_xs(t: &Theme, label: &'static str, ctl: impl IntoElement) -> Div {
    vstack(4.).pair(xs(t.text_secondary, label).med(), ctl)
}

pub(super) fn job_status(job: &LabelJob) -> (&'static str, Tone, StatusKind) {
    match job.status {
        LabelJobStatus::Running => ("Labeling", Tone::Accent, StatusKind::Running),
        LabelJobStatus::Stopping => ("Stopping", Tone::Warning, StatusKind::Running),
        LabelJobStatus::Idle if job.run.as_ref().is_some_and(|r| r.outcome == Some(LabelOutcome::Failed)) => {
            ("Failed", Tone::Danger, StatusKind::Failed)
        }
        LabelJobStatus::Idle if job.counts.images > 0 && job.counts.labeled >= job.counts.images => {
            ("Labeled", Tone::Success, StatusKind::Completed)
        }
        LabelJobStatus::Idle => ("Idle", Tone::Neutral, StatusKind::Stopped),
    }
}

pub(super) fn run_agent_summary(run: &LabelRun, agents: Option<&[LabelAgent]>) -> String {
    let model = match (&run.model, agents) {
        (Some(id), Some(list)) => list
            .iter()
            .find(|a| a.id == run.agent)
            .and_then(|a| a.models.iter().find(|m| m.id == *id))
            .map_or_else(|| id.clone(), |m| m.label.clone()),
        (Some(id), None) => id.clone(),
        (None, _) => "default".into(),
    };
    format!("{} · {model}", run.agent.display_name())
}

pub(super) fn format_usage(u: &LabelUsage) -> String {
    let mut parts = vec![
        counted(u.calls, "call", "calls"),
        format!("{} in / {} out tok", int(u.input_tokens), int(u.output_tokens)),
    ];
    if let Some(c) = u.cost_usd.filter(|v| v.is_finite() && *v >= 0.0) {
        parts.push(format!("${c:.3}"));
    }
    parts.join(" · ")
}

pub(super) fn unlabeled_count(job: &LabelJob) -> u64 {
    job.counts.pending + job.counts.failed
}

// Both the labeling rail and the RL environment generator use the server's agent catalog.
impl ScreenUi<'_, '_, '_, '_> {
    /// Keep each agent's default effort paired with its id until the menu is used.
    pub(in crate::screens) fn agent_select(
        &mut self,
        key: &'static str,
        agents: &[LabelAgent],
        current: Option<&LabelAgent>,
        missing: &'static str,
        set: impl Fn(&mut FoloApp, LabelAgentId, LabelEffort) + 'static,
    ) -> AnyElement {
        let options: SelOpts =
            agents.iter().map(|a| (a.name.clone().into(), (!a.available).then(|| missing.into()))).collect();
        let index = current.and_then(|s| agents.iter().position(|a| a.id == s.id)).unwrap_or(0);
        let label = options.get(index).map(|(l, _)| l.clone()).unwrap_or_else(|| "Agent".into());
        let choices: Vec<_> = agents.iter().map(|a| (a.id, a.default_effort)).collect();
        self.select(key, label, options, index, move |app, i, cx| {
            if let Some(&(id, effort)) = choices.get(i) {
                set(app, id, effort);
                cx.notify();
            }
        })
    }

    /// The default model occupies the first slot on both agent forms.
    pub(in crate::screens) fn agent_model(
        &mut self,
        key: &'static str,
        agent: &LabelAgent,
        index: usize,
        set: impl Fn(&mut FoloApp, usize) + 'static,
    ) -> AnyElement {
        let default = agent
            .default_model
            .as_ref()
            .map_or_else(|| "Default".into(), |d| format!("Default ({d})").into());
        let mut options: SelOpts = Vec::with_capacity(agent.models.len() + 1);
        options.push((default, None));
        options.extend(agent.models.iter().map(|m| (m.label.clone().into(), None)));
        let index = index.min(options.len() - 1);
        self.select(key, options[index].0.clone(), options, index, move |app, i, cx| {
            set(app, i);
            cx.notify();
        })
    }

    /// Choose the reasoning effort, preserving each screen's fallback for an unknown value.
    pub(in crate::screens) fn agent_effort(
        &mut self,
        key: &str,
        current: LabelEffort,
        fallback: usize,
        set: impl Fn(&mut FoloApp, LabelEffort) + 'static,
    ) -> S {
        let choices = [LabelEffort::Low, LabelEffort::Medium, LabelEffort::High];
        let selected = choices.iter().position(|&v| v == current).unwrap_or(fallback);
        self.seg(key, &["Low", "Medium", "High"], selected, move |app, i, cx| {
            set(app, choices[i.min(2)]);
            cx.notify();
        })
    }
}

impl FoloApp {
    pub(super) fn label_jobs_error(&self) -> Option<ApiError> {
        self.label
            .jobs
            .error()
            .or_else(|| self.label.jobs.ready().is_none().then(|| self.label_blocked_error()).flatten())
            .cloned()
    }

    pub(super) fn label_unsupported_frame(
        &self,
        t: &Theme,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.unsupported_frame(
            t,
            "Labeling",
            "label-settings",
            "This server has no agent labeling",
            "Agent labeling needs a real folo serve (not folo serve --mock), or the built-in demo. Start folo serve without --mock or switch data source in Settings.",
            window,
            cx,
        )
    }
}
