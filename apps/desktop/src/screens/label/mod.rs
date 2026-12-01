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

use folo_ui::{AnyElement, Context, Div, IntoElement, ParentElement, Styled, Window, div, px};

use crate::api::*;
use crate::app::{FoloApp, Route};
pub(super) use crate::screens::overview::kit::*;
use crate::screens::page_header;
use crate::theme::{Theme, radius};
use crate::ui::*;

pub(super) fn cls_name(classes: &[String], cls: u32) -> String {
    classes.get(cls as usize).cloned().unwrap_or_else(|| format!("class {cls}"))
}
pub(super) fn class_pill(t: &Theme, idx: usize, name: &str) -> Div {
    hstack(5.)
        .h(px(22.))
        .px(px(8.))
        .rounded(px(radius::SM))
        .bg(t.bg_active)
        .child(div().size(px(7.)).rounded(px(2.)).bg(t.class(idx as u32)))
        .child(xs(t.text_primary, name.to_string()))
}
pub(super) fn field_sm(t: &Theme, label: &'static str, ctl: impl IntoElement) -> Div {
    vstack(4.).child(sm(t.text_secondary, label).med()).child(ctl)
}
pub(super) fn field_xs(t: &Theme, label: &'static str, ctl: impl IntoElement) -> Div {
    vstack(4.).child(xs(t.text_secondary, label).med()).child(ctl)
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
        let header = page_header(t, "Labeling", "Not available on this server", vec![]);
        let settings = self
            .kit(window, cx)
            .sec("label-settings", "Connection settings", Some("icons/settings.svg"), |this, w, cx| {
                this.navigate(Route::Settings, w, cx)
            })
            .into_any_element();
        let body = empty_panel(
            t,
            "icons/lock.svg",
            "This server has no agent labeling",
            "Agent labeling needs a real folo serve (not folo serve --mock), or the built-in demo. Start folo serve without --mock or switch data source in Settings.",
            Tone::Neutral,
            Some(settings),
        );
        self.page_frame(t, header, body, cx)
    }
}
