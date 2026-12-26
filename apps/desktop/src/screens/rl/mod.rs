//! Reinforcement Learning screen: feature check, header, sub-tabs (`Studio | Runs | Policies`),
//! and shared formatting/badge helpers backed by `design/tokens.json` tokens.

mod policies;
mod runs;
mod studio;

use folo_ui::{AnyElement, Context, ParentElement, Styled, Window, div};

use crate::api::*;
use crate::app::FoloApp;
use crate::controls::{Btn, Tab};
use crate::rl::RlTab;
use crate::screens::overview::kit::*;
use crate::screens::page_header;
use crate::theme::{Theme, space, theme};
use crate::ui::*;

pub(super) fn base_kind_tone(kind: RlBaseModelKind) -> Tone {
    match kind {
        RlBaseModelKind::Detect => Tone::Info,
        RlBaseModelKind::World => Tone::Warning,
        RlBaseModelKind::Omni => Tone::Accent,
        RlBaseModelKind::OmniRl => Tone::Success,
    }
}

pub(super) fn difficulty_tone(diff: RlEnvDifficulty) -> Tone {
    match diff {
        RlEnvDifficulty::Easy => Tone::Success,
        RlEnvDifficulty::Medium => Tone::Info,
        RlEnvDifficulty::Hard => Tone::Warning,
        RlEnvDifficulty::Adversarial => Tone::Danger,
    }
}

pub(super) fn source_tone(src: RlEnvSource) -> Tone {
    match src {
        RlEnvSource::Builtin => Tone::Neutral,
        RlEnvSource::Agent => Tone::Accent,
        RlEnvSource::Custom => Tone::Info,
    }
}

pub(super) fn run_status_tone(status: RlRunStatus) -> Tone {
    match status {
        RlRunStatus::Queued => Tone::Neutral,
        RlRunStatus::Running => Tone::Accent,
        RlRunStatus::Done => Tone::Success,
        RlRunStatus::Failed => Tone::Danger,
        RlRunStatus::Stopped => Tone::Warning,
    }
}

pub(super) fn rl_action_space_summary(space: &WorldActionSpace) -> String {
    match space {
        WorldActionSpace::Discrete { names } => format!("Discrete ({})", names.len()),
        WorldActionSpace::Continuous { dim, .. } => format!("Continuous ({dim}D)"),
        WorldActionSpace::Unknown => "Unknown".into(),
    }
}

pub(super) fn rl_usage_summary(u: &LabelUsage) -> String {
    let mut parts = vec![
        counted(u.calls, "call", "calls"),
        format!("{} in / {} out tok", int(u.input_tokens), int(u.output_tokens)),
    ];
    if let Some(c) = u.cost_usd.filter(|v| v.is_finite() && *v >= 0.0) {
        parts.push(format!("${c:.3}"));
    }
    parts.join(" · ")
}

type ItemAction = fn(&mut FoloApp, String, &mut Context<FoloApp>);

impl ScreenUi<'_, '_, '_, '_> {
    /// Stop a live training run, keeping its disabled reason while the request is pending.
    pub(in crate::screens) fn stop_run_btn(
        &mut self,
        prefix: &str,
        id: &str,
        busy: bool,
        stop: ItemAction,
    ) -> S {
        let id = id.to_owned();
        self.opt(
            &format!("{prefix}-{id}"),
            if busy { "Stopping…" } else { "Stop" },
            Btn::Danger,
            "icons/stop.svg",
            busy.then_some("Stopping run"),
            move |app, _, cx| stop(app, id.clone(), cx),
        )
    }

    /// Remove a finished run, a policy or a generated environment.
    pub(in crate::screens) fn delete_btn(
        &mut self,
        prefix: &str,
        id: &str,
        busy: bool,
        reason: &'static str,
        delete: ItemAction,
    ) -> S {
        let id = id.to_owned();
        self.opt(
            &format!("{prefix}-{id}"),
            if busy { "Deleting…" } else { "Delete" },
            Btn::Secondary,
            "icons/trash-2.svg",
            busy.then_some(reason),
            move |app, _, cx| delete(app, id.clone(), cx),
        )
    }
}

impl FoloApp {
    /// Root Reinforcement Learning screen (`Route::Rl`).
    pub fn rl_screen(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_rl(cx);

        if self.store.system.ready().is_some() && !self.rl_on() {
            return self.rl_unsupported_frame(&t, window, cx);
        }
        if let Some(err) = self.store.system.error().cloned()
            && self.rl.base_models.ready().is_none()
            && self.rl.envs.ready().is_none()
        {
            let header =
                page_header(&t, "RL", "Agent-generated environments and reinforcement learning", vec![]);
            let body = self.error_panel(&err, "rl-retry", window, cx);
            return self.page_frame(&t, header, body, cx);
        }

        let env_count = self.rl.envs.ready().map(|l| l.len().to_string());
        let run_count = self.rl.runs.ready().map(|l| l.len().to_string());
        let policy_count = self.rl.policies.ready().map(|l| l.len().to_string());

        let tab_bar = self.kit(window, cx).tabs(
            "rl-tabs",
            vec![
                Tab::new("Studio", env_count),
                Tab::new("Runs", run_count),
                Tab::new("Policies", policy_count),
            ],
            self.rl.tab.index(),
            |this, idx, cx| this.rl_set_tab(RlTab::from_index(idx), cx),
        );

        let subtitle = match self.rl.tab {
            RlTab::Studio => {
                "Pick any base model, synthesize curriculum RL environments with coding agents, and train."
            }
            RlTab::Runs => {
                "Inspect active and completed RL runs, transfer summaries, and per-environment returns."
            }
            RlTab::Policies => "Manage saved RL policies and launch follow-up refinement runs.",
        };

        let header = page_header(&t, "RL", subtitle, vec![]);
        let tab_content = match self.rl.tab {
            RlTab::Studio => self.rl_studio_tab(&t, window, cx),
            RlTab::Runs => self.rl_runs_tab(&t, window, cx),
            RlTab::Policies => self.rl_policies_tab(&t, window, cx),
        };

        let body = vstack(space::S_4).pair(div().w_full().rule_b(&t).child(tab_bar), tab_content);
        self.page_frame(&t, header, body, cx)
    }

    fn rl_unsupported_frame(&self, t: &Theme, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        self.unsupported_frame(
            t,
            "RL",
            "rl-settings",
            "This server does not support reinforcement learning",
            "RL requires a `folo serve` advertising the `rl` feature, or the built-in demo. Upgrade `folo serve` or switch data source in Settings.",
            window,
            cx,
        )
    }
}
