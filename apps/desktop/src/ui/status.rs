//! Tones, status glyphs, badges, tags, and table progress cells.

use std::time::Duration;

use folo_ui::{
    Animation, AnimationExt, AnyElement, Div, FontWeight, Hsla, IntoElement, ParentElement, SharedString,
    Styled, div, px,
};

use super::motion::reduce_motion;
use super::surface::progress;
use super::text::{StyledExt, icon, text};
use super::ui_ext::LayoutExt;
use crate::api::{BenchEntryStatus, BenchLoopStatus, CloudInstanceStatus, Label, Run, RunExt, RunStatus};
use crate::theme::{Theme, radius, ty};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tone {
    Neutral,
    Accent,
    Success,
    Warning,
    Danger,
    Info,
}

impl Tone {
    pub fn colors(self, t: &Theme) -> (Hsla, Hsla, Hsla) {
        match self {
            Tone::Neutral => (t.bg_active, t.text_secondary, t.text_tertiary),
            Tone::Accent => (t.accent_muted, t.accent_text, t.accent_fill()),
            Tone::Success => (t.success_muted, t.success_text, t.success_solid),
            Tone::Warning => (t.warning_muted, t.warning_text, t.warning_solid),
            Tone::Danger => (t.danger_muted, t.danger_text, t.danger_solid),
            Tone::Info => (t.info_muted, t.info_text, t.info_solid),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StatusKind {
    Queued,
    Running,
    Stopping,
    Completed,
    Failed,
    Stopped,
}

impl StatusKind {
    pub fn of_run(s: RunStatus) -> Self {
        match s {
            RunStatus::Queued => Self::Queued,
            RunStatus::Running => Self::Running,
            RunStatus::Stopping => Self::Stopping,
            RunStatus::Completed => Self::Completed,
            RunStatus::Failed => Self::Failed,
            RunStatus::Stopped => Self::Stopped,
        }
    }

    pub fn of_entry(s: BenchEntryStatus) -> Self {
        match s {
            BenchEntryStatus::Queued => Self::Queued,
            BenchEntryStatus::Running => Self::Running,
            BenchEntryStatus::Stopping => Self::Stopping,
            BenchEntryStatus::Done => Self::Completed,
            BenchEntryStatus::Failed => Self::Failed,
            BenchEntryStatus::Stopped => Self::Stopped,
        }
    }

    pub fn of_loop(s: BenchLoopStatus) -> Self {
        match s {
            BenchLoopStatus::Running => Self::Running,
            BenchLoopStatus::Stopping => Self::Stopping,
            BenchLoopStatus::Done => Self::Completed,
            BenchLoopStatus::Failed => Self::Failed,
            BenchLoopStatus::Stopped => Self::Stopped,
        }
    }

    pub fn of_instance(s: CloudInstanceStatus) -> Self {
        match s {
            CloudInstanceStatus::Running => Self::Running,
            CloudInstanceStatus::Terminating => Self::Stopping,
            CloudInstanceStatus::Terminated => Self::Stopped,
            CloudInstanceStatus::Lost => Self::Failed,
            CloudInstanceStatus::Launching | CloudInstanceStatus::Starting | CloudInstanceStatus::Unknown => {
                Self::Queued
            }
        }
    }

    pub fn tone(self) -> Tone {
        match self {
            Self::Queued | Self::Stopped => Tone::Neutral,
            Self::Running => Tone::Accent,
            Self::Stopping => Tone::Warning,
            Self::Completed => Tone::Success,
            Self::Failed => Tone::Danger,
        }
    }

    pub fn hue(self, t: &Theme) -> Hsla {
        match self {
            Self::Queued => t.text_secondary,
            Self::Stopped => t.text_tertiary,
            k => k.tone().colors(t).2,
        }
    }

    pub fn ink(self, t: &Theme) -> Hsla {
        match self {
            Self::Queued | Self::Stopped => t.text_secondary,
            _ => t.text_primary,
        }
    }
}

pub fn dot(color: Hsla, size: f32, live: bool, id: impl Into<SharedString>) -> AnyElement {
    breathe(div().size(px(size)).flex_none().rounded_full().bg(color), live, id)
}

fn breathe(el: Div, live: bool, id: impl Into<SharedString>) -> AnyElement {
    if !live || reduce_motion() {
        return el.into_any_element();
    }
    el.with_opacity_animation(
        folo_ui::ElementId::Name(format!("breathe-{}", id.into()).into()),
        Animation::new(Duration::from_millis(2400)).repeat(),
        |p| 0.7 + 0.3 * (p * std::f32::consts::TAU).cos(),
    )
    .into_any_element()
}

pub fn status_mark(kind: StatusKind, color: Hsla, id: impl Into<SharedString>) -> AnyElement {
    let mark = match kind {
        StatusKind::Queued => {
            div().size(px(6.)).rounded_full().border_1().border_color(color).into_any_element()
        }
        StatusKind::Running => div()
            .size(px(8.))
            .rounded_full()
            .border_1()
            .border_color(color)
            .center()
            .child(breathe(div().size(px(4.)).rounded_full().bg(color), true, id))
            .into_any_element(),
        StatusKind::Stopping => div().size(px(6.)).rounded_full().bg(color).into_any_element(),
        StatusKind::Completed => icon("icons/status-check.svg", 8., color).into_any_element(),
        StatusKind::Failed => icon("icons/status-cross.svg", 8., color).into_any_element(),
        StatusKind::Stopped => div().size(px(6.)).rounded(px(1.5)).bg(color).into_any_element(),
    };
    div().size(px(8.)).flex_none().center().child(mark).into_any_element()
}

pub fn status_cell(
    t: &Theme,
    kind: StatusKind,
    word: impl Into<SharedString>,
    id: impl Into<SharedString>,
) -> Div {
    div()
        .row()
        .gap(px(6.))
        .min_w_0()
        .child(status_mark(kind, kind.hue(t), id))
        .child(text(ty::SM, kind.ink(t)).whitespace_nowrap().child(word.into()))
}

fn pill_text(t: &Theme, tone: Tone, r: f32) -> (Div, Hsla) {
    let (bg, fg, _) = tone.colors(t);
    let el = text(ty::SM, fg)
        .font_weight(FontWeight::MEDIUM)
        .h(px(20.))
        .row()
        .flex_none()
        .rounded(px(r))
        .bg(bg)
        .whitespace_nowrap();
    (el, fg)
}

pub fn status_badge_of(
    t: &Theme,
    kind: StatusKind,
    word: impl Into<SharedString>,
    id: impl Into<SharedString>,
) -> Div {
    let (el, fg) = pill_text(t, kind.tone(), radius::SM);
    el.pl(px(6.)).pr(px(8.)).gap(px(6.)).child(status_mark(kind, fg, id)).child(word.into())
}

pub fn e2e_tag(t: &Theme, id: impl Into<SharedString>) -> folo_ui::Stateful<Div> {
    use folo_ui::{InteractiveElement, StatefulInteractiveElement};
    div()
        .id(id.into())
        .tooltip(crate::controls::tip(crate::app::FoloApp::E2E_HELP, None))
        .flex_none()
        .px(px(4.))
        .rounded(px(radius::XS))
        .bg(t.bg_active)
        .child(text(ty::SM, t.text_secondary).child("e2e"))
}

pub fn badge(t: &Theme, label: impl Into<SharedString>, tone: Tone) -> Div {
    pill_text(t, tone, radius::XS).0.px(px(6.)).gap(px(5.)).child(label.into())
}

pub fn badge_icon(t: &Theme, mark: &'static str, label: impl Into<SharedString>, tone: Tone) -> Div {
    let (bg, fg, _) = tone.colors(t);
    div()
        .h(px(20.))
        .px(px(6.))
        .row()
        .flex_none()
        .gap(px(5.))
        .rounded(px(radius::XS))
        .bg(bg)
        .child(icon(mark, 12., fg))
        .child(text(ty::SM, fg).font_weight(FontWeight::MEDIUM).whitespace_nowrap().child(label.into()))
}

pub fn status_label(r: &Run) -> &'static str {
    r.cloud_pending().map_or(r.status.label(), |c| c.phase.label())
}

pub fn status_dot(t: &Theme, r: &Run, id: &str) -> Div {
    status_cell(t, StatusKind::of_run(r.status), status_label(r), format!("sd-{id}"))
}

pub fn status_badge(t: &Theme, r: &Run, id: &str) -> Div {
    status_badge_of(t, StatusKind::of_run(r.status), status_label(r), format!("badge-{id}"))
}

pub fn progress_cell(t: &Theme, frac: f32, done: u32, total: u32, live: bool, rail: bool, num_w: f32) -> Div {
    let bar = if rail {
        div().flex_1().min_w_0().child(progress(
            t,
            frac,
            if live { t.accent_fill() } else { t.text_tertiary },
            2.,
        ))
    } else {
        div().flex_1()
    };
    div().row().gap(px(8.)).child(bar).child(
        text(ty::SM, t.text_secondary)
            .tnum()
            .w(px(num_w))
            .flex_none()
            .whitespace_nowrap()
            .text_right()
            .child(format!("{done} / {total}")),
    )
}

pub fn run_progress_cell(t: &Theme, r: &Run, rail: bool, num_w: f32) -> Div {
    progress_cell(t, r.progress(), r.epoch, r.epochs, r.status == RunStatus::Running, rail, num_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_state_has_its_own_glyph_and_waiting_is_neutral() {
        let kinds = [
            StatusKind::Queued,
            StatusKind::Running,
            StatusKind::Stopping,
            StatusKind::Completed,
            StatusKind::Failed,
            StatusKind::Stopped,
        ];
        assert_eq!(StatusKind::of_entry(BenchEntryStatus::Done), StatusKind::of_run(RunStatus::Completed));
        assert_eq!(StatusKind::of_loop(BenchLoopStatus::Stopped), StatusKind::of_run(RunStatus::Stopped));
        assert_eq!(
            (
                StatusKind::of_entry(BenchEntryStatus::Stopped).tone(),
                StatusKind::of_run(RunStatus::Queued).tone()
            ),
            (Tone::Neutral, Tone::Neutral)
        );
        assert_eq!(
            (
                StatusKind::of_instance(CloudInstanceStatus::Starting),
                StatusKind::of_instance(CloudInstanceStatus::Lost)
            ),
            (StatusKind::Queued, StatusKind::Failed)
        );
        let t = Theme::new(crate::theme::Mode::Dark);
        assert!(
            kinds
                .into_iter()
                .all(|k| matches!(k.ink(&t), ink if ink == t.text_primary || ink == t.text_secondary))
        );
        assert_eq!(
            (StatusKind::Running.hue(&t), StatusKind::Failed.hue(&t)),
            (t.accent_fill(), t.danger_solid)
        );
    }
}
