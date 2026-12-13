//! Stateless UI primitives: typography, icons, legends, metrics, surfaces, tones, status glyphs, and badges.

use std::sync::Arc;
use std::time::Duration;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Animation, AnimationExt, AnyElement, Div, FontFeatures, FontWeight, Hsla, InteractiveElement,
    IntoElement, ParentElement, SharedString, StatefulInteractiveElement, Styled, Svg, div, px, relative,
    svg,
};

use super::format::sci;
use super::reduce_motion;
use super::ui_ext::LayoutExt;
use crate::api::{BenchEntryStatus, BenchLoopStatus, CloudInstanceStatus, Label, Run, RunExt, RunStatus};
use crate::theme::{MONO, SANS, Surface, Theme, TypeStep, radius, ty};

pub const KPI_VALUE: TypeStep = ty::X2XL;
pub const KPI_UNIT: TypeStep = ty::SM;
pub const KPI_HEADLINE: TypeStep = ty::X3XL;

pub trait StyledExt: Styled + Sized {
    /// Tabular numerals for stable live counters and table columns.
    fn tnum(mut self) -> Self {
        self.text_style().get_or_insert_with(Default::default).font_features =
            Some(FontFeatures(Arc::new(vec![("tnum".into(), 1)])));
        self
    }

    fn step(self, s: TypeStep) -> Self {
        self.text_size(px(s.size)).line_height(px(s.line)).font_weight(FontWeight(s.weight as f32))
    }
}

impl<T: Styled> StyledExt for T {}

/// Single-line ellipsis that re-measures at flex widths (preferred over `.truncate()`).
pub trait Ellipsis: Styled + Sized {
    fn ellipsis(self) -> Self {
        self.overflow_hidden().whitespace_normal().line_clamp(1).text_ellipsis()
    }
}

impl<T: Styled> Ellipsis for T {}

/// Sans text at a type step.
pub fn text(s: TypeStep, color: Hsla) -> Div {
    div().font_family(SANS).step(s).text_color(color)
}

/// Sentence-case section heading.
pub fn overline(t: &Theme, label: &str) -> Div {
    text(ty::SM, t.text_tertiary).font_weight(FontWeight::MEDIUM).child(label.to_string())
}

/// Single-line metric or field label.
pub fn caption(t: &Theme, label: &str) -> Div {
    overline(t, label).whitespace_nowrap()
}

/// Centred text where `` `backticked` `` spans render as inline mono code chips.
pub fn rich(t: &Theme, s: TypeStep, color: Hsla, content: &str) -> Div {
    let (sans, mono) = (folo_ui::font(SANS), folo_ui::font(MONO));
    let (mut out, mut runs) = (String::new(), Vec::new());
    for (i, part) in content.split('`').enumerate() {
        if part.is_empty() {
            continue;
        }
        let code = i % 2 == 1;
        let seg =
            if code { format!("\u{a0}{}\u{a0}", part.replace(' ', "\u{a0}")) } else { part.to_string() };
        runs.push(folo_ui::TextRun {
            len: seg.len(),
            font: if code { mono.clone() } else { sans.clone() },
            color: if code { t.text_primary } else { color },
            background_color: code.then_some(t.bg_active),
            underline: None,
            strikethrough: None,
        });
        out.push_str(&seg);
    }
    div()
        .text_size(px(s.size))
        .line_height(px(s.line))
        .text_color(color)
        .text_center()
        .child(folo_ui::StyledText::new(out).with_runs(runs))
}

pub fn icon(path: &'static str, size: f32, color: Hsla) -> Svg {
    svg().path(path).size(px(size)).flex_none().text_color(color)
}

/// Inline action link with secondary ink and trailing chevron.
pub fn inline_link(t: &Theme, label: impl Into<SharedString>) -> Div {
    div().row().gap(px(2.)).child(text(ty::SM, t.text_secondary).child(label.into())).child(icon(
        "icons/chevron-right.svg",
        12.,
        t.text_secondary,
    ))
}

/// Metadata line: fixed `lead` + optional `tag`, followed by ellipsized `" · "`-joined `rest`.
pub fn meta_row(
    size: TypeStep,
    color: Hsla,
    lead: impl Into<SharedString>,
    tag: Option<folo_ui::Stateful<Div>>,
    rest: &[String],
) -> Div {
    let rest: Vec<&str> = rest.iter().map(String::as_str).filter(|s| !s.is_empty()).collect();
    div()
        .w_full()
        .row()
        .gap(px(4.))
        .min_w_0()
        .child(text(size, color).flex_none().whitespace_nowrap().child(lead.into()))
        .children(tag)
        .when(!rest.is_empty(), |d| {
            d.child(
                text(size, color)
                    .flex_1()
                    .min_w_0()
                    .ml(px(-4.))
                    .ellipsis()
                    .child(format!(" · {}", rest.join(" · "))),
            )
        })
}

/// Keycap for shortcut hints.
pub fn kbd(t: &Theme, key: impl Into<SharedString>) -> Div {
    text(ty::SM, t.text_secondary)
        .font_weight(FontWeight::MEDIUM)
        .h(px(18.))
        .min_w(px(18.))
        .px(px(4.))
        .center()
        .flex_none()
        .rounded(px(radius::SM))
        .bg(t.bg_active)
        .border_1()
        .border_color(t.line_subtle)
        .child(key.into())
}

/// Row of keycaps (`"Ctrl"`, `"K"`).
pub fn shortcut(t: &Theme, keys: &[&str]) -> Div {
    div().row().gap(px(3.)).children(keys.iter().map(|k| kbd(t, k.to_string())))
}

/// Monospace path wrapped after path separators to fit `width`.
pub fn path_text(window: &mut folo_ui::Window, s: TypeStep, color: Hsla, path: &str, width: f32) -> Div {
    let lines = path_lines(path, width, |p| crate::charts::mono_width(window, p, s.size) / px(1.));
    div()
        .w_full()
        .min_w_0()
        .col()
        .children(lines.into_iter().map(|l| text(s, color).font_family(MONO).whitespace_normal().child(l)))
}

fn path_lines(path: &str, width: f32, mut width_of: impl FnMut(&str) -> f32) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for seg in path.split_inclusive(['\\', '/']) {
        match lines.last_mut() {
            Some(line) if width_of(&format!("{line}{seg}")) <= width => line.push_str(seg),
            _ => lines.push(seg.to_string()),
        }
    }
    lines
}

pub fn line_swatch(color: Hsla, dashed: bool, dotted: bool, weight: f32) -> Div {
    if dotted {
        div()
            .w(px(10.))
            .flex()
            .gap(px(2.))
            .children((0..3).map(move |_| div().size(px(2.)).rounded_full().bg(color)))
    } else if dashed {
        div().w(px(10.)).flex().gap(px(2.)).children((0..2).map(move |_| div().w(px(4.)).h(px(2.)).bg(color)))
    } else {
        div().w(px(10.)).h(px(weight)).rounded_full().bg(color)
    }
}

pub fn legend_value(t: &Theme, name: &str, color: Hsla, dashed: bool, value: Option<String>) -> Div {
    div()
        .row()
        .gap(px(5.))
        .child(line_swatch(color, dashed, false, 2.))
        .child(text(ty::SM, t.text_secondary).whitespace_nowrap().child(name.to_string()))
        .when_some(value, |d, v| d.child(sci(ty::SM, t.text_primary, v)))
}

pub fn best_legend(t: &Theme, value: String) -> Div {
    div()
        .row()
        .gap(px(5.))
        .child(div().size(px(9.)).flex_none().rounded_full().border(px(1.5)).border_color(t.text_primary))
        .child(text(ty::SM, t.text_secondary).child("best"))
        .child(text(ty::SM, t.text_primary).tnum().child(value))
}

pub fn swatch(color: Hsla, size: f32) -> Div {
    div().size(px(size)).flex_none().rounded(px(2.)).bg(color)
}

pub fn class_swatch(t: &Theme, class: u32, size: f32) -> Div {
    let edge = if t.is_dark() { t.chart_swatch_edge } else { t.class_on(class, Surface::Panel) };
    swatch(t.class_on(class, Surface::Photo), size).border_1().border_color(edge)
}

pub fn kpi_label(t: &Theme, label: &str) -> Div {
    text(ty::SM, t.text_secondary)
        .font_weight(FontWeight::MEDIUM)
        .whitespace_nowrap()
        .child(label.to_string())
}

pub fn kpi_note(t: &Theme) -> Div {
    text(ty::SM, t.text_secondary).tnum()
}

pub fn metric_pair(t: &Theme, size: TypeStep, a: String, b: String) -> Div {
    div()
        .flex()
        .items_baseline()
        .gap(px(4.))
        .child(text(size, t.text_primary).tnum().child(a))
        .child(text(ty::LG, t.text_tertiary).child("/"))
        .child(text(size, t.text_primary).tnum().child(b))
}

pub fn metric(
    t: &Theme,
    value: impl Into<SharedString>,
    unit: &str,
    s: TypeStep,
    unit_step: TypeStep,
) -> Div {
    div()
        .flex()
        .items_end()
        .gap(px(4.))
        .whitespace_nowrap()
        .child(text(s, t.text_primary).tnum().child(value.into()))
        .when(!unit.is_empty(), |d| {
            d.child(
                text(unit_step, t.text_tertiary)
                    .tnum()
                    .pb(px(baseline_lift(s, unit_step)))
                    .child(unit.to_string()),
            )
        })
}

fn stat_col(
    t: &Theme,
    label: &str,
    value: impl Into<SharedString>,
    unit: &str,
    step: TypeStep,
    gap: f32,
    detail: Option<Div>,
) -> Div {
    div()
        .col()
        .gap(px(gap))
        .min_w_0()
        .child(kpi_label(t, label))
        .child(metric(t, value, unit, step, ty::SM))
        .children(detail)
}

pub fn stat_sized(
    t: &Theme,
    label: &str,
    value: impl Into<SharedString>,
    size: TypeStep,
    detail: Option<Div>,
) -> Div {
    stat_col(t, label, value, "", size, 6., detail)
}

pub fn stat_at(
    t: &Theme,
    label: &str,
    value: impl Into<SharedString>,
    unit: &str,
    detail: Option<Div>,
    step: TypeStep,
) -> Div {
    stat_col(t, label, value, unit, step, if step.size < ty::X2XL.size { 4. } else { 6. }, detail)
}

pub fn detail_line(content: impl IntoElement) -> Div {
    div().h(px(ty::SM.line)).w_full().row().child(content)
}

pub fn baseline_lift(big: TypeStep, small: TypeStep) -> f32 {
    let from_bottom = |s: TypeStep| (s.line - s.size) / 2. + 0.2 * s.size;
    (from_bottom(big) - from_bottom(small)).max(0.)
}

pub fn duration_metric(t: &Theme, secs: Option<f64>, s: TypeStep, unit_step: TypeStep) -> Div {
    let Some(secs) = secs else { return text(s, t.text_primary).child("–") };
    let total = secs.max(0.0).round() as i64;
    let parts = if total < 60 {
        vec![(total.to_string(), "s")]
    } else if total < 3600 {
        vec![((total / 60).to_string(), "m"), (format!("{:02}", total % 60), "s")]
    } else {
        vec![((total / 3600).to_string(), "h"), (format!("{:02}", total / 60 % 60), "m")]
    };
    let lift = baseline_lift(s, unit_step);
    div().flex().items_end().gap(px(5.)).whitespace_nowrap().children(parts.into_iter().map(|(v, u)| {
        div()
            .flex()
            .items_end()
            .gap(px(1.))
            .child(text(s, t.text_primary).tnum().child(v))
            .child(text(unit_step, t.text_tertiary).pb(px(lift)).child(u))
    }))
}

pub fn kv(t: &Theme, key: &str, value: impl IntoElement) -> Div {
    div()
        .row()
        .justify_between()
        .gap(px(12.))
        .min_h(px(28.))
        .child(text(ty::SM, t.text_tertiary).flex_none().child(key.to_string()))
        .child(div().min_w_0().flex().justify_end().child(value))
}

pub fn panel(t: &Theme) -> Div {
    div().bg(t.bg_panel).border_1().border_color(t.line_default).rounded(px(radius::LG))
}

pub fn chart_section(
    t: &Theme,
    title: &str,
    sub: &str,
    action: Option<AnyElement>,
    legend: impl IntoElement,
    plot: impl IntoElement,
    short: bool,
) -> Div {
    div()
        .w_full()
        .col()
        .min_w_0()
        .child(
            panel_header(t, title)
                .child(sci(ty::SM, t.text_tertiary, sub.to_string()).font_weight(FontWeight::MEDIUM))
                .when_some(action, |d, control| d.child(div().flex_1()).child(control))
                .when(short, |d| d.h(px(32.))),
        )
        .child(
            div()
                .h(px(if short { 24. } else { 28. }))
                .px(px(16.))
                .pt(px(if short { 4. } else { 6. }))
                .row()
                .child(legend),
        )
        .child(div().px(px(12.)).pb(px(6.)).child(plot))
}

pub fn panel_header(t: &Theme, title: &str) -> Div {
    div()
        .row()
        .justify_between()
        .gap(px(8.))
        .h(px(40.))
        .px(px(16.))
        .border_b_1()
        .border_color(t.line_default)
        .child(text(ty::MD, t.text_primary).font_weight(FontWeight::SEMIBOLD).child(title.to_string()))
}

pub fn vline(t: &Theme) -> Div {
    div().w(px(1.)).h_full().flex_none().bg(t.line_subtle)
}

pub fn progress(t: &Theme, frac: f32, color: Hsla, height: f32) -> Div {
    let r = px(height / 2.);
    div()
        .w_full()
        .h(px(height))
        .rounded(r)
        .bg(t.bg_active)
        .overflow_hidden()
        .child(div().h_full().w(relative(frac.clamp(0.0, 1.0))).rounded(r).bg(color))
}

fn pulse_opacity(el: Div, id: String, ms: u64, curve: impl Fn(f32) -> f32 + 'static) -> AnyElement {
    if reduce_motion() {
        return el.into_any_element();
    }
    el.with_opacity_animation(
        folo_ui::ElementId::Name(id.into()),
        Animation::new(Duration::from_millis(ms)).repeat(),
        curve,
    )
    .into_any_element()
}

pub fn skeleton(t: &Theme, id: impl Into<SharedString>) -> AnyElement {
    pulse_opacity(
        div().size_full().rounded(px(radius::SM)).bg(t.bg_active),
        format!("skel-{}", id.into()),
        1400,
        |p| 0.55 + 0.45 * ((p * std::f32::consts::TAU).sin() * 0.5 + 0.5),
    )
}

pub fn empty_state(t: &Theme, icon_path: &'static str, title: &str, body: &str, tone: Tone) -> Div {
    let (bg, _, dotc) = tone.colors(t);
    let (icon_bg, icon_fg) = if tone == Tone::Neutral { (t.bg_raised, t.text_secondary) } else { (bg, dotc) };
    div()
        .col()
        .items_center()
        .justify_center()
        .gap(px(12.))
        .py(px(40.))
        .px(px(24.))
        .child(
            div()
                .size(px(44.))
                .flex_none()
                .rounded(px(radius::LG))
                .bg(icon_bg)
                .border_1()
                .border_color(t.line_subtle)
                .center()
                .child(icon(icon_path, 20., icon_fg)),
        )
        .child(
            div()
                .col()
                .items_center()
                .gap(px(4.))
                .child(
                    text(ty::LG, t.text_primary)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_center()
                        .child(title.to_string()),
                )
                .child(rich(t, ty::BASE, t.text_secondary, body).max_w(px(448.))),
        )
}

pub fn select_bar(t: &Theme) -> Div {
    div().absolute().left_0().top(px(4.)).bottom(px(4.)).w(px(2.)).rounded_full().bg(t.accent_fill())
}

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
    if !live {
        return el.into_any_element();
    }
    pulse_opacity(el, format!("breathe-{}", id.into()), 2400, |p| {
        0.7 + 0.3 * (p * std::f32::consts::TAU).cos()
    })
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
    div().row().gap(px(6.)).min_w_0().child(status_mark(kind, kind.hue(t), id)).child(
        text(ty::SM, kind.ink(t)).font_weight(FontWeight::MEDIUM).whitespace_nowrap().child(word.into()),
    )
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
    let (el, fg) = pill_text(t, kind.tone(), radius::FULL);
    el.pl(px(6.)).pr(px(8.)).gap(px(6.)).child(status_mark(kind, fg, id)).child(word.into())
}

pub fn e2e_tag(t: &Theme, id: impl Into<SharedString>) -> folo_ui::Stateful<Div> {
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

pub fn status_dot(t: &Theme, r: &Run, id: &str, stale: bool) -> Div {
    if stale {
        return text(ty::SM, t.text_secondary).whitespace_nowrap().child("Last known");
    }
    status_cell(t, StatusKind::of_run(r.status), status_label(r), format!("sd-{id}"))
}

pub fn status_badge(t: &Theme, r: &Run, id: &str, stale: bool) -> Div {
    if stale {
        return badge(t, format!("Last known · {}", status_label(r)), Tone::Warning);
    }
    status_badge_of(t, StatusKind::of_run(r.status), status_label(r), format!("badge-{id}"))
}

pub fn run_progress_cell(t: &Theme, r: &Run, stale: bool, num_w: f32) -> Div {
    let bar = div().flex_1().min_w_0().child(progress(
        t,
        r.progress(),
        if !stale && r.status == RunStatus::Running { t.accent_fill() } else { t.text_tertiary },
        3.,
    ));
    div().row().gap(px(8.)).child(bar).child(
        text(ty::SM, t.text_secondary)
            .tnum()
            .w(px(num_w))
            .flex_none()
            .whitespace_nowrap()
            .text_right()
            .child(format!("{} / {}", r.epoch, r.epochs)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_wrapping_and_status_kinds() {
        let lines = |p: &str| path_lines(p, 24., |s| s.chars().count() as f32);
        assert_eq!(
            lines(r"D:\folo-ux\data2-v-desktop-e2e\datasets\shapes"),
            [r"D:\folo-ux\", r"data2-v-desktop-e2e\", r"datasets\shapes"]
        );
        assert_eq!(lines("/srv/folo/datasets/x"), ["/srv/folo/datasets/x"]);
        assert_eq!(
            lines(r"D:\a-very-long-folder-name-indeed\x"),
            [r"D:\", r"a-very-long-folder-name-indeed\", "x"]
        );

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
