//! Runs: the run list, the live training dashboard, and multi-run comparison.

mod charts;
mod cloud;
mod compare;
pub(crate) mod compare_data;
mod detail;
pub(crate) mod export;
mod list;
mod logs;
mod per_class;
pub(crate) mod samples;

pub(crate) use charts::RunChartOpts;
#[cfg(test)]
pub(crate) use cloud::{SpotRecoveryState, spot_recovery_status};
#[cfg(test)]
pub(crate) use compare::{compare_best_badge_label, compare_legend_scope};
pub(crate) use compare_data::RunCompareState;
pub(crate) use export::CheckpointCliMode;
#[cfg(test)]
pub(crate) use list::filter_runs;
pub(crate) use logs::LogFilterCache;
pub(crate) use samples as sample_errors;
pub(crate) use samples::{SAMPLE_CONF, SampleErrorFilter, SampleSort};

use std::cmp::Ordering;
use std::fmt::Display;
use std::rc::Rc;

use folo_ui::{
    AnyElement, Context, Div, FontWeight, Hsla, InteractiveElement, IntoElement, ParentElement, Pixels,
    ScrollHandle, SharedString, Stateful, StatefulInteractiveElement, Styled, Window, div, px,
};

use crate::api::{Head, Label, Optimizer, ResolvedOptimizer, Run, RunStatus, time};
use crate::app::{FoloApp, act};
use crate::charts::{End, HoverFn, LineChart};
use crate::controls::{Btn, tip};
use crate::store::RunData;
use crate::theme::{Theme, ty};
use crate::ui::{Ellipsis, StyledExt, fmt_aug, panel, text};

/// EMA smoothing factor shared by Run Detail and Multi-Run Compare loss curves (Studio's default).
pub(super) const LOSS_EMA: f32 = 0.98;

/// How long a run trained (or has trained, while it does): from `started` to `finished` (or now),
/// less the time it sat stopped or failed before a resume (`paused_s`), as Studio counts it.
pub(crate) fn duration_of(r: &Run, now: i64) -> Option<f64> {
    let start = time::parse(r.started.as_deref()?)?;
    let end = r.finished.as_deref().and_then(time::parse).unwrap_or(now);
    Some(((end - start) as f64 - r.paused_s.unwrap_or(0.)).max(0.))
}

/// Concise layout/border shorthands over `folo_ui::Styled` (zero extra wrapper divs).
pub(super) trait RunDivExt: Styled {
    fn col(self) -> Self {
        self.flex().flex_col()
    }
    fn pad(self, p: f32) -> Self {
        self.p(px(p))
    }
    fn pad_xy(self, x: f32, y: f32) -> Self {
        self.px(px(x)).py(px(y))
    }
    fn rule_b(self, t: &Theme) -> Self {
        self.border_b_1().border_color(t.line_subtle)
    }
    fn rule_t(self, t: &Theme) -> Self {
        self.border_t_1().border_color(t.line_subtle)
    }
    fn w_fix(self, w: f32) -> Self {
        self.w(px(w)).flex_none()
    }
    fn grow_min0(self) -> Self {
        self.flex_1().min_w_0()
    }
    fn row_end(self) -> Self {
        self.flex().items_center().justify_end()
    }
    fn row_between(self, gap: f32) -> Self {
        self.flex().items_center().justify_between().gap(px(gap))
    }
    fn wrap_between(self, gap: f32) -> Self {
        self.flex().flex_wrap().items_center().justify_between().gap(px(gap))
    }
    fn med(self) -> Self {
        self.font_weight(FontWeight::MEDIUM)
    }
    fn surface(self, bg: Hsla, border: Hsla) -> Self {
        self.bg(bg).border_1().border_color(border)
    }
}
impl<T: Styled> RunDivExt for T {}

pub(super) fn hstack(gap: f32) -> Div {
    div().flex().items_center().gap(px(gap))
}
pub(super) fn vstack(gap: f32) -> Div {
    div().col().gap(px(gap))
}
pub(super) fn hwrap(gap: f32) -> Div {
    div().flex().flex_wrap().items_center().gap(px(gap))
}
pub(super) fn hbetween(gap: f32) -> Div {
    div().wrap_between(gap)
}
pub(super) fn flex_panel(t: &Theme) -> Div {
    panel(t).grow_min0().col()
}
pub(super) fn tnum_sm(c: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, c).tnum().child(s.into())
}
pub(super) fn right_tnum(c: Hsla, w: f32, s: impl Into<SharedString>) -> Div {
    tnum_sm(c, s).w_fix(w).text_right()
}
pub(super) fn ell_sm(c: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, c).min_w_0().ellipsis().child(s.into())
}
pub(super) fn wrap_sm(c: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, c).whitespace_normal().child(s.into())
}
pub(super) fn mono_sm(c: Hsla, s: impl Into<SharedString>) -> Div {
    text(ty::SM, c).font_family(crate::theme::MONO).child(s.into())
}
pub(super) fn dot_px(sz: f32, bg: Hsla) -> Div {
    div().size(px(sz)).flex_none().rounded_full().bg(bg)
}
pub(super) fn pad_row(t: &Theme, gap: f32, x: f32, y: f32) -> Div {
    hstack(gap).pad_xy(x, y).rule_b(t)
}
pub(super) fn hover_bg(t: &Theme, d: Stateful<Div>) -> Stateful<Div> {
    let (h, a) = (t.bg_hover, t.bg_active);
    d.cursor_pointer().hover(move |s| s.bg(h)).active(move |s| s.bg(a))
}
pub(super) fn two_col(a: AnyElement, b: AnyElement, fa: f32, fb: f32, stack: bool, wrap_stack: bool) -> Div {
    if stack {
        if wrap_stack {
            return vstack(16.).child(div().flex().child(a)).child(div().flex().child(b));
        }
        return vstack(16.).child(a).child(b);
    }
    let cell =
        |e: AnyElement, f: f32| div().flex().min_w_0().flex_grow().flex_basis(folo_ui::relative(f)).child(e);
    div().flex().gap(px(16.)).child(cell(a, fa)).child(cell(b, fb))
}

/// Segmented-control label with a no-break space before its count for the quieter count style.
pub(super) fn nbsp_count(label: &str, count: impl Display) -> String {
    format!("{label}\u{a0}{count}")
}

/// A log axis over positive values `lo..=hi` (5 % headroom, at least one doubling tall).
pub(super) fn log_range(lo: f32, hi: f32) -> (f32, f32) {
    if !lo.is_finite() || hi.is_nan() || hi <= 0. {
        return (0.5, 4.);
    }
    let lo = lo.max(1e-6);
    let y0 = 2f32.powi(lo.log2().floor() as i32);
    let y1 = 2f32.powi((hi.max(lo) * 1.05).log2().ceil() as i32).max(y0 * 2.);
    (y0, y1)
}

/// Linear y-axis ceiling for non-negative values: a nice tick ≥5% above `hi`, or `1.0`.
pub(super) fn linear_top(hi: f32, ticks: usize) -> f32 {
    if !hi.is_finite() || hi <= 0. {
        return 1.0;
    }
    let top = hi * 1.05;
    let step = crate::charts::nice_step(top, ticks);
    if !step.is_finite() || step <= 0. { top } else { (top / step).ceil() * step }
}

pub(super) fn run_end(status: RunStatus, stale: bool) -> End {
    if stale {
        return End::None;
    }
    match status {
        RunStatus::Running | RunStatus::Stopping => End::Live,
        RunStatus::Completed => End::Done,
        RunStatus::Stopped => End::Stopped,
        RunStatus::Failed => End::Failed,
        RunStatus::Queued => End::None,
    }
}

pub(super) fn epoch_tick(x: f32) -> String {
    format!("{}", x.round() as u32)
}

pub(super) fn chart_hovered(
    on: Option<&'static str>,
    id: &'static str,
    f: Option<f32>,
) -> Option<(Option<f32>, Option<&'static str>)> {
    match f {
        Some(_) => Some((f, Some(id))),
        None if on.is_none_or(|o| o == id) => Some((None, None)),
        None => None,
    }
}

/// Builds a `HoverFn` that updates a chart hover slot `(Option<f32>, Option<&'static str>)` via `chart_hovered`.
pub(super) fn hover_cb(
    view: folo_ui::WeakEntity<FoloApp>,
    id: &'static str,
    slot: fn(&mut FoloApp) -> (&mut Option<f32>, &mut Option<&'static str>),
) -> HoverFn {
    Rc::new(move |f, _, cx| {
        view.update(cx, |this, cx| {
            let (hv, ho) = slot(this);
            if let Some(next) = chart_hovered(*ho, id, f)
                && (*hv, *ho) != next
            {
                (*hv, *ho) = next;
                cx.notify();
            }
        })
        .ok();
    })
}

pub(super) fn apply_loss_y(chart: &mut LineChart, log_on: bool, min: f32, max: f32) {
    chart.log_y = log_on;
    chart.y_range = Some(if log_on { log_range(min, max) } else { (0., linear_top(max, 4)) });
}

/// Shared panel frame for Run Detail and Multi-Run Compare custom chart cards.
pub(super) fn chart_card(
    t: &Theme,
    head: Div,
    legend_row: Div,
    plot: AnyElement,
    plot_pb: f32,
    footer: Option<Div>,
) -> Div {
    let mut inner = div()
        .w_full()
        .col()
        .min_w_0()
        .child(head)
        .child(legend_row)
        .child(div().px(px(12.)).pb(px(plot_pb)).child(plot));
    if let Some(f) = footer {
        inner = inner.child(div().px(px(16.)).pb(px(8.)).child(f));
    }
    panel(t).grow_min0().child(inner)
}

pub(super) fn delta_color(t: &Theme, dir: Ordering) -> Hsla {
    match dir {
        Ordering::Greater => t.success_text,
        Ordering::Less => t.danger_text,
        Ordering::Equal => t.text_tertiary,
    }
}

pub(super) fn resolved_opt_name(opt: ResolvedOptimizer, unknown: &'static str) -> &'static str {
    match opt {
        ResolvedOptimizer::Sgd => "SGD",
        ResolvedOptimizer::Adamw => "AdamW",
        ResolvedOptimizer::Musgd => "MuSGD",
        ResolvedOptimizer::Unknown => unknown,
    }
}

pub(super) fn fmt_optimizer_name(r: &Run) -> String {
    match &r.resolved {
        Some(s) => {
            let opt = resolved_opt_name(s.optimizer, "Unknown");
            if r.config.optimizer == Optimizer::Auto { format!("{opt} (auto)") } else { opt.into() }
        }
        None => r.config.optimizer.label().into(),
    }
}

pub(super) fn head_label(head: Head) -> &'static str {
    if head == Head::O2o { "end-to-end (no NMS)" } else { "one-to-many + NMS" }
}
pub(super) fn precision_label(amp: bool) -> &'static str {
    if amp { "mixed (f16)" } else { "f32" }
}
pub(super) fn mosaic_label(mosaic: f32) -> String {
    if mosaic <= 0. { "off".into() } else { fmt_aug(mosaic) }
}

/// Applies Up/Down/PageUp/PageDown/Home/End scrolling on `s`, returning `(new_y, max_y)`.
pub(super) fn scroll_key_offset(s: &ScrollHandle, step: f32, key: &str) -> Option<(Pixels, Pixels)> {
    let (y, max) = (-s.offset().y, s.max_offset().height);
    let page = (s.bounds().size.height - px(step)).max(px(step));
    let to = match key {
        "up" => y - px(step),
        "down" => y + px(step),
        "pageup" => y - page,
        "pagedown" => y + page,
        "home" => px(0.),
        "end" => max,
        _ => return None,
    }
    .clamp(px(0.), max);
    s.set_offset(folo_ui::point(s.offset().x, -to));
    Some((to, max))
}

/// Short-lived control builder binding `(app, window, cx)` so repeated buttons/segments stay concise.
pub(super) struct RunCtx<'a, 'w, 'c, 'cx> {
    pub app: &'a FoloApp,
    pub w: &'w Window,
    pub cx: &'c mut Context<'cx, FoloApp>,
}

impl RunCtx<'_, '_, '_, '_> {
    pub fn btn(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        kind: Btn,
        ic: Option<&'static str>,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.button(k, lbl, kind, ic, self.w, self.cx, act(f))
    }

    pub fn sec(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        ic: Option<&'static str>,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.btn(k, lbl, Btn::Secondary, ic, f)
    }

    pub fn sec_tip(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        ic: Option<&'static str>,
        tip_text: impl Into<SharedString>,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.sec(k, lbl, ic, f).tooltip(tip(tip_text, None))
    }

    pub fn retry(
        &mut self,
        k: &str,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.sec(k, "Retry", Some("icons/refresh-cw.svg"), f)
    }

    pub fn dis(
        &mut self,
        k: &str,
        lbl: impl Into<SharedString>,
        kind: Btn,
        ic: Option<&'static str>,
        why: &'static str,
    ) -> Stateful<Div> {
        self.app.button_disabled(k, lbl, kind, ic, why, self.w, self.cx)
    }

    pub fn ico(
        &mut self,
        k: &str,
        ic: &'static str,
        tip_text: &'static str,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.icon_button(k, ic, tip_text, self.w, self.cx, act(f))
    }

    pub fn seg(
        &mut self,
        k: &str,
        opts: &[&str],
        sel: usize,
        f: impl Fn(&mut FoloApp, usize, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        self.app.segmented(k, opts, sel, self.w, self.cx, Rc::new(f))
    }

    pub fn seg_bool(
        &mut self,
        k: &str,
        opts: [&str; 2],
        first: bool,
        f: impl Fn(&mut FoloApp, bool) + 'static,
    ) -> Stateful<Div> {
        self.seg(k, &opts, usize::from(!first), move |this, i, _, cx| {
            f(this, i == 0);
            cx.notify();
        })
    }

    pub fn count_seg<T: Copy + PartialEq + 'static>(
        &mut self,
        k: &str,
        items: &[(T, &str, usize)],
        cur: T,
        f: impl Fn(&mut FoloApp, T, &mut Context<FoloApp>) + 'static,
    ) -> Stateful<Div> {
        let labels: Vec<String> = items.iter().map(|(_, name, n)| nbsp_count(name, n)).collect();
        let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let vals: Vec<T> = items.iter().map(|(v, _, _)| *v).collect();
        let sel = vals.iter().position(|v| *v == cur).unwrap_or(0);
        self.seg(k, &refs, sel, move |this, i, _, cx| f(this, vals[i], cx))
    }

    pub fn retry_row(
        &mut self,
        t: &Theme,
        k: &str,
        msg: String,
        f: impl Fn(&mut FoloApp, &mut Window, &mut Context<FoloApp>) + 'static,
    ) -> AnyElement {
        let retry = self.retry(k, f);
        div()
            .row_between(12.)
            .pad(16.)
            .child(text(ty::SM, t.danger_text).grow_min0().whitespace_normal().child(msg))
            .child(retry)
            .into_any_element()
    }
}

impl FoloApp {
    pub(super) fn ui_ctx<'a, 'w, 'c, 'cx>(
        &'a self,
        w: &'w Window,
        cx: &'c mut Context<'cx, Self>,
    ) -> RunCtx<'a, 'w, 'c, 'cx> {
        RunCtx { app: self, w, cx }
    }

    pub(super) fn ready_run_data(&self, id: &str) -> Option<&RunData> {
        self.store.run_data.get(id)?.ready()
    }

    pub(super) fn model_name_or_id(&self, id: &str) -> String {
        self.store
            .models
            .ready()
            .and_then(|ms| ms.iter().find(|m| m.id == id))
            .map_or_else(|| id.to_string(), |m| m.name.clone())
    }

    pub(super) fn passing_anchor(&self, key: &str, active: bool, cx: &mut Context<Self>) -> Option<Div> {
        match self.passing_stop(key, active, cx) {
            Some(fh) if !active => Some(div().track_focus(&fh)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::duration_of;
    use crate::api::{Backend, time};

    #[test]
    fn a_resumed_runs_duration_leaves_out_the_time_it_sat_stopped() {
        let base = crate::api::mock::MockBackend::new(4200, true).runs().unwrap().remove(0);
        let r = crate::api::Run {
            started: Some("2026-11-10T18:00:00Z".into()),
            finished: Some("2026-11-11T08:30:00Z".into()),
            paused_s: Some(14. * 3600.),
            ..base
        };
        assert_eq!(duration_of(&r, 0), Some(1800.), "14 h 30 min less 14 h stopped");
        let live = crate::api::Run { finished: None, paused_s: None, ..r };
        assert_eq!(duration_of(&live, time::parse("2026-11-10T18:00:50Z").unwrap()), Some(50.));
    }
}
