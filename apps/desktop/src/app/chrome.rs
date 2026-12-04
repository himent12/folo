//! Window chrome: sidebar navigation, brand mark, live run card, connection line, and title bar.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, WindowControlArea, div, px,
};

use crate::api::*;
use crate::store::*;
use crate::theme::{Theme, size as tsize, theme, ty};
use crate::ui::*;

use super::{FoloApp, Route, Section, act};

pub(super) const TITLEBAR: f32 = tsize::TOPBAR - 8.;
const MD_UNDER_BASELINE: f32 = 5.;

fn sidebar_row(id: &'static str, compact: bool) -> folo_ui::Stateful<folo_ui::Div> {
    div()
        .id(id)
        .relative()
        .h(px(30.))
        .px(px(if compact { 0. } else { 8. }))
        .flex()
        .items_center()
        .gap(px(10.))
        .rounded(px(6.))
        .cursor_pointer()
}

fn titlebar_row() -> folo_ui::Div {
    div().h(px(TITLEBAR)).flex_none().flex().items_center().border_b_1()
}

fn live_tip(r: &Run) -> String {
    format!("{} · epoch {} / {}", r.name, r.epoch, r.epochs)
}
fn live_pct(r: &Run) -> String {
    format!("{:.0}%", r.progress() * 100.0)
}

impl FoloApp {
    pub(super) fn sidebar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let forced_compact = window.viewport_size().width < px(1120.);
        let compact = self.sidebar_compact(window);
        let section = self.route.section();
        let live = self.store.live_run().cloned();
        let counts = self.store.runs.ready().map_or(RunsBadge::default(), |r| RunsBadge::of(r));
        let nav = [
            (Section::Overview, "Overview", "icons/layout-dashboard.svg", Route::Overview, "Ctrl 1"),
            (Section::Datasets, "Datasets", "icons/images.svg", Route::Datasets, "Ctrl 2"),
            (Section::Runs, "Runs", "icons/activity.svg", Route::Runs, "Ctrl 3"),
            (Section::Models, "Models", "icons/box.svg", Route::Models, "Ctrl 4"),
            (Section::Benchmarks, "Benchmarks", "icons/target.svg", Route::Benches, "Ctrl 5"),
            (Section::Playground, "Playground", "icons/scan-eye.svg", Route::Playground, "Ctrl 6"),
            (Section::Labeling, "Labeling", "icons/sparkles.svg", Route::LabelJobs, "Ctrl 7"),
            (Section::World, "World Models", "icons/layers.svg", Route::World, "Ctrl 8"),
        ];
        let items: Vec<AnyElement> = nav
            .into_iter()
            .map(|(sec, label, icon_path, route, shortcut)| {
                let badge = (sec == Section::Runs && counts.total() > 0).then_some(counts);
                self.nav_item(
                    sec,
                    label,
                    icon_path,
                    section == sec,
                    route,
                    shortcut,
                    badge,
                    compact,
                    window,
                    cx,
                )
            })
            .collect();
        let settings = self.nav_item(
            Section::Settings,
            "Settings",
            "icons/settings.svg",
            section == Section::Settings,
            Route::Settings,
            "Ctrl ,",
            None,
            compact,
            window,
            cx,
        );
        let live_card = live
            .map(|r| if compact { self.live_rail(&r, window, cx) } else { self.live_mini(&r, window, cx) });
        let brand_press = self.leave_kb(cx);
        let collapse_btn = (!forced_compact).then(|| self.sidebar_toggle(compact, window, cx));
        let health = self.connection_line(compact, window, cx);
        div()
            .w(px(if compact { tsize::SIDEBAR_COLLAPSED } else { tsize::SIDEBAR }))
            .flex_none()
            .h_full()
            .flex()
            .flex_col()
            .bg(t.bg_panel)
            .border_r_1()
            .border_color(t.line_subtle)
            .child(
                div()
                    .id("brand")
                    .h(px(TITLEBAR))
                    .flex_none()
                    .flex()
                    .items_center()
                    .gap(px(10.))
                    .px(px(if compact { 18. } else { 16. }))
                    .window_control_area(WindowControlArea::Drag)
                    .occlude()
                    .capture_any_mouse_down(brand_press)
                    .when(compact, |d| d.child(logo(&t, 20.)))
                    .when(!compact, |d| {
                        d.child(
                            div()
                                .flex()
                                .items_end()
                                .gap(px(6.))
                                .child(div().pb(px(MD_UNDER_BASELINE)).child(wordmark(&t, 16.)))
                                .child(text(ty::MD, t.text_tertiary).child("Desktop")),
                        )
                    }),
            )
            .child(div().flex().flex_col().gap(px(2.)).px(px(8.)).pt(px(8.)).children(items))
            .child(div().flex_1())
            .children(live_card)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .px(px(8.))
                    .pb(px(4.))
                    .child(settings)
                    .children(collapse_btn),
            )
            .child(health)
    }

    fn sidebar_toggle(&self, compact: bool, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let label = if compact { "Expand sidebar" } else { "Collapse sidebar" };
        let icon_path = if compact { "icons/chevron-right.svg" } else { "icons/chevron-left.svg" };
        let ring = self.ring(&self.fh("nav-sidebar-toggle", cx), window);
        let el = sidebar_row("nav-sidebar-toggle", compact)
            .hover(|s| s.bg(t.bg_hover))
            .active(|s| s.bg(t.bg_active))
            .tooltip(crate::controls::tip(label, Some("Ctrl B")))
            .when(compact, |d| {
                d.justify_center()
                    .when(ring, |d| d.child(crate::controls::focus_tip(&t, format!("{label} · Ctrl B"), 34.)))
            })
            .child(icon(icon_path, 16., t.text_tertiary))
            .when(!compact, |d| d.child(text(ty::SM, t.text_tertiary).flex_1().child("Collapse")));
        self.bind(el, "nav-sidebar-toggle", 6., window, cx, act(|this, w, cx| this.toggle_sidebar(w, cx)))
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn nav_item(
        &mut self,
        sec: Section,
        label: &'static str,
        icon_path: &'static str,
        active: bool,
        route: Route,
        shortcut_key: &'static str,
        badge: Option<RunsBadge>,
        compact: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let id = sec.nav_id();
        let ring = self.ring(&self.fh(id, cx), window);
        let tip_text: SharedString = badge.map_or_else(|| label.into(), |b| b.text(label).into());
        let el = sidebar_row(id, compact)
            .when(active, |d| d.bg(t.bg_active))
            .when(!active, |d| d.hover(|s| s.bg(t.bg_hover)))
            .active(|s| s.bg(t.bg_active));
        self.bind_activate(
            el,
            id,
            6.,
            window,
            cx,
            act(move |this, w, cx| this.navigate(route.clone(), w, cx)),
        )
        .when(compact && ring, |d| {
            d.child(crate::controls::focus_tip(&t, format!("{label} · {shortcut_key}"), 34.))
        })
        .when(compact, |d| d.justify_center())
        .tooltip(crate::controls::tip(tip_text, Some(shortcut_key)))
        .child(icon(icon_path, 16., if active { t.text_primary } else { t.text_tertiary }))
        .when(compact && badge.is_some_and(|b| b.training > 0), |d| {
            d.child(div().absolute().top(px(6.)).right(px(8.)).child(dot(
                t.accent_fill(),
                6.,
                false,
                "nav-live-c",
            )))
        })
        .when(!compact, |d| {
            d.child(
                text(ty::BASE, if active { t.text_primary } else { t.text_secondary })
                    .when(active, |d| d.font_weight(FontWeight::MEDIUM))
                    .flex_1()
                    .child(label),
            )
            .when_some(badge, |d, b| {
                d.child(
                    text(ty::SM, t.accent_text)
                        .tnum()
                        .font_weight(FontWeight::MEDIUM)
                        .h(px(20.))
                        .min_w(px(20.))
                        .px(px(6.))
                        .flex()
                        .flex_none()
                        .items_center()
                        .justify_center()
                        .rounded(px(10.))
                        .bg(t.accent_muted)
                        .child(b.total().to_string()),
                )
            })
        })
        .into_any_element()
    }

    fn live_mini(&mut self, r: &Run, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let (t, id) = (theme(cx), r.id.clone());
        let el = div()
            .id("live-mini")
            .relative()
            .mx(px(8.))
            .mb(px(6.))
            .h(px(36.))
            .px(px(10.))
            .flex()
            .flex_col()
            .justify_center()
            .gap(px(6.))
            .rounded(px(crate::theme::radius::MD))
            .cursor_pointer()
            .hover(|s| s.bg(t.bg_hover))
            .active(|s| s.bg(t.bg_active))
            .tooltip(crate::controls::tip(live_tip(r), None));
        self.bind_activate(
            el,
            "live-mini",
            crate::theme::radius::MD,
            window,
            cx,
            act(move |this, w, cx| this.navigate(Route::Run(id.clone()), w, cx)),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(text(ty::SM, t.text_primary).flex_1().min_w_0().ellipsis().child(r.name.clone()))
                .child(text(ty::SM, t.text_secondary).tnum().child(live_pct(r))),
        )
        .child(progress(&t, r.progress(), t.accent_fill(), 2.))
        .into_any_element()
    }

    fn live_rail(&mut self, r: &Run, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let (t, id) = (theme(cx), r.id.clone());
        let el = div()
            .id("live-rail")
            .mx(px(10.))
            .mb(px(8.))
            .h(px(40.))
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(px(5.))
            .rounded(px(8.))
            .bg(t.bg_raised)
            .border_1()
            .border_color(t.line_subtle)
            .cursor_pointer()
            .hover(|s| s.border_color(t.line_default))
            .active(|s| s.bg(t.bg_active))
            .tooltip(crate::controls::tip(live_tip(r), None))
            .child(text(ty::SM, t.text_secondary).tnum().child(live_pct(r)))
            .child(div().w(px(24.)).child(progress(&t, r.progress(), t.accent_fill(), 2.)));
        self.bind(
            el,
            "live-rail",
            8.,
            window,
            cx,
            act(move |this, w, cx| this.navigate(Route::Run(id.clone()), w, cx)),
        )
        .into_any_element()
    }

    fn connection_line(&self, compact: bool, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let (color, glyph, label): (_, &'static str, SharedString) = match &self.store.health {
            _ if self.connecting.is_some() => {
                (t.warning_solid, "icons/refresh-cw.svg", self.connecting.clone().unwrap_or_default())
            }
            Load::Ready(h) => (
                t.success_solid,
                "icons/circle-check.svg",
                format!("{} · v{}", self.store.api.describe(), h.version).into(),
            ),
            Load::Failed(e) => {
                let text = if e.code == "unauthorized" {
                    "Server needs a token"
                } else if e.is_bad_address() {
                    "Not a server address"
                } else if e.code == "not_folo" {
                    "Not a FOLO server"
                } else {
                    "Server unreachable"
                };
                (t.danger_solid, "icons/circle-x.svg", text.into())
            }
            _ => (t.text_disabled, "icons/refresh-cw.svg", "Connecting…".into()),
        };
        let tip: SharedString = format!("Connection: {label}").into();
        let ring = self.ring(&self.fh("connection", cx), window);
        let el = div()
            .id("connection")
            .relative()
            .h(px(36.))
            .flex_none()
            .flex()
            .items_center()
            .gap(px(8.))
            .px(px(if compact { 0. } else { 16. }))
            .border_t_1()
            .border_color(t.line_subtle)
            .cursor_pointer()
            .hover(|s| s.bg(t.bg_hover))
            .active(|s| s.bg(t.bg_active))
            .tooltip(crate::controls::tip(tip.clone(), None))
            .when(compact, |d| {
                d.justify_center()
                    .child(icon(glyph, 14., color))
                    .when(ring, |d| d.child(crate::controls::focus_tip(&t, tip, 30.)))
            })
            .when(!compact, |d| {
                d.child(div().size(px(6.)).rounded_full().bg(color))
                    .child(text(ty::SM, t.text_tertiary).ellipsis().child(label))
            });
        self.bind(el, "connection", 0., window, cx, act(|this, w, cx| this.navigate(Route::Settings, w, cx)))
    }

    pub(super) fn titlebar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let crumbs = self.breadcrumbs();
        let (maximized, fullscreen) = (window.is_maximized(), window.is_fullscreen());
        let search = div()
            .id("titlebar-search")
            .relative()
            .w(px(280.))
            .h(px(28.))
            .mr(px(12.))
            .px(px(8.))
            .flex()
            .items_center()
            .gap(px(8.))
            .rounded(px(6.))
            .bg(t.bg_raised)
            .border_1()
            .border_color(t.line_default)
            .cursor_pointer()
            .hover(|s| s.border_color(t.line_strong))
            .active(|s| s.bg(t.bg_active));
        let search = self
            .bind_activate(
                search,
                "titlebar-search",
                6.,
                window,
                cx,
                act(|this, w, cx| this.open_palette(w, cx)),
            )
            .child(icon("icons/search.svg", 14., t.text_tertiary))
            .child(text(ty::SM, t.text_tertiary).flex_1().child("Search or jump to…"))
            .child(shortcut(&t, &["Ctrl", "K"]));
        let max_icon = if maximized || fullscreen { "icons/win-restore.svg" } else { "icons/win-max.svg" };
        let captions = [
            ("win-min", WindowControlArea::Min, "icons/win-min.svg", false),
            ("win-max", WindowControlArea::Max, max_icon, false),
            ("win-close", WindowControlArea::Close, "icons/win-close.svg", true),
        ]
        .map(|(id, area, icon_path, close)| {
            self.caption_button(id, area, fullscreen, cx)
                .group(id)
                .flex()
                .items_center()
                .justify_center()
                .hover(move |s| if close { s.bg(t.window_close) } else { s.bg(t.bg_hover) })
                .active(|s| s.opacity(0.8))
                .child(
                    folo_ui::svg()
                        .path(icon_path)
                        .size(px(10.))
                        .flex_none()
                        .text_color(t.text_secondary)
                        .group_hover(id, move |s| {
                            s.text_color(if close { t.window_close_text } else { t.text_primary })
                        }),
                )
        });
        titlebar_row()
            .border_color(t.line_subtle)
            .child(
                div()
                    .id("titlebar-drag")
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .pl(px(self.gutter() - 4.))
                    .window_control_area(WindowControlArea::Drag)
                    .occlude()
                    .capture_any_mouse_down(self.leave_kb(cx))
                    .children(crumbs.into_iter().enumerate().map(|(i, (label, route))| {
                        let (last, shrinks) = (route.is_none(), i > 0);
                        let crumb = div()
                            .id(("crumb", i))
                            .when(shrinks, |d| d.min_w_0())
                            .px(px(4.))
                            .py(px(2.))
                            .rounded(px(4.))
                            .child(
                                text(ty::BASE, if last { t.text_primary } else { t.text_tertiary })
                                    .when(last, |d| d.font_weight(FontWeight::MEDIUM))
                                    .when(shrinks, |d| d.ellipsis())
                                    .when(!shrinks, |d| d.whitespace_nowrap())
                                    .child(label),
                            );
                        let crumb = match route {
                            Some(r) => self
                                .bind(
                                    crumb
                                        .occlude()
                                        .capture_any_mouse_down(self.leave_kb(cx))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(t.bg_hover))
                                        .active(|s| s.bg(t.bg_active)),
                                    &format!("crumb-{i}"),
                                    4.,
                                    window,
                                    cx,
                                    act(move |this, w, cx| this.navigate(r.clone(), w, cx)),
                                )
                                .into_any_element(),
                            None => crumb.into_any_element(),
                        };
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .when(shrinks, |d| d.min_w_0())
                            .when(!shrinks, |d| d.flex_none())
                            .when(i > 0, |d| d.child(icon("icons/chevron-right.svg", 12., t.text_disabled)))
                            .child(crumb)
                    })),
            )
            .child(search)
            .children(captions)
    }

    fn caption_button(
        &self,
        id: &'static str,
        area: WindowControlArea,
        fullscreen: bool,
        cx: &mut Context<Self>,
    ) -> folo_ui::Stateful<folo_ui::Div> {
        div()
            .id(id)
            .w(px(crate::theme::layout::DESKTOP_CAPTION_BUTTON))
            .h_full()
            .window_control_area(area)
            .occlude()
            .capture_any_mouse_down(self.leave_kb(cx))
            .when(fullscreen, |d| match area {
                WindowControlArea::Min => d.on_click(|_, w, _| w.minimize_window()),
                WindowControlArea::Max => d.on_click(|_, w, _| w.toggle_fullscreen()),
                WindowControlArea::Close => d.on_click(cx.listener(|this, _, w, cx| {
                    if this.should_close(w, cx) {
                        w.remove_window();
                    }
                })),
                WindowControlArea::Drag => d,
            })
    }

    /// Bare window caption drag band and buttons placed over overlay scrims so window chrome stays usable.
    pub fn caption_controls(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> folo_ui::Stateful<folo_ui::Div> {
        let fullscreen = window.is_fullscreen();
        titlebar_row()
            .id("caption-controls")
            .absolute()
            .top_0()
            .left_0()
            .right_0()
            .child(
                div()
                    .id("caption-drag")
                    .flex_1()
                    .h_full()
                    .window_control_area(WindowControlArea::Drag)
                    .occlude()
                    .capture_any_mouse_down(self.leave_kb(cx)),
            )
            .children(
                [
                    ("caption-min", WindowControlArea::Min),
                    ("caption-max", WindowControlArea::Max),
                    ("caption-close", WindowControlArea::Close),
                ]
                .map(|(id, area)| self.caption_button(id, area, fullscreen, cx)),
            )
    }

    fn breadcrumbs(&self) -> Vec<(SharedString, Option<Route>)> {
        match &self.route {
            Route::Dataset(id) => {
                vec![("Datasets".into(), Some(Route::Datasets)), (self.store.dataset_name(id).into(), None)]
            }
            Route::Run(id) => vec![
                ("Runs".into(), Some(Route::Runs)),
                (self.store.run(id).map_or_else(|| id.clone(), |r| r.name.clone()).into(), None),
            ],
            Route::RunCompare => vec![("Runs".into(), Some(Route::Runs)), ("Compare".into(), None)],
            Route::Model(id) => vec![
                ("Models".into(), Some(Route::Models)),
                (self.store.model(id).map_or_else(|| id.clone(), |m| m.name.clone()).into(), None),
            ],
            Route::ModelCompare => vec![("Models".into(), Some(Route::Models)), ("Compare".into(), None)],
            Route::Bench(id) => {
                vec![("Benchmarks".into(), Some(Route::Benches)), (self.bench_name(id).into(), None)]
            }
            Route::BenchEntry(b, e) => vec![
                ("Benchmarks".into(), Some(Route::Benches)),
                (self.bench_name(b).into(), Some(Route::Bench(b.clone()))),
                (self.bench_entry_name(b, e).into(), None),
            ],
            Route::BenchCompare(b) => vec![
                ("Benchmarks".into(), Some(Route::Benches)),
                (self.bench_name(b).into(), Some(Route::Bench(b.clone()))),
                ("Compare".into(), None),
            ],
            Route::LabelJob(id) => {
                vec![("Labeling".into(), Some(Route::LabelJobs)), (self.label_job_name(id).into(), None)]
            }
            _ => vec![],
        }
    }
}

fn brand_mark(
    t: &Theme,
    path: &'static str,
    w: f32,
    h: f32,
    dot_top: f32,
    dot_left: f32,
    dot_size: f32,
) -> impl IntoElement {
    div()
        .relative()
        .w(px(w))
        .h(px(h))
        .flex_none()
        .child(folo_ui::svg().path(path).w(px(w)).h(px(h)).text_color(t.text_primary))
        .child(
            div()
                .absolute()
                .top(px(dot_top))
                .left(px(dot_left))
                .size(px(dot_size))
                .rounded_full()
                .bg(t.accent_solid),
        )
}

/// The FOLO mark (`design/logo.svg`): the f and the signal dot.
pub fn logo(t: &Theme, size: f32) -> impl IntoElement {
    brand_mark(
        t,
        "icons/logo-mark.svg",
        size,
        size,
        size * (14.75 - 6.375) / 24.0,
        size * (17.25 - 6.375) / 24.0,
        size * 12.75 / 24.0,
    )
}

fn wordmark(t: &Theme, h: f32) -> impl IntoElement {
    brand_mark(
        t,
        "icons/logo-wordmark.svg",
        h * 207.0 / 93.0,
        h,
        h * (61.0 - 31.0) / 93.0,
        h * (176.0 - 31.0) / 93.0,
        h * 62.0 / 93.0,
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RunsBadge {
    training: usize,
    queued: usize,
}

impl RunsBadge {
    fn of(runs: &[Run]) -> Self {
        let n = |f: fn(RunStatus) -> bool| runs.iter().filter(|r| f(r.status)).count();
        Self {
            training: n(|s| matches!(s, RunStatus::Running | RunStatus::Stopping)),
            queued: n(|s| s == RunStatus::Queued),
        }
    }
    fn total(self) -> usize {
        self.training + self.queued
    }
    fn text(self, label: &str) -> String {
        let mut s = label.to_string();
        if self.training > 0 {
            s += &format!(" · {} training", self.training);
        }
        if self.queued > 0 {
            s += &format!(" · {} queued", self.queued);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::RunsBadge;

    #[test]
    fn the_runs_badge_counts_training_and_queued_runs() {
        let b = RunsBadge { training: 1, queued: 2 };
        assert_eq!(b.total(), 3);
        assert_eq!(b.text("Runs"), "Runs · 1 training · 2 queued");
        assert_eq!(RunsBadge { training: 0, queued: 1 }.text("Runs"), "Runs · 1 queued");
        assert_eq!(RunsBadge::default().total(), 0);
    }
}
