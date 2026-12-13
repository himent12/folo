//! Window chrome: sidebar navigation, brand mark, live run card, connection line, and title bar.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AccessibleRole, AnyElement, Context, FontWeight, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, WindowControlArea, div, px,
};

use crate::api::*;
use crate::store::*;
use crate::theme::{ModePref, Theme, radius, size as tsize, theme, ty};
use crate::ui::ui_ext::LayoutExt;
use crate::ui::*;

use super::{FoloApp, Route, Section, act};

pub(super) const TITLEBAR: f32 = tsize::TOPBAR;
const MD_UNDER_BASELINE: f32 = 5.;

fn sidebar_row(id: &'static str, compact: bool, dense: bool) -> folo_ui::Stateful<folo_ui::Div> {
    div()
        .id(id)
        .relative()
        .h(px(if dense { tsize::ROW_DENSE } else { tsize::ROW }))
        .flex_none()
        .px(px(if compact { 0. } else { 12. }))
        .flex()
        .items_center()
        .gap(px(12.))
        .rounded(px(radius::MD))
        .cursor_pointer()
}

fn titlebar_row() -> folo_ui::Div {
    div().h(px(TITLEBAR)).flex_none().flex().items_center().border_b_1()
}

/// Sidebar and palette destinations, in keyboard shortcut order.
pub(crate) struct NavEntry {
    pub(crate) label: &'static str,
    pub(crate) icon: &'static str,
    pub(crate) route: Route,
    pub(crate) keys: &'static [&'static str],
    shortcut: &'static str,
}

macro_rules! destination {
    ($label:literal, $icon:literal, $route:ident, $key:literal) => {
        NavEntry {
            label: $label,
            icon: concat!("icons/", $icon, ".svg"),
            route: Route::$route,
            keys: &["Ctrl", $key],
            shortcut: concat!("Ctrl ", $key),
        }
    };
}

pub(crate) const MAIN_NAV: [NavEntry; 9] = [
    destination!("Overview", "nav-overview", Overview, "1"),
    destination!("Datasets", "nav-datasets", Datasets, "2"),
    destination!("Runs", "nav-runs", Runs, "3"),
    destination!("Models", "nav-models", Models, "4"),
    destination!("Benchmarks", "nav-benchmarks", Benches, "5"),
    destination!("Playground", "nav-playground", Playground, "6"),
    destination!("Labeling", "nav-labeling", LabelJobs, "7"),
    destination!("World Models", "nav-world", World, "8"),
    destination!("RL", "zap", Rl, "9"),
];
pub(crate) const SETTINGS_NAV: NavEntry = destination!("Settings", "settings", Settings, ",");

fn live_tip(r: &Run, stale: bool) -> String {
    format!("{}{} · epoch {} / {}", if stale { "Last known · " } else { "" }, r.name, r.epoch, r.epochs)
}
fn live_pct(r: &Run) -> String {
    format!("{}%", r.progress_percent())
}

/// Displayed seconds. Beyond two minutes, refresh only when the displayed minute changes.
pub(super) fn sidebar_eta(r: &Run, stale: bool) -> Option<u64> {
    let settled = r.epoch > 1
        || (r.steps_per_epoch > 0 && r.step >= r.steps_per_epoch)
        || (r.epochs == 1 && r.progress() >= 0.5);
    let s = r.eta_s.filter(|s| !stale && settled && s.is_finite() && *s >= 0.)?.round() as u64;
    Some(if s < 120 { s } else { s.div_ceil(60).saturating_mul(60) })
}

fn eta_label(seconds: u64) -> String {
    if (120..3600).contains(&seconds) {
        format!("{}m left", seconds / 60)
    } else {
        format!("{} left", time::duration(seconds as f64))
    }
}

/// Public numbers only. Run names and IDs can contain private information.
fn live_status(r: &Run, stale: bool) -> SharedString {
    let prefix = if stale { "Last known, " } else { "" };
    let mut value = format!("{prefix}epoch {} of {}, {} complete", r.epoch, r.epochs, live_pct(r));
    if let Some(eta) = sidebar_eta(r, stale) {
        value.push_str(", ");
        value.push_str(&eta_label(eta));
    }
    value.into()
}

impl FoloApp {
    // A focus key such as "stop-confirm" or "model-export" can refer to a different
    // record after navigation. Keep this context private, including the connection epoch.
    #[cfg(windows)]
    pub(super) fn control_scope(&self) -> u64 {
        use super::DeleteTarget;
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut scope = DefaultHasher::new();
        self.backend_gen.hash(&mut scope);
        // Invalidate an old training link when another run takes its place.
        self.store.live_run().map(|r| &r.id).hash(&mut scope);
        std::mem::discriminant(&self.route).hash(&mut scope);
        match &self.route {
            Route::Dataset(id)
            | Route::Run(id)
            | Route::Model(id)
            | Route::Bench(id)
            | Route::BenchCompare(id) => id.hash(&mut scope),
            Route::LabelJob(id) => {
                // The same box index can refer to a different annotation after an edit or frame change.
                id.hash(&mut scope);
                self.label.selected_image.hash(&mut scope);
                self.label.editor.image_id.hash(&mut scope);
                self.label.editor.expect_rev.hash(&mut scope);
                self.label.editor.draft_gen.hash(&mut scope);
                // A class action targets the current selection, even between identical boxes.
                self.label.selected_box.as_ref().map(|b| b.index).hash(&mut scope);
            }
            Route::BenchEntry(b, e) => (b, e).hash(&mut scope),
            _ => {}
        }
        self.confirm_stop.hash(&mut scope);
        self.cloud.disconnect.as_ref().map(|c| &c.id).hash(&mut scope);
        self.cloud.terminate.as_ref().map(|c| &c.id).hash(&mut scope);
        if let Some(target) = &self.confirm_delete {
            std::mem::discriminant(target).hash(&mut scope);
            let (DeleteTarget::Dataset(id) | DeleteTarget::Run(id)) = target;
            id.hash(&mut scope);
        }
        scope.finish()
    }

    fn drag_strip(&self, id: &'static str, cx: &mut Context<Self>) -> folo_ui::Stateful<folo_ui::Div> {
        div()
            .id(id)
            .window_control_area(WindowControlArea::Drag)
            .occlude()
            .capture_any_mouse_down(self.leave_kb(cx))
    }

    pub(super) fn sidebar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let forced_compact = window.viewport_size().width < px(1120.);
        let compact = self.sidebar_compact(window);
        let section = self.route.section();
        let live = self.store.live_run().cloned();
        let counts = if self.store.health.error().is_some() {
            RunsBadge::default()
        } else {
            self.store.runs.ready().map_or(RunsBadge::default(), |r| RunsBadge::of(r))
        };
        let short = window.viewport_size().height < px(680.);
        let mut items: Vec<AnyElement> = MAIN_NAV
            .into_iter()
            .map(|e| {
                let sec = e.route.section();
                let badge = (sec == Section::Runs && counts.total() > 0).then_some(counts);
                let active = section == sec;
                self.nav_item(e, active, badge, compact, short, window, cx)
            })
            .collect();
        // Short windows and the rail get a rule instead of headings to keep full-size targets.
        let tools = items.split_off(4);
        let labels = !compact && !short;
        let group = |name: &'static str, rows: Vec<AnyElement>, second: bool| {
            div()
                .flex()
                .flex_col()
                .gap(px(2.))
                .flex_none()
                .when(labels, |d| {
                    d.child(
                        text(ty::SM, t.text_tertiary)
                            .font_weight(FontWeight::MEDIUM)
                            .px(px(12.))
                            .pt(px(if second { 20. } else { 8. }))
                            .pb(px(6.))
                            .child(name),
                    )
                })
                .when(!labels && second, |d| {
                    d.child(div().h(px(1.)).mx(px(8.)).my(px(8.)).bg(t.line_default))
                })
                .children(rows)
        };
        let settings = self.nav_item(SETTINGS_NAV, section == Section::Settings, None, compact, short, window, cx);
        let live_card = live.map(|r| self.live_card(&r, compact, window, cx));
        let brand = self
            .drag_strip("brand", cx)
            .h(px(TITLEBAR))
            .flex_none()
            .flex()
            .items_center()
            .gap(px(10.))
            .px(px(if compact { 0. } else { 20. }))
            .when(compact, |d| d.justify_center().child(logo(&t, 24.)))
            .when(!compact, |d| {
                d.child(
                    div()
                        .flex()
                        .items_end()
                        .gap(px(8.))
                        .child(div().pb(px(MD_UNDER_BASELINE)).child(wordmark(&t, 24.)))
                        .child(
                            text(ty::MD, t.text_secondary).font_weight(FontWeight::MEDIUM).child("Desktop"),
                        ),
                )
            });
        let health = self.connection_line(compact, window, cx).into_any_element();
        let toggle = (!forced_compact).then(|| self.sidebar_toggle(compact, window, cx));
        div()
            .w(px(if compact { tsize::SIDEBAR_COLLAPSED } else { tsize::SIDEBAR }))
            .flex_none()
            .h_full()
            .flex()
            .flex_col()
            .bg(t.bg_panel)
            .border_r_1()
            .border_color(t.line_subtle)
            .child(brand)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_none()
                    .px(px(8.))
                    .pt(px(8.))
                    .child(group("Workspace", items, false))
                    .child(group("Tools", tools, true)),
            )
            .child(div().flex_1())
            .children(live_card)
            .child(div().flex().flex_col().gap(px(2.)).px(px(8.)).pb(px(4.)).child(settings))
            .child(
                div()
                    .mx(px(8.))
                    .flex_none()
                    .flex()
                    .items_center()
                    .min_h(px(tsize::TOPBAR))
                    .py(px(8.))
                    .gap(px(4.))
                    .when(compact, |d| d.flex_col().justify_center())
                    .border_t_1()
                    .border_color(t.line_subtle)
                    .child(health)
                    .children(toggle),
            )
    }

    fn sidebar_toggle(
        &self,
        compact: bool,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let (label, icon_path) = if compact {
            ("Expand sidebar", "icons/sidebar-open.svg")
        } else {
            ("Collapse sidebar", "icons/sidebar-close.svg")
        };
        let ring = self.ring(&self.fh("nav-sidebar-toggle", cx), window);
        let el = div()
            .id("nav-sidebar-toggle")
            .relative()
            .size(px(tsize::CONTROL_MD))
            .flex_none()
            .center()
            .cursor_pointer()
            .rounded(px(radius::MD))
            .accessible(label, AccessibleRole::Button)
            .hover(|s| s.bg(t.bg_hover))
            .active(|s| s.bg(t.bg_active))
            .tooltip(crate::controls::tip(label, Some("Ctrl B")))
            .when(ring, |d| d.child(crate::controls::focus_tip(&t, format!("{label} · Ctrl B"), 28.)))
            .child(icon(icon_path, 16., t.text_tertiary));
        self.bind(
            el,
            "nav-sidebar-toggle",
            radius::MD,
            window,
            cx,
            act(|this, w, cx| this.toggle_sidebar(w, cx)),
        )
        .into_any_element()
    }

    fn nav_item(
        &mut self,
        entry: NavEntry,
        active: bool,
        badge: Option<RunsBadge>,
        compact: bool,
        dense: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let id = entry.route.section().nav_id();
        let ring = self.ring(&self.fh(id, cx), window);
        let tip_text: SharedString = badge.map_or_else(|| entry.label.into(), |b| b.text(entry.label).into());
        let route = entry.route;
        let el = sidebar_row(id, compact, dense)
            .accessible(entry.label, AccessibleRole::Link { current: active })
            .when(active, |d| d.bg(t.accent_muted).child(select_bar(&t).top(px(9.)).bottom(px(9.)).w(px(3.))))
            .when(!active, |d| d.hover(|s| s.bg(t.bg_hover)))
            .active(|s| s.bg(t.bg_active));
        self.bind_activate(
            el,
            id,
            radius::MD,
            window,
            cx,
            act(move |this, w, cx| this.navigate(route.clone(), w, cx)),
        )
        .when(compact && ring, |d| {
            d.child(crate::controls::focus_tip(&t, format!("{} · {}", entry.label, entry.shortcut), 34.))
        })
        .when(compact, |d| d.justify_center())
        .tooltip(crate::controls::tip(tip_text, Some(entry.shortcut)))
        .child(icon(entry.icon, 18., if active { t.accent_text } else { t.text_secondary }))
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
                text(ty::MD, if active { t.text_primary } else { t.text_secondary })
                    .when(active, |d| d.font_weight(FontWeight::SEMIBOLD))
                    .flex_1()
                    .child(entry.label),
            )
            .when_some(badge, |d, b| {
                d.child(
                    text(ty::SM, if active { t.on_accent_fill() } else { t.accent_text })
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
                        .bg(if active { t.accent_fill() } else { t.accent_muted })
                        .child(b.total().to_string()),
                )
            })
        })
        .into_any_element()
    }

    fn live_card(
        &mut self,
        r: &Run,
        compact: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (t, id) = (theme(cx), r.id.clone());
        let stale = self.store.run_is_stale(r);
        let ink = if stale { t.text_tertiary } else { t.accent_fill() };
        let nav = act(move |this, w, cx| this.navigate(Route::Run(id.clone()), w, cx));
        let card = div()
            .id(if compact { "live-rail" } else { "live-mini" })
            .when(window.accessibility_requested(), |d| {
                d.accessible("Training run", AccessibleRole::StatusLink { value: live_status(r, stale) })
            })
            .flex()
            .flex_col()
            .justify_center()
            .rounded(px(radius::MD))
            .bg(t.bg_raised)
            .border_1()
            .cursor_pointer()
            .active(|s| s.bg(t.bg_active))
            .tooltip(crate::controls::tip(live_tip(r, stale), None));
        if compact {
            let el = card
                .mx(px(10.))
                .mb(px(8.))
                .h(px(40.))
                .items_center()
                .gap(px(5.))
                .border_color(t.line_subtle)
                .hover(|s| s.border_color(t.line_default))
                .child(text(ty::SM, t.text_secondary).tnum().child(live_pct(r)))
                .child(div().w(px(24.)).child(progress(&t, r.progress(), ink, 2.)));
            return self.bind(el, "live-rail", radius::MD, window, cx, nav).into_any_element();
        }
        let el = card
            .relative()
            .mx(px(8.))
            .mb(px(12.))
            .h(px(80.))
            .flex_none()
            .px(px(10.))
            .gap(px(6.))
            .border_color(t.line_default)
            .hover(|s| s.bg(t.bg_hover));
        self.bind_activate(el, "live-mini", radius::MD, window, cx, nav)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .when(!stale, |d| d.child(status_mark(StatusKind::Running, ink, "nav-live")))
                    .child(
                        text(ty::SM, if stale { t.text_secondary } else { t.accent_text })
                            .font_weight(FontWeight::MEDIUM)
                            .flex_1()
                            .child(if stale { "Last known" } else { "Training" }),
                    )
                    .when_some(sidebar_eta(r, stale), |d, eta| {
                        d.child(text(ty::SM, t.text_secondary).tnum().child(eta_label(eta)))
                    }),
            )
            .child(
                div()
                    .row()
                    .gap(px(8.))
                    .child(
                        text(ty::BASE, t.text_primary)
                            .font_weight(FontWeight::MEDIUM)
                            .flex_1()
                            .min_w_0()
                            .ellipsis()
                            .child(r.name.clone()),
                    )
                    .child(text(ty::SM, t.text_secondary).tnum().child(live_pct(r))),
            )
            .child(progress(&t, r.progress(), ink, 4.))
            .into_any_element()
    }

    fn connection_line(&self, compact: bool, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let (color, glyph, label): (_, &'static str, SharedString) = match &self.store.health {
            _ if self.connecting.is_some() => {
                (t.warning_solid, "icons/refresh-cw.svg", self.connecting.clone().unwrap_or_default())
            }
            Load::Ready(h) if self.server_mode == super::ServerMode::Mock => {
                (t.text_tertiary, "icons/demo.svg", format!("Demo data · v{}", h.version).into())
            }
            Load::Ready(h) => (
                t.success_solid,
                "icons/circle-check.svg",
                format!("{} · v{}", self.store.api.describe(), h.version).into(),
            ),
            Load::Failed(e) => {
                let text = match e.code.as_str() {
                    "unauthorized" => "Server needs a token",
                    _ if e.is_bad_address() => "Not a server address",
                    "not_folo" => "Not a FOLO server",
                    _ => "Server unreachable",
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
            .h(px(tsize::CONTROL_MD))
            .rounded(px(radius::MD))
            .when(compact, |d| d.w(px(tsize::CONTROL_MD)).flex_none())
            .when(!compact, |d| d.flex_1().min_w_0())
            .flex()
            .items_center()
            .gap(px(8.))
            .px(px(if compact { 0. } else { 8. }))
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
                d.child(icon(glyph, 14., color))
                    .child(text(ty::SM, t.text_secondary).flex_1().min_w_0().ellipsis().child(label))
            });
        self.bind(
            el.accessible("Connection settings", AccessibleRole::Link { current: false }),
            "connection",
            radius::MD,
            window,
            cx,
            act(|this, w, cx| this.navigate(Route::Settings, w, cx)),
        )
    }

    /// Keep the destination when a labeling draft defers navigation until the next frame.
    pub(super) fn open_keyboard_shortcuts(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.label_route_has_renderable_dirty_draft() {
            self.label.editor.pending_switch = Some(crate::label::PendingImageSwitch::Shortcuts);
            return cx.notify();
        }
        self.navigate(Route::Settings, window, cx);
        self.close_menus();
        self.reveal_shortcuts = true;
        self.focus_key("set-jump-Shortcuts", window, cx);
        cx.notify();
    }

    pub(super) fn titlebar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = theme(cx);
        let crumbs = self.breadcrumbs();
        let (maximized, fullscreen) = (window.is_maximized(), window.is_fullscreen());
        let search = div()
            .id("titlebar-search")
            .accessible("Search and commands", AccessibleRole::Button)
            .relative()
            .w(px(if window.viewport_size().width < px(1120.) { 256. } else { 320. }))
            .h(px(tsize::CONTROL_LG))
            .mr(px(12.))
            .px(px(8.))
            .flex()
            .items_center()
            .gap(px(8.))
            .rounded(px(radius::MD))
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
                radius::MD,
                window,
                cx,
                act(|this, w, cx| this.open_palette(w, cx)),
            )
            .child(icon("icons/search.svg", 16., t.text_secondary))
            .child(text(ty::BASE, t.text_secondary).flex_1().child("Search and commands"))
            .child(shortcut(&t, &["Ctrl", "K"]));
        let shortcuts = self.icon_button(
            "titlebar-shortcuts",
            "icons/keyboard.svg",
            "Keyboard shortcuts",
            window,
            cx,
            act(Self::open_keyboard_shortcuts),
        );
        let (glyph, tip, next) = match self.theme_prefs.mode {
            ModePref::Dark => ("icons/moon.svg", "Dark mode · switch to light", ModePref::Light),
            ModePref::Light => ("icons/sun.svg", "Light mode · follow system", ModePref::System),
            ModePref::System => ("icons/monitor.svg", "System mode · switch to dark", ModePref::Dark),
        };
        let theme_button = self.icon_button(
            "titlebar-theme",
            glyph,
            tip,
            window,
            cx,
            act(move |this, _, cx| this.set_mode(next, cx)),
        );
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
            .bg(t.bg_panel)
            .border_color(t.line_default)
            .child(
                self.drag_strip("titlebar-drag", cx)
                    .flex_1()
                    .h_full()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .pl(px(self.gutter() - 4.))
                    .children(crumbs.into_iter().enumerate().map(|(i, (label, route))| {
                        let (last, shrinks) = (route.is_none(), i > 0);
                        let crumb = div()
                            .id(("crumb", i))
                            .when_some(label.as_static(), |d, name| {
                                d.accessible(name, AccessibleRole::Link { current: false })
                            })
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
            .child(shortcuts)
            .child(div().w(px(1.)).h(px(20.)).mx(px(8.)).bg(t.line_default))
            .child(theme_button.mr(px(8.)))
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
            .child(self.drag_strip("caption-drag", cx).flex_1().h_full())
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
        let pair =
            |root: &'static str, r: Route, leaf: SharedString| vec![(root.into(), Some(r)), (leaf, None)];
        let bench_pair = |b: &String, leaf: SharedString| {
            vec![
                ("Benchmarks".into(), Some(Route::Benches)),
                (self.bench_name(b).into(), Some(Route::Bench(b.clone()))),
                (leaf, None),
            ]
        };
        match &self.route {
            Route::Dataset(id) => pair("Datasets", Route::Datasets, self.store.dataset_name(id).into()),
            Route::Run(id) => pair(
                "Runs",
                Route::Runs,
                self.store.run(id).map_or_else(|| id.clone(), |r| r.name.clone()).into(),
            ),
            Route::RunCompare => pair("Runs", Route::Runs, "Compare".into()),
            Route::Model(id) => pair(
                "Models",
                Route::Models,
                self.store.model(id).map_or_else(|| id.clone(), |m| m.name.clone()).into(),
            ),
            Route::ModelCompare => pair("Models", Route::Models, "Compare".into()),
            Route::Bench(id) => pair("Benchmarks", Route::Benches, self.bench_name(id).into()),
            Route::BenchEntry(b, e) => bench_pair(b, self.bench_entry_name(b, e).into()),
            Route::BenchCompare(b) => bench_pair(b, "Compare".into()),
            Route::LabelJob(id) => pair("Labeling", Route::LabelJobs, self.label_job_name(id).into()),
            Route::Rl => vec![],
            _ => vec![],
        }
    }
}

fn brand_mark(t: &Theme, path: &'static str, accent: &'static str, w: f32, h: f32) -> impl IntoElement {
    let layer = |p, color| folo_ui::svg().path(p).w(px(w)).h(px(h)).text_color(color);
    div()
        .relative()
        .w(px(w))
        .h(px(h))
        .flex_none()
        .child(layer(path, t.text_primary))
        .child(layer(accent, t.accent_line).absolute().top_0().left_0())
}

/// The compact mark and its open ring, tinted with the current theme.
pub fn logo(t: &Theme, size: f32) -> impl IntoElement {
    brand_mark(t, "icons/logo-mark.svg", "icons/logo-mark-accent.svg", size, size)
}

fn wordmark(t: &Theme, h: f32) -> impl IntoElement {
    brand_mark(t, "icons/logo-wordmark.svg", "icons/logo-wordmark-accent.svg", h * 207. / 93., h)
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
    use super::{Route, RunsBadge};
    use crate::app::test_helpers::AppHarness;

    #[test]
    fn short_sidebar_keeps_tools_training_and_connection_clickable() {
        for (width, x) in [(960., 28.), (1120., 105.)] {
            let mut h = AppHarness::open_at(width, 620.);
            h.settle();
            let live = h.read(|app| app.store.live_run().unwrap().id.clone());
            h.click_n(x, 327., 1);
            h.check_eq(|app| app.route.clone(), Route::Rl);
            h.settle();
<<<<<<< HEAD
            h.click_n(x, 500., 1);
=======
            h.click_n(x, if width < 1120. { 516. } else { 456. }, 1);
>>>>>>> 441c79817 (rl: add agent-generated RL environments for any base model)
            h.check_eq(|app| app.route.clone(), Route::Run(live));
            h.settle();
            h.click_n(x, 596., 1);
            h.check_eq(|app| app.route.clone(), Route::Settings);
        }
    }

    #[test]
    fn training_status_exposes_public_progress_and_only_a_fresh_eta() {
        let mut h = AppHarness::open_at(1280., 800.);
        h.settle();
        let mut run = h.read(|app| app.store.live_run().unwrap().clone());
        run.name = "private-name".into();
        run.id = "private-id".into();
        run.eta_s = Some(721.);
        let status = super::live_status(&run, false);
        assert!(status.ends_with("% complete, 13m left"));
        assert!(!status.contains("private"));
        let stale = super::live_status(&run, true);
        assert!(stale.starts_with("Last known, epoch ") && stale.ends_with("% complete"));
    }

    #[test]
    fn titlebar_cycles_modes_and_opens_the_keyboard_reference() {
        use crate::theme::ModePref;
        let mut h = AppHarness::open_at(960., 620.);
        h.act_settle(|t, cx| t.set_mode(ModePref::Dark, cx));
        for next in [ModePref::Light, ModePref::System, ModePref::Dark] {
            h.activate_settle("titlebar-theme");
            h.check_eq(|t| t.theme_prefs.mode, next);
        }
        h.activate_settle("titlebar-shortcuts");
        h.check_eq(|t| t.route.clone(), Route::Settings);
        assert!(h.is_focused("set-jump-Shortcuts"));
        let from_titlebar = h.read(|t| t.page_scroll.offset().y);
        assert!(from_titlebar < folo_ui::px(-400.));
        assert!(!h.read(|t| t.reveal_shortcuts));
        h.activate_settle("set-jump-Connection");
        h.activate_settle("set-jump-Shortcuts");
        assert_eq!(h.read(|t| t.page_scroll.offset().y), from_titlebar);
    }

    #[test]
    fn the_runs_badge_counts_training_and_queued_runs() {
        let b = RunsBadge { training: 1, queued: 2 };
        assert_eq!(b.total(), 3);
        assert_eq!(b.text("Runs"), "Runs · 1 training · 2 queued");
        assert_eq!(RunsBadge { training: 0, queued: 1 }.text("Runs"), "Runs · 1 queued");
        assert_eq!(RunsBadge::default().total(), 0);
    }
}
