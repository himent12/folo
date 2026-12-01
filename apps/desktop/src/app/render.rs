//! Root view rendering: title bar, sidebar, page, overlays, key-hint strip, and window key/drop handlers.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Context, Hsla, InteractiveElement, IntoElement, ParentElement, Render, SharedString, Styled, Window, div,
    px,
};

use crate::theme::{Theme, theme, ty};
use crate::ui::*;

use super::focus::REVEAL;
use super::{
    Back, Dismiss, FocusNext, FocusPrev, FoloApp, Forward, GoBenchmarks, GoDatasets, GoLabeling, GoModels,
    GoOverview, GoPlayground, GoRuns, GoSettings, NewRunAction, NextRegion, OpenImage, OpenPalette,
    PrevRegion, Route, Submit, ToggleFullscreen, ToggleSidebar, ToggleTheme,
};

impl FoloApp {
    /// True when the connection-lost strip should show below the title bar.
    pub(crate) fn lost_banner_shown(&self) -> bool {
        self.store.unreachable() && self.connecting.is_none() && !self.store.bad_address()
    }

    /// Toggles manual sidebar collapse on wide viewports (`>= 1120 px`).
    pub(super) fn toggle_sidebar(&mut self, window: &Window, cx: &mut Context<Self>) {
        if window.viewport_size().width >= px(1120.) {
            self.sidebar_collapsed = !self.sidebar_collapsed;
            cx.notify();
        }
    }

    fn run_without_modal(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>),
    ) {
        if !self.modal_open() {
            if self.palette.is_some() {
                self.close_palette(window, cx);
            }
            f(self, window, cx);
        }
    }

    fn run_unblocked(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>),
    ) {
        if !self.modal_open() && self.palette.is_none() {
            f(self, window, cx);
        }
    }

    fn focus_step(&mut self, forward: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.close_menus();
        self.kb = true;
        self.cycle_focus(forward, window, cx);
        cx.notify();
    }

    fn pan_play(&mut self, dx: f32, dy: f32) {
        self.play_pan.0 += dx;
        self.play_pan.1 += dy;
        self.play_drag = None;
        if let (Some(b), Some(img)) = (self.play_view.get(), self.play_image.as_ref()) {
            self.play_pan = crate::viz::clamp_pan(
                b,
                img.width as f32,
                img.height as f32,
                crate::viz::Fit::Contain,
                self.play_zoom,
                self.play_pan,
            );
        }
    }

    fn handle_root_key_down(
        &mut self,
        ev: &folo_ui::KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = ev.keystroke.key.as_str();
        if matches!(key, "enter" | "space") && !self.kb {
            self.kb = true;
            cx.notify();
        }
        let m = &ev.keystroke.modifiers;
        let plain = !(m.control || m.alt || m.platform || m.shift);
        if matches!(key, "pageup" | "pagedown")
            && plain
            && self.palette.is_none()
            && self.inspector.is_none()
            && self.menu_open.is_none()
            && !self.export_open
        {
            if let Some(s) = self.menu_scroll_handle() {
                let (y, max) = (-s.offset().y, s.max_offset().height);
                if max > px(0.) {
                    let page = (s.bounds().size.height - px(32.)).max(px(32.));
                    let to = if key == "pageup" { y - page } else { y + page };
                    s.set_offset(folo_ui::point(s.offset().x, -to.clamp(px(0.), max)));
                    cx.stop_propagation();
                    cx.notify();
                }
            }
            return;
        }
        if self.any_text_input_focused(window, cx)
            || self.modal_open()
            || self.palette.is_some()
            || self.menu_open.is_some()
        {
            return;
        }
        if self.route == Route::Playground
            && (self.play_image.is_some() || self.play_batch.is_active())
            && !(m.control || m.alt || m.platform)
        {
            let d = if m.shift { 128. } else { 32. };
            let (has_img, has_batch) = (self.play_image.is_some(), self.play_batch.is_active());
            let zoomed = has_img && self.play_zoom > 1.0;
            match key {
                "left" if zoomed => self.pan_play(d, 0.),
                "right" if zoomed => self.pan_play(-d, 0.),
                "up" if zoomed => self.pan_play(0., d),
                "down" if zoomed => self.pan_play(0., -d),
                "left" | "[" if has_batch => self.step_play_batch(-1, cx),
                "right" | "]" if has_batch => self.step_play_batch(1, cx),
                "+" | "=" if has_img => self.play_zoom_by(1.4, cx),
                "-" if has_img => self.play_zoom_by(1.0 / 1.4, cx),
                "0" if has_img => (self.play_zoom, self.play_pan, self.play_drag) = (1.0, (0., 0.), None),
                _ => return,
            }
            cx.stop_propagation();
            cx.notify();
            return;
        }
        if let Route::LabelJob(job_id) = self.route.clone()
            && self.label.new_job.is_none()
            && self.label.add_folder.is_none()
            && self.label.export_ds.is_none()
        {
            let handled = if m.control && !m.alt && !m.platform {
                self.handle_label_review_shortcut(&job_id, key, m.shift, cx)
            } else if !(m.control || m.alt || m.platform) {
                self.handle_label_review_key(&job_id, key, cx)
            } else {
                false
            };
            if handled {
                cx.stop_propagation();
                cx.notify();
            }
        }
    }

    fn handle_submit(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.confirm_close.is_some() {
            return;
        }
        if self.close_menus() {
            return cx.notify();
        }
        if self.cloud.connect.is_some() {
            self.submit_connect(w, cx);
        } else if self.new_run.is_some() {
            self.submit_new_run(w, cx);
        } else if self.synth.is_some() {
            self.submit_synth(w, cx);
        } else if !self.modal_open() && self.palette.is_none() && !self.submit_label_form(cx) {
            self.submit_bench_form(cx);
        }
    }

    fn sync_pending_frame(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(r) = self.route_pending.take() {
            self.navigate(r, window, cx);
        }
        if let Some(nav) = self.label.pending_nav.take() {
            match nav {
                crate::label::PendingRouteNav::Navigate(r) => self.navigate(r, window, cx),
                crate::label::PendingRouteNav::Back => self.back(window, cx),
                crate::label::PendingRouteNav::Forward => self.forward(window, cx),
                crate::label::PendingRouteNav::CloseWindow => {
                    if self.should_close(window, cx) {
                        window.remove_window();
                    }
                }
            }
        }
        self.sync_frame_appearance(window);
        if std::mem::take(&mut self.restore_pending) && self.confirm_close.is_none() {
            self.restore_focus(window);
        }
        if self.scroll_end_pending > 0 {
            self.scroll_end_pending -= 1;
            let max = self.page_scroll.max_offset().height;
            self.page_scroll.set_offset(folo_ui::point(px(0.), -max));
            window.request_animation_frame();
        }
        if self.reveal_pending > 0 {
            self.reveal_pending -= 1;
            REVEAL.with(|r| *r.borrow_mut() = Some(vec![self.page_scroll.clone()]));
            window.request_animation_frame();
        }
        if self.open_new_run_pending
            && self.confirm_close.is_none()
            && (self.store.datasets.ready().is_some() || self.store.datasets.error().is_some())
        {
            self.open_new_run_pending = false;
            self.open_new_run(None, window, cx);
        }
        let activations = window.window_activations();
        if activations != self.window_activations {
            self.window_activations = activations;
            match &self.route {
                Route::Overview | Route::Datasets => {
                    self.refresh_list_if_idle(super::lists::List::Datasets, cx);
                    self.ds_recheck.extend(
                        self.store
                            .dataset
                            .iter()
                            .filter(|(id, l)| !l.is_loading() && !self.ds_reads.contains_key(id.as_str()))
                            .map(|(id, _)| id.clone()),
                    );
                }
                Route::Dataset(id) if !self.ds_reads.contains_key(id) => {
                    self.ds_recheck.insert(id.clone());
                }
                _ => {}
            }
            if let Some(id) = self.inspector.as_ref().map(|i| &i.dataset)
                && !self.ds_reads.contains_key(id)
            {
                self.ds_recheck.insert(id.clone());
            }
        }
    }
}

impl Render for FoloApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_pending_frame(window, cx);
        self.narrow = window.viewport_size().width < px(1120.);
        self.last_scale_factor = window.scale_factor();
        self.shown_mode = if window.is_fullscreen() {
            crate::window_state::WindowMode::Fullscreen
        } else if window.is_maximized() {
            crate::window_state::WindowMode::Maximized
        } else {
            crate::window_state::WindowMode::Windowed
        };
        let t = theme(cx);
        self.ensure_core(cx);
        self.ensure_cloud(cx);
        let titlebar = self.titlebar(window, cx).into_any_element();
        let sidebar = self.sidebar(window, cx).into_any_element();
        *self.key_hint.borrow_mut() = None;
        if self.menu_open.is_some() || self.export_open {
            if self.menu_trigger_clipped_out()
                || (self.menu_trigger.get().is_some()
                    && self.reveal_pending == 0
                    && !super::focus::reveal_pending()
                    && self.menu_typeahead.scroll_moved(self.menu_scroll_offset()))
            {
                self.close_menus();
            }
        } else {
            self.menu_typeahead.reset_scroll_anchor();
        }
        let page = self.page(window, cx);
        let key_hint = self.key_hint.borrow_mut().take().filter(|_| self.kb && !self.modal_open());
        let overlays = self.overlays(window, cx);
        let lost = self.lost_banner_shown().then(|| lost_banner(&t, self.reached));
        let verify_focus = self.verify_focus.take().map(|expected| {
            let root = self.root_focus.clone();
            folo_ui::canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    if expected.is_focused(window) && !window.is_focus_mounted(&expected) {
                        window.focus(&root);
                    }
                },
            )
            .absolute()
        });
        div()
            .id("root")
            .key_context("FoloApp")
            .track_focus(&self.root_focus)
            .size_full()
            .flex()
            .font_family(crate::theme::SANS)
            .text_size(px(ty::BASE.size))
            .line_height(px(ty::BASE.line))
            .text_color(t.text_primary)
            .bg(t.bg_app)
            .on_action(cx.listener(|this, _: &OpenPalette, w, cx| this.open_palette(w, cx)))
            .on_action(cx.listener(|this, _: &NewRunAction, w, cx| {
                this.run_without_modal(w, cx, |this, w, cx| this.open_new_run(None, w, cx));
            }))
            .on_action(cx.listener(|this, _: &GoOverview, w, cx| this.nav_shortcut(Route::Overview, w, cx)))
            .on_action(cx.listener(|this, _: &GoDatasets, w, cx| this.nav_shortcut(Route::Datasets, w, cx)))
            .on_action(cx.listener(|this, _: &GoRuns, w, cx| this.nav_shortcut(Route::Runs, w, cx)))
            .on_action(cx.listener(|this, _: &GoModels, w, cx| this.nav_shortcut(Route::Models, w, cx)))
            .on_action(cx.listener(|this, _: &GoBenchmarks, w, cx| this.nav_shortcut(Route::Benches, w, cx)))
            .on_action(
                cx.listener(|this, _: &GoPlayground, w, cx| this.nav_shortcut(Route::Playground, w, cx)),
            )
            .on_action(cx.listener(|this, _: &GoLabeling, w, cx| this.nav_shortcut(Route::LabelJobs, w, cx)))
            .on_action(cx.listener(|this, _: &GoSettings, w, cx| this.nav_shortcut(Route::Settings, w, cx)))
            .on_action(cx.listener(|this, _: &ToggleTheme, _, cx| this.toggle_theme(cx)))
            .on_action(cx.listener(|this, _: &ToggleSidebar, w, cx| {
                this.run_unblocked(w, cx, |this, w, cx| this.toggle_sidebar(w, cx));
            }))
            .on_action(cx.listener(|_, _: &ToggleFullscreen, w, _| w.toggle_fullscreen()))
            .on_action(cx.listener(|this, _: &Back, w, cx| this.run_unblocked(w, cx, Self::back)))
            .on_action(cx.listener(|this, _: &Forward, w, cx| this.run_unblocked(w, cx, Self::forward)))
            .on_action(cx.listener(|this, _: &OpenImage, w, cx| {
                this.run_without_modal(w, cx, Self::pick_image);
            }))
            .on_action(cx.listener(|this, _: &Submit, w, cx| this.handle_submit(w, cx)))
            .on_action(cx.listener(|this, _: &FocusNext, w, cx| this.focus_step(true, w, cx)))
            .on_action(cx.listener(|this, _: &FocusPrev, w, cx| this.focus_step(false, w, cx)))
            .on_action(cx.listener(|this, _: &NextRegion, w, cx| this.cycle_region(true, w, cx)))
            .on_action(cx.listener(|this, _: &PrevRegion, w, cx| this.cycle_region(false, w, cx)))
            .on_action(cx.listener(|this, _: &Dismiss, w, cx| this.dismiss(w, cx)))
            .capture_key_down(cx.listener(|this, ev: &folo_ui::KeyDownEvent, _, cx| {
                this.pointer_moved = false;
                if matches!(
                    ev.keystroke.key.as_str(),
                    "up" | "down" | "left" | "right" | "home" | "end" | "pageup" | "pagedown"
                ) && !this.kb
                {
                    this.kb = true;
                    cx.notify();
                }
            }))
            .on_key_down(cx.listener(Self::handle_root_key_down))
            .capture_any_mouse_down(self.leave_kb(cx))
            .on_drop(cx.listener(|this, paths: &folo_ui::ExternalPaths, w, cx| {
                this.play_drop_hover = false;
                if this.modal_open() {
                    return this.toast(
                        Tone::Info,
                        "Close the dialog first",
                        Some("Then drop the image again.".into()),
                        cx,
                    );
                }
                if let Some(why) = this.open_image_blocked() {
                    return this.toast(Tone::Neutral, "Can't open an image yet", Some(why.into()), cx);
                }
                if !paths.paths().is_empty() {
                    let req = this.open_request();
                    this.open_play_paths(paths.paths().to_vec(), req, w, cx);
                }
            }))
            .child(Self::press_tracker(cx))
            .child(Self::drag_tracker(cx))
            .children(verify_focus)
            .child(sidebar)
            .child(
                div().flex_1().min_w_0().h_full().flex().flex_col().child(titlebar).children(lost).child(
                    div()
                        .id("page-region")
                        .track_focus(&self.fh("page-region", cx).tab_stop(false))
                        .flex_1()
                        .min_h_0()
                        .relative()
                        .child(page)
                        .when_some(key_hint, |d, h| {
                            d.child(key_hint_strip(&t, h).absolute().left_0().right_0().bottom_0())
                        }),
                ),
            )
            .children(overlays)
            .when(!window.is_maximized() && !window.is_fullscreen(), |d| {
                d.child(
                    div()
                        .id("resize-top")
                        .absolute()
                        .top_0()
                        .left_0()
                        .right_0()
                        .h(px(crate::theme::layout::DESKTOP_RESIZE_EDGE))
                        .occlude()
                        .capture_any_mouse_down(self.leave_kb(cx)),
                )
            })
    }
}

fn strip_bar(
    id: &'static str,
    h: f32,
    icon_path: &'static str,
    icon_color: Hsla,
    text_color: Hsla,
    msg: impl Into<SharedString>,
) -> folo_ui::Stateful<folo_ui::Div> {
    div()
        .id(id)
        .flex_none()
        .h(px(h))
        .px(px(16.))
        .overflow_hidden()
        .flex()
        .items_center()
        .gap(px(8.))
        .child(icon(icon_path, 14., icon_color))
        .child(text(ty::SM, text_color).min_w_0().whitespace_nowrap().ellipsis().child(msg.into()))
}

fn lost_banner(t: &Theme, reached: bool) -> folo_ui::Stateful<folo_ui::Div> {
    strip_bar(
        "lost-connection",
        30.,
        "icons/refresh-cw.svg",
        t.warning_solid,
        t.warning_text,
        lost_text(reached),
    )
    .justify_center()
    .bg(t.warning_muted)
    .border_b_1()
    .border_color(crate::theme::alpha(t.warning_solid, 0.35))
}

pub(super) fn lost_text(reached: bool) -> &'static str {
    if reached { "Lost connection to folo serve, retrying…" } else { "Can't reach folo serve, retrying…" }
}

fn key_hint_strip(t: &Theme, keys: SharedString) -> folo_ui::Stateful<folo_ui::Div> {
    strip_bar("key-hint", 32., "icons/keyboard.svg", t.text_tertiary, t.text_secondary, keys)
        .border_t_1()
        .border_color(t.line_subtle)
        .bg(t.bg_panel)
}
