//! Root view rendering, page framing, pointer drag tracking, theme/appearance, and window close.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, App, Context, DispatchPhase, Hsla, InteractiveElement, IntoElement, MouseButton,
    MouseMoveEvent, MouseUpEvent, ParentElement, Render, SharedString, StatefulInteractiveElement, Styled,
    WeakEntity, Window, WindowAppearance, canvas, div, point, px,
};

use crate::theme::{Catalog, Mode, ModePref, Theme, alpha, size as tsize, theme, ty};
use crate::ui::*;

use super::navigation::REVEAL;
use super::{
    Back, Dismiss, FocusNext, FocusPrev, FoloApp, Forward, GoBenchmarks, GoDatasets, GoLabeling, GoModels,
    GoOverview, GoPlayground, GoRl, GoRuns, GoSettings, GoWorld, NewRunAction, NextRegion, OpenImage,
    OpenPalette, PrevRegion, Route, Submit, ToggleFullscreen, ToggleSidebar, ToggleTheme,
};

/// Whether an OS appearance is dark.
pub fn is_dark(a: WindowAppearance) -> bool {
    matches!(a, WindowAppearance::Dark | WindowAppearance::VibrantDark)
}

/// Registers `window`'s OS appearance listener so System mode follows live OS theme changes.
pub fn follow_system_appearance(window: &mut Window, this: WeakEntity<FoloApp>, cx: &App) {
    window.on_appearance_changed(cx, move |window, cx| {
        let dark = is_dark(window.appearance());
        this.update(cx, |app, cx| app.system_appearance_changed(dark, cx)).ok();
    });
}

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

    pub fn gutter(&self) -> f32 {
        if self.narrow { 16. } else { 24. }
    }

    pub fn sidebar_compact(&self, window: &Window) -> bool {
        self.sidebar_collapsed || window.viewport_size().width < px(1120.)
    }

    pub fn content_width(&self, window: &Window) -> f32 {
        let vw = f32::from(window.viewport_size().width);
        let side = if self.sidebar_compact(window) { tsize::SIDEBAR_COLLAPSED } else { tsize::SIDEBAR };
        (vw - side).min(crate::theme::layout::DESKTOP_CONTENT_MAX) - 2. * self.gutter()
    }

    fn page(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        match self.route.clone() {
            Route::Overview => self.overview(window, cx),
            Route::Datasets => self.datasets(window, cx),
            Route::Dataset(id) => self.dataset(&id, window, cx),
            Route::Runs => self.runs(window, cx),
            Route::Run(id) => self.run_view(&id, window, cx),
            Route::RunCompare => self.run_compare_view(window, cx),
            Route::Models => self.models(window, cx),
            Route::Model(id) => self.model_view(&id, window, cx),
            Route::ModelCompare => self.model_compare_view(window, cx),
            Route::Benches => self.benches(window, cx),
            Route::Bench(id) => self.bench_view(&id, window, cx),
            Route::BenchEntry(b, e) => self.bench_entry_view(&b, &e, window, cx),
            Route::BenchCompare(id) => self.bench_compare_view(&id, window, cx),
            Route::Playground => self.playground(window, cx),
            Route::LabelJobs => self.label_jobs_screen(window, cx),
            Route::LabelJob(id) => self.label_job_view(&id, window, cx),
            Route::World => self.world_screen(window, cx),
            Route::Rl => self.rl_screen(window, cx),
            Route::Settings => self.settings(window, cx),
        }
    }

    pub fn page_frame(
        &self,
        t: &Theme,
        header: impl IntoElement,
        body: impl IntoElement,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        div()
            .relative()
            .size_full()
            .child(
                div()
                    .id("page")
                    .size_full()
                    .overflow_y_scroll()
                    .track_scroll(&self.page_scroll)
                    .on_scroll_wheel(cx.listener(|this, _, window, cx| {
                        if window.default_prevented() && this.close_menus() {
                            cx.notify();
                        }
                    }))
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .max_w(px(crate::theme::layout::DESKTOP_CONTENT_MAX))
                            .mx_auto()
                            .flex()
                            .flex_col()
                            .gap(px(16.))
                            .px(px(self.gutter()))
                            .pt(px(20.))
                            .pb(px(32.))
                            .child(header)
                            .child(body),
                    )
                    .child(div().absolute().top_0().left_0().right_0().h(px(1.)).bg(alpha(t.bg_app, 0.0))),
            )
            .children(self.scroll_chrome(self.page_scroll.clone(), t.bg_app, 0., 0., cx))
            .into_any_element()
    }

    /// Captures move and left-button-up events across the window (even above `.occlude()` overlays).
    pub(crate) fn drag_tracker(cx: &mut Context<Self>) -> AnyElement {
        let view = cx.entity().downgrade();
        canvas(
            |_, _, _| {},
            move |_, _, window, _| {
                let (move_view, up_view) = (view.clone(), view.clone());
                window.on_mouse_event(move |ev: &MouseMoveEvent, phase, window, cx| {
                    if phase == DispatchPhase::Capture {
                        let _ = move_view.update(cx, |this: &mut Self, cx| this.on_drag_move(ev, window, cx));
                    }
                });
                window.on_mouse_event(move |ev: &MouseUpEvent, phase, window, cx| {
                    if phase == DispatchPhase::Capture && ev.button == MouseButton::Left {
                        let _ = up_view.update(cx, |this: &mut Self, cx| this.on_drag_end(ev, window, cx));
                    }
                });
            },
        )
        .absolute()
        .into_any_element()
    }

    fn finish_slider_drag(&mut self, cx: &mut Context<Self>) {
        if let Some(d) = self.drag.take() {
            if d.id == "play-iou" {
                self.on_play_iou_changed(cx);
            }
            cx.notify();
        }
    }

    fn step_label_drag(
        &mut self,
        pos: folo_ui::Point<folo_ui::Pixels>,
        active: bool,
        commit: bool,
        cx: &mut Context<Self>,
    ) -> bool {
        type UpdateFn = fn(&mut FoloApp, folo_ui::Point<folo_ui::Pixels>, &mut Context<FoloApp>);
        type FinishFn = fn(&mut FoloApp, &mut Context<FoloApp>);
        let ops: [(bool, UpdateFn, FinishFn); 2] = [
            (
                self.label.editor.transforming.is_some(),
                Self::update_label_box_transform,
                Self::finish_label_box_transform,
            ),
            (self.label.editor.drawing.is_some(), Self::update_label_box_draw, Self::finish_label_box_draw),
        ];
        let mut hit = false;
        for (on, update, finish) in ops {
            if on {
                hit = true;
                if active || commit {
                    update(self, pos, cx);
                }
                if !active {
                    finish(self, cx);
                }
            }
        }
        hit
    }

    pub fn on_drag_move(&mut self, ev: &MouseMoveEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if !self.pointer_moved {
            self.pointer_moved = true;
            cx.notify();
        }
        let left_down = ev.pressed_button == Some(MouseButton::Left);
        if self.scroll_drag.is_some() {
            if !left_down {
                self.scroll_drag = None;
                return cx.notify();
            }
            if let Some((handle, y0, off0)) = self.scroll_drag.as_ref()
                && let Some(g) = ThumbGeo::of(handle)
            {
                let to = (*off0 + (ev.position.y - *y0) * (g.max / (g.h - g.thumb).max(px(1.))))
                    .clamp(px(0.), g.max);
                handle.set_offset(point(handle.offset().x, -to));
                cx.notify();
            }
            return;
        }
        if self.step_label_drag(ev.position, left_down, false, cx) {
            return;
        }
        let Some(id) = self.drag.as_ref().map(|d| d.id) else { return };
        if !left_down {
            return self.finish_slider_drag(cx);
        }
        let Some(b) = self.slider_bounds.borrow().get(id).copied().filter(|b| b.size.width > px(0.)) else {
            return;
        };
        self.set_slider(id, ((ev.position.x - b.left()) / b.size.width).clamp(0.0, 1.0), cx);
    }

    fn on_drag_end(&mut self, ev: &MouseUpEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if self.scroll_drag.take().is_some()
            | self.play_drag.take().is_some()
            | self.inspector.as_mut().is_some_and(|i| i.drag_from.take().is_some())
        {
            cx.notify();
        }
        self.step_label_drag(ev.position, false, true, cx);
        self.finish_slider_drag(cx);
    }

    pub fn apply_theme(&mut self, cx: &mut Context<Self>) {
        let t = self.themes.resolve(&self.theme_prefs, self.system_dark);
        self.mode = t.mode;
        cx.set_global(t);
        cx.refresh_windows();
    }

    pub fn set_mode(&mut self, mode: ModePref, cx: &mut Context<Self>) {
        self.theme_prefs.mode = mode;
        self.apply_theme(cx);
    }

    pub fn toggle_theme(&mut self, cx: &mut Context<Self>) {
        self.theme_prefs.toggle(self.system_dark);
        self.apply_theme(cx);
    }

    pub fn pick_theme(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(mode) = self.themes.get(id).map(|e| e.mode) {
            self.theme_prefs.pick(mode, id);
            self.apply_theme(cx);
        }
    }

    pub fn system_appearance_changed(&mut self, dark: bool, cx: &mut Context<Self>) {
        if std::mem::replace(&mut self.system_dark, dark) != dark && self.theme_prefs.mode == ModePref::System
        {
            self.apply_theme(cx);
        }
    }

    pub fn reload_themes(&mut self, cx: &mut Context<Self>) {
        if self.themes_loading {
            return;
        }
        let folder = self.themes.folder.clone().unwrap_or_else(crate::theme::catalog::custom_folder);
        self.themes_loading = true;
        cx.notify();
        self.spawn_bg(
            cx,
            move || Catalog::load(&folder),
            |this, catalog, cx| {
                (this.themes, this.themes_loading) = (catalog, false);
                this.apply_theme(cx);
            },
        );
    }

    pub(crate) fn sync_frame_appearance(&mut self, window: &Window) {
        if self.frame_mode != Some(self.mode) {
            self.frame_mode = Some(self.mode);
            window.set_frame_appearance(Some(match self.mode {
                Mode::Dark => WindowAppearance::Dark,
                Mode::Light => WindowAppearance::Light,
            }));
        }
    }

    pub fn should_close(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.confirm_close.is_some() || self.close_checking {
            return false;
        }
        if self.label_route_has_renderable_dirty_draft() {
            self.label.editor.pending_switch = Some(crate::label::PendingImageSwitch::CloseWindow);
            cx.notify();
            return false;
        }
        let Some(url) = self.server_proc.as_mut().and_then(|p| p.running().then(|| p.url.clone())) else {
            self.save_window_state(window, cx);
            return true;
        };
        self.close_checking = true;
        self.spawn_bg_window(
            window,
            cx,
            move || crate::api::http::runs_now(&url).map(|r| crate::overlays::closing_stops(&r)),
            |this, stops, window, cx| {
                this.close_checking = false;
                if this.should_close_with(stops, window, cx) {
                    window.remove_window();
                }
            },
        );
        false
    }

    pub(crate) fn should_close_with(
        &mut self,
        stops: Option<Vec<String>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if stops.as_ref().is_some_and(|s| s.is_empty()) && !self.world.rl.busy() {
            self.save_window_state(window, cx);
            return true;
        }
        if self.confirm_close.is_none() {
            self.close_menus();
            (self.palette, self.confirm_stop, self.confirm_delete) = (None, None, None);
            (self.cloud.connect, self.cloud.disconnect, self.cloud.terminate) = (None, None, None);
            self.new_run_draft =
                self.new_run.take().and_then(|f| self.keep_draft(f)).or(self.new_run_draft.take());
            self.register = None;
            self.synth = None;
            self.take_inspector(cx);
            self.overlay_return = None;
            self.confirm_close = Some(stops.unwrap_or_default());
            window.focus(&self.fh("close-cancel", cx));
            cx.notify();
        }
        false
    }

    pub fn keep_open(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.confirm_close = None;
        window.focus(&self.root_focus);
        cx.notify();
    }

    pub fn close_now(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.save_window_state(window, cx);
        window.remove_window();
    }

    pub fn save_window_state(&self, window: &Window, cx: &App) {
        use crate::window_state::{Placement, State, WindowMode};
        let Some(path) = &self.state_path else { return };
        let (b, mode) = match window.window_bounds() {
            folo_ui::WindowBounds::Windowed(b) => (b, WindowMode::Windowed),
            folo_ui::WindowBounds::Maximized(b) => (b, WindowMode::Maximized),
            folo_ui::WindowBounds::Fullscreen(b) => (b, WindowMode::Fullscreen),
        };
        let mut state = State {
            window: Some(Placement {
                x: b.origin.x.into(),
                y: b.origin.y.into(),
                width: b.size.width.into(),
                height: b.size.height.into(),
                mode: crate::window_state::closing_mode(mode, self.shown_mode),
                display: window.display(cx).and_then(|d| d.uuid().ok()).map(|u| u.to_string()),
            }),
            spawn_server: Some(self.spawn_server),
            server_url: self.saved_server_url.as_deref().and_then(super::connection::persistable_server_url),
            reduce_motion: (self.reduce_motion != os_prefers_reduced_motion()).then_some(self.reduce_motion),
            sidebar_collapsed: Some(self.sidebar_collapsed),
            ..State::default()
        };
        state.set_theme_prefs(&self.theme_prefs);
        if let Err(e) = crate::window_state::save(path, &state) {
            eprintln!("folo-desktop: couldn't remember the window in {}: {e}", path.display());
        }
    }

    fn run_if_clear(
        &mut self,
        close_palette: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut Self, &mut Window, &mut Context<Self>),
    ) {
        if self.modal_open() || (!close_palette && self.palette.is_some()) {
            return;
        }
        if close_palette && self.palette.is_some() {
            self.close_palette(window, cx);
        }
        f(self, window, cx);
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
                    s.set_offset(point(s.offset().x, -to.clamp(px(0.), max)));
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
        if self.route == Route::ModelCompare && plain && key == "b" && self.model_compare.ids.len() >= 2 {
            if !ev.is_held {
                self.model_compare.ids.rotate_left(1);
                let key = format!("model-cmp-open-{}", self.model_compare.ids[0]);
                self.focus_key_and_reveal(&key, window, cx);
            }
            cx.stop_propagation();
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
            if ev.is_held && matches!(key, "a" | "A") && !(m.control || m.alt || m.platform) {
                cx.stop_propagation();
                return;
            }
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
        } else if self.register.is_some() {
            self.submit_register(cx);
        } else if self.synth.is_some() {
            self.submit_synth(w, cx);
        } else if !self.modal_open()
            && self.palette.is_none()
            && !self.submit_label_form(cx)
            && !self.submit_world_form(cx)
        {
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
                crate::label::PendingRouteNav::Shortcuts => self.open_keyboard_shortcuts(window, cx),
                crate::label::PendingRouteNav::Back => self.back(window, cx),
                crate::label::PendingRouteNav::Forward => self.forward(window, cx),
                crate::label::PendingRouteNav::RlLab => self.open_rl_lab(window, cx),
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
            self.page_scroll.set_offset(point(px(0.), -self.page_scroll.max_offset().height));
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
            let mut extra = Vec::new();
            match &self.route {
                Route::Overview | Route::Datasets => {
                    self.refresh_list_if_idle(super::lists::List::Datasets, cx);
                    extra.extend(
                        self.store.dataset.iter().filter(|(_, l)| !l.is_loading()).map(|(id, _)| id.clone()),
                    );
                }
                Route::Dataset(id) => extra.push(id.clone()),
                _ => {}
            }
            if let Some(i) = &self.inspector {
                extra.push(i.dataset.clone());
            }
            self.ds_recheck.extend(extra.into_iter().filter(|id| !self.ds_reads.contains_key(id)));
        }
    }
}

impl Render for FoloApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.sync_pending_frame(window, cx);
        self.narrow = window.viewport_size().width < px(1120.);
        self.last_scale_factor = window.scale_factor();
        self.shown_mode = match (window.is_fullscreen(), window.is_maximized()) {
            (true, _) => crate::window_state::WindowMode::Fullscreen,
            (false, true) => crate::window_state::WindowMode::Maximized,
            (false, false) => crate::window_state::WindowMode::Windowed,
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
                    && !super::navigation::reveal_pending()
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
        // Page construction may synchronize the selected image and its draft revision.
        // Publish the identity that belongs to this frame's controls.
        #[cfg(windows)]
        if window.accessibility_requested() {
            window.set_accessibility_scope(self.control_scope());
        }
        let lost = self.lost_banner_shown().then(|| lost_banner(&t, self.reached));
        let verify_focus = self.verify_focus.take().map(|expected| {
            let root = self.root_focus.clone();
            canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    if expected.is_focused(window) && !window.is_focus_mounted(&expected) {
                        window.focus(&root);
                    }
                },
            )
            .absolute()
        });
        let root = div()
            .id("root")
            .key_context("FoloApp")
            .track_focus(&self.root_focus)
            .size_full()
            .flex()
            .font_family(crate::theme::SANS)
            .text_size(px(ty::BASE.size))
            .line_height(px(ty::BASE.line))
            .text_color(t.text_primary)
            .bg(t.bg_app);
        macro_rules! on_actions {
            ($el:expr, nav: [$($na:ty => $nr:expr),* $(,)?], act: [$($aa:ty => |$t:ident, $w:ident, $c:ident| $body:expr),* $(,)?]) => {
                $el
                    $(.on_action(cx.listener(|this, _: &$na, w, cx| this.nav_shortcut($nr, w, cx))))*
                    $(.on_action(cx.listener(|$t, _: &$aa, $w, $c| $body)))*
            };
        }
        on_actions!(root,
            nav: [
                GoOverview => Route::Overview, GoDatasets => Route::Datasets, GoRuns => Route::Runs,
                GoModels => Route::Models, GoBenchmarks => Route::Benches, GoPlayground => Route::Playground,
                GoLabeling => Route::LabelJobs, GoWorld => Route::World, GoRl => Route::Rl,
                GoSettings => Route::Settings,
            ],
            act: [
                OpenPalette => |this, w, cx| this.open_palette(w, cx),
                NewRunAction => |this, w, cx| this.run_if_clear(true, w, cx, |t, w, cx| t.open_new_run(None, w, cx)),
                ToggleTheme => |this, _w, cx| this.toggle_theme(cx),
                ToggleSidebar => |this, w, cx| this.run_if_clear(false, w, cx, |t, w, cx| t.toggle_sidebar(w, cx)),
                ToggleFullscreen => |_this, w, _cx| w.toggle_fullscreen(),
                Back => |this, w, cx| this.run_if_clear(false, w, cx, Self::back),
                Forward => |this, w, cx| this.run_if_clear(false, w, cx, Self::forward),
                OpenImage => |this, w, cx| this.run_if_clear(true, w, cx, Self::pick_image),
                Submit => |this, w, cx| this.handle_submit(w, cx),
                FocusNext => |this, w, cx| this.focus_step(true, w, cx),
                FocusPrev => |this, w, cx| this.focus_step(false, w, cx),
                NextRegion => |this, w, cx| this.cycle_region(true, w, cx),
                PrevRegion => |this, w, cx| this.cycle_region(false, w, cx),
                Dismiss => |this, w, cx| this.dismiss(w, cx),
            ]
        )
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
    .border_color(alpha(t.warning_solid, 0.35))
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
