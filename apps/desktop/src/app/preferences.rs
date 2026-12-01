//! Colour theme selection, system appearance tracking, window-close confirmation, and persisted state.

use folo_ui::{App, Context, WeakEntity, Window, WindowAppearance};

use crate::theme::{Catalog, Mode, ModePref};

use super::FoloApp;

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
    /// Resolves and applies the current theme across all windows.
    pub fn apply_theme(&mut self, cx: &mut Context<Self>) {
        let t = self.themes.resolve(&self.theme_prefs, self.system_dark);
        self.mode = t.mode;
        cx.set_global(t);
        cx.refresh_windows();
    }

    /// Settings › Theme: Dark, Light or System.
    pub fn set_mode(&mut self, mode: ModePref, cx: &mut Context<Self>) {
        self.theme_prefs.mode = mode;
        self.apply_theme(cx);
    }

    /// Toggles between dark and light mode (switching System to an explicit mode).
    pub fn toggle_theme(&mut self, cx: &mut Context<Self>) {
        self.theme_prefs.toggle(self.system_dark);
        self.apply_theme(cx);
    }

    /// Selects theme `id` for its mode (switching to that mode unless System is active).
    pub fn pick_theme(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(mode) = self.themes.get(id).map(|e| e.mode) {
            self.theme_prefs.pick(mode, id);
            self.apply_theme(cx);
        }
    }

    /// Updates `system_dark` and re-applies the theme when in System mode.
    pub fn system_appearance_changed(&mut self, dark: bool, cx: &mut Context<Self>) {
        if std::mem::replace(&mut self.system_dark, dark) != dark && self.theme_prefs.mode == ModePref::System
        {
            self.apply_theme(cx);
        }
    }

    /// Reloads custom themes off the UI thread and re-applies the resolved theme.
    pub fn reload_themes(&mut self, cx: &mut Context<Self>) {
        if self.themes_loading {
            return;
        }
        let folder = self.themes.folder.clone().unwrap_or_else(crate::theme::catalog::custom_folder);
        self.themes_loading = true;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let catalog = cx.background_executor().spawn(async move { Catalog::load(&folder) }).await;
            this.update(cx, |this, cx| {
                this.themes = catalog;
                this.themes_loading = false;
                this.apply_theme(cx);
            })
            .ok();
        })
        .detach();
    }

    /// Syncs the native window frame appearance with `self.mode` when it changes.
    pub(crate) fn sync_frame_appearance(&mut self, window: &Window) {
        if self.frame_mode != Some(self.mode) {
            self.frame_mode = Some(self.mode);
            window.set_frame_appearance(Some(match self.mode {
                Mode::Dark => WindowAppearance::Dark,
                Mode::Light => WindowAppearance::Light,
            }));
        }
    }

    /// Handles window close requests, checking for unsaved label edits or active spawned-server runs.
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
        let handle = window.window_handle();
        cx.spawn(async move |this, cx| {
            let stops =
                cx.background_executor()
                    .spawn(async move {
                        crate::api::http::runs_now(&url).map(|r| crate::overlays::closing_stops(&r))
                    })
                    .await;
            handle
                .update(cx, |_, window, cx| {
                    this.update(cx, |this, cx| {
                        this.close_checking = false;
                        if this.should_close_with(stops, window, cx) {
                            window.remove_window();
                        }
                    })
                })
                .ok();
        })
        .detach();
        false
    }

    /// Finishes [`Self::should_close`] with the runs closing would stop, opening the confirmation if needed.
    pub(crate) fn should_close_with(
        &mut self,
        stops: Option<Vec<String>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if stops.as_ref().is_some_and(|s| s.is_empty()) {
            self.save_window_state(window, cx);
            return true;
        }
        if self.confirm_close.is_none() {
            self.close_menus();
            self.palette = None;
            self.confirm_stop = None;
            self.confirm_delete = None;
            self.cloud.connect = None;
            self.cloud.disconnect = None;
            self.cloud.terminate = None;
            self.new_run_draft =
                self.new_run.take().and_then(|f| self.keep_draft(f)).or(self.new_run_draft.take());
            self.synth = None;
            self.take_inspector(cx);
            self.overlay_return = None;
            self.confirm_close = Some(stops.unwrap_or_default());
            window.focus(&self.fh("close-cancel", cx));
            cx.notify();
        }
        false
    }

    /// Dismisses the close confirmation and returns focus to the page.
    pub fn keep_open(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.confirm_close = None;
        window.focus(&self.root_focus);
        cx.notify();
    }

    /// Saves state and closes immediately after "Stop and close".
    pub fn close_now(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.save_window_state(window, cx);
        window.remove_window();
    }

    /// Persists window placement, theme, connection, motion, and sidebar state to `desktop.json`.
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
            theme: None,
            dark_theme: None,
            light_theme: None,
            spawn_server: Some(self.spawn_server),
            server_url: self.saved_server_url.as_deref().and_then(super::connection::persistable_server_url),
            reduce_motion: (self.reduce_motion != crate::ui::os_prefers_reduced_motion())
                .then_some(self.reduce_motion),
            sidebar_collapsed: Some(self.sidebar_collapsed),
        };
        state.set_theme_prefs(&self.theme_prefs);
        if let Err(e) = crate::window_state::save(path, &state) {
            eprintln!("folo-desktop: couldn't remember the window in {}: {e}", path.display());
        }
    }
}
