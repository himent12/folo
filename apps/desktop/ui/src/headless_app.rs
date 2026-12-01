//! The public harness over the headless platform: what the app's `--shot` mode and every test use.
//! Owner tag: `"elements"`.

use std::{
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{
    AnyWindowHandle, App, AppCell, AppContext, AssetSource, Framebuffer, Pixels, PlatformInput,
    RequestFrameOptions, Scene, Size, Window,
    platform::headless::{HeadlessDispatcher, HeadlessPlatform},
};

/// Which text backend headless windows shape with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextBackend {
    /// The platform's own (DirectWrite on Windows, cosmic-text elsewhere).
    #[default]
    Native,
    /// cosmic-text everywhere (feature `portable-text` on Windows): identical pixels on every OS.
    Portable,
    /// The deterministic fake (`FixedTextSystem`, feature `test-support`): fixed advances, no font files.
    Fixed,
}

/// How a headless app's windows look.
#[derive(Clone, Copy, Debug)]
pub struct HeadlessOptions {
    /// Every window's size (logical px).
    pub size: Size<Pixels>,
    /// Device pixels per logical pixel.
    pub scale_factor: f32,
    /// The text backend.
    pub text: TextBackend,
}

impl Default for HeadlessOptions {
    fn default() -> Self {
        Self {
            size: crate::size(crate::px(1280.), crate::px(800.)),
            scale_factor: 1.0,
            text: TextBackend::default(),
        }
    }
}

/// An app on the headless platform, driven by the test.
pub struct HeadlessApp {
    pub(crate) app: Rc<AppCell>,
    pub(crate) platform: Rc<HeadlessPlatform>,
    framebuffer: Framebuffer,
    scene: Scene,
}

impl HeadlessApp {
    /// A headless app.
    pub fn new(options: HeadlessOptions) -> Self {
        let platform = Rc::new(HeadlessPlatform::from_options(options));
        let app = App::new_app(platform.clone(), Arc::new(()));
        Self::from_parts(app, platform)
    }

    /// A harness around an app already built on `platform` (what `--shot` runs).
    pub(crate) fn from_parts(app: Rc<AppCell>, platform: Rc<HeadlessPlatform>) -> Self {
        Self { app, platform, framebuffer: Framebuffer::default(), scene: Scene::default() }
    }

    /// Sets the asset source.
    pub fn with_assets(self, asset_source: impl AssetSource) -> Self {
        self.app.borrow_mut().asset_source = Arc::new(asset_source);
        self
    }

    /// The dispatcher (its clock, `set_idle_timeout`, `next_timer`).
    pub fn dispatcher(&self) -> &Arc<HeadlessDispatcher> {
        self.platform.headless_dispatcher()
    }

    /// The headless platform (clipboard, cursor style, prompt answers, opened URLs).
    pub fn platform(&self) -> &HeadlessPlatform {
        &self.platform
    }

    /// Runs `f` with the app and flushes its effects.
    pub fn update<R>(&mut self, f: impl FnOnce(&mut App) -> R) -> R {
        self.app.update(f)
    }

    /// Reads the app.
    pub fn read<R>(&self, f: impl FnOnce(&App) -> R) -> R {
        f(&self.app.borrow())
    }

    /// Pumps the main and background queues until empty and no background job is outstanding.
    pub fn run_until_idle(&mut self) {
        self.dispatcher().run_until_idle();
    }

    /// `run_until_idle`, stopping once at most `held` background jobs remain.
    pub fn run_until_held(&mut self, held: usize) {
        self.dispatcher().run_until_held(held);
    }

    /// Pumps queued foreground work and due timers, waiting up to `timeout` for progress.
    pub fn pump_progress(&mut self, timeout: Duration) -> bool {
        self.dispatcher().pump_progress(timeout)
    }

    /// Advances the fake clock and pumps until idle.
    pub fn advance_clock(&mut self, duration: Duration) {
        self.dispatcher().advance_clock(duration);
        self.run_until_idle();
    }

    /// `advance_clock` with `held` background jobs held back on purpose.
    pub fn advance_clock_held(&mut self, duration: Duration, held: usize) {
        self.dispatcher().advance_clock_held(duration, held);
        self.run_until_held(held);
    }

    /// The fake clock's time.
    pub fn now(&self) -> Instant {
        crate::PlatformDispatcher::now(self.dispatcher().as_ref())
    }

    #[track_caller]
    fn with_window<R>(
        &mut self,
        window: AnyWindowHandle,
        op: &str,
        f: impl FnOnce(&mut Window, &mut App) -> R,
    ) -> R {
        self.app
            .update(|cx| cx.update_window(window, |_, w, cx| f(w, cx)))
            .unwrap_or_else(|_| panic!("{op}: the window is not open"))
    }

    fn window_flag(&self, window: AnyWindowHandle, f: impl FnOnce(&Window) -> bool) -> bool {
        matches!(self.app.borrow().windows.get(&window.id), Some(Some(w)) if f(w))
    }

    /// Delivers `input` to `window` as the platform would, then `run_until_idle`.
    #[track_caller]
    pub fn simulate_input(&mut self, window: AnyWindowHandle, input: PlatformInput) {
        self.with_window(window, "simulate_input", |w, cx| w.dispatch_event(input, cx));
        self.run_until_idle();
    }

    /// Whether `window` would draw at its next refresh.
    pub fn is_dirty(&self, window: AnyWindowHandle) -> bool {
        self.window_flag(window, |w| w.dirty.get())
    }

    /// Whether `window` asks for its next refresh (dirty or running a paint animation).
    pub fn wants_frame(&self, window: AnyWindowHandle) -> bool {
        self.window_flag(window, |w| w.dirty.get() || w.has_running_paint_animations())
    }

    /// Draws `window` if dirty (or advances paint animations) and returns its framebuffer.
    #[track_caller]
    pub fn frame(&mut self, window: AnyWindowHandle) -> &Framebuffer {
        let mut fb = std::mem::take(&mut self.framebuffer);
        self.with_window(window, "frame", |w, cx| {
            w.on_request_frame(RequestFrameOptions::default(), cx);
            fb.clone_from(&w.framebuffer);
        });
        self.framebuffer = fb;
        &self.framebuffer
    }

    /// The last painted display list of `window`.
    #[track_caller]
    pub fn scene(&mut self, window: AnyWindowHandle) -> &Scene {
        let mut sc = std::mem::take(&mut self.scene);
        self.with_window(window, "scene", |w, _| sc.clone_from(&w.rendered_frame.scene));
        self.scene = sc;
        &self.scene
    }

    /// Draws until two consecutive frames match or `window` stops wanting frames (up to `max_frames`).
    pub fn settle(&mut self, window: AnyWindowHandle, max_frames: usize) -> bool {
        self.run_until_idle();
        let mut previous: Option<Framebuffer> = None;
        for _ in 0..max_frames {
            let frame = self.frame(window).clone();
            self.run_until_idle();
            if previous.as_ref() == Some(&frame) || !self.wants_frame(window) {
                return true;
            }
            previous = Some(frame);
        }
        false
    }

    /// Draws while advancing the fake clock in `step` increments until idle or `max_time` elapses.
    pub fn settle_advancing(&mut self, window: AnyWindowHandle, max_time: Duration, step: Duration) -> bool {
        self.run_until_idle();
        let mut elapsed = Duration::ZERO;
        loop {
            self.frame(window);
            self.run_until_idle();
            if !self.wants_frame(window) {
                return true;
            }
            if elapsed >= max_time {
                return false;
            }
            self.advance_clock(step);
            elapsed += step;
        }
    }

    /// The open windows, in the order opened.
    pub fn windows(&self) -> Vec<AnyWindowHandle> {
        self.app.borrow().windows()
    }

    /// Changes system appearance, notifying every window, then `run_until_idle`.
    pub fn set_system_appearance(&mut self, appearance: crate::WindowAppearance) {
        self.platform.set_appearance(appearance);
        self.run_until_idle();
    }

    /// Resizes `window` to `size` (logical px), delivering the platform resize callback.
    #[track_caller]
    pub fn resize_window(&mut self, window: AnyWindowHandle, size: Size<Pixels>) {
        self.with_window(window, "resize_window", |w, cx| {
            let scale = w.scale_factor();
            w.platform_window.resize(size);
            w.on_resize(size, scale, cx);
        });
    }

    /// Delivers a platform window hover-status change.
    #[track_caller]
    pub fn set_window_hovered(&mut self, window: AnyWindowHandle, hovered: bool) {
        self.with_window(window, "set_window_hovered", |w, cx| w.on_hover_status_change(hovered, cx));
    }
}
