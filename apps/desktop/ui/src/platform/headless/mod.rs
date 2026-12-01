//! The headless platform: no OS window, fixed size and scale, synthetic input, renders to a `Framebuffer`.
//! Driven by `HeadlessApp` (tests, `folo-desktop --shot`, CI).

use crate::platform::framebuffer::{clip_damage_rect, copy_damage_rect};
use crate::platform::services::{WindowCallbacks, impl_callback_setters, with_slot};
use crate::{
    Bounds, Capslock, ClipboardItem, CursorStyle, DevicePixels, DisplayId, Framebuffer, HeadlessOptions,
    Modifiers, PathPromptOptions, Pixels, Platform, PlatformDispatcher, PlatformDisplay,
    PlatformInputHandler, PlatformTextSystem, PlatformWindow, Point, Size, TextBackend, WindowAppearance,
    WindowBounds, WindowParams, oneshot,
};
use anyhow::Result;
use async_task::Runnable;
use parking_lot::{Condvar, Mutex, MutexGuard};
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// How long `run_until_idle` waits for background jobs before it panics.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
const WORKER_IDLE: Duration = Duration::from_millis(500);

/// The one headless display (the window's size, at the origin).
#[derive(Debug)]
pub struct HeadlessDisplay {
    pub(crate) bounds: Bounds<Pixels>,
}

impl PlatformDisplay for HeadlessDisplay {
    fn id(&self) -> DisplayId {
        DisplayId::new(1)
    }
    fn uuid(&self) -> Result<uuid::Uuid> {
        Ok(uuid::Uuid::nil())
    }
    fn bounds(&self) -> Bounds<Pixels> {
        self.bounds
    }
}

/// The headless platform.
pub struct HeadlessPlatform {
    pub(crate) dispatcher: Arc<HeadlessDispatcher>,
    pub(crate) text_system: Arc<dyn PlatformTextSystem>,
    pub(crate) size: Size<Pixels>,
    pub(crate) scale_factor: f32,
    pub(crate) display: Rc<HeadlessDisplay>,
    pub(crate) clipboard: RefCell<Option<ClipboardItem>>,
    pub(crate) cursor_style: Cell<CursorStyle>,
    pub(crate) windows: RefCell<Vec<Rc<HeadlessWindowState>>>,
    pub(crate) quit_requested: Cell<bool>,
    pub(crate) prompt_answer: RefCell<Option<Vec<PathBuf>>>,
    pub(crate) opened: RefCell<Vec<String>>,
    pub(crate) appearance: Rc<Cell<WindowAppearance>>,
}

impl HeadlessPlatform {
    /// A platform with windows of `size` at `scale_factor`, shaping text with `text_system`.
    pub fn new(size: Size<Pixels>, scale_factor: f32, text_system: Arc<dyn PlatformTextSystem>) -> Self {
        Self {
            dispatcher: Arc::new(HeadlessDispatcher::new()),
            text_system,
            size,
            scale_factor,
            display: Rc::new(HeadlessDisplay { bounds: Bounds::new(Point::default(), size) }),
            clipboard: RefCell::default(),
            cursor_style: Cell::default(),
            windows: RefCell::default(),
            quit_requested: Cell::default(),
            prompt_answer: RefCell::default(),
            opened: RefCell::default(),
            appearance: Rc::new(Cell::new(WindowAppearance::Dark)),
        }
    }

    /// Changes the system's appearance and notifies every window through `on_appearance_changed`.
    pub fn set_appearance(&self, appearance: WindowAppearance) {
        if self.appearance.replace(appearance) != appearance {
            let windows = self.windows.borrow().clone();
            for w in windows {
                with_slot(&w.callbacks, |c| &mut c.appearance_changed, |f| f());
            }
        }
    }

    /// Every window becomes active (or inactive) through `on_active_status_change`.
    pub fn set_active(&self, active: bool) {
        let windows = self.windows.borrow().clone();
        for w in windows {
            with_slot(&w.callbacks, |c| &mut c.active_status_change, |f| f(active));
        }
    }

    /// What the next file prompts answer (`None`: cancelled).
    pub fn answer_prompts(&self, answer: Option<Vec<PathBuf>>) {
        *self.prompt_answer.borrow_mut() = answer;
    }

    /// Each window's frame appearance as last set by `set_frame_appearance`.
    pub fn frame_appearances(&self) -> Vec<Option<WindowAppearance>> {
        self.windows.borrow().iter().map(|w| w.frame_appearance.get()).collect()
    }

    /// A platform for `options`, panicking if the requested text backend is not compiled in.
    pub fn from_options(options: HeadlessOptions) -> Self {
        Self::try_from_options(options).unwrap_or_else(|e| panic!("headless text backend: {e:#}"))
    }

    /// `from_options`, returning an error when the text backend is not compiled in.
    pub fn try_from_options(options: HeadlessOptions) -> Result<Self> {
        Ok(Self::new(options.size, options.scale_factor, text_backend(options.text)?))
    }

    /// The dispatcher (for the harness to pump).
    pub fn headless_dispatcher(&self) -> &Arc<HeadlessDispatcher> {
        &self.dispatcher
    }
}

impl Drop for HeadlessPlatform {
    fn drop(&mut self) {
        self.dispatcher.shut_down();
    }
}

impl Platform for HeadlessPlatform {
    fn dispatcher(&self) -> Arc<dyn PlatformDispatcher> {
        self.dispatcher.clone()
    }
    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.text_system.clone()
    }
    fn run(&self, on_finish_launching: Box<dyn 'static + FnOnce()>) {
        on_finish_launching()
    }
    fn quit(&self) {
        self.quit_requested.set(true)
    }
    fn activate(&self, _: bool) {}
    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        vec![self.display.clone()]
    }
    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(self.display.clone())
    }
    fn open_window(&self, _: WindowParams) -> Result<Box<dyn PlatformWindow>> {
        let state = Rc::new(HeadlessWindowState {
            size: Cell::new(self.size),
            scale_factor: self.scale_factor,
            mouse_position: Cell::new(crate::point(crate::px(-10_000.), crate::px(-10_000.))),
            appearance: self.appearance.clone(),
            ..Default::default()
        });
        self.windows.borrow_mut().push(state.clone());
        Ok(Box::new(HeadlessWindow { state, display: self.display.clone() }))
    }
    fn window_appearance(&self) -> WindowAppearance {
        self.appearance.get()
    }
    fn open_url(&self, url: &str) {
        self.opened.borrow_mut().push(url.to_string());
    }
    fn reveal_path(&self, path: &Path) {
        self.opened.borrow_mut().push(path.display().to_string());
    }
    fn set_cursor_style(&self, style: CursorStyle) {
        self.cursor_style.set(style)
    }
    fn write_to_clipboard(&self, item: ClipboardItem) {
        *self.clipboard.borrow_mut() = Some(item);
    }
    fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        self.clipboard.borrow().clone()
    }
    fn prompt_for_paths(&self, _: PathPromptOptions) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        oneshot::resolved(Ok(self.prompt_answer.borrow().clone()))
    }
    fn prompt_for_new_path(&self, _: &Path, _: Option<&str>) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        oneshot::resolved(Ok(self.prompt_answer.borrow().as_ref().and_then(|p| p.first().cloned())))
    }
}

#[derive(Default)]
pub(crate) struct HeadlessWindowState {
    pub(crate) size: Cell<Size<Pixels>>,
    pub(crate) scale_factor: f32,
    pub(crate) mouse_position: Cell<Point<Pixels>>,
    pub(crate) modifiers: Cell<Modifiers>,
    pub(crate) frame_requested: Cell<bool>,
    pub(crate) callbacks: RefCell<WindowCallbacks>,
    pub(crate) input_handler: RefCell<Option<Box<dyn PlatformInputHandler>>>,
    pub(crate) presented: RefCell<Framebuffer>,
    pub(crate) last_damage: RefCell<Vec<Bounds<DevicePixels>>>,
    pub(crate) title: RefCell<String>,
    pub(crate) maximized: Cell<bool>,
    pub(crate) fullscreen: Cell<bool>,
    pub(crate) appearance: Rc<Cell<WindowAppearance>>,
    pub(crate) frame_appearance: Cell<Option<WindowAppearance>>,
}

/// A headless window.
pub struct HeadlessWindow {
    pub(crate) state: Rc<HeadlessWindowState>,
    pub(crate) display: Rc<HeadlessDisplay>,
}

impl PlatformWindow for HeadlessWindow {
    fn bounds(&self) -> Bounds<Pixels> {
        Bounds::new(Point::default(), self.state.size.get())
    }
    fn is_maximized(&self) -> bool {
        self.state.maximized.get()
    }
    fn window_bounds(&self) -> WindowBounds {
        WindowBounds::Windowed(self.bounds())
    }
    fn content_size(&self) -> Size<Pixels> {
        self.state.size.get()
    }
    fn resize(&mut self, size: Size<Pixels>) {
        self.state.size.set(size)
    }
    fn scale_factor(&self) -> f32 {
        self.state.scale_factor
    }
    fn appearance(&self) -> WindowAppearance {
        self.state.appearance.get()
    }
    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(self.display.clone())
    }
    fn mouse_position(&self) -> Point<Pixels> {
        self.state.mouse_position.get()
    }
    fn modifiers(&self) -> Modifiers {
        self.state.modifiers.get()
    }
    fn capslock(&self) -> Capslock {
        Capslock::default()
    }
    fn set_input_handler(&mut self, h: Box<dyn PlatformInputHandler>) {
        let prev = { self.state.input_handler.borrow_mut().replace(h) };
        drop(prev);
    }
    fn take_input_handler(&mut self) -> Option<Box<dyn PlatformInputHandler>> {
        self.state.input_handler.borrow_mut().take()
    }
    fn activate(&self) {}
    fn is_active(&self) -> bool {
        true
    }
    fn is_hovered(&self) -> bool {
        true
    }
    fn set_title(&mut self, title: &str) {
        *self.state.title.borrow_mut() = title.to_string();
    }
    fn minimize(&self) {}
    fn zoom(&self) {
        self.state.maximized.set(!self.state.maximized.get())
    }
    fn toggle_fullscreen(&self) {
        self.state.fullscreen.set(!self.state.fullscreen.get())
    }
    fn is_fullscreen(&self) -> bool {
        self.state.fullscreen.get()
    }
    fn request_frame(&self) {
        self.state.frame_requested.set(true)
    }
    impl_callback_setters!(self => self.state.callbacks.borrow_mut());
    fn set_frame_appearance(&self, a: Option<WindowAppearance>) {
        self.state.frame_appearance.set(a);
    }
    fn update_ime_position(&self, _: Bounds<Pixels>) {}
    fn inserts_key_text(&self) -> bool {
        true
    }

    fn present(&mut self, frame: &Framebuffer, damage: &[Bounds<DevicePixels>]) {
        let mut presented = self.state.presented.borrow_mut();
        if presented.width == frame.width && presented.height == frame.height {
            for rect in damage {
                if let Some(clamped) = clip_damage_rect(rect, frame.width, frame.height) {
                    copy_damage_rect(&frame.pixels, &mut presented.pixels, frame.width, clamped);
                }
            }
        } else {
            presented.clone_from(frame);
        }
        drop(presented);
        let mut last = self.state.last_damage.borrow_mut();
        last.clear();
        last.extend_from_slice(damage);
    }
}

pub(crate) fn text_backend(backend: TextBackend) -> Result<Arc<dyn PlatformTextSystem>> {
    match backend {
        #[cfg(windows)]
        TextBackend::Native => Ok(Arc::new(crate::text::dwrite::DirectWriteTextSystem::new()?)),
        #[cfg(not(windows))]
        TextBackend::Native => Ok(Arc::new(crate::text::portable::CosmicTextSystem::new())),
        #[cfg(any(not(windows), feature = "portable-text"))]
        TextBackend::Portable => Ok(Arc::new(crate::text::portable::CosmicTextSystem::new())),
        #[cfg(not(any(not(windows), feature = "portable-text")))]
        TextBackend::Portable => {
            anyhow::bail!("`TextBackend::Portable` needs folo-ui's `portable-text` feature")
        }
        #[cfg(any(test, feature = "test-support"))]
        TextBackend::Fixed => Ok(Arc::new(crate::FixedTextSystem::new())),
        #[cfg(not(any(test, feature = "test-support")))]
        TextBackend::Fixed => anyhow::bail!("`TextBackend::Fixed` needs folo-ui's `test-support` feature"),
    }
}

struct DispatcherState {
    now: Instant,
    foreground: VecDeque<Runnable>,
    background: VecDeque<Runnable>,
    delayed: Vec<(Instant, Runnable)>,
    outstanding: usize,
    completed: u64,
    idle_workers: usize,
    panic: Option<String>,
    shut_down: bool,
}

impl DispatcherState {
    fn new() -> Self {
        Self {
            now: Instant::now(),
            foreground: VecDeque::new(),
            background: VecDeque::new(),
            delayed: Vec::new(),
            outstanding: 0,
            completed: 0,
            idle_workers: 0,
            panic: None,
            shut_down: false,
        }
    }
    fn has_due(&self) -> bool {
        self.delayed.iter().any(|(d, _)| *d <= self.now)
    }
}

struct Shared {
    state: Mutex<DispatcherState>,
    work: Condvar,
    progress: Condvar,
}

/// A dispatcher whose main queue the test pumps, whose clock the test moves, and whose background jobs run
/// on real threads.
pub struct HeadlessDispatcher {
    shared: Arc<Shared>,
    main_thread: ThreadId,
    idle_timeout: Mutex<Duration>,
}

impl Default for HeadlessDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl HeadlessDispatcher {
    /// A dispatcher whose main thread is the calling thread.
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                state: Mutex::new(DispatcherState::new()),
                work: Condvar::new(),
                progress: Condvar::new(),
            }),
            main_thread: std::thread::current().id(),
            idle_timeout: Mutex::new(DEFAULT_IDLE_TIMEOUT),
        }
    }

    /// Sets how long `run_until_idle` waits for background jobs before it panics.
    pub fn set_idle_timeout(&self, timeout: Duration) {
        *self.idle_timeout.lock() = timeout;
    }

    /// Runs main-thread runnables and due timers until none is left and no background job is outstanding.
    pub fn run_until_idle(&self) -> bool {
        self.run_until_held(0)
    }

    /// `run_until_idle`, returning once at most `held` background jobs remain outstanding.
    pub fn run_until_held(&self, held: usize) -> bool {
        let timeout = *self.idle_timeout.lock();
        self.pump(timeout, |s, ran, timed_out| {
            if s.outstanding <= held {
                Some(ran)
            } else if timed_out && s.foreground.is_empty() {
                let n = s.outstanding;
                MutexGuard::unlocked(s, || {
                    panic!("run_until_idle: {n} background job(s) still running after {timeout:?}")
                });
                unreachable!()
            } else {
                None
            }
        })
    }

    /// Pumps queued foreground work and due timers, waiting up to `timeout` for dispatcher progress.
    pub fn pump_progress(&self, timeout: Duration) -> bool {
        let start = self.shared.state.lock().completed;
        self.pump(timeout, |s, ran, timed_out| {
            if ran || s.completed != start {
                Some(true)
            } else if s.outstanding == 0 || (timed_out && s.foreground.is_empty() && !s.has_due()) {
                Some(false)
            } else {
                None
            }
        })
    }

    fn pump(
        &self,
        timeout: Duration,
        mut done: impl FnMut(&mut MutexGuard<'_, DispatcherState>, bool, bool) -> Option<bool>,
    ) -> bool {
        let (deadline, mut ran, mut timed_out) = (Instant::now() + timeout, false, false);
        let mut s = self.shared.state.lock();
        loop {
            loop {
                if let Some(msg) = s.panic.take() {
                    MutexGuard::unlocked(&mut s, || panic!("a background job panicked: {msg}"));
                }
                let now = s.now;
                let next = s.foreground.pop_front().or_else(|| {
                    let (ix, _) = s
                        .delayed
                        .iter()
                        .enumerate()
                        .filter(|(_, (d, _))| *d <= now)
                        .min_by_key(|(ix, (d, _))| (*d, *ix))?;
                    Some(s.delayed.remove(ix).1)
                });
                let Some(runnable) = next else { break };
                MutexGuard::unlocked(&mut s, || runnable.run());
                ran = true;
                timed_out = false;
            }
            if let Some(result) = done(&mut s, ran, timed_out) {
                return result;
            }
            timed_out = self.shared.progress.wait_until(&mut s, deadline).timed_out();
        }
    }

    /// Moves the clock forward by `duration`, stepping through each timer deadline on the way.
    pub fn advance_clock(&self, duration: Duration) {
        self.advance_clock_held(duration, 0);
    }

    /// `advance_clock`, pumping with `run_until_held(held)`.
    pub fn advance_clock_held(&self, duration: Duration, held: usize) {
        let target = self.shared.state.lock().now + duration;
        loop {
            self.run_until_held(held);
            let mut s = self.shared.state.lock();
            match s.delayed.iter().map(|(d, _)| *d).filter(|d| *d <= target).min() {
                Some(due) => s.now = s.now.max(due),
                None => return s.now = target,
            }
        }
    }

    /// Whether nothing is queued, due or running in the background.
    pub fn is_idle(&self) -> bool {
        let s = self.shared.state.lock();
        s.foreground.is_empty() && s.outstanding == 0 && !s.has_due()
    }

    /// When the next timer is due, if one is pending.
    pub fn next_timer(&self) -> Option<Instant> {
        self.shared.state.lock().delayed.iter().map(|(d, _)| *d).min()
    }

    /// Stops the dispatcher, drops queued runnables, and lets pool threads exit.
    pub fn shut_down(&self) {
        let drained = {
            let mut s = self.shared.state.lock();
            s.shut_down = true;
            let bg = std::mem::take(&mut s.background);
            s.outstanding -= bg.len();
            (std::mem::take(&mut s.foreground), std::mem::take(&mut s.delayed), bg)
        };
        self.shared.work.notify_all();
        self.shared.progress.notify_all();
        drop(drained);
        crate::executor::drop_foreground_futures(self);
    }
}

impl Drop for HeadlessDispatcher {
    fn drop(&mut self) {
        self.shut_down();
    }
}

impl PlatformDispatcher for HeadlessDispatcher {
    fn is_main_thread(&self) -> bool {
        std::thread::current().id() == self.main_thread
    }

    fn dispatch(&self, runnable: Runnable) {
        let mut s = self.shared.state.lock();
        if s.shut_down {
            return;
        }
        s.background.push_back(runnable);
        s.outstanding += 1;
        let spawn = s.background.len() > s.idle_workers;
        drop(s);
        if spawn {
            let shared = self.shared.clone();
            std::thread::Builder::new()
                .name("folo-ui-headless".into())
                .spawn(move || worker(shared))
                .expect("spawn headless pool thread");
        } else {
            self.shared.work.notify_one();
        }
    }

    fn dispatch_on_main_thread(&self, runnable: Runnable) {
        let mut s = self.shared.state.lock();
        if s.shut_down {
            drop(s);
            return drop(runnable);
        }
        s.foreground.push_back(runnable);
        drop(s);
        self.shared.progress.notify_all();
    }

    fn dispatch_after(&self, duration: Duration, runnable: Runnable) {
        let mut s = self.shared.state.lock();
        if s.shut_down {
            return;
        }
        let due = s.now + duration;
        s.delayed.push((due, runnable));
        drop(s);
        self.shared.progress.notify_all();
    }

    fn now(&self) -> Instant {
        self.shared.state.lock().now
    }
}

fn worker(shared: Arc<Shared>) {
    let mut s = shared.state.lock();
    loop {
        if let Some(runnable) = s.background.pop_front() {
            let result = MutexGuard::unlocked(&mut s, || catch_unwind(AssertUnwindSafe(|| runnable.run())));
            s.outstanding -= 1;
            s.completed = s.completed.wrapping_add(1);
            if let Err(payload) = result {
                s.panic.get_or_insert_with(|| panic_message(payload.as_ref()));
            }
            shared.progress.notify_all();
            continue;
        }
        if s.shut_down {
            return;
        }
        s.idle_workers += 1;
        let timed_out = shared.work.wait_for(&mut s, WORKER_IDLE).timed_out();
        s.idle_workers -= 1;
        if timed_out && s.background.is_empty() {
            return;
        }
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "(non-string panic payload)".into())
}
