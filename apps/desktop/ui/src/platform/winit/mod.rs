//! The winit + softbuffer platform backend (Linux, macOS, and Windows with feature `winit`):
//! `WinitPlatform`, `WinitDisplay`, `WinitDispatcher`, clipboard (arboard), dialogs (rfd), and URL launch.

mod events;
mod input;
mod window;

pub use window::WinitWindow;

use crate::platform::services::{
    DispatcherCore, Launcher, MainTaskQueue, Services, impl_dispatcher_core, impl_service_forwarding,
    mark_process_start,
};
use crate::{
    Bounds, ClipboardItem, CursorStyle, DisplayId, PathPromptOptions, Pixels, Platform, PlatformDispatcher,
    PlatformDisplay, PlatformTextSystem, PlatformWindow, WindowAppearance, WindowParams, oneshot, point, px,
    size,
};
use anyhow::{Context as _, Result, anyhow};
use async_task::Runnable;
use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::time::{Duration, Instant};
use uuid::Uuid;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::monitor::MonitorHandle;
use winit::window::WindowId;

/// The most background threads the pool runs at once.
pub const MAX_BACKGROUND_THREADS: usize = 64;
const IDLE_EXIT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy)]
enum UserEvent {
    Wake,
}

/// Whether `FOLO_UI_OFFSCREEN=1` is set.
pub fn offscreen_requested() -> bool {
    std::env::var_os("FOLO_UI_OFFSCREEN").is_some_and(|v| v == "1")
}

/// The winit dispatcher. Main-thread runnables run when the loop calls `drain_main`.
pub struct WinitDispatcher {
    main: MainTaskQueue,
    waker: Box<dyn Fn() -> bool + Send + Sync>,
    core: DispatcherCore,
}

impl WinitDispatcher {
    fn new(waker: Box<dyn Fn() -> bool + Send + Sync>) -> Self {
        Self {
            main: MainTaskQueue::default(),
            waker,
            core: DispatcherCore::new(MAX_BACKGROUND_THREADS, IDLE_EXIT, "folo-ui-background"),
        }
    }
    /// Runs the main-thread runnables queued so far. Returns how many ran.
    pub fn drain_main(&self) -> usize {
        self.main.drain_all()
    }
    /// Background threads alive now (busy or idle).
    pub fn background_threads(&self) -> usize {
        self.core.threads()
    }
    /// Stops the dispatcher once the loop has ended: drops queued work and lets worker threads exit.
    pub fn shut_down(&self) {
        self.main.shut_down();
        crate::executor::drop_foreground_futures(self);
        self.core.shut_down();
    }
}

impl PlatformDispatcher for WinitDispatcher {
    impl_dispatcher_core!(self => self.core);
    fn dispatch_on_main_thread(&self, runnable: Runnable) {
        self.main.push(runnable, || (self.waker)());
    }
}

/// A monitor, as the app sees it.
pub struct WinitDisplay {
    id: DisplayId,
    uuid: Uuid,
    bounds: Bounds<Pixels>,
}

impl WinitDisplay {
    pub(crate) fn new(index: usize, handle: MonitorHandle) -> Self {
        let (scale, pos, phys) = (handle.scale_factor() as f32, handle.position(), handle.size());
        Self {
            id: DisplayId::new(index as u32),
            uuid: display_uuid(handle.name().as_deref(), pos.x, pos.y),
            bounds: Bounds::new(
                point(px(pos.x as f32 / scale), px(pos.y as f32 / scale)),
                size(px(phys.width as f32 / scale), px(phys.height as f32 / scale)),
            ),
        }
    }
}

fn display_uuid(name: Option<&str>, x: i32, y: i32) -> Uuid {
    Uuid::new_v5(&Uuid::NAMESPACE_DNS, format!("{}@{x},{y}", name.unwrap_or("display")).as_bytes())
}

impl PlatformDisplay for WinitDisplay {
    fn id(&self) -> DisplayId {
        self.id
    }
    fn uuid(&self) -> Result<Uuid> {
        Ok(self.uuid)
    }
    fn bounds(&self) -> Bounds<Pixels> {
        self.bounds
    }
}

impl fmt::Debug for WinitDisplay {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WinitDisplay").field("id", &self.id).field("bounds", &self.bounds).finish()
    }
}

#[derive(Default)]
struct Clipboard {
    clipboard: Option<arboard::Clipboard>,
    reported: bool,
}

impl Clipboard {
    fn get(&mut self) -> Option<&mut arboard::Clipboard> {
        if self.clipboard.is_none() {
            match arboard::Clipboard::new() {
                Ok(c) => self.clipboard = Some(c),
                Err(error) if !std::mem::replace(&mut self.reported, true) => {
                    log_error(&format!("no clipboard: {error}"));
                }
                Err(_) => {}
            }
        }
        self.clipboard.as_mut()
    }
    fn write(&mut self, item: ClipboardItem) {
        if let (Some(clipboard), Some(text)) = (self.get(), item.text()) {
            let _ = clipboard.set_text(text);
        }
    }
    fn read(&mut self) -> Option<ClipboardItem> {
        self.get()?.get_text().ok().map(ClipboardItem::new_string)
    }
}

fn on_thread(name: &str, job: impl FnOnce() + Send + 'static) {
    let _ = std::thread::Builder::new().name(name.into()).spawn(job);
}

fn open_url_command(url: &str) -> Command {
    let mut cmd = if cfg!(target_os = "macos") {
        Command::new("open")
    } else if cfg!(windows) {
        let mut c = Command::new("rundll32");
        c.arg("url.dll,FileProtocolHandler");
        c
    } else {
        Command::new("xdg-open")
    };
    cmd.arg(url);
    cmd
}

fn reveal_path_command(path: &Path) -> Command {
    if cfg!(target_os = "macos") {
        let mut cmd = Command::new("open");
        cmd.arg("-R").arg(path);
        cmd
    } else if cfg!(windows) {
        let mut cmd = Command::new("explorer");
        let mut select = std::ffi::OsString::from("/select,");
        select.push(path);
        cmd.arg(select);
        cmd
    } else {
        let mut cmd = Command::new("xdg-open");
        cmd.arg(if path.is_dir() { path } else { path.parent().unwrap_or(path) });
        cmd
    }
}

fn spawn_detached(mut command: Command) {
    if let Ok(mut child) = command.spawn() {
        on_thread("folo-ui-open", move || {
            let _ = child.wait();
        });
    }
}

struct Launch;
impl Launcher for Launch {
    fn open_url(&self, url: &str) {
        spawn_detached(open_url_command(url));
    }
    fn reveal_path(&self, path: &Path) {
        spawn_detached(reveal_path_command(path));
    }
    fn prompt_for_paths(
        &self,
        options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        let (tx, rx) = oneshot::channel();
        on_thread("folo-ui-dialog", move || {
            let mut d = rfd::FileDialog::new();
            if let Some(prompt) = &options.prompt {
                d = d.set_title(prompt.as_ref());
            }
            let paths = match (options.directories && !options.files, options.multiple) {
                (true, true) => d.pick_folders(),
                (true, false) => d.pick_folder().map(|p| vec![p]),
                (false, true) => d.pick_files(),
                (false, false) => d.pick_file().map(|p| vec![p]),
            };
            let _ = tx.send(Ok(paths));
        });
        rx
    }
    fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        let (tx, rx) = oneshot::channel();
        let (dir, name) = (directory.to_path_buf(), suggested_name.map(str::to_owned));
        on_thread("folo-ui-dialog", move || {
            let mut d = rfd::FileDialog::new().set_directory(&dir);
            if let Some(name) = &name {
                d = d.set_file_name(name);
            }
            let _ = tx.send(Ok(d.save_file()));
        });
        rx
    }
}

struct Shared {
    active_loop: Cell<*const ActiveEventLoop>,
    pending_loop: RefCell<Option<EventLoop<UserEvent>>>,
    windows: RefCell<HashMap<WindowId, Weak<window::WindowInner>>>,
    dispatcher: Arc<WinitDispatcher>,
    cursor: Cell<CursorStyle>,
    clipboard: RefCell<Clipboard>,
    offscreen: bool,
    quit: Cell<bool>,
}

struct LoopGuard<'a>(&'a Shared, *const ActiveEventLoop);
impl Drop for LoopGuard<'_> {
    fn drop(&mut self) {
        self.0.active_loop.set(self.1);
    }
}

impl Shared {
    fn enter<'a>(&'a self, event_loop: &'a ActiveEventLoop) -> LoopGuard<'a> {
        LoopGuard(self, self.active_loop.replace(event_loop as *const ActiveEventLoop))
    }
    fn with_loop<R>(&self, f: impl FnOnce(&ActiveEventLoop) -> R) -> Option<R> {
        let el = self.active_loop.get();
        // SAFETY: `enter` installs `&ActiveEventLoop` only while the winit callback is on the stack.
        (!el.is_null()).then(|| f(unsafe { &*el }))
    }
    fn live_windows(&self) -> Vec<Rc<window::WindowInner>> {
        let mut windows = self.windows.borrow_mut();
        windows.retain(|_, w| w.strong_count() > 0);
        windows.values().filter_map(Weak::upgrade).collect()
    }
    fn monitors(&self) -> Vec<MonitorHandle> {
        self.with_loop(|el| el.available_monitors().collect())
            .or_else(|| self.live_windows().first().map(|w| w.window.available_monitors().collect()))
            .unwrap_or_default()
    }
}

/// The winit platform (see the module docs).
pub struct WinitPlatform {
    shared: Rc<Shared>,
    text_system: Arc<dyn PlatformTextSystem>,
    services: Services,
}

impl WinitPlatform {
    /// Creates the event loop on this thread (which becomes the main thread) and the dispatcher.
    pub fn new(text_system: Arc<dyn PlatformTextSystem>) -> Result<Self> {
        mark_process_start();
        let event_loop =
            EventLoop::<UserEvent>::with_user_event().build().context("creating the winit event loop")?;
        let proxy = Mutex::new(event_loop.create_proxy());
        let dispatcher = Arc::new(WinitDispatcher::new(Box::new(move || {
            proxy.lock().send_event(UserEvent::Wake).is_ok()
        })));
        let offscreen = offscreen_requested();
        Ok(Self {
            shared: Rc::new(Shared {
                active_loop: Cell::new(std::ptr::null()),
                pending_loop: RefCell::new(Some(event_loop)),
                windows: RefCell::default(),
                dispatcher,
                cursor: Cell::new(CursorStyle::Arrow),
                clipboard: RefCell::default(),
                offscreen,
                quit: Cell::default(),
            }),
            text_system,
            services: Services::new(offscreen, Box::new(Launch)),
        })
    }

    /// The concrete dispatcher (for `drain_main` in tests and tools).
    pub fn winit_dispatcher(&self) -> Arc<WinitDispatcher> {
        self.shared.dispatcher.clone()
    }
}

impl Platform for WinitPlatform {
    fn dispatcher(&self) -> Arc<dyn PlatformDispatcher> {
        self.shared.dispatcher.clone()
    }
    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.text_system.clone()
    }
    impl_service_forwarding!(self => self.services);

    fn run(&self, on_finish_launching: Box<dyn 'static + FnOnce()>) {
        let Some(event_loop) = self.shared.pending_loop.borrow_mut().take() else {
            return log_error("WinitPlatform::run called twice");
        };
        event_loop.set_control_flow(ControlFlow::Wait);
        let mut app =
            LoopHandler { shared: self.shared.clone(), on_finish_launching: Some(on_finish_launching) };
        if let Err(error) = event_loop.run_app(&mut app) {
            log_error(&format!("winit event loop: {error}"));
        }
        self.shared.dispatcher.shut_down();
    }

    fn quit(&self) {
        self.shared.quit.set(true);
        self.shared.with_loop(|el| el.exit());
    }

    fn activate(&self, _: bool) {
        if !self.shared.offscreen
            && let Some(window) = self.shared.live_windows().first()
        {
            window.window.focus_window();
        }
    }

    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        self.shared
            .monitors()
            .into_iter()
            .enumerate()
            .map(|(i, m)| Rc::new(WinitDisplay::new(i, m)) as Rc<dyn PlatformDisplay>)
            .collect()
    }

    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        let monitors = self.shared.monitors();
        let primary = self.shared.with_loop(|el| el.primary_monitor()).flatten();
        let index = primary.and_then(|p| monitors.iter().position(|m| *m == p)).unwrap_or(0);
        Some(Rc::new(WinitDisplay::new(index, monitors.into_iter().nth(index)?)))
    }

    fn open_window(&self, mut params: WindowParams) -> Result<Box<dyn PlatformWindow>> {
        let monitors = self.shared.monitors();
        if let Some(id) = params.display_id
            && let Some(monitor) = monitors.get(u32::from(id) as usize)
        {
            let area = WinitDisplay::new(u32::from(id) as usize, monitor.clone()).bounds();
            if !area.contains(&params.bounds.center()) {
                let sz = params.bounds.size.min(&area.size);
                params.bounds = Bounds::new(area.center() - point(sz.width / 2., sz.height / 2.), sz);
            }
        }
        let offscreen = self.shared.offscreen;
        let attributes = window::window_attributes(
            &params,
            offscreen.then(|| window::offscreen_origin(monitors.into_iter())),
        );
        let created = match self.shared.with_loop(|el| el.create_window(attributes.clone())) {
            Some(window) => window,
            None => match self.shared.pending_loop.borrow().as_ref() {
                #[allow(deprecated)]
                Some(el) => el.create_window(attributes),
                None => return Err(anyhow!("open_window outside the event loop")),
            },
        };
        let window = created.context("creating a winit window")?;
        let id = window.id();
        let inner = window::WindowInner::new(window, &params, offscreen);
        inner.apply_cursor(self.shared.cursor.get());
        let shared = Rc::downgrade(&self.shared);
        inner.on_closed.set(Some(Box::new(move || {
            if let Some(shared) = shared.upgrade() {
                shared.windows.borrow_mut().remove(&id);
            }
        })));
        let platform_window = WinitWindow { inner };
        self.shared.windows.borrow_mut().insert(id, platform_window.downgrade());
        Ok(Box::new(platform_window))
    }

    fn window_appearance(&self) -> WindowAppearance {
        let theme = self
            .shared
            .with_loop(|el| el.system_theme())
            .flatten()
            .or_else(|| self.shared.live_windows().first().and_then(|w| w.window.theme()));
        window::appearance(theme)
    }

    fn set_cursor_style(&self, style: CursorStyle) {
        self.shared.cursor.set(style);
        for window in self.shared.live_windows() {
            window.apply_cursor(style);
        }
    }
    fn write_to_clipboard(&self, item: ClipboardItem) {
        self.shared.clipboard.borrow_mut().write(item);
    }
    fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        self.shared.clipboard.borrow_mut().read()
    }
}

fn log_error(message: &str) {
    eprintln!("folo-ui (winit): {message}");
}

struct LoopHandler {
    shared: Rc<Shared>,
    on_finish_launching: Option<Box<dyn FnOnce()>>,
}

impl ApplicationHandler<UserEvent> for LoopHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let _guard = self.shared.enter(event_loop);
        if let Some(cb) = self.on_finish_launching.take() {
            cb();
        }
    }
    fn user_event(&mut self, event_loop: &ActiveEventLoop, UserEvent::Wake: UserEvent) {
        let _guard = self.shared.enter(event_loop);
        self.shared.dispatcher.drain_main();
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let _guard = self.shared.enter(event_loop);
        let window = self.shared.windows.borrow().get(&id).and_then(Weak::upgrade);
        if let Some(window) = window {
            window.handle_event(event);
        }
    }
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let _guard = self.shared.enter(event_loop);
        let (now, mut wake_at) = (Instant::now(), None::<Instant>);
        for window in self.shared.live_windows() {
            window.end_batch();
            if let Some(due) = window.schedule_frame(now) {
                wake_at = Some(wake_at.map_or(due, |at| at.min(due)));
            }
        }
        if self.shared.quit.get() {
            return event_loop.exit();
        }
        event_loop.set_control_flow(wake_at.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;

    fn spawn_on(d: &Arc<WinitDispatcher>, main: bool, f: impl FnOnce() + Send + 'static) {
        let d2 = d.clone();
        let (r, t) = async_task::spawn(async move { f() }, move |r| {
            if main { d2.dispatch_on_main_thread(r) } else { d2.dispatch(r) }
        });
        r.schedule();
        t.detach();
    }

    #[test]
    fn display_uuids_commands_and_dispatcher() {
        assert_eq!(display_uuid(Some("DELL U2720Q"), 0, 0), display_uuid(Some("DELL U2720Q"), 0, 0));
        assert_ne!(display_uuid(Some("DELL U2720Q"), 0, 0), display_uuid(Some("DELL U2720Q"), 3840, 0));
        assert_ne!(display_uuid(Some("A"), 0, 0), display_uuid(None, 0, 0));

        let url = open_url_command("https://example.com/a?b=1&c=2");
        assert_eq!(
            url.get_args().map(|a| a.to_string_lossy().into_owned()).last().as_deref(),
            Some("https://example.com/a?b=1&c=2")
        );
        let reveal = reveal_path_command(Path::new("/tmp/run/weights.folo"));
        let program = reveal.get_program().to_string_lossy().into_owned();
        assert!(["open", "explorer", "xdg-open"].contains(&program.as_str()));
        if program == "xdg-open" {
            assert_eq!(reveal.get_args().next().unwrap(), "/tmp/run");
        }

        let wakes = Arc::new(AtomicUsize::new(0));
        let w = wakes.clone();
        let d = Arc::new(WinitDispatcher::new(Box::new(move || {
            w.fetch_add(1, Ordering::SeqCst);
            true
        })));
        let (weak, (tx, rx)) = (Arc::downgrade(&d), mpsc::channel());
        for i in 0..5 {
            let tx = tx.clone();
            spawn_on(&d, true, move || tx.send(i).unwrap());
        }
        assert!(d.is_main_thread() && (wakes.load(Ordering::SeqCst), d.drain_main()) == (1, 5));
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        spawn_on(&d, true, move || tx.send(5).unwrap());
        assert_eq!((wakes.load(Ordering::SeqCst), d.drain_main(), rx.try_recv()), (2, 1, Ok(5)));

        let ((ttx, trx), start) = (mpsc::channel(), Instant::now());
        for (i, ms) in [(0, 60u64), (1, 20), (2, 40), (3, 20)] {
            let (ttx, d2) = (ttx.clone(), d.clone());
            let (r, t) = async_task::spawn(async move { ttx.send((i, Instant::now())).unwrap() }, move |r| {
                d2.dispatch_after(Duration::from_millis(ms), r)
            });
            r.schedule();
            t.detach();
        }
        let got: Vec<_> = (0..4).map(|_| trx.recv_timeout(Duration::from_secs(5)).unwrap()).collect();
        let order: Vec<_> = got.iter().map(|g| g.0).collect();
        assert!(order[..2].contains(&1) && order[..2].contains(&3) && order[2..] == [2, 0], "{order:?}");
        assert!(
            got.iter()
                .all(|(i, at)| at.duration_since(start)
                    >= Duration::from_millis([60, 20, 40, 20][*i as usize]))
        );

        spawn_on(&d, true, || {});
        let d2 = d.clone();
        let (r, t) = async_task::spawn(async {}, move |r| d2.dispatch_after(Duration::from_secs(3600), r));
        r.schedule();
        t.detach();
        let timer = d.core.timer_worker_probe().expect("timer thread started");
        d.shut_down();
        let deadline = Instant::now() + Duration::from_secs(5);
        while d.background_threads() > 0 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(d.background_threads(), 0);
        spawn_on(&d, false, || {});
        assert_eq!(d.background_threads(), 0);
        drop(d);
        while timer.is_alive() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(!timer.is_alive(), "timer thread exited");
        while weak.upgrade().is_some() && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(weak.upgrade().is_none());
    }
}
