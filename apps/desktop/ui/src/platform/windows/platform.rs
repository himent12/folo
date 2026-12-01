// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/{platform.rs, vsync.rs}
//! `WindowsPlatform`, `WindowsDispatcher`, GDI damage blitting, and compositor frame pacing (`Pacer`).

use super::util::*;
use super::window::{WindowsWindow, module_handle};
use super::{WM_FOLO_CALL, WM_FOLO_FRAME, WM_FOLO_MAIN_TASKS, WM_FOLO_QUIT, offscreen, shell};
use crate::platform::framebuffer::clip_damage_rect;
use crate::platform::services::{
    DispatcherCore, Launcher, MainTaskQueue, Services, impl_dispatcher_core, impl_service_forwarding,
};
use crate::*;
use ::windows::Win32::Foundation::*;
use ::windows::Win32::Graphics::Dwm::{DWM_TIMING_INFO, DwmFlush, DwmGetCompositionTimingInfo};
use ::windows::Win32::Graphics::Gdi::*;
use ::windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
};
use ::windows::Win32::System::Ole::{OleInitialize, OleUninitialize};
use ::windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use ::windows::Win32::UI::Input::KeyboardAndMouse::GetActiveWindow;
use ::windows::Win32::UI::Shell::{CLSID_DragDropHelper, IDropTargetHelper};
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::{PCWSTR, w};
use anyhow::{Context as _, Result};
use async_task::Runnable;
use parking_lot::{Condvar, Mutex};
use std::cell::{Cell, OnceCell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Most background threads alive at once.
pub const MAX_POOL_THREADS: usize = 256;
/// How long an idle pool thread waits for work before it exits.
pub const IDLE_EXIT: Duration = Duration::from_secs(5);
const EARLY_RETURN: Duration = Duration::from_millis(1);
const DEFAULT_PERIOD: Duration = Duration::from_micros(16_666);

#[derive(Default)]
struct MainQueue {
    queue: MainTaskQueue,
    hwnd: AtomicIsize,
}

impl MainQueue {
    fn post_wake(&self) {
        let hwnd = self.hwnd.load(Ordering::Acquire);
        if hwnd != 0 {
            // SAFETY: posting to a window handle; a stale handle only makes the call fail.
            let _ = unsafe { PostMessageW(Some(HWND(hwnd as _)), WM_FOLO_MAIN_TASKS, WPARAM(0), LPARAM(0)) };
        }
    }
    fn run_pending(&self) {
        self.queue.run_one_batch(|| self.post_wake());
    }
}

/// The platform's `PlatformDispatcher`.
pub struct WindowsDispatcher {
    main: Arc<MainQueue>,
    core: DispatcherCore,
}

impl WindowsDispatcher {
    fn new() -> Self {
        Self {
            main: Arc::new(MainQueue::default()),
            core: DispatcherCore::new(MAX_POOL_THREADS, IDLE_EXIT, "folo-ui-pool"),
        }
    }
    fn set_main_window(&self, hwnd: HWND) {
        self.main.hwnd.store(hwnd.0 as isize, Ordering::Release);
        self.main.queue.wake_if_pending(|| self.main.post_wake());
    }
    /// How many background pool threads are alive (for tests and diagnostics).
    pub fn pool_threads(&self) -> usize {
        self.core.threads()
    }
    fn shut_down(&self) {
        self.main.queue.shut_down();
        crate::executor::drop_foreground_futures(self);
        self.core.shut_down();
    }
}

impl PlatformDispatcher for WindowsDispatcher {
    impl_dispatcher_core!(self => self.core);
    fn dispatch_on_main_thread(&self, runnable: Runnable) {
        self.main.queue.push(runnable, || {
            self.main.post_wake();
            true
        });
    }
}

// --- GDI damage blitting & compositor frame pacing ---

/// Copies `rects` of `frame` (device pixels, clipped to the frame) to `hdc`. Returns rects copied.
pub(crate) fn blit(hdc: HDC, frame: &Framebuffer, rects: &[Bounds<DevicePixels>]) -> usize {
    if frame.is_empty() || frame.pixels.len() < frame.width as usize * frame.height as usize {
        return 0;
    }
    let mut copied = 0;
    for rect in rects {
        let Some((x, y, w, h)) = clip_damage_rect(rect, frame.width, frame.height) else { continue };
        let info = top_down_bmi(frame.width as i32, h as i32);
        let band = &frame.pixels[y as usize * frame.width as usize..];
        // SAFETY: `band` holds at least `h` rows of `width` pixels (checked by `clip_damage_rect`),
        // `info` describes that exact top-down 32-bit BI_RGB layout, and `hdc` is a live DC.
        if unsafe {
            SetDIBitsToDevice(
                hdc,
                x as i32,
                y as i32,
                w,
                h,
                x as i32,
                0,
                0,
                h,
                band.as_ptr() as *const _,
                &info,
                DIB_RGB_COLORS,
            )
        } > 0
        {
            copied += 1;
        }
    }
    // SAFETY: flushes GDI's batch so captures and DWM see the updated pixels immediately.
    let _ = unsafe { GdiFlush() };
    copied
}

fn top_down_bmi(width: i32, height: i32) -> BITMAPINFO {
    BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: width,
            biHeight: -height,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB.0,
            ..Default::default()
        },
        ..Default::default()
    }
}

pub(crate) struct FrameSlot {
    pub(crate) hwnd: isize,
    pub(crate) requested: AtomicBool,
    pub(crate) in_flight: AtomicBool,
}

impl FrameSlot {
    pub(crate) fn new(hwnd: HWND) -> Arc<Self> {
        Arc::new(Self {
            hwnd: hwnd.0 as isize,
            requested: AtomicBool::new(false),
            in_flight: AtomicBool::new(false),
        })
    }
}

#[derive(Default)]
struct PacerState {
    waiting: Vec<Arc<FrameSlot>>,
    thread: Option<JoinHandle<()>>,
    stopped: bool,
}

#[derive(Default)]
pub(crate) struct Pacer {
    state: Mutex<PacerState>,
    wake: Condvar,
}

impl Pacer {
    pub(crate) fn request(self: &Arc<Self>, slot: &Arc<FrameSlot>) {
        if slot.requested.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut s = self.state.lock();
        if s.stopped {
            return;
        }
        s.waiting.push(slot.clone());
        if s.thread.is_none() {
            let pacer = self.clone();
            s.thread =
                std::thread::Builder::new().name("folo-ui-vsync".into()).spawn(move || pacer.run()).ok();
        }
        drop(s);
        self.wake.notify_one();
    }

    pub(crate) fn shut_down(&self) {
        let thread = {
            let mut s = self.state.lock();
            s.stopped = true;
            s.waiting.clear();
            s.thread.take()
        };
        self.wake.notify_all();
        if let Some(thread) = thread {
            let _ = thread.join();
        }
    }

    fn run(&self) {
        let period = refresh_period();
        loop {
            {
                let mut s = self.state.lock();
                while s.waiting.is_empty() && !s.stopped {
                    self.wake.wait(&mut s);
                }
                if s.stopped {
                    return;
                }
            }
            let start = Instant::now();
            // SAFETY: no arguments; blocks until the next DWM composition pass.
            let ok = unsafe { DwmFlush() }.is_ok();
            if !ok || start.elapsed() < EARLY_RETURN {
                std::thread::sleep(period.saturating_sub(start.elapsed()));
            }
            self.state.lock().waiting.retain(|slot| {
                if slot.in_flight.swap(true, Ordering::AcqRel) {
                    return true;
                }
                // SAFETY: posting to a window handle; a destroyed window simply fails.
                if unsafe { PostMessageW(Some(HWND(slot.hwnd as _)), WM_FOLO_FRAME, WPARAM(0), LPARAM(0)) }
                    .is_err()
                {
                    slot.in_flight.store(false, Ordering::Release);
                    slot.requested.store(false, Ordering::Release);
                }
                false
            });
        }
    }
}

fn refresh_period() -> Duration {
    let mut info =
        DWM_TIMING_INFO { cbSize: std::mem::size_of::<DWM_TIMING_INFO>() as u32, ..Default::default() };
    // SAFETY: a sized DWM_TIMING_INFO querying the desktop composition timing.
    if unsafe { DwmGetCompositionTimingInfo(HWND::default(), &mut info) }.is_err() {
        return DEFAULT_PERIOD;
    }
    let (num, den) = (info.rateRefresh.uiNumerator as u64, info.rateRefresh.uiDenominator as u64);
    let period = (den * 1_000_000).checked_div(num).map_or(DEFAULT_PERIOD, Duration::from_micros);
    if period < EARLY_RETURN { DEFAULT_PERIOD } else { period }
}

// --- Shared state & WindowsPlatform ---

pub(crate) struct Shared {
    message_window: Cell<HWND>,
    pub(crate) dispatcher: Arc<WindowsDispatcher>,
    pub(crate) pacer: Arc<Pacer>,
    pub(crate) cursor: Cell<Option<HCURSOR>>,
    windows: RefCell<Vec<isize>>,
    pub(crate) icon: HICON,
    drop_helper: OnceCell<Option<IDropTargetHelper>>,
    #[cfg(test)]
    pub(crate) test_client_cursor: Cell<Option<POINT>>,
}

impl Shared {
    pub(crate) fn message_window(&self) -> HWND {
        self.message_window.get()
    }
    pub(crate) fn drop_helper(&self) -> Option<IDropTargetHelper> {
        self.drop_helper
            .get_or_init(|| {
                // SAFETY: creating an in-process COM object on an OLE-initialized thread.
                unsafe { CoCreateInstance(&CLSID_DragDropHelper, None, CLSCTX_INPROC_SERVER) }.ok()
            })
            .clone()
    }
    pub(crate) fn window_closed(&self, hwnd: HWND) {
        let mut windows = self.windows.borrow_mut();
        windows.retain(|&h| h != hwnd.0 as isize);
        if windows.is_empty() {
            // SAFETY: posting WM_QUIT to this thread's message queue.
            unsafe { PostQuitMessage(0) };
        }
    }
    fn active_window(&self) -> Option<HWND> {
        // SAFETY: plain query.
        let active = unsafe { GetActiveWindow() };
        self.windows.borrow().contains(&(active.0 as isize)).then_some(active)
    }
}

/// The Win32 platform. Create it on the thread that will run the message loop.
pub struct WindowsPlatform {
    shared: Rc<Shared>,
    text_system: Arc<dyn PlatformTextSystem>,
    quit_callbacks: RefCell<Vec<Box<dyn FnMut()>>>,
    services: Services,
    _parker: Option<offscreen::Parker>,
}

impl WindowsPlatform {
    /// Sets per-monitor-v2 DPI awareness and OLE on this thread, and creates the message window.
    pub fn new(text_system: Arc<dyn PlatformTextSystem>) -> Result<Self> {
        // SAFETY: thread/process initialization; DPI awareness fails harmlessly if already set.
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            OleInitialize(None).context("unable to initialize OLE")?;
        }
        let dispatcher = Arc::new(WindowsDispatcher::new());
        let message_window = create_message_window(dispatcher.main.clone())?;
        dispatcher.set_main_window(message_window);
        let shared = Rc::new(Shared {
            message_window: Cell::new(message_window),
            dispatcher,
            pacer: Arc::new(Pacer::default()),
            cursor: Cell::new(load_cursor(CursorStyle::Arrow)),
            windows: RefCell::default(),
            icon: load_icon(),
            drop_helper: OnceCell::new(),
            #[cfg(test)]
            test_client_cursor: Cell::new(None),
        });
        let _parker = offscreen().then(offscreen::Parker::install).flatten();
        let services = Services::new(offscreen(), Box::new(Win32Launcher(shared.clone())));
        Ok(Self { shared, text_system, quit_callbacks: RefCell::default(), services, _parker })
    }

    /// Called once the message loop has ended (after `quit`, or when the last window closed).
    pub fn on_quit(&self, callback: Box<dyn FnMut()>) {
        self.quit_callbacks.borrow_mut().push(callback);
    }

    /// The dispatcher, as its concrete type.
    pub fn windows_dispatcher(&self) -> Arc<WindowsDispatcher> {
        self.shared.dispatcher.clone()
    }

    /// Opens a window and returns it as its concrete type (tests and tools reach the handle).
    pub fn open_windows_window(&self, params: WindowParams) -> Result<WindowsWindow> {
        self.open_with_offscreen(params, offscreen())
    }

    pub(crate) fn open_with_offscreen(&self, params: WindowParams, off: bool) -> Result<WindowsWindow> {
        let window = WindowsWindow::new_with_offscreen(params, self.shared.clone(), off)?;
        self.shared.windows.borrow_mut().push(window.hwnd().0 as isize);
        Ok(window)
    }

    #[cfg(test)]
    pub(crate) fn launch_with(&mut self, offscreen: bool, launcher: Box<dyn Launcher>) -> bool {
        std::mem::replace(&mut self.services, Services::new(offscreen, launcher)).offscreen()
    }
    #[cfg(test)]
    pub(crate) fn window_handles(&self) -> Vec<HWND> {
        self.shared.windows.borrow().iter().map(|&h| HWND(h as _)).collect()
    }
    #[cfg(test)]
    pub(crate) fn set_test_client_cursor(&self, point: Option<POINT>) {
        self.shared.test_client_cursor.set(point);
    }
}

impl Drop for WindowsPlatform {
    fn drop(&mut self) {
        self.shared.dispatcher.main.queue.clear();
        self.shared.pacer.shut_down();
        // SAFETY: destroying our message window and pairing OleInitialize on the same thread.
        unsafe {
            let _ = DestroyWindow(self.shared.message_window());
            OleUninitialize();
        }
    }
}

impl Platform for WindowsPlatform {
    fn dispatcher(&self) -> Arc<dyn PlatformDispatcher> {
        self.shared.dispatcher.clone()
    }
    fn text_system(&self) -> Arc<dyn PlatformTextSystem> {
        self.text_system.clone()
    }
    impl_service_forwarding!(self => self.services);

    fn run(&self, on_finish_launching: Box<dyn 'static + FnOnce()>) {
        on_finish_launching();
        let mut msg = MSG::default();
        // SAFETY: standard blocking message loop; keys are translated only when unhandled.
        unsafe {
            while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
                DispatchMessageW(&msg);
            }
        }
        for cb in self.quit_callbacks.borrow_mut().iter_mut() {
            cb();
        }
        self.shared.dispatcher.shut_down();
        self.shared.pacer.shut_down();
    }

    fn quit(&self) {
        // SAFETY: posting to our own message window.
        let _ =
            unsafe { PostMessageW(Some(self.shared.message_window()), WM_FOLO_QUIT, WPARAM(0), LPARAM(0)) };
    }
    fn activate(&self, _: bool) {}
    fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        WindowsDisplay::all()
    }
    fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        WindowsDisplay::primary().map(|d| Rc::new(d) as Rc<dyn PlatformDisplay>)
    }
    fn open_window(&self, options: WindowParams) -> Result<Box<dyn PlatformWindow>> {
        Ok(Box::new(self.open_windows_window(options)?))
    }
    fn window_appearance(&self) -> WindowAppearance {
        system_appearance()
    }
    fn set_cursor_style(&self, style: CursorStyle) {
        let cursor = load_cursor(style);
        if self.shared.cursor.replace(cursor).is_some() != cursor.is_some() {
            // SAFETY: setting a shared system cursor (or none).
            unsafe { SetCursor(cursor) };
        }
    }
    fn write_to_clipboard(&self, item: ClipboardItem) {
        shell::write_to_clipboard(self.shared.message_window(), item);
    }
    fn read_from_clipboard(&self) -> Option<ClipboardItem> {
        shell::read_from_clipboard(self.shared.message_window())
    }
}

struct Win32Launcher(Rc<Shared>);

impl Launcher for Win32Launcher {
    fn open_url(&self, url: &str) {
        let url = url.to_string();
        std::thread::spawn(move || {
            let _ = shell::open_target(&url);
        });
    }
    fn prompt_for_paths(
        &self,
        options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        let (tx, rx) = oneshot::channel();
        let owner = self.0.active_window();
        super::post_call(
            self.0.message_window(),
            Box::new(move || {
                let _ = tx.send(shell::file_open_dialog(&options, owner));
            }),
        );
        rx
    }
    fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        let (tx, rx) = oneshot::channel();
        let (owner, dir, name) =
            (self.0.active_window(), directory.to_path_buf(), suggested_name.map(str::to_string));
        super::post_call(
            self.0.message_window(),
            Box::new(move || {
                let _ = tx.send(shell::file_save_dialog(&dir, name.as_deref(), owner));
            }),
        );
        rx
    }
    fn reveal_path(&self, path: &Path) {
        let path = path.to_path_buf();
        std::thread::spawn(move || {
            // SAFETY: thread-local COM init paired with CoUninitialize around the shell call.
            unsafe {
                let ok = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
                let _ = shell::reveal_in_explorer(&path);
                if ok {
                    CoUninitialize();
                }
            }
        });
    }
}

fn load_icon() -> HICON {
    // SAFETY: loading shared icon resource 1 from our own module.
    unsafe {
        LoadImageW(Some(module_handle().into()), PCWSTR(1 as _), IMAGE_ICON, 0, 0, LR_DEFAULTSIZE | LR_SHARED)
    }
    .map(|h| HICON(h.0))
    .unwrap_or_default()
}

const MESSAGE_CLASS_NAME: PCWSTR = w!("FOLO::PlatformWindow");

fn create_message_window(queue: Arc<MainQueue>) -> Result<HWND> {
    let class = WNDCLASSW {
        lpfnWndProc: Some(message_window_procedure),
        lpszClassName: MESSAGE_CLASS_NAME,
        ..Default::default()
    };
    // SAFETY: registers class and creates message-only window; boxed queue freed at WM_NCDESTROY.
    unsafe {
        RegisterClassW(&class);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            MESSAGE_CLASS_NAME,
            None,
            WINDOW_STYLE(0),
            0,
            0,
            0,
            0,
            Some(HWND_MESSAGE),
            None,
            None,
            None,
        )?;
        set_window_long(hwnd, GWLP_USERDATA, Box::into_raw(Box::new(queue)) as isize);
        Ok(hwnd)
    }
}

unsafe extern "system" fn message_window_procedure(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_FOLO_MAIN_TASKS => {
            let queue = get_window_long(hwnd, GWLP_USERDATA) as *const Arc<MainQueue>;
            if !queue.is_null() {
                // SAFETY: boxed Arc set at creation and alive until WM_NCDESTROY.
                unsafe { (*queue).clone() }.run_pending();
            }
            LRESULT(0)
        }
        WM_FOLO_CALL => {
            let call = lparam.0 as *mut Box<dyn FnOnce()>;
            if !call.is_null() {
                // SAFETY: `post_call` allocated this box for this message.
                let call = unsafe { Box::from_raw(call) };
                call();
            }
            LRESULT(0)
        }
        WM_FOLO_QUIT => {
            // SAFETY: posting WM_QUIT to this thread's queue.
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        WM_NCDESTROY => {
            let queue = set_window_long(hwnd, GWLP_USERDATA, 0) as *mut Arc<MainQueue>;
            if !queue.is_null() {
                // SAFETY: frees the boxed Arc allocated at creation; nothing reads it afterwards.
                drop(unsafe { Box::from_raw(queue) });
            }
            LRESULT(0)
        }
        // SAFETY: default processing.
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn wait_until(done: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !done() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        done()
    }

    #[test]
    fn dispatcher_pacer_and_blit() {
        let d = Arc::new(WindowsDispatcher::new());
        let ((tx, rx), start, dd) = (mpsc::channel(), Instant::now(), d.clone());
        let (r, t) = async_task::spawn(
            async move { tx.send((Instant::now(), std::thread::current().name().map(String::from))).unwrap() },
            move |r| dd.dispatch_after(Duration::from_millis(30), r),
        );
        t.detach();
        r.schedule();
        let (at, thread) = rx.recv_timeout(Duration::from_secs(30)).expect("timer fired");
        assert!(
            at.duration_since(start) >= Duration::from_millis(30)
                && thread.as_deref() == Some("folo-ui-pool")
        );

        let (weak, state, (otx, orx)) = (Arc::downgrade(&d), Rc::new(()), oneshot::channel::<()>());
        let (held, executor) = (state.clone(), ForegroundExecutor::new(d.clone()));
        executor
            .spawn(async move {
                orx.await.ok();
                drop(held);
            })
            .detach();
        d.main.run_pending();
        assert_eq!(Rc::strong_count(&state), 2);
        let dd = d.clone();
        let (r, t) = async_task::spawn(async {}, move |r| dd.dispatch_after(Duration::from_secs(3600), r));
        t.detach();
        r.schedule();
        let timer = d.core.timer_worker_probe().expect("timer thread started");
        d.shut_down();
        assert!(
            Rc::strong_count(&state) == 1 && wait_until(|| d.pool_threads() == 0) && d.main.queue.is_empty()
        );
        std::thread::spawn(move || otx.send(()).ok()).join().expect("no panic off main thread");
        drop((executor, d));
        assert!(wait_until(|| !timer.is_alive()), "timer thread exited");
        assert!(wait_until(|| weak.upgrade().is_none()));

        let pacer = Arc::new(Pacer::default());
        pacer.request(&FrameSlot::new(HWND::default()));
        assert!(pacer.state.lock().thread.is_some());
        pacer.shut_down();
        assert!(pacer.state.lock().thread.is_none() && Arc::strong_count(&pacer) == 1);
        pacer.request(&FrameSlot::new(HWND::default()));
        assert!({
            let s = pacer.state.lock();
            s.thread.is_none() && s.waiting.is_empty()
        });
        pacer.shut_down();
        let p = refresh_period();
        assert!(p >= Duration::from_micros(2_000) && p <= Duration::from_millis(50), "{p:?}");

        let r = |x, y, w, h| {
            Bounds::new(point(DevicePixels(x), DevicePixels(y)), size(DevicePixels(w), DevicePixels(h)))
        };
        let mut frame = Framebuffer::new(4, 3);
        for (i, px) in frame.pixels.iter_mut().enumerate() {
            *px = (0x0010_0000 * i as u32 + i as u32) & 0x00ff_ffff;
        }
        // SAFETY: a memory DC and a top-down 4x3 DIB section created, read back, and freed here.
        unsafe {
            let dc = CreateCompatibleDC(None);
            let mut bits = std::ptr::null_mut();
            let bitmap =
                CreateDIBSection(Some(dc), &top_down_bmi(4, 3), DIB_RGB_COLORS, &mut bits, None, 0).unwrap();
            let old = SelectObject(dc, bitmap.into());
            std::ptr::write_bytes(bits as *mut u32, 0xff, 12);
            assert_eq!(blit(dc, &frame, &[r(1, 1, 2, 2), r(3, 2, 5, 5), r(9, 9, 1, 1)]), 2);
            let _ = GdiFlush();
            let got: Vec<u32> =
                std::slice::from_raw_parts(bits as *const u32, 12).iter().map(|p| p & 0x00ff_ffff).collect();
            SelectObject(dc, old);
            let _ = DeleteObject(bitmap.into());
            let _ = DeleteDC(dc);
            let mut want = vec![0x00ff_ffffu32; 12];
            for (x, y) in [(1, 1), (2, 1), (1, 2), (2, 2), (3, 2)] {
                want[y * 4 + x] = frame.pixels[y * 4 + x];
            }
            assert_eq!(got, want);
        }
    }
}
