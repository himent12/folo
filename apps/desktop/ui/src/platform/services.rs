//! Shared platform runtime helpers: the off-screen service gate (`Services`), re-entrancy-safe window
//! callbacks (`WindowCallbacks`), click-count & cancelled-release helpers, process age / first-present
//! tracing, and the shared main-task queue, background thread pool, and timer wheel.

use crate::{
    DispatchEventResult, MouseButton, PathPromptOptions, Pixels, PlatformInput, RequestFrameOptions, Size,
    WindowControlArea, oneshot,
};
use anyhow::Result;
use async_task::Runnable;
use parking_lot::{Condvar, Mutex, MutexGuard};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

/// Why a file dialog, `open_url` or `reveal_path` did nothing off screen.
pub(crate) const REFUSED: &str =
    "FOLO_UI_OFFSCREEN=1: file dialogs, Explorer and the browser stay closed (they would open on a display)";

/// How a backend launches each service (tests put a recorder in its place).
pub(crate) trait Launcher {
    fn open_url(&self, url: &str);
    fn reveal_path(&self, path: &Path);
    fn prompt_for_paths(&self, options: PathPromptOptions)
    -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>>;
    fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>>;
}

/// A backend's services behind the off-screen gate; its `Platform` methods call these.
pub(crate) struct Services {
    offscreen: bool,
    launcher: Box<dyn Launcher>,
}

impl Services {
    pub(crate) fn new(offscreen: bool, launcher: Box<dyn Launcher>) -> Self {
        Self { offscreen, launcher }
    }
    #[cfg(all(test, windows))]
    pub(crate) fn offscreen(&self) -> bool {
        self.offscreen
    }
    pub(crate) fn open_url(&self, url: &str) {
        if url.is_empty() {
            return;
        }
        if self.offscreen {
            eprintln!("folo-ui: not opening {url}: {REFUSED}");
        } else {
            self.launcher.open_url(url);
        }
    }
    pub(crate) fn reveal_path(&self, path: &Path) {
        if path.as_os_str().is_empty() {
            return;
        }
        if self.offscreen {
            eprintln!("folo-ui: not showing {} in the file manager: {REFUSED}", path.display());
        } else {
            self.launcher.reveal_path(path);
        }
    }
    pub(crate) fn prompt_for_paths(
        &self,
        options: PathPromptOptions,
    ) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        if self.offscreen {
            oneshot::resolved(Err(anyhow::anyhow!(REFUSED)))
        } else {
            self.launcher.prompt_for_paths(options)
        }
    }
    pub(crate) fn prompt_for_new_path(
        &self,
        directory: &Path,
        suggested_name: Option<&str>,
    ) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        if self.offscreen {
            oneshot::resolved(Err(anyhow::anyhow!(REFUSED)))
        } else {
            self.launcher.prompt_for_new_path(directory, suggested_name)
        }
    }
}

/// Forwards the four service methods of `Platform` (`open_url`, `reveal_path`, file dialogs) to `Services`.
macro_rules! impl_service_forwarding {
    ($self:ident => $s:expr) => {
        fn open_url(&$self, url: &str) { $s.open_url(url); }
        fn reveal_path(&$self, path: &std::path::Path) { $s.reveal_path(path); }
        fn prompt_for_paths(&$self, o: crate::PathPromptOptions) -> crate::oneshot::Receiver<anyhow::Result<Option<Vec<std::path::PathBuf>>>> { $s.prompt_for_paths(o) }
        fn prompt_for_new_path(&$self, d: &std::path::Path, n: Option<&str>) -> crate::oneshot::Receiver<anyhow::Result<Option<std::path::PathBuf>>> { $s.prompt_for_new_path(d, n) }
    };
}
pub(crate) use impl_service_forwarding;

/// Forwards `is_main_thread`, `dispatch`, and `dispatch_after` of `PlatformDispatcher` to a `DispatcherCore`.
macro_rules! impl_dispatcher_core {
    ($self:ident => $core:expr) => {
        fn is_main_thread(&$self) -> bool { $core.is_main_thread() }
        fn dispatch(&$self, r: async_task::Runnable) { $core.dispatch(r); }
        fn dispatch_after(&$self, d: std::time::Duration, r: async_task::Runnable) { $core.dispatch_after(d, r); }
    };
}
pub(crate) use impl_dispatcher_core;

pub(crate) type ResizeCallback = Box<dyn FnMut(Size<Pixels>, f32)>;

/// The callbacks the core registers on any `PlatformWindow`.
#[derive(Default)]
pub(crate) struct WindowCallbacks {
    pub(crate) request_frame: Option<Box<dyn FnMut(RequestFrameOptions)>>,
    pub(crate) input: Option<Box<dyn FnMut(PlatformInput) -> DispatchEventResult>>,
    pub(crate) active_status_change: Option<Box<dyn FnMut(bool)>>,
    pub(crate) hover_status_change: Option<Box<dyn FnMut(bool)>>,
    pub(crate) resize: Option<ResizeCallback>,
    pub(crate) moved: Option<Box<dyn FnMut()>>,
    pub(crate) should_close: Option<Box<dyn FnMut() -> bool>>,
    pub(crate) close: Option<Box<dyn FnOnce()>>,
    pub(crate) hit_test_window_control: Option<Box<dyn FnMut() -> Option<WindowControlArea>>>,
    pub(crate) appearance_changed: Option<Box<dyn FnMut()>>,
}

/// Takes a callback or handler out of `cell`, runs `f` with no borrow held, and restores it unless replaced.
pub(crate) fn with_slot<S, C: ?Sized, R>(
    cell: &RefCell<S>,
    slot: impl Fn(&mut S) -> &mut Option<Box<C>>,
    f: impl FnOnce(&mut Box<C>) -> R,
) -> Option<R> {
    let mut item = slot(&mut cell.borrow_mut()).take()?;
    let result = f(&mut item);
    let displaced = {
        let mut state = cell.borrow_mut();
        let place = slot(&mut state);
        if place.is_none() {
            *place = Some(item);
            None
        } else {
            Some(item)
        }
    };
    drop(displaced);
    Some(result)
}

/// Generates the 10 `PlatformWindow::on_*` callback setter methods delegating to a `WindowCallbacks` expr.
/// Each setter drops any previously registered callback after releasing the borrow from `$cb`.
macro_rules! impl_callback_setters {
    ($self:ident => $cb:expr) => {
        fn on_request_frame(&$self, cb: Box<dyn FnMut(crate::RequestFrameOptions)>) {
            let prev = { $cb.request_frame.replace(cb) };
            drop(prev);
        }
        fn on_input(&$self, cb: Box<dyn FnMut(crate::PlatformInput) -> crate::DispatchEventResult>) {
            let prev = { $cb.input.replace(cb) };
            drop(prev);
        }
        fn on_active_status_change(&$self, cb: Box<dyn FnMut(bool)>) {
            let prev = { $cb.active_status_change.replace(cb) };
            drop(prev);
        }
        fn on_hover_status_change(&$self, cb: Box<dyn FnMut(bool)>) {
            let prev = { $cb.hover_status_change.replace(cb) };
            drop(prev);
        }
        fn on_resize(&$self, cb: Box<dyn FnMut(crate::Size<crate::Pixels>, f32)>) {
            let prev = { $cb.resize.replace(cb) };
            drop(prev);
        }
        fn on_moved(&$self, cb: Box<dyn FnMut()>) {
            let prev = { $cb.moved.replace(cb) };
            drop(prev);
        }
        fn on_should_close(&$self, cb: Box<dyn FnMut() -> bool>) {
            let prev = { $cb.should_close.replace(cb) };
            drop(prev);
        }
        fn on_hit_test_window_control(&$self, cb: Box<dyn FnMut() -> Option<crate::WindowControlArea>>) {
            let prev = { $cb.hit_test_window_control.replace(cb) };
            drop(prev);
        }
        fn on_close(&$self, cb: Box<dyn FnOnce()>) {
            let prev = { $cb.close.replace(cb) };
            drop(prev);
        }
        fn on_appearance_changed(&$self, cb: Box<dyn FnMut()>) {
            let prev = { $cb.appearance_changed.replace(cb) };
            drop(prev);
        }
    };
}
pub(crate) use impl_callback_setters;

/// Counts consecutive clicks of the same button within a time interval and spatial tolerance.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ClickTracker {
    last: Option<(MouseButton, Instant, f32, f32)>,
    pub(crate) count: usize,
}

impl ClickTracker {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn press(
        &mut self,
        button: MouseButton,
        x: f32,
        y: f32,
        now: Instant,
        interval: Duration,
        tol_x: f32,
        tol_y: f32,
    ) -> usize {
        let same = self.last.is_some_and(|(b, at, lx, ly)| {
            b == button
                && now.saturating_duration_since(at) < interval
                && (lx - x).abs() <= tol_x
                && (ly - y).abs() <= tol_y
        });
        self.count = if same { self.count + 1 } else { 1 };
        self.last = Some((button, now, x, y));
        self.count
    }
}

/// Clamps a cancelled press's release outside `[min_x..=max_x, min_y..=max_y]` (or empty viewport).
pub(crate) fn clamp_cancelled_position(
    x: f32,
    y: f32,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
) -> (f32, f32) {
    if max_x <= min_x || max_y <= min_y || (x >= min_x && x <= max_x && y >= min_y && y <= max_y) {
        (min_x - 1.0, min_y - 1.0)
    } else {
        (x, y)
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
static PROCESS_START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

#[cfg(any(not(windows), feature = "winit"))]
pub(crate) fn mark_process_start() {
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = PROCESS_START.get_or_init(Instant::now);
}

#[cfg(windows)]
pub(crate) fn process_times() -> Option<(u64, u64, u64)> {
    use ::windows::Win32::Foundation::FILETIME;
    use ::windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let (mut created, mut exited, mut kernel, mut user) = Default::default();
    // SAFETY: current process pseudo-handle and four valid local out pointers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) }
        .ok()?;
    let ticks = |t: FILETIME| (t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64;
    Some((ticks(created), ticks(kernel), ticks(user)))
}

pub(crate) fn process_age() -> Option<Duration> {
    #[cfg(windows)]
    {
        use ::windows::Win32::System::SystemInformation::GetSystemTimePreciseAsFileTime;
        let (created, _, _) = process_times()?;
        // SAFETY: no preconditions.
        let now = unsafe { GetSystemTimePreciseAsFileTime() };
        let now_ticks = (now.dwHighDateTime as u64) << 32 | now.dwLowDateTime as u64;
        Some(Duration::from_nanos(now_ticks.saturating_sub(created) * 100))
    }
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        let start_ticks: f64 = stat[stat.rfind(')')? + 2..].split_whitespace().nth(19)?.parse().ok()?;
        let uptime: f64 =
            std::fs::read_to_string("/proc/uptime").ok()?.split_whitespace().next()?.parse().ok()?;
        Some(Duration::from_secs_f64((uptime - start_ticks / 100.0).max(0.0)))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        PROCESS_START.get().map(Instant::elapsed)
    }
}

pub(crate) fn trace_first_present() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, AtomicOrdering::Relaxed) || std::env::var_os("FOLO_UI_TRACE").is_none_or(|v| v != "1")
    {
        return;
    }
    match process_age() {
        Some(age) => eprintln!("first-present {:.1}", age.as_secs_f64() * 1e3),
        None => eprintln!("first-present ?"),
    }
}

/// Coalesced main-thread runnable queue shared by Win32 and winit dispatchers.
#[derive(Default)]
pub(crate) struct MainTaskQueue(Mutex<MainQueueState>);

#[derive(Default)]
struct MainQueueState {
    tasks: VecDeque<Runnable>,
    wake_pending: bool,
    shut_down: bool,
}

impl MainTaskQueue {
    /// Pushes `runnable` and calls `wake` once per coalesced batch; drops queued tasks if `wake` returns `false`.
    pub(crate) fn push(&self, runnable: Runnable, wake: impl FnOnce() -> bool) {
        let should_wake = {
            let mut s = self.0.lock();
            if s.shut_down {
                drop(s);
                return drop(runnable);
            }
            s.tasks.push_back(runnable);
            !std::mem::replace(&mut s.wake_pending, true)
        };
        if should_wake && !wake() {
            self.clear();
        }
    }

    #[cfg(windows)]
    pub(crate) fn wake_if_pending(&self, wake: impl FnOnce()) {
        let should_wake = {
            let mut s = self.0.lock();
            !s.tasks.is_empty() && !std::mem::replace(&mut s.wake_pending, true)
        };
        if should_wake {
            wake();
        }
    }

    #[cfg(any(not(windows), feature = "winit"))]
    pub(crate) fn drain_all(&self) -> usize {
        let tasks = {
            let mut s = self.0.lock();
            s.wake_pending = false;
            std::mem::take(&mut s.tasks)
        };
        let count = tasks.len();
        for runnable in tasks {
            runnable.run();
        }
        count
    }

    #[cfg(windows)]
    pub(crate) fn run_one_batch(&self, wake: impl FnOnce()) {
        let count = {
            let mut s = self.0.lock();
            s.wake_pending = false;
            s.tasks.len()
        };
        for _ in 0..count {
            let Some(runnable) = self.0.lock().tasks.pop_front() else { break };
            runnable.run();
        }
        self.wake_if_pending(wake);
    }

    pub(crate) fn clear(&self) {
        let tasks = std::mem::take(&mut self.0.lock().tasks);
        drop(tasks);
    }
    #[cfg(all(test, windows))]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.lock().tasks.is_empty()
    }
    pub(crate) fn shut_down(&self) {
        let tasks = {
            let mut s = self.0.lock();
            s.shut_down = true;
            std::mem::take(&mut s.tasks)
        };
        drop(tasks);
    }
}

/// Shared main-thread identity, background pool, and timer wheel for `WindowsDispatcher` and `WinitDispatcher`.
pub(crate) struct DispatcherCore {
    main_thread: ThreadId,
    pool: Arc<BackgroundPool>,
    timers: TimerQueue,
}

impl DispatcherCore {
    pub(crate) fn new(max_threads: usize, idle_exit: Duration, thread_name: &'static str) -> Self {
        Self {
            main_thread: thread::current().id(),
            pool: BackgroundPool::new(max_threads, idle_exit, thread_name),
            timers: TimerQueue::new(),
        }
    }
    pub(crate) fn is_main_thread(&self) -> bool {
        thread::current().id() == self.main_thread
    }
    pub(crate) fn dispatch(&self, runnable: Runnable) {
        self.pool.dispatch(runnable);
    }
    pub(crate) fn dispatch_after(&self, duration: Duration, runnable: Runnable) {
        self.timers.schedule(duration, runnable, &self.pool);
    }
    pub(crate) fn threads(&self) -> usize {
        self.pool.threads()
    }
    #[cfg(test)]
    pub(crate) fn timer_worker_probe(&self) -> Option<TimerWorkerProbe> {
        self.timers.worker_probe()
    }
    pub(crate) fn shut_down(&self) {
        self.timers.shut_down();
        self.pool.shut_down();
    }
}

pub(crate) struct BackgroundPool {
    state: Mutex<PoolState>,
    work: Condvar,
    max_threads: usize,
    idle_exit: Duration,
    thread_name: &'static str,
}

#[derive(Default)]
struct PoolState {
    queue: VecDeque<Runnable>,
    threads: usize,
    idle: usize,
    wakeups: usize,
    shut_down: bool,
}

impl BackgroundPool {
    pub(crate) fn new(max_threads: usize, idle_exit: Duration, thread_name: &'static str) -> Arc<Self> {
        Arc::new(Self { state: Mutex::default(), work: Condvar::new(), max_threads, idle_exit, thread_name })
    }

    pub(crate) fn dispatch(self: &Arc<Self>, runnable: Runnable) {
        let mut s = self.state.lock();
        if s.shut_down {
            drop(s);
            return drop(runnable);
        }
        s.queue.push_back(runnable);
        if s.idle > s.wakeups {
            s.wakeups += 1;
            self.work.notify_one();
        } else if s.threads < self.max_threads {
            let pool = self.clone();
            if thread::Builder::new().name(self.thread_name.into()).spawn(move || pool.work()).is_ok() {
                s.threads += 1;
            } else if s.threads == 0 {
                let runnable = s.queue.pop_back();
                drop(s);
                if let Some(runnable) = runnable {
                    runnable.run();
                }
            }
        }
    }

    fn work(&self) {
        let mut s = self.state.lock();
        loop {
            if let Some(runnable) = s.queue.pop_front() {
                MutexGuard::unlocked(&mut s, || runnable.run());
                continue;
            }
            if s.shut_down {
                s.threads -= 1;
                return;
            }
            s.idle += 1;
            let timed_out = self.work.wait_for(&mut s, self.idle_exit).timed_out();
            s.idle -= 1;
            if s.wakeups > 0 {
                s.wakeups -= 1;
            } else if timed_out && s.queue.is_empty() {
                s.threads -= 1;
                return;
            }
        }
    }

    pub(crate) fn threads(&self) -> usize {
        self.state.lock().threads
    }

    pub(crate) fn shut_down(&self) {
        let queue = {
            let mut s = self.state.lock();
            s.shut_down = true;
            std::mem::take(&mut s.queue)
        };
        self.work.notify_all();
        drop(queue);
    }
}

pub(crate) struct TimerQueue {
    slot: Mutex<TimerSlot>,
    #[cfg(test)]
    on_start: Mutex<Option<Box<dyn Fn() + Send>>>,
}

enum TimerSlot {
    NotStarted,
    Running(Arc<TimerWorker>),
    ShutDown,
}

struct TimerWorker {
    queue: Mutex<BinaryHeap<Delayed>>,
    changed: Condvar,
    stopped: AtomicBool,
}

struct Delayed(Instant, u64, Runnable);
impl PartialEq for Delayed {
    fn eq(&self, o: &Self) -> bool {
        (self.0, self.1) == (o.0, o.1)
    }
}
impl Eq for Delayed {}
impl PartialOrd for Delayed {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Delayed {
    fn cmp(&self, o: &Self) -> Ordering {
        (o.0, o.1).cmp(&(self.0, self.1))
    }
}

fn push_delayed(heap: &mut BinaryHeap<Delayed>, at: Instant, runnable: Runnable) -> bool {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let earliest = heap.peek().is_none_or(|top| at < top.0);
    heap.push(Delayed(at, SEQ.fetch_add(1, AtomicOrdering::Relaxed), runnable));
    earliest
}

fn pop_due(heap: &mut BinaryHeap<Delayed>, now: Instant) -> Vec<Runnable> {
    let mut due = Vec::new();
    while heap.peek().is_some_and(|top| top.0 <= now) {
        due.push(heap.pop().expect("peeked").2);
    }
    due
}

#[cfg(test)]
pub(crate) struct TimerWorkerProbe(std::sync::Weak<TimerWorker>);

#[cfg(test)]
impl TimerWorkerProbe {
    pub(crate) fn is_alive(&self) -> bool {
        self.0.upgrade().is_some()
    }
}

impl TimerQueue {
    pub(crate) fn new() -> Self {
        Self {
            slot: Mutex::new(TimerSlot::NotStarted),
            #[cfg(test)]
            on_start: Mutex::default(),
        }
    }

    pub(crate) fn schedule(&self, duration: Duration, runnable: Runnable, pool: &Arc<BackgroundPool>) {
        if duration.is_zero() {
            return pool.dispatch(runnable);
        }
        let worker = {
            let mut slot = self.slot.lock();
            match &*slot {
                TimerSlot::Running(w) => Some(w.clone()),
                TimerSlot::ShutDown => None,
                TimerSlot::NotStarted => {
                    #[cfg(test)]
                    if let Some(hook) = &*self.on_start.lock() {
                        hook();
                    }
                    let worker = Arc::new(TimerWorker {
                        queue: Mutex::default(),
                        changed: Condvar::new(),
                        stopped: AtomicBool::new(false),
                    });
                    let (w, pool) = (worker.clone(), pool.clone());
                    thread::Builder::new()
                        .name("folo-ui-timer".into())
                        .spawn(move || w.run(&pool))
                        .expect("failed to start the folo-ui timer thread");
                    *slot = TimerSlot::Running(worker.clone());
                    Some(worker)
                }
            }
        };
        match worker {
            Some(worker) => worker.schedule(Instant::now() + duration, runnable),
            None => drop(runnable),
        }
    }

    #[cfg(test)]
    pub(crate) fn worker_probe(&self) -> Option<TimerWorkerProbe> {
        match &*self.slot.lock() {
            TimerSlot::Running(worker) => Some(TimerWorkerProbe(Arc::downgrade(worker))),
            _ => None,
        }
    }

    pub(crate) fn shut_down(&self) {
        let slot = std::mem::replace(&mut *self.slot.lock(), TimerSlot::ShutDown);
        if let TimerSlot::Running(worker) = slot {
            worker.shut_down();
        }
    }
}

impl TimerWorker {
    fn schedule(&self, at: Instant, runnable: Runnable) {
        let mut queue = self.queue.lock();
        if self.stopped.load(AtomicOrdering::Relaxed) {
            drop(queue);
            return drop(runnable);
        }
        if push_delayed(&mut queue, at, runnable) {
            self.changed.notify_one();
        }
    }

    fn run(&self, pool: &Arc<BackgroundPool>) {
        let mut queue = self.queue.lock();
        while !self.stopped.load(AtomicOrdering::Relaxed) {
            let due = pop_due(&mut queue, Instant::now());
            if !due.is_empty() {
                MutexGuard::unlocked(&mut queue, || due.into_iter().for_each(|r| pool.dispatch(r)));
            } else if let Some(at) = queue.peek().map(|top| top.0) {
                self.changed.wait_until(&mut queue, at);
            } else {
                self.changed.wait(&mut queue);
            }
        }
    }

    fn shut_down(&self) {
        let heap = {
            let mut queue = self.queue.lock();
            self.stopped.store(true, AtomicOrdering::Relaxed);
            std::mem::take(&mut *queue)
        };
        self.changed.notify_all();
        drop(heap);
    }
}

#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct Recorder(pub(crate) std::rc::Rc<RefCell<Vec<String>>>);

#[cfg(test)]
impl Launcher for Recorder {
    fn open_url(&self, url: &str) {
        self.0.borrow_mut().push(format!("url {url}"));
    }
    fn reveal_path(&self, path: &Path) {
        self.0.borrow_mut().push(format!("reveal {}", path.display()));
    }
    fn prompt_for_paths(&self, _: PathPromptOptions) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>> {
        self.0.borrow_mut().push("open dialog".into());
        oneshot::resolved(Ok(None))
    }
    fn prompt_for_new_path(&self, _: &Path, _: Option<&str>) -> oneshot::Receiver<Result<Option<PathBuf>>> {
        self.0.borrow_mut().push("save dialog".into());
        oneshot::resolved(Ok(None))
    }
}

#[cfg(test)]
pub(crate) fn call_each(
    open_url: impl Fn(&str),
    reveal_path: impl Fn(&Path),
    prompt_for_paths: impl Fn(PathPromptOptions) -> oneshot::Receiver<Result<Option<Vec<PathBuf>>>>,
    prompt_for_new_path: impl Fn(&Path, Option<&str>) -> oneshot::Receiver<Result<Option<PathBuf>>>,
) -> (bool, bool) {
    fn refused<T>(r: Result<Option<Result<T>>, oneshot::Canceled>) -> bool {
        matches!(r, Ok(Some(Err(e))) if e.to_string() == REFUSED)
    }
    open_url("https://example.com/docs");
    reveal_path(Path::new("D:/folo/models/m.onnx"));
    let opts = PathPromptOptions { files: true, directories: false, multiple: false, prompt: None };
    (
        refused(prompt_for_paths(opts).try_recv()),
        refused(prompt_for_new_path(Path::new("D:/folo"), Some("x.txt")).try_recv()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;

    fn spawn(sched: impl Fn(Runnable) + Send + Sync + 'static, f: impl FnOnce() + Send + 'static) {
        let (r, t) = async_task::spawn(async move { f() }, sched);
        t.detach();
        r.schedule();
    }

    #[test]
    fn services_gate_process_age_clicks_and_cancelled_position() {
        let rec = Recorder::default();
        let run = |s: &Services| {
            call_each(
                |u| s.open_url(u),
                |p| s.reveal_path(p),
                |o| s.prompt_for_paths(o),
                |d, n| s.prompt_for_new_path(d, n),
            )
        };
        assert_eq!(run(&Services::new(true, Box::new(rec.clone()))), (true, true));
        assert!(rec.0.borrow().is_empty());
        let on = Services::new(false, Box::new(rec.clone()));
        assert_eq!(run(&on), (false, false));
        assert_eq!(
            *rec.0.borrow(),
            ["url https://example.com/docs", "reveal D:/folo/models/m.onnx", "open dialog", "save dialog"]
        );
        on.open_url("");
        on.reveal_path(Path::new(""));
        assert_eq!(rec.0.borrow().len(), 4);

        #[cfg(any(not(windows), feature = "winit"))]
        mark_process_start();
        assert!(process_age().expect("age") < Duration::from_secs(3600));

        let (mut clicks, t0, iv) = (ClickTracker::default(), Instant::now(), Duration::from_millis(400));
        #[rustfmt::skip]
        let click_cases = [
            (MouseButton::Left, 10., 0, 1), (MouseButton::Left, 14., 150, 2),
            (MouseButton::Left, 15., 300, 3), (MouseButton::Left, 21., 350, 1),
            (MouseButton::Right, 21., 360, 1), (MouseButton::Right, 21., 760, 1),
        ];
        for (btn, x, ms, want) in click_cases {
            assert_eq!(clicks.press(btn, x, 10., t0 + Duration::from_millis(ms), iv, 5., 5.), want);
        }
        #[rustfmt::skip]
        let clamp_cases = [
            ((50., 50.), (200., 100.), (-1., -1.)), ((200., 100.), (200., 100.), (-1., -1.)),
            ((240., 40.), (200., 100.), (240., 40.)), ((50., 50.), (0., 0.), (-1., -1.)),
        ];
        for (pos, max, want) in clamp_cases {
            assert_eq!(clamp_cancelled_position(pos.0, pos.1, 0., 0., max.0, max.1), want);
        }
    }

    #[test]
    fn callback_replacement_drops_old_callback_after_releasing_borrow() {
        use crate::headless::HeadlessPlatform;
        use crate::{Bounds, FixedTextSystem, Platform, PlatformWindow, WindowKind, WindowParams, px, size};
        let platform = HeadlessPlatform::new(size(px(100.), px(100.)), 1.0, Arc::new(FixedTextSystem::new()));
        let params = WindowParams {
            bounds: Bounds::default(),
            titlebar: None,
            kind: WindowKind::Normal,
            is_movable: true,
            is_resizable: true,
            is_minimizable: true,
            focus: false,
            show: false,
            display_id: None,
            window_min_size: None,
            app_id: None,
        };
        let win = std::rc::Rc::new(platform.open_window(params).unwrap());
        let nested_ran = std::rc::Rc::new(std::cell::Cell::new(false));
        struct ReregisterOnDrop(std::rc::Rc<Box<dyn PlatformWindow>>, std::rc::Rc<std::cell::Cell<bool>>);
        impl Drop for ReregisterOnDrop {
            fn drop(&mut self) {
                let flag = self.1.clone();
                self.0.on_close(Box::new(move || flag.set(true)));
                self.1.set(true);
            }
        }
        let guard = ReregisterOnDrop(win.clone(), nested_ran.clone());
        win.on_moved(Box::new(move || {
            let _ = &guard;
        }));
        win.on_moved(Box::new(|| {}));
        assert!(nested_ran.get(), "old callback dropped and re-registered another without panicking");
    }

    #[test]
    fn pool_grows_and_timer_heap_and_shutdown_races() {
        let pool = BackgroundPool::new(64, Duration::from_secs(5), "folo-ui-test");
        let gate = Arc::new((Mutex::new((0usize, false)), Condvar::new()));
        let (tx, rx) = mpsc::channel();
        for _ in 0..40 {
            let (p, g, tx) = (pool.clone(), gate.clone(), tx.clone());
            spawn(
                move |r| p.dispatch(r),
                move || {
                    let mut s = g.0.lock();
                    s.0 += 1;
                    if s.0 == 40 {
                        g.1.notify_all();
                    }
                    while !s.1 {
                        g.1.wait(&mut s);
                    }
                    drop(s);
                    tx.send(()).unwrap();
                },
            );
        }
        let arrived = {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut s = gate.0.lock();
            while s.0 < 40 && !gate.1.wait_until(&mut s, deadline).timed_out() {}
            let n = s.0;
            s.1 = true;
            gate.1.notify_all();
            n
        };
        assert_eq!(arrived, 40, "40 workers did not run concurrently before timeout");
        for _ in 0..40 {
            rx.recv_timeout(Duration::from_secs(10)).expect("job ran");
        }
        assert!(pool.threads() >= 40);
        let done = Arc::new(AtomicUsize::new(0));
        for _ in 0..1000 {
            let (p, d) = (pool.clone(), done.clone());
            spawn(
                move |r| p.dispatch(r),
                move || {
                    d.fetch_add(1, AtomicOrdering::SeqCst);
                },
            );
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while done.load(AtomicOrdering::SeqCst) < 1000 && Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(done.load(AtomicOrdering::SeqCst) == 1000 && pool.threads() <= 64);
        pool.shut_down();

        let (base, ran, mut heap) = (Instant::now(), Arc::new(Mutex::new(Vec::new())), BinaryHeap::new());
        for (i, ms) in [(0, 60u64), (1, 20), (2, 40), (3, 80), (4, 20)] {
            let ran = ran.clone();
            let (r, t) = async_task::spawn(async move { ran.lock().push(i) }, |_| {});
            t.detach();
            push_delayed(&mut heap, base + Duration::from_millis(ms), r);
        }
        let mut pop = |ms| {
            for r in pop_due(&mut heap, base + Duration::from_millis(ms)) {
                r.run();
            }
            std::mem::take(&mut *ran.lock())
        };
        assert_eq!((pop(19), pop(40), pop(79), pop(1000)), (vec![], vec![1, 4, 2], vec![0], vec![3]));

        struct Rearms(Arc<(TimerQueue, Arc<BackgroundPool>)>);
        impl Drop for Rearms {
            fn drop(&mut self) {
                let (r, t) = async_task::spawn(async {}, |_| {});
                t.detach();
                self.0.0.schedule(Duration::from_secs(3600), r, &self.0.1);
            }
        }
        let new_pair = || Arc::new((TimerQueue::new(), BackgroundPool::new(4, Duration::from_secs(1), "t")));
        let shut = |p: Arc<(TimerQueue, Arc<BackgroundPool>)>, tx: mpsc::Sender<()>| {
            thread::spawn(move || {
                p.0.shut_down();
                p.1.shut_down();
                tx.send(()).unwrap();
            })
        };
        let (pair, (tx, rx)) = (new_pair(), mpsc::channel());
        let (rearms, p) = (Rearms(pair.clone()), pair.clone());
        spawn(move |r| p.0.schedule(Duration::from_secs(3600), r, &p.1), move || drop(rearms));
        let _ = shut(pair.clone(), tx);
        rx.recv_timeout(Duration::from_secs(10)).expect("shutdown returns");
        assert!(matches!(*pair.0.slot.lock(), TimerSlot::ShutDown));

        let pair = new_pair();
        let ((etx, erx), (gtx, grx), (dtx, drx)) = (mpsc::channel(), mpsc::channel::<()>(), mpsc::channel());
        let grx = std::sync::Mutex::new(grx);
        *pair.0.on_start.lock() = Some(Box::new(move || {
            etx.send(()).unwrap();
            grx.lock().unwrap().recv().unwrap();
        }));
        let p2 = pair.clone();
        let starter =
            thread::spawn(move || spawn(move |r| p2.0.schedule(Duration::from_secs(3600), r, &p2.1), || {}));
        erx.recv_timeout(Duration::from_secs(5)).expect("timer starting");
        let stopper = shut(pair.clone(), dtx);
        assert!(drx.recv_timeout(Duration::from_millis(200)).is_err());
        gtx.send(()).unwrap();
        starter.join().unwrap();
        stopper.join().unwrap();
        assert!(matches!(*pair.0.slot.lock(), TimerSlot::ShutDown) && Arc::strong_count(&pair) == 1);
    }
}
