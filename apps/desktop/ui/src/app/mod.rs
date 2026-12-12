//! The app runtime: `Application`, `App` (in `Rc<AppCell>`), `AppContext`, globals, windows, platform ops,
//! and startup tracing. Owner tag: `"runtime"`.

mod context;
mod entity_map;
mod shot;
mod subscription;
#[cfg(test)]
mod tests;

pub use context::*;
pub use entity_map::*;
pub use shot::CountingAlloc;
pub use subscription::*;
pub use trace::{trace_at_next_frame, trace_point};

use std::{
    any::{Any, TypeId},
    cell::{Ref, RefCell, RefMut},
    collections::{HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    rc::{Rc, Weak},
    sync::Arc,
    task::Poll,
    time::Duration,
};

use anyhow::{Context as _, anyhow};

use crate::{
    AnyView, AnyWindowHandle, AssetSource, BackgroundExecutor, ClipboardItem, DispatchPhase, FocusMap,
    ForegroundExecutor, KeyBinding, Keymap, PathPromptOptions, Platform, PlatformDisplay, Render, TextSystem,
    Window, WindowHandle, WindowId, WindowOptions,
};

/// The app before it runs: `Application::new().with_assets(..).run(|cx| ..)`.
pub struct Application(Rc<AppCell>, Option<shot::HeadlessRun>);

impl Application {
    /// An app on the default platform: Win32 on Windows; winit elsewhere (or `FOLO_UI_PLATFORM=winit`).
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        trace::mark_start();
        let args: Vec<String> = std::env::args().collect();
        match shot::HeadlessRun::from_args(&args) {
            Ok(Some((app, run))) => return Application(app, Some(run)),
            Ok(None) => {}
            Err(error) => {
                eprintln!("folo-ui: {error:#}");
                std::process::exit(2)
            }
        }
        native_text_system()
            .and_then(native_application)
            .unwrap_or_else(|error| panic!("cannot start the platform: {error:#}"))
    }

    #[cfg(windows)]
    fn windows(text_system: Arc<dyn crate::PlatformTextSystem>) -> anyhow::Result<Self> {
        let platform = Rc::new(crate::platform::windows::WindowsPlatform::new(text_system)?);
        let app = App::new_app(platform.clone(), Arc::new(()));
        let weak = Rc::downgrade(&app);
        platform.on_quit(Box::new(move || {
            if let Some(app) = weak.upgrade()
                && let Some(mut app) = app.try_borrow_mut()
            {
                app.update(|cx| cx.quit());
            }
        }));
        Ok(Application(app, None))
    }

    /// An app on the headless platform (tests, `--shot`). Prefer `HeadlessApp`, which also drives it.
    pub fn headless(options: crate::HeadlessOptions) -> Self {
        let platform = crate::platform::headless::HeadlessPlatform::from_options(options);
        Application(App::new_app(Rc::new(platform), Arc::new(())), None)
    }

    /// Where `svg()` and other assets load from.
    pub fn with_assets(self, asset_source: impl AssetSource) -> Self {
        self.0.borrow_mut().asset_source = Arc::new(asset_source);
        self
    }

    /// Runs the platform's loop; `on_finish_launching` runs once it is up. Returns when the app quits.
    pub fn run<F: 'static + FnOnce(&mut App)>(self, on_finish_launching: F) {
        let this = self.0.clone();
        if let Some(run) = self.1 {
            run.execute(this, on_finish_launching);
            return;
        }
        let platform = self.0.borrow().platform.clone();
        platform.run(Box::new(move || this.update(on_finish_launching)));
    }
}

fn native_text_system() -> anyhow::Result<Arc<dyn crate::PlatformTextSystem>> {
    #[cfg(all(windows, feature = "winit", feature = "portable-text"))]
    if std::env::var("FOLO_UI_PLATFORM").is_ok_and(|p| p == "winit") {
        return crate::platform::headless::text_backend(crate::TextBackend::Portable);
    }
    crate::platform::headless::text_backend(crate::TextBackend::Native)
}

fn native_application(text_system: Arc<dyn crate::PlatformTextSystem>) -> anyhow::Result<Application> {
    #[cfg(any(not(windows), feature = "winit"))]
    if cfg!(not(windows)) || std::env::var("FOLO_UI_PLATFORM").is_ok_and(|p| p == "winit") {
        let platform = Rc::new(crate::platform::winit::WinitPlatform::new(text_system)?);
        return Ok(Application(App::new_app(platform, Arc::new(())), None));
    }
    #[cfg(windows)]
    {
        Application::windows(text_system)
    }
    #[cfg(not(windows))]
    {
        unreachable!("winit is the only backend off Windows")
    }
}

/// The cell that holds the app: borrowed for each platform callback and task wake-up.
pub struct AppCell {
    app: RefCell<App>,
    // WM_GETOBJECT can run during a native callback that already holds the app
    // borrow. Keep only the window handles here, never an action to replay.
    #[cfg(windows)]
    pending_snapshots: RefCell<Vec<AnyWindowHandle>>,
}

impl AppCell {
    /// Borrows the app.
    #[track_caller]
    pub fn borrow(&self) -> Ref<'_, App> {
        self.app.borrow()
    }

    /// Borrows the app mutably (panics on a re-entrant borrow).
    #[track_caller]
    pub fn borrow_mut(&self) -> RefMut<'_, App> {
        self.app.borrow_mut()
    }

    pub(crate) fn try_borrow(&self) -> Option<Ref<'_, App>> {
        self.app.try_borrow().ok()
    }

    pub(crate) fn try_borrow_mut(&self) -> Option<RefMut<'_, App>> {
        self.app.try_borrow_mut().ok()
    }

    #[cfg(windows)]
    pub(crate) fn defer_accessibility_snapshot(&self, window: AnyWindowHandle) {
        let mut pending = self.pending_snapshots.borrow_mut();
        if !pending.contains(&window) {
            pending.push(window);
        }
    }

    /// Runs `f` with the app, then flushes its effects.
    #[track_caller]
    pub fn update<R>(&self, f: impl FnOnce(&mut App) -> R) -> R {
        self.borrow_mut().update(f)
    }
}

/// A type that can be stored as a global.
pub trait Global: 'static {}

pub(crate) type GlobalActionListener = Rc<dyn Fn(&dyn Any, DispatchPhase, &mut App)>;
pub(crate) type Handler = Box<dyn FnMut(&mut App) -> bool + 'static>;
pub(crate) type Listener = (TypeId, Box<dyn FnMut(&dyn Any, &mut App) -> bool + 'static>);
pub(crate) type QuitHandler = Box<dyn FnMut(&mut App) -> LocalBoxFuture + 'static>;
pub(crate) type WindowClosedHandler = Box<dyn FnMut(&mut App) + 'static>;
pub(crate) type LocalBoxFuture = std::pin::Pin<Box<dyn Future<Output = ()> + 'static>>;

const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(100);

/// The app: entities, windows, globals, keymap, executors, the platform.
pub struct App {
    pub(crate) this: Weak<AppCell>,
    pub(crate) platform: Rc<dyn Platform>,
    pub(crate) text_system: Arc<TextSystem>,
    pub(crate) asset_source: Arc<dyn AssetSource>,
    pub(crate) background_executor: BackgroundExecutor,
    pub(crate) foreground_executor: ForegroundExecutor,
    pub(crate) entities: EntityMap,
    pub(crate) windows: HashMap<WindowId, Option<Box<Window>>>,
    pub(crate) window_order: Vec<WindowId>,
    pub(crate) next_window_id: u64,
    pub(crate) focus_handles: Arc<FocusMap>,
    pub(crate) globals_by_type: HashMap<TypeId, Box<dyn Any>>,
    pub(crate) keymap: Rc<RefCell<Keymap>>,
    pub(crate) global_action_listeners: HashMap<TypeId, Vec<GlobalActionListener>>,
    pub(crate) pending_effects: VecDeque<Effect>,
    pub(crate) pending_updates: usize,
    pub(crate) flushing_effects: bool,
    pub(crate) observers: SubscriberSet<crate::EntityId, Handler>,
    pub(crate) event_listeners: SubscriberSet<crate::EntityId, Listener>,
    pub(crate) global_observers: SubscriberSet<TypeId, Handler>,
    pub(crate) quit_observers: SubscriberSet<(), QuitHandler>,
    pub(crate) window_closed_observers: SubscriberSet<(), WindowClosedHandler>,
    pub(crate) propagate_event: bool,
    pub(crate) quitting: bool,
    pub(crate) pending_notifications: HashSet<crate::EntityId>,
    pub(crate) pending_global_notifications: HashSet<TypeId>,
    pub(crate) windows_need_refresh: bool,
    pub(crate) drawing_window: Option<WindowId>,
}

macro_rules! forward_platform {
    ($( $doc:literal pub fn $name:ident(&self $(, $arg:ident : $aty:ty)*) -> $ret:ty; )*) => {$(
        #[doc = $doc]
        pub fn $name(&self $(, $arg: $aty)*) -> $ret {
            self.platform.$name($($arg),*)
        }
    )*};
}

impl App {
    pub(crate) fn new_app(platform: Rc<dyn Platform>, asset_source: Arc<dyn AssetSource>) -> Rc<AppCell> {
        let dispatcher = platform.dispatcher();
        let text_system = Arc::new(TextSystem::new(platform.text_system()));
        Rc::new_cyclic(|this| AppCell {
            #[cfg(windows)]
            pending_snapshots: RefCell::default(),
            app: RefCell::new(App {
                this: this.clone(),
                platform,
                text_system,
                asset_source,
                background_executor: BackgroundExecutor::new(dispatcher.clone()),
                foreground_executor: ForegroundExecutor::new(dispatcher),
                entities: EntityMap::new(),
                windows: HashMap::new(),
                window_order: Vec::new(),
                next_window_id: 1,
                focus_handles: Arc::default(),
                globals_by_type: HashMap::new(),
                keymap: Rc::default(),
                global_action_listeners: HashMap::new(),
                pending_effects: VecDeque::new(),
                pending_updates: 0,
                flushing_effects: false,
                observers: SubscriberSet::new(),
                event_listeners: SubscriberSet::new(),
                global_observers: SubscriberSet::new(),
                quit_observers: SubscriberSet::new(),
                window_closed_observers: SubscriberSet::new(),
                propagate_event: true,
                quitting: false,
                pending_notifications: HashSet::new(),
                pending_global_notifications: HashSet::new(),
                windows_need_refresh: false,
                drawing_window: None,
            }),
        })
    }

    pub(crate) fn update<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.pending_updates += 1;
        let result = f(self);
        if !self.flushing_effects && self.pending_updates == 1 {
            self.flushing_effects = true;
            self.flush_effects();
            self.flushing_effects = false;
        }
        self.pending_updates -= 1;
        result
    }

    /// The background executor.
    pub fn background_executor(&self) -> &BackgroundExecutor {
        &self.background_executor
    }

    /// The UI-thread executor.
    pub fn foreground_executor(&self) -> &ForegroundExecutor {
        &self.foreground_executor
    }

    /// Spawns `f` on the UI thread with an `AsyncApp`.
    pub fn spawn<AsyncFn: AsyncFnOnce(&mut AsyncApp) -> R + 'static, R: 'static>(
        &self,
        f: AsyncFn,
    ) -> crate::Task<R> {
        let mut cx = self.to_async();
        self.foreground_executor.spawn(async move { f(&mut cx).await })
    }

    /// An `AsyncApp` for this app.
    pub fn to_async(&self) -> AsyncApp {
        AsyncApp {
            app: self.this.clone(),
            background_executor: self.background_executor.clone(),
            foreground_executor: self.foreground_executor.clone(),
        }
    }

    /// Runs `f` after the current effect flush.
    pub fn defer(&mut self, f: impl FnOnce(&mut App) + 'static) {
        self.push_effect(Effect::Defer { callback: Box::new(f) });
    }

    /// The app-wide text system (fonts, metrics).
    pub fn text_system(&self) -> &Arc<TextSystem> {
        &self.text_system
    }

    /// The asset source.
    pub fn asset_source(&self) -> &Arc<dyn AssetSource> {
        &self.asset_source
    }

    /// Adds key bindings.
    pub fn bind_keys(&mut self, bindings: impl IntoIterator<Item = KeyBinding>) {
        self.keymap.borrow_mut().add_bindings(bindings);
        self.refresh_windows();
    }

    /// The keymap.
    pub fn keymap(&self) -> Rc<RefCell<Keymap>> {
        self.keymap.clone()
    }

    /// Stops the mouse or key event being dispatched from reaching further listeners.
    pub fn stop_propagation(&mut self) {
        self.propagate_event = false;
    }

    /// Lets the event continue to further listeners (undoes `stop_propagation`).
    pub fn propagate(&mut self) {
        self.propagate_event = true;
    }

    /// Marks every window dirty (each draws at its next refresh).
    pub fn refresh_windows(&mut self) {
        self.push_effect(Effect::RefreshWindows);
    }

    /// Registers `on_closed` to run when a window has closed.
    pub fn on_window_closed(&self, on_closed: impl FnMut(&mut App) + 'static) -> Subscription {
        let (subscription, activate) = self.window_closed_observers.insert((), Box::new(on_closed));
        activate();
        subscription
    }

    /// Makes a new focus handle.
    pub fn focus_handle(&self) -> crate::FocusHandle {
        crate::FocusHandle::new(&self.focus_handles)
    }

    /// Releases the caller's reference to `image`.
    pub fn drop_image(&mut self, image: Arc<crate::RenderImage>, _current_window: Option<&mut Window>) {
        drop(image);
    }

    // --- Globals ---

    /// Stores `global`, replacing any previous value of its type.
    pub fn set_global<G: Global>(&mut self, global: G) {
        self.globals_by_type.insert(TypeId::of::<G>(), Box::new(global));
        self.push_effect(Effect::NotifyGlobalObservers { global_type: TypeId::of::<G>() });
    }

    /// The global of type `G`. Panics when there is none.
    #[track_caller]
    pub fn global<G: Global>(&self) -> &G {
        self.try_global::<G>().expect("no global of this type has been set")
    }

    /// The global of type `G`, if set.
    pub fn try_global<G: Global>(&self) -> Option<&G> {
        self.globals_by_type.get(&TypeId::of::<G>()).map(|g| g.downcast_ref::<G>().expect("global type"))
    }

    /// The global of type `G`, mutably (observers are notified). Panics when there is none.
    #[track_caller]
    pub fn global_mut<G: Global>(&mut self) -> &mut G {
        self.push_effect(Effect::NotifyGlobalObservers { global_type: TypeId::of::<G>() });
        self.globals_by_type
            .get_mut(&TypeId::of::<G>())
            .and_then(|g| g.downcast_mut::<G>())
            .expect("no global of this type has been set")
    }

    /// Whether a global of type `G` is set.
    pub fn has_global<G: Global>(&self) -> bool {
        self.globals_by_type.contains_key(&TypeId::of::<G>())
    }

    /// Updates the global of type `G` (leased out for the call, so `f` gets the app too).
    #[track_caller]
    pub fn update_global<G: Global, R>(&mut self, f: impl FnOnce(&mut G, &mut App) -> R) -> R {
        self.update(|cx| {
            let type_id = TypeId::of::<G>();
            let mut global =
                cx.globals_by_type.remove(&type_id).expect("no global of this type has been set");
            let result = f(global.downcast_mut::<G>().expect("global type"), cx);
            cx.globals_by_type.insert(type_id, global);
            cx.push_effect(Effect::NotifyGlobalObservers { global_type: type_id });
            result
        })
    }

    // --- Windows ---

    /// Opens a window whose root view `build_root_view` makes.
    pub fn open_window<V: 'static + Render>(
        &mut self,
        options: WindowOptions,
        build_root_view: impl FnOnce(&mut Window, &mut App) -> Entity<V>,
    ) -> anyhow::Result<WindowHandle<V>> {
        self.update(|cx| {
            let id = WindowId(cx.next_window_id);
            cx.next_window_id += 1;
            let handle = WindowHandle::<V>::new(id);
            cx.windows.insert(id, None);
            match Window::new(handle.into(), options, cx) {
                Ok(mut window) => {
                    let root_view = build_root_view(&mut window, cx);
                    window.root = Some(root_view.into());
                    window.refresh();
                    cx.windows.insert(id, Some(Box::new(window)));
                    cx.window_order.push(id);
                    Ok(handle)
                }
                Err(error) => {
                    cx.windows.remove(&id);
                    Err(error)
                }
            }
        })
    }

    /// Every open window, in the order opened.
    pub fn windows(&self) -> Vec<AnyWindowHandle> {
        self.window_order.iter().filter_map(|id| self.windows.get(id)?.as_ref().map(|w| w.handle)).collect()
    }

    pub(crate) fn update_window_id<T>(
        &mut self,
        handle: AnyWindowHandle,
        f: impl FnOnce(AnyView, &mut Window, &mut App) -> T,
    ) -> anyhow::Result<T> {
        self.update(|cx| {
            let id = handle.id;
            let slot = cx.windows.get_mut(&id).context("window not found")?;
            let mut window = slot.take().ok_or_else(|| anyhow!("window {id:?} is already being updated"))?;
            let Some(root_view) = window.root.clone() else {
                cx.windows.insert(id, Some(window));
                return Err(anyhow!("window {id:?} has no root view yet"));
            };
            let result = f(root_view, &mut window, cx);
            if window.removed {
                cx.finish_close_window(id, Some(window));
            } else if let Some(slot) = cx.windows.get_mut(&id) {
                *slot = Some(window);
            }
            Ok(result)
        })
    }

    #[allow(dead_code)]
    pub(crate) fn close_window(&mut self, handle: AnyWindowHandle) {
        self.update(|cx| {
            if matches!(cx.windows.get(&handle.id), Some(Some(_))) {
                cx.finish_close_window(handle.id, None);
            }
        })
    }

    fn finish_close_window(&mut self, id: WindowId, leased: Option<Box<Window>>) {
        let removed = self.windows.remove(&id);
        self.window_order.retain(|w| *w != id);
        drop(leased);
        drop(removed);
        self.window_closed_observers.clone().retain(&(), |cb| {
            cb(self);
            true
        });
    }

    // --- Platform forwarding & quit ---

    forward_platform! {
        "Writes to the system clipboard." pub fn write_to_clipboard(&self, item: ClipboardItem) -> ();
        "Reads the system clipboard." pub fn read_from_clipboard(&self) -> Option<ClipboardItem>;
        "Every display." pub fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>>;
        "The system's light / dark appearance (headless: dark)." pub fn window_appearance(&self) -> crate::WindowAppearance;
        "The primary display." pub fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>>;
        "Opens the system's file / folder picker." pub fn prompt_for_paths(&self, options: PathPromptOptions) -> crate::oneshot::Receiver<anyhow::Result<Option<Vec<PathBuf>>>>;
        "Opens the system's save-file dialog." pub fn prompt_for_new_path(&self, directory: &Path, suggested_name: Option<&str>) -> crate::oneshot::Receiver<anyhow::Result<Option<PathBuf>>>;
        "Opens a URL in the default browser." pub fn open_url(&self, url: &str) -> ();
        "Shows a file in the system's file manager." pub fn reveal_path(&self, path: &Path) -> ();
        "Brings the app to the front." pub fn activate(&self, ignoring_other_apps: bool) -> ();
    }

    /// Quits: runs the quit observers (waiting briefly for their futures), then stops the platform loop.
    pub fn quit(&mut self) {
        if self.quitting {
            return;
        }
        self.quitting = true;
        self.update(|cx| cx.defer(App::shutdown));
    }

    fn shutdown(&mut self) {
        let mut futures: Vec<_> =
            self.quit_observers.remove(&()).into_iter().map(|mut on_quit| on_quit(self)).collect();
        let windows: Vec<_> = self.windows.drain().collect();
        self.window_order.clear();
        drop(windows);

        let all = std::future::poll_fn(move |cx| {
            futures.retain_mut(|f| f.as_mut().poll(cx).is_pending());
            if futures.is_empty() { Poll::Ready(()) } else { Poll::Pending }
        });
        if self.background_executor.block_with_timeout(SHUTDOWN_TIMEOUT, all).is_none() {
            eprintln!("folo-ui: timed out waiting for on_app_quit");
        }
        self.platform.quit();
    }
}

impl crate::Bounds<crate::Pixels> {
    /// Bounds of `size` centred on display `display_id` (or the primary display), as GPUI's.
    pub fn centered(
        display_id: Option<crate::DisplayId>,
        size: crate::Size<crate::Pixels>,
        cx: &App,
    ) -> Self {
        let display = display_id
            .and_then(|id| cx.displays().into_iter().find(|d| d.id() == id))
            .or_else(|| cx.primary_display());
        display.map_or(crate::Bounds { origin: crate::Point::default(), size }, |d| {
            crate::Bounds::centered_at(d.bounds().center(), size)
        })
    }
}

/// What every context (`App`, `Context<T>`, `AsyncApp`) can do with entities.
pub trait AppContext {
    /// The return wrapper of this context.
    type Result<T>;

    /// Builds a new entity.
    #[allow(clippy::wrong_self_convention)]
    fn new<T: 'static>(&mut self, build_entity: impl FnOnce(&mut Context<T>) -> T)
    -> Self::Result<Entity<T>>;

    /// Updates an entity.
    fn update_entity<T: 'static, R>(
        &mut self,
        handle: &Entity<T>,
        update: impl FnOnce(&mut T, &mut Context<T>) -> R,
    ) -> Self::Result<R>;

    /// Reads an entity.
    fn read_entity<T: 'static, R>(
        &self,
        handle: &Entity<T>,
        read: impl FnOnce(&T, &App) -> R,
    ) -> Self::Result<R>;

    /// Updates a window: the closure gets its root view, the window and the app.
    fn update_window<T, F: FnOnce(AnyView, &mut Window, &mut App) -> T>(
        &mut self,
        window: AnyWindowHandle,
        f: F,
    ) -> anyhow::Result<T>;

    /// Spawns a `Send` future on the background executor.
    fn background_spawn<R: Send + 'static>(
        &self,
        future: impl Future<Output = R> + Send + 'static,
    ) -> crate::Task<R>;

    /// Reads a global.
    fn read_global<G: Global, R>(&self, callback: impl FnOnce(&G, &App) -> R) -> Self::Result<R>;
}

impl AppContext for App {
    type Result<T> = T;

    fn new<T: 'static>(&mut self, build_entity: impl FnOnce(&mut Context<T>) -> T) -> Entity<T> {
        self.update(|cx| {
            let handle = cx.entities.reserve::<T>();
            let state = build_entity(&mut Context::new_context(cx, handle.downgrade()));
            cx.entities.insert(&handle, state);
            handle
        })
    }

    fn update_entity<T: 'static, R>(
        &mut self,
        handle: &Entity<T>,
        update: impl FnOnce(&mut T, &mut Context<T>) -> R,
    ) -> R {
        self.update(|cx| {
            let mut lease = cx.entities.lease(handle);
            let result = update(lease.state_mut(), &mut Context::new_context(cx, handle.downgrade()));
            cx.entities.end_lease(lease);
            result
        })
    }

    fn read_entity<T: 'static, R>(&self, handle: &Entity<T>, read: impl FnOnce(&T, &App) -> R) -> R {
        read(self.entities.read(handle), self)
    }

    fn update_window<T, F: FnOnce(AnyView, &mut Window, &mut App) -> T>(
        &mut self,
        window: AnyWindowHandle,
        f: F,
    ) -> anyhow::Result<T> {
        self.update_window_id(window, f)
    }

    fn background_spawn<R: Send + 'static>(
        &self,
        future: impl Future<Output = R> + Send + 'static,
    ) -> crate::Task<R> {
        self.background_executor.spawn(future)
    }

    fn read_global<G: Global, R>(&self, callback: impl FnOnce(&G, &App) -> R) -> R {
        callback(self.global::<G>(), self)
    }
}

/// Startup trace: with `FOLO_UI_TRACE` set (any value but `0`), prints `first-render <ms>`,
/// `first-frame <ms>`, and app trace points to stderr in milliseconds since process start.
pub(crate) mod trace {
    use std::{
        sync::{
            Mutex, OnceLock,
            atomic::{AtomicBool, Ordering},
        },
        time::Instant,
    };

    static PENDING: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("FOLO_UI_TRACE").is_ok_and(|v| !v.is_empty() && v != "0"))
    }

    pub(crate) fn first_render() {
        static DONE: AtomicBool = AtomicBool::new(false);
        once(&DONE, "first-render");
    }

    /// Prints `first-frame` once, and flushes any labels left by [`trace_at_next_frame`].
    pub fn frame_presented() {
        static DONE: AtomicBool = AtomicBool::new(false);
        once(&DONE, "first-frame");
        if enabled() {
            let labels = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
            for label in labels {
                eprintln!("{label} {:.1}", since_process_start_ms());
            }
        }
    }

    /// With `FOLO_UI_TRACE` set, prints `<label> <ms since process start>` to stderr now.
    pub fn trace_point(label: &str) {
        if enabled() {
            eprintln!("{label} {:.1}", since_process_start_ms());
        }
    }

    /// With `FOLO_UI_TRACE` set, prints `<label> <ms>` when the next frame is presented.
    pub fn trace_at_next_frame(label: &'static str) {
        if enabled() {
            PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(label);
        }
    }

    fn once(done: &AtomicBool, label: &str) {
        if enabled() && !done.swap(true, Ordering::Relaxed) {
            eprintln!("{label} {:.1}", since_process_start_ms());
        }
    }

    pub(crate) fn mark_start() -> Instant {
        static START: OnceLock<Instant> = OnceLock::new();
        *START.get_or_init(Instant::now)
    }

    fn since_process_start_ms() -> f64 {
        #[cfg(windows)]
        if let Some(ms) = windows_process_age_ms() {
            return ms;
        }
        mark_start().elapsed().as_secs_f64() * 1000.0
    }

    #[cfg(windows)]
    fn windows_process_age_ms() -> Option<f64> {
        use ::windows::Win32::{
            Foundation::FILETIME,
            System::{
                SystemInformation::GetSystemTimeAsFileTime,
                Threading::{GetCurrentProcess, GetProcessTimes},
            },
        };
        let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
        let (mut created, mut exited, mut kernel, mut user) = Default::default();
        // SAFETY: current process pseudo-handle is always valid; out-pointers are live locals.
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) }
            .ok()?;
        // SAFETY: no preconditions.
        Some(ticks(unsafe { GetSystemTimeAsFileTime() }).saturating_sub(ticks(created)) as f64 / 10_000.0)
    }
}
