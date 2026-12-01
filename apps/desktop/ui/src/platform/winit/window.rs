//! A winit window as a `PlatformWindow`: its state, callbacks, attributes, and softbuffer present.

use super::WinitDisplay;
use super::events::ImeBatchState;
use super::input::{Chrome, FileDropTracker, cursor_icon};
use crate::platform::framebuffer::{clip_damage_rect, copy_damage_rect};
use crate::platform::services::{
    ClickTracker, WindowCallbacks, impl_callback_setters, trace_first_present, with_slot,
};
use crate::{
    Bounds, Capslock, CursorStyle, DevicePixels, DispatchEventResult, Framebuffer, Modifiers, MouseButton,
    Pixels, PlatformDisplay, PlatformInput, PlatformInputHandler, PlatformWindow, Point, RequestFrameOptions,
    Size, WindowAppearance, WindowBounds, WindowKind, WindowParams, point, px, size,
};
use std::cell::{Cell, RefCell};
use std::num::NonZeroU32;
use std::rc::{Rc, Weak};
use std::time::{Duration, Instant};
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition};
use winit::window::{Fullscreen, Theme, Window, WindowAttributes, WindowButtons, WindowLevel};

#[derive(Default)]
pub(crate) struct WindowState {
    pub scale_factor: f32,
    pub mouse_position: Point<Pixels>,
    pub modifiers: Modifiers,
    pub capslock: Capslock,
    pub pressed_buttons: Vec<MouseButton>,
    pub cancelled_buttons: Vec<MouseButton>,
    pub clicks: ClickTracker,
    pub chrome: Chrome,
    pub file_drops: FileDropTracker,
    pub hovered: bool,
    pub active: bool,
    pub restore_bounds: Bounds<Pixels>,
    pub origin: Point<Pixels>,
    pub frame_requested: bool,
    pub redraw_pending: bool,
    pub last_frame: Option<Instant>,
    pub frame_interval: Duration,
    pub full_present: bool,
    pub surface_size: (u32, u32),
    pub ime: ImeBatchState,
    pub ime_allowed: bool,
    pub cursor: Option<CursorStyle>,
    pub closed: bool,
}

pub(crate) struct WindowInner {
    pub window: Rc<Window>,
    pub state: RefCell<WindowState>,
    pub callbacks: RefCell<WindowCallbacks>,
    pub input_handler: RefCell<Option<Box<dyn PlatformInputHandler>>>,
    surface: RefCell<Option<Surface>>,
    pub offscreen: bool,
    pub on_closed: Cell<Option<Box<dyn FnOnce()>>>,
}

struct Surface {
    _context: softbuffer::Context<Rc<Window>>,
    surface: softbuffer::Surface<Rc<Window>, Rc<Window>>,
}

pub(crate) fn window_attributes(
    params: &WindowParams,
    offscreen_origin: Option<PhysicalPosition<i32>>,
) -> WindowAttributes {
    let titlebar = params.titlebar.as_ref();
    let title = titlebar.and_then(|t| t.title.as_deref()).unwrap_or("");
    let bounds = params.bounds;
    let mut buttons = WindowButtons::CLOSE | WindowButtons::MAXIMIZE;
    if params.is_minimizable {
        buttons |= WindowButtons::MINIMIZE;
    }
    let mut attrs = Window::default_attributes()
        .with_title(title)
        .with_inner_size(LogicalSize::new(f32::from(bounds.size.width), f32::from(bounds.size.height)))
        .with_resizable(params.is_resizable)
        .with_enabled_buttons(buttons)
        .with_visible(params.show)
        .with_active(params.focus && offscreen_origin.is_none());
    attrs = match offscreen_origin {
        Some(origin) => attrs.with_position(origin),
        None => {
            attrs.with_position(LogicalPosition::new(f32::from(bounds.origin.x), f32::from(bounds.origin.y)))
        }
    };
    if let Some(min) = params.window_min_size {
        attrs = attrs.with_min_inner_size(LogicalSize::new(f32::from(min.width), f32::from(min.height)));
    }
    if matches!(params.kind, WindowKind::PopUp | WindowKind::Floating) {
        attrs = attrs.with_window_level(WindowLevel::AlwaysOnTop);
    }
    #[cfg(target_os = "macos")]
    if titlebar.is_some_and(|t| t.appears_transparent) {
        use winit::platform::macos::WindowAttributesExtMacOS;
        attrs =
            attrs.with_titlebar_transparent(true).with_title_hidden(true).with_fullsize_content_view(true);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if let Some(app_id) = &params.app_id {
        use winit::platform::{wayland::WindowAttributesExtWayland, x11::WindowAttributesExtX11};
        attrs = WindowAttributesExtX11::with_name(attrs, app_id, app_id);
        attrs = WindowAttributesExtWayland::with_name(attrs, app_id, app_id);
    }
    #[cfg(windows)]
    if offscreen_origin.is_some() {
        use winit::platform::windows::WindowAttributesExtWindows;
        attrs = attrs.with_skip_taskbar(true);
    }
    attrs
}

pub(crate) fn offscreen_origin(
    monitors: impl Iterator<Item = winit::monitor::MonitorHandle>,
) -> PhysicalPosition<i32> {
    let (mut x, mut y) = (0i32, 0i32);
    for monitor in monitors {
        let (p, s) = (monitor.position(), monitor.size());
        x = x.max(p.x.saturating_add(s.width as i32));
        y = y.max(p.y.saturating_add(s.height as i32));
    }
    PhysicalPosition::new(x.saturating_add(200), y.saturating_add(200))
}

impl WindowInner {
    pub fn new(window: Window, params: &WindowParams, offscreen: bool) -> Rc<Self> {
        let window = Rc::new(window);
        let scale_factor = window.scale_factor() as f32;
        let inner = Rc::new(Self {
            state: RefCell::new(WindowState {
                scale_factor,
                active: params.focus && !offscreen,
                restore_bounds: params.bounds,
                origin: params.bounds.origin,
                frame_interval: Duration::from_micros(16_667),
                full_present: true,
                ..Default::default()
            }),
            window,
            callbacks: RefCell::default(),
            input_handler: RefCell::default(),
            surface: RefCell::default(),
            offscreen,
            on_closed: Cell::default(),
        });
        inner.update_frame_interval();
        inner.state.borrow_mut().origin = inner.outer_bounds().origin;
        inner
    }

    pub fn call_cb<C: ?Sized, R>(
        &self,
        slot: fn(&mut WindowCallbacks) -> &mut Option<Box<C>>,
        f: impl FnOnce(&mut Box<C>) -> R,
    ) -> Option<R> {
        with_slot(&self.callbacks, slot, f)
    }

    pub fn update_frame_interval(&self) {
        let mhz = self
            .window
            .current_monitor()
            .and_then(|m| m.refresh_rate_millihertz())
            .filter(|&mhz| mhz >= 1000)
            .unwrap_or(60_000);
        self.state.borrow_mut().frame_interval = Duration::from_secs_f64(1000.0 / mhz as f64);
    }

    pub fn scale_factor(&self) -> f32 {
        self.state.borrow().scale_factor
    }

    pub fn outer_bounds(&self) -> Bounds<Pixels> {
        let scale = self.window.scale_factor() as f32;
        let origin = self.window.outer_position().map_or_else(
            |_| self.state.borrow().origin,
            |p| point(px(p.x as f32 / scale), px(p.y as f32 / scale)),
        );
        let outer = self.window.outer_size();
        Bounds::new(origin, size(px(outer.width as f32 / scale), px(outer.height as f32 / scale)))
    }

    pub fn content_size(&self) -> Size<Pixels> {
        let (scale, inner) = (self.window.scale_factor() as f32, self.window.inner_size());
        size(px(inner.width as f32 / scale), px(inner.height as f32 / scale))
    }

    pub fn track_restore_bounds(&self) {
        let bounds = self.outer_bounds();
        let mut state = self.state.borrow_mut();
        state.origin = bounds.origin;
        if !self.window.is_maximized()
            && self.window.fullscreen().is_none()
            && !self.window.is_minimized().unwrap_or(false)
        {
            state.restore_bounds = bounds;
        }
    }

    pub fn dispatch(&self, input: PlatformInput) -> DispatchEventResult {
        self.call_cb(|c| &mut c.input, |cb| cb(input))
            .unwrap_or(DispatchEventResult { propagate: true, default_prevented: false })
    }

    pub fn with_input_handler<R>(&self, f: impl FnOnce(&mut dyn PlatformInputHandler) -> R) -> Option<R> {
        with_slot(&self.input_handler, |s| s, |h| f(h.as_mut()))
    }

    pub fn draw(&self, options: RequestFrameOptions) {
        let size = self.window.inner_size();
        if self.state.borrow().closed || size.width == 0 || size.height == 0 {
            return;
        }
        self.state.borrow_mut().last_frame = Some(Instant::now());
        self.call_cb(|c| &mut c.request_frame, |cb| cb(options));
    }

    pub fn schedule_frame(&self, now: Instant) -> Option<Instant> {
        let mut state = self.state.borrow_mut();
        if !state.frame_requested || state.redraw_pending || state.closed {
            return None;
        }
        let due = state.last_frame.map_or(now, |last| last + state.frame_interval);
        if due <= now {
            state.redraw_pending = true;
            drop(state);
            self.window.request_redraw();
            None
        } else {
            Some(due)
        }
    }

    pub fn apply_cursor(&self, style: CursorStyle) {
        let mut state = self.state.borrow_mut();
        if state.cursor == Some(style) {
            return;
        }
        state.cursor = Some(style);
        drop(state);
        match cursor_icon(style) {
            Some(icon) => {
                self.window.set_cursor_visible(true);
                self.window.set_cursor(icon);
            }
            None => self.window.set_cursor_visible(false),
        }
    }

    pub fn close(&self) {
        if std::mem::replace(&mut self.state.borrow_mut().closed, true) {
            return;
        }
        self.window.set_visible(false);
        let close = self.callbacks.borrow_mut().close.take();
        if let Some(cb) = close {
            cb();
        }
        if let Some(cb) = self.on_closed.take() {
            cb();
        }
    }

    pub fn set_ime_area(&self, bounds: Bounds<Pixels>) {
        self.window.set_ime_cursor_area(
            LogicalPosition::new(f32::from(bounds.origin.x), f32::from(bounds.origin.y)),
            LogicalSize::new(f32::from(bounds.size.width), f32::from(bounds.size.height)),
        );
    }

    fn present(&self, frame: &Framebuffer, damage: &[Bounds<DevicePixels>]) {
        let (Some(w), Some(h)) = (NonZeroU32::new(frame.width), NonZeroU32::new(frame.height)) else {
            return;
        };
        let mut surface = self.surface.borrow_mut();
        if surface.is_none() {
            let Ok(ctx) = softbuffer::Context::new(self.window.clone()) else { return };
            let Ok(created) = softbuffer::Surface::new(&ctx, self.window.clone()) else { return };
            *surface = Some(Surface { _context: ctx, surface: created });
            self.state.borrow_mut().full_present = true;
        }
        let surface = &mut surface.as_mut().expect("created above").surface;
        let mut state = self.state.borrow_mut();
        if state.surface_size != (frame.width, frame.height) {
            if surface.resize(w, h).is_err() {
                return;
            }
            (state.surface_size, state.full_present) = ((frame.width, frame.height), true);
        }
        let Ok(mut buffer) = surface.buffer_mut() else { return };
        let full = std::mem::take(&mut state.full_present) || buffer.age() != 1;
        drop(state);
        self.window.pre_present_notify();
        let result = if full {
            buffer.copy_from_slice(&frame.pixels);
            buffer.present()
        } else {
            let rects: Vec<_> = damage
                .iter()
                .filter_map(|rect| {
                    let r @ (x, y, rw, rh) = clip_damage_rect(rect, frame.width, frame.height)?;
                    copy_damage_rect(&frame.pixels, &mut buffer, frame.width, r);
                    Some(softbuffer::Rect { x, y, width: NonZeroU32::new(rw)?, height: NonZeroU32::new(rh)? })
                })
                .collect();
            if rects.is_empty() {
                return;
            }
            buffer.present_with_damage(&rects)
        };
        if result.is_ok() {
            trace_first_present();
        } else {
            self.state.borrow_mut().full_present = true;
        }
    }
}

/// The `PlatformWindow` the core owns. Dropping it closes the OS window.
pub struct WinitWindow {
    pub(crate) inner: Rc<WindowInner>,
}

impl WinitWindow {
    pub(crate) fn downgrade(&self) -> Weak<WindowInner> {
        Rc::downgrade(&self.inner)
    }
}

impl Drop for WinitWindow {
    fn drop(&mut self) {
        self.inner.state.borrow_mut().closed = true;
        if let Some(cb) = self.inner.on_closed.take() {
            cb();
        }
    }
}

impl PlatformWindow for WinitWindow {
    fn bounds(&self) -> Bounds<Pixels> {
        self.inner.outer_bounds()
    }
    fn is_maximized(&self) -> bool {
        self.inner.window.is_maximized()
    }
    fn window_bounds(&self) -> WindowBounds {
        let restore = self.inner.state.borrow().restore_bounds;
        if self.inner.window.fullscreen().is_some() {
            WindowBounds::Fullscreen(restore)
        } else if self.inner.window.is_maximized() {
            WindowBounds::Maximized(restore)
        } else {
            WindowBounds::Windowed(self.inner.outer_bounds())
        }
    }
    fn content_size(&self) -> Size<Pixels> {
        self.inner.content_size()
    }
    fn resize(&mut self, size: Size<Pixels>) {
        let _ = self
            .inner
            .window
            .request_inner_size(LogicalSize::new(f32::from(size.width), f32::from(size.height)));
    }
    fn scale_factor(&self) -> f32 {
        self.inner.scale_factor()
    }
    fn appearance(&self) -> WindowAppearance {
        appearance(self.inner.window.theme())
    }
    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        let current = self.inner.window.current_monitor()?;
        let index = self.inner.window.available_monitors().position(|m| m == current).unwrap_or(0);
        Some(Rc::new(WinitDisplay::new(index, current)))
    }
    fn mouse_position(&self) -> Point<Pixels> {
        self.inner.state.borrow().mouse_position
    }
    fn modifiers(&self) -> Modifiers {
        self.inner.state.borrow().modifiers
    }
    fn capslock(&self) -> Capslock {
        self.inner.state.borrow().capslock
    }
    fn set_input_handler(&mut self, h: Box<dyn PlatformInputHandler>) {
        let prev = { self.inner.input_handler.borrow_mut().replace(h) };
        drop(prev);
        if !std::mem::replace(&mut self.inner.state.borrow_mut().ime_allowed, true) {
            self.inner.window.set_ime_allowed(true);
        }
    }
    fn take_input_handler(&mut self) -> Option<Box<dyn PlatformInputHandler>> {
        self.inner.input_handler.borrow_mut().take()
    }
    fn activate(&self) {
        if !self.inner.offscreen {
            self.inner.window.focus_window();
        }
    }
    fn is_active(&self) -> bool {
        self.inner.state.borrow().active
    }
    fn is_hovered(&self) -> bool {
        self.inner.state.borrow().hovered
    }
    fn set_title(&mut self, title: &str) {
        self.inner.window.set_title(title);
    }
    fn minimize(&self) {
        self.inner.window.set_minimized(true);
    }
    fn zoom(&self) {
        self.inner.window.set_maximized(!self.inner.window.is_maximized());
    }
    fn toggle_fullscreen(&self) {
        if self.inner.window.fullscreen().is_some() {
            self.inner.window.set_fullscreen(None);
        } else {
            self.inner.track_restore_bounds();
            self.inner.window.set_fullscreen(Some(Fullscreen::Borderless(None)));
        }
    }
    fn is_fullscreen(&self) -> bool {
        self.inner.window.fullscreen().is_some()
    }
    fn request_frame(&self) {
        self.inner.state.borrow_mut().frame_requested = true;
    }
    impl_callback_setters!(self => self.inner.callbacks.borrow_mut());
    fn present(&mut self, frame: &Framebuffer, damage: &[Bounds<DevicePixels>]) {
        self.inner.present(frame, damage);
    }
    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        self.inner.set_ime_area(bounds);
    }
}

pub(crate) fn appearance(theme: Option<Theme>) -> WindowAppearance {
    match theme {
        Some(Theme::Dark) => WindowAppearance::Dark,
        _ => WindowAppearance::Light,
    }
}
