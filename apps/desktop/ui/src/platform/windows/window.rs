// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/window.rs
//! `WindowsWindow`: window class, `WindowInner`/`WindowState`, creation from `WindowParams`,
//! placement/fullscreen, `Drop`, and the `PlatformWindow` implementation.

use super::util::*;
use super::{FrameSlot, Shared, platform, shell};
use crate::platform::services::{
    ClickTracker, WindowCallbacks, impl_callback_setters, trace_first_present, with_slot,
};
use crate::*;
use ::windows::Win32::Foundation::*;
use ::windows::Win32::Graphics::Gdi::*;
use ::windows::Win32::System::LibraryLoader::GetModuleHandleW;
use ::windows::Win32::UI::Input::KeyboardAndMouse::*;
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::{HSTRING, PCWSTR, w};
use anyhow::{Context as _, Result};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};

pub(crate) const OFFSCREEN_ORIGIN: i32 = -30000;

#[derive(Default)]
pub(crate) struct WindowTransient {
    pub(crate) border_offset: WindowBorderOffset,
    pub(crate) frame_appearance: Option<WindowAppearance>,
    pub(crate) callbacks: WindowCallbacks,
    pub(crate) input_handler: Option<Box<dyn PlatformInputHandler>>,
    pub(crate) pending_surrogate: Option<u16>,
    pub(crate) last_reported_modifiers: Option<Modifiers>,
    pub(crate) last_reported_capslock: Option<Capslock>,
    pub(crate) system_key_handled: bool,
    pub(crate) hovered: bool,
    pub(crate) nc_button_pressed: Option<u32>,
    pub(crate) cancelled_nc_left: bool,
    pub(crate) pressed_buttons: Vec<MouseButton>,
    pub(crate) fullscreen: Option<(WINDOW_STYLE, RECT)>,
    pub(crate) initial_placement: Option<(WINDOWPLACEMENT, WindowOpenState)>,
    pub(crate) minimized: bool,
    pub(crate) size_events: u64,
    pub(crate) ime_position: Option<Bounds<Pixels>>,
    pub(crate) offscreen_restore: Option<RECT>,
    pub(crate) offscreen_maximized: bool,
}

pub(crate) struct WindowState {
    pub(crate) origin: Point<Pixels>,
    pub(crate) logical_size: Size<Pixels>,
    pub(crate) min_size: Option<Size<Pixels>>,
    pub(crate) fullscreen_restore_bounds: Bounds<Pixels>,
    pub(crate) appearance: WindowAppearance,
    pub(crate) scale_factor: f32,
    pub(crate) click_state: ClickState,
    pub(crate) display: WindowsDisplay,
    pub(crate) full_present: bool,
    pub(crate) wheel: WheelSettings,
    pub(crate) auto_hide_taskbar: Option<TaskbarEdge>,
    pub(crate) t: WindowTransient,
}

impl std::ops::Deref for WindowState {
    type Target = WindowTransient;
    fn deref(&self) -> &Self::Target {
        &self.t
    }
}
impl std::ops::DerefMut for WindowState {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.t
    }
}
impl WindowState {
    pub(crate) fn is_fullscreen(&self) -> bool {
        self.fullscreen.is_some()
    }
}

pub(crate) struct WindowInner {
    pub(crate) accessibility: super::Accessibility,
    pub(crate) hwnd: HWND,
    pub(crate) hdc: HDC,
    pub(crate) state: RefCell<WindowState>,
    pub(crate) paint_dc: Cell<Option<HDC>>,
    pub(crate) shared: Rc<Shared>,
    pub(crate) frame: Arc<FrameSlot>,
    pub(crate) hide_title_bar: bool,
    pub(crate) is_movable: bool,
    pub(crate) version: WindowsVersion,
    pub(crate) offscreen: bool,
    pub(crate) owner: Cell<Option<HWND>>,
    pub(crate) destroyed: Cell<bool>,
}

fn get_placement(hwnd: HWND) -> WINDOWPLACEMENT {
    let mut p =
        WINDOWPLACEMENT { length: std::mem::size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
    // SAFETY: sized WINDOWPLACEMENT.
    let _ = unsafe { GetWindowPlacement(hwnd, &mut p) };
    p
}

impl WindowInner {
    pub(crate) fn with_callback<C: ?Sized, R>(
        &self,
        slot: fn(&mut WindowCallbacks) -> &mut Option<Box<C>>,
        f: impl FnOnce(&mut Box<C>) -> R,
    ) -> Option<R> {
        with_slot(&self.state, |s| slot(&mut s.t.callbacks), f)
    }

    pub(crate) fn dispatch_input(&self, input: PlatformInput) -> Option<DispatchEventResult> {
        self.with_callback(|c| &mut c.input, |f| f(input))
    }

    pub(crate) fn with_input_handler<R>(
        &self,
        f: impl FnOnce(&mut dyn PlatformInputHandler) -> R,
    ) -> Option<R> {
        with_slot(&self.state, |s| &mut s.t.input_handler, |h| f(h.as_mut()))
    }

    pub(crate) fn draw(&self, expose: bool, force_render: bool) -> bool {
        if self.state.borrow().minimized {
            return false;
        }
        if expose {
            self.state.borrow_mut().full_present = true;
        }
        self.with_callback(
            |c| &mut c.request_frame,
            |f| f(RequestFrameOptions { require_presentation: expose, force_render }),
        )
        .is_some()
    }

    pub(crate) fn is_maximized(&self) -> bool {
        let s = self.state.borrow();
        if self.offscreen {
            return !s.is_fullscreen() && s.offscreen_maximized;
        }
        // SAFETY: plain query on our window.
        !s.is_fullscreen() && unsafe { IsZoomed(self.hwnd) }.as_bool()
    }

    pub(crate) fn calculate_window_bounds(&self) -> (Bounds<Pixels>, bool) {
        let placement = get_placement(self.hwnd);
        let s = self.state.borrow();
        if self.offscreen && s.offscreen_maximized {
            let normal = s.offscreen_restore.unwrap_or(placement.rcNormalPosition);
            return (calculate_client_rect(normal, s.border_offset, s.scale_factor), true);
        }
        (
            calculate_client_rect(placement.rcNormalPosition, s.border_offset, s.scale_factor),
            placement.showCmd == SW_SHOWMAXIMIZED.0 as u32,
        )
    }

    pub(crate) fn toggle_fullscreen_now(&self) {
        let saved = self.state.borrow_mut().fullscreen.take();
        let (style, x, y, cx, cy) = if let Some((style, r)) = saved {
            (style, r.left, r.top, r.right - r.left, r.bottom - r.top)
        } else {
            let (restore, _) = self.calculate_window_bounds();
            let style = WINDOW_STYLE(get_window_long(self.hwnd, GWL_STYLE) as u32);
            let mut s = self.state.borrow_mut();
            s.fullscreen_restore_bounds = restore;
            s.fullscreen = Some((style, window_rect(self.hwnd)));
            let style = style & !(WS_THICKFRAME | WS_SYSMENU | WS_MAXIMIZEBOX | WS_MINIMIZEBOX | WS_CAPTION);
            let b = s.display.physical_bounds();
            let (x, y) = if self.offscreen {
                (OFFSCREEN_ORIGIN, OFFSCREEN_ORIGIN)
            } else {
                (b.origin.x.0, b.origin.y.0)
            };
            (style, x, y, b.size.width.0, b.size.height.0)
        };
        set_window_long(self.hwnd, GWL_STYLE, style.0 as isize);
        set_pos_noactivate(self.hwnd, x, y, cx, cy, SWP_FRAMECHANGED);
    }

    fn show_placement(&self, placement: &WINDOWPLACEMENT) -> Result<()> {
        if self.offscreen {
            let r = placement.rcNormalPosition;
            // SAFETY: positioning and showing our own window off screen without activating it.
            unsafe {
                SetWindowPos(
                    self.hwnd,
                    None,
                    OFFSCREEN_ORIGIN,
                    OFFSCREEN_ORIGIN,
                    r.right - r.left,
                    r.bottom - r.top,
                    SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW,
                )?;
            }
        } else {
            // SAFETY: placement read from this window.
            unsafe { SetWindowPlacement(self.hwnd, placement)? };
        }
        // SAFETY: posting expose to our own window.
        let _ = unsafe { PostMessageW(Some(self.hwnd), super::WM_FOLO_EXPOSE, WPARAM(0), LPARAM(0)) };
        Ok(())
    }

    pub(crate) fn apply_initial_placement(&self) {
        let Some((placement, state)) = self.state.borrow_mut().initial_placement.take() else { return };
        let _ = self.show_placement(&placement);
        match state {
            WindowOpenState::Maximized if self.offscreen => self.offscreen_maximize(),
            // SAFETY: showing our own window.
            WindowOpenState::Maximized => {
                let _ = unsafe { ShowWindowAsync(self.hwnd, SW_MAXIMIZE) };
            }
            WindowOpenState::Fullscreen => self.toggle_fullscreen_now(),
            WindowOpenState::Windowed => {}
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct WindowBorderOffset {
    pub(crate) width_offset: i32,
    pub(crate) height_offset: i32,
}

impl WindowBorderOffset {
    pub(crate) fn update(&mut self, hwnd: HWND) {
        let (w, c) = (window_rect(hwnd), client_rect(hwnd));
        self.width_offset = (w.right - w.left) - (c.right - c.left);
        self.height_offset = (w.bottom - w.top) - (c.bottom - c.top);
    }
}

pub(crate) enum WindowOpenState {
    Maximized,
    Fullscreen,
    Windowed,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TaskbarEdge {
    Left,
    Top,
    Right,
    Bottom,
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct WheelSettings {
    pub(crate) scroll_lines: u32,
    pub(crate) scroll_chars: u32,
}
impl WheelSettings {
    pub(crate) fn read() -> Self {
        let read = |action| {
            let mut value = 3u32;
            // SAFETY: parameter is a u32.
            let _ = unsafe {
                SystemParametersInfoW(
                    action,
                    0,
                    Some(&mut value as *mut u32 as *mut _),
                    SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0),
                )
            };
            value
        };
        Self { scroll_lines: read(SPI_GETWHEELSCROLLLINES), scroll_chars: read(SPI_GETWHEELSCROLLCHARS) }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ClickState {
    tracker: ClickTracker,
    tol_w: i32,
    tol_h: i32,
    interval: Duration,
}

impl ClickState {
    pub(crate) fn new() -> Self {
        // SAFETY: plain system metric queries.
        let (tol_w, tol_h, ms) = unsafe {
            (GetSystemMetrics(SM_CXDOUBLECLK), GetSystemMetrics(SM_CYDOUBLECLK), GetDoubleClickTime())
        };
        Self { tracker: ClickTracker::default(), tol_w, tol_h, interval: Duration::from_millis(ms as u64) }
    }
    pub(crate) fn count(&self) -> usize {
        self.tracker.count
    }
    pub(crate) fn update(&mut self, btn: MouseButton, pos: Point<DevicePixels>) -> usize {
        self.update_at(btn, pos, Instant::now())
    }
    fn update_at(&mut self, btn: MouseButton, pos: Point<DevicePixels>, now: Instant) -> usize {
        self.tracker.press(
            btn,
            pos.x.0 as f32,
            pos.y.0 as f32,
            now,
            self.interval,
            self.tol_w as f32,
            self.tol_h as f32,
        )
    }
    pub(crate) fn system_update(&mut self, wparam: usize) {
        // SAFETY: plain system metric queries.
        unsafe {
            match wparam {
                29 => self.tol_w = GetSystemMetrics(SM_CXDOUBLECLK),
                30 => self.tol_h = GetSystemMetrics(SM_CYDOUBLECLK),
                32 => self.interval = Duration::from_millis(GetDoubleClickTime() as u64),
                _ => {}
            }
        }
    }
}

struct OwnedHwnd(Option<HWND>);
impl Drop for OwnedHwnd {
    fn drop(&mut self) {
        if let Some(hwnd) = self.0 {
            // SAFETY: hidden owner window not yet transferred to WindowInner.
            let _ = unsafe { DestroyWindow(hwnd) };
        }
    }
}

/// The `PlatformWindow` the core owns. Dropping it destroys the OS window (from the message queue).
pub struct WindowsWindow(pub(crate) Rc<WindowInner>);

impl WindowsWindow {
    /// The window handle (for tests and tools).
    pub fn hwnd(&self) -> HWND {
        self.0.hwnd
    }

    fn post_self(&self, f: impl FnOnce(Rc<WindowInner>) + 'static) {
        let inner = self.0.clone();
        super::post_call(self.0.shared.message_window(), Box::new(move || f(inner)));
    }

    pub(crate) fn new_with_offscreen(
        params: WindowParams,
        shared: Rc<Shared>,
        offscreen: bool,
    ) -> Result<Self> {
        register_window_class(shared.icon);
        let hide_title_bar = params.titlebar.as_ref().is_none_or(|t| t.appears_transparent);
        let title = HSTRING::from(params.titlebar.as_ref().and_then(|t| t.title.as_deref()).unwrap_or(""));
        let (mut ex_style, style) = if params.kind == WindowKind::PopUp {
            (WS_EX_TOOLWINDOW, WINDOW_STYLE(0))
        } else {
            let mut style = WS_SYSMENU;
            if params.is_resizable {
                style |= WS_THICKFRAME | WS_MAXIMIZEBOX;
            }
            if params.is_minimizable {
                style |= WS_MINIMIZEBOX;
            }
            (WS_EX_APPWINDOW, style)
        };
        let mut owner = OwnedHwnd(
            offscreen
                .then(|| {
                    ex_style = (ex_style & !WS_EX_APPWINDOW) | WS_EX_NOACTIVATE;
                    // SAFETY: hidden STATIC owner window destroyed with our window (or by OwnedHwnd on error).
                    unsafe {
                        CreateWindowExW(
                            WS_EX_NOACTIVATE,
                            w!("STATIC"),
                            w!(""),
                            WS_OVERLAPPED,
                            OFFSCREEN_ORIGIN,
                            OFFSCREEN_ORIGIN,
                            0,
                            0,
                            None,
                            None,
                            None,
                            None,
                        )
                    }
                    .ok()
                })
                .flatten(),
        );
        let display = params
            .display_id
            .and_then(WindowsDisplay::new)
            .or_else(WindowsDisplay::primary)
            .context("no display")?;
        let appearance = system_appearance();
        let mut ctx = CreateContext {
            inner: None,
            shared,
            hide_title_bar,
            display,
            is_movable: params.is_movable,
            min_size: params.window_min_size,
            appearance,
            offscreen,
        };
        let ctx_ptr: *mut CreateContext = &raw mut ctx;
        // SAFETY: class is registered; `ctx` outlives CreateWindowExW and is accessed exclusively by WM_NCCREATE.
        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                WINDOW_CLASS_NAME,
                &title,
                style,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                owner.0,
                None,
                Some(module_handle().into()),
                Some(ctx_ptr as *const _),
            )
        }?;
        let this = ctx.inner.take().context("WM_NCCREATE did not initialize WindowInner")?;
        this.owner.set(owner.0.take());
        shell::register_drop_target(&this);
        configure_dwm_dark_mode(hwnd, appearance);
        this.state.borrow_mut().border_offset.update(hwnd);
        let (client, mut origin) = (client_rect(hwnd), POINT::default());
        // SAFETY: valid out pointer for our own window.
        let _ = unsafe { ClientToScreen(hwnd, &mut origin) };
        let placement = {
            let mut s = this.state.borrow_mut();
            let scale = s.scale_factor;
            s.logical_size =
                size(DevicePixels(client.right.max(1)), DevicePixels(client.bottom.max(1))).to_pixels(scale);
            s.origin = logical_point(origin.x as f32, origin.y as f32, scale);
            let mut p = get_placement(hwnd);
            let b = if s.display.contains_center_of(params.bounds) {
                params.bounds
            } else {
                s.display.default_bounds()
            };
            p.rcNormalPosition = calculate_window_rect(b.to_device_pixels(scale), s.border_offset);
            p
        };
        if params.show {
            this.show_placement(&placement)?;
        } else {
            this.state.borrow_mut().initial_placement = Some((placement, WindowOpenState::Windowed));
        }
        Ok(Self(this))
    }
}

impl Drop for WindowsWindow {
    fn drop(&mut self) {
        self.0.accessibility.invalidate();
        self.post_self(|inner| {
            if !inner.destroyed.get() {
                shell::revoke_drop_target(&inner);
                // SAFETY: destroying our own window on its thread.
                let _ = unsafe { DestroyWindow(inner.hwnd) };
            }
        });
    }
}

impl PlatformWindow for WindowsWindow {
    fn accessibility(&self) -> Option<&super::Accessibility> {
        Some(&self.0.accessibility)
    }
    fn bounds(&self) -> Bounds<Pixels> {
        let s = self.0.state.borrow();
        Bounds { origin: s.origin, size: s.logical_size }
    }
    fn is_maximized(&self) -> bool {
        self.0.is_maximized()
    }
    fn window_bounds(&self) -> WindowBounds {
        let (bounds, maximized) = self.0.calculate_window_bounds();
        let s = self.0.state.borrow();
        if s.is_fullscreen() {
            WindowBounds::Fullscreen(s.fullscreen_restore_bounds)
        } else if maximized {
            WindowBounds::Maximized(bounds)
        } else {
            WindowBounds::Windowed(bounds)
        }
    }
    fn content_size(&self) -> Size<Pixels> {
        self.0.state.borrow().logical_size
    }
    fn resize(&mut self, size: Size<Pixels>) {
        let (r, o) = {
            let s = self.0.state.borrow();
            let b = crate::bounds(s.origin, size).to_device_pixels(s.scale_factor);
            (calculate_window_rect(b, s.border_offset), b.origin)
        };
        self.post_self(move |inner| {
            set_pos_noactivate(inner.hwnd, o.x.0, o.y.0, r.right - r.left, r.bottom - r.top, SWP_NOMOVE);
        });
    }
    #[rustfmt::skip]
    fn scale_factor(&self) -> f32 { self.0.state.borrow().scale_factor }
    #[rustfmt::skip]
    fn appearance(&self) -> WindowAppearance { self.0.state.borrow().appearance }
    #[rustfmt::skip]
    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> { Some(Rc::new(self.0.state.borrow().display)) }
    fn mouse_position(&self) -> Point<Pixels> {
        let p = self.0.client_cursor_pos(self.0.hwnd);
        logical_point(p.x as f32, p.y as f32, self.scale_factor())
    }
    #[rustfmt::skip]
    fn modifiers(&self) -> Modifiers { super::keyboard::current_modifiers() }
    #[rustfmt::skip]
    fn capslock(&self) -> Capslock { super::keyboard::current_capslock() }
    #[rustfmt::skip]
    fn set_input_handler(&mut self, h: Box<dyn PlatformInputHandler>) { let prev = self.0.state.borrow_mut().input_handler.replace(h); drop(prev); }
    #[rustfmt::skip]
    fn take_input_handler(&mut self) -> Option<Box<dyn PlatformInputHandler>> { self.0.state.borrow_mut().input_handler.take() }
    fn activate(&self) {
        if self.0.offscreen {
            return self.0.apply_initial_placement();
        }
        self.post_self(|inner| {
            inner.apply_initial_placement();
            let hwnd = inner.hwnd;
            // SAFETY: activating our own window; Alt tap grants foreground permission as GPUI does.
            unsafe {
                if IsIconic(hwnd).as_bool() {
                    let _ = ShowWindowAsync(hwnd, SW_RESTORE);
                }
                let _ = SetActiveWindow(hwnd);
                let _ = SetFocus(Some(hwnd));
                let key = |dw_flags| INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT { wVk: VK_MENU, dwFlags: dw_flags, ..Default::default() },
                    },
                };
                SendInput(
                    &[key(KEYBD_EVENT_FLAGS(0)), key(KEYEVENTF_KEYUP)],
                    std::mem::size_of::<INPUT>() as i32,
                );
                let _ = SetForegroundWindow(hwnd);
            }
        });
    }
    fn is_active(&self) -> bool {
        // SAFETY: plain query.
        self.0.hwnd == unsafe { GetActiveWindow() }
    }
    fn is_hovered(&self) -> bool {
        self.0.state.borrow().hovered
    }
    fn set_title(&mut self, title: &str) {
        // SAFETY: HSTRING outlives SetWindowTextW.
        let _ = unsafe { SetWindowTextW(self.0.hwnd, &HSTRING::from(title)) };
    }
    fn minimize(&self) {
        if self.0.offscreen {
            self.post_self(|inner| inner.offscreen_minimize());
        } else {
            // SAFETY: showing our own window.
            let _ = unsafe { ShowWindowAsync(self.0.hwnd, SW_MINIMIZE) };
        }
    }
    fn zoom(&self) {
        // SAFETY: plain visibility query.
        let visible = unsafe { IsWindowVisible(self.0.hwnd) }.as_bool();
        if visible && self.0.offscreen {
            self.post_self(|inner| inner.offscreen_toggle_zoom());
        } else if visible {
            let cmd = if self.0.is_maximized() { SW_RESTORE } else { SW_MAXIMIZE };
            // SAFETY: showing our own window.
            let _ = unsafe { ShowWindowAsync(self.0.hwnd, cmd) };
        } else if let Some((_, state)) = self.0.state.borrow_mut().initial_placement.as_mut() {
            *state = WindowOpenState::Maximized;
        }
    }
    fn toggle_fullscreen(&self) {
        // SAFETY: plain visibility query.
        if unsafe { IsWindowVisible(self.0.hwnd) }.as_bool() {
            self.post_self(|inner| inner.toggle_fullscreen_now());
        } else if let Some((_, state)) = self.0.state.borrow_mut().initial_placement.as_mut() {
            *state = WindowOpenState::Fullscreen;
        }
    }
    fn is_fullscreen(&self) -> bool {
        self.0.state.borrow().is_fullscreen()
    }
    fn request_frame(&self) {
        self.0.shared.pacer.request(&self.0.frame);
    }
    impl_callback_setters!(self => self.0.state.borrow_mut().callbacks);
    fn set_frame_appearance(&self, appearance: Option<WindowAppearance>) {
        let frame = {
            let mut s = self.0.state.borrow_mut();
            s.frame_appearance = appearance;
            appearance.unwrap_or(s.appearance)
        };
        configure_dwm_dark_mode(self.0.hwnd, frame);
    }
    fn present(&mut self, frame: &Framebuffer, damage: &[Bounds<DevicePixels>]) {
        let full = std::mem::take(&mut self.0.state.borrow_mut().full_present);
        let all = [Bounds::new(
            point(DevicePixels(0), DevicePixels(0)),
            size(DevicePixels(frame.width as i32), DevicePixels(frame.height as i32)),
        )];
        platform::blit(self.0.paint_dc.get().unwrap_or(self.0.hdc), frame, if full { &all } else { damage });
        trace_first_present();
    }
    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        self.0.state.borrow_mut().ime_position = Some(bounds);
        super::keyboard::position_ime(&self.0);
    }
}

struct CreateContext {
    inner: Option<Rc<WindowInner>>,
    shared: Rc<Shared>,
    hide_title_bar: bool,
    display: WindowsDisplay,
    is_movable: bool,
    min_size: Option<Size<Pixels>>,
    appearance: WindowAppearance,
    offscreen: bool,
}

fn new_inner(ctx: &CreateContext, hwnd: HWND, cs: &CREATESTRUCTW) -> Rc<WindowInner> {
    // SAFETY: plain query on the window being created; class uses CS_OWNDC so DC lives with hwnd.
    let (scale, hdc) = unsafe {
        (
            ::windows::Win32::UI::HiDpi::GetDpiForWindow(hwnd) as f32 / USER_DEFAULT_SCREEN_DPI as f32,
            GetDC(Some(hwnd)),
        )
    };
    let origin = logical_point(cs.x as f32, cs.y as f32, scale);
    let logical_size = size(DevicePixels(cs.cx), DevicePixels(cs.cy)).to_pixels(scale);
    Rc::new(WindowInner {
        accessibility: super::Accessibility::new(hwnd),
        hwnd,
        hdc,
        state: RefCell::new(WindowState {
            origin,
            logical_size,
            min_size: ctx.min_size,
            fullscreen_restore_bounds: Bounds { origin, size: logical_size },
            appearance: ctx.appearance,
            scale_factor: scale,
            click_state: ClickState::new(),
            display: ctx.display,
            full_present: true,
            wheel: WheelSettings::read(),
            auto_hide_taskbar: super::events::auto_hide_taskbar_edge(&ctx.display),
            t: WindowTransient::default(),
        }),
        paint_dc: Cell::new(None),
        shared: ctx.shared.clone(),
        frame: FrameSlot::new(hwnd),
        hide_title_bar: ctx.hide_title_bar,
        is_movable: ctx.is_movable,
        version: WindowsVersion::current(),
        offscreen: ctx.offscreen,
        owner: Cell::new(None),
        destroyed: Cell::new(false),
    })
}

const WINDOW_CLASS_NAME: PCWSTR = w!("FOLO::Window");

fn register_window_class(icon: HICON) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let class = WNDCLASSW {
            lpfnWndProc: Some(window_procedure),
            hIcon: icon,
            lpszClassName: WINDOW_CLASS_NAME,
            style: CS_OWNDC,
            hInstance: module_handle().into(),
            ..Default::default()
        };
        // SAFETY: complete class structure with static class name.
        unsafe { RegisterClassW(&class) };
    });
}

pub(crate) fn module_handle() -> HMODULE {
    // SAFETY: executable's own module handle.
    unsafe { GetModuleHandleW(None) }.unwrap_or_default()
}

unsafe extern "system" fn window_procedure(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if msg == WM_NCCREATE {
        // SAFETY: lparam is CREATESTRUCTW whose lpCreateParams points to CreateContext for CreateWindowExW.
        let (cs, ctx) = unsafe {
            let cs = &*(lparam.0 as *const CREATESTRUCTW);
            (cs, &mut *(cs.lpCreateParams as *mut CreateContext))
        };
        let inner = new_inner(ctx, hwnd, cs);
        set_window_long(hwnd, GWLP_USERDATA, Box::into_raw(Box::new(Rc::downgrade(&inner))) as isize);
        ctx.inner = Some(inner);
        // SAFETY: default processing of WM_NCCREATE.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let ptr = get_window_long(hwnd, GWLP_USERDATA) as *mut Weak<WindowInner>;
    if ptr.is_null() {
        // SAFETY: default processing.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    // SAFETY: GWLP_USERDATA holds the boxed Weak set at WM_NCCREATE until WM_NCDESTROY frees it.
    let result = match unsafe { &*ptr }.upgrade() {
        Some(inner) => inner.handle_msg(hwnd, msg, wparam, lparam),
        // SAFETY: default processing.
        None => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    };
    if msg == WM_NCDESTROY {
        set_window_long(hwnd, GWLP_USERDATA, 0);
        // SAFETY: frees the boxed Weak allocated at WM_NCCREATE; nothing reads it after WM_NCDESTROY.
        drop(unsafe { Box::from_raw(ptr) });
    }
    result
}

pub(crate) fn calculate_window_rect(bounds: Bounds<DevicePixels>, offset: WindowBorderOffset) -> RECT {
    let (lo, to) = (offset.width_offset / 2, offset.height_offset / 2);
    RECT {
        left: bounds.origin.x.0 - lo,
        top: bounds.origin.y.0 - to,
        right: bounds.origin.x.0 + bounds.size.width.0 + (offset.width_offset - lo),
        bottom: bounds.origin.y.0 + bounds.size.height.0 + (offset.height_offset - to),
    }
}

pub(crate) fn calculate_client_rect(rect: RECT, offset: WindowBorderOffset, scale: f32) -> Bounds<Pixels> {
    let (lo, to) = (offset.width_offset / 2, offset.height_offset / 2);
    let (left, top) = (rect.left + lo, rect.top + to);
    let (right, bottom) =
        (rect.right - (offset.width_offset - lo), rect.bottom - (offset.height_offset - to));
    Bounds {
        origin: logical_point(left as f32, top as f32, scale),
        size: size(DevicePixels(right - left), DevicePixels(bottom - top)).to_pixels(scale),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_rects_round_trip_and_clicks_count_up() {
        let offset = WindowBorderOffset { width_offset: 24, height_offset: 14 };
        let client = Bounds::new(
            point(DevicePixels(300), DevicePixels(150)),
            size(DevicePixels(1440), DevicePixels(930)),
        );
        let rect = calculate_window_rect(client, offset);
        assert_eq!((rect.left, rect.top, rect.right, rect.bottom), (288, 143, 1752, 1087));
        assert_eq!(calculate_client_rect(rect, offset, 1.5), client.to_pixels(1.5));

        let (mut state, t0) = (ClickState::new(), Instant::now());
        #[rustfmt::skip]
        let cases = [
            (MouseButton::Left, 0, 0, 0, 1), (MouseButton::Right, 0, 0, 0, 1),
            (MouseButton::Left, 0, 0, 0, 1), (MouseButton::Left, 1, 1, 0, 2),
            (MouseButton::Left, 1, 1, 0, 3), (MouseButton::Left, 1, 1, 5000, 1),
            (MouseButton::Left, 500, 1, 5000, 1),
        ];
        for (btn, x, y, ms, want) in cases {
            assert_eq!(
                state.update_at(btn, point(DevicePixels(x), DevicePixels(y)), t0 + Duration::from_millis(ms)),
                want
            );
        }
    }
}
