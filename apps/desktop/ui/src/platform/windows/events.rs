// Adapted from GPUI (Apache-2.0): crates/gpui/src/platform/windows/{events.rs, system_settings.rs}
//! Window procedure dispatch: lifecycle, paint, frame, custom title bar / hit-test, DPI, mouse, and settings.

use super::WM_FOLO_FRAME;
use super::util::*;
use super::window::{TaskbarEdge, WheelSettings, WindowInner};
use crate::platform::services::clamp_cancelled_position;
use crate::*;
use ::windows::Win32::Foundation::*;
use ::windows::Win32::Graphics::Gdi::*;
use ::windows::Win32::System::SystemServices::{
    MK_LBUTTON, MK_MBUTTON, MK_RBUTTON, MK_XBUTTON1, MK_XBUTTON2, MODIFIERKEYS_FLAGS,
};
use ::windows::Win32::UI::Controls::{HOVER_DEFAULT, WM_MOUSELEAVE};
use ::windows::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
use ::windows::Win32::UI::Input::KeyboardAndMouse::*;
use ::windows::Win32::UI::Shell::{
    ABM_GETSTATE, ABM_GETTASKBARPOS, ABS_AUTOHIDE, APPBARDATA, SHAppBarMessage,
};
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::PCWSTR;
use std::rc::Rc;
use std::sync::atomic::Ordering;

const AUTO_HIDE_TASKBAR_THICKNESS_PX: i32 = 1;

impl WindowInner {
    pub(crate) fn handle_msg(
        self: &Rc<Self>,
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        let handled = match msg {
            // UIA clients can activate the host before calling a provider. The off-screen
            // harness promises never to take focus. Exercise UIA on a private desktop.
            WM_GETOBJECT if !self.offscreen => self.accessibility.get_object(wparam, lparam),
            WM_SETFOCUS | WM_KILLFOCUS => {
                self.accessibility.window_focus(msg == WM_SETFOCUS);
                None
            }
            super::WM_FOLO_ACCESSIBILITY => {
                self.accessibility.dispatch();
                Some(0)
            }
            WM_ACTIVATE => self.handle_activate(hwnd, wparam),
            WM_MOUSEACTIVATE => self.offscreen.then_some(MA_NOACTIVATE as isize),
            WM_CREATE => self.hide_title_bar.then(|| {
                notify_frame_changed(hwnd);
                0
            }),
            WM_MOVE => self.handle_move(hwnd, lparam),
            WM_SIZE => self.handle_size(wparam, lparam),
            WM_GETMINMAXINFO => self.handle_get_min_max_info(lparam),
            WM_WINDOWPOSCHANGING => self.handle_window_pos_changing(hwnd, msg, wparam, lparam),
            WM_NCCALCSIZE => self.handle_calc_client_size(hwnd, wparam, lparam),
            WM_DPICHANGED => self.handle_dpi_changed(hwnd, wparam, lparam),
            WM_DISPLAYCHANGE => self.handle_display_change(hwnd),
            WM_NCHITTEST => self.handle_hit_test(hwnd, msg, wparam, lparam),
            WM_ERASEBKGND => Some(1),
            WM_PAINT => self.handle_paint(hwnd),
            WM_PRINTCLIENT => self.handle_print_client(wparam),
            WM_FOLO_FRAME => self.handle_frame(),
            super::WM_FOLO_EXPOSE => {
                self.draw_and_validate();
                Some(0)
            }
            WM_CLOSE => {
                self.with_callback(|c| &mut c.should_close, |f| f()).and_then(|ok| (!ok).then_some(0))
            }
            WM_DESTROY => self.handle_destroy(hwnd),
            WM_MOUSEMOVE => self.handle_mouse_move(hwnd, lparam, wparam),
            WM_MOUSELEAVE | WM_NCMOUSELEAVE => {
                self.state.borrow_mut().hovered = false;
                self.with_callback(|c| &mut c.hover_status_change, |f| f(false));
                Some(0)
            }
            WM_NCMOUSEMOVE => self.handle_nc_mouse_move(hwnd, lparam),
            WM_NCLBUTTONDBLCLK | WM_NCLBUTTONDOWN | WM_NCRBUTTONDOWN | WM_NCMBUTTONDOWN => {
                self.handle_nc_mouse_down(hwnd, msg_button(msg), wparam, lparam)
            }
            WM_NCLBUTTONUP | WM_NCRBUTTONUP | WM_NCMBUTTONUP => {
                self.handle_nc_mouse_up(hwnd, msg_button(msg), wparam, lparam)
            }
            WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN => {
                self.handle_mouse_down(hwnd, msg_button(msg), lparam)
            }
            WM_XBUTTONDOWN => {
                xbutton(wparam).and_then(|b| self.handle_mouse_down(hwnd, b, lparam)).or(Some(1))
            }
            WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP => self.handle_mouse_up(msg_button(msg), lparam),
            WM_XBUTTONUP => xbutton(wparam).and_then(|b| self.handle_mouse_up(b, lparam)).or(Some(1)),
            WM_MOUSEWHEEL | WM_MOUSEHWHEEL => self.handle_wheel(hwnd, wparam, lparam, msg == WM_MOUSEHWHEEL),
            WM_CAPTURECHANGED => {
                if lparam.0 != hwnd.0 as isize {
                    self.cancel_presses(hwnd);
                }
                Some(0)
            }
            WM_CANCELMODE => {
                self.end_presses(hwnd);
                None
            }
            WM_SYSKEYDOWN | WM_KEYDOWN => self.handle_key_down(hwnd, wparam, lparam, msg == WM_SYSKEYDOWN),
            WM_SYSKEYUP | WM_KEYUP => self.handle_key_up(hwnd, wparam, lparam, msg == WM_SYSKEYUP),
            WM_SYSCOMMAND => self.handle_system_command(wparam),
            WM_CHAR => self.handle_char(wparam),
            WM_DEADCHAR => self.handle_dead_char(wparam),
            WM_IME_STARTCOMPOSITION => self.handle_ime_position(hwnd),
            WM_IME_COMPOSITION => self.handle_ime_composition(hwnd, lparam),
            WM_SETCURSOR => self.handle_set_cursor(hwnd, lparam),
            WM_SETTINGCHANGE => self.handle_settings_changed(hwnd, wparam, lparam),
            _ => None,
        };
        match handled {
            Some(n) => LRESULT(n),
            // SAFETY: default processing of unhandled messages.
            None => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        }
    }

    fn handle_activate(self: &Rc<Self>, hwnd: HWND, wparam: WPARAM) -> Option<isize> {
        let activated = wparam.loword() > 0;
        if !activated {
            self.end_presses(hwnd);
        }
        let this = self.clone();
        super::post_call(
            self.shared.message_window(),
            Box::new(move || {
                this.with_callback(|c| &mut c.active_status_change, |f| f(activated));
            }),
        );
        None
    }

    fn handle_move(&self, hwnd: HWND, lparam: LPARAM) -> Option<isize> {
        {
            let mut s = self.state.borrow_mut();
            let origin = lparam_logical(lparam, s.scale_factor);
            s.origin = origin;
            let (cx, cy) =
                (origin.x.0 + s.logical_size.width.0 / 2., origin.y.0 + s.logical_size.height.0 / 2.);
            let b = s.display.bounds();
            if cx < b.left().0 || cx > b.right().0 || cy < b.top().0 || cy > b.bottom().0 {
                // SAFETY: plain query.
                let monitor = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL) };
                if !monitor.is_invalid()
                    && s.display.handle != monitor
                    && let Ok(d) = WindowsDisplay::with_handle(monitor)
                {
                    s.display = d;
                }
            }
        }
        self.with_callback(|c| &mut c.moved, |f| f());
        Some(0)
    }

    fn handle_get_min_max_info(&self, lparam: LPARAM) -> Option<isize> {
        let s = self.state.borrow();
        // SAFETY: for WM_GETMINMAXINFO lparam points to a valid MINMAXINFO.
        let info = unsafe { &mut *(lparam.0 as *mut MINMAXINFO) };
        if self.offscreen {
            info.ptMaxTrackSize = POINT { x: 8192, y: 8192 };
        }
        let min = s.min_size?;
        info.ptMinTrackSize.x = min.width.scale(s.scale_factor).0 as i32 + s.border_offset.width_offset;
        info.ptMinTrackSize.y = min.height.scale(s.scale_factor).0 as i32 + s.border_offset.height_offset;
        Some(0)
    }

    fn handle_window_pos_changing(
        &self,
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if !self.offscreen {
            return None;
        }
        // SAFETY: default processing first, then lparam points to WINDOWPOS.
        let pos = unsafe {
            DefWindowProcW(hwnd, msg, wparam, lparam);
            &mut *(lparam.0 as *mut WINDOWPOS)
        };
        pos.flags |= SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOOWNERZORDER;
        if !pos.flags.contains(SWP_NOMOVE) || !pos.flags.contains(SWP_NOSIZE) {
            let c = window_rect(hwnd);
            let (x, y) = if pos.flags.contains(SWP_NOMOVE) { (c.left, c.top) } else { (pos.x, pos.y) };
            let (cx, cy) = if pos.flags.contains(SWP_NOSIZE) {
                (c.right - c.left, c.bottom - c.top)
            } else {
                (pos.cx, pos.cy)
            };
            if super::offscreen::on_a_display(&RECT { left: x, top: y, right: x + cx, bottom: y + cy }) {
                (pos.x, pos.y) = (super::window::OFFSCREEN_ORIGIN, super::window::OFFSCREEN_ORIGIN);
                pos.flags &= !SWP_NOMOVE;
            }
        }
        Some(0)
    }

    fn handle_size(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        if wparam.0 == SIZE_MINIMIZED as usize {
            self.state.borrow_mut().minimized = true;
            return Some(0);
        }
        let scale = {
            let mut s = self.state.borrow_mut();
            s.minimized = false;
            s.size_events += 1;
            s.scale_factor
        };
        self.handle_size_change(
            size(DevicePixels(lparam.loword().max(1) as i32), DevicePixels(lparam.hiword().max(1) as i32)),
            scale,
        );
        Some(0)
    }

    fn handle_size_change(&self, device_size: Size<DevicePixels>, scale_factor: f32) {
        let logical = device_size.to_pixels(scale_factor);
        self.state.borrow_mut().logical_size = logical;
        self.with_callback(|c| &mut c.resize, |f| f(logical, scale_factor));
        self.draw_and_validate();
    }

    fn draw_and_validate(&self) {
        if self.draw(true, false) {
            // SAFETY: validating our own window after drawing the whole client area.
            let _ = unsafe { ValidateRect(Some(self.hwnd), None) };
            if self.offscreen {
                super::offscreen::warm_capture(self.hwnd);
            }
        }
    }

    fn draw_into_dc(&self, dc: HDC) {
        self.paint_dc.set(Some(dc));
        self.draw(true, false);
        self.paint_dc.set(None);
    }

    fn handle_paint(&self, hwnd: HWND) -> Option<isize> {
        let mut ps = PAINTSTRUCT::default();
        // SAFETY: paired BeginPaint / EndPaint for our window.
        let dc = unsafe { BeginPaint(hwnd, &mut ps) };
        self.draw_into_dc(dc);
        // SAFETY: pairs BeginPaint above.
        let _ = unsafe { EndPaint(hwnd, &ps) };
        if self.offscreen {
            // SAFETY: no arguments.
            let _ = unsafe { ::windows::Win32::Graphics::Dwm::DwmFlush() };
        }
        Some(0)
    }

    fn handle_print_client(&self, wparam: WPARAM) -> Option<isize> {
        self.draw_into_dc(HDC(wparam.0 as _));
        self.state.borrow_mut().full_present = true;
        Some(0)
    }

    fn handle_frame(&self) -> Option<isize> {
        self.frame.in_flight.store(false, Ordering::Release);
        self.frame.requested.store(false, Ordering::Release);
        if !self.state.borrow().minimized {
            self.draw(false, false);
        }
        Some(0)
    }

    fn handle_destroy(&self, hwnd: HWND) -> Option<isize> {
        self.destroyed.set(true);
        self.accessibility.close();
        super::shell::revoke_drop_target(self);
        let close = self.state.borrow_mut().callbacks.close.take();
        if let Some(close) = close {
            close();
        }
        if let Some(owner) = self.owner.take() {
            // SAFETY: destroying our hidden owner window.
            let _ = unsafe { DestroyWindow(owner) };
        }
        self.shared.window_closed(hwnd);
        Some(0)
    }

    // --- Custom title bar, hit-test, DPI & display changes ---

    fn handle_calc_client_size(&self, hwnd: HWND, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        if !self.hide_title_bar || self.state.borrow().is_fullscreen() || wparam.0 == 0 {
            return None;
        }
        let is_maximized = self.is_maximized();
        let insets = client_area_insets(hwnd, is_maximized, self.version);
        // SAFETY: with wparam TRUE, lparam points to a valid NCCALCSIZE_PARAMS.
        let rect = unsafe { &mut (*(lparam.0 as *mut NCCALCSIZE_PARAMS)).rgrc[0] };
        rect.left += insets.left;
        rect.top += insets.top;
        rect.right -= insets.right;
        rect.bottom -= insets.bottom;
        if is_maximized && let Some(edge) = self.state.borrow().auto_hide_taskbar {
            match edge {
                TaskbarEdge::Left => rect.left += AUTO_HIDE_TASKBAR_THICKNESS_PX,
                TaskbarEdge::Top => rect.top += AUTO_HIDE_TASKBAR_THICKNESS_PX,
                TaskbarEdge::Right => rect.right -= AUTO_HIDE_TASKBAR_THICKNESS_PX,
                TaskbarEdge::Bottom => rect.bottom -= AUTO_HIDE_TASKBAR_THICKNESS_PX,
            }
        }
        Some(0)
    }

    pub(crate) fn handle_dpi_changed(&self, hwnd: HWND, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let new_scale = wparam.loword() as f32 / USER_DEFAULT_SCREEN_DPI as f32;
        let was_maximized = self.is_maximized();
        let size_events = {
            let mut s = self.state.borrow_mut();
            s.scale_factor = new_scale;
            s.border_offset.update(hwnd);
            s.full_present = true;
            s.size_events
        };
        // SAFETY: for WM_DPICHANGED, lparam points to the suggested RECT.
        let r = unsafe { *(lparam.0 as *const RECT) };
        set_pos_noactivate(hwnd, r.left, r.top, r.right - r.left, r.bottom - r.top, SET_WINDOW_POS_FLAGS(0));
        if was_maximized || self.state.borrow().size_events == size_events {
            let c = client_rect(hwnd);
            self.handle_size_change(
                size(DevicePixels(c.right.max(1)), DevicePixels(c.bottom.max(1))),
                new_scale,
            );
        }
        Some(0)
    }

    fn handle_display_change(&self, hwnd: HWND) -> Option<isize> {
        if WindowsDisplay::is_connected(self.state.borrow().display.handle) {
            return None;
        }
        // SAFETY: showing our own window and querying its monitor.
        let monitor = unsafe {
            let _ = ShowWindow(hwnd, if self.offscreen { SW_SHOWNOACTIVATE } else { SW_SHOWNORMAL });
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL)
        };
        self.state.borrow_mut().display = WindowsDisplay::with_handle(monitor).ok()?;
        Some(0)
    }

    fn handle_hit_test(&self, hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        if !self.is_movable || self.state.borrow().is_fullscreen() {
            return None;
        }
        if let Some(Some(area)) = self.with_callback(|c| &mut c.hit_test_window_control, |f| f()) {
            return Some(match area {
                WindowControlArea::Drag => HTCAPTION,
                WindowControlArea::Close => HTCLOSE,
                WindowControlArea::Max => HTMAXBUTTON,
                WindowControlArea::Min => HTMINBUTTON,
            } as isize);
        }
        if !self.hide_title_bar {
            return None;
        }
        // SAFETY: default hit testing of our window.
        let hit = unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
        #[rustfmt::skip]
        let resize_hit = matches!(
            hit.0 as u32,
            HTNOWHERE | HTRIGHT | HTLEFT | HTTOPLEFT | HTTOP | HTTOPRIGHT
                | HTBOTTOMRIGHT | HTBOTTOM | HTBOTTOMLEFT
        );
        if resize_hit {
            return Some(hit.0);
        }
        // SAFETY: plain queries.
        let frame_y = unsafe { GetSystemMetricsForDpi(SM_CYFRAME, GetDpiForWindow(hwnd)) };
        let p = screen_to_client(hwnd, lparam);
        Some((if !self.is_maximized() && p.y >= 0 && p.y <= frame_y { HTTOP } else { HTCLIENT }) as isize)
    }

    // --- Mouse, non-client mouse, capture & settings ---

    fn start_tracking_mouse(&self, hwnd: HWND, flags: TRACKMOUSEEVENT_FLAGS) {
        if std::mem::replace(&mut self.state.borrow_mut().hovered, true) {
            return;
        }
        if !self.offscreen {
            let mut track = TRACKMOUSEEVENT {
                cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                dwFlags: flags,
                hwndTrack: hwnd,
                dwHoverTime: HOVER_DEFAULT,
            };
            // SAFETY: sized TRACKMOUSEEVENT for our window.
            let _ = unsafe { TrackMouseEvent(&mut track) };
        }
        self.with_callback(|c| &mut c.hover_status_change, |f| f(true));
    }

    fn handle_nc_mouse_move(&self, hwnd: HWND, lparam: LPARAM) -> Option<isize> {
        self.start_tracking_mouse(hwnd, TME_LEAVE | TME_NONCLIENT);
        let scale = self.state.borrow().scale_factor;
        let input = PlatformInput::MouseMove(MouseMoveEvent {
            position: screen_to_logical(hwnd, lparam, scale),
            pressed_button: None,
            modifiers: super::keyboard::current_modifiers(),
        });
        self.dispatch_input(input).filter(|r| !r.propagate).map(|_| 0)
    }

    fn handle_nc_mouse_down(
        &self,
        hwnd: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if button == MouseButton::Left {
            self.state.borrow_mut().cancelled_nc_left = false;
        }
        let p = screen_to_client(hwnd, lparam);
        if self.state.borrow().callbacks.input.is_some() {
            let (click_count, scale) = {
                let mut s = self.state.borrow_mut();
                (s.click_state.update(button, point(DevicePixels(p.x), DevicePixels(p.y))), s.scale_factor)
            };
            let input = PlatformInput::MouseDown(MouseDownEvent {
                button,
                position: logical_point(p.x as f32, p.y as f32, scale),
                modifiers: super::keyboard::current_modifiers(),
                click_count,
                first_mouse: false,
            });
            if self.dispatch_input(input).is_some_and(|r| !r.propagate || r.default_prevented) {
                return Some(0);
            }
        }
        if button == MouseButton::Left && matches!(wparam.0 as u32, HTMINBUTTON | HTMAXBUTTON | HTCLOSE) {
            self.state.borrow_mut().nc_button_pressed = Some(wparam.0 as u32);
            return Some(0);
        }
        None
    }

    fn handle_nc_mouse_up(
        &self,
        hwnd: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if button == MouseButton::Left {
            let mut s = self.state.borrow_mut();
            if std::mem::take(&mut s.cancelled_nc_left) {
                s.nc_button_pressed = None;
                return Some(0);
            }
        }
        let scale = self.state.borrow().scale_factor;
        let input = PlatformInput::MouseUp(MouseUpEvent {
            button,
            position: screen_to_logical(hwnd, lparam, scale),
            modifiers: super::keyboard::current_modifiers(),
            click_count: 1,
        });
        if self.dispatch_input(input).is_some_and(|r| !r.propagate) {
            return Some(0);
        }
        let (pressed, code) = (self.state.borrow_mut().nc_button_pressed.take(), wparam.0 as u32);
        if button != MouseButton::Left || pressed != Some(code) {
            return None;
        }
        if self.offscreen && code != HTCLOSE {
            if code == HTMINBUTTON {
                self.offscreen_minimize()
            } else {
                self.offscreen_toggle_zoom()
            }
            return Some(0);
        }
        // SAFETY: showing, maximizing or closing our own window.
        unsafe {
            match code {
                HTMINBUTTON => {
                    let _ = ShowWindowAsync(hwnd, SW_MINIMIZE);
                }
                HTMAXBUTTON => {
                    let _ = ShowWindowAsync(hwnd, if self.is_maximized() { SW_NORMAL } else { SW_MAXIMIZE });
                }
                HTCLOSE => {
                    let _ = PostMessageW(Some(hwnd), WM_CLOSE, WPARAM(0), LPARAM(0));
                }
                _ => return None,
            }
        }
        Some(0)
    }

    fn handle_mouse_move(&self, hwnd: HWND, lparam: LPARAM, wparam: WPARAM) -> Option<isize> {
        self.start_tracking_mouse(hwnd, TME_LEAVE);
        let scale = self.state.borrow().scale_factor;
        let flags = MODIFIERKEYS_FLAGS(wparam.loword() as u32);
        #[rustfmt::skip]
        const BUTTON_FLAGS: [(MODIFIERKEYS_FLAGS, MouseButton); 5] = [
            (MK_LBUTTON, MouseButton::Left), (MK_RBUTTON, MouseButton::Right),
            (MK_MBUTTON, MouseButton::Middle),
            (MK_XBUTTON1, MouseButton::Navigate(NavigationDirection::Back)),
            (MK_XBUTTON2, MouseButton::Navigate(NavigationDirection::Forward)),
        ];
        handled_result(self.dispatch_input(PlatformInput::MouseMove(MouseMoveEvent {
            position: lparam_logical(lparam, scale),
            pressed_button: BUTTON_FLAGS.iter().find(|(f, _)| flags.contains(*f)).map(|(_, b)| *b),
            modifiers: super::keyboard::current_modifiers(),
        })))
    }

    fn handle_mouse_down(&self, hwnd: HWND, button: MouseButton, lparam: LPARAM) -> Option<isize> {
        // SAFETY: capturing the mouse for our window during a drag.
        unsafe { SetCapture(hwnd) };
        let (x, y) = (lparam.signed_loword() as i32, lparam.signed_hiword() as i32);
        let (click_count, scale) = {
            let mut s = self.state.borrow_mut();
            if button == MouseButton::Left {
                s.cancelled_nc_left = false;
            }
            if !s.pressed_buttons.contains(&button) {
                s.pressed_buttons.push(button);
            }
            (s.click_state.update(button, point(DevicePixels(x), DevicePixels(y))), s.scale_factor)
        };
        handled_result(self.dispatch_input(PlatformInput::MouseDown(MouseDownEvent {
            button,
            position: logical_point(x as f32, y as f32, scale),
            modifiers: super::keyboard::current_modifiers(),
            click_count,
            first_mouse: false,
        })))
    }

    fn handle_mouse_up(&self, button: MouseButton, lparam: LPARAM) -> Option<isize> {
        let (suppressed, click_count, scale, still_pressed) = {
            let mut s = self.state.borrow_mut();
            let was_pressed = s.pressed_buttons.contains(&button);
            s.pressed_buttons.retain(|b| *b != button);
            let suppressed =
                button == MouseButton::Left && !was_pressed && std::mem::take(&mut s.cancelled_nc_left);
            (suppressed, s.click_state.count(), s.scale_factor, !s.pressed_buttons.is_empty())
        };
        if !still_pressed {
            // SAFETY: releasing our capture.
            let _ = unsafe { ReleaseCapture() };
        }
        if suppressed {
            return Some(0);
        }
        handled_result(self.dispatch_input(PlatformInput::MouseUp(MouseUpEvent {
            button,
            position: lparam_logical(lparam, scale),
            modifiers: super::keyboard::current_modifiers(),
            click_count,
        })))
    }

    fn end_presses(&self, hwnd: HWND) {
        let none = {
            let s = self.state.borrow();
            s.pressed_buttons.is_empty() && s.nc_button_pressed.is_none()
        };
        if none {
            return;
        }
        // SAFETY: plain capture query and release for our window.
        unsafe {
            if GetCapture() == hwnd {
                let _ = ReleaseCapture();
            }
        }
        self.cancel_presses(hwnd);
    }

    pub(crate) fn client_cursor_pos(&self, hwnd: HWND) -> POINT {
        #[cfg(test)]
        if let Some(p) = self.shared.test_client_cursor.get() {
            return p;
        }
        let mut p = POINT::default();
        // SAFETY: valid out pointers.
        unsafe {
            let _ = GetCursorPos(&mut p);
            let _ = ScreenToClient(hwnd, &mut p);
        }
        p
    }

    fn cancel_presses(&self, hwnd: HWND) {
        let (buttons, click_count, scale) = {
            let mut s = self.state.borrow_mut();
            let nc_pressed = s.nc_button_pressed.take().is_some();
            let mut buttons = std::mem::take(&mut s.pressed_buttons);
            if nc_pressed {
                s.cancelled_nc_left = true;
                if !buttons.contains(&MouseButton::Left) {
                    buttons.push(MouseButton::Left);
                }
            }
            (buttons, s.click_state.count(), s.scale_factor)
        };
        if buttons.is_empty() {
            return;
        }
        let (p, c) = (self.client_cursor_pos(hwnd), client_rect(hwnd));
        let (cx, cy) = clamp_cancelled_position(
            p.x as f32,
            p.y as f32,
            c.left as f32,
            c.top as f32,
            c.right as f32,
            c.bottom as f32,
        );
        let position = logical_point(cx, cy, scale);
        for button in buttons {
            self.dispatch_input(PlatformInput::MouseUp(MouseUpEvent {
                button,
                position,
                modifiers: super::keyboard::current_modifiers(),
                click_count,
            }));
        }
    }

    fn handle_wheel(&self, hwnd: HWND, wparam: WPARAM, lparam: LPARAM, horizontal: bool) -> Option<isize> {
        let modifiers = super::keyboard::current_modifiers();
        let (scale, wheel) = {
            let s = self.state.borrow();
            (s.scale_factor, s.wheel)
        };
        let raw = wparam.signed_hiword() as f32 / WHEEL_DELTA as f32;
        let delta = if horizontal {
            point(-raw * wheel.scroll_chars as f32, 0.)
        } else if modifiers.shift {
            point(raw * wheel.scroll_chars as f32, 0.)
        } else {
            point(0., raw * wheel.scroll_lines as f32)
        };
        handled_result(self.dispatch_input(PlatformInput::ScrollWheel(ScrollWheelEvent {
            position: screen_to_logical(hwnd, lparam, scale),
            delta: ScrollDelta::Lines(delta),
            modifiers,
            touch_phase: TouchPhase::Moved,
        })))
    }

    fn handle_set_cursor(&self, hwnd: HWND, lparam: LPARAM) -> Option<isize> {
        // SAFETY: plain query.
        if !unsafe { IsWindowEnabled(hwnd) }.as_bool()
            || matches!(
                lparam.loword() as u32,
                HTLEFT | HTRIGHT | HTTOP | HTTOPLEFT | HTTOPRIGHT | HTBOTTOM | HTBOTTOMLEFT | HTBOTTOMRIGHT
            )
        {
            return None;
        }
        // SAFETY: setting a shared system cursor (or none).
        unsafe { SetCursor(self.shared.cursor.get()) };
        Some(1)
    }

    fn handle_settings_changed(&self, hwnd: HWND, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        if wparam.0 != 0 {
            let mut s = self.state.borrow_mut();
            s.click_state.system_update(wparam.0);
            s.border_offset.update(hwnd);
            match wparam.0 as u32 {
                47 => s.auto_hide_taskbar = auto_hide_taskbar_edge(&s.display),
                105 | 109 => s.wheel = WheelSettings::read(),
                _ => {}
            }
        } else {
            let parameter = PCWSTR::from_raw(lparam.0 as *const u16);
            // SAFETY: when wparam is 0, lparam is null or a NUL-terminated UTF-16 string.
            if !parameter.is_null()
                && unsafe { parameter.to_string() }.ok().as_deref() == Some("ImmersiveColorSet")
            {
                let appearance = system_appearance();
                let (old, frame) = {
                    let mut s = self.state.borrow_mut();
                    (std::mem::replace(&mut s.appearance, appearance), s.frame_appearance)
                };
                if old != appearance {
                    configure_dwm_dark_mode(hwnd, frame.unwrap_or(appearance));
                    self.with_callback(|c| &mut c.appearance_changed, |f| f());
                }
            }
        }
        notify_frame_changed(hwnd);
        Some(0)
    }
}

fn msg_button(msg: u32) -> MouseButton {
    match msg {
        WM_RBUTTONDOWN | WM_RBUTTONUP | WM_NCRBUTTONDOWN | WM_NCRBUTTONUP => MouseButton::Right,
        WM_MBUTTONDOWN | WM_MBUTTONUP | WM_NCMBUTTONDOWN | WM_NCMBUTTONUP => MouseButton::Middle,
        _ => MouseButton::Left,
    }
}

fn handled_result(result: Option<DispatchEventResult>) -> Option<isize> {
    Some(if result.is_some_and(|r| !r.propagate) { 0 } else { 1 })
}

fn xbutton(wparam: WPARAM) -> Option<MouseButton> {
    match wparam.hiword() {
        XBUTTON1 => Some(MouseButton::Navigate(NavigationDirection::Back)),
        XBUTTON2 => Some(MouseButton::Navigate(NavigationDirection::Forward)),
        _ => None,
    }
}

fn client_area_insets(hwnd: HWND, is_maximized: bool, version: WindowsVersion) -> RECT {
    // SAFETY: plain queries.
    let (dpi, frame) = unsafe {
        let dpi = GetDpiForWindow(hwnd);
        (dpi, GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi) + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi))
    };
    let top = if is_maximized {
        frame
    } else if version == WindowsVersion::Win11 {
        (dpi as f32 / USER_DEFAULT_SCREEN_DPI as f32).round() as i32
    } else {
        0
    };
    RECT { left: frame, top, right: frame, bottom: frame }
}

fn notify_frame_changed(hwnd: HWND) {
    let flags = SWP_FRAMECHANGED
        | SWP_NOCOPYBITS
        | SWP_NOMOVE
        | SWP_NOOWNERZORDER
        | SWP_NOREPOSITION
        | SWP_NOSENDCHANGING
        | SWP_NOSIZE;
    set_pos_noactivate(hwnd, 0, 0, 0, 0, flags);
}

pub(crate) fn auto_hide_taskbar_edge(display: &WindowsDisplay) -> Option<TaskbarEdge> {
    let mut info = APPBARDATA { cbSize: std::mem::size_of::<APPBARDATA>() as u32, ..Default::default() };
    // SAFETY: sized APPBARDATA.
    if unsafe { SHAppBarMessage(ABM_GETSTATE, &mut info) } as u32 != ABS_AUTOHIDE
        || unsafe { SHAppBarMessage(ABM_GETTASKBARPOS, &mut info) } == 0
    {
        return None;
    }
    let bar = Bounds::new(
        point(DevicePixels(info.rc.left), DevicePixels(info.rc.top)),
        size(DevicePixels(info.rc.right - info.rc.left), DevicePixels(info.rc.bottom - info.rc.top)),
    );
    taskbar_edge(bar, display.physical_bounds())
}

fn taskbar_edge(bar: Bounds<DevicePixels>, screen: Bounds<DevicePixels>) -> Option<TaskbarEdge> {
    if screen.intersect(&bar) != bar {
        return None;
    }
    let full_w = bar.size.height < screen.size.height && bar.size.width == screen.size.width;
    let full_h = bar.size.width < screen.size.width && bar.size.height == screen.size.height;
    if bar.bottom() == screen.bottom() && bar.right() == screen.right() {
        full_w.then_some(TaskbarEdge::Bottom).or_else(|| full_h.then_some(TaskbarEdge::Right))
    } else if bar.top() == screen.top() && bar.left() == screen.left() {
        full_w.then_some(TaskbarEdge::Top).or_else(|| full_h.then_some(TaskbarEdge::Left))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taskbar_edges() {
        let r = |x, y, w, h| {
            Bounds::new(point(DevicePixels(x), DevicePixels(y)), size(DevicePixels(w), DevicePixels(h)))
        };
        let screen = r(0, 0, 3840, 2160);
        #[rustfmt::skip]
        let cases = [
            (r(0, 2088, 3840, 72), Some(TaskbarEdge::Bottom)), (r(0, 0, 3840, 72), Some(TaskbarEdge::Top)),
            (r(0, 0, 72, 2160), Some(TaskbarEdge::Left)), (r(3768, 0, 72, 2160), Some(TaskbarEdge::Right)),
            (r(3840, 0, 72, 2160), None),
        ];
        for (bar, want) in cases {
            assert_eq!(taskbar_edge(bar, screen), want);
        }
    }
}
