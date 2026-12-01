//! `FOLO_UI_OFFSCREEN=1` window modes and `Parker` WinEvent hook: emulates maximize/restore/minimize
//! off screen without activating or moving onto a display, and parks stray process windows off screen.

use super::util::{set_pos_noactivate, window_rect};
use super::window::{OFFSCREEN_ORIGIN, WindowInner};
use ::windows::Win32::Foundation::{HWND, RECT};
use ::windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONULL, MONITORINFO, MonitorFromRect};
use ::windows::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId};
use ::windows::Win32::UI::Accessibility::{HWINEVENTHOOK, SetWinEventHook, UnhookWinEvent};
use ::windows::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
use ::windows::Win32::UI::WindowsAndMessaging::*;

/// Moves a top-level window off every display without activating it; returns whether it moved.
pub(crate) fn park(hwnd: HWND) -> bool {
    // SAFETY: plain queries.
    let top = unsafe { GetAncestor(hwnd, GA_ROOT) } == hwnd;
    let r = window_rect(hwnd);
    if !top || r.right <= r.left || r.bottom <= r.top || !on_a_display(&r) {
        return false;
    }
    // SAFETY: plain queries.
    let other_thread = unsafe { GetWindowThreadProcessId(hwnd, None) != GetCurrentThreadId() };
    let mut extra = SWP_NOSIZE | SWP_NOOWNERZORDER;
    if other_thread {
        extra |= SWP_ASYNCWINDOWPOS;
    }
    set_pos_noactivate(hwnd, OFFSCREEN_ORIGIN, OFFSCREEN_ORIGIN, 0, 0, extra)
}

/// While alive, parks every window of this process that shows or moves onto a display.
pub(crate) struct Parker([HWINEVENTHOOK; 2]);

impl Parker {
    pub(crate) fn install() -> Option<Self> {
        // SAFETY: out-of-context WinEvent hooks for our own process with a plain callback.
        let hook = |event| unsafe {
            SetWinEventHook(
                event,
                event,
                None,
                Some(on_event),
                GetCurrentProcessId(),
                0,
                WINEVENT_OUTOFCONTEXT,
            )
        };
        let hooks = [hook(EVENT_OBJECT_SHOW), hook(EVENT_OBJECT_LOCATIONCHANGE)];
        if hooks.iter().any(|h| h.is_invalid()) {
            drop(Parker(hooks));
            return None;
        }
        Some(Parker(hooks))
    }
}

impl Drop for Parker {
    fn drop(&mut self) {
        for hook in self.0 {
            if !hook.is_invalid() {
                // SAFETY: a hook this thread installed.
                let _ = unsafe { UnhookWinEvent(hook) };
            }
        }
    }
}

unsafe extern "system" fn on_event(
    _: HWINEVENTHOOK,
    _: u32,
    hwnd: HWND,
    object: i32,
    child: i32,
    _: u32,
    _: u32,
) {
    // SAFETY: plain visibility query.
    if object != OBJID_WINDOW.0 || child != CHILDID_SELF as i32 || !unsafe { IsWindowVisible(hwnd) }.as_bool()
    {
        return;
    }
    let before = window_rect(hwnd);
    if park(hwnd) {
        let (mut class, mut title) = ([0u16; 128], [0u16; 128]);
        // SAFETY: valid buffers.
        let (c, t) = unsafe { (GetClassNameW(hwnd, &mut class), GetWindowTextW(hwnd, &mut title)) };
        eprintln!(
            "folo-ui: off screen: moved a {} window '{}' at ({}, {})-({}, {}) off the displays",
            String::from_utf16_lossy(&class[..c.max(0) as usize]),
            String::from_utf16_lossy(&title[..t.max(0) as usize]),
            before.left,
            before.top,
            before.right,
            before.bottom,
        );
    }
}

/// Warms compositor capture off screen with a 1x1 `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)`.
pub(crate) fn warm_capture(hwnd: HWND) {
    use ::windows::Win32::Graphics::Gdi::{
        CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, ReleaseDC, SelectObject,
    };
    use ::windows::Win32::Storage::Xps::{PRINT_WINDOW_FLAGS, PrintWindow};
    // SAFETY: 1x1 memory bitmap created, painted into, and freed here.
    unsafe {
        let screen = GetDC(None);
        let dc = CreateCompatibleDC(Some(screen));
        let bitmap = CreateCompatibleBitmap(screen, 1, 1);
        let old = SelectObject(dc, bitmap.into());
        let _ = PrintWindow(hwnd, dc, PRINT_WINDOW_FLAGS(3));
        SelectObject(dc, old);
        let _ = DeleteObject(bitmap.into());
        let _ = DeleteDC(dc);
        ReleaseDC(None, screen);
    }
}

pub(crate) fn on_a_display(rect: &RECT) -> bool {
    // SAFETY: plain query.
    !unsafe { MonitorFromRect(rect, MONITOR_DEFAULTTONULL) }.is_invalid()
}

impl WindowInner {
    pub(crate) fn offscreen_maximize(&self) {
        if self.is_maximized() {
            return;
        }
        let normal = window_rect(self.hwnd);
        let monitor = self.state.borrow().display.handle;
        let mut info =
            MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
        // SAFETY: sized MONITORINFO and plain DPI metric queries.
        let frame = unsafe {
            let _ = GetMonitorInfoW(monitor, &mut info);
            let dpi = GetDpiForWindow(self.hwnd);
            GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi) + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi)
        };
        {
            let mut state = self.state.borrow_mut();
            state.offscreen_restore = Some(normal);
            state.offscreen_maximized = true;
        }
        let w = info.rcWork;
        set_pos_noactivate(
            self.hwnd,
            OFFSCREEN_ORIGIN,
            OFFSCREEN_ORIGIN,
            w.right - w.left + 2 * frame,
            w.bottom - w.top + 2 * frame,
            SWP_FRAMECHANGED,
        );
    }

    pub(crate) fn offscreen_restore(&self) {
        // SAFETY: plain query and non-activating show.
        if unsafe { IsIconic(self.hwnd) }.as_bool() {
            let _ = unsafe { ShowWindow(self.hwnd, SW_SHOWNOACTIVATE) };
            return;
        }
        if !self.is_maximized() {
            return;
        }
        let saved = {
            let mut state = self.state.borrow_mut();
            state.offscreen_maximized = false;
            state.offscreen_restore.take()
        };
        let r = saved.unwrap_or(RECT {
            left: OFFSCREEN_ORIGIN,
            top: OFFSCREEN_ORIGIN,
            right: OFFSCREEN_ORIGIN + 960,
            bottom: OFFSCREEN_ORIGIN + 620,
        });
        set_pos_noactivate(self.hwnd, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_FRAMECHANGED);
    }

    pub(crate) fn offscreen_toggle_zoom(&self) {
        if self.is_maximized() { self.offscreen_restore() } else { self.offscreen_maximize() }
    }

    pub(crate) fn offscreen_minimize(&self) {
        // SAFETY: non-activating show of our own window.
        let _ = unsafe { ShowWindow(self.hwnd, SW_SHOWMINNOACTIVE) };
    }

    pub(crate) fn offscreen_system_command(&self, command: u32) -> Option<isize> {
        if !self.offscreen {
            return None;
        }
        match command & 0xFFF0 {
            SC_MAXIMIZE => self.offscreen_maximize(),
            SC_RESTORE => self.offscreen_restore(),
            SC_MINIMIZE => self.offscreen_minimize(),
            SC_MOVE | SC_SIZE => {}
            _ => return None,
        }
        Some(0)
    }
}
