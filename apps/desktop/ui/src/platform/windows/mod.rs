//! The Win32 platform backend: our own window class and message loop, GPUI's custom title bar, input
//! and IME, OLE file drops, clipboard, file dialogs, per-monitor DPI, compositor-paced GDI presents.

mod accessibility;
mod events;
mod keyboard;
mod offscreen;
mod platform;
mod shell;
#[cfg(test)]
mod tests;
mod util;
mod window;

pub use accessibility::Accessibility;
pub use platform::{IDLE_EXIT, MAX_POOL_THREADS, WindowsDispatcher, WindowsPlatform};
pub use util::{WindowsDisplay, ms_since_process_start, offscreen, process_cpu_time};
pub use window::WindowsWindow;

pub(crate) use platform::{FrameSlot, Shared};

use ::windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use ::windows::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_USER};

pub(crate) const WM_FOLO_MAIN_TASKS: u32 = WM_USER + 1;
pub(crate) const WM_FOLO_CALL: u32 = WM_USER + 2;
pub(crate) const WM_FOLO_QUIT: u32 = WM_USER + 3;
pub(crate) const WM_FOLO_FRAME: u32 = WM_USER + 4;
pub(crate) const WM_FOLO_EXPOSE: u32 = WM_USER + 5;
const WM_FOLO_ACCESSIBILITY: u32 = WM_USER + 6;

/// Runs `f` on the main thread from the message loop after the current message. Main thread only.
pub(crate) fn post_call(message_window: HWND, f: Box<dyn FnOnce()>) {
    let call = Box::into_raw(Box::new(f));
    // SAFETY: posting to our message window, which frees the box when it handles the message.
    if unsafe { PostMessageW(Some(message_window), WM_FOLO_CALL, WPARAM(0), LPARAM(call as isize)) }.is_err()
    {
        // SAFETY: the message was not queued, so the box is still ours.
        drop(unsafe { Box::from_raw(call) });
    }
}
