//! Modal file dialog checks (`--dialog` and `--offscreen-dialog`, private desktop only).

use crate::common::*;
use ::windows::Win32::Foundation::*;
use ::windows::Win32::System::Threading::GetCurrentThreadId;
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::BOOL;
use folo_ui::windows::{WindowsPlatform, WindowsWindow};
use folo_ui::*;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

fn find_dialog(thread: u32) -> Option<isize> {
    unsafe extern "system" fn each(hwnd: HWND, found: LPARAM) -> BOOL {
        let mut class = [0u16; 16];
        // SAFETY: valid buffer; `found` points to caller's Option<isize>.
        unsafe {
            let n = GetClassNameW(hwnd, &mut class) as usize;
            if IsWindowVisible(hwnd).as_bool() && String::from_utf16_lossy(&class[..n]) == "#32770" {
                *(found.0 as *mut Option<isize>) = Some(hwnd.0 as isize);
                return BOOL(0);
            }
        }
        BOOL(1)
    }
    let mut found: Option<isize> = None;
    // SAFETY: callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumThreadWindows(thread, Some(each), LPARAM(&mut found as *mut _ as isize)) };
    found
}

pub fn dialog(
    checks: &mut Checks,
    platform: &Rc<WindowsPlatform>,
    window: &Rc<RefCell<WindowsWindow>>,
    log: &Rc<RefCell<Log>>,
    frame: &Rc<RefCell<Frame>>,
) {
    // SAFETY: plain query.
    let main_thread = unsafe { GetCurrentThreadId() };
    let (open, ran_while_open, d) =
        (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)), platform.dispatcher());
    let (open2, ran2) = (open.clone(), ran_while_open.clone());
    let helper = std::thread::spawn(move || {
        let mut dlg = None;
        for _ in 0..250 {
            dlg = find_dialog(main_thread);
            if dlg.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let Some(dlg) = dlg else { return false };
        open2.store(true, Ordering::SeqCst);
        for _ in 0..10 {
            let (ran, open, dd) = (ran2.clone(), open2.clone(), d.clone());
            spawn_detached(
                move |r| dd.dispatch_on_main_thread(r),
                move || {
                    if open.load(Ordering::SeqCst) {
                        ran.fetch_add(1, Ordering::SeqCst);
                    }
                },
            );
            std::thread::sleep(Duration::from_millis(30));
        }
        open2.store(false, Ordering::SeqCst);
        // SAFETY: posting Cancel to the dialog.
        unsafe {
            PostMessageW(Some(HWND(dlg as _)), WM_COMMAND, WPARAM(IDCANCEL.0 as usize), LPARAM(0)).is_ok()
        }
    });
    let frames_before = log.borrow().frames.len();
    frame.borrow_mut().animate = 100_000;
    window.borrow().request_frame();
    let mut rx = platform.prompt_for_paths(PathPromptOptions {
        files: true,
        directories: false,
        multiple: true,
        prompt: None,
    });
    let mut result = None;
    let done = pump_until(Duration::from_secs(10), || {
        if let Ok(Some(r)) = rx.try_recv() {
            result = Some(r);
        }
        result.is_some()
    });
    frame.borrow_mut().animate = 0;
    let (cancelled, frames, ran) = (
        helper.join().unwrap_or(false),
        log.borrow().frames.len() - frames_before,
        ran_while_open.load(Ordering::SeqCst),
    );
    checks.check(
        "file dialog opens and cancels",
        done && cancelled && matches!(result, Some(Ok(None))),
        format!("{result:?}"),
    );
    checks.check(
        "main-thread tasks and frames run while it is up",
        ran >= 8 && frames > 30,
        format!("{ran} task(s), {frames} frame(s)"),
    );
}

pub fn refused_dialogs(checks: &mut Checks, platform: &Rc<WindowsPlatform>) {
    // SAFETY: plain query.
    let main_thread = unsafe { GetCurrentThreadId() };
    let mut paths = platform.prompt_for_paths(PathPromptOptions {
        files: true,
        directories: false,
        multiple: false,
        prompt: None,
    });
    let mut new_path = platform.prompt_for_new_path(std::path::Path::new("C:\\"), Some("x.txt"));
    let mut answers = (None, None);
    pump_until(Duration::from_secs(2), || {
        if let Ok(Some(r)) = paths.try_recv() {
            answers.0 = Some(r.is_err());
        }
        if let Ok(Some(r)) = new_path.try_recv() {
            answers.1 = Some(r.is_err());
        }
        answers.0.is_some() && answers.1.is_some()
    });
    pump_until(Duration::from_millis(500), || false);
    let shown = find_dialog(main_thread);
    checks.check(
        "off screen, both file dialogs are refused and nothing shows",
        answers == (Some(true), Some(true)) && shown.is_none(),
        format!("errors {answers:?}, dialog {shown:?}"),
    );

    // SAFETY: plain STATIC popup of ours, destroyed below.
    let stray = unsafe {
        CreateWindowExW(
            WS_EX_NOACTIVATE,
            ::windows::core::w!("STATIC"),
            ::windows::core::w!("stray"),
            WS_POPUP | WS_VISIBLE,
            100,
            100,
            300,
            200,
            None,
            None,
            None,
            None,
        )
    };
    let parked =
        stray.as_ref().is_ok_and(|&h| pump_until(Duration::from_secs(2), || off_every_monitor(rect(h))));
    let r = stray.as_ref().map(|&h| rect(h)).unwrap_or_default();
    checks.check(
        "off screen, a window that shows on a display is moved off every display",
        parked,
        format!("({},{})-({},{})", r.left, r.top, r.right, r.bottom),
    );
    if let Ok(h) = stray {
        // SAFETY: our own window, on its thread.
        let _ = unsafe { DestroyWindow(h) };
    }
}
