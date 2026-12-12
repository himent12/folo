//! Real-window check of the Win32 backend off screen (`FOLO_UI_OFFSCREEN=1`).
//!   cargo run -p folo-ui --release --example win_smoke [-- --quick | --dialog | --offscreen-dialog | --onscreen-timings]

#[cfg(not(windows))]
fn main() {
    eprintln!("win_smoke runs on Windows only");
}

#[cfg(windows)]
mod common;
#[cfg(windows)]
mod dialog;
#[cfg(windows)]
mod input;
#[cfg(windows)]
mod system;
#[cfg(windows)]
mod window;

#[cfg(windows)]
use ::windows::Win32::UI::WindowsAndMessaging::*;
#[cfg(windows)]
use common::*;
#[cfg(windows)]
use folo_ui::windows::{WindowsPlatform, WindowsWindow, ms_since_process_start};
#[cfg(windows)]
use folo_ui::*;
#[cfg(windows)]
use std::cell::{Cell, RefCell};
#[cfg(windows)]
use std::rc::Rc;
#[cfg(windows)]
use std::sync::Arc;
#[cfg(windows)]
use std::time::{Duration, Instant};

#[cfg(windows)]
fn main() {
    let has = |flag: &str| std::env::args().any(|a| a == flag);
    let (quick, onscreen, dialog_only, offscreen_dialog) =
        (has("--quick"), has("--onscreen-timings"), has("--dialog"), has("--offscreen-dialog"));
    if (onscreen || dialog_only || offscreen_dialog)
        && std::env::var_os("FOLO_SMOKE_SANDBOX").is_none_or(|v| v != "1")
    {
        eprintln!(
            "--onscreen-timings, --dialog and --offscreen-dialog show windows: run them on a private desktop with FOLO_SMOKE_SANDBOX=1"
        );
        std::process::exit(2);
    }
    if !onscreen && !dialog_only {
        // SAFETY: set before any other thread exists; the backend reads it once.
        unsafe { std::env::set_var("FOLO_UI_OFFSCREEN", "1") };
    }
    let started_ms = ms_since_process_start();
    let platform = Rc::new(WindowsPlatform::new(Arc::new(NoText)).expect("platform"));
    let (checks, quit_ran) = (Rc::new(RefCell::new(Checks { fails: 0 })), Rc::new(Cell::new(false)));
    let qr = quit_ran.clone();
    platform.on_quit(Box::new(move || qr.set(true)));
    let (p, c) = (platform.clone(), checks.clone());
    platform.run(Box::new(move || {
        run_checks(&p, &mut c.borrow_mut(), (quick, onscreen, dialog_only, offscreen_dialog), started_ms)
    }));
    let mut ch = checks.borrow_mut();
    ch.check("run returned after the last window closed; on_quit ran", quit_ran.get(), "");
    let fails = ch.fails;
    drop((ch, platform));
    println!("{}", if fails == 0 { "all checks passed".into() } else { format!("{fails} check(s) failed") });
    std::process::exit(i32::from(fails != 0));
}

#[cfg(windows)]
fn run_checks(
    platform: &Rc<WindowsPlatform>,
    checks: &mut Checks,
    (quick, onscreen, dialog_only, offscreen_dialog): (bool, bool, bool, bool),
    started_ms: f64,
) {
    let (fg0, log, primary) =
        (foreground(), Rc::new(RefCell::new(Log::default())), platform.primary_display().expect("display"));
    let params = WindowParams {
        bounds: Bounds::new(primary.bounds().origin + point(px(100.), px(100.)), size(px(960.), px(620.))),
        titlebar: Some(TitlebarOptions {
            title: Some("win_smoke".into()),
            appears_transparent: true,
            traffic_light_position: None,
        }),
        kind: WindowKind::Normal,
        is_movable: true,
        is_resizable: true,
        is_minimizable: true,
        focus: false,
        show: true,
        display_id: Some(primary.id()),
        window_min_size: Some(size(px(320.), px(200.))),
        app_id: None,
    };
    let window: Rc<RefCell<WindowsWindow>> =
        Rc::new(RefCell::new(platform.open_windows_window(params).expect("window")));
    let (hwnd, scale) = (window.borrow().hwnd(), window.borrow().scale_factor());
    let frame =
        Rc::new(RefCell::new(Frame { buffer: Framebuffer::default(), seed: 1, animate: 0, damage: None }));
    let first_present_ms = Rc::new(Cell::new(f64::NAN));
    {
        let w = window.borrow();
        let (log2, frame2, win2, first) =
            (log.clone(), frame.clone(), Rc::downgrade(&window), first_present_ms.clone());
        w.on_request_frame(Box::new(move |options| {
            let mut l = log2.borrow_mut();
            l.frames.push((Instant::now(), options));
            if l.in_resize {
                l.frame_inside_resize += 1;
            }
            drop(l);
            let Some(win) = win2.upgrade() else { return };
            let (mut f, (cw, ch)) = (frame2.borrow_mut(), client_size(hwnd));
            if f.buffer.width != cw as u32 || f.buffer.height != ch as u32 {
                f.buffer.resize(cw as u32, ch as u32);
                let seed = f.seed;
                pattern(&mut f.buffer, seed);
            }
            let damage = f.damage.take().map(|d| [d]).unwrap_or([drect(0, 0, cw, ch)]);
            win.borrow_mut().present(&f.buffer, &damage);
            if first.get().is_nan() {
                first.set(ms_since_process_start());
            }
            if f.animate > 0 {
                f.animate -= 1;
                win.borrow().request_frame();
            }
        }));
        let (l1, l2, l3, l4) = (log.clone(), log.clone(), log.clone(), log.clone());
        w.on_input(Box::new(move |input| {
            let handled = matches!(&input, PlatformInput::KeyDown(k) if k.keystroke.key == "k" && k.keystroke.modifiers.control);
            l1.borrow_mut().inputs.push(input);
            DispatchEventResult { propagate: !handled, default_prevented: false }
        }));
        w.on_resize(Box::new(move |s, f| {
            let mut l = l2.borrow_mut();
            l.resizes.push((s, f));
            l.in_resize = true;
        }));
        w.on_hover_status_change(Box::new(move |h| l3.borrow_mut().hover.push(h)));
        w.on_hit_test_window_control(Box::new(move || {
            let p = l4.borrow().inputs.iter().rev().find_map(|i| match i {
                PlatformInput::MouseMove(m) => Some(m.position),
                _ => None,
            })?;
            match (p.x / px(1.), p.y / px(1.)) {
                (_, y) if !(4. ..40.).contains(&y) => None,
                (x, _) if (800. ..860.).contains(&x) => Some(WindowControlArea::Min),
                (x, _) if (860. ..920.).contains(&x) => Some(WindowControlArea::Max),
                (x, _) if x >= 920. => Some(WindowControlArea::Close),
                _ => Some(WindowControlArea::Drag),
            }
        }));
        w.on_should_close(Box::new(|| true));
    }
    window.borrow_mut().set_input_handler(Box::new(Handler(log.clone())));

    let presented = pump_until(Duration::from_secs(30), || !first_present_ms.get().is_nan());
    checks.check(
        "first frame presented",
        presented,
        format!(
            "{:.1} ms ({:.1} ms after main)",
            first_present_ms.get(),
            first_present_ms.get() - started_ms
        ),
    );
    if dialog_only {
        dialog::dialog(checks, platform, &window, &log, &frame);
        return post(hwnd, WM_CLOSE, 0, 0);
    }
    if offscreen_dialog {
        dialog::refused_dialogs(checks, platform);
        return post(hwnd, WM_CLOSE, 0, 0);
    }
    if onscreen {
        system::timings(checks, hwnd, &window, &frame, true);
        return post(hwnd, WM_CLOSE, 0, 0);
    }

    let r = rect(hwnd);
    checks.check(
        "window is outside every monitor",
        off_every_monitor(r),
        format!("({}, {}) - ({}, {})", r.left, r.top, r.right, r.bottom),
    );
    let (cw, ch) = client_size(hwnd);
    checks.check(
        "client area is 960x620 logical",
        cw == (960. * scale).round() as i32 && ch == (620. * scale).round() as i32,
        format!("{cw}x{ch} at {scale}"),
    );
    checks.check(
        "not activated, foreground unchanged",
        foreground() == fg0 && !window.borrow().is_active(),
        "",
    );
    let wb = window.borrow().window_bounds();
    checks.check(
        "window_bounds is the requested place",
        wb == WindowBounds::Windowed(wb.get_bounds())
            && (wb.get_bounds().size.width / px(1.) - 960.).abs() < 0.01,
        format!("{wb:?}"),
    );

    let shot = print_client(hwnd, cw, ch);
    checks.check(
        "PrintWindow(3) of the client equals the presented frame",
        shot == frame.borrow().buffer.pixels,
        format!("{} px{}", shot.len(), mismatch(&shot, &frame.borrow().buffer)),
    );
    {
        let mut f = frame.borrow_mut();
        f.seed = 99;
        let mut next = f.buffer.clone();
        pattern(&mut next, 99);
        for y in 64..128 {
            for x in 128..192 {
                let v = next.pixel(x, y);
                f.buffer.set_pixel(x, y, v);
            }
        }
        f.damage = Some(drect(128, 64, 64, 64));
    }
    window.borrow().request_frame();
    let n = log.borrow().frames.len();
    pump_until(Duration::from_secs(30), || log.borrow().frames.len() > n);
    checks.check(
        "a 64x64 damage present shows up, the rest is kept",
        print_client(hwnd, cw, ch) == frame.borrow().buffer.pixels,
        "",
    );

    input::hit_tests(checks, hwnd, scale, &log);
    input::mouse(checks, hwnd, scale, &log);
    input::keys(checks, hwnd, &log);
    window::resize(checks, hwnd, scale, &log, &window);
    window::modes(checks, hwnd, &window, &log, fg0);
    window::pacing(checks, &window, &log, &frame);
    system::dispatcher(checks, platform);
    if !quick {
        system::idle(checks, &log);
    }
    system::timings(checks, hwnd, &window, &frame, false);
    checks.check(
        "still not activated, foreground unchanged",
        foreground() == fg0,
        format!("{:?} (was {fg0:?})", foreground()),
    );
    post(hwnd, WM_CLOSE, 0, 0);
}
