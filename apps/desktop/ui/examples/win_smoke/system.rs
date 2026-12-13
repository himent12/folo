//! Dispatcher, idleness, and present timings.

use crate::common::*;
use ::windows::Win32::Foundation::*;
use ::windows::Win32::Graphics::Gdi::*;
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::BOOL;
use folo_ui::windows::{WindowsPlatform, WindowsWindow, process_cpu_time};
use folo_ui::*;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryProcessCycleTime(process: HANDLE, cycles: *mut u64) -> BOOL;
    fn GetCurrentProcess() -> HANDLE;
}

fn cycles() -> u64 {
    let mut c = 0u64;
    // SAFETY: current-process pseudo handle + valid out pointer.
    let _ = unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut c) };
    c
}

pub fn dispatcher(checks: &mut Checks, platform: &Rc<WindowsPlatform>) {
    let d = platform.dispatcher();
    let (done, start) = (Arc::new(AtomicUsize::new(0)), Instant::now());
    for _ in 0..1000 {
        let (done, dd) = (done.clone(), d.clone());
        spawn_detached(
            move |r| dd.dispatch(r),
            move || {
                done.fetch_add(1, Ordering::SeqCst);
            },
        );
    }
    let ok = pump_until(Duration::from_secs(30), || done.load(Ordering::SeqCst) == 1000);
    checks.check(
        "1000 background jobs run",
        ok,
        format!(
            "{:.1} ms, {} pool thread(s)",
            start.elapsed().as_secs_f64() * 1000.,
            platform.windows_dispatcher().pool_threads()
        ),
    );

    let order = Rc::new(RefCell::new(Vec::new()));
    for i in 0..100 {
        let (order, dd) = (order.clone(), d.clone());
        let (r, t) = async_task::spawn_local(async move { order.borrow_mut().push(i) }, move |r| {
            dd.dispatch_on_main_thread(r)
        });
        t.detach();
        r.schedule();
    }
    let ok = pump_until(Duration::from_secs(30), || order.borrow().len() == 100);
    checks.check(
        "main-thread jobs run in order on the main thread",
        ok && *order.borrow() == (0..100).collect::<Vec<_>>() && d.is_main_thread(),
        "",
    );

    let from_bg = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let (dd, fb) = (d.clone(), from_bg.clone());
    std::thread::spawn(move || {
        for i in 0..100 {
            let (fb, d2, main) = (fb.clone(), dd.clone(), dd.clone());
            spawn_detached(
                move |r| d2.dispatch_on_main_thread(r),
                move || fb.lock().push((i, main.is_main_thread())),
            );
        }
    })
    .join()
    .unwrap();
    let ok = pump_until(Duration::from_secs(30), || from_bg.lock().len() == 100);
    let v = from_bg.lock().clone();
    checks.check(
        "main-thread jobs from a background thread run in order there",
        ok && v.iter().enumerate().all(|(i, &(j, m))| i == j && m),
        "",
    );

    let (fired, start) = (Arc::new(parking_lot::Mutex::new(Vec::new())), Instant::now());
    for (i, ms) in [(0, 45u64), (1, 15), (2, 30), (3, 60)] {
        let (fired, dd) = (fired.clone(), d.clone());
        spawn_detached(
            move |r| dd.dispatch_after(Duration::from_millis(ms), r),
            move || fired.lock().push((i, start.elapsed())),
        );
    }
    let ok = pump_until(Duration::from_secs(30), || fired.lock().len() == 4);
    let v = fired.lock().clone();
    let late = v.iter().all(|(i, t)| *t >= Duration::from_millis([45u64, 15, 30, 60][*i as usize]));
    checks.check("timers fire, not early", ok && late, format!("{v:?}"));
}

pub fn idle(checks: &mut Checks, log: &Rc<RefCell<Log>>) {
    pump_until(Duration::from_millis(300), || false);
    let (frames0, cpu0, cycles0, t0, mut messages) =
        (log.borrow().frames.len(), process_cpu_time(), cycles(), Instant::now(), 0usize);
    while t0.elapsed() < Duration::from_secs(5) {
        let left = Duration::from_secs(5).saturating_sub(t0.elapsed());
        // SAFETY: waiting on this thread's queue.
        unsafe { MsgWaitForMultipleObjects(None, false, left.as_millis() as u32, QS_ALLINPUT) };
        let mut msg = MSG::default();
        // SAFETY: standard peek/dispatch on this thread.
        unsafe {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                messages += 1;
                DispatchMessageW(&msg);
            }
        }
    }
    let (cpu, cyc, frames) =
        (process_cpu_time() - cpu0, cycles() - cycles0, log.borrow().frames.len() - frames0);
    checks.check(
        "idle window is idle (5 s, no input)",
        cpu < Duration::from_millis(20) && frames == 0,
        format!(
            "CPU {:.2} ms, {:.2} M cycles over {:.1} s, {messages} msg(s), {frames} frame(s)",
            cpu.as_secs_f64() * 1000.,
            cyc as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        ),
    );
}

fn set_dibits_ms(hwnd: HWND, fb: &Framebuffer, n: usize) -> f64 {
    let info = top_down_bmi(fb.width as i32, fb.height as i32);
    // SAFETY: window's own DC; header describes `fb` exactly.
    let mut v: Vec<f64> = (0..n)
        .map(|_| unsafe {
            let dc = GetDC(Some(hwnd));
            let t = Instant::now();
            SetDIBitsToDevice(
                dc,
                0,
                0,
                fb.width,
                fb.height,
                0,
                0,
                0,
                fb.height,
                fb.pixels.as_ptr() as *const _,
                &info,
                DIB_RGB_COLORS,
            );
            let _ = GdiFlush();
            let ms = t.elapsed().as_secs_f64() * 1000.;
            ReleaseDC(Some(hwnd), dc);
            ms
        })
        .collect();
    median(&mut v)
}

pub fn timings(
    checks: &mut Checks,
    hwnd: HWND,
    window: &Rc<RefCell<WindowsWindow>>,
    frame: &Rc<RefCell<Frame>>,
    onscreen: bool,
) {
    let r0 = rect(hwnd);
    let (bw, bh) = {
        let (cw, ch) = client_size(hwnd);
        (r0.right - r0.left - cw, r0.bottom - r0.top - ch)
    };
    let mut lines = Vec::new();
    for (w, h) in [(1920, 1200), (3840, 2160)] {
        resize_noactivate(hwnd, w + bw, h + bh);
        pump();
        let (cw, ch) = client_size(hwnd);
        let mut fb = Framebuffer::new(cw as u32, ch as u32);
        pattern(&mut fb, 7);
        let (full, small) = ([drect(0, 0, cw, ch)], [drect(200, 200, 64, 64)]);
        let time = |damage: &[Bounds<DevicePixels>], n: usize| {
            let mut v: Vec<f64> = (0..n)
                .map(|_| {
                    let t = Instant::now();
                    window.borrow_mut().present(&fb, damage);
                    // SAFETY: no arguments.
                    let _ = unsafe { GdiFlush() };
                    t.elapsed().as_secs_f64() * 1000.
                })
                .collect();
            median(&mut v)
        };
        time(&full, 3);
        let (mut full_ms, mut direct_ms) = (Vec::new(), Vec::new());
        for _ in 0..10 {
            full_ms.push(time(&full, 5));
            direct_ms.push(set_dibits_ms(hwnd, &fb, 5));
        }
        let (full_ms, direct_ms, small_ms) =
            (median(&mut full_ms), median(&mut direct_ms), time(&small, 200));
        frame.borrow_mut().buffer = fb.clone();
        let mut shot = print_client(hwnd, cw, ch);
        let mut diff = mismatch(&shot, &fb);
        if !diff.is_empty() {
            let first = diff;
            shot = print_client(hwnd, cw, ch);
            diff = format!(
                " (first{first}; second{})",
                if shot == fb.pixels { " equal".into() } else { mismatch(&shot, &fb) }
            );
        }
        let whole = shot == fb.pixels || (onscreen && w > 1920);
        checks.check(
            &format!("present {cw}x{ch} matches PrintWindow"),
            whole && cw == w && ch == h,
            format!("client {cw}x{ch}{diff}"),
        );
        lines.push(format!("present {cw}x{ch} full: {full_ms:.3} ms, 64x64: {small_ms:.4} ms (median); SetDIBitsToDevice: {direct_ms:.3} ms"));
    }
    for l in lines {
        println!("      {l}");
    }
    resize_noactivate(hwnd, r0.right - r0.left, r0.bottom - r0.top);
    frame.borrow_mut().buffer = Framebuffer::default();
    pump();
}
