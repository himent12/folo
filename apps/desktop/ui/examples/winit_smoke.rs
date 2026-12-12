//! Smoke check of the winit backend off screen (`FOLO_UI_OFFSCREEN=1`).
//! `cargo run -p folo-ui --example winit_smoke --features winit,portable-text`

#[cfg(not(any(not(windows), all(feature = "winit", feature = "portable-text"))))]
fn main() {
    eprintln!("build with --features winit,portable-text");
    std::process::exit(2);
}

#[cfg(any(not(windows), all(feature = "winit", feature = "portable-text")))]
fn main() {
    smoke::main();
}

#[cfg(any(not(windows), all(feature = "winit", feature = "portable-text")))]
mod smoke {
    use folo_ui::text::portable::CosmicTextSystem;
    use folo_ui::winit::WinitPlatform;
    use folo_ui::*;
    use std::cell::{Cell, RefCell};
    use std::future::Future;
    use std::ops::Range;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    pub fn main() {
        // SAFETY: single-threaded before any other thread is spawned.
        unsafe { std::env::set_var("FOLO_UI_OFFSCREEN", "1") };
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_secs(30));
            println!("FAIL watchdog: the smoke run did not finish in 30 s");
            std::process::exit(1);
        });
        let platform =
            Rc::new(WinitPlatform::new(Arc::new(CosmicTextSystem::new())).expect("winit platform"));
        let (report, dispatcher) = (Rc::new(Report::default()), platform.dispatcher());
        let (p2, r2, d2) = (platform.clone(), report.clone(), dispatcher.clone());
        platform.run(Box::new(move || {
            spawn_main(&d2.clone(), async move {
                script(&p2, &d2, &r2).await;
                p2.quit();
            });
        }));
        std::process::exit(i32::from(report.print() != 0));
    }

    #[derive(Default)]
    struct Report(RefCell<Vec<(bool, String)>>);
    impl Report {
        fn check(&self, ok: bool, what: impl Into<String>) {
            self.0.borrow_mut().push((ok, what.into()));
        }
        fn print(&self) -> usize {
            let results = self.0.borrow();
            for (ok, what) in results.iter() {
                println!("{} {what}", if *ok { "PASS" } else { "FAIL" });
            }
            results.iter().filter(|(ok, _)| !ok).count()
        }
    }

    #[derive(Default)]
    struct Seen {
        frames: Cell<usize>,
        presented_frames: Cell<usize>,
        last_options: Cell<Option<RequestFrameOptions>>,
        resizes: RefCell<Vec<(Size<Pixels>, f32)>>,
        inputs: RefCell<Vec<PlatformInput>>,
        texts: RefCell<Vec<String>>,
        should_close: Cell<usize>,
        hit_area: Cell<Option<WindowControlArea>>,
    }

    fn spawn_main(d: &Arc<dyn PlatformDispatcher>, fut: impl Future<Output = ()> + 'static) {
        let d2 = d.clone();
        let (r, t) = async_task::spawn_local(fut, move |r| d2.dispatch_on_main_thread(r));
        r.schedule();
        t.detach();
    }

    fn spawn_bg(
        sched: impl Fn(async_task::Runnable) + Send + Sync + 'static,
        f: impl FnOnce() + Send + 'static,
    ) {
        let (r, t) = async_task::spawn(async move { f() }, sched);
        r.schedule();
        t.detach();
    }

    fn sleep(d: &Arc<dyn PlatformDispatcher>, delay: Duration) -> oneshot::Receiver<()> {
        let ((tx, rx), d2) = (oneshot::channel(), d.clone());
        spawn_bg(
            move |r| d2.dispatch_after(delay, r),
            move || {
                let _ = tx.send(());
            },
        );
        rx
    }

    fn pattern(w: u32, h: u32) -> Framebuffer {
        let mut fb = Framebuffer::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let px = if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    0x00ff_ffff
                } else {
                    pack_rgb((x % 256) as u8, (y % 256) as u8, 0x80)
                };
                fb.set_pixel(x, y, px);
            }
        }
        fb
    }

    struct Recorder(Rc<Seen>);
    #[rustfmt::skip]
    impl PlatformInputHandler for Recorder {
        fn selected_text_range(&mut self, _: bool) -> Option<UTF16Selection> { Some(UTF16Selection { range: 0..0, reversed: false }) }
        fn marked_text_range(&mut self) -> Option<Range<usize>> { None }
        fn text_for_range(&mut self, _: Range<usize>, _: &mut Option<Range<usize>>) -> Option<String> { None }
        fn replace_text_in_range(&mut self, _: Option<Range<usize>>, text: &str) { self.0.texts.borrow_mut().push(text.to_owned()); }
        fn replace_and_mark_text_in_range(&mut self, _: Option<Range<usize>>, text: &str, _: Option<Range<usize>>) { self.0.texts.borrow_mut().push(format!("marked:{text}")); }
        fn unmark_text(&mut self) {}
        fn bounds_for_range(&mut self, _: Range<usize>) -> Option<Bounds<Pixels>> { None }
        fn character_index_for_point(&mut self, _: Point<Pixels>) -> Option<usize> { None }
    }

    async fn script(platform: &Rc<WinitPlatform>, d: &Arc<dyn PlatformDispatcher>, report: &Report) {
        let title = format!("folo-ui winit smoke {}", std::process::id());
        let params = WindowParams {
            bounds: Bounds::new(point(px(100.), px(100.)), size(px(960.), px(620.))),
            titlebar: Some(TitlebarOptions {
                title: Some(title.clone().into()),
                appears_transparent: true,
                traffic_light_position: None,
            }),
            kind: WindowKind::Normal,
            is_movable: true,
            is_resizable: true,
            is_minimizable: true,
            focus: true,
            show: true,
            display_id: None,
            window_min_size: Some(size(px(400.), px(300.))),
            app_id: Some("folo-ui-smoke".into()),
        };
        let opened = Instant::now();
        let window = match platform.open_window(params) {
            Ok(w) => Rc::new(RefCell::new(w)),
            Err(e) => return report.check(false, format!("open window: {e:#}")),
        };
        let seen = Rc::new(Seen::default());
        install_callbacks(&window, &seen);
        window.borrow_mut().set_input_handler(Box::new(Recorder(seen.clone())));

        let (bounds, displays) = (window.borrow().bounds(), platform.displays());
        report.check(
            !displays.is_empty() && !displays.iter().any(|d| d.bounds().intersects(&bounds)),
            format!("window opens outside {} displays at {bounds:?}", displays.len()),
        );
        report.check(!window.borrow().is_active(), "window is not active");
        let content = window.borrow().content_size();
        report.check(content == size(px(960.), px(620.)), format!("content size {content:?} is 960x620"));
        report.check(
            platform.primary_display().map(|d| d.uuid().is_ok()) == Some(true),
            "primary display has a uuid",
        );

        wait_for(d, Duration::from_secs(3), || seen.presented_frames.get() >= 1).await;
        report.check(
            seen.presented_frames.get() >= 1,
            format!("first frame presented {:.0} ms after open", opened.elapsed().as_secs_f64() * 1e3),
        );

        let before = seen.frames.get();
        window.borrow().request_frame();
        window.borrow().request_frame();
        wait_for(d, Duration::from_secs(2), || seen.frames.get() > before).await;
        sleep(d, Duration::from_millis(150)).await.ok();
        let requested = seen.frames.get() - before;
        report.check(requested == 1, format!("two coalesced request_frame calls gave {requested} frame(s)"));
        let before = seen.frames.get();
        sleep(d, Duration::from_millis(300)).await.ok();
        report.check(seen.frames.get() == before, "no frames while nothing is requested");

        seen.resizes.borrow_mut().clear();
        let (frames_before, target) = (seen.frames.get(), size(px(800.), px(500.)));
        window.borrow_mut().resize(target);
        wait_for(d, Duration::from_secs(2), || seen.resizes.borrow().iter().any(|(s, _)| *s == target)).await;
        let resized = seen.resizes.borrow().clone();
        report.check(resized.iter().any(|(s, _)| *s == target), format!("resize callback got {resized:?}"));
        report.check(seen.frames.get() > frames_before, "the resize drew a frame");
        let opts = seen.last_options.get();
        report.check(
            opts.is_some_and(|o| o.require_presentation),
            format!("resize requires presentation ({opts:?})"),
        );

        let scale = window.borrow().scale_factor();
        let target = size(px(1920. / scale), px(1200. / scale));
        window.borrow_mut().resize(target);
        wait_for(d, Duration::from_secs(2), || seen.resizes.borrow().iter().any(|(s, _)| *s == target)).await;
        let (mut frame, mut full_ms, mut rect_ms) = (pattern(1920, 1200), f64::MAX, f64::MAX);
        let whole = [Bounds::new(
            point(DevicePixels(0), DevicePixels(0)),
            size(DevicePixels(1920), DevicePixels(1200)),
        )];
        for _ in 0..5 {
            window.borrow_mut().present(&frame, &whole);
            let t = Instant::now();
            window.borrow_mut().present(&frame, &whole);
            full_ms = full_ms.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let dmg = [Bounds::new(
            point(DevicePixels(10), DevicePixels(10)),
            size(DevicePixels(64), DevicePixels(64)),
        )];
        for round in 0..5u32 {
            for x in 10..74 {
                for y in 10..74 {
                    frame.set_pixel(x, y, 0x00ff_0000 + round);
                }
            }
            let t = Instant::now();
            window.borrow_mut().present(&frame, &dmg);
            rect_ms = rect_ms.min(t.elapsed().as_secs_f64() * 1e3);
        }
        report.check(
            true,
            format!("present: full 1920x1200 {full_ms:.2} ms, 64x64 {rect_ms:.3} ms (best of 5)"),
        );

        dispatcher_jobs(d, report).await;

        #[cfg(windows)]
        {
            posted_input::run(&title, &window, &seen, d, report).await;
            let cpu0 = posted_input::process_cpu();
            sleep(d, Duration::from_secs(2)).await.ok();
            let cpu = posted_input::process_cpu() - cpu0;
            report.check(
                cpu < Duration::from_millis(40),
                format!("idle: {:.1} ms CPU over 2 s", cpu.as_secs_f64() * 1e3),
            );
        }
        #[cfg(not(windows))]
        report.check(true, "posted input: Windows only");

        drop(window);
    }

    fn install_callbacks(window: &Rc<RefCell<Box<dyn PlatformWindow>>>, seen: &Rc<Seen>) {
        let w = window.borrow();
        let (s, weak) = (seen.clone(), Rc::downgrade(window));
        w.on_request_frame(Box::new(move |options| {
            s.frames.set(s.frames.get() + 1);
            s.last_options.set(Some(options));
            let Some(window) = weak.upgrade() else { return };
            let Ok(mut window) = window.try_borrow_mut() else { return };
            let (scale, content) = (window.scale_factor(), window.content_size());
            window.present(
                &pattern(
                    (f32::from(content.width) * scale).round() as u32,
                    (f32::from(content.height) * scale).round() as u32,
                ),
                &[],
            );
            s.presented_frames.set(s.presented_frames.get() + 1);
        }));
        let (s1, s2, s3, s4) = (seen.clone(), seen.clone(), seen.clone(), seen.clone());
        w.on_resize(Box::new(move |sz, sc| s1.resizes.borrow_mut().push((sz, sc))));
        w.on_input(Box::new(move |input| {
            s2.inputs.borrow_mut().push(input);
            DispatchEventResult { propagate: true, default_prevented: false }
        }));
        w.on_should_close(Box::new(move || {
            s3.should_close.set(s3.should_close.get() + 1);
            false
        }));
        w.on_hit_test_window_control(Box::new(move || s4.hit_area.get()));
    }

    async fn wait_for(d: &Arc<dyn PlatformDispatcher>, limit: Duration, done: impl Fn() -> bool) {
        let deadline = Instant::now() + limit;
        while !done() && Instant::now() < deadline {
            sleep(d, Duration::from_millis(10)).await.ok();
        }
    }

    async fn dispatcher_jobs(d: &Arc<dyn PlatformDispatcher>, report: &Report) {
        let done = Arc::new(AtomicUsize::new(0));
        for _ in 0..1000 {
            let (d, done) = (d.clone(), done.clone());
            spawn_bg(
                move |r| d.dispatch(r),
                move || {
                    done.fetch_add(1, Ordering::SeqCst);
                },
            );
        }
        wait_for(d, Duration::from_secs(5), || done.load(Ordering::SeqCst) == 1000).await;
        report.check(done.load(Ordering::SeqCst) == 1000, "1000 background jobs ran");

        let order = Rc::new(RefCell::new(Vec::new()));
        for i in 0..20 {
            let (order, d2) = (order.clone(), d.clone());
            spawn_main(d, async move {
                assert!(d2.is_main_thread());
                order.borrow_mut().push(i);
            });
        }
        wait_for(d, Duration::from_secs(2), || order.borrow().len() == 20).await;
        report.check(
            *order.borrow() == (0..20).collect::<Vec<_>>(),
            "20 main-thread jobs ran in order on the main thread",
        );

        let (fired, start) = (Arc::new(parking_lot::Mutex::new(Vec::new())), Instant::now());
        for (i, ms) in [(0u32, 90u64), (1, 30), (2, 60)] {
            let (d, fired) = (d.clone(), fired.clone());
            spawn_bg(
                move |r| d.dispatch_after(Duration::from_millis(ms), r),
                move || fired.lock().push((i, start.elapsed())),
            );
        }
        wait_for(d, Duration::from_secs(2), || fired.lock().len() == 3).await;
        let fired = fired.lock().clone();
        let order: Vec<u32> = fired.iter().map(|f| f.0).collect();
        let on_time = fired.iter().all(|(i, at)| *at >= Duration::from_millis([90, 30, 60][*i as usize]));
        report.check(order == [1, 2, 0] && on_time, format!("timers fired in order {order:?}, none early"));
    }

    #[cfg(windows)]
    mod posted_input {
        use super::*;
        use ::windows::Win32::Foundation::{FILETIME, HWND, LPARAM, WPARAM};
        use ::windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        use ::windows::Win32::UI::WindowsAndMessaging::{
            FindWindowW, PostMessageW, WM_CHAR, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN, WM_LBUTTONUP,
            WM_MOUSEMOVE, WM_MOUSEWHEEL,
        };
        use ::windows::core::HSTRING;

        pub fn process_cpu() -> Duration {
            let (mut c, mut e, mut k, mut u) = Default::default();
            // SAFETY: pseudo handle of this process + valid local out pointers.
            unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) }
                .expect("GetProcessTimes");
            let ticks = |t: FILETIME| (t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64;
            Duration::from_nanos((ticks(k) + ticks(u)) * 100)
        }

        fn post(hwnd: HWND, msg: u32, w: usize, l: isize) {
            // SAFETY: posting plain values to a window on this thread.
            let _ = unsafe { PostMessageW(Some(hwnd), msg, WPARAM(w), LPARAM(l)) };
        }

        fn xy(x: i32, y: i32) -> isize {
            ((y as u32 as isize) << 16) | (x as u16 as isize)
        }

        fn key(hwnd: HWND, vk: usize, scan: isize, extended: bool, ch: Option<char>) {
            let l = 1 | (scan << 16) | if extended { 1 << 24 } else { 0 };
            post(hwnd, WM_KEYDOWN, vk, l);
            if let Some(ch) = ch {
                post(hwnd, WM_CHAR, ch as usize, l);
            }
            post(hwnd, WM_KEYUP, vk, l | (1 << 30) | (1 << 31));
        }

        pub async fn run(
            title: &str,
            window: &Rc<RefCell<Box<dyn PlatformWindow>>>,
            seen: &Rc<Seen>,
            d: &Arc<dyn PlatformDispatcher>,
            report: &Report,
        ) {
            // SAFETY: lookup by title for this process's window.
            let Ok(hwnd) = (unsafe { FindWindowW(None, &HSTRING::from(title)) }) else {
                return report.check(false, "posted input: window not found by title");
            };
            let scale = window.borrow().scale_factor();
            seen.inputs.borrow_mut().clear();

            post(hwnd, WM_MOUSEMOVE, 0, xy(120, 60));
            post(hwnd, WM_MOUSEWHEEL, 120usize << 16, xy(0, 0));
            seen.hit_area.set(Some(WindowControlArea::Close));
            for _ in 0..2 {
                post(hwnd, WM_LBUTTONDOWN, 1, xy(120, 60));
                post(hwnd, WM_LBUTTONUP, 0, xy(120, 60));
            }
            wait_for(d, Duration::from_secs(2), || seen.should_close.get() >= 2).await;
            seen.hit_area.set(None);
            let inputs = seen.inputs.borrow().clone();
            let want = point(px(120. / scale), px(60. / scale));
            let moved = inputs.iter().any(|i| matches!(i, PlatformInput::MouseMove(m) if (m.position - want).x.abs() < px(0.01) && (m.position - want).y.abs() < px(0.01)));
            report.check(moved, format!("posted WM_MOUSEMOVE at {want:?} (scale {scale})"));
            let wheel = inputs.iter().find_map(|i| match i {
                PlatformInput::ScrollWheel(w) => Some(w.delta),
                _ => None,
            });
            report.check(
                matches!(wheel, Some(ScrollDelta::Lines(p)) if p.y == 3.0),
                format!("one wheel notch is 3 lines ({wheel:?})"),
            );
            let counts: Vec<_> = inputs
                .iter()
                .filter_map(|i| match i {
                    PlatformInput::MouseDown(d) if d.button == MouseButton::Left => Some(d.click_count),
                    _ => None,
                })
                .collect();
            report.check(counts == [1, 2], format!("left click counts {counts:?}"));
            report.check(
                seen.should_close.get() == 2,
                format!("Close asked should_close {} times", seen.should_close.get()),
            );
            report.check(
                inputs.iter().filter(|i| matches!(i, PlatformInput::MouseUp(_))).count() == 2,
                "presses and releases reached app",
            );
            report.check(
                !inputs.iter().any(|i| matches!(i, PlatformInput::FileDrop(FileDropEvent::Pending { .. }))),
                "no stray file-drop events",
            );

            seen.inputs.borrow_mut().clear();
            seen.texts.borrow_mut().clear();
            for (vk, scan, ext, ch) in [
                (0x41, 0x1E, false, Some('a')),
                (0x0D, 0x1C, false, Some('\r')),
                (0x7A, 0x57, false, None),
                (0x25, 0x4B, true, None),
            ] {
                key(hwnd, vk, scan, ext, ch);
            }
            wait_for(d, Duration::from_secs(2), || {
                seen.inputs.borrow().iter().filter(|i| matches!(i, PlatformInput::KeyDown(_))).count() >= 4
            })
            .await;
            let downs: Vec<_> = seen
                .inputs
                .borrow()
                .iter()
                .filter_map(|i| match i {
                    PlatformInput::KeyDown(KeyDownEvent { keystroke, .. }) => {
                        Some((keystroke.unparse(), keystroke.key_char.clone()))
                    }
                    _ => None,
                })
                .collect();
            let want = vec![
                ("a".into(), Some("a".into())),
                ("enter".into(), None),
                ("f11".into(), None),
                ("left".into(), None),
            ];
            report.check(downs == want, format!("posted keys gave {downs:?}"));
            let texts = seen.texts.borrow().clone();
            report.check(texts == ["a"], format!("only \"a\" typed ({texts:?})"));
        }
    }
}
