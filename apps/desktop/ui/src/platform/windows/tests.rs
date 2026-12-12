//! Win32 backend tests on hidden real windows driven by posted/sent messages on the test thread.

mod accessibility;

use super::WindowsPlatform;
use super::util::{client_rect, logical_point, window_rect};
use crate::*;
use ::windows::Win32::Foundation::*;
use ::windows::Win32::UI::Input::KeyboardAndMouse::*;
use ::windows::Win32::UI::WindowsAndMessaging::*;
use ::windows::core::w;
use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

crate::actions!(win32_tests, [Handled]);

fn platform() -> Rc<WindowsPlatform> {
    Rc::new(WindowsPlatform::new(Arc::new(FixedTextSystem::new())).expect("Win32 platform"))
}

fn bounds() -> Bounds<Pixels> {
    Bounds::new(point(px(0.), px(0.)), size(px(300.), px(200.)))
}

fn hidden_params() -> WindowParams {
    WindowParams {
        bounds: bounds(),
        titlebar: None,
        kind: WindowKind::Normal,
        is_movable: true,
        is_resizable: true,
        is_minimizable: true,
        focus: false,
        show: false,
        display_id: None,
        window_min_size: None,
        app_id: None,
    }
}

fn open_app<V: Render + 'static>(
    platform: &Rc<WindowsPlatform>,
    build: impl FnOnce(&mut Window, &mut App) -> Entity<V>,
) -> (Rc<AppCell>, WindowHandle<V>, HWND) {
    let app = App::new_app(platform.clone(), Arc::new(()));
    let opts = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds())),
        focus: false,
        show: false,
        ..Default::default()
    };
    let handle = app.update(|cx| cx.open_window(opts, build)).unwrap();
    app.update(|cx| cx.update_window(handle.into(), |_, w, cx| w.draw(cx))).unwrap();
    (app, handle, platform.window_handles()[0])
}

fn lparam_xy(x: i32, y: i32) -> isize {
    ((y as isize) << 16) | (x as isize & 0xFFFF)
}

fn set_keys(down: &[VIRTUAL_KEY], toggled: &[VIRTUAL_KEY]) {
    let mut state = [0u8; 256];
    for k in down {
        state[k.0 as usize] |= 0x80;
    }
    for k in toggled {
        state[k.0 as usize] |= 0x01;
    }
    // SAFETY: 256-byte keyboard state for this thread.
    unsafe { SetKeyboardState(&state).expect("SetKeyboardState") };
}

fn send(hwnd: HWND, msg: u32, wparam: usize, lparam: isize) {
    // SAFETY: message to our own window on its thread.
    unsafe { SendMessageW(hwnd, msg, Some(WPARAM(wparam)), Some(LPARAM(lparam))) };
}

fn post(hwnd: HWND, msg: u32, wparam: usize, lparam: isize) {
    // SAFETY: message posted to our own window.
    unsafe { PostMessageW(Some(hwnd), msg, WPARAM(wparam), LPARAM(lparam)).expect("PostMessageW") };
}

fn pump() {
    let mut msg = MSG::default();
    // SAFETY: non-blocking dispatch loop on this thread's queue.
    unsafe {
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            DispatchMessageW(&msg);
        }
    }
}

fn press(hwnd: HWND, vk: VIRTUAL_KEY, down: &[VIRTUAL_KEY], toggled: &[VIRTUAL_KEY]) {
    // SAFETY: plain layout query.
    let scan = (unsafe { MapVirtualKeyW(vk.0 as u32, MAPVK_VK_TO_VSC) } as isize) << 16;
    set_keys(down, toggled);
    send(hwnd, WM_KEYDOWN, vk.0 as usize, 1 | scan);
    pump();
    send(hwnd, WM_KEYUP, vk.0 as usize, 1 | scan | (1 << 30) | (1 << 31));
    pump();
    set_keys(&[], &[]);
}

fn destroy(hwnd: HWND) {
    // SAFETY: destroying our own window on its thread.
    let _ = unsafe { DestroyWindow(hwnd) };
    pump();
}

#[test]
fn dpi_change_and_hidden_window_size() {
    let platform = platform();
    let window = platform.open_windows_window(hidden_params()).unwrap();
    let hwnd = window.hwnd();
    let resizes: Rc<RefCell<Vec<f32>>> = Rc::default();
    let r2 = resizes.clone();
    window.on_resize(Box::new(move |_, s| r2.borrow_mut().push(s)));
    let new_dpi = if window.scale_factor() == 2.0 { 144 } else { 192 };
    let rect = window_rect(hwnd);
    window.0.handle_dpi_changed(
        hwnd,
        WPARAM(new_dpi | (new_dpi << 16)),
        LPARAM(&rect as *const RECT as isize),
    );
    let scale = new_dpi as f32 / 96.;
    assert_eq!((window.scale_factor(), resizes.borrow().last().copied()), (scale, Some(scale)));
    destroy(hwnd);

    for appears_transparent in [false, true] {
        let tb = TitlebarOptions { title: None, appears_transparent, traffic_light_position: None };
        let w = platform.open_windows_window(WindowParams { titlebar: Some(tb), ..hidden_params() }).unwrap();
        let (hwnd, scale, content) = (w.hwnd(), w.scale_factor(), w.content_size());
        let client = client_rect(hwnd);
        assert!(client.right > 0 && client.bottom > 0);
        assert_eq!(
            ((content.width.0 * scale).round() as i32, (content.height.0 * scale).round() as i32),
            (client.right, client.bottom),
        );
        destroy(hwnd);
    }
}

#[test]
fn losing_capture_or_activation_releases_pressed_buttons_and_clamps_position() {
    let platform = platform();
    let window = platform.open_windows_window(hidden_params()).unwrap();
    let (hwnd, scale, client) = (window.hwnd(), window.scale_factor(), client_rect(window.hwnd()));
    let seen: Rc<RefCell<Vec<String>>> = Rc::default();
    let ups: Rc<RefCell<Vec<Point<Pixels>>>> = Rc::default();
    let (s2, u2) = (seen.clone(), ups.clone());
    window.on_input(Box::new(move |input| {
        match input {
            PlatformInput::MouseDown(e) => s2.borrow_mut().push(format!("down {:?}", e.button)),
            PlatformInput::MouseUp(e) => {
                s2.borrow_mut().push(format!("up {:?}", e.button));
                u2.borrow_mut().push(e.position);
            }
            _ => {}
        }
        DispatchEventResult::default()
    }));
    let take = || std::mem::take(&mut *seen.borrow_mut());
    // SAFETY: plain query.
    let captured = || unsafe { GetCapture() == hwnd };
    let at = lparam_xy(10, 10);

    send(hwnd, WM_LBUTTONDOWN, 0, at);
    assert!(captured());
    send(hwnd, WM_LBUTTONUP, 0, at);
    assert!(!captured() && take() == ["down Left", "up Left"]);

    send(hwnd, WM_LBUTTONDOWN, 0, at);
    // SAFETY: ending this thread's capture.
    unsafe { ReleaseCapture().unwrap() };
    assert_eq!(take(), ["down Left", "up Left"]);
    send(hwnd, WM_LBUTTONUP, 0, at);
    assert_eq!(take(), ["up Left"]);

    send(hwnd, WM_LBUTTONDOWN, 0, at);
    send(hwnd, WM_RBUTTONDOWN, 0, at);
    send(hwnd, WM_LBUTTONUP, 0, at);
    assert!(captured());
    send(hwnd, WM_CANCELMODE, 0, 0);
    assert!(!captured() && take() == ["down Left", "down Right", "up Left", "up Right"]);

    send(hwnd, WM_LBUTTONDOWN, 0, at);
    send(hwnd, WM_ACTIVATE, WA_INACTIVE as usize, 0);
    pump();
    assert_eq!(take(), ["down Left", "up Left"]);

    ups.borrow_mut().clear();
    let inside = POINT { x: client.right / 2, y: client.bottom / 2 };
    let outside = POINT { x: client.right + 25, y: client.bottom + 15 };
    let clamped = logical_point((client.left - 1) as f32, (client.top - 1) as f32, scale);
    for (cursor, want) in [
        (inside, clamped),
        (POINT { x: client.right, y: client.bottom }, clamped),
        (outside, logical_point(outside.x as f32, outside.y as f32, scale)),
    ] {
        platform.set_test_client_cursor(Some(cursor));
        send(hwnd, WM_LBUTTONDOWN, 0, lparam_xy(inside.x, inside.y));
        send(hwnd, WM_CANCELMODE, 0, 0);
        assert_eq!(std::mem::take(&mut *ups.borrow_mut()), vec![want]);
    }
    destroy(hwnd);
}

struct Clickable(Rc<RefCell<usize>>, Rc<RefCell<usize>>);
impl Render for Clickable {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let (c, u) = (self.0.clone(), self.1.clone());
        div()
            .id("clickable")
            .size_full()
            .on_click(move |_, _, _| *c.borrow_mut() += 1)
            .on_mouse_up_out(MouseButton::Left, move |_, _, _| *u.borrow_mut() += 1)
    }
}

#[test]
fn a_cancelled_press_does_not_click() {
    let platform = platform();
    let (clicks, up_out): (Rc<RefCell<usize>>, Rc<RefCell<usize>>) = Default::default();
    let (c, u) = (clicks.clone(), up_out.clone());
    let (app, handle, hwnd) = open_app(&platform, move |_, cx| cx.new(|_| Clickable(c, u)));
    let draw = || app.update(|cx| cx.update_window(handle.into(), |_, w, cx| w.draw(cx))).unwrap();
    let client = client_rect(hwnd);
    let inside = POINT { x: client.right / 2, y: client.bottom / 2 };
    let at = lparam_xy(inside.x, inside.y);
    let take = || (std::mem::take(&mut *clicks.borrow_mut()), std::mem::take(&mut *up_out.borrow_mut()));

    platform.set_test_client_cursor(Some(inside));
    for msg in [WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP] {
        send(hwnd, msg, 0, at);
    }
    assert_eq!(take(), (1, 0));

    draw();
    send(hwnd, WM_LBUTTONDOWN, 0, at);
    // SAFETY: ending this thread's capture.
    unsafe { ReleaseCapture().unwrap() };
    assert_eq!(take(), (0, 1));

    for (cursor, cancel_msg, cancel_wp) in [
        (inside, WM_CANCELMODE, 0),
        (inside, WM_ACTIVATE, WA_INACTIVE as usize),
        (POINT { x: client.right + 20, y: client.bottom + 20 }, WM_CANCELMODE, 0),
    ] {
        platform.set_test_client_cursor(Some(cursor));
        draw();
        send(hwnd, WM_LBUTTONDOWN, 0, at);
        send(hwnd, cancel_msg, cancel_wp, 0);
        pump();
        assert_eq!(take(), (0, 1));
    }
    draw();
    send(hwnd, WM_LBUTTONUP, 0, at);
    assert_eq!(take(), (0, 0));

    platform.set_test_client_cursor(Some(inside));
    draw();
    for msg in [WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_LBUTTONUP] {
        send(hwnd, msg, 0, at);
    }
    assert_eq!(take(), (1, 0));
    destroy(hwnd);
    drop(app);
}

struct Field(FocusHandle, Rc<RefCell<Vec<String>>>, Rc<Cell<usize>>);
impl Render for Field {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let (focus, typed, marked) = (self.0.clone(), self.1.clone(), self.2.clone());
        div().key_context("Field").track_focus(&self.0).on_action(|_: &Handled, _, _| {}).size_full().child(
            canvas(|_, _, _| (), move |_, _, w, cx| w.handle_input(&focus, Recorder(typed, marked), cx))
                .size_full(),
        )
    }
}

struct Recorder(Rc<RefCell<Vec<String>>>, Rc<Cell<usize>>);
#[rustfmt::skip]
impl InputHandler for Recorder {
    fn selected_text_range(&mut self, _: bool, _: &mut Window, _: &mut App) -> Option<UTF16Selection> { None }
    fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> { let n = self.1.get(); (n > 0).then_some(0..n) }
    fn text_for_range(&mut self, _: Range<usize>, _: &mut Option<Range<usize>>, _: &mut Window, _: &mut App) -> Option<String> { None }
    fn replace_text_in_range(&mut self, _: Option<Range<usize>>, text: &str, _: &mut Window, _: &mut App) {
        self.1.set(0);
        self.0.borrow_mut().push(text.to_string());
    }
    fn replace_and_mark_text_in_range(&mut self, _: Option<Range<usize>>, text: &str, _: Option<Range<usize>>, _: &mut Window, _: &mut App) {
        self.1.set(text.encode_utf16().count());
        self.0.borrow_mut().push(format!("mark {text}"));
    }
    fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}
    fn bounds_for_range(&mut self, _: Range<usize>, _: &mut Window, _: &mut App) -> Option<Bounds<Pixels>> { None }
    fn character_index_for_point(&mut self, _: Point<Pixels>, _: &mut Window, _: &mut App) -> Option<usize> { None }
}

#[test]
fn typed_text_is_windows_translation() {
    let platform = platform();
    let typed: Rc<RefCell<Vec<String>>> = Rc::default();
    let t2 = typed.clone();
    let (app, _handle, hwnd) = open_app(&platform, move |w, cx| {
        cx.bind_keys([KeyBinding::new("ctrl-k", Handled, Some("Field"))]);
        let focus = cx.focus_handle();
        w.focus(&focus);
        cx.new(|_| Field(focus, t2, Rc::default()))
    });
    let take = || std::mem::take(&mut *typed.borrow_mut());

    for (vk, down, toggled, want) in [
        (VK_A, &[][..], &[][..], &["a"][..]),
        (VK_A, &[VK_SHIFT, VK_LSHIFT][..], &[][..], &["A"][..]),
        (VK_A, &[][..], &[VK_CAPITAL][..], &["A"][..]),
        (VK_A, &[VK_SHIFT, VK_LSHIFT][..], &[VK_CAPITAL][..], &["a"][..]),
        (VK_K, &[VK_CONTROL, VK_LCONTROL][..], &[][..], &[][..]),
    ] {
        press(hwnd, vk, down, toggled);
        assert_eq!(take(), want);
    }
    for vk in [VK_RETURN, VK_TAB, VK_BACK, VK_ESCAPE] {
        press(hwnd, vk, &[], &[]);
    }
    assert!(take().is_empty());

    press(hwnd, VK_Q, &[VK_CONTROL, VK_LCONTROL, VK_MENU, VK_RMENU], &[]);
    post(hwnd, WM_CHAR, '@' as usize, 1);
    pump();
    let text = take();
    assert!(!text.iter().any(|t| t == "q") && text.last().map(String::as_str) == Some("@"));

    post(hwnd, WM_DEADCHAR, '\u{B4}' as usize, 1);
    post(hwnd, WM_CHAR, '\u{E9}' as usize, 1);
    pump();
    assert_eq!(take(), ["mark \u{B4}", "\u{E9}"]);

    send(hwnd, WM_IME_COMPOSITION, 0, 0);
    assert!(take().is_empty());
    post(hwnd, WM_DEADCHAR, '\u{B4}' as usize, 1);
    pump();
    send(hwnd, WM_IME_COMPOSITION, 0, 0);
    assert_eq!(take(), ["mark \u{B4}", ""]);

    post(hwnd, WM_CHAR, 0xD83D, 1);
    post(hwnd, WM_CHAR, 0xDE00, 1);
    pump();
    assert_eq!(take(), ["\u{1F600}"]);
    destroy(hwnd);
    drop(app);
}

#[test]
fn park_and_offscreen_gate_and_caption_disarm() {
    use crate::platform::services::{Recorder as SvcRecorder, call_each};
    use ::windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext,
    };

    // SAFETY: thread-local DPI awareness restored below.
    let before = unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    let make = |x, y, style, parent| {
        // SAFETY: plain hidden STATIC window destroyed below.
        unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("STATIC"),
                w!(""),
                style,
                x,
                y,
                300,
                200,
                parent,
                None,
                None,
                None,
            )
        }
        .unwrap()
    };
    let on_screen = make(100, 100, WS_POPUP, None);
    assert!(super::offscreen::on_a_display(&window_rect(on_screen)) && super::offscreen::park(on_screen));
    let r = window_rect(on_screen);
    assert!(!super::offscreen::on_a_display(&r) && (r.right - r.left, r.bottom - r.top) == (300, 200));
    // SAFETY: plain query.
    assert!(!unsafe { IsWindowVisible(on_screen) }.as_bool() && !super::offscreen::park(on_screen));
    let parent = make(100, 100, WS_POPUP, None);
    let child = make(10, 10, WS_CHILD, Some(parent));
    assert!(!super::offscreen::park(child));
    for hwnd in [child, parent, on_screen] {
        destroy(hwnd);
    }
    // SAFETY: restores previous thread DPI awareness.
    unsafe { SetThreadDpiAwarenessContext(before) };

    let mut svc_platform = WindowsPlatform::new(Arc::new(FixedTextSystem::new())).unwrap();
    let rec = SvcRecorder::default();
    assert_eq!(svc_platform.launch_with(true, Box::new(rec.clone())), super::offscreen());
    let run = |p: &dyn Platform| {
        call_each(
            |u| p.open_url(u),
            |path| p.reveal_path(path),
            |o| p.prompt_for_paths(o),
            |d, n| p.prompt_for_new_path(d, n),
        )
    };
    assert_eq!(run(&svc_platform), (true, true));
    assert!(rec.0.borrow().is_empty());
    svc_platform.launch_with(false, Box::new(rec.clone()));
    run(&svc_platform);
    assert_eq!(rec.0.borrow().len(), 4);

    let platform = platform();
    let window = platform.open_windows_window(hidden_params()).unwrap();
    let hwnd = window.hwnd();
    let (close_asks, cancelled_ups) = (Rc::new(Cell::new(0usize)), Rc::new(Cell::new(0usize)));
    let (ca, cu) = (close_asks.clone(), cancelled_ups.clone());
    window.on_should_close(Box::new(move || {
        ca.set(ca.get() + 1);
        false
    }));
    window.on_input(Box::new(move |input| {
        if let PlatformInput::MouseUp(e) = input
            && e.button == MouseButton::Left
            && e.position.x < px(0.)
        {
            cu.set(cu.get() + 1);
        }
        DispatchEventResult { propagate: true, default_prevented: false }
    }));
    send(hwnd, WM_NCLBUTTONDOWN, HTCLOSE as usize, 0);
    send(hwnd, WM_NCLBUTTONUP, HTCLOSE as usize, 0);
    pump();
    assert_eq!(close_asks.replace(0), 1);

    let client = client_rect(hwnd);
    platform.set_test_client_cursor(Some(POINT { x: client.right / 2, y: client.bottom / 2 }));
    for (msg, wp) in [(WM_ACTIVATE, WA_INACTIVE as usize), (WM_CANCELMODE, 0)] {
        cancelled_ups.set(0);
        send(hwnd, WM_NCLBUTTONDOWN, HTCLOSE as usize, 0);
        send(hwnd, msg, wp, 0);
        assert_eq!(cancelled_ups.replace(0), 1);
        send(hwnd, WM_NCLBUTTONUP, HTCLOSE as usize, 0);
        pump();
        assert_eq!((close_asks.replace(0), cancelled_ups.replace(0)), (0, 0));
    }
    destroy(hwnd);
}

#[test]
fn offscreen_window_sets_noactivate_and_does_not_take_foreground() {
    let platform = platform();
    for immediate_show in [true, false] {
        let window = platform
            .open_with_offscreen(WindowParams { show: immediate_show, ..hidden_params() }, true)
            .unwrap();
        let hwnd = window.hwnd();
        if !immediate_show {
            // SAFETY: plain query.
            assert!(!unsafe { IsWindowVisible(hwnd) }.as_bool());
            window.activate();
        }
        pump();
        // SAFETY: read-only queries on our own window and hidden owner.
        unsafe {
            assert!(IsWindowVisible(hwnd).as_bool());
            let ex = WINDOW_EX_STYLE(GetWindowLongW(hwnd, GWL_EXSTYLE) as u32);
            assert!(ex.contains(WS_EX_NOACTIVATE) && !ex.contains(WS_EX_APPWINDOW));
            let owner = GetWindow(hwnd, GW_OWNER).expect("off-screen owner");
            assert!(!owner.is_invalid() && !IsWindowVisible(owner).as_bool());
            assert!(WINDOW_EX_STYLE(GetWindowLongW(owner, GWL_EXSTYLE) as u32).contains(WS_EX_NOACTIVATE));
            assert!(!super::offscreen::on_a_display(&window_rect(owner)));
            assert_eq!(
                SendMessageW(hwnd, WM_MOUSEACTIVATE, Some(WPARAM(0)), Some(LPARAM(0))).0,
                MA_NOACTIVATE as isize
            );
            assert!(!super::offscreen::on_a_display(&window_rect(hwnd)));
            assert_ne!(GetForegroundWindow(), hwnd);
            assert_ne!(GetActiveWindow(), hwnd);
            destroy(hwnd);
            assert!(!IsWindow(Some(owner)).as_bool());
        }
    }
}
