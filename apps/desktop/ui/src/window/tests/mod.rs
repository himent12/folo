//! Window tests through the headless harness: scene and callback assertions (no pixels).

mod frames;
mod keys;
mod layout;
mod mouse;

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    time::Duration,
};

use crate::AppContext as _;
use crate::{
    AnyElement, AnyWindowHandle, App, Bounds, Context, Div, FileDropEvent, HeadlessApp, HeadlessOptions,
    Hsla, IntoElement, KeyDownEvent, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, Pixels, PlatformInput, Point, Primitive, Render, RequestFrameOptions, ScaledPixels,
    ScrollDelta, ScrollWheelEvent, Size, Styled, TextBackend, TouchPhase, Window, WindowOptions, canvas, div,
    hsla, point, px, size,
};

type RenderFn = Box<dyn FnMut(&mut Window, &mut Context<TestView>) -> AnyElement>;
type Log = Rc<RefCell<Vec<String>>>;

pub(crate) struct TestView(RenderFn);
impl Render for TestView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        (self.0)(window, cx)
    }
}

pub(crate) struct Win {
    pub(crate) app: HeadlessApp,
    pub(crate) handle: AnyWindowHandle,
}

impl Win {
    /// Mount a closure-backed root without drawing until the test requests a frame.
    pub(crate) fn mount<E: IntoElement>(
        mut app: HeadlessApp,
        options: WindowOptions,
        mut render: impl FnMut(&mut Window, &mut Context<TestView>) -> E + 'static,
    ) -> Self {
        let view = TestView(Box::new(move |win, cx| render(win, cx).into_any_element()));
        let handle = app
            .update(|cx| cx.open_window(options, |_, cx| cx.new(|_| view)))
            .expect("open test window")
            .into();
        Self { app, handle }
    }

    crate::impl_fns! {
        fn open<E: IntoElement>(w: f32, h: f32, scale: f32, r: impl FnMut(&mut Window, &mut Context<TestView>) -> E + 'static) -> Self => Self::open_on(fixed_app(size(px(w), px(h)), scale), r);
        fn open_1x<E: IntoElement>(w: f32, h: f32, mut r: impl FnMut() -> E + 'static) -> Self => Self::open(w, h, 1.0, move |_, _| r());
        fn open_on<E: IntoElement>(app: HeadlessApp, r: impl FnMut(&mut Window, &mut Context<TestView>) -> E + 'static) -> Self => { let mut win = Self::mount(app, WindowOptions::default(), r); win.frame(); win };
        pub(crate) fn frame(&mut self) -> &crate::Framebuffer => self.app.frame(self.handle);
        pub(crate) fn scene(&mut self) -> &crate::Scene => self.app.scene(self.handle);
        fn refresh_frame(&mut self) => { self.with(|w, _| w.refresh()); self.frame(); };
        pub(crate) fn is_dirty(&self) -> bool => self.app.is_dirty(self.handle);
        pub(crate) fn advance_ms(&mut self, ms: u64) => self.app.advance_clock(Duration::from_millis(ms));
        pub(crate) fn with<R>(&mut self, f: impl FnOnce(&mut Window, &mut App) -> R) -> R => self.app.update(|cx| cx.update_window(self.handle, |_, w, cx| f(w, cx))).expect("window open");
        pub(crate) fn input(&mut self, event: PlatformInput) => self.app.simulate_input(self.handle, event);
        fn move_to(&mut self, x: f32, y: f32) => self.input(PlatformInput::MouseMove(MouseMoveEvent { position: point(px(x), px(y)), ..Default::default() }));
        fn move_frame(&mut self, x: f32, y: f32) => { self.move_to(x, y); self.frame(); };
        pub(crate) fn down(&mut self, x: f32, y: f32) => self.input(PlatformInput::MouseDown(MouseDownEvent { button: MouseButton::Left, position: point(px(x), px(y)), click_count: 1, ..Default::default() }));
        pub(crate) fn up(&mut self, x: f32, y: f32) => self.input(PlatformInput::MouseUp(MouseUpEvent { button: MouseButton::Left, position: point(px(x), px(y)), click_count: 1, ..Default::default() }));
        fn click(&mut self, x: f32, y: f32) => { self.down(x, y); self.up(x, y); };
        pub(crate) fn wheel(&mut self, x: f32, y: f32, dy: f32) => self.input(PlatformInput::ScrollWheel(ScrollWheelEvent { position: point(px(x), px(y)), delta: ScrollDelta::Pixels(point(px(0.), px(dy))), modifiers: Modifiers::default(), touch_phase: TouchPhase::Moved }));
        fn key(&mut self, source: &str, key_char: Option<&str>) => { let mut keystroke = Keystroke::parse(source).unwrap(); keystroke.key_char = key_char.map(Into::into); self.input(PlatformInput::KeyDown(KeyDownEvent { keystroke, is_held: false })); };
        pub(crate) fn file_drop(&mut self, event: FileDropEvent) => self.input(PlatformInput::FileDrop(event));
        fn set_hovered(&mut self, hovered: bool) => self.with(|w, cx| w.on_hover_status_change(hovered, cx));
        fn frame_count(&mut self) -> u64 => self.with(|w, _| w.frame_times.frame);
        fn frame_requested(&self) -> bool => self.app.platform().windows.borrow()[0].frame_requested.get();
        fn clear_frame_requested(&self) => self.app.platform().windows.borrow()[0].frame_requested.set(false);
        fn request_frame(&mut self, options: RequestFrameOptions) => self.with(|w, cx| w.on_request_frame(options, cx));
        pub(crate) fn read<R>(&self, f: impl FnOnce(&Window) -> R) -> R => self.app.read(|cx| f(cx.windows[&self.handle.id].as_ref().expect("window open")));
        pub(crate) fn layout_stats(&self) -> (u32, u32) => self.tree(|t| (t.answered_last, t.computed_last));
        fn has_quad(&mut self, c: Hsla) -> bool => self.quads(c).len() == 1;
        fn no_quad(&mut self, c: Hsla) -> bool => self.quads(c).is_empty();
    }
    /// Reads the window's active layout tree.
    pub(crate) fn tree<R>(&self, f: impl FnOnce(&crate::window::layout_tree::LayoutTree) -> R) -> R {
        self.read(|w| f(&w.layout_engine.as_ref().expect("engine").tree))
    }
    /// Opens a 1x window whose render closure receives a shared event log.
    fn open_logged<E: IntoElement>(w: f32, h: f32, f: impl Fn(Log) -> E + 'static) -> (Self, Log) {
        let events = log();
        let ev = events.clone();
        (Self::open_1x(w, h, move || f(ev.clone())), events)
    }
    /// Asserts that no frame is pending and the window is clean.
    #[track_caller]
    fn assert_clean(&self) {
        assert!(!self.is_dirty() && !self.frame_requested());
    }
    /// Focuses `handle` and draws a frame so the focus state is mounted.
    fn focus_and_frame(&mut self, handle: &crate::FocusHandle) {
        self.with(|w, _| w.focus(handle));
        self.frame();
    }
    /// Asserts that running `f` on this window panics without unwinding out of `update_window`.
    #[track_caller]
    fn assert_panics(&mut self, msg: &str, f: impl FnOnce(&mut Window, &mut App)) {
        let res = self.with(|w, cx| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(w, cx))));
        assert!(res.is_err(), "{msg}");
    }
    fn open_with<S: Clone + 'static, E: IntoElement>(
        w: f32,
        h: f32,
        setup: impl FnOnce(&mut App) -> S,
        render: impl Fn(&S) -> E + 'static,
    ) -> (Self, S) {
        let mut app = fixed_app(size(px(w), px(h)), 1.0);
        let state = app.update(setup);
        let s = state.clone();
        (Self::open_on(app, move |_, _| render(&s)), state)
    }
    fn quads(&mut self, c: Hsla) -> Vec<Bounds<ScaledPixels>> {
        self.scene()
            .primitives
            .iter()
            .filter_map(|p| match p {
                Primitive::Quad(q) if q.background.solid == c && !c.is_transparent() => Some(q.bounds),
                _ => None,
            })
            .collect()
    }
    #[track_caller]
    fn quad(&mut self, c: Hsla) -> Bounds<ScaledPixels> {
        let q = self.quads(c);
        assert_eq!(q.len(), 1, "expected 1 quad of {c:?}, found {q:?}");
        q[0]
    }
}

pub(crate) fn box_div(w: f32, h: f32) -> Div {
    div().w(px(w)).h(px(h))
}

fn paint_hook(f: impl Fn(&mut Window, &mut App) + 'static) -> AnyElement {
    canvas(|_, _, _| {}, move |_, (), win, cx| f(win, cx)).size_0().into_any_element()
}

pub(crate) fn fixed_app(size: Size<Pixels>, scale_factor: f32) -> HeadlessApp {
    HeadlessApp::new(HeadlessOptions { size, scale_factor, text: TextBackend::Fixed })
}

fn color(ix: usize) -> Hsla {
    hsla(ix as f32 * 0.07 % 1., 0.8, 0.5, 1.)
}

fn device(x: f32, y: f32, w: f32, h: f32, scale: f32) -> Bounds<ScaledPixels> {
    Bounds::new(point(px(x), px(y)), size(px(w), px(h))).scale(scale)
}

#[track_caller]
fn assert_bounds(a: Bounds<ScaledPixels>, e: Bounds<ScaledPixels>) {
    let ok = [
        a.origin.x.0 - e.origin.x.0,
        a.origin.y.0 - e.origin.y.0,
        a.size.width.0 - e.size.width.0,
        a.size.height.0 - e.size.height.0,
    ]
    .into_iter()
    .all(|d| d.abs() < 1e-3);
    assert!(ok, "bounds {a:?} != expected {e:?}");
}

fn log() -> Log {
    Rc::default()
}
fn push_fn(events: &Log, label: &'static str) -> impl Fn() + 'static {
    let events = events.clone();
    move || events.borrow_mut().push(label.into())
}
fn record<E>(events: &Log, label: &'static str) -> impl Fn(&E, &mut Window, &mut App) + 'static {
    let push = push_fn(events, label);
    move |_, _, _| push()
}
fn take_log(events: &Log) -> Vec<String> {
    std::mem::take(&mut *events.borrow_mut())
}

struct Tip(f32, f32, Option<Rc<Cell<u32>>>);
impl Render for Tip {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        box_div(self.0, self.1).bg(color(9))
    }
}
impl Drop for Tip {
    fn drop(&mut self) {
        if let Some(d) = &self.2 {
            d.set(d.get() + 1);
        }
    }
}
