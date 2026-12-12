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

pub(super) use crate::AppContext as _;
use crate::{
    AnyElement, AnyWindowHandle, App, Bounds, Context, Div, FileDropEvent, HeadlessApp, HeadlessOptions,
    Hsla, IntoElement, KeyDownEvent, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, Pixels, PlatformInput, Point, Primitive, Render, RequestFrameOptions, ScaledPixels,
    ScrollDelta, ScrollWheelEvent, Size, Styled, TextBackend, TouchPhase, Window, WindowOptions, canvas, div,
    hsla, point, px, size,
};

pub(super) type RenderFn = Rc<dyn Fn(&mut Window, &mut Context<TestView>) -> AnyElement>;
pub(super) type Log = Rc<RefCell<Vec<String>>>;

pub(super) struct TestView(pub(super) RenderFn);
impl Render for TestView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        (self.0)(window, cx)
    }
}

pub(super) struct Win {
    pub(super) app: HeadlessApp,
    pub(super) handle: AnyWindowHandle,
}

impl Win {
    pub(super) fn open(
        w: f32,
        h: f32,
        scale: f32,
        render: impl Fn(&mut Window, &mut Context<TestView>) -> AnyElement + 'static,
    ) -> Self {
        let (app, handle) = open(size(px(w), px(h)), scale, render);
        Self { app, handle }
    }
    pub(super) fn open_1x(
        w: f32,
        h: f32,
        render: impl Fn(&mut Window, &mut Context<TestView>) -> AnyElement + 'static,
    ) -> Self {
        Self::open(w, h, 1.0, render)
    }
    pub(super) fn open_with<S: Clone + 'static>(
        w: f32,
        h: f32,
        setup: impl FnOnce(&mut App) -> S,
        render: impl Fn(&S, &mut Window, &mut Context<TestView>) -> AnyElement + 'static,
    ) -> (Self, S) {
        let mut app = HeadlessApp::new(HeadlessOptions {
            size: size(px(w), px(h)),
            scale_factor: 1.0,
            text: TextBackend::Fixed,
        });
        let state = app.update(setup);
        let s = state.clone();
        let handle = open_on(&mut app, move |win, cx| render(&s, win, cx));
        (Self { app, handle }, state)
    }
    pub(super) fn frame(&mut self) -> &crate::Framebuffer {
        self.app.frame(self.handle)
    }
    pub(super) fn refresh_frame(&mut self) {
        self.with(|w, _| w.refresh());
        self.frame();
    }
    pub(super) fn is_dirty(&self) -> bool {
        self.app.is_dirty(self.handle)
    }
    pub(super) fn advance_ms(&mut self, ms: u64) {
        self.app.advance_clock(Duration::from_millis(ms));
    }
    pub(super) fn with<R>(&mut self, f: impl FnOnce(&mut Window, &mut App) -> R) -> R {
        self.app.update(|cx| cx.update_window(self.handle, |_, w, cx| f(w, cx))).expect("window open")
    }
    pub(super) fn input(&mut self, event: PlatformInput) {
        self.app.simulate_input(self.handle, event);
    }
    pub(super) fn move_to(&mut self, x: f32, y: f32) {
        self.input(PlatformInput::MouseMove(MouseMoveEvent {
            position: point(px(x), px(y)),
            ..Default::default()
        }));
    }
    pub(super) fn move_frame(&mut self, x: f32, y: f32) {
        self.move_to(x, y);
        self.frame();
    }
    pub(super) fn down(&mut self, x: f32, y: f32) {
        self.input(PlatformInput::MouseDown(MouseDownEvent {
            button: MouseButton::Left,
            position: point(px(x), px(y)),
            click_count: 1,
            ..Default::default()
        }));
    }
    pub(super) fn up(&mut self, x: f32, y: f32) {
        self.input(PlatformInput::MouseUp(MouseUpEvent {
            button: MouseButton::Left,
            position: point(px(x), px(y)),
            click_count: 1,
            ..Default::default()
        }));
    }
    pub(super) fn click(&mut self, x: f32, y: f32) {
        self.down(x, y);
        self.up(x, y);
    }
    pub(super) fn wheel(&mut self, x: f32, y: f32, dy: f32) {
        self.input(PlatformInput::ScrollWheel(ScrollWheelEvent {
            position: point(px(x), px(y)),
            delta: ScrollDelta::Pixels(point(px(0.), px(dy))),
            modifiers: Modifiers::default(),
            touch_phase: TouchPhase::Moved,
        }));
    }
    pub(super) fn key(&mut self, source: &str, key_char: Option<&str>) {
        let mut keystroke = Keystroke::parse(source).unwrap();
        keystroke.key_char = key_char.map(Into::into);
        self.input(PlatformInput::KeyDown(KeyDownEvent { keystroke, is_held: false }));
    }
    pub(super) fn file_drop(&mut self, event: FileDropEvent) {
        self.input(PlatformInput::FileDrop(event));
    }
    pub(super) fn set_hovered(&mut self, hovered: bool) {
        self.with(|w, cx| w.on_hover_status_change(hovered, cx));
    }
    pub(super) fn frame_count(&mut self) -> u64 {
        self.with(|w, _| w.frame_times.frame)
    }
    pub(super) fn frame_requested(&self) -> bool {
        self.app.platform().windows.borrow()[0].frame_requested.get()
    }
    pub(super) fn clear_frame_requested(&self) {
        self.app.platform().windows.borrow()[0].frame_requested.set(false);
    }
    pub(super) fn request_frame(&mut self, options: RequestFrameOptions) {
        self.with(|w, cx| w.on_request_frame(options, cx));
    }
    pub(super) fn layout_stats(&self) -> (u32, u32) {
        self.app.read(|cx| match cx.windows.get(&self.handle.id) {
            Some(Some(w)) => {
                let t = &w.layout_engine.as_ref().expect("engine").tree;
                (t.answered_last, t.computed_last)
            }
            _ => (0, 0),
        })
    }
    pub(super) fn quads(&mut self, c: Hsla) -> Vec<Bounds<ScaledPixels>> {
        self.app
            .scene(self.handle)
            .primitives
            .iter()
            .filter_map(|p| match p {
                Primitive::Quad(q) if q.background.solid == c && !c.is_transparent() => Some(q.bounds),
                _ => None,
            })
            .collect()
    }
    pub(super) fn has_quad(&mut self, c: Hsla) -> bool {
        self.quads(c).len() == 1
    }
    pub(super) fn no_quad(&mut self, c: Hsla) -> bool {
        self.quads(c).is_empty()
    }
    #[track_caller]
    pub(super) fn quad(&mut self, c: Hsla) -> Bounds<ScaledPixels> {
        let q = self.quads(c);
        assert_eq!(q.len(), 1, "expected 1 quad of {c:?}, found {q:?}");
        q[0]
    }
}

pub(super) fn box_div(w: f32, h: f32) -> Div {
    div().w(px(w)).h(px(h))
}

pub(super) fn paint_hook(f: impl Fn(&mut Window, &mut App) + 'static) -> AnyElement {
    canvas(|_, _, _| {}, move |_, (), win, cx| f(win, cx)).size_0().into_any_element()
}

fn open_on(
    app: &mut HeadlessApp,
    render: impl Fn(&mut Window, &mut Context<TestView>) -> AnyElement + 'static,
) -> AnyWindowHandle {
    let render: RenderFn = Rc::new(render);
    let handle: AnyWindowHandle = app
        .update(|cx| cx.open_window(WindowOptions::default(), |_, cx| cx.new(|_| TestView(render))))
        .expect("open test window")
        .into();
    app.frame(handle);
    handle
}

/// Minimal entrypoint (referenced by `ui/README.md`).
pub(super) fn open(
    size: Size<Pixels>,
    scale: f32,
    render: impl Fn(&mut Window, &mut Context<TestView>) -> AnyElement + 'static,
) -> (HeadlessApp, AnyWindowHandle) {
    let mut app = HeadlessApp::new(HeadlessOptions { size, scale_factor: scale, text: TextBackend::Fixed });
    let handle = open_on(&mut app, render);
    (app, handle)
}

pub(super) fn color(ix: usize) -> Hsla {
    hsla(ix as f32 * 0.07 % 1., 0.8, 0.5, 1.)
}

pub(super) fn device(x: f32, y: f32, w: f32, h: f32, scale: f32) -> Bounds<ScaledPixels> {
    Bounds::new(point(px(x), px(y)), size(px(w), px(h))).scale(scale)
}

#[track_caller]
pub(super) fn assert_bounds(a: Bounds<ScaledPixels>, e: Bounds<ScaledPixels>) {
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

pub(super) fn log() -> Log {
    Rc::default()
}
pub(super) fn push_fn(events: &Log, label: &'static str) -> impl Fn() + 'static {
    let events = events.clone();
    move || events.borrow_mut().push(label.into())
}
pub(super) fn take_log(events: &Log) -> Vec<String> {
    std::mem::take(&mut *events.borrow_mut())
}

pub(super) struct Tip(pub(super) f32, pub(super) f32, pub(super) Option<Rc<Cell<u32>>>);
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
