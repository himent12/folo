//! Harness tests for the elements: a headless window with `FixedTextSystem`, asserting on the `Scene`.

mod layout;
mod lists;
mod text;

use std::borrow::Cow;

use crate::{
    AnyElement, AnyWindowHandle, App, AppContext, Bounds, Context, HeadlessApp, HeadlessOptions, IntoElement,
    Modifiers, MonoSprite, Pixels, PlatformInput, Primitive, Quad, Render, ScaledPixels, Scene, ScrollDelta,
    ScrollWheelEvent, SharedString, TextBackend, TouchPhase, Window, WindowOptions, point, px, size,
};

pub(super) type RenderFn = Box<dyn FnMut(&mut Window, &mut Context<TestView>) -> AnyElement>;

pub(super) struct TestView {
    pub(super) render: RenderFn,
}

impl Render for TestView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        (self.render)(window, cx)
    }
}

pub(super) struct Assets;

const SQUARE_SVG: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16"><rect x="0" y="0" width="16" height="16" fill="black"/></svg>"#;

impl crate::AssetSource for Assets {
    fn load(&self, path: &str) -> anyhow::Result<Option<Cow<'static, [u8]>>> {
        Ok((path == "icons/square.svg").then_some(Cow::Borrowed(SQUARE_SVG.as_bytes())))
    }
    fn list(&self, _: &str) -> anyhow::Result<Vec<SharedString>> {
        Ok(Vec::new())
    }
}

pub(super) fn open(
    render: impl FnMut(&mut Window, &mut Context<TestView>) -> AnyElement + 'static,
) -> (HeadlessApp, AnyWindowHandle) {
    open_sized(size(px(400.), px(300.)), 1.0, render)
}

pub(super) fn open_sized(
    window_size: crate::Size<Pixels>,
    scale_factor: f32,
    render: impl FnMut(&mut Window, &mut Context<TestView>) -> AnyElement + 'static,
) -> (HeadlessApp, AnyWindowHandle) {
    let mut app =
        HeadlessApp::new(HeadlessOptions { size: window_size, scale_factor, text: TextBackend::Fixed })
            .with_assets(Assets);
    let window = app.update(|cx: &mut App| {
        let options = WindowOptions {
            window_bounds: Some(crate::WindowBounds::Windowed(Bounds::new(
                point(px(0.), px(0.)),
                window_size,
            ))),
            ..Default::default()
        };
        cx.open_window(options, |_, cx| cx.new(|_| TestView { render: Box::new(render) }))
            .expect("open window")
            .into()
    });
    (app, window)
}

pub(super) fn draw(app: &mut HeadlessApp, window: AnyWindowHandle) -> Scene {
    app.frame(window);
    app.scene(window).clone()
}

pub(super) fn draw_one(
    render: impl FnMut(&mut Window, &mut Context<TestView>) -> AnyElement + 'static,
) -> Scene {
    let (mut app, w) = open(render);
    draw(&mut app, w)
}

pub(super) fn refresh_draw(app: &mut HeadlessApp, window: AnyWindowHandle) -> Scene {
    app.update(|cx| cx.refresh_windows());
    draw(app, window)
}

pub(super) fn wheel(app: &mut HeadlessApp, window: AnyWindowHandle, x: f32, y: f32, dy: f32) {
    app.simulate_input(
        window,
        PlatformInput::ScrollWheel(ScrollWheelEvent {
            position: point(px(x), px(y)),
            delta: ScrollDelta::Pixels(point(px(0.), px(dy))),
            modifiers: Modifiers::none(),
            touch_phase: TouchPhase::Moved,
        }),
    );
}

pub(super) fn quads(scene: &Scene) -> Vec<Quad> {
    scene
        .primitives
        .iter()
        .filter_map(|p| if let Primitive::Quad(q) = p { Some(q.clone()) } else { None })
        .collect()
}

pub(super) fn sprites(scene: &Scene) -> Vec<MonoSprite> {
    scene
        .primitives
        .iter()
        .filter_map(|p| if let Primitive::MonoSprite(s) = p { Some(s.clone()) } else { None })
        .collect()
}

pub(super) fn sb(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds::new(point(ScaledPixels(x), ScaledPixels(y)), size(ScaledPixels(w), ScaledPixels(h)))
}

pub(super) fn solid(quad: &Quad) -> crate::Hsla {
    quad.background.solid
}
