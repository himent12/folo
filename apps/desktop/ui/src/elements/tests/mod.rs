//! Harness tests for elements: headless window with `FixedTextSystem`, asserting on the `Scene`.

mod layout;
mod lists;
mod text;

use std::borrow::Cow;

use crate::{
    Bounds, Context, IntoElement, MonoSprite, Pixels, Primitive, Quad, ScaledPixels, Scene, SharedString,
    Window, WindowOptions, point, px, size,
    window::tests::{TestView, Win, box_div, fixed_app},
};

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

fn open<E: IntoElement>(render: impl FnMut(&mut Window, &mut Context<TestView>) -> E + 'static) -> Win {
    open_sized(size(px(400.), px(300.)), 1.0, render)
}

fn open_sized<E: IntoElement>(
    size: crate::Size<Pixels>,
    scale: f32,
    render: impl FnMut(&mut Window, &mut Context<TestView>) -> E + 'static,
) -> Win {
    let options = WindowOptions {
        window_bounds: Some(crate::WindowBounds::Windowed(Bounds::new(point(px(0.), px(0.)), size))),
        ..Default::default()
    };
    Win::mount(fixed_app(size, scale).with_assets(Assets), options, render)
}

impl Win {
    fn draw(&mut self) -> &Scene {
        self.frame();
        self.scene()
    }
    fn refresh_draw(&mut self) -> &Scene {
        self.app.update(|cx| cx.refresh_windows());
        self.draw()
    }
    fn wants_frame(&self) -> bool {
        self.app.wants_frame(self.handle)
    }
}

fn draw_one<E: IntoElement>(mut render: impl FnMut() -> E + 'static) -> Scene {
    open(move |_, _| render()).draw().clone()
}

pub(super) fn quads(scene: &Scene) -> Vec<Quad> {
    scene
        .primitives
        .iter()
        .filter_map(|p| match p {
            Primitive::Quad(q) => Some(q.clone()),
            _ => None,
        })
        .collect()
}
pub(super) fn sprites(scene: &Scene) -> Vec<MonoSprite> {
    scene
        .primitives
        .iter()
        .filter_map(|p| match p {
            Primitive::MonoSprite(s) => Some(s.clone()),
            _ => None,
        })
        .collect()
}
pub(super) fn sb(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds::new(point(ScaledPixels(x), ScaledPixels(y)), size(ScaledPixels(w), ScaledPixels(h)))
}
pub(super) fn solid(quad: &Quad) -> crate::Hsla {
    quad.background.solid
}
