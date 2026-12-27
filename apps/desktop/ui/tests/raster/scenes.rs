//! Shared helpers and seeded random scenes covering every primitive kind, clips, overlap and off-frame bounds.

use folo_ui::raster::{Mask, Renderer};
use folo_ui::*;
use std::sync::Arc;

pub const TEST_GAMMA_RATIOS: [f32; 4] = [0.149_355_4, -0.226_006_7, 0.026_559_83, -0.034_591_47];
pub const TEST_CONTRAST: f32 = 1.0;
pub const TEST_BLEND: GlyphBlend = GlyphBlend::new(TEST_GAMMA_RATIOS, TEST_CONTRAST);

pub use folo_test_support::FixtureRng as Rng;

pub fn sp(v: f32) -> ScaledPixels {
    ScaledPixels::from(v)
}
pub fn rect(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds::new(point(sp(x), sp(y)), size(sp(w), sp(h)))
}
pub fn dsize(w: i32, h: i32) -> Size<DevicePixels> {
    size(DevicePixels(w), DevicePixels(h))
}

pub fn plain_quad(
    bounds: Bounds<ScaledPixels>,
    clip: Bounds<ScaledPixels>,
    bg: impl Into<Background>,
) -> Quad {
    Quad {
        bounds,
        clip,
        background: bg.into(),
        border_color: transparent_black(),
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
        border_style: BorderStyle::Solid,
    }
}

pub fn scene_of(prims: impl IntoIterator<Item = Primitive>) -> Scene {
    let mut s = Scene::new();
    prims.into_iter().for_each(|p| s.push(p));
    s
}

pub fn fresh_render(s: &Scene, w: u32, h: u32, threads: usize, blend: GlyphBlend) -> Framebuffer {
    let mut fb = Framebuffer::new(w, h);
    fb.fill(0x00de_adbe);
    Renderer::with_threads(threads).render(s, blend, &mut fb);
    fb
}

pub fn alpha_mask(w: i32, h: i32, fill: u8) -> Mask {
    Mask::Alpha(Arc::new(AlphaMask::new(dsize(w, h), vec![fill; (w * h) as usize])))
}

pub fn image(rng: &mut Rng, w: u32, h: u32, alpha: bool) -> Arc<RenderImage> {
    let mut buf = ::image::RgbaImage::new(w, h);
    for p in buf.pixels_mut() {
        let a = if alpha && rng.one_in(3) { rng.int(0, 256) as u8 } else { 255 };
        *p = ::image::Rgba([rng.int(0, 256) as u8, rng.int(0, 256) as u8, rng.int(0, 256) as u8, a]);
    }
    Arc::new(RenderImage::new(vec![::image::Frame::new(buf)]))
}

pub struct Assets {
    pub glyphs: Vec<Arc<AlphaMask>>,
    pub icons: Vec<Arc<AlphaMask>>,
    pub emoji: Vec<Arc<ColorMask>>,
    pub images: Vec<Arc<RenderImage>>,
}

impl Assets {
    pub fn new(rng: &mut Rng) -> Self {
        let alpha = |rng: &mut Rng, w: i32, h: i32| {
            let data: Vec<u8> =
                (0..w * h).map(|_| if rng.one_in(3) { 0 } else { rng.int(0, 256) as u8 }).collect();
            Arc::new(AlphaMask::new(dsize(w, h), data))
        };
        let glyphs = (0..12)
            .map(|_| {
                let (w, h) = (rng.int(2, 16), rng.int(3, 20));
                alpha(rng, w, h)
            })
            .collect();
        let icons = (0..4)
            .map(|_| {
                let s = rng.int(8, 40);
                alpha(rng, s, s)
            })
            .collect();
        let emoji = (0..3)
            .map(|_| {
                let (w, h) = (rng.int(6, 20), rng.int(6, 20));
                let mut data = Vec::with_capacity((w * h * 4) as usize);
                for _ in 0..w * h {
                    let a = rng.pick(&[0u8, 255, 128, 40]);
                    let mut c = || (rng.int(0, 256) as u32 * a as u32 / 255) as u8;
                    data.extend_from_slice(&[c(), c(), c(), a]);
                }
                Arc::new(ColorMask::new(dsize(w, h), data))
            })
            .collect();
        let images = vec![image(rng, 24, 18, false), image(rng, 40, 30, true), image(rng, 7, 9, true)];
        Self { glyphs, icons, emoji, images }
    }
}

fn color(rng: &mut Rng) -> Hsla {
    hsla(rng.range(0., 1.), rng.range(0., 1.), rng.range(0., 1.), rng.pick(&[1., 1., 0.6, 0.25, 0.05]))
}

fn background(rng: &mut Rng) -> Background {
    match rng.int(0, 10) {
        0 => linear_gradient(
            rng.range(0., 360.),
            linear_color_stop(color(rng), rng.range(0., 0.4)),
            linear_color_stop(color(rng), rng.range(0.6, 1.)),
        ),
        1 => linear_gradient(
            rng.range(0., 360.),
            linear_color_stop(color(rng), 0.),
            linear_color_stop(color(rng), 1.),
        )
        .color_space(ColorSpace::Oklab),
        2 => pattern_slash(color(rng), rng.range(1., 4.), rng.range(1., 6.)),
        _ => color(rng).into(),
    }
}

fn clip(rng: &mut Rng, w: f32, h: f32) -> Bounds<ScaledPixels> {
    if rng.one_in(3) {
        let (x, y) = (rng.range(-20., w * 0.6), rng.range(-20., h * 0.6));
        rect(x, y, rng.range(10., w), rng.range(10., h))
    } else {
        rect(0., 0., w, h)
    }
}

pub fn primitive(rng: &mut Rng, a: &Assets, w: f32, h: f32) -> Primitive {
    let (x, y) = (rng.range(-40., w + 10.), rng.range(-40., h + 10.));
    let frac = |rng: &mut Rng, v: f32| if rng.one_in(2) { v.round() } else { v };
    let c = clip(rng, w, h);
    match rng.int(0, 16) {
        0..=5 => {
            let r = |rng: &mut Rng| sp(if rng.one_in(2) { 0. } else { rng.range(0.5, 14.) });
            let bw = |rng: &mut Rng| sp(if rng.one_in(2) { 0. } else { rng.pick(&[1., 1.5, 2., 3.]) });
            Primitive::Quad(Quad {
                bounds: rect(frac(rng, x), frac(rng, y), rng.range(1., 120.), rng.range(1., 90.)),
                clip: c,
                background: background(rng),
                border_color: color(rng),
                corner_radii: Corners {
                    top_left: r(rng),
                    top_right: r(rng),
                    bottom_right: r(rng),
                    bottom_left: r(rng),
                },
                border_widths: Edges { top: bw(rng), right: bw(rng), bottom: bw(rng), left: bw(rng) },
                border_style: if rng.one_in(6) { BorderStyle::Dashed } else { BorderStyle::Solid },
            })
        }
        6 => Primitive::Shadow(Shadow {
            bounds: rect(x, y, rng.range(5., 100.), rng.range(5., 80.)),
            clip: c,
            corner_radii: Corners::all(sp(rng.range(0., 10.))),
            color: hsla(0., 0., 0., rng.range(0.1, 0.6)),
            blur_radius: sp(rng.range(0.5, 10.)),
        }),
        7..=10 => {
            let m = a.glyphs[rng.int(0, a.glyphs.len() as i32) as usize].clone();
            Primitive::MonoSprite(MonoSprite {
                bounds: rect(x.round(), y.round(), m.size.width.0 as f32, m.size.height.0 as f32),
                clip: c,
                color: color(rng),
                mask: m,
                kind: SpriteKind::Glyph,
            })
        }
        11 => {
            let m = a.icons[rng.int(0, a.icons.len() as i32) as usize].clone();
            let s = (m.size.width.0 as f32 / 2.).ceil();
            Primitive::MonoSprite(MonoSprite {
                bounds: rect(x.round(), y.round(), s, s),
                clip: c,
                color: color(rng),
                mask: m,
                kind: SpriteKind::Svg,
            })
        }
        12 => {
            let m = a.emoji[rng.int(0, a.emoji.len() as i32) as usize].clone();
            Primitive::ColorSprite(ColorSprite {
                bounds: rect(x.round(), y.round(), m.size.width.0 as f32, m.size.height.0 as f32),
                clip: c,
                mask: m,
                opacity: rng.pick(&[1., 0.5]),
            })
        }
        13 => {
            let img = a.images[rng.int(0, a.images.len() as i32) as usize].clone();
            let s = img.size(0);
            let (iw, ih) = if rng.one_in(2) {
                (s.width.0 as f32, s.height.0 as f32)
            } else {
                (rng.range(4., 80.).round(), rng.range(4., 60.).round())
            };
            Primitive::Image(Image {
                bounds: rect(x.floor(), y.floor(), iw, ih),
                clip: c,
                corner_radii: Corners::all(sp(rng.pick(&[0., 0., 4., 9.]))),
                image: img,
                frame: 0,
                grayscale: rng.one_in(4),
                opacity: rng.pick(&[1., 1., 0.7]),
            })
        }
        14 => {
            let points = (0..rng.int(3, 12))
                .map(|_| point(sp(x + rng.range(0., 80.)), sp(y + rng.range(0., 60.))))
                .collect();
            let kind = if rng.one_in(2) {
                PathKind::Fill(if rng.one_in(2) { FillRule::NonZero } else { FillRule::EvenOdd })
            } else {
                PathKind::Stroke(StrokeStyle { width: sp(rng.range(0.5, 4.)), ..Default::default() })
            };
            let paint = if rng.one_in(3) {
                linear_gradient(180., linear_color_stop(color(rng), 0.), linear_color_stop(color(rng), 1.))
            } else {
                color(rng).into()
            };
            Primitive::Path(Path {
                bounds: rect(x - 4., y - 4., 88., 68.),
                clip: c,
                path: Arc::new(PathData::new(
                    vec![Contour { points, closed: matches!(kind, PathKind::Fill(_)) }],
                    kind,
                )),
                paint,
            })
        }
        _ => {
            let (wavy, t) = (rng.one_in(2), rng.pick(&[1., 1.5, 2.]));
            Primitive::Underline(Underline {
                bounds: rect(x, y, rng.range(5., 100.), if wavy { t * 3. } else { t }),
                clip: c,
                color: color(rng),
                thickness: sp(t),
                wavy,
            })
        }
    }
}

pub fn scene(rng: &mut Rng, a: &Assets, n: usize, w: f32, h: f32) -> Scene {
    let mut s = Scene::new();
    if rng.one_in(2) {
        s.push_quad(plain_quad(rect(0., 0., w, h), rect(0., 0., w, h), hsla(0.6, 0.1, 0.1, 1.)));
    }
    (0..n).for_each(|_| s.push(primitive(rng, a, w, h)));
    s
}

pub fn mutate(rng: &mut Rng, a: &Assets, s: &Scene, w: f32, h: f32) -> Scene {
    let mut out = s.clone();
    for _ in 0..rng.int(1, 5) {
        let n = out.primitives.len();
        match rng.int(0, 4) {
            0 if n > 0 => {
                let i = rng.int(0, n as i32) as usize;
                out.primitives[i] = primitive(rng, a, w, h);
            }
            1 if n > 0 => {
                out.primitives.remove(rng.int(0, n as i32) as usize);
            }
            2 if n > 0 => {
                let i = rng.int(0, n as i32) as usize;
                if let Primitive::Quad(q) = &mut out.primitives[i] {
                    q.bounds.origin.x =
                        sp(f64::from(q.bounds.origin.x.round()) as f32 + rng.pick(&[1., 0.5, -3.]));
                }
            }
            _ => {
                let i = rng.int(0, n as i32 + 1) as usize;
                out.primitives.insert(i, primitive(rng, a, w, h));
            }
        }
    }
    out
}
