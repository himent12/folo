//! Pixels against values computed independently from GPUI's shader formulas.

use crate::scenes::{Rng, TEST_CONTRAST, TEST_GAMMA_RATIOS, dsize, image, plain_quad, rect, scene_of, sp};
use folo_ui::raster::Renderer;
use folo_ui::*;
use std::sync::Arc;

const W: u32 = 128;
const H: u32 = 96;

fn full() -> Bounds<ScaledPixels> {
    rect(0., 0., W as f32, H as f32)
}

fn quad(b: Bounds<ScaledPixels>, bg: impl Into<Background>) -> Quad {
    plain_quad(b, full(), bg)
}

fn render(prims: impl IntoIterator<Item = Primitive>, blend: GlyphBlend) -> Framebuffer {
    let mut fb = Framebuffer::new(W, H);
    Renderer::with_threads(1).render(&scene_of(prims), blend, &mut fb);
    fb
}

fn ch(p: u32) -> [i32; 3] {
    [(p >> 16 & 0xff) as i32, (p >> 8 & 0xff) as i32, (p & 0xff) as i32]
}

fn near(p: u32, want: [f32; 3], what: &str) {
    let got = ch(p);
    for i in 0..3 {
        assert!((got[i] as f32 - want[i]).abs() <= 1.0, "{what}: got {got:?}, want {want:?}");
    }
}

fn img_prim(bounds: Bounds<ScaledPixels>, image: Arc<RenderImage>, r: f32, opacity: f32) -> Primitive {
    Primitive::Image(Image {
        bounds,
        clip: full(),
        corner_radii: Corners::all(sp(r)),
        image,
        frame: 0,
        grayscale: false,
        opacity,
    })
}

#[test]
fn missing_image_frame_is_transparent_during_job_selection() {
    let mut prim = img_prim(full(), image(&mut Rng::new(8), 16, 16, false), 0., 1.);
    let Primitive::Image(sprite) = &mut prim else { unreachable!() };
    sprite.frame = 1;
    let bg = Primitive::Quad(quad(full(), rgb(0x336699)));
    let fb = render([bg, prim], GlyphBlend::IDENTITY);
    assert!(fb.pixels.iter().all(|&value| value == 0x336699));
}

#[test]
fn quads_edges_circles_borders_and_clips() {
    // Integer-aligned opaque quad & top-left clip rule & offscreen cull.
    let fb = render([Primitive::Quad(quad(rect(10., 20., 30., 15.), rgb(0x336699)))], GlyphBlend::IDENTITY);
    for y in 0..H {
        for x in 0..W {
            assert_eq!(
                fb.pixel(x, y),
                if (10..40).contains(&x) && (20..35).contains(&y) { 0x336699 } else { 0 }
            );
        }
    }
    let mut clipped = quad(full(), white());
    clipped.clip = rect(10.5, 20., 10., 5.25);
    let fb = render([Primitive::Quad(clipped)], GlyphBlend::IDENTITY);
    for y in 0..H {
        for x in 0..W {
            assert_eq!(fb.pixel(x, y) != 0, (10..=19).contains(&x) && (20..=24).contains(&y));
        }
    }
    assert!(
        render([Primitive::Quad(quad(rect(-500., -500., 100., 100.), white()))], GlyphBlend::IDENTITY)
            .pixels
            .iter()
            .all(|&p| p == 0)
    );

    // Half-pixel centres & edge coverage.
    let fb = render([Primitive::Quad(quad(rect(10.5, 10.5, 10., 10.), white()))], GlyphBlend::IDENTITY);
    assert_eq!(
        (fb.pixel(10, 10), fb.pixel(19, 19), fb.pixel(20, 15), fb.pixel(9, 15)),
        (0xffffff, 0xffffff, 0, 0)
    );
    let mut q = quad(rect(10.25, 10., 40., 30.), white());
    (q.border_widths, q.border_color) = (Edges::all(sp(1.)), white());
    let fb = render([Primitive::Quad(q)], GlyphBlend::IDENTITY);
    near(fb.pixel(10, 25), [255. * 0.75; 3], "left");
    near(fb.pixel(11, 25), [255.; 3], "inside");
    near(fb.pixel(49, 25), [255.; 3], "right");
    assert_eq!(fb.pixel(50, 25), 0);

    // Circle coverage equals pi*r^2; bordered rounded quad outer/border/inner/corner edges.
    let mut c = quad(rect(20., 10., 60., 60.), white());
    c.corner_radii = Corners::all(sp(30.));
    let fb = render([Primitive::Quad(c)], GlyphBlend::IDENTITY);
    let sum: f64 = fb.pixels.iter().map(|&p| (p & 0xff) as f64 / 255.).sum();
    let area = std::f64::consts::PI * 900.;
    assert!((sum - area).abs() / area < 0.002);
    assert_eq!((fb.pixel(21, 40), fb.pixel(50, 11)), (fb.pixel(78, 40), fb.pixel(50, 68)));

    let mut rq = quad(rect(10.25, 10., 40., 30.), rgb(0x0000ff));
    (rq.border_widths, rq.border_color, rq.corner_radii) =
        (Edges::all(sp(2.)), rgb(0xff0000).into(), Corners::all(sp(8.)));
    let fb = render([Primitive::Quad(rq)], GlyphBlend::IDENTITY);
    near(fb.pixel(10, 25), [255. * 0.75, 0., 0.], "outer");
    near(fb.pixel(11, 25), [255., 0., 0.], "border");
    near(fb.pixel(12, 25), [255. * 0.25, 0., 255. * 0.75], "inner");
    near(fb.pixel(13, 25), [0., 0., 255.], "bg");
    assert_eq!(fb.pixel(10, 10), 0);
    let d = ((12.5f32 - 18.25).powi(2) + (12.5f32 - 18.).powi(2)).sqrt() - 8.;
    near(fb.pixel(12, 12), [255. * (0.5 - d).clamp(0., 1.), 0., 0.], "corner");
}

#[allow(clippy::excessive_precision)]
fn oklab_lerp(c0: [f32; 3], c1: [f32; 3], t: f32) -> [f32; 3] {
    let to = |c: [f32; 3]| {
        let lin = c.map(|v| v.powf(1. / 2.2));
        let l = (0.4122214708 * lin[0] + 0.5363325363 * lin[1] + 0.0514459929 * lin[2]).cbrt();
        let m = (0.2119034982 * lin[0] + 0.6806995451 * lin[1] + 0.1073969566 * lin[2]).cbrt();
        let s = (0.0883024619 * lin[0] + 0.2817188376 * lin[1] + 0.6299787005 * lin[2]).cbrt();
        [
            0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
        ]
    };
    let (a, b) = (to(c0), to(c1));
    let c = std::array::from_fn::<_, 3, _>(|i| a[i] + (b[i] - a[i]) * t);
    let l = (c[0] + 0.3963377774 * c[1] + 0.2158037573 * c[2]).powi(3);
    let m = (c[0] - 0.1055613458 * c[1] - 0.0638541728 * c[2]).powi(3);
    let s = (c[0] - 0.0894841775 * c[1] - 1.2914855480 * c[2]).powi(3);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
    .map(|v| v.max(0.).powf(2.2))
}

#[test]
fn blending_gradients_glyphs_svg_and_images() {
    // Blending rounds like the GPU.
    for (base, over, a) in [
        (0u32, 0xffffffu32, 0.5f32),
        (0x640000, 0xc80000, 0.25),
        (0x123456, 0xabcdef, 0.1),
        (0xffffff, 0, 0.35),
    ] {
        let fb = render(
            [
                Primitive::Quad(quad(full(), rgb(base))),
                Primitive::Quad(quad(rect(0., 0., 8., 8.), Hsla { a, ..rgb(over).into() })),
            ],
            GlyphBlend::IDENTITY,
        );
        let (b, o, got) = (ch(base), ch(over), ch(fb.pixel(1, 1)));
        for i in 0..3 {
            assert_eq!(got[i], (o[i] as f32 * a + b[i] as f32 * (1. - a) + 0.5).floor() as i32);
        }
    }

    // sRGB & Oklab gradients.
    let (c0, c1) = ([1., 0., 0.], [0., 0., 1.]);
    for space in [ColorSpace::Srgb, ColorSpace::Oklab] {
        let g =
            linear_gradient(90., linear_color_stop(rgb(0xff0000), 0.), linear_color_stop(rgb(0x0000ff), 1.))
                .color_space(space);
        let fb = render([Primitive::Quad(quad(rect(0., 0., 101., 20.), g))], GlyphBlend::IDENTITY);
        for x in [0u32, 50, 100] {
            let t = (x as f32 + 0.5) / 101.;
            let want = match space {
                ColorSpace::Srgb => std::array::from_fn(|i| c0[i] + (c1[i] - c0[i]) * t),
                ColorSpace::Oklab => oklab_lerp(c0, c1, t),
            };
            near(fb.pixel(x, 10), want.map(|v| v * 255.), &format!("{space} x {x}"));
        }
    }

    // Glyph masks with and without gamma/contrast correction.
    let values = [0u8, 1, 64, 128, 200, 255];
    let mask = Arc::new(AlphaMask::new(dsize(values.len() as i32, 1), values.to_vec()));
    let sprite = |color| {
        Primitive::MonoSprite(MonoSprite {
            bounds: rect(4., 4., 6., 1.),
            clip: full(),
            color,
            mask: mask.clone(),
            kind: SpriteKind::Glyph,
        })
    };
    let fb = render([sprite(white())], GlyphBlend::IDENTITY);
    for (i, &v) in values.iter().enumerate() {
        assert_eq!(ch(fb.pixel(4 + i as u32, 4))[0], v as i32);
    }
    let fb = render(
        [Primitive::Quad(quad(full(), rgb(0xffffff))), sprite(black())],
        GlyphBlend::new(TEST_GAMMA_RATIOS, TEST_CONTRAST),
    );
    for (i, &v) in values.iter().enumerate() {
        let s = v as f32 / 255.;
        let e = s * (TEST_CONTRAST + 1.) / (s * TEST_CONTRAST + 1.);
        let a = e + e * (1. - e) * (TEST_GAMMA_RATIOS[1] * e + TEST_GAMMA_RATIOS[3]);
        near(fb.pixel(4 + i as u32, 4), [255. * (1. - a); 3], "glyph");
    }

    // 2:1 SVG 2x2 average, 1:1 image copy, rounded image SDF, and zoomed image crop budget.
    let mut rng = Rng::new(8);
    let data: Vec<u8> = (0..256).map(|_| rng.int(0, 256) as u8).collect();
    let fb = render(
        [Primitive::MonoSprite(MonoSprite {
            bounds: rect(10., 20., 8., 8.),
            clip: full(),
            color: white(),
            mask: Arc::new(AlphaMask::new(dsize(16, 16), data.clone())),
            kind: SpriteKind::Svg,
        })],
        GlyphBlend::new([0.1, -0.1, 0.05, -0.05], 1.0),
    );
    for y in 0..8usize {
        for x in 0..8usize {
            let at = |dx, dy| data[(2 * y + dy) * 16 + 2 * x + dx] as f32;
            near(
                fb.pixel(10 + x as u32, 20 + y as u32),
                [(at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.; 3],
                "svg",
            );
        }
    }

    let img = image(&mut rng, 20, 10, false);
    let fb = render([img_prim(rect(30., 40., 20., 10.), img.clone(), 0., 1.)], GlyphBlend::IDENTITY);
    let bytes = img.as_bytes(0).unwrap();
    for y in 0..10u32 {
        for x in 0..20u32 {
            let i = ((y * 20 + x) * 4) as usize;
            assert_eq!(
                fb.pixel(30 + x, 40 + y),
                (bytes[i + 2] as u32) << 16 | (bytes[i + 1] as u32) << 8 | bytes[i] as u32
            );
        }
    }

    let rimg = image(&mut rng, 40, 30, false);
    let (ox, oy, w, h, r, op) = (10.0f32, 12.0f32, 40.0f32, 30.0f32, 8.0f32, 0.75f32);
    let fb = render([img_prim(rect(ox, oy, w, h), rimg.clone(), r, op)], GlyphBlend::IDENTITY);
    let bytes = rimg.as_bytes(0).unwrap();
    for y in 0..30u32 {
        for x in 0..40u32 {
            let (cx, cy) = (
                (ox + x as f32 + 0.5 - (ox + w / 2.)).abs() - w / 2. + r,
                (oy + y as f32 + 0.5 - (oy + h / 2.)).abs() - h / 2. + r,
            );
            let d = if cx > 0. && cy > 0. { (cx * cx + cy * cy).sqrt() - r } else { cx.max(cy) - r };
            let a = op * (0.5 - d).clamp(0., 1.);
            let i = ((y * 40 + x) * 4) as usize;
            near(
                fb.pixel(10 + x, 12 + y),
                [bytes[i + 2], bytes[i + 1], bytes[i]].map(|c| c as f32 * a),
                "rounded",
            );
        }
    }

    let big_img = image(&mut rng, 16, 16, false);
    let s = scene_of([img_prim(rect(-80_000., -80_000., 160_000., 160_000.), big_img.clone(), 0., 1.)]);
    let (mut rr, mut fb) = (Renderer::with_threads(1), Framebuffer::new(W, H));
    rr.render(&s, GlyphBlend::IDENTITY, &mut fb);
    assert!(rr.cache_bytes() < (W * H * 4 + 4096) as usize && fb.pixels.iter().any(|&p| p != 0));

    // Oversized images cropped to nonzero clip origins preserve exact fixed-point UV phase and
    // cache only the clipped area.
    for (bounds, clip, cx0, cy0, cw, ch) in [
        (rect(-80_000., -80_000., 160_000., 160_000.), rect(18., 22., 48., 36.), 18u32, 22u32, 48u32, 36u32),
        (rect(-100., -100., 3_000., 3_000.), rect(85., 14., 40., 44.), 85, 14, 40, 44),
        (rect(0.125, 0.25, 3_000., 2_000.), rect(18., 22., 48., 36.), 18, 22, 48, 36),
    ] {
        let full_s = scene_of([img_prim(bounds, big_img.clone(), 0., 1.)]);
        let (mut rf, mut fbf) = (Renderer::with_threads(1), Framebuffer::new(W, H));
        rf.render(&full_s, GlyphBlend::IDENTITY, &mut fbf);

        let clipped = scene_of([Primitive::Image(Image {
            bounds,
            clip,
            corner_radii: Corners::default(),
            image: big_img.clone(),
            frame: 0,
            grayscale: false,
            opacity: 1.,
        })]);
        let (mut rc, mut fbc) = (Renderer::with_threads(1), Framebuffer::new(W, H));
        rc.render(&clipped, GlyphBlend::IDENTITY, &mut fbc);
        assert!(rc.cache_bytes() < (cw * ch * 4 + 4096) as usize);
        for y in 0..H {
            for x in 0..W {
                let inside = (cx0..cx0 + cw).contains(&x) && (cy0..cy0 + ch).contains(&y);
                assert_eq!(fbc.pixel(x, y), if inside { fbf.pixel(x, y) } else { 0 }, "{bounds:?} ({x},{y})");
            }
        }
    }
}
