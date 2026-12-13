//! Painting a `Style`, SVG icons, images, and easing.

use crate::{lbounds, paint_cx, sbounds, sp};
use folo_ui::{
    AssetSource, BorderStyle, Bounds, BoxShadow, ContentMask, Corners, DevicePixels, Edges, Hsla, ObjectFit,
    Overflow, Pixels, Primitive, Refineable, RenderImage, RenderSvgParams, Scene, SharedString, Style,
    StylePaint, StyleRefinement, Styled, SvgRenderer, black, blue, bounce, ease_in_out, ease_out_quint, hsla,
    linear, paint_shadows, point, pulsating_between, px, quadratic, red, size, svg_sprite_bounds,
    transparent_black,
};
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn shadow_color() -> Hsla {
    hsla(0., 0., 0., 0.25)
}

fn card() -> Style {
    Style::default().refined(
        StyleRefinement::default().bg(red()).border_1().border_color(blue()).rounded(px(8.)).shadow(vec![
            BoxShadow {
                color: shadow_color(),
                offset: point(px(0.), px(2.)),
                blur_radius: px(4.),
                spread_radius: px(-1.),
            },
        ]),
    )
}

fn paint(style: &Style, bounds: Bounds<Pixels>, cx: &StylePaint) -> Scene {
    let mut scene = Scene::new();
    style.paint_before_children(bounds, cx, &mut scene);
    style.paint_after_children(bounds, cx, &mut scene);
    scene
}

#[test]
fn card_painting_radii_opacity_culling_and_overflow_masks() {
    for s in [1.0f32, 1.5] {
        let scene = paint(&card(), lbounds(10., 20., 100., 50.), &paint_cx(s, 1.));
        assert_eq!(scene.len(), 6);
        let mask = sbounds(0., 0., 1000. * s, 1000. * s);
        let Primitive::Shadow(sh) = &scene.primitives[0] else { panic!("shadow first") };
        assert_eq!(
            (sh.bounds, sh.corner_radii, sh.blur_radius, sh.color, sh.clip),
            (
                sbounds(11. * s, 23. * s, 98. * s, 48. * s),
                Corners::all(sp(8. * s)),
                sp(4. * s),
                shadow_color(),
                mask
            )
        );
        let Primitive::Quad(bg) = &scene.primitives[1] else { panic!("bg second") };
        let outer = sbounds(10. * s, 20. * s, 100. * s, 50. * s);
        assert_eq!(
            (bg.bounds, bg.clip, bg.background, bg.border_widths, bg.border_color, bg.corner_radii),
            (outer, mask, red().into(), Edges::default(), Hsla { a: 0., ..red() }, Corners::all(sp(8. * s)))
        );
        let bands = [
            sbounds(10. * s, 20. * s, 100. * s, 8. * s),
            sbounds(109. * s, 28. * s, 1. * s, 34. * s),
            sbounds(10. * s, 62. * s, 100. * s, 8. * s),
            sbounds(10. * s, 28. * s, 1. * s, 34. * s),
        ];
        for (prim, band) in scene.primitives[2..].iter().zip(bands) {
            let Primitive::Quad(q) = prim else { panic!("border quad") };
            assert_eq!(
                (
                    q.bounds,
                    q.clip,
                    q.border_widths,
                    q.border_color,
                    q.background,
                    q.corner_radii,
                    q.border_style
                ),
                (
                    outer,
                    band,
                    Edges::all(sp(s)),
                    blue(),
                    Hsla { a: 0., ..blue() }.into(),
                    Corners::all(sp(8. * s)),
                    BorderStyle::Solid
                )
            );
        }
    }

    // Radii clamp, opacity fade, mask clipping, transparent bg.
    let st = Style::default().refined(StyleRefinement::default().bg(red()).rounded_full().shadow_sm());
    let scene = paint(&st, lbounds(0., 0., 40., 10.), &paint_cx(1., 0.5));
    let Primitive::Shadow(first) = &scene.primitives[0] else { panic!() };
    let Primitive::Quad(bg) = &scene.primitives[2] else { panic!() };
    assert_eq!(
        (scene.len(), bg.corner_radii, bg.background, first.color),
        (3, Corners::all(sp(5.)), red().opacity(0.5).into(), hsla(0., 0., 0., 0.05))
    );

    let away = StylePaint {
        content_mask: ContentMask { bounds: lbounds(500., 500., 10., 10.) },
        ..paint_cx(1., 1.)
    };
    assert!(paint(&card(), lbounds(10., 20., 100., 50.), &away).is_empty());
    let narrow =
        StylePaint { content_mask: ContentMask { bounds: lbounds(0., 0., 30., 30.) }, ..paint_cx(2., 1.) };
    let Primitive::Quad(top) = &paint(&card(), lbounds(10., 20., 100., 50.), &narrow).primitives[2] else {
        panic!()
    };
    assert_eq!(top.clip, sbounds(20., 40., 40., 16.));
    assert!(
        paint(
            &Style::default().refined(StyleRefinement::default().bg(transparent_black())),
            lbounds(0., 0., 10., 10.),
            &paint_cx(1., 1.)
        )
        .is_empty()
    );

    // Overflow mask insets by visible borders on hidden axes.
    let b = lbounds(10., 10., 100., 50.);
    assert_eq!(Style::default().overflow_mask(b, px(16.)), None);
    let mut s = card();
    s.overflow.y = Overflow::Hidden;
    assert_eq!(s.overflow_mask(b, px(16.)).unwrap().bounds, lbounds(11., 10., 98., 50.));
    s.overflow.x = Overflow::Hidden;
    assert_eq!(s.overflow_mask(b, px(16.)).unwrap().bounds, lbounds(11., 11., 98., 48.));
    s.border_color = Some(Hsla { a: 0., ..black() });
    assert_eq!(s.overflow_mask(b, px(16.)).unwrap().bounds, b);

    // Shadow unblurred culling, offscreen shadow survival, fractional border band survival.
    let clipped =
        StylePaint { content_mask: ContentMask { bounds: lbounds(0., 0., 100., 100.) }, ..paint_cx(1., 1.) };
    let paint_sh = |offset, spread| {
        let mut sc = Scene::new();
        paint_shadows(
            &mut sc,
            &clipped,
            lbounds(101., 20., 20., 20.),
            Corners::default(),
            &[BoxShadow {
                color: shadow_color(),
                offset: point(px(offset), px(0.)),
                blur_radius: px(8.),
                spread_radius: px(spread),
            }],
        );
        sc
    };
    assert!(paint_sh(0., 0.).is_empty() && paint_sh(0., 2.).len() == 1);
    let Primitive::Shadow(sh) = &paint_sh(-2., 0.).primitives[0] else { panic!() };
    assert_eq!(
        (sh.bounds, sh.clip, sh.blur_radius),
        (sbounds(99., 20., 20., 20.), sbounds(0., 0., 100., 100.), sp(8.))
    );

    let off = Style::default().refined(
        StyleRefinement::default().bg(red()).border_1().border_color(blue()).rounded(px(4.)).shadow(vec![
            BoxShadow {
                color: shadow_color(),
                offset: point(px(-10.), px(0.)),
                blur_radius: px(4.),
                spread_radius: px(0.),
            },
        ]),
    );
    let sc = paint(&off, lbounds(105., 10., 20., 20.), &clipped);
    assert!(sc.len() == 1 && matches!(sc.primitives[0], Primitive::Shadow(_)));

    let frac_clip = StylePaint {
        content_mask: ContentMask { bounds: lbounds(0.23456796, 0., 0.9669945, 20.) },
        ..paint_cx(1.25, 1.)
    };
    assert!(
        !paint(
            &Style::default().refined(StyleRefinement::default().border_1().border_color(blue())),
            lbounds(1.2015624, 0., 20., 20.),
            &frac_clip
        )
        .is_empty()
    );
}

#[derive(Default)]
struct Icons(AtomicUsize);
impl AssetSource for Icons {
    fn load(&self, path: &str) -> anyhow::Result<Option<Cow<'static, [u8]>>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(match path {
            "icons/check.svg" => Some(Cow::Borrowed(include_bytes!("../../../assets/icons/check.svg"))),
            "icons/logo-mark.svg" => {
                Some(Cow::Borrowed(include_bytes!("../../../assets/icons/logo-mark.svg")))
            }
            _ => None,
        })
    }
    fn list(&self, _: &str) -> anyhow::Result<Vec<SharedString>> {
        Ok(vec!["icons/check.svg".into(), "icons/logo-mark.svg".into()])
    }
}

#[test]
fn svg_images_object_fit_and_easings() {
    let bounds = lbounds(2., 3., 16., 16.).scale(1.5);
    assert_eq!(
        svg_sprite_bounds(bounds, size(DevicePixels(48), DevicePixels(48))),
        sbounds(3., 5., 24., 24.)
    );

    let icons = Arc::new(Icons::default());
    let renderer = SvgRenderer::new(icons.clone());
    let params = RenderSvgParams::for_bounds("icons/check.svg".into(), &lbounds(3., 7., 16., 16.).scale(1.5));
    assert_eq!(params.size, size(DevicePixels(48), DevicePixels(48)));
    let mask = renderer.render(&params).unwrap().unwrap();
    let covered = mask.data.iter().filter(|a| **a > 0).count();
    assert!(
        mask.size == size(DevicePixels(48), DevicePixels(48))
            && mask.data.len() == 48 * 48
            && covered > 48
            && covered < 48 * 48 / 2
            && mask.data.contains(&255)
    );
    let small = renderer
        .render(&RenderSvgParams { size: size(DevicePixels(32), DevicePixels(32)), ..params })
        .unwrap()
        .unwrap();
    assert!(
        small.size.width == DevicePixels(32) && small.id != mask.id && icons.0.load(Ordering::Relaxed) == 1
    );

    let svg = |p: &'static str, w, h| RenderSvgParams {
        path: p.into(),
        size: size(DevicePixels(w), DevicePixels(h)),
    };
    assert!(renderer.render(&svg("icons/nope.svg", 8, 8)).unwrap().is_none());
    assert!(renderer.render(&svg("icons/check.svg", 0, 8)).is_err());
    assert!(SvgRenderer::new(Arc::new(())).render(&svg("icons/nope.svg", 8, 8)).unwrap().is_none());
    assert_eq!(
        renderer.render(&svg("icons/logo-mark.svg", 40, 40)).unwrap().unwrap().size.width,
        DevicePixels(40)
    );

    // RenderImage + ObjectFit.
    let frame = |w, h, ms| {
        let mut buf = image::RgbaImage::new(w, h);
        buf.put_pixel(0, 0, image::Rgba([1, 2, 3, 4]));
        image::Frame::from_parts(buf, 0, 0, image::Delay::from_numer_denom_ms(ms, 1))
    };
    let (a, b) =
        (RenderImage::new(vec![frame(3, 2, 40), frame(3, 2, 60)]), RenderImage::new(vec![frame(1, 1, 0)]));
    assert!(
        a.id != b.id
            && a.frame_count() == 2
            && a.size(1) == size(DevicePixels(3), DevicePixels(2))
            && a.render_size(0) == size(px(3.), px(2.))
    );
    assert!(
        a.as_bytes(0).unwrap()[..4] == [1, 2, 3, 4]
            && a.as_bytes(2).is_none()
            && Duration::from(a.delay(1)) == Duration::from_millis(60)
    );

    let (b, img) = (lbounds(0., 0., 200., 100.), size(DevicePixels(50), DevicePixels(50)));
    for (fit, want) in [
        (ObjectFit::Fill, b),
        (ObjectFit::Contain, lbounds(50., 0., 100., 100.)),
        (ObjectFit::Cover, lbounds(0., -50., 200., 200.)),
        (ObjectFit::ScaleDown, lbounds(75., 25., 50., 50.)),
        (ObjectFit::None, lbounds(0., 0., 50., 50.)),
    ] {
        assert_eq!(fit.get_bounds(b, img), want);
    }

    // Easings.
    let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
    let quint = ease_out_quint();
    for f in [linear as fn(f32) -> f32, quadratic, ease_in_out] {
        assert!(close(f(0.), 0.) && close(f(1.), 1.));
    }
    assert!(close(quint(0.), 0.) && close(quint(1.), 1.) && close(quint(0.5), 1. - 0.5f32.powi(5)));
    assert!(
        close(quadratic(0.5), 0.25) && close(ease_in_out(0.25), 0.125) && close(ease_in_out(0.75), 0.875)
    );
    let (bn, pu) = (bounce(linear), pulsating_between(0.4, 1.0));
    assert!(close(bn(0.), 0.) && close(bn(0.25), 0.5) && close(bn(0.5), 1.) && close(bn(1.), 0.));
    assert!(close(pu(0.), 0.7) && close(pu(0.25), 1.0) && close(pu(0.75), 0.4));
}
