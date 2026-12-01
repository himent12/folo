//! Painting a `Style` (`style/paint.rs`), SVG icons (`svg.rs`), images (`image.rs`), and easing (`easing.rs`).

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

fn check_card(s: f32) {
    let scene = paint(&card(), lbounds(10., 20., 100., 50.), &paint_cx(s, 1.));
    assert_eq!(scene.len(), 6, "shadow, background, four border bands");
    let mask = sbounds(0., 0., 1000. * s, 1000. * s);

    let Primitive::Shadow(shadow) = &scene.primitives[0] else { panic!("shadow first") };
    assert_eq!(shadow.bounds, sbounds(11. * s, 23. * s, 98. * s, 48. * s));
    assert_eq!(shadow.corner_radii, Corners::all(sp(8. * s)));
    assert_eq!((shadow.blur_radius, shadow.color, shadow.clip), (sp(4. * s), shadow_color(), mask));

    let Primitive::Quad(bg) = &scene.primitives[1] else { panic!("background second") };
    let outer = sbounds(10. * s, 20. * s, 100. * s, 50. * s);
    assert_eq!((bg.bounds, bg.clip, bg.background), (outer, mask, red().into()));
    assert_eq!(
        (bg.border_widths, bg.border_color, bg.corner_radii),
        (Edges::default(), Hsla { a: 0., ..red() }, Corners::all(sp(8. * s)))
    );

    let bands = [
        sbounds(10. * s, 20. * s, 100. * s, 8. * s),
        sbounds(109. * s, 28. * s, 1. * s, 34. * s),
        sbounds(10. * s, 62. * s, 100. * s, 8. * s),
        sbounds(10. * s, 28. * s, 1. * s, 34. * s),
    ];
    let border_prims = &scene.primitives[2..];
    assert_eq!(border_prims.len(), bands.len());
    for (primitive, band) in border_prims.iter().zip(bands) {
        let Primitive::Quad(q) = primitive else { panic!("border quads last") };
        assert_eq!((q.bounds, q.clip, q.border_widths), (outer, band, Edges::all(sp(s))));
        assert_eq!((q.border_color, q.background), (blue(), Hsla { a: 0., ..blue() }.into()));
        assert_eq!((q.corner_radii, q.border_style), (Corners::all(sp(8. * s)), BorderStyle::Solid));
    }
}

#[test]
fn card_paints_gpuis_primitives_at_scale_1() {
    check_card(1.0);
}

#[test]
fn card_paints_gpuis_primitives_at_scale_1_5() {
    check_card(1.5);
}

#[test]
fn radii_clamp_opacity_fades_and_masks_clip() {
    let style = Style::default().refined(StyleRefinement::default().bg(red()).rounded_full().shadow_sm());
    let scene = paint(&style, lbounds(0., 0., 40., 10.), &paint_cx(1., 0.5));
    assert_eq!(scene.len(), 3);
    let Primitive::Quad(bg) = &scene.primitives[2] else { panic!() };
    assert_eq!((bg.corner_radii, bg.background), (Corners::all(sp(5.)), red().opacity(0.5).into()));
    let Primitive::Shadow(first) = &scene.primitives[0] else { panic!() };
    assert_eq!(first.color, hsla(0., 0., 0., 0.05));

    let away = StylePaint {
        content_mask: ContentMask { bounds: lbounds(500., 500., 10., 10.) },
        ..paint_cx(1., 1.)
    };
    assert!(paint(&card(), lbounds(10., 20., 100., 50.), &away).is_empty());

    let narrow =
        StylePaint { content_mask: ContentMask { bounds: lbounds(0., 0., 30., 30.) }, ..paint_cx(2., 1.) };
    let scene = paint(&card(), lbounds(10., 20., 100., 50.), &narrow);
    let Primitive::Quad(top) = &scene.primitives[2] else { panic!() };
    assert_eq!(top.clip, sbounds(20., 40., 40., 16.));

    let clear = Style::default().refined(StyleRefinement::default().bg(transparent_black()));
    assert!(paint(&clear, lbounds(0., 0., 10., 10.), &paint_cx(1., 1.)).is_empty());
}

#[test]
fn overflow_mask_insets_by_visible_borders_on_hidden_axes() {
    let b = lbounds(10., 10., 100., 50.);
    assert_eq!(Style::default().overflow_mask(b, px(16.)), None);
    let mut s = card();
    s.overflow.y = Overflow::Hidden;
    assert_eq!(s.overflow_mask(b, px(16.)).unwrap().bounds, lbounds(11., 10., 98., 50.));
    s.overflow.x = Overflow::Hidden;
    assert_eq!(s.overflow_mask(b, px(16.)).unwrap().bounds, lbounds(11., 11., 98., 48.));
    s.border_color = Some(Hsla { a: 0., ..black() });
    assert_eq!(s.overflow_mask(b, px(16.)).unwrap().bounds, b);
}

#[test]
fn svg_sprites_center_on_their_bounds() {
    let bounds = lbounds(2., 3., 16., 16.).scale(1.5);
    assert_eq!(
        svg_sprite_bounds(bounds, size(DevicePixels(48), DevicePixels(48))),
        sbounds(3., 5., 24., 24.)
    );
}

#[test]
fn a_shadow_is_culled_by_its_unblurred_box_as_gpui_culls_it() {
    let clipped =
        StylePaint { content_mask: ContentMask { bounds: lbounds(0., 0., 100., 100.) }, ..paint_cx(1., 1.) };
    let paint_one = |offset: f32, spread: f32| {
        let mut scene = Scene::new();
        let shadow = BoxShadow {
            color: shadow_color(),
            offset: point(px(offset), px(0.)),
            blur_radius: px(8.),
            spread_radius: px(spread),
        };
        paint_shadows(&mut scene, &clipped, lbounds(101., 20., 20., 20.), Corners::default(), &[shadow]);
        scene
    };
    assert!(paint_one(0., 0.).is_empty());
    let scene = paint_one(-2., 0.);
    let Primitive::Shadow(shadow) = &scene.primitives[0] else { panic!("one shadow") };
    assert_eq!(
        (shadow.bounds, shadow.clip, shadow.blur_radius),
        (sbounds(99., 20., 20., 20.), sbounds(0., 0., 100., 100.), sp(8.))
    );
    assert_eq!(paint_one(0., 2.).len(), 1);
}

#[test]
fn offscreen_element_keeps_offset_shadow_but_culls_background_and_borders() {
    let style = Style::default().refined(
        StyleRefinement::default().bg(red()).border_1().border_color(blue()).rounded(px(4.)).shadow(vec![
            BoxShadow {
                color: shadow_color(),
                offset: point(px(-10.), px(0.)),
                blur_radius: px(4.),
                spread_radius: px(0.),
            },
        ]),
    );
    let clipped =
        StylePaint { content_mask: ContentMask { bounds: lbounds(0., 0., 100., 100.) }, ..paint_cx(1., 1.) };
    let scene = paint(&style, lbounds(105., 10., 20., 20.), &clipped);
    assert_eq!(scene.len(), 1);
    assert!(matches!(scene.primitives[0], Primitive::Shadow(_)));
}

#[test]
fn fractional_scale_border_band_touching_mask_is_not_dropped() {
    let style = Style::default().refined(StyleRefinement::default().border_1().border_color(blue()));
    let clipped = StylePaint {
        content_mask: ContentMask { bounds: lbounds(0.23456796, 0., 0.9669945, 20.) },
        ..paint_cx(1.25, 1.)
    };
    assert!(!paint(&style, lbounds(1.2015624, 0., 20., 20.), &clipped).is_empty());
}

#[derive(Default)]
struct Icons {
    loads: AtomicUsize,
}

impl AssetSource for Icons {
    fn load(&self, path: &str) -> anyhow::Result<Option<Cow<'static, [u8]>>> {
        self.loads.fetch_add(1, Ordering::Relaxed);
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
fn an_icon_at_16px_and_scale_1_5_is_a_48px_mask_with_coverage() {
    let icons = Arc::new(Icons::default());
    let renderer = SvgRenderer::new(icons.clone());
    let bounds = lbounds(3., 7., 16., 16.).scale(1.5);
    let params = RenderSvgParams::for_bounds("icons/check.svg".into(), &bounds);
    assert_eq!(params.size, size(DevicePixels(48), DevicePixels(48)));

    let mask = renderer.render(&params).unwrap().expect("the icon exists");
    assert_eq!((mask.size, mask.data.len()), (size(DevicePixels(48), DevicePixels(48)), 48 * 48));
    let covered = mask.data.iter().filter(|a| **a > 0).count();
    assert!(covered > 48 && covered < 48 * 48 / 2 && mask.data.contains(&255));

    let small = renderer
        .render(&RenderSvgParams { size: size(DevicePixels(32), DevicePixels(32)), ..params })
        .unwrap()
        .unwrap();
    assert_eq!(small.size.width, DevicePixels(32));
    assert_ne!(small.id, mask.id);
    assert_eq!(icons.loads.load(Ordering::Relaxed), 1);
}

#[test]
fn missing_assets_and_zero_sizes() {
    let renderer = SvgRenderer::new(Arc::new(Icons::default()));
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
}

#[test]
fn render_images_hold_bgra_frames_with_unique_ids() {
    let frame = |w, h, ms| {
        let mut buf = image::RgbaImage::new(w, h);
        buf.put_pixel(0, 0, image::Rgba([1, 2, 3, 4]));
        image::Frame::from_parts(buf, 0, 0, image::Delay::from_numer_denom_ms(ms, 1))
    };
    let a = RenderImage::new(vec![frame(3, 2, 40), frame(3, 2, 60)]);
    let b = RenderImage::new(vec![frame(1, 1, 0)]);
    assert_ne!(a.id, b.id);
    assert_eq!(
        (a.frame_count(), a.size(1), a.render_size(0)),
        (2, size(DevicePixels(3), DevicePixels(2)), size(px(3.), px(2.)))
    );
    assert_eq!(&a.as_bytes(0).unwrap()[..4], &[1, 2, 3, 4]);
    assert!(a.as_bytes(2).is_none());
    assert_eq!(Duration::from(a.delay(1)), Duration::from_millis(60));
}

#[test]
fn object_fit_places_an_image_as_gpui_does() {
    let bounds = lbounds(0., 0., 200., 100.);
    let image = size(DevicePixels(50), DevicePixels(50));
    for (fit, want) in [
        (ObjectFit::Fill, bounds),
        (ObjectFit::Contain, lbounds(50., 0., 100., 100.)),
        (ObjectFit::Cover, lbounds(0., -50., 200., 200.)),
        (ObjectFit::ScaleDown, lbounds(75., 25., 50., 50.)),
        (ObjectFit::None, lbounds(0., 0., 50., 50.)),
    ] {
        assert_eq!(fit.get_bounds(bounds, image), want);
    }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

#[test]
fn easings_start_at_zero_and_end_at_one() {
    let quint = ease_out_quint();
    for f in [linear as fn(f32) -> f32, quadratic, ease_in_out] {
        assert!(close(f(0.), 0.) && close(f(1.), 1.));
    }
    assert!(close(quint(0.), 0.) && close(quint(1.), 1.));
    assert!(
        close(quadratic(0.5), 0.25) && close(ease_in_out(0.25), 0.125) && close(ease_in_out(0.75), 0.875)
    );
    assert!(close(quint(0.5), 1. - 0.5f32.powi(5)));
}

#[test]
fn bounce_and_pulse() {
    let b = bounce(linear);
    assert!(close(b(0.), 0.) && close(b(0.25), 0.5) && close(b(0.5), 1.) && close(b(1.), 0.));
    let p = pulsating_between(0.4, 1.0);
    assert!(close(p(0.), 0.7) && close(p(0.25), 1.0) && close(p(0.75), 0.4));
}
