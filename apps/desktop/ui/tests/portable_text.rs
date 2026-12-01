//! The cosmic-text backend (`text/portable`) with the bundled Geist fonts.
#![cfg(any(not(windows), feature = "portable-text"))]

mod common;
use common::{
    add_bundled_fonts, assert_covers, assert_subpixel_variants_differ, geist, glyph_params, layout_id, tnum,
};
use folo_ui::text::portable::CosmicTextSystem;
use folo_ui::{
    Bounds, Font, FontId, GlyphId, Hsla, LineLayout, Pixels, PlatformTextSystem, Point, StrikethroughStyle,
    TextAlign, TextRun, TextSystem, UnderlineStyle, WindowTextSystem, blue, font, px, red, size,
};
use std::sync::Arc;
use std::time::Instant;

fn text_system() -> CosmicTextSystem {
    let ts = CosmicTextSystem::new();
    add_bundled_fonts(&ts);
    ts
}

fn layout(ts: &CosmicTextSystem, f: &Font, text: &str, size: f32) -> LineLayout {
    layout_id(ts, ts.font_id(f).unwrap(), text, size)
}

fn glyph_ids(line: &LineLayout) -> Vec<GlyphId> {
    line.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.id)).collect()
}

#[test]
fn runs_cover_the_text_with_bundled_fonts_only() {
    let ts = text_system();
    for text in
        ["Hello, world 123", "a · b", "3 × 4", "café", "1–2", "wait…", "Epoch 12 · loss 0.0451 × 3 – é…"]
    {
        for f in [geist(400.), geist(600.), font("Geist Mono")] {
            let line = layout(&ts, &f, text, 14.);
            assert_covers(text, &line);
            let distinct: std::collections::BTreeSet<_> =
                line.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.index)).collect();
            assert!(distinct.len() * 2 >= text.chars().count());
            assert!(glyph_ids(&line).iter().all(|g| g.0 != 0), "{text:?} in {}: missing glyph", f.family);
            assert!(line.ascent > px(0.) && line.descent > px(0.));
            assert!(line.runs.iter().all(|r| r.glyphs.iter().all(|g| !g.is_emoji)));
        }
    }
    assert_eq!(ts.system_font_loads(), 0);
}

#[test]
fn weights_and_families_resolve_as_css_matching() {
    let ts = text_system();
    let (regular, medium, semibold) = (
        ts.font_id(&geist(400.)).unwrap(),
        ts.font_id(&geist(500.)).unwrap(),
        ts.font_id(&geist(600.)).unwrap(),
    );
    assert!(regular != medium && medium != semibold && regular != semibold);
    assert_eq!(ts.font_id(&geist(700.)).unwrap(), semibold);
    assert_eq!(ts.font_id(&geist(450.)).unwrap(), medium);
    assert_eq!(ts.font_id(&geist(400.)).unwrap(), regular);
    assert_ne!(ts.font_id(&font("Geist Mono")).unwrap(), regular);
    assert_ne!(ts.font_id(&tnum(geist(400.))).unwrap(), regular);
    assert!(ts.all_font_names().iter().any(|n| n == "Geist Mono"));
    let m = ts.font_metrics(regular);
    assert!(m.units_per_em > 0 && m.ascent > 0. && m.descent < 0.);
    let g = ts.glyph_for_char(regular, 'm').unwrap();
    let adv = ts.advance(regular, g).unwrap().width;
    assert!(adv > 0. && ts.typographic_bounds(regular, g).unwrap().size.width == adv);
    assert_eq!(ts.system_font_loads(), 0);
}

#[test]
fn tnum_digits_have_equal_advances() {
    let ts = text_system();
    let line = layout(&ts, &tnum(geist(400.)), "0123456789", 13.);
    let xs: Vec<f32> = line.runs[0].glyphs.iter().map(|g| f32::from(g.position.x)).collect();
    assert_eq!(xs.len(), 10);
    let step = xs[1] - xs[0];
    assert!(xs.windows(2).all(|w| (w[1] - w[0] - step).abs() < 1e-3), "{xs:?}");
    assert!(
        layout(&ts, &tnum(geist(400.)), "1111", 13.).width > layout(&ts, &geist(400.), "1111", 13.).width
    );
}

#[test]
fn layout_is_reproducible_and_scales_with_size() {
    let text = "Training run 42 · mAP 0.512 – 3 × 640 px…";
    let (a, b) = (text_system(), text_system());
    let (first, again, other) = (
        layout(&a, &geist(500.), text, 14.),
        layout(&a, &geist(500.), text, 14.),
        layout(&b, &geist(500.), text, 14.),
    );
    let pos = |l: &LineLayout| -> Vec<(u32, u32, usize, u32)> {
        l.runs
            .iter()
            .flat_map(|r| {
                r.glyphs.iter().map(|g| {
                    (g.id.0, f32::from(g.position.x).to_bits(), g.index, f32::from(g.position.y).to_bits())
                })
            })
            .collect()
    };
    assert_eq!((pos(&first), pos(&first), first.width), (pos(&again), pos(&other), other.width));
    let double = layout(&a, &geist(500.), text, 28.);
    assert!((f32::from(double.width) - 2. * f32::from(first.width)).abs() < 0.5);
}

#[test]
fn masks_are_non_empty_with_sane_bounds_and_reproducible() {
    let ts = text_system();
    let id = ts.font_id(&geist(400.)).unwrap();
    let a = ts.glyph_for_char(id, 'A').unwrap();
    let p = glyph_params(id, a, 13., 1.5, 0);
    let bounds = ts.glyph_raster_bounds(&p).unwrap();
    let (w, h) = (bounds.size.width.0, bounds.size.height.0);
    assert!((8..=20).contains(&h) && (8..=20).contains(&w), "bounds {bounds:?}");
    assert!(bounds.origin.y.0 < 0 && (-1..=2).contains(&(bounds.origin.y.0 + h)), "bounds {bounds:?}");
    let (sz, mask) = ts.rasterize_glyph(&p, bounds).unwrap();
    assert_eq!((sz, mask.len()), (bounds.size, (w * h) as usize));
    assert!((mask.contains(&255) || mask.iter().filter(|&&c| c > 128).count() > 10) && mask.contains(&0));
    assert_eq!(ts.rasterize_glyph(&p, bounds).unwrap().1, mask);
    let fresh = text_system();
    let fresh_p = glyph_params(fresh.font_id(&geist(400.)).unwrap(), a, 13., 1.5, 0);
    assert_eq!(fresh.rasterize_glyph(&fresh_p, bounds).unwrap().1, mask);

    let blank = glyph_params(id, ts.glyph_for_char(id, ' ').unwrap(), 13., 1.5, 0);
    let blank_bounds = ts.glyph_raster_bounds(&blank).unwrap();
    assert!(blank_bounds.size.width.0 == 0 || blank_bounds.size.height.0 == 0);
    assert!(ts.rasterize_glyph(&blank, blank_bounds).is_err() && ts.glyph_blend().apply);
}

#[test]
fn subpixel_variants_differ() {
    let ts = text_system();
    assert_subpixel_variants_differ(&ts, ts.font_id(&geist(400.)).unwrap());
}

#[test]
fn a_missing_glyph_loads_system_fonts_lazily() {
    let ts = text_system();
    let _ = layout(&ts, &geist(400.), "plain ASCII", 14.);
    assert_eq!(ts.system_font_loads(), 0);
    let text = "数据集 训练";
    let line = layout(&ts, &geist(400.), text, 14.);
    assert_eq!(ts.system_font_loads(), 1);
    assert_covers(text, &line);
    if cfg!(windows) {
        let ids = glyph_ids(&line);
        assert!(ids.iter().filter(|g| g.0 != 0).count() >= 5, "fallback found no CJK face: {ids:?}");
        assert!(line.runs.len() >= 2 || line.runs[0].font_id != ts.font_id(&geist(400.)).unwrap());
    }
    let before = ts.font_id(&geist(400.)).unwrap();
    let _ = layout(&ts, &geist(400.), "更多", 14.);
    assert_eq!((ts.system_font_loads(), ts.font_id(&geist(400.)).unwrap()), (1, before));
}

#[test]
fn an_unknown_family_loads_system_fonts_and_errors_if_absent() {
    let ts = text_system();
    assert!(ts.font_id(&font("No Such Family 12345")).is_err());
    assert_eq!(ts.system_font_loads(), 1);
}

#[cfg(windows)]
#[test]
fn an_emoji_gives_a_colour_mask() {
    let ts = text_system();
    let base = ts.font_id(&geist(400.)).unwrap();
    common::assert_emoji_color_mask(&ts, base, 14., 1.0);
}

#[test]
#[ignore]
fn startup_cost() {
    let start = Instant::now();
    let ts = text_system();
    let line = layout(&ts, &geist(400.), "Epoch 12 / 300 · box 1.234 · cls 0.567 –", 13.);
    assert_eq!(ts.system_font_loads(), 0);
    let created = start.elapsed();
    let fallback_start = Instant::now();
    let _ = layout(&ts, &geist(400.), "数据集", 13.);
    let fallback = fallback_start.elapsed();
    assert_eq!(ts.system_font_loads(), 1);
    println!(
        "create + six Geist fonts + one {}-glyph line: {:.2} ms; first fallback: {:.1} ms",
        line.runs.iter().map(|r| r.glyphs.len()).sum::<usize>(),
        created.as_secs_f64() * 1e3,
        fallback.as_secs_f64() * 1e3
    );
}

#[test]
fn rtl_filename_with_english_reason_wraps_and_keeps_both_inks() {
    struct Recorder(Vec<(Point<Pixels>, Hsla)>);
    impl folo_ui::text::GlyphPainter for Recorder {
        fn paint_glyph(
            &mut self,
            origin: Point<Pixels>,
            _: FontId,
            _: GlyphId,
            _: Pixels,
            color: Hsla,
        ) -> anyhow::Result<()> {
            self.0.push((origin, color));
            Ok(())
        }
        fn paint_emoji(&mut self, _: Point<Pixels>, _: FontId, _: GlyphId, _: Pixels) -> anyhow::Result<()> {
            Ok(())
        }
        fn paint_underline(&mut self, _: Point<Pixels>, _: Pixels, _: &UnderlineStyle) {}
        fn paint_strikethrough(&mut self, _: Point<Pixels>, _: Pixels, _: &StrikethroughStyle) {}
        fn paint_background(&mut self, _: Bounds<Pixels>, _: Hsla) {}
    }

    let run = |len, font, color| TextRun {
        len,
        font,
        color,
        background_color: None,
        underline: None,
        strikethrough: None,
    };
    let ts = Arc::new(TextSystem::new(Arc::new(text_system())));
    let wts = WindowTextSystem::new(ts.clone());
    let (file, reason) =
        ("אx.json ", "invalid option with detailed reason text that wraps cleanly across multiple lines");
    let (name_color, error_color, wrap_w) = (blue(), red(), px(220.));
    let runs = [run(file.len(), font("Geist Mono"), name_color), run(reason.len(), geist(400.), error_color)];
    let wrapped =
        wts.shape_text(format!("{file}{reason}").into(), px(12.), &runs, Some(wrap_w), None).unwrap();
    assert_eq!(wrapped.len(), 1);
    let line = &wrapped[0];

    let xs: Vec<Pixels> = line.runs().iter().flat_map(|r| r.glyphs.iter().map(|g| g.position.x)).collect();
    assert_eq!(xs.first().copied(), Some(px(0.)));
    assert!(xs.windows(2).all(|w| w[0] <= w[1]) && !line.wrap_boundaries().is_empty());

    let mut rec = Recorder(Vec::new());
    folo_ui::text::paint_line(
        Point { x: px(0.), y: px(0.) },
        &line.unwrapped_layout,
        px(16.),
        TextAlign::Left,
        Some(wrap_w),
        line.decoration_runs(),
        line.wrap_boundaries(),
        &ts,
        Bounds::new(Point { x: px(0.), y: px(0.) }, size(px(1000.), px(1000.))),
        &mut rec,
    )
    .unwrap();

    let count_glyphs = |pred: &dyn Fn(usize) -> bool| {
        line.runs().iter().flat_map(|r| r.glyphs.iter()).filter(|g| pred(g.index)).count()
    };
    let name_glyphs: Vec<_> = rec.0.iter().filter(|(_, c)| *c == name_color).collect();
    let error_glyphs: Vec<_> = rec.0.iter().filter(|(_, c)| *c == error_color).collect();
    assert_eq!(name_glyphs.len(), count_glyphs(&|ix| ix < file.len()));
    assert_eq!(error_glyphs.len(), count_glyphs(&|ix| ix >= file.len()));
    let first_y = name_glyphs[0].0.y;
    assert!(name_glyphs.iter().all(|(p, _)| p.y == first_y));
    assert!(
        error_glyphs.iter().any(|(p, _)| p.y == first_y) && error_glyphs.iter().any(|(p, _)| p.y > first_y)
    );
    assert!(rec.0.iter().map(|(p, _)| p.x).fold(px(0.), Pixels::max) <= wrap_w + px(12.));

    let rtl = wts.shape_line("אבג".into(), px(14.), &[run("אבג".len(), geist(400.), name_color)], None);
    let rtl_xs: Vec<Pixels> = rtl.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.position.x)).collect();
    assert_eq!(rtl_xs.first().copied(), Some(px(0.)));
    let pos = [rtl.x_for_index(0), rtl.x_for_index(2), rtl.x_for_index(4), rtl.x_for_index(6)];
    assert!(pos.windows(2).all(|w| w[0] != w[1]), "{pos:?}");

    assert_eq!(
        layout(&text_system(), &font("Geist Mono"), "א\u{2029}ב.json", 12.).len,
        "א\u{2029}ב.json".len()
    );
}
