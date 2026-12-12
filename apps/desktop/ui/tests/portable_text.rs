//! The cosmic-text backend (`text/portable`) with the bundled Geist fonts.
#![cfg(any(not(windows), feature = "portable-text"))]

mod common;
use common::{
    add_bundled_fonts, assert_covers, assert_subpixel_variants_differ, assert_tnum_equal_advances, geist,
    glyph_params, layout_id, tnum,
};
use folo_ui::text::portable::CosmicTextSystem;
use folo_ui::{
    Bounds, Font, FontId, GlyphId, Hsla, LineLayout, Pixels, PlatformTextSystem, Point, StrikethroughStyle,
    TextAlign, TextRun, TextSystem, UnderlineStyle, WindowTextSystem, blue, font, px, red, size,
};
use std::sync::Arc;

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
fn bundled_fonts_resolution_tnum_reproducibility_and_masks() {
    let ts = text_system();
    for text in
        ["Hello, world 123", "a · b", "3 × 4", "café", "1–2", "wait…", "Epoch 12 · loss 0.0451 × 3 – é…"]
    {
        for f in [geist(400.), geist(600.), font("Geist Mono")] {
            let line = layout(&ts, &f, text, 14.);
            assert_covers(text, &line);
            assert!(
                glyph_ids(&line).iter().all(|g| g.0 != 0) && line.ascent > px(0.) && line.descent > px(0.)
            );
            assert!(line.runs.iter().all(|r| r.glyphs.iter().all(|g| !g.is_emoji)));
        }
    }

    let (regular, medium, semibold) = (
        ts.font_id(&geist(400.)).unwrap(),
        ts.font_id(&geist(500.)).unwrap(),
        ts.font_id(&geist(600.)).unwrap(),
    );
    assert!(regular != medium && medium != semibold && regular != semibold);
    assert_eq!((ts.font_id(&geist(700.)).unwrap(), ts.font_id(&geist(450.)).unwrap()), (semibold, medium));
    assert!(
        ts.font_id(&font("Geist Mono")).unwrap() != regular
            && ts.font_id(&tnum(geist(400.))).unwrap() != regular
    );
    assert!(ts.all_font_names().iter().any(|n| n == "Geist Mono"));
    let m = ts.font_metrics(regular);
    let g = ts.glyph_for_char(regular, 'm').unwrap();
    let adv = ts.advance(regular, g).unwrap().width;
    assert!(m.units_per_em > 0 && m.ascent > 0. && m.descent < 0. && adv > 0.);
    assert_eq!(ts.typographic_bounds(regular, g).unwrap().size.width, adv);
    assert_tnum_equal_advances(&ts, 400.);
    assert_subpixel_variants_differ(&ts, regular);
    assert_eq!(ts.system_font_loads(), 0);

    // Reproducibility & scaling.
    let text = "Training run 42 · mAP 0.512 – 3 × 640 px…";
    let other_ts = text_system();
    let (first, again, other) = (
        layout(&ts, &geist(500.), text, 14.),
        layout(&ts, &geist(500.), text, 14.),
        layout(&other_ts, &geist(500.), text, 14.),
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
    assert!(
        (f32::from(layout(&ts, &geist(500.), text, 28.).width) - 2. * f32::from(first.width)).abs() < 0.5
    );

    // Rasterized glyph bounds, reproducibility, and blank glyph error.
    let a = ts.glyph_for_char(regular, 'A').unwrap();
    let p = glyph_params(regular, a, 13., 1.5, 0);
    let bounds = ts.glyph_raster_bounds(&p).unwrap();
    let (w, h) = (bounds.size.width.0, bounds.size.height.0);
    assert!((8..=20).contains(&h) && (8..=20).contains(&w));
    assert!(bounds.origin.y.0 < 0 && (-1..=2).contains(&(bounds.origin.y.0 + h)));
    let (sz, mask) = ts.rasterize_glyph(&p, bounds).unwrap();
    assert!(sz == bounds.size && mask.len() == (w * h) as usize && mask.contains(&0));
    assert!(mask.contains(&255) || mask.iter().filter(|&&c| c > 128).count() > 10);
    assert_eq!(ts.rasterize_glyph(&p, bounds).unwrap().1, mask);
    let fresh_p = glyph_params(other_ts.font_id(&geist(400.)).unwrap(), a, 13., 1.5, 0);
    assert_eq!(other_ts.rasterize_glyph(&fresh_p, bounds).unwrap().1, mask);
    let blank = glyph_params(regular, ts.glyph_for_char(regular, ' ').unwrap(), 13., 1.5, 0);
    let bb = ts.glyph_raster_bounds(&blank).unwrap();
    assert!(
        (bb.size.width.0 == 0 || bb.size.height.0 == 0)
            && ts.rasterize_glyph(&blank, bb).is_err()
            && ts.glyph_blend().apply
    );
}

#[test]
fn lazy_system_fallback_unknown_family_and_emoji() {
    let ts = text_system();
    let _ = layout(&ts, &geist(400.), "plain ASCII", 14.);
    assert_eq!(ts.system_font_loads(), 0);
    let line = layout(&ts, &geist(400.), "数据集 训练", 14.);
    assert_eq!(ts.system_font_loads(), 1);
    assert_covers("数据集 训练", &line);
    if cfg!(windows) {
        assert!(glyph_ids(&line).iter().filter(|g| g.0 != 0).count() >= 5);
        assert!(line.runs.len() >= 2 || line.runs[0].font_id != ts.font_id(&geist(400.)).unwrap());
    }
    let before = ts.font_id(&geist(400.)).unwrap();
    let _ = layout(&ts, &geist(400.), "更多", 14.);
    assert_eq!((ts.system_font_loads(), ts.font_id(&geist(400.)).unwrap()), (1, before));

    let ts2 = text_system();
    assert!(ts2.font_id(&font("No Such Family 12345")).is_err() && ts2.system_font_loads() == 1);

    #[cfg(windows)]
    common::assert_emoji_color_mask(&ts, before, 14., 1.0);
}

#[test]
fn rtl_filename_with_english_reason_wraps_and_keeps_both_inks() {
    struct Recorder(Vec<(Point<Pixels>, Hsla)>);
    #[rustfmt::skip]
    impl folo_ui::text::GlyphPainter for Recorder {
        fn paint_glyph(&mut self, o: Point<Pixels>, _: FontId, _: GlyphId, _: Pixels, c: Hsla) -> anyhow::Result<()> { self.0.push((o, c)); Ok(()) }
        fn paint_emoji(&mut self, _: Point<Pixels>, _: FontId, _: GlyphId, _: Pixels) -> anyhow::Result<()> { Ok(()) }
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
    assert!(
        xs.first().copied() == Some(px(0.))
            && xs.windows(2).all(|w| w[0] <= w[1])
            && !line.wrap_boundaries().is_empty()
    );

    let mut rec = Recorder(Vec::new());
    folo_ui::text::paint_line(
        Point::default(),
        &line.unwrapped_layout,
        px(16.),
        TextAlign::Left,
        Some(wrap_w),
        line.decoration_runs(),
        line.wrap_boundaries(),
        &ts,
        Bounds::new(Point::default(), size(px(1000.), px(1000.))),
        &mut rec,
    )
    .unwrap();

    let count = |pred: fn(usize, usize) -> bool| {
        line.runs().iter().flat_map(|r| r.glyphs.iter()).filter(|g| pred(g.index, file.len())).count()
    };
    let name_g: Vec<_> = rec.0.iter().filter(|(_, c)| *c == name_color).collect();
    let err_g: Vec<_> = rec.0.iter().filter(|(_, c)| *c == error_color).collect();
    assert_eq!((name_g.len(), err_g.len()), (count(|i, f| i < f), count(|i, f| i >= f)));
    let y0 = name_g[0].0.y;
    assert!(name_g.iter().all(|(p, _)| p.y == y0));
    assert!(err_g.iter().any(|(p, _)| p.y == y0) && err_g.iter().any(|(p, _)| p.y > y0));
    assert!(rec.0.iter().map(|(p, _)| p.x).fold(px(0.), Pixels::max) <= wrap_w + px(12.));

    let rtl = wts.shape_line("אבג".into(), px(14.), &[run("אבג".len(), geist(400.), name_color)], None);
    let rtl_xs: Vec<Pixels> = rtl.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| g.position.x)).collect();
    let pos = [rtl.x_for_index(0), rtl.x_for_index(2), rtl.x_for_index(4), rtl.x_for_index(6)];
    assert!(rtl_xs.first().copied() == Some(px(0.)) && pos.windows(2).all(|w| w[0] != w[1]));
    assert_eq!(
        layout(&text_system(), &font("Geist Mono"), "א\u{2029}ב.json", 12.).len,
        "א\u{2029}ב.json".len()
    );
}
