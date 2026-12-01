//! The DirectWrite backend against the bundled Geist fonts.
#![cfg(windows)]

mod common;
use common::{
    add_bundled_fonts, assert_covers, assert_emoji_color_mask, assert_subpixel_variants_differ, geist,
    glyph_params, layout_id, tnum,
};
use folo_ui::text::dwrite::DirectWriteTextSystem;
use folo_ui::{
    DevicePixels, FontId, FontRun, LineLayout, Pixels, PlatformTextSystem, RenderGlyphParams, TextSystem,
    font, px,
};
use std::sync::Arc;

fn f(pixels: Pixels) -> f32 {
    pixels.into()
}

fn system() -> DirectWriteTextSystem {
    let ts = DirectWriteTextSystem::new().expect("DirectWrite");
    add_bundled_fonts(&ts);
    ts
}

fn char_params(
    ts: &DirectWriteTextSystem,
    font_id: FontId,
    ch: char,
    size: f32,
    scale: f32,
    x: u8,
) -> RenderGlyphParams {
    glyph_params(font_id, ts.glyph_for_char(font_id, ch).unwrap(), size, scale, x)
}

#[test]
fn layout_covers_text_on_character_boundaries() {
    let ts = system();
    let regular = ts.font_id(&geist(400.)).unwrap();
    for text in
        ["Hello, FOLO 0123", "best F1 · conf 0.412", "1024 × 640", "café crème", "epochs 91–100", "last…"]
    {
        let line = layout_id(&ts, regular, text, 13.);
        assert_covers(text, &line);
        assert!(line.runs.iter().all(|r| r.font_id == regular));
        assert_eq!(line.runs.iter().map(|r| r.glyphs.len()).sum::<usize>(), text.chars().count());
        assert!(line.ascent > px(0.) && line.descent > px(0.));
    }
    assert_eq!(ts.system_collection_loads(), 0);

    let cjk = "漢字のラベル · 数据集";
    let line = layout_id(&ts, regular, cjk, 13.);
    assert_covers(cjk, &line);
    let fallback: Vec<_> = line.runs.iter().filter(|r| r.font_id != regular).collect();
    assert!(!fallback.is_empty() && fallback.iter().flat_map(|r| &r.glyphs).all(|g| g.id.0 != 0));
    assert!(ts.system_collection_loads() > 0);
}

#[test]
fn runs_of_several_fonts_cover_the_text() {
    let ts = system();
    let (regular, semibold, mono) = (
        ts.font_id(&geist(400.)).unwrap(),
        ts.font_id(&geist(600.)).unwrap(),
        ts.font_id(&font("Geist Mono")).unwrap(),
    );
    assert!(regular != semibold && semibold != mono);
    let text = "é·loss 0.25 × lr";
    let runs = [
        FontRun { len: 2, font_id: semibold },
        FontRun { len: 5, font_id: regular },
        FontRun { len: text.len() - 7, font_id: mono },
    ];
    let line = ts.layout_line(text, px(13.), &runs);
    assert_covers(text, &line);
    assert_eq!(line.runs.iter().map(|r| r.font_id).collect::<Vec<_>>(), [semibold, regular, mono]);
    assert_eq!((line.runs[1].glyphs[0].index, line.runs[2].glyphs[0].index), (2, 7));
}

#[test]
fn tnum_digits_have_equal_advances() {
    let ts = system();
    let id = ts.font_id(&tnum(geist(500.))).unwrap();
    let line = layout_id(&ts, id, "0123456789", 13.);
    let xs: Vec<f32> = line.runs[0].glyphs.iter().map(|g| f(g.position.x)).chain([f(line.width)]).collect();
    let advances: Vec<f32> = xs.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(advances.iter().all(|a| (a - advances[0]).abs() < 1e-4), "{advances:?}");

    let plain = ts.font_id(&geist(500.)).unwrap();
    assert_ne!(plain, id);
    assert_ne!(layout_id(&ts, plain, "1", 13.).width, layout_id(&ts, plain, "0", 13.).width);
}

#[test]
fn widths_are_stable_and_scale_with_the_size() {
    let ts = system();
    let id = ts.font_id(&geist(400.)).unwrap();
    let text = "Training run · epoch 12 of 300 — val mAP 0.412";
    let (a, b) = (layout_id(&ts, id, text, 13.), layout_id(&ts, id, text, 13.));
    let pos = |l: &LineLayout| -> Vec<u32> {
        l.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| f(g.position.x).to_bits())).collect()
    };
    assert_eq!((f(a.width).to_bits(), pos(&a)), (f(b.width).to_bits(), pos(&b)));
    for scale in [2., 1.5] {
        let big = layout_id(&ts, id, text, 13. * scale);
        assert!((f(big.width) - f(a.width) * scale).abs() < 0.01);
    }
}

#[test]
fn metrics_and_the_text_system_helpers() {
    let platform = Arc::new(system());
    let ts = TextSystem::new(platform.clone());
    let id = ts.resolve_font(&geist(400.));
    let m = platform.font_metrics(id);
    assert!(m.units_per_em == 1000 && m.ascent > 0. && m.descent < 0. && m.cap_height > m.x_height);
    let advance = ts.advance(id, px(13.), 'm').unwrap().width;
    let width = layout_id(&*platform, id, "m", 13.).width;
    assert!((f(advance) - f(width)).abs() < 1e-4);
    assert_eq!(ts.em_advance(id, px(13.)).unwrap(), advance);
    assert!(ts.ch_width(id, px(13.)).unwrap() > px(0.));
    assert!(ts.bounding_box(id, px(13.)).size.height > ts.ascent(id, px(13.)));
    assert!(ts.glyph_blend().apply && platform.system_collection_loads() == 0);
}

#[test]
fn a_glyph_mask_fills_its_raster_bounds() {
    let ts = system();
    let id = ts.font_id(&geist(400.)).unwrap();
    let p = char_params(&ts, id, 'A', 13., 1.5, 0);
    let bounds = ts.glyph_raster_bounds(&p).unwrap();
    let cap = ts.font_metrics(id).cap_height / 1000. * 13. * 1.5;
    assert!(bounds.size.width.0 > 0 && bounds.size.height.0 > 0);
    assert!(bounds.origin.y.0 < 0 && (bounds.origin.y.0 as f32 + cap).abs() <= 1.5);
    assert!((bounds.origin.y.0 + bounds.size.height.0).abs() <= 1);
    let (sz, mask) = ts.rasterize_glyph(&p, bounds).unwrap();
    assert_eq!(sz, bounds.size);
    let (w, h) = (sz.width.0 as usize, sz.height.0 as usize);
    assert_eq!(mask.len(), w * h);
    let row = |y: usize| mask[y * w..(y + 1) * w].iter().any(|&a| a > 0);
    let col = |x: usize| (0..h).any(|y| mask[y * w + x] > 0);
    assert!(row(0) && row(h - 1) && col(0) && col(w - 1) && mask.contains(&255));
    assert_eq!(
        ts.glyph_raster_bounds(&char_params(&ts, id, ' ', 13., 1.5, 0)).unwrap().size.width,
        DevicePixels(0)
    );
}

#[test]
fn subpixel_variants_give_different_masks() {
    let ts = system();
    assert_subpixel_variants_differ(&ts, ts.font_id(&geist(400.)).unwrap());
}

#[test]
fn an_emoji_gives_a_colour_mask() {
    let ts = system();
    let regular = ts.font_id(&geist(400.)).unwrap();
    let (font_id, pixels) = assert_emoji_color_mask(&ts, regular, 16., 1.5);
    assert_ne!(font_id, regular);
    assert!(pixels.iter().any(|p| p[3] > 200 && p[2] > p[0] + 40) && pixels.iter().any(|p| p[3] == 0));
}

#[test]
fn start_and_first_layout_do_not_touch_the_system_collection() {
    let ts = system();
    for f in [
        geist(400.),
        geist(500.),
        geist(600.),
        tnum(geist(500.)),
        font("Geist Mono"),
        tnum(font("Geist Mono")),
    ] {
        ts.font_id(&f).unwrap();
    }
    let id = ts.font_id(&geist(400.)).unwrap();
    let line = layout_id(&ts, id, "Datasets · 1,204 images — 98.2% labeled", 13.);
    for g in &line.runs[0].glyphs {
        let p = glyph_params(id, g.id, 13., 1.25, 1);
        let b = ts.glyph_raster_bounds(&p).unwrap();
        if b.size.width.0 > 0 {
            ts.rasterize_glyph(&p, b).unwrap();
        }
    }
    ts.glyph_blend();
    assert_eq!(ts.system_collection_loads(), 0);
    let segoe = ts.font_id(&font("Segoe UI")).unwrap();
    assert_eq!(ts.system_collection_loads(), 1);
    assert!(layout_id(&ts, segoe, "Segoe", 13.).width > px(0.));
    assert!(ts.all_font_names().iter().any(|n| n == "Geist") && ts.system_collection_loads() == 1);
}

#[test]
fn an_unknown_family_falls_back_to_the_system_ui_font() {
    let ts = system();
    let id = ts.font_id(&font("No Such Family 1234")).unwrap();
    let ui = ts.font_id(&font(".SystemUIFont")).unwrap();
    let w = layout_id(&ts, id, "fallback", 13.).width;
    assert!(w > px(0.) && w == layout_id(&ts, ui, "fallback", 13.).width);
}

#[test]
fn rtl_and_bidi_runs_preserve_all_glyphs_and_visual_positions() {
    let ts = system();
    let regular = ts.font_id(&geist(400.)).unwrap();

    // Pure Hebrew ("שלום"): ascending visual x, descending logical offsets, RTL caret & hit-testing.
    let hebrew = "שלום";
    let line = layout_id(&ts, regular, hebrew, 14.);
    let glyphs: Vec<_> = line.runs.iter().flat_map(|r| r.glyphs.iter()).collect();
    assert_eq!(glyphs.iter().map(|g| g.index).collect::<Vec<_>>(), vec![6, 4, 2, 0]);
    let xs: Vec<f32> = glyphs.iter().map(|g| f(g.position.x)).collect();
    assert!(xs.windows(2).all(|w| w[0] < w[1]) && line.width > px(0.));
    let caret_xs: Vec<f32> = [0, 2, 4, 6, hebrew.len()].iter().map(|&ix| f(line.x_for_index(ix))).collect();
    assert_eq!((caret_xs[0], caret_xs[4]), (f(line.width), 0.0));
    assert!(caret_xs.windows(2).all(|w| w[0] > w[1]));
    assert_eq!((line.closest_index_for_x(line.width), line.closest_index_for_x(px(0.))), (0, hebrew.len()));

    // Trailing RTL ("hello שלום"): logical end sits at Hebrew left edge, Select All merges to [0..width].
    let trailing = "hello שלום";
    let tline = layout_id(&ts, regular, trailing, 14.);
    let heb_left = tline
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter())
        .find(|g| g.index >= 6)
        .map(|g| f(g.position.x))
        .unwrap();
    assert_eq!(f(tline.x_for_index(trailing.len())), heb_left);
    let spans = tline.selection_spans(0..trailing.len());
    assert!(spans.len() == 1 && f(spans[0].0) == 0.0 && (f(spans[0].1) - f(tline.width)).abs() < 0.5);
    assert_eq!(tline.closest_index_for_x(px(heb_left + 0.5)), trailing.len());
    assert_eq!(tline.closest_index_for_x(px(heb_left - 0.5)), 6);

    // Pure Arabic ("مرحبا").
    let arabic = "مرحبا";
    let line = layout_id(&ts, regular, arabic, 14.);
    let glyphs: Vec<_> = line.runs.iter().flat_map(|r| r.glyphs.iter()).collect();
    assert!(
        glyphs.len() >= 4
            && glyphs.iter().all(|g| g.index < arabic.len() && arabic.is_char_boundary(g.index))
    );
    let xs: Vec<f32> = glyphs.iter().map(|g| f(g.position.x)).collect();
    assert!(xs.windows(2).all(|w| w[0] <= w[1]) && line.width > px(0.));

    // Mixed LTR + RTL + LTR ("hello שלום world").
    let mixed = "hello שלום world";
    let line = layout_id(&ts, regular, mixed, 14.);
    let glyphs: Vec<_> = line.runs.iter().flat_map(|r| r.glyphs.iter()).collect();
    assert_eq!(glyphs.len(), mixed.chars().count());
    assert!(glyphs.iter().all(|g| g.index < mixed.len() && mixed.is_char_boundary(g.index)));
    let heb: Vec<usize> = glyphs.iter().map(|g| g.index).filter(|&ix| (6..14).contains(&ix)).collect();
    assert_eq!(heb, vec![12, 10, 8, 6]);
    let xs: Vec<f32> = glyphs.iter().map(|g| f(g.position.x)).collect();
    assert!(xs.windows(2).all(|w| w[0] < w[1]));
}
