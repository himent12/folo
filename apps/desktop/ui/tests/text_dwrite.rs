//! The DirectWrite backend against the bundled Geist fonts.
#![cfg(windows)]

mod common;
use common::{
    add_bundled_fonts, assert_covers, assert_emoji_color_mask, assert_subpixel_variants_differ,
    assert_tnum_equal_advances, geist, glyph_params, layout_id, tnum,
};
use folo_ui::text::dwrite::DirectWriteTextSystem;
use folo_ui::{
    DevicePixels, FontId, FontRun, LineLayout, Pixels, PlatformTextSystem, RenderGlyphParams, TextSystem,
    font, px,
};
use std::sync::Arc;

fn f(p: Pixels) -> f32 {
    p.into()
}

fn system() -> DirectWriteTextSystem {
    let ts = DirectWriteTextSystem::new().expect("DirectWrite");
    add_bundled_fonts(&ts);
    ts
}

fn char_params(
    ts: &DirectWriteTextSystem,
    id: FontId,
    ch: char,
    sz: f32,
    sc: f32,
    x: u8,
) -> RenderGlyphParams {
    glyph_params(id, ts.glyph_for_char(id, ch).unwrap(), sz, sc, x)
}

#[test]
fn bundled_layout_runs_tnum_metrics_and_masks() {
    let platform = Arc::new(system());
    let ts = TextSystem::new(platform.clone());
    let regular = ts.resolve_font(&geist(400.));
    for text in
        ["Hello, FOLO 0123", "best F1 · conf 0.412", "1024 × 640", "café crème", "epochs 91–100", "last…"]
    {
        let line = layout_id(&*platform, regular, text, 13.);
        assert_covers(text, &line);
        assert!(
            line.runs.iter().all(|r| r.font_id == regular) && line.ascent > px(0.) && line.descent > px(0.)
        );
        assert_eq!(line.runs.iter().map(|r| r.glyphs.len()).sum::<usize>(), text.chars().count());
    }

    // Multiple font runs, tnum, scaling, metrics, and lazy system collection.
    let (semibold, mono) =
        (platform.font_id(&geist(600.)).unwrap(), platform.font_id(&font("Geist Mono")).unwrap());
    assert!(regular != semibold && semibold != mono);
    let text = "é·loss 0.25 × lr";
    let runs = [
        FontRun { len: 2, font_id: semibold },
        FontRun { len: 5, font_id: regular },
        FontRun { len: text.len() - 7, font_id: mono },
    ];
    let line = platform.layout_line(text, px(13.), &runs);
    assert_covers(text, &line);
    assert_eq!(line.runs.iter().map(|r| r.font_id).collect::<Vec<_>>(), [semibold, regular, mono]);
    assert_eq!((line.runs[1].glyphs[0].index, line.runs[2].glyphs[0].index), (2, 7));

    for font_spec in [geist(500.), tnum(geist(500.)), tnum(font("Geist Mono"))] {
        platform.font_id(&font_spec).unwrap();
    }

    assert_tnum_equal_advances(&*platform, 500.);
    assert_subpixel_variants_differ(&*platform, regular);

    let sample = "Training run · epoch 12 of 300 — val mAP 0.412";
    let (a, b) = (layout_id(&*platform, regular, sample, 13.), layout_id(&*platform, regular, sample, 13.));
    let pos = |l: &LineLayout| -> Vec<u32> {
        l.runs.iter().flat_map(|r| r.glyphs.iter().map(|g| f(g.position.x).to_bits())).collect()
    };
    assert_eq!((f(a.width).to_bits(), pos(&a)), (f(b.width).to_bits(), pos(&b)));
    for scale in [2., 1.5] {
        assert!(
            (f(layout_id(&*platform, regular, sample, 13. * scale).width) - f(a.width) * scale).abs() < 0.01
        );
    }

    let m = platform.font_metrics(regular);
    assert!(m.units_per_em == 1000 && m.ascent > 0. && m.descent < 0. && m.cap_height > m.x_height);
    let advance = ts.advance(regular, px(13.), 'm').unwrap().width;
    assert!((f(advance) - f(layout_id(&*platform, regular, "m", 13.).width)).abs() < 1e-4);
    assert!(
        ts.em_advance(regular, px(13.)).unwrap() == advance
            && ts.ch_width(regular, px(13.)).unwrap() > px(0.)
    );
    assert!(
        ts.bounding_box(regular, px(13.)).size.height > ts.ascent(regular, px(13.)) && ts.glyph_blend().apply
    );

    // Glyph mask fills raster bounds tightly; space has zero width; still zero system collection loads.
    let p = char_params(&platform, regular, 'A', 13., 1.5, 0);
    let bounds = platform.glyph_raster_bounds(&p).unwrap();
    let cap = m.cap_height / 1000. * 13. * 1.5;
    assert!(bounds.size.width.0 > 0 && bounds.size.height.0 > 0);
    assert!(bounds.origin.y.0 < 0 && (bounds.origin.y.0 as f32 + cap).abs() <= 1.5);
    assert!((bounds.origin.y.0 + bounds.size.height.0).abs() <= 1);
    let (sz, mask) = platform.rasterize_glyph(&p, bounds).unwrap();
    let (w, h) = (sz.width.0 as usize, sz.height.0 as usize);
    assert!(sz == bounds.size && mask.len() == w * h && mask.contains(&255));
    let row = |y: usize| mask[y * w..(y + 1) * w].iter().any(|&a| a > 0);
    let col = |x: usize| (0..h).any(|y| mask[y * w + x] > 0);
    assert!(row(0) && row(h - 1) && col(0) && col(w - 1));
    assert_eq!(
        platform.glyph_raster_bounds(&char_params(&platform, regular, ' ', 13., 1.5, 0)).unwrap().size.width,
        DevicePixels(0)
    );
    assert_eq!(platform.system_collection_loads(), 0);
}

#[test]
fn fallback_system_collection_emoji_and_bidi() {
    let ts = system();
    let regular = ts.font_id(&geist(400.)).unwrap();

    // System collection loads lazily on CJK on a fresh backend before any system family lookup.
    let cjk_ts = system();
    let cjk_reg = cjk_ts.font_id(&geist(400.)).unwrap();
    assert_eq!(cjk_ts.system_collection_loads(), 0);
    let cjk = "漢字のラベル · 数据集";
    let line = layout_id(&cjk_ts, cjk_reg, cjk, 13.);
    assert_eq!(cjk_ts.system_collection_loads(), 1);
    assert_covers(cjk, &line);
    let fb: Vec<_> = line.runs.iter().filter(|r| r.font_id != cjk_reg).collect();
    assert!(!fb.is_empty() && fb.iter().flat_map(|r| &r.glyphs).all(|g| g.id.0 != 0));

    // System collection loads lazily on Segoe UI, unknown family, and emoji.
    let segoe = ts.font_id(&font("Segoe UI")).unwrap();
    assert!(ts.system_collection_loads() == 1 && layout_id(&ts, segoe, "Segoe", 13.).width > px(0.));
    assert!(ts.all_font_names().iter().any(|n| n == "Geist") && ts.system_collection_loads() == 1);

    let unknown = ts.font_id(&font("No Such Family 1234")).unwrap();
    let ui = ts.font_id(&font(".SystemUIFont")).unwrap();
    let w = layout_id(&ts, unknown, "fallback", 13.).width;
    assert!(w > px(0.) && w == layout_id(&ts, ui, "fallback", 13.).width);

    let (efont, pixels) = assert_emoji_color_mask(&ts, regular, 16., 1.5);
    assert!(
        efont != regular
            && pixels.iter().any(|p| p[3] > 200 && p[2] > p[0] + 40)
            && pixels.iter().any(|p| p[3] == 0)
    );

    // Pure Hebrew, trailing RTL, pure Arabic, and mixed LTR+RTL+LTR.
    let hebrew = "שלום";
    let line = layout_id(&ts, regular, hebrew, 14.);
    let glyphs: Vec<_> = line.runs.iter().flat_map(|r| r.glyphs.iter()).collect();
    let xs: Vec<f32> = glyphs.iter().map(|g| f(g.position.x)).collect();
    let carets: Vec<f32> = [0, 2, 4, 6, hebrew.len()].iter().map(|&ix| f(line.x_for_index(ix))).collect();
    assert_eq!(glyphs.iter().map(|g| g.index).collect::<Vec<_>>(), [6, 4, 2, 0]);
    assert!(xs.windows(2).all(|w| w[0] < w[1]) && carets.windows(2).all(|w| w[0] > w[1]));
    assert_eq!((carets[0], carets[4]), (f(line.width), 0.));
    assert_eq!((line.closest_index_for_x(line.width), line.closest_index_for_x(px(0.))), (0, hebrew.len()));

    let trailing = "hello שלום";
    let tline = layout_id(&ts, regular, trailing, 14.);
    let heb_left = tline
        .runs
        .iter()
        .flat_map(|r| r.glyphs.iter())
        .find(|g| g.index >= 6)
        .map(|g| f(g.position.x))
        .unwrap();
    let spans = tline.selection_spans(0..trailing.len());
    assert!(
        f(tline.x_for_index(trailing.len())) == heb_left
            && spans.len() == 1
            && f(spans[0].0) == 0.
            && (f(spans[0].1) - f(tline.width)).abs() < 0.5
    );
    assert_eq!(
        (tline.closest_index_for_x(px(heb_left + 0.5)), tline.closest_index_for_x(px(heb_left - 0.5))),
        (trailing.len(), 6)
    );

    let arabic = "مرحبا";
    let line = layout_id(&ts, regular, arabic, 14.);
    let glyphs: Vec<_> = line.runs.iter().flat_map(|r| r.glyphs.iter()).collect();
    assert!(
        glyphs.len() >= 4
            && glyphs.iter().all(|g| g.index < arabic.len() && arabic.is_char_boundary(g.index))
    );
    assert!(
        glyphs.iter().map(|g| f(g.position.x)).collect::<Vec<_>>().windows(2).all(|w| w[0] <= w[1])
            && line.width > px(0.)
    );

    let mixed = "hello שלום world";
    let line = layout_id(&ts, regular, mixed, 14.);
    let glyphs: Vec<_> = line.runs.iter().flat_map(|r| r.glyphs.iter()).collect();
    assert_eq!(glyphs.len(), mixed.chars().count());
    assert_eq!(
        glyphs.iter().map(|g| g.index).filter(|&i| (6..14).contains(&i)).collect::<Vec<_>>(),
        [12, 10, 8, 6]
    );
    assert!(glyphs.iter().map(|g| f(g.position.x)).collect::<Vec<_>>().windows(2).all(|w| w[0] < w[1]));
}
