//! Start-up cost of the DirectWrite backend on a fresh process (its own test binary):
//! `cargo test -p folo-ui --test text_dwrite_startup -- --ignored --nocapture`
#![cfg(windows)]

mod common;
use common::{add_bundled_fonts, glyph_params, layout_id};
use folo_ui::text::dwrite::DirectWriteTextSystem;
use folo_ui::{PlatformTextSystem, SUBPIXEL_VARIANTS_X, font};
use std::time::Instant;

#[test]
#[ignore = "a manual measurement: run on a fresh process with --ignored --nocapture"]
fn startup_cost() {
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();

    let t = Instant::now();
    let ts = DirectWriteTextSystem::new().unwrap();
    let create = ms(t);

    let t = Instant::now();
    add_bundled_fonts(&ts);
    let add_fonts = ms(t);

    let t = Instant::now();
    let id = ts.font_id(&font("Geist")).unwrap();
    let text = "Datasets · 1,204 images — 98.2% labeled.";
    assert_eq!(text.chars().count(), 40);
    let line = layout_id(&ts, id, text, 13.);
    let layout = ms(t);

    let t = Instant::now();
    let scale = 1.5;
    let mut pixels = 0;
    for glyph in &line.runs[0].glyphs {
        let variant_x =
            ((f32::from(glyph.position.x) * scale).fract() * SUBPIXEL_VARIANTS_X as f32).floor() as u8;
        let params = glyph_params(id, glyph.id, 13., scale, variant_x);
        let bounds = ts.glyph_raster_bounds(&params).unwrap();
        if bounds.size.width.0 > 0 && bounds.size.height.0 > 0 {
            pixels += ts.rasterize_glyph(&params, bounds).unwrap().1.len();
        }
    }
    let (raster, total) = (ms(t), ms(start));
    assert_eq!(ts.system_collection_loads(), 0);

    let t = Instant::now();
    let names = ts.all_font_names().len();
    let system_collection = ms(t);

    println!(
        "dwrite start: create {create:.2} ms, add 6 fonts {add_fonts:.2} ms, font id + layout 40 chars {layout:.2} ms, \
         rasterize {} glyphs ({pixels} px) {raster:.2} ms; total {total:.2} ms. \
         Avoided at start: system font collection {system_collection:.2} ms ({names} families).",
        line.runs[0].glyphs.len()
    );
}
