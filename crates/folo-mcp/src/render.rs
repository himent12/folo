//! `folo://runs/{id}/samples/{epoch}`: an epoch's validation samples as one annotated JPEG grid.

use std::io::Cursor;

use folo_api::BBox;
use folo_server::Store;
use image::{Rgb, RgbImage};

use crate::errors::Error;
use crate::label::view::class_color;

const COLS: u32 = 4;
const TRUTH: Rgb<u8> = Rgb([255, 255, 255]);

fn outline(img: &mut RgbImage, b: &BBox, scale: f32, ox: u32, oy: u32, color: Rgb<u8>, thick: i64) {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let [x1, y1, x2, y2] = [
        ox as i64 + (b.x1 * scale).round() as i64,
        oy as i64 + (b.y1 * scale).round() as i64,
        ox as i64 + (b.x2 * scale).round() as i64,
        oy as i64 + (b.y2 * scale).round() as i64,
    ];
    let mut put = |x: i64, y: i64| {
        if (0..w).contains(&x) && (0..h).contains(&y) {
            img.put_pixel(x as u32, y as u32, color);
        }
    };
    for t in 0..thick {
        for x in x1..=x2 {
            put(x, y1 + t);
            put(x, y2 - t);
        }
        for y in y1..=y2 {
            put(x1 + t, y);
            put(x2 - t, y);
        }
    }
}

/// Renders the grid for `run_id` at `epoch` as JPEG bytes, in cells of `tile × tile` pixels.
pub fn sample_grid(store: &dyn Store, run_id: &str, epoch: u32, tile: u32) -> Result<Vec<u8>, Error> {
    let samples = store.run_samples(run_id, Some(epoch))?.samples;
    let n = samples.len().max(1) as u32;
    let mut grid = RgbImage::from_pixel(COLS.min(n) * tile, n.div_ceil(COLS) * tile, Rgb([18, 18, 22]));
    for (i, s) in samples.iter().enumerate() {
        let (cx, cy) = ((i as u32 % COLS) * tile, (i as u32 / COLS) * tile);
        let scale = tile as f32 / s.width.max(s.height).max(1) as f32;
        let (tw, th) = ((s.width as f32 * scale).round() as u32, (s.height as f32 * scale).round() as u32);
        let (ox, oy) = (cx + (tile - tw.min(tile)) / 2, cy + (tile - th.min(tile)) / 2);
        if let Ok(data) = store.image(&s.dataset_id, &s.image_id, Some(tile))
            && let Ok(img) = image::load_from_memory(&data.bytes)
        {
            let img = img.resize_exact(tw.max(1), th.max(1), image::imageops::FilterType::Triangle).to_rgb8();
            image::imageops::replace(&mut grid, &img, ox as i64, oy as i64);
        }
        for b in &s.truth {
            outline(&mut grid, b, scale, ox, oy, TRUTH, 1);
        }
        for p in &s.pred {
            let b = BBox { class: p.class, x1: p.x1, y1: p.y1, x2: p.x2, y2: p.y2 };
            outline(&mut grid, &b, scale, ox, oy, Rgb(class_color(p.class)), 2);
        }
    }
    let mut out = Cursor::new(Vec::new());
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 80)
        .encode_image(&grid)
        .map_err(|e| Error::internal(format!("encoding the sample grid: {e}")))?;
    Ok(out.into_inner())
}
