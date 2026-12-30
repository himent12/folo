//! `folo://runs/{id}/samples/{epoch}`: an epoch's validation samples as one annotated JPEG grid.

use folo_api::Sample;
use folo_server::Store;
use image::{Rgb, RgbImage};

use crate::errors::Error;
use crate::fan_out;
use crate::label::view::{class_color, encode_jpeg, fill};

const COLS: u32 = 4;
/// Images fetched, decoded and scaled at the same time.
const WORKERS: usize = 8;

fn outline(
    img: &mut RgbImage,
    [x1, y1, x2, y2]: [f32; 4],
    scale: f32,
    ox: u32,
    oy: u32,
    color: [u8; 3],
    thick: i64,
) {
    let [x1, y1, x2, y2] = [x1, y1, x2, y2].map(|v| (v * scale).round() as i64);
    let (x1, y1, x2, y2) = (
        (ox as i64).saturating_add(x1),
        (oy as i64).saturating_add(y1),
        (ox as i64).saturating_add(x2),
        (oy as i64).saturating_add(y2),
    );
    let (x2_end, y2_end) = (x2.saturating_add(1), y2.saturating_add(1));
    for (a, b, c, d) in [
        (x1, y1, x2_end, y1.saturating_add(thick)),
        (x1, y2.saturating_sub(thick).saturating_add(1), x2_end, y2_end),
        (x1, y1, x1.saturating_add(thick), y2_end),
        (x2.saturating_sub(thick).saturating_add(1), y1, x2_end, y2_end),
    ] {
        fill(img, a, b, c, d, color);
    }
}

/// Renders the grid for `run_id` at `epoch` as JPEG bytes, in cells of `tile × tile` pixels.
pub fn sample_grid(store: &dyn Store, run_id: &str, epoch: u32, tile: u32) -> Result<Vec<u8>, Error> {
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(WORKERS);
    sample_grid_with(workers, store, run_id, epoch, tile)
}

fn sample_grid_with(
    workers: usize,
    store: &dyn Store,
    run_id: &str,
    epoch: u32,
    tile: u32,
) -> Result<Vec<u8>, Error> {
    let samples = store.run_samples(run_id, Some(epoch))?.samples;
    let n = samples.len().max(1) as u32;
    let mut grid = RgbImage::from_pixel(COLS.min(n) * tile, n.div_ceil(COLS) * tile, Rgb([18, 18, 22]));
    let fit = |s: &Sample| {
        let scale = tile as f32 / s.width.max(s.height).max(1) as f32;
        (scale, (s.width as f32 * scale).round() as u32, (s.height as f32 * scale).round() as u32)
    };
    let images = fan_out::map(workers, &samples, |s| {
        let data = store.image(&s.dataset_id, &s.image_id, Some(tile)).ok()?;
        let (_, tw, th) = fit(s);
        let img = image::load_from_memory(&data.bytes).ok()?;
        Some(img.resize_exact(tw.max(1), th.max(1), image::imageops::FilterType::Triangle).to_rgb8())
    });
    for (i, (s, img)) in samples.iter().zip(images).enumerate() {
        let (cx, cy) = ((i as u32 % COLS) * tile, (i as u32 / COLS) * tile);
        let (scale, tw, th) = fit(s);
        let (ox, oy) = (cx + (tile - tw.min(tile)) / 2, cy + (tile - th.min(tile)) / 2);
        if let Some(img) = img {
            image::imageops::replace(&mut grid, &img, ox as i64, oy as i64);
        }
        for b in &s.truth {
            outline(&mut grid, [b.x1, b.y1, b.x2, b.y2], scale, ox, oy, [255; 3], 1);
        }
        for p in &s.pred {
            outline(&mut grid, [p.x1, p.y1, p.x2, p.y2], scale, ox, oy, class_color(p.class), 2);
        }
    }
    encode_jpeg(&grid, 80, "the sample grid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_is_the_same_on_any_number_of_workers() {
        let store = folo_server::MockStore::new();
        let mut grids = 0;
        for run in store.list_runs().unwrap() {
            let Ok(epoch) = store.run_samples(&run.id, None).map(|s| s.epoch) else { continue };
            let one = sample_grid_with(1, &store, &run.id, epoch, 96).unwrap();
            assert!(sample_grid_with(WORKERS, &store, &run.id, epoch, 96).unwrap() == one, "{}", run.id);
            grids += 1;
        }
        assert!(grids > 0);
    }
}
