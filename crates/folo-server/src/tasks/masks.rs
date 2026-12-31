//! Masks of one image, as run lengths or outlines.

use std::sync::atomic::{AtomicUsize, Ordering};

use folo_api::{Mask, MaskFormat};
use folo_data::Letterbox;
use folo_data::dataset::seg::BitMask;
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::segment::{SegDetection, SegOutput, SegPredictConfig, mask_polygons, postprocess};
use rayon::prelude::*;

use super::options::{DEFAULT_MASK_SIZE, OutputOptions};
use crate::engine::engine_error;
use crate::error::{Error, Result};

/// Memory that the masks of one request may take, if it finds as many objects as it may keep.
const MAX_MASK_BYTES: u64 = 512 << 20;

/// Numbers that the run lengths or outlines of one response may have together: roughly 100 MB of JSON. Masks with
/// very ragged edges can need more of them than their cells have bytes.
const MAX_MASK_NUMBERS: usize = 16 << 20;

/// How to turn a network's output into objects with masks.
pub(super) struct Config {
    seg: SegPredictConfig,
    format: MaskFormat,
    /// Size of the grid that masks are drawn on.
    grid: [u32; 2],
}

impl Config {
    /// For an image of the size `image`. Fails when `max_det` masks of it could take too much memory.
    pub(super) fn new(image: [u32; 2], options: &OutputOptions, nms: NmsConfig) -> Result<Self> {
        let grid = mask_grid(image, options.mask_size.unwrap_or(DEFAULT_MASK_SIZE), nms.max_det)?;
        let def = SegPredictConfig::default();
        let mask_threshold = options.mask_threshold.unwrap_or(def.mask_threshold);
        let seg = SegPredictConfig { nms, mask_threshold, ..def };
        Ok(Self { seg, format: options.mask_format.unwrap_or_default(), grid })
    }

    /// The objects of the image, best first, and the mask of each.
    pub(super) fn finish(
        &self,
        out: &SegOutput,
        letterbox: &Letterbox,
    ) -> Result<(Vec<Detection>, Vec<Mask>)> {
        let on_image = ToImage::new(letterbox.orig, self.grid);
        let found = postprocess(out, &[resized(letterbox, self.grid)], &self.seg).map_err(engine_error)?;
        convert_all(found.into_iter().flatten().collect(), self.format, &on_image, MAX_MASK_NUMBERS)
    }
}

/// The objects in pixels of the image, and their masks. Fails when the masks have more than `most` numbers together.
fn convert_all(
    found: Vec<SegDetection>,
    format: MaskFormat,
    on_image: &ToImage,
    most: usize,
) -> Result<(Vec<Detection>, Vec<Mask>)> {
    let numbers = AtomicUsize::new(0);
    // Each mask is freed as soon as it is converted.
    found
        .into_par_iter()
        .map(|SegDetection { mut detection, mask, .. }| {
            let b = &mut detection.bbox;
            [b.x1, b.y1] = on_image.point([b.x1, b.y1]);
            [b.x2, b.y2] = on_image.point([b.x2, b.y2]);
            let mask = convert(&mask, format, on_image);
            let new = mask.counts.iter().map(Vec::len).sum::<usize>()
                + mask.polygons.iter().flatten().map(Vec::len).sum::<usize>();
            if numbers.fetch_add(new, Ordering::Relaxed) + new > most {
                return Err(Error::payload_too_large(format!(
                    "the masks of this image take more than {most} numbers"
                ))
                .hint("lower `mask_size` or `max_det`, or raise `conf`"));
            }
            Ok((detection, mask))
        })
        .collect()
}

/// The size of the grid for the masks of an image: the image's own, unless its longest side is above `limit`.
fn mask_grid(image: [u32; 2], limit: u32, max_det: usize) -> Result<[u32; 2]> {
    let longest = image[0].max(image[1]);
    let scale = (f64::from(limit) / f64::from(longest)).min(1.0);
    let grid @ [w, h] = image.map(|v| ((f64::from(v) * scale).round() as u32).max(1));
    let bytes = u64::from(w.div_ceil(64)) * 8 * u64::from(h);
    if bytes.saturating_mul(max_det as u64) > MAX_MASK_BYTES {
        let (most, side) = (MAX_MASK_BYTES >> 20, w.max(h));
        return Err(Error::invalid_body(format!(
            "field `max_det`: {max_det} masks of {w}x{h} can take more than {most} MiB"
        ))
        .hint(format!("lower `max_det` to {}, or `mask_size` below {side}", MAX_MASK_BYTES / bytes)));
    }
    Ok(grid)
}

/// `lb` for the same image resized to `size`.
fn resized(lb: &Letterbox, size: [u32; 2]) -> Letterbox {
    let ratio = [0, 1]
        .map(|i| if size[i] == lb.orig[i] { lb.ratio[i] } else { lb.resized[i] as f32 / size[i] as f32 });
    Letterbox { orig: size, ratio, ..*lb }
}

/// The way from the grid of the masks to the pixels of the image.
struct ToImage {
    /// Size of a grid cell in pixels of the image.
    cell: [f32; 2],
    image: [f32; 2],
}

impl ToImage {
    fn new(image: [u32; 2], grid: [u32; 2]) -> Self {
        let image = image.map(|v| v as f32);
        Self { cell: [0, 1].map(|i| image[i] / grid[i] as f32), image }
    }

    /// A point of the grid in pixels of the image. Rounding would put some points of the far edges just outside of it.
    fn point(&self, p: [f32; 2]) -> [f32; 2] {
        [0, 1].map(|i| (p[i] * self.cell[i]).min(self.image[i]))
    }
}

fn convert(mask: &BitMask, format: MaskFormat, on_image: &ToImage) -> Mask {
    let area = mask.count() as f64 * f64::from(on_image.cell[0]) * f64::from(on_image.cell[1]);
    match format {
        MaskFormat::Rle => Mask {
            area,
            size: Some([mask.height() as u32, mask.width() as u32]),
            counts: Some(run_lengths(mask)),
            polygons: None,
        },
        MaskFormat::Polygons => {
            let flat = |p: Vec<[f32; 2]>| p.into_iter().flat_map(|p| on_image.point(p)).collect();
            Mask {
                area,
                polygons: Some(mask_polygons(mask).into_iter().map(flat).collect()),
                ..Default::default()
            }
        }
    }
}

/// COCO's uncompressed run lengths ([`Mask::counts`]).
fn run_lengths(mask: &BitMask) -> Vec<u32> {
    let (w, h) = (mask.width(), mask.height());
    let (mut counts, mut inside, mut run) = (Vec::new(), false, 0);
    let mut add = |value: bool, cells: usize| {
        if cells == 0 {
            return;
        }
        if value != inside {
            counts.push(run);
            (inside, run) = (value, 0);
        }
        run += cells as u32;
    };
    match mask.bounds() {
        Some([left, top, right, bottom]) => {
            add(false, left * h);
            for x in left..right {
                add(false, top);
                (top..bottom).for_each(|y| add(mask.get(x, y), 1));
                add(false, h - bottom);
            }
            add(false, (w - right) * h);
        }
        None => add(false, w * h),
    }
    counts.push(run);
    counts
}

#[cfg(test)]
mod tests {
    use folo_vision::boxes::Xyxy;

    use super::*;

    #[test]
    fn run_lengths_go_down_the_columns() {
        let mut mask = BitMask::new(4, 3);
        for (x, y) in [(1, 1), (1, 2), (2, 0), (3, 2)] {
            mask.fill_span(y, x, x + 1);
        }
        assert_eq!(run_lengths(&mask), [4, 3, 4, 1]);
        mask.fill_span(0, 0, 1);
        assert_eq!(run_lengths(&mask), [0, 1, 3, 3, 4, 1], "the first count is of cells outside");
        assert_eq!(run_lengths(&BitMask::new(4, 3)), [12]);
    }

    #[test]
    fn masks_with_too_many_numbers_are_refused() {
        let object = |x: usize| {
            let mut mask = BitMask::new(4, 3);
            mask.fill_span(1, x, x + 1);
            let bbox = Xyxy::new(x as f32, 1.0, x as f32 + 1.0, 2.0);
            let detection = Detection { bbox, score: 0.5, class: x as u32 };
            SegDetection { detection, mask, probs: None, polygons: None }
        };
        let on_image = ToImage::new([8, 6], [4, 3]);
        // Three run lengths each, or an outline of four points.
        for (format, each) in [(MaskFormat::Rle, 3), (MaskFormat::Polygons, 8)] {
            let run = |most| convert_all((0..4).map(object).collect(), format, &on_image, most);
            let (boxes, masks) = run(4 * each).unwrap();
            assert_eq!(boxes.iter().map(|d| d.class).collect::<Vec<_>>(), [0, 1, 2, 3], "in the same order");
            assert_eq!((boxes[3].bbox, masks[3].area), (Xyxy::new(6.0, 2.0, 8.0, 4.0), 4.0));
            let e = run(4 * each - 1).unwrap_err();
            assert_eq!((e.status.as_u16(), e.body.code.as_str()), (413, "payload_too_large"));
        }
    }

    #[test]
    fn a_large_image_gets_a_coarser_grid() {
        assert_eq!(mask_grid([640, 480], 2048, 300).unwrap(), [640, 480]);
        assert_eq!(mask_grid([4000, 3000], 2048, 300).unwrap(), [2048, 1536]);
        assert_eq!(mask_grid([9000, 1], 32, 300).unwrap(), [32, 1]);
        let e = mask_grid([8192, 8192], 8192, 300).unwrap_err();
        assert_eq!((e.status.as_u16(), e.body.code.as_str()), (400, "invalid_body"));
        assert_eq!(e.body.hint.as_deref(), Some("lower `max_det` to 64, or `mask_size` below 8192"));
        mask_grid([8192, 8192], 8192, 64).unwrap();
    }

    #[test]
    fn points_on_the_edge_of_the_grid_stay_on_the_image() {
        let image = [2560, 173];
        let grid = mask_grid(image, DEFAULT_MASK_SIZE, 1).unwrap();
        let corner = grid.map(|v| v as f32);
        let on_image = ToImage::new(image, grid);
        assert!(corner[1] * on_image.cell[1] > 173.0, "needs a size that rounds up: {grid:?}");
        assert_eq!(on_image.point(corner), [2560.0, 173.0]);
        assert_eq!(ToImage::new(image, image).point([12.3, 172.9]), [12.3, 172.9]);
    }
}
