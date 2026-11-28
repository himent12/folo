//! The training transform: mosaic → affine → mixup → HSV → flips, ending at `imgsz x imgsz`.

use super::geometry::{long_side_dims, random_affine_matrix, transform_boxes_in_place};
use super::hsv::{HsvTables, random_hsv_tables};
use super::mosaic::{mixup_weight, mosaic_plane};
use super::{AugmentConfig, flip_lr, flip_ud, mixup, mosaic_affine, random_hsv};
use crate::bbox::BBox;
use crate::buffers::{self, scratch_u8};
use crate::dataset::Dataset;
use crate::error::Result;
use crate::image::{Image, Sample};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE, letterbox};
use crate::ram_cache::Entry as RamEntry;
use crate::rng::Rng;
use crate::simd::hsv::rgb_row_to_planar_fused;
use crate::simd::planar::mixup_blend_u8_into;
use crate::simd::{PlanarDst, for_planar_bands};
use crate::warp::{Plane, PlaneTiles, Tile, warp_plane, warp_plane_fused};

/// A sample as the transform's `fetch` delivers it.
#[derive(Clone, Debug)]
pub struct Fetched {
    /// Dataset index of the sample actually loaded.
    pub index: usize,
    /// The sample: as decoded, or already resized so its long side is the transform's `imgsz` (what
    /// [`resize_long_side`] makes of it, e.g. from the loader's RAM cache).
    pub sample: Sample,
    /// Size `[width, height]` of the image as decoded (before any resize).
    pub orig_size: [u32; 2],
}

impl Fetched {
    /// A sample as decoded.
    pub fn decoded(index: usize, sample: Sample) -> Self {
        let orig_size = [sample.image.width, sample.image.height];
        Fetched { index, sample, orig_size }
    }
}

/// Internal fetched sample: either owned (freshly decoded, pixel buffer recycled after use) or a shared
/// read-only entry from [`crate::ram_cache::RamCache`] (zero-copy, never recycled).
pub(crate) enum FetchedSample {
    Owned(Fetched),
    Shared { index: usize, entry: RamEntry },
}

impl FetchedSample {
    pub(crate) fn decoded(index: usize, sample: Sample) -> Self {
        FetchedSample::Owned(Fetched::decoded(index, sample))
    }

    fn index(&self) -> usize {
        match self {
            FetchedSample::Owned(f) => f.index,
            FetchedSample::Shared { index, .. } => *index,
        }
    }

    fn sample(&self) -> &Sample {
        match self {
            FetchedSample::Owned(f) => &f.sample,
            FetchedSample::Shared { entry, .. } => &entry.0,
        }
    }

    fn orig_size(&self) -> [u32; 2] {
        match self {
            FetchedSample::Owned(f) => f.orig_size,
            FetchedSample::Shared { entry, .. } => entry.1,
        }
    }

    /// Resizes `self` so its long side is `long` pixels without copying when already that size (the common
    /// `--cache ram` case).
    fn into_resized_long_side(self, long: u32) -> Self {
        let s = self.sample();
        let (w, h) = (s.image.width, s.image.height);
        let (nw, nh) = long_side_dims(w, h, long);
        if (nw, nh) == (w, h) {
            return self;
        }
        match self {
            FetchedSample::Owned(f) => {
                let image = crate::resize::resize(&f.sample.image, nw, nh);
                buffers::recycle(f.sample.image.data);
                FetchedSample::Owned(Fetched {
                    index: f.index,
                    sample: Sample { image, boxes: f.sample.boxes },
                    orig_size: f.orig_size,
                })
            }
            FetchedSample::Shared { index, entry } => {
                let image = crate::resize::resize(&entry.0.image, nw, nh);
                FetchedSample::Owned(Fetched {
                    index,
                    sample: Sample { image, boxes: entry.0.boxes.clone() },
                    orig_size: entry.1,
                })
            }
        }
    }

    /// Returns an owned pixel buffer to the thread-local scratch pool; a shared cache entry is only unreferenced.
    fn recycle(self) {
        if let FetchedSample::Owned(f) = self {
            buffers::recycle(f.sample.image.data);
        }
    }
}

/// Maps `src`'s boxes with the letterbox geometry of `orig_size` (identical to `lb_img` unless `src` came
/// pre-resized, in which case `orig_size` preserves the exact original letterbox ratio and metadata).
fn map_letterbox_boxes(
    src: &Sample,
    orig_size: [u32; 2],
    lb_img: Letterbox,
    s: u32,
    opts: &LetterboxOptions,
) -> (Vec<BBox>, Letterbox) {
    let lb = if [src.image.width, src.image.height] == orig_size {
        lb_img
    } else {
        let orig = Letterbox::compute(orig_size[0], orig_size[1], s, s, opts);
        debug_assert_eq!((orig.resized, orig.out, orig.pad), (lb_img.resized, lb_img.out, lb_img.pad));
        orig
    };
    let boxes = src.boxes.iter().map(|b| lb.map_box(b)).collect();
    (boxes, lb)
}

/// Letterboxes `f` to `s x s` exactly as its original image would be: the pixels of a pre-resized sample are those
/// of its original (the resize to the same size is a copy), and its boxes (normalised, so unchanged by the resize)
/// are mapped with the geometry of the original size, as the letterbox of the original maps them.
fn letterbox_fetched(f: &FetchedSample, s: u32) -> (Sample, Letterbox) {
    let opts = LetterboxOptions::default();
    let src = f.sample();
    let (image, lb_img) = letterbox(&src.image, s, s, &opts);
    let (boxes, lb) = map_letterbox_boxes(src, f.orig_size(), lb_img, s, &opts);
    (Sample { image, boxes }, lb)
}

/// Metadata and transformed boxes of a sample written straight into a planar batch buffer by
/// [`TrainTransform::apply_into_planar`].
pub(crate) struct ProducedMeta {
    pub index: usize,
    pub orig_size: [u32; 2],
    pub letterbox: Letterbox,
    pub boxes: Vec<BBox>,
}

/// Fuses `mixup + HSV + flip_ud + flip_lr + interleaved RGB → planar` row by row in L1 scratch, eliminating the
/// intermediate full-image blend write and re-read.
#[allow(clippy::too_many_arguments)]
fn mixup_to_planar_fused(
    a: &Image,
    b: &Image,
    wa: u32,
    hsv: Option<&HsvTables>,
    flip_ud: bool,
    flip_lr: bool,
    dst: &mut PlanarDst<'_>,
) {
    assert_eq!((a.width, a.height), (b.width, b.height), "mixup needs images of the same size");
    let (w, h) = (a.width as usize, a.height as usize);
    let stride = a.stride();
    for_planar_bands(dst, w, h, |dy0, band| {
        let mut row_buf = if wa == 0 || wa == 256 { buffers::ScratchU8::empty() } else { scratch_u8(stride) };
        let rows = band.rows(w);
        for bi in 0..rows {
            let src_y = if flip_ud { h - 1 - (dy0 + bi) } else { dy0 + bi };
            let off = src_y * stride;
            let row = if wa == 256 {
                &a.data[off..off + stride]
            } else if wa == 0 {
                &b.data[off..off + stride]
            } else {
                mixup_blend_u8_into(&a.data[off..off + stride], &b.data[off..off + stride], wa, &mut row_buf);
                &row_buf
            };
            let mut drow = band.row_slices(bi, w);
            rgb_row_to_planar_fused(row, hsv, flip_lr, &mut drow);
        }
    });
}

fn flip_boxes(boxes: &mut [BBox], do_ud: bool, do_lr: bool) {
    if do_ud {
        for b in boxes.iter_mut() {
            b.cy = 1.0 - b.cy;
        }
    }
    if do_lr {
        for b in boxes.iter_mut() {
            b.cx = 1.0 - b.cx;
        }
    }
}

/// A transformed sample plus the letterbox geometry of its primary image.
#[derive(Clone, Debug)]
pub struct Transformed {
    /// Dataset index of the primary image actually used (differs from the requested one when the loader
    /// substituted an unreadable image).
    pub index: usize,
    /// The `imgsz x imgsz` result.
    pub sample: Sample,
    /// Size `[width, height]` of the primary source image as decoded (also when it came pre-resized).
    pub orig_size: [u32; 2],
    /// The letterbox step applied to the primary image. Geometric augmentation applied afterwards (mosaic,
    /// affine, flips) is not part of it, so it maps predictions back only for unaugmented (validation) samples.
    pub letterbox: Letterbox,
}

/// YOLO-style training (or validation) transform producing square `imgsz` images.
#[derive(Clone, Copy, Debug)]
pub struct TrainTransform {
    /// Output side in pixels.
    pub imgsz: u32,
    /// Augmentation parameters; `None` means validation: letterbox only.
    pub augment: Option<AugmentConfig>,
    /// Whether mosaic (and mixup) may run; see [`AugmentConfig::mosaic_active`].
    pub mosaic: bool,
}

impl TrainTransform {
    /// A training transform for `epoch` of `epochs` (0 = unknown length), honouring `close_mosaic`.
    pub fn train(imgsz: u32, augment: AugmentConfig, epoch: u32, epochs: u32) -> Self {
        TrainTransform { imgsz, augment: Some(augment), mosaic: augment.mosaic_active(epoch, epochs) }
    }

    /// A validation transform: letterbox to `imgsz`, nothing random.
    pub fn val(imgsz: u32) -> Self {
        TrainTransform { imgsz, augment: None, mosaic: false }
    }

    /// Produces the transformed sample for `index` of `ds`.
    pub fn apply_dataset(&self, ds: &dyn Dataset, index: usize, rng: &mut Rng) -> Result<Transformed> {
        self.apply(index, ds.len(), &|i| ds.get(i).map(|s| Fetched::decoded(i, s)), rng)
    }

    /// Produces the transformed sample for dataset `index`. `fetch(i)` loads sample `i` of a dataset with `len`
    /// samples, with the index it actually loaded (the loader passes a fetch that substitutes unreadable images
    /// deterministically) and its decoded size; the sample may come resized to long side `imgsz` (the loader's
    /// RAM cache), which gives the same result.
    pub fn apply<F>(&self, index: usize, len: usize, fetch: &F, rng: &mut Rng) -> Result<Transformed>
    where
        F: Fn(usize) -> Result<Fetched>,
    {
        let fetch_owned = |i| fetch(i).map(FetchedSample::Owned);
        let Some(cfg) = &self.augment else {
            let f = fetch_owned(index)?;
            let (sample, letterbox) = letterbox_fetched(&f, self.imgsz);
            let (out_index, orig_size) = (f.index(), f.orig_size());
            f.recycle();
            return Ok(Transformed { index: out_index, sample, orig_size, letterbox });
        };
        let mut out = self.one(cfg, index, len, &fetch_owned, rng)?;
        if self.mosaic && rng.chance(cfg.mixup) {
            let other = self.one(cfg, rng.below(len), len, &fetch_owned, rng)?;
            mixup(&mut out.sample, &other.sample, rng);
            buffers::recycle(other.sample.image.data);
        }
        random_hsv(&mut out.sample.image, cfg.hsv, rng);
        if rng.chance(cfg.flipud) {
            flip_ud(&mut out.sample);
        }
        if rng.chance(cfg.fliplr) {
            flip_lr(&mut out.sample);
        }
        Ok(out)
    }

    /// Produces the transformed sample straight into planar `dst` (`u8` or `f32 / 255.0`), fusing warp (or letterbox),
    /// HSV, flips and planar conversion in L1 cache without allocating an intermediate `imgsz x imgsz` HWC image.
    /// Bit for bit identical to [`TrainTransform::apply`] followed by planar conversion.
    pub(crate) fn apply_into_planar<F>(
        &self,
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
    ) -> Result<ProducedMeta>
    where
        F: Fn(usize) -> Result<FetchedSample>,
    {
        let s = self.imgsz;
        let Some(cfg) = &self.augment else {
            let f = fetch(index)?;
            let opts = LetterboxOptions::default();
            let src = f.sample();
            let lb_img = Letterbox::compute(src.image.width, src.image.height, s, s, &opts);
            lb_img.apply_planar_dst(&src.image, PAD_VALUE, dst);
            let orig_size = f.orig_size();
            let (boxes, letterbox) = map_letterbox_boxes(src, orig_size, lb_img, s, &opts);
            let out_index = f.index();
            f.recycle();
            return Ok(ProducedMeta { index: out_index, orig_size, letterbox, boxes });
        };

        if self.mosaic && rng.chance(cfg.mosaic) {
            let ids = [index, rng.below(len), rng.below(len), rng.below(len)];
            let p0 = fetch(ids[0])?;
            let (primary, orig_size) = (p0.index(), p0.orig_size());
            let parts = [
                p0.into_resized_long_side(s),
                fetch(ids[1])?.into_resized_long_side(s),
                fetch(ids[2])?.into_resized_long_side(s),
                fetch(ids[3])?.into_resized_long_side(s),
            ];
            let (plane, mut boxes, orig_areas) = mosaic_plane(
                [parts[0].sample(), parts[1].sample(), parts[2].sample(), parts[3].sample()],
                s,
                rng,
            );
            let m = random_affine_matrix(plane.width, plane.height, s, s, cfg, rng);
            let is_id = m.is_identity() && (plane.width, plane.height) == (s, s);
            if !is_id {
                transform_boxes_in_place(
                    &mut boxes,
                    Some(&orig_areas),
                    plane.width,
                    plane.height,
                    &m,
                    s,
                    s,
                    &cfg.box_filter(),
                );
            }
            let letterbox = Letterbox::identity(s, s);
            if self.mosaic && rng.chance(cfg.mixup) {
                let img = if is_id { plane.render() } else { warp_plane(&plane, &m, s, s) };
                for p in parts {
                    p.recycle();
                }
                return self.finish_mixup_into_planar(
                    cfg, primary, orig_size, letterbox, img, boxes, len, fetch, rng, dst,
                );
            }
            let hsv = random_hsv_tables(cfg.hsv, rng);
            let do_ud = rng.chance(cfg.flipud);
            let do_lr = rng.chance(cfg.fliplr);
            flip_boxes(&mut boxes, do_ud, do_lr);
            warp_plane_fused(&plane, &m, s, s, hsv.as_ref(), do_ud, do_lr, dst);
            for p in parts {
                p.recycle();
            }
            Ok(ProducedMeta { index: primary, orig_size, letterbox, boxes })
        } else {
            let f = fetch(index)?;
            let opts = LetterboxOptions::default();
            let src = f.sample();
            let orig_size = f.orig_size();
            let out_index = f.index();
            let lb_img = Letterbox::compute(src.image.width, src.image.height, s, s, &opts);
            let (mut boxes, letterbox) = map_letterbox_boxes(src, orig_size, lb_img, s, &opts);
            let [rw, rh] = lb_img.resized;
            let [left, top] = lb_img.pad.map(|v| v as i64);
            let resized_opt = if (src.image.width, src.image.height) == (rw, rh) {
                None
            } else {
                Some(crate::resize::resize(&src.image, rw, rh))
            };
            let tile_img = resized_opt.as_ref().unwrap_or(&src.image);
            let tile =
                Tile { img: tile_img, dst: [left, top, left + rw as i64, top + rh as i64], src: [0, 0] };
            let plane = Plane { width: s, height: s, fill: [PAD_VALUE; 3], tiles: PlaneTiles::single(tile) };
            let m = random_affine_matrix(s, s, s, s, cfg, rng);
            let is_id = m.is_identity();
            if !is_id {
                transform_boxes_in_place(&mut boxes, None, s, s, &m, s, s, &cfg.box_filter());
            }
            if self.mosaic && rng.chance(cfg.mixup) {
                let img = if is_id { plane.render() } else { warp_plane(&plane, &m, s, s) };
                if let Some(r) = resized_opt {
                    buffers::recycle(r.data);
                }
                f.recycle();
                return self.finish_mixup_into_planar(
                    cfg, out_index, orig_size, letterbox, img, boxes, len, fetch, rng, dst,
                );
            }
            let hsv = random_hsv_tables(cfg.hsv, rng);
            let do_ud = rng.chance(cfg.flipud);
            let do_lr = rng.chance(cfg.fliplr);
            flip_boxes(&mut boxes, do_ud, do_lr);
            warp_plane_fused(&plane, &m, s, s, hsv.as_ref(), do_ud, do_lr, dst);
            if let Some(r) = resized_opt {
                buffers::recycle(r.data);
            }
            f.recycle();
            Ok(ProducedMeta { index: out_index, orig_size, letterbox, boxes })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mixup_into_planar<F>(
        &self,
        cfg: &AugmentConfig,
        index: usize,
        orig_size: [u32; 2],
        letterbox: Letterbox,
        img: Image,
        mut boxes: Vec<BBox>,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
    ) -> Result<ProducedMeta>
    where
        F: Fn(usize) -> Result<FetchedSample>,
    {
        let other = match self.one(cfg, rng.below(len), len, fetch, rng) {
            Ok(o) => o,
            Err(e) => {
                buffers::recycle(img.data);
                return Err(e);
            }
        };
        let wa = mixup_weight(rng);
        boxes.extend_from_slice(&other.sample.boxes);
        let hsv = random_hsv_tables(cfg.hsv, rng);
        let do_ud = rng.chance(cfg.flipud);
        let do_lr = rng.chance(cfg.fliplr);
        flip_boxes(&mut boxes, do_ud, do_lr);
        mixup_to_planar_fused(&img, &other.sample.image, wa, hsv.as_ref(), do_ud, do_lr, dst);
        buffers::recycle(other.sample.image.data);
        buffers::recycle(img.data);
        Ok(ProducedMeta { index, orig_size, letterbox, boxes })
    }

    fn one<F>(
        &self,
        cfg: &AugmentConfig,
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
    ) -> Result<Transformed>
    where
        F: Fn(usize) -> Result<FetchedSample>,
    {
        let s = self.imgsz;
        if self.mosaic && rng.chance(cfg.mosaic) {
            let ids = [index, rng.below(len), rng.below(len), rng.below(len)];
            let p0 = fetch(ids[0])?;
            let (primary, orig_size) = (p0.index(), p0.orig_size());
            // The identity for a pre-resized sample.
            let parts = [
                p0.into_resized_long_side(s),
                fetch(ids[1])?.into_resized_long_side(s),
                fetch(ids[2])?.into_resized_long_side(s),
                fetch(ids[3])?.into_resized_long_side(s),
            ];
            let sample = mosaic_affine(
                [parts[0].sample(), parts[1].sample(), parts[2].sample(), parts[3].sample()],
                s,
                cfg,
                rng,
            );
            for p in parts {
                p.recycle();
            }
            Ok(Transformed { index: primary, sample, orig_size, letterbox: Letterbox::identity(s, s) })
        } else {
            let f = fetch(index)?;
            let opts = LetterboxOptions::default();
            let src = f.sample();
            let orig_size = f.orig_size();
            let out_index = f.index();
            let lb_img = Letterbox::compute(src.image.width, src.image.height, s, s, &opts);
            let (mut boxes, letterbox) = map_letterbox_boxes(src, orig_size, lb_img, s, &opts);
            let [rw, rh] = lb_img.resized;
            let [left, top] = lb_img.pad.map(|v| v as i64);
            let resized_opt = if (src.image.width, src.image.height) == (rw, rh) {
                None
            } else {
                Some(crate::resize::resize(&src.image, rw, rh))
            };
            let tile_img = resized_opt.as_ref().unwrap_or(&src.image);
            let tile =
                Tile { img: tile_img, dst: [left, top, left + rw as i64, top + rh as i64], src: [0, 0] };
            let plane = Plane { width: s, height: s, fill: [PAD_VALUE; 3], tiles: PlaneTiles::single(tile) };
            let m = random_affine_matrix(s, s, s, s, cfg, rng);
            let image = if m.is_identity() {
                plane.render()
            } else {
                transform_boxes_in_place(&mut boxes, None, s, s, &m, s, s, &cfg.box_filter());
                warp_plane(&plane, &m, s, s)
            };
            if let Some(r) = resized_opt {
                buffers::recycle(r.data);
            }
            f.recycle();
            Ok(Transformed { index: out_index, sample: Sample { image, boxes }, orig_size, letterbox })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{InMemoryDataset, Split};

    /// Regression test: a ~3% sliver cropped at a mosaic outer edge is dropped by both `mosaic_affine` and
    /// `TrainTransform` even when affine scale `< 0.7` pulls the `2s x 2s` canvas outer edge inside `[0, s]`,
    /// while a normal box inside the tile survives, and `apply_into_planar` matches `apply` bit-exact.
    #[test]
    fn mosaic_drops_outer_edge_sliver_and_planar_matches_apply_bit_exact() {
        let s = 400u32;
        let cfg = AugmentConfig {
            mosaic: 1.0,
            mixup: 0.0,
            hsv: [0.0; 3],
            fliplr: 0.0,
            flipud: 0.0,
            scale: 0.5,
            translate: 0.0,
            degrees: 0.0,
            shear: 0.0,
            ..AugmentConfig::default()
        };
        // Find a deterministic seed where quadrant 0 crops the left edge (`xc < s`) and affine scales down (`< 0.6`)
        // so the canvas left edge `x = 0` lands strictly inside `[0, s]`.
        let (seed, xc, yc) = (0u64..10_000)
            .find_map(|seed| {
                let mut r = Rng::new(seed);
                let xc = r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64;
                let yc = r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64;
                let _angle = r.uniform(-cfg.degrees, cfg.degrees);
                let scale = r.uniform(1.0 - cfg.scale, 1.0 + cfg.scale);
                (xc <= 240 && yc <= 240 && scale <= 0.55).then_some((seed, xc, yc))
            })
            .expect("seed with outer crop and scale <= 0.55");

        let x1b = (s as i64 - xc) as f32;
        let y1b = (s as i64 - yc) as f32;
        // Box 0 (class 0): ~3% sliver survives on the canvas (6 px out of x1b+6 >= 166 px, so <= 3.6%),
        // wide enough after scaling (>= 3 px > min_box_px = 2.0) that only `min_area_ratio` drops it.
        let sliver = BBox::from_pixel_xyxy(0, [0.0, y1b + 20.0, x1b + 6.0, y1b + 160.0], s, s);
        // Box 1 (class 1): normal interior box completely inside tile 0's visible region.
        let normal = BBox::from_pixel_xyxy(1, [x1b + 40.0, y1b + 40.0, x1b + 140.0, y1b + 140.0], s, s);

        let img0 = Image::new(s, s, [200, 40, 40]);
        let empty = |c: [u8; 3]| Sample { image: Image::new(s, s, c), boxes: vec![] };
        let parts = [
            Sample { image: img0, boxes: vec![sliver, normal] },
            empty([40, 200, 40]),
            empty([40, 40, 200]),
            empty([180, 180, 40]),
        ];

        // 1. `mosaic_affine` directly: drops sliver (class 0), keeps normal (class 1).
        let direct =
            mosaic_affine([&parts[0], &parts[1], &parts[2], &parts[3]], s, &cfg, &mut Rng::new(seed));
        assert_eq!(direct.boxes.len(), 1, "expected sliver dropped and normal kept: {:?}", direct.boxes);
        assert_eq!(direct.boxes[0].class, 1);

        // 2. `TrainTransform::apply` vs `TrainTransform::apply_into_planar` on a dataset with the sliver box.
        let ds = InMemoryDataset {
            samples: parts.to_vec(),
            classes: vec!["sliver".into(), "normal".into()],
            split: Split::Train,
        };
        let t = TrainTransform::train(s, cfg, 0, 0);
        // Find a `TrainTransform` seed whose mosaic draws `xc <= 240`, `yc <= 240`, `scale <= 0.55` for primary 0.
        let tt_seed = (0u64..10_000)
            .find(|&sd| {
                let mut r = Rng::new(sd);
                let _ = r.chance(cfg.mosaic);
                let _ = [r.below(4), r.below(4), r.below(4)];
                let mxc = r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64;
                let myc = r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64;
                let _angle = r.uniform(-cfg.degrees, cfg.degrees);
                let scale = r.uniform(1.0 - cfg.scale, 1.0 + cfg.scale);
                mxc <= 240 && myc <= 240 && scale <= 0.55 && mxc >= (s as i64 - x1b as i64)
            })
            .unwrap_or(seed);
        // Re-check exact sliver visibility for `tt_seed` using a fresh sample built for `tt_seed`'s `xc, yc`.
        let mut peek = Rng::new(tt_seed);
        let _ = peek.chance(cfg.mosaic);
        let _ = [peek.below(4), peek.below(4), peek.below(4)];
        let mxc = peek.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64;
        let myc = peek.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64;
        let mx1b = (s as i64 - mxc) as f32;
        let my1b = (s as i64 - myc) as f32;
        let ds_exact = InMemoryDataset {
            samples: vec![
                Sample {
                    image: Image::new(s, s, [200, 40, 40]),
                    boxes: vec![
                        BBox::from_pixel_xyxy(0, [0.0, my1b + 20.0, mx1b + 6.0, my1b + 160.0], s, s),
                        BBox::from_pixel_xyxy(
                            1,
                            [mx1b + 40.0, my1b + 40.0, mx1b + 140.0, my1b + 140.0],
                            s,
                            s,
                        ),
                    ],
                },
                empty([40, 200, 40]),
                empty([40, 40, 200]),
                empty([180, 180, 40]),
            ],
            classes: vec!["sliver".into(), "normal".into()],
            split: Split::Train,
        };
        let applied = t.apply_dataset(&ds_exact, 0, &mut Rng::new(tt_seed)).unwrap();
        assert!(
            applied.sample.boxes.iter().all(|b| b.class != 0)
                && applied.sample.boxes.iter().any(|b| b.class == 1),
            "TrainTransform should drop outer sliver and keep normal box: {:?}",
            applied.sample.boxes
        );

        // 3. Bit-exact parity between `apply` (`one`) and `apply_into_planar` across mosaic, rotate+shear, and mixup.
        let plane = (s * s) as usize;
        for aug in [
            cfg,
            AugmentConfig { degrees: 12.0, shear: 4.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig { mixup: 1.0, degrees: 8.0, fliplr: 0.5, ..cfg },
            AugmentConfig { mosaic: 0.0, degrees: 10.0, shear: 3.0, ..cfg },
        ] {
            let tf = TrainTransform::train(s, aug, 0, 0);
            let want = tf.apply_dataset(&ds, 0, &mut Rng::new(42)).unwrap();
            let mut r = vec![0u8; plane];
            let mut g = vec![0u8; plane];
            let mut b = vec![0u8; plane];
            let meta = tf
                .apply_into_planar(
                    0,
                    ds.len(),
                    &|i| ds.get(i).map(|sm| FetchedSample::decoded(i, sm)),
                    &mut Rng::new(42),
                    &mut PlanarDst::U8 { r: &mut r, g: &mut g, b: &mut b },
                )
                .unwrap();
            assert_eq!(meta.boxes.len(), want.sample.boxes.len());
            for (gb, wb) in meta.boxes.iter().zip(&want.sample.boxes) {
                assert_eq!(gb.class, wb.class);
                assert_eq!(
                    [gb.cx.to_bits(), gb.cy.to_bits(), gb.w.to_bits(), gb.h.to_bits()],
                    [wb.cx.to_bits(), wb.cy.to_bits(), wb.w.to_bits(), wb.h.to_bits()],
                );
            }
            for (i, px) in want.sample.image.data.as_chunks::<3>().0.iter().enumerate() {
                assert_eq!([r[i], g[i], b[i]], *px);
            }
        }
    }
}
