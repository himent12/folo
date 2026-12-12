//! The training transform: mosaic → affine → copy-paste → mixup → HSV → flips → photometric jitter, ending at
//! `imgsz x imgsz`.

use super::copy_paste::copy_paste;
use super::geometry::{
    fit_rect_dims, flip_lr_image, flip_ud_image, random_affine_matrix, transform_boxes_in_place,
};
use super::hsv::{HsvTables, apply_hsv_tables, random_hsv_tables};
use super::mosaic::{mixup_weight, mosaic_affine_rect, mosaic_plane_rect};
use super::photometric::{
    apply_erasing_image, apply_erasing_planar, box_blur_3x3, filter_erased_boxes, plan_erasing,
    random_erasing, to_grayscale,
};
use super::{AugmentConfig, flip_lr, flip_ud, mixup, random_hsv};
use crate::bbox::BBox;
use crate::buffers::{self, scratch_u8};
use crate::dataset::Dataset;
use crate::error::{DataError, Result};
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
    /// The sample: as decoded, or already resized so its long side is the transform's `imgsz`.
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

/// Internal fetched sample: owned (pixel buffer recycled after use) or a shared read-only RAM-cache entry.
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

    fn into_fit_rect(self, [out_w, out_h]: [u32; 2]) -> Self {
        let (w, h) = (self.sample().image.width, self.sample().image.height);
        let (nw, nh) = fit_rect_dims(w, h, out_w, out_h);
        if (nw, nh) == (w, h) {
            return self;
        }
        let image = crate::resize::resize(&self.sample().image, nw, nh);
        match self {
            FetchedSample::Owned(f) => {
                buffers::recycle(f.sample.image.data);
                FetchedSample::Owned(Fetched {
                    index: f.index,
                    sample: Sample { image, boxes: f.sample.boxes },
                    orig_size: f.orig_size,
                })
            }
            FetchedSample::Shared { index, entry } => FetchedSample::Owned(Fetched {
                index,
                sample: Sample { image, boxes: entry.0.boxes.clone() },
                orig_size: entry.1,
            }),
        }
    }

    fn recycle(self) {
        if let FetchedSample::Owned(f) = self {
            buffers::recycle(f.sample.image.data);
        }
    }
}

fn map_letterbox_boxes(
    src: &Sample,
    orig_size: [u32; 2],
    lb_img: Letterbox,
    [ow, oh]: [u32; 2],
    opts: &LetterboxOptions,
) -> (Vec<BBox>, Letterbox) {
    let lb = if [src.image.width, src.image.height] == orig_size {
        lb_img
    } else {
        let orig = Letterbox::compute(orig_size[0], orig_size[1], ow, oh, opts);
        if (orig.resized, orig.out, orig.pad) == (lb_img.resized, lb_img.out, lb_img.pad) {
            orig
        } else {
            // RAM-cached image letterboxed to a different multi-scale `s`: keep `lb_img`'s pixel geometry so
            // boxes stay aligned with the rendered pixels, while reporting the overall ratio from `orig_size`.
            Letterbox {
                orig: orig_size,
                ratio: [
                    lb_img.resized[0] as f32 / orig_size[0].max(1) as f32,
                    lb_img.resized[1] as f32 / orig_size[1].max(1) as f32,
                ],
                ..lb_img
            }
        }
    };
    (src.boxes.iter().map(|b| lb.map_box(b)).collect(), lb)
}

#[derive(Clone, Copy)]
struct PrimaryMeta {
    index: usize,
    orig_size: [u32; 2],
    letterbox: Letterbox,
}

impl PrimaryMeta {
    fn into_produced(self, boxes: Vec<BBox>) -> ProducedMeta {
        ProducedMeta { index: self.index, orig_size: self.orig_size, letterbox: self.letterbox, boxes }
    }

    fn into_transformed(self, sample: Sample) -> Transformed {
        Transformed { index: self.index, sample, orig_size: self.orig_size, letterbox: self.letterbox }
    }
}

struct LetterboxTile {
    f: FetchedSample,
    resized: Option<Image>,
    dst_rect: [i64; 4],
    boxes: Vec<BBox>,
    meta: PrimaryMeta,
}

impl LetterboxTile {
    fn prepare(f: FetchedSample, out: [u32; 2]) -> Self {
        let (opts, src) = (LetterboxOptions::default(), f.sample());
        let lb_img = Letterbox::compute(src.image.width, src.image.height, out[0], out[1], &opts);
        let (boxes, letterbox) = map_letterbox_boxes(src, f.orig_size(), lb_img, out, &opts);
        let ([rw, rh], [left, top]) = (lb_img.resized, lb_img.pad.map(|v| v as i64));
        let resized = ((src.image.width, src.image.height) != (rw, rh))
            .then(|| crate::resize::resize(&src.image, rw, rh));
        let meta = PrimaryMeta { index: f.index(), orig_size: f.orig_size(), letterbox };
        LetterboxTile { f, resized, dst_rect: [left, top, left + rw as i64, top + rh as i64], boxes, meta }
    }

    fn plane(&self, [ow, oh]: [u32; 2]) -> Plane<'_> {
        let img = self.resized.as_ref().unwrap_or(&self.f.sample().image);
        Plane {
            width: ow,
            height: oh,
            fill: [PAD_VALUE; 3],
            tiles: PlaneTiles::single(Tile { img, dst: self.dst_rect, src: [0, 0] }),
        }
    }

    fn recycle(self) {
        if let Some(r) = self.resized {
            buffers::recycle(r.data);
        }
        self.f.recycle();
    }
}

fn fetch_mosaic_parts<F: Fn(usize) -> Result<FetchedSample>>(
    index: usize,
    len: usize,
    out: [u32; 2],
    fetch: &F,
    rng: &mut Rng,
) -> Result<([FetchedSample; 4], PrimaryMeta)> {
    let ids = [index, rng.below(len), rng.below(len), rng.below(len)];
    let p0 = fetch(ids[0])?;
    let meta = PrimaryMeta {
        index: p0.index(),
        orig_size: p0.orig_size(),
        letterbox: Letterbox::identity(out[0], out[1]),
    };
    let parts = [
        p0.into_fit_rect(out),
        fetch(ids[1])?.into_fit_rect(out),
        fetch(ids[2])?.into_fit_rect(out),
        fetch(ids[3])?.into_fit_rect(out),
    ];
    Ok((parts, meta))
}

fn check_output_size([ow, oh]: [u32; 2]) -> Result<()> {
    if ow == 0 || oh == 0 || ow > u32::MAX / 2 || oh > u32::MAX / 2 {
        return Err(DataError::Config(format!(
            "output size must be in 1..={} per side, got {ow}x{oh}",
            u32::MAX / 2
        )));
    }
    if u64::from(ow) * u64::from(oh) > (isize::MAX as u64) / 3 {
        return Err(DataError::Config(format!("output {ow}x{oh} overflows the RGB buffer")));
    }
    Ok(())
}

/// Metadata and transformed boxes of a sample written straight into a planar batch buffer.
pub(crate) struct ProducedMeta {
    pub index: usize,
    pub orig_size: [u32; 2],
    pub letterbox: Letterbox,
    pub boxes: Vec<BBox>,
}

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
    let (w, h, stride) = (a.width as usize, a.height as usize, a.stride());
    for_planar_bands(dst, w, h, |dy0, band| {
        let mut row_buf = if wa == 0 || wa == 256 { buffers::ScratchU8::empty() } else { scratch_u8(stride) };
        for bi in 0..band.rows(w) {
            let off = if flip_ud { h - 1 - (dy0 + bi) } else { dy0 + bi } * stride;
            let row = if wa == 256 {
                &a.data[off..off + stride]
            } else if wa == 0 {
                &b.data[off..off + stride]
            } else {
                mixup_blend_u8_into(&a.data[off..off + stride], &b.data[off..off + stride], wa, &mut row_buf);
                &row_buf
            };
            rgb_row_to_planar_fused(row, hsv, flip_lr, &mut band.row_slices(bi, w));
        }
    });
}

fn image_to_planar_fused(
    img: &Image,
    hsv: Option<&HsvTables>,
    flip_ud: bool,
    flip_lr: bool,
    dst: &mut PlanarDst<'_>,
) {
    let (w, h, stride) = (img.width as usize, img.height as usize, img.stride());
    for_planar_bands(dst, w, h, |dy0, band| {
        for bi in 0..band.rows(w) {
            let off = if flip_ud { h - 1 - (dy0 + bi) } else { dy0 + bi } * stride;
            rgb_row_to_planar_fused(&img.data[off..off + stride], hsv, flip_lr, &mut band.row_slices(bi, w));
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn finish_image_post_flip(
    img: &mut Image,
    boxes: &mut Vec<BBox>,
    hsv: Option<&HsvTables>,
    do_ud: bool,
    do_lr: bool,
    do_blur: bool,
    do_gray: bool,
    do_erase: bool,
    rng: &mut Rng,
    dst: &mut PlanarDst<'_>,
) {
    let (w, h) = (img.width, img.height);
    if !do_blur && !do_gray {
        image_to_planar_fused(img, hsv, do_ud, do_lr, dst);
        if do_erase {
            let plan = plan_erasing(w, h, rng);
            apply_erasing_planar(dst, w, &plan);
            filter_erased_boxes(boxes, w, h, &plan);
        }
        return;
    }
    if let Some(t) = hsv {
        apply_hsv_tables(img, t);
    }
    if do_ud {
        flip_ud_image(img);
    }
    if do_lr {
        flip_lr_image(img);
    }
    if do_blur {
        box_blur_3x3(img);
    }
    if do_gray {
        to_grayscale(img);
    }
    if do_erase {
        let plan = plan_erasing(w, h, rng);
        apply_erasing_image(img, &plan);
        filter_erased_boxes(boxes, w, h, &plan);
    }
    image_to_planar_fused(img, None, false, false, dst);
}

enum PlaneOutcome {
    Fused,
    NeedsCopyPaste(Image),
    NeedsMixup(Image),
}

fn flip_boxes(boxes: &mut [BBox], do_ud: bool, do_lr: bool) {
    for b in boxes.iter_mut() {
        if do_ud {
            b.cy = 1.0 - b.cy;
        }
        if do_lr {
            b.cx = 1.0 - b.cx;
        }
    }
}

/// A transformed sample plus the letterbox geometry of its primary image.
#[derive(Clone, Debug)]
pub struct Transformed {
    /// Dataset index of the primary image actually used.
    pub index: usize,
    /// The `imgsz x imgsz` result.
    pub sample: Sample,
    /// Size `[width, height]` of the primary source image as decoded (also when it came pre-resized).
    pub orig_size: [u32; 2],
    /// The letterbox step applied to the primary image (maps predictions back for unaugmented validation samples).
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

    /// Produces the transformed sample for `index` of `ds` at rectangular output `size = [width, height]`.
    pub fn apply_dataset_rect(
        &self,
        size: [u32; 2],
        ds: &dyn Dataset,
        index: usize,
        rng: &mut Rng,
    ) -> Result<Transformed> {
        self.apply_rect(size, index, ds.len(), &|i| ds.get(i).map(|s| Fetched::decoded(i, s)), rng)
    }

    /// Produces the transformed sample for dataset `index`.
    pub fn apply<F: Fn(usize) -> Result<Fetched>>(
        &self,
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
    ) -> Result<Transformed> {
        self.apply_rect([self.imgsz, self.imgsz], index, len, fetch, rng)
    }

    /// Produces the transformed sample for dataset `index` at rectangular output `size = [width, height]`.
    pub fn apply_rect<F: Fn(usize) -> Result<Fetched>>(
        &self,
        size: [u32; 2],
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
    ) -> Result<Transformed> {
        check_output_size(size)?;
        let fetch_owned = |i| fetch(i).map(FetchedSample::Owned);
        let Some(cfg) = &self.augment else {
            let f = fetch_owned(index)?;
            let opts = LetterboxOptions::default();
            let (image, lb_img) = letterbox(&f.sample().image, size[0], size[1], &opts);
            let (boxes, letterbox) = map_letterbox_boxes(f.sample(), f.orig_size(), lb_img, size, &opts);
            let (out_index, orig_size) = (f.index(), f.orig_size());
            f.recycle();
            return Ok(Transformed {
                index: out_index,
                sample: Sample { image, boxes },
                orig_size,
                letterbox,
            });
        };
        let mut out = self.one(cfg, size, index, len, &fetch_owned, rng)?;
        if self.mosaic && rng.chance(cfg.copy_paste) {
            let donor = fetch_owned(rng.below(len))?.into_fit_rect(size);
            copy_paste(&mut out.sample, donor.sample(), &cfg.box_filter(), rng);
            donor.recycle();
        }
        if self.mosaic && rng.chance(cfg.mixup) {
            let other = self.one(cfg, size, rng.below(len), len, &fetch_owned, rng)?;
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
        if rng.chance(cfg.blur_prob) {
            box_blur_3x3(&mut out.sample.image);
        }
        if rng.chance(cfg.gray_prob) {
            to_grayscale(&mut out.sample.image);
        }
        if rng.chance(cfg.erasing_prob) {
            random_erasing(&mut out.sample, rng);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn warp_or_fuse_plane(
        &self,
        plane: &Plane,
        [ow, oh]: [u32; 2],
        boxes: &mut Vec<BBox>,
        orig_areas: Option<&[f32]>,
        cfg: &AugmentConfig,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
    ) -> PlaneOutcome {
        let m = random_affine_matrix(plane.width, plane.height, ow, oh, cfg, rng);
        let is_id = m.is_identity() && (plane.width, plane.height) == (ow, oh);
        if !is_id {
            transform_boxes_in_place(
                boxes,
                orig_areas,
                plane.width,
                plane.height,
                &m,
                ow,
                oh,
                &cfg.box_filter(),
            );
        }
        if self.mosaic && rng.chance(cfg.copy_paste) {
            return PlaneOutcome::NeedsCopyPaste(if is_id {
                plane.render()
            } else {
                warp_plane(plane, &m, ow, oh)
            });
        }
        if self.mosaic && rng.chance(cfg.mixup) {
            return PlaneOutcome::NeedsMixup(if is_id {
                plane.render()
            } else {
                warp_plane(plane, &m, ow, oh)
            });
        }
        let hsv = random_hsv_tables(cfg.hsv, rng);
        let (do_ud, do_lr) = (rng.chance(cfg.flipud), rng.chance(cfg.fliplr));
        let (do_blur, do_gray, do_erase) =
            (rng.chance(cfg.blur_prob), rng.chance(cfg.gray_prob), rng.chance(cfg.erasing_prob));
        flip_boxes(boxes, do_ud, do_lr);
        if do_blur || do_gray {
            let mut img = if is_id { plane.render() } else { warp_plane(plane, &m, ow, oh) };
            finish_image_post_flip(
                &mut img,
                boxes,
                hsv.as_ref(),
                do_ud,
                do_lr,
                do_blur,
                do_gray,
                do_erase,
                rng,
                dst,
            );
            buffers::recycle(img.data);
            return PlaneOutcome::Fused;
        }
        warp_plane_fused(plane, &m, ow, oh, hsv.as_ref(), do_ud, do_lr, dst);
        if do_erase {
            let plan = plan_erasing(ow, oh, rng);
            apply_erasing_planar(dst, ow, &plan);
            filter_erased_boxes(boxes, ow, oh, &plan);
        }
        PlaneOutcome::Fused
    }

    /// Write directly into planar `dst` for `[width, height]`, matching [`Self::apply_rect`].
    pub(crate) fn apply_into_planar<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        size: [u32; 2],
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
    ) -> Result<ProducedMeta> {
        check_output_size(size)?;
        let Some(cfg) = &self.augment else {
            let f = fetch(index)?;
            let (opts, src) = (LetterboxOptions::default(), f.sample());
            let lb_img = Letterbox::compute(src.image.width, src.image.height, size[0], size[1], &opts);
            lb_img.apply_planar_dst(&src.image, PAD_VALUE, dst);
            let (orig_size, out_index) = (f.orig_size(), f.index());
            let (boxes, letterbox) = map_letterbox_boxes(src, orig_size, lb_img, size, &opts);
            f.recycle();
            return Ok(ProducedMeta { index: out_index, orig_size, letterbox, boxes });
        };

        let (meta, boxes, outcome) = if self.mosaic && rng.chance(cfg.mosaic) {
            let (parts, meta) = fetch_mosaic_parts(index, len, size, fetch, rng)?;
            let (plane, mut boxes, orig_areas) = mosaic_plane_rect(
                [parts[0].sample(), parts[1].sample(), parts[2].sample(), parts[3].sample()],
                size,
                rng,
            );
            let outcome = self.warp_or_fuse_plane(&plane, size, &mut boxes, Some(&orig_areas), cfg, rng, dst);
            parts.into_iter().for_each(FetchedSample::recycle);
            (meta, boxes, outcome)
        } else {
            let mut tile = LetterboxTile::prepare(fetch(index)?, size);
            let (meta, mut boxes) = (tile.meta, std::mem::take(&mut tile.boxes));
            let outcome = self.warp_or_fuse_plane(&tile.plane(size), size, &mut boxes, None, cfg, rng, dst);
            tile.recycle();
            (meta, boxes, outcome)
        };

        match outcome {
            PlaneOutcome::Fused => Ok(meta.into_produced(boxes)),
            PlaneOutcome::NeedsCopyPaste(img) => {
                self.finish_copy_paste_into_planar(cfg, size, meta, img, boxes, len, fetch, rng, dst)
            }
            PlaneOutcome::NeedsMixup(img) => {
                self.finish_mixup_into_planar(cfg, size, meta, img, boxes, len, fetch, rng, dst)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_copy_paste_into_planar<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        cfg: &AugmentConfig,
        size: [u32; 2],
        meta: PrimaryMeta,
        img: Image,
        boxes: Vec<BBox>,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
    ) -> Result<ProducedMeta> {
        let donor = match fetch(rng.below(len)) {
            Ok(d) => d.into_fit_rect(size),
            Err(e) => {
                buffers::recycle(img.data);
                return Err(e);
            }
        };
        let mut sample = Sample { image: img, boxes };
        copy_paste(&mut sample, donor.sample(), &cfg.box_filter(), rng);
        donor.recycle();
        let Sample { mut image, mut boxes } = sample;
        if self.mosaic && rng.chance(cfg.mixup) {
            return self.finish_mixup_into_planar(cfg, size, meta, image, boxes, len, fetch, rng, dst);
        }
        let hsv = random_hsv_tables(cfg.hsv, rng);
        let (do_ud, do_lr) = (rng.chance(cfg.flipud), rng.chance(cfg.fliplr));
        let (do_blur, do_gray, do_erase) =
            (rng.chance(cfg.blur_prob), rng.chance(cfg.gray_prob), rng.chance(cfg.erasing_prob));
        flip_boxes(&mut boxes, do_ud, do_lr);
        finish_image_post_flip(
            &mut image,
            &mut boxes,
            hsv.as_ref(),
            do_ud,
            do_lr,
            do_blur,
            do_gray,
            do_erase,
            rng,
            dst,
        );
        buffers::recycle(image.data);
        Ok(meta.into_produced(boxes))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mixup_into_planar<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        cfg: &AugmentConfig,
        size: [u32; 2],
        meta: PrimaryMeta,
        mut img: Image,
        mut boxes: Vec<BBox>,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
    ) -> Result<ProducedMeta> {
        let other = match self.one(cfg, size, rng.below(len), len, fetch, rng) {
            Ok(o) => o,
            Err(e) => {
                buffers::recycle(img.data);
                return Err(e);
            }
        };
        let wa = mixup_weight(rng);
        boxes.extend_from_slice(&other.sample.boxes);
        let hsv = random_hsv_tables(cfg.hsv, rng);
        let (do_ud, do_lr) = (rng.chance(cfg.flipud), rng.chance(cfg.fliplr));
        let (do_blur, do_gray, do_erase) =
            (rng.chance(cfg.blur_prob), rng.chance(cfg.gray_prob), rng.chance(cfg.erasing_prob));
        flip_boxes(&mut boxes, do_ud, do_lr);
        if do_blur || do_gray {
            let n = img.data.len().min(other.sample.image.data.len());
            crate::simd::planar::mixup_blend_u8(&mut img.data[..n], &other.sample.image.data[..n], wa);
            buffers::recycle(other.sample.image.data);
            finish_image_post_flip(
                &mut img,
                &mut boxes,
                hsv.as_ref(),
                do_ud,
                do_lr,
                do_blur,
                do_gray,
                do_erase,
                rng,
                dst,
            );
            buffers::recycle(img.data);
        } else {
            mixup_to_planar_fused(&img, &other.sample.image, wa, hsv.as_ref(), do_ud, do_lr, dst);
            buffers::recycle(other.sample.image.data);
            buffers::recycle(img.data);
            if do_erase {
                let plan = plan_erasing(size[0], size[1], rng);
                apply_erasing_planar(dst, size[0], &plan);
                filter_erased_boxes(&mut boxes, size[0], size[1], &plan);
            }
        }
        Ok(meta.into_produced(boxes))
    }

    fn one<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        cfg: &AugmentConfig,
        out: [u32; 2],
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
    ) -> Result<Transformed> {
        let [ow, oh] = out;
        if self.mosaic && rng.chance(cfg.mosaic) {
            let (parts, meta) = fetch_mosaic_parts(index, len, out, fetch, rng)?;
            let sample = mosaic_affine_rect(
                [parts[0].sample(), parts[1].sample(), parts[2].sample(), parts[3].sample()],
                out,
                cfg,
                rng,
            );
            parts.into_iter().for_each(FetchedSample::recycle);
            Ok(meta.into_transformed(sample))
        } else {
            let mut tile = LetterboxTile::prepare(fetch(index)?, out);
            let (meta, mut boxes) = (tile.meta, std::mem::take(&mut tile.boxes));
            let m = random_affine_matrix(ow, oh, ow, oh, cfg, rng);
            let plane = tile.plane(out);
            let image = if m.is_identity() {
                plane.render()
            } else {
                transform_boxes_in_place(&mut boxes, None, ow, oh, &m, ow, oh, &cfg.box_filter());
                warp_plane(&plane, &m, ow, oh)
            };
            tile.recycle();
            Ok(meta.into_transformed(Sample { image, boxes }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::augment::mosaic_affine;
    use crate::dataset::{InMemoryDataset, Split};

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
        let sliver_samples = |xc: i64, yc: i64| {
            let (x1b, y1b) = ((s as i64 - xc) as f32, (s as i64 - yc) as f32);
            let empty = |c: [u8; 3]| Sample { image: Image::new(s, s, c), boxes: vec![] };
            [
                Sample {
                    image: Image::new(s, s, [200, 40, 40]),
                    boxes: vec![
                        BBox::from_pixel_xyxy(0, [0.0, y1b + 20.0, x1b + 6.0, y1b + 160.0], s, s),
                        BBox::from_pixel_xyxy(1, [x1b + 40.0, y1b + 40.0, x1b + 140.0, y1b + 140.0], s, s),
                    ],
                },
                empty([40, 200, 40]),
                empty([40, 40, 200]),
                empty([180, 180, 40]),
            ]
        };
        let find_seed = |skip_tt: bool| {
            (0u64..10_000)
                .find_map(|seed| {
                    let mut r = Rng::new(seed);
                    if skip_tt {
                        let _ = (r.chance(cfg.mosaic), r.below(4), r.below(4), r.below(4));
                    }
                    let (xc, yc) = (
                        r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64,
                        r.uniform(s as f32 * 0.5, s as f32 * 1.5) as i64,
                    );
                    let _ = r.uniform(-cfg.degrees, cfg.degrees);
                    let scale = r.uniform(1.0 - cfg.scale, 1.0 + cfg.scale);
                    (xc <= 240 && yc <= 240 && scale <= 0.55).then_some((seed, xc, yc))
                })
                .expect("seed with outer crop and scale <= 0.55")
        };

        let (seed, xc, yc) = find_seed(false);
        let parts = sliver_samples(xc, yc);
        let direct =
            mosaic_affine([&parts[0], &parts[1], &parts[2], &parts[3]], s, &cfg, &mut Rng::new(seed));
        assert_eq!((direct.boxes.len(), direct.boxes[0].class), (1, 1));

        let (tt_seed, mxc, myc) = find_seed(true);
        let make_ds = |samples: [Sample; 4]| InMemoryDataset {
            samples: samples.to_vec(),
            classes: vec!["sliver".into(), "normal".into()],
            split: Split::Train,
        };
        let applied = TrainTransform::train(s, cfg, 0, 0)
            .apply_dataset(&make_ds(sliver_samples(mxc, myc)), 0, &mut Rng::new(tt_seed))
            .unwrap();
        assert!(
            applied.sample.boxes.iter().all(|b| b.class != 0)
                && applied.sample.boxes.iter().any(|b| b.class == 1)
        );

        let ds = make_ds(parts);
        for aug in [
            cfg,
            AugmentConfig { degrees: 12.0, shear: 4.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig { mixup: 1.0, degrees: 8.0, fliplr: 0.5, ..cfg },
            AugmentConfig { mosaic: 0.0, degrees: 10.0, shear: 3.0, ..cfg },
            AugmentConfig { copy_paste: 1.0, degrees: 8.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig { copy_paste: 1.0, mixup: 1.0, fliplr: 0.5, ..cfg },
            AugmentConfig { blur_prob: 1.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig { gray_prob: 1.0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, ..cfg },
            AugmentConfig { erasing_prob: 1.0, fliplr: 0.5, flipud: 0.5, ..cfg },
            AugmentConfig {
                copy_paste: 1.0,
                mixup: 1.0,
                blur_prob: 1.0,
                gray_prob: 1.0,
                erasing_prob: 1.0,
                hsv: [0.015, 0.7, 0.4],
                degrees: 6.0,
                fliplr: 0.5,
                flipud: 0.5,
                ..cfg
            },
        ] {
            let tf = TrainTransform::train(s, aug, 0, 0);
            for size in [[s, s], [s, s / 2], [s / 2, s]] {
                let plane = (size[0] * size[1]) as usize;
                let mut rng_apply = Rng::new(42);
                let want = if size == [s, s] {
                    tf.apply_dataset(&ds, 0, &mut rng_apply)
                } else {
                    tf.apply_dataset_rect(size, &ds, 0, &mut rng_apply)
                }
                .unwrap();
                let (mut r, mut g, mut b) = (vec![0u8; plane], vec![0u8; plane], vec![0u8; plane]);
                let mut rng_planar = Rng::new(42);
                let meta = tf
                    .apply_into_planar(
                        size,
                        0,
                        ds.len(),
                        &|i| ds.get(i).map(|sm| FetchedSample::decoded(i, sm)),
                        &mut rng_planar,
                        &mut PlanarDst::U8 { r: &mut r, g: &mut g, b: &mut b },
                    )
                    .unwrap();
                assert_eq!(rng_apply.next_u64(), rng_planar.next_u64(), "rng stream diverged for {aug:?}");
                assert_eq!(meta.boxes.len(), want.sample.boxes.len());
                for (gb, wb) in meta.boxes.iter().zip(&want.sample.boxes) {
                    assert_eq!(gb.class, wb.class);
                    assert_eq!(
                        [gb.cx.to_bits(), gb.cy.to_bits(), gb.w.to_bits(), gb.h.to_bits()],
                        [wb.cx.to_bits(), wb.cy.to_bits(), wb.w.to_bits(), wb.h.to_bits()],
                    );
                }
                let pixels = want.sample.image.data.as_chunks::<3>().0;
                assert_eq!(pixels.len(), plane);
                for (i, px) in pixels.iter().enumerate() {
                    assert_eq!([r[i], g[i], b[i]], *px, "{size:?} at pixel {i} for {aug:?}");
                }
            }
        }
    }
}
