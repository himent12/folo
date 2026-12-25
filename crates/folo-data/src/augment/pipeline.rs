//! The training transform: mosaic → affine → copy-paste → mixup → HSV → flips → photometric jitter, ending at
//! `imgsz x imgsz`.

use super::copy_paste::copy_paste_recording;
use super::geometry::{
    fit_rect_dims, flip_lr_image, flip_ud_image, random_affine_matrix, transform_boxes_in_place,
};
use super::hsv::{HsvTables, apply_hsv_tables, random_hsv_tables};
use super::mosaic::{extend_boxes_and_weights, mixup_weight, mosaic_plane_rect_parts};
use super::photometric::{
    apply_erasing_image, apply_erasing_planar, box_blur_3x3, filter_erased_boxes, plan_erasing,
    random_erasing, to_grayscale,
};
use super::{AugmentConfig, flip_lr, flip_ud, random_hsv};
use crate::bbox::BBox;
use crate::buffers::{self, scratch_u8};
use crate::dataset::Dataset;
use crate::error::{DataError, Result};
use crate::image::{Image, Sample};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE, letterbox};
use crate::ram_cache::Entry as RamEntry;
use crate::rng::Rng;
use crate::simd::hsv::rgb_row_to_planar_fused;
use crate::simd::planar::{mixup_blend_u8, mixup_blend_u8_into};
use crate::simd::{PlanarDst, for_planar_bands};
use crate::vfm::{
    PasteOp, VfmContext, VfmSample, VfmSamples, VfmStore, VfmTile, apply_copy_paste_vfm, blend_mixup_vfm,
    flip_vfm_in_place, warp_vfm_from_tiles,
};
use crate::warp::{Affine, Plane, PlaneTiles, Tile, warp_plane, warp_plane_fused};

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

    pub(crate) fn image(&self) -> &Image {
        &self.sample().image
    }

    pub(crate) fn letterbox_into(
        self,
        size: [u32; 2],
        dst: &mut PlanarDst<'_>,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<ProducedMeta> {
        let (opts, src) = (LetterboxOptions::default(), self.sample());
        let lb = Letterbox::compute(src.image.width, src.image.height, size[0], size[1], &opts);
        lb.apply_planar_dst(&src.image, PAD_VALUE, dst);
        let (orig_size, index) = (self.orig_size(), self.index());
        let (boxes, letterbox) = map_letterbox_boxes(src, orig_size, lb, size, &opts);
        let weights = src.weights.clone();
        let vfm_out = vfm
            .map(|ctx| {
                let tile = letterbox_vfm_tile(index, lb);
                warp_vfm_from_tiles(ctx, &[tile], &Affine::IDENTITY, size, false, false)
            })
            .transpose()?;
        self.recycle();
        Ok(ProducedMeta { index, orig_size, letterbox, boxes, weights, vfm: vfm_out })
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
        let (index, orig_size) = (self.index(), self.orig_size());
        let image = crate::resize::resize(&self.sample().image, nw, nh);
        let (boxes, weights) = match self {
            FetchedSample::Owned(f) => {
                buffers::recycle(f.sample.image.data);
                (f.sample.boxes, f.sample.weights)
            }
            FetchedSample::Shared { entry, .. } => (entry.0.boxes.clone(), entry.0.weights.clone()),
        };
        FetchedSample::Owned(Fetched { index, sample: Sample { image, boxes, weights }, orig_size })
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
    fn into_produced(
        self,
        boxes: Vec<BBox>,
        weights: Option<Vec<f32>>,
        vfm: Option<VfmSamples>,
    ) -> ProducedMeta {
        ProducedMeta {
            index: self.index,
            orig_size: self.orig_size,
            letterbox: self.letterbox,
            boxes,
            weights,
            vfm,
        }
    }

    fn into_transformed(self, sample: Sample) -> Transformed {
        Transformed { index: self.index, sample, orig_size: self.orig_size, letterbox: self.letterbox }
    }
}

fn letterbox_vfm_tile(dataset_index: usize, lb: Letterbox) -> VfmTile {
    let ([rw, rh], [left, top]) = (lb.resized, lb.pad.map(|v| v as i64));
    VfmTile {
        dataset_index,
        dst: [left, top, left + rw as i64, top + rh as i64],
        src: [0, 0],
        img_size: [rw, rh],
    }
}

fn mosaic_vfm_tiles(
    plane: &Plane<'_>,
    parts: &[FetchedSample; 4],
    tile_parts: [u8; 4],
) -> ([VfmTile; 4], usize) {
    let mut out = [VfmTile { dataset_index: 0, dst: [0; 4], src: [0; 2], img_size: [0; 2] }; 4];
    let mut n = 0;
    for (ti, t) in plane.tiles.iter().enumerate() {
        out[n] = VfmTile {
            dataset_index: parts[tile_parts[ti] as usize].index(),
            dst: t.dst,
            src: t.src,
            img_size: [t.img.width, t.img.height],
        };
        n += 1;
    }
    (out, n)
}

struct LetterboxTile {
    f: FetchedSample,
    resized: Option<Image>,
    dst_rect: [i64; 4],
    boxes: Vec<BBox>,
    weights: Option<Vec<f32>>,
    meta: PrimaryMeta,
}

impl LetterboxTile {
    fn prepare(f: FetchedSample, out: [u32; 2]) -> Self {
        let (opts, src) = (LetterboxOptions::default(), f.sample());
        let lb_img = Letterbox::compute(src.image.width, src.image.height, out[0], out[1], &opts);
        let (boxes, letterbox) = map_letterbox_boxes(src, f.orig_size(), lb_img, out, &opts);
        let weights = src.weights.clone();
        let ([rw, rh], [left, top]) = (lb_img.resized, lb_img.pad.map(|v| v as i64));
        let resized = ((src.image.width, src.image.height) != (rw, rh))
            .then(|| crate::resize::resize(&src.image, rw, rh));
        let meta = PrimaryMeta { index: f.index(), orig_size: f.orig_size(), letterbox };
        LetterboxTile {
            f,
            resized,
            dst_rect: [left, top, left + rw as i64, top + rh as i64],
            boxes,
            weights,
            meta,
        }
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

    fn vfm_tile(&self) -> VfmTile {
        VfmTile {
            dataset_index: self.meta.index,
            dst: self.dst_rect,
            src: [0, 0],
            img_size: [
                (self.dst_rect[2] - self.dst_rect[0]) as u32,
                (self.dst_rect[3] - self.dst_rect[1]) as u32,
            ],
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
    pub weights: Option<Vec<f32>>,
    pub vfm: Option<VfmSamples>,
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

struct PostOps {
    hsv: Option<HsvTables>,
    ud: bool,
    lr: bool,
    blur: bool,
    gray: bool,
    erase: bool,
}

impl PostOps {
    fn sample(cfg: &AugmentConfig, boxes: &mut [BBox], rng: &mut Rng) -> Self {
        let hsv = random_hsv_tables(cfg.hsv, rng);
        let (ud, lr) = (rng.chance(cfg.flipud), rng.chance(cfg.fliplr));
        let (blur, gray, erase) =
            (rng.chance(cfg.blur_prob), rng.chance(cfg.gray_prob), rng.chance(cfg.erasing_prob));
        for b in boxes.iter_mut() {
            if ud {
                b.cy = 1.0 - b.cy;
            }
            if lr {
                b.cx = 1.0 - b.cx;
            }
        }
        PostOps { hsv, ud, lr, blur, gray, erase }
    }

    fn erase_planar(
        &self,
        dst: &mut PlanarDst<'_>,
        boxes: &mut Vec<BBox>,
        weights: Option<&mut Vec<f32>>,
        w: u32,
        h: u32,
        rng: &mut Rng,
    ) {
        if self.erase {
            let plan = plan_erasing(w, h, rng);
            apply_erasing_planar(dst, w, &plan);
            filter_erased_boxes(boxes, weights, w, h, &plan);
        }
    }

    fn finish_image(
        &self,
        img: &mut Image,
        boxes: &mut Vec<BBox>,
        weights: Option<&mut Vec<f32>>,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
    ) {
        let (w, h) = (img.width, img.height);
        if !self.blur && !self.gray {
            image_to_planar_fused(img, self.hsv.as_ref(), self.ud, self.lr, dst);
            self.erase_planar(dst, boxes, weights, w, h, rng);
            return;
        }
        if let Some(t) = &self.hsv {
            apply_hsv_tables(img, t);
        }
        if self.ud {
            flip_ud_image(img);
        }
        if self.lr {
            flip_lr_image(img);
        }
        if self.blur {
            box_blur_3x3(img);
        }
        if self.gray {
            to_grayscale(img);
        }
        if self.erase {
            let plan = plan_erasing(w, h, rng);
            apply_erasing_image(img, &plan);
            filter_erased_boxes(boxes, weights, w, h, &plan);
        }
        image_to_planar_fused(img, None, false, false, dst);
    }
}

enum PlaneOutcome {
    Fused(Option<VfmSamples>),
    NeedsCopyPaste(Image, Option<VfmSamples>),
    NeedsMixup(Image, Option<VfmSamples>),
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

    /// Produces the transformed sample for `index` of `ds` together with its augmentation-aligned P5 VFM target.
    pub fn apply_dataset_with_vfm(
        &self,
        size: [u32; 2],
        ds: &dyn Dataset,
        index: usize,
        store: &VfmStore,
        rng: &mut Rng,
    ) -> Result<(Transformed, VfmSample)> {
        let lookup = |i: usize| ds.image_path(i).and_then(|p| store.lookup_path(p));
        let vfm_ctx = VfmContext { store, lookup: &lookup, want_p4: false };
        let (tr, vfm) = self.apply_rect_inner(
            size,
            index,
            ds.len(),
            &|i| ds.get(i).map(|s| Fetched::decoded(i, s)),
            rng,
            Some(&vfm_ctx),
        )?;
        Ok((tr, vfm.expect("vfm context always produces VfmSamples").p5))
    }

    /// Produces the transformed sample for `index` of `ds` together with its augmentation-aligned
    /// P5 (`stride 32`) and P4 (`stride 16`) VFM targets, sharing each donor `.fvfm` record read.
    pub fn apply_dataset_with_vfm_dual(
        &self,
        size: [u32; 2],
        ds: &dyn Dataset,
        index: usize,
        store: &VfmStore,
        rng: &mut Rng,
    ) -> Result<(Transformed, VfmSample, VfmSample)> {
        let lookup = |i: usize| ds.image_path(i).and_then(|p| store.lookup_path(p));
        let vfm_ctx = VfmContext { store, lookup: &lookup, want_p4: true };
        let (tr, vfm) = self.apply_rect_inner(
            size,
            index,
            ds.len(),
            &|i| ds.get(i).map(|s| Fetched::decoded(i, s)),
            rng,
            Some(&vfm_ctx),
        )?;
        let VfmSamples { p5, p4 } = vfm.expect("vfm context always produces VfmSamples");
        Ok((tr, p5, p4.expect("want_p4 always produces P4 VfmSample")))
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
        self.apply_rect_inner(size, index, len, fetch, rng, None).map(|(t, _)| t)
    }

    fn apply_rect_inner<F: Fn(usize) -> Result<Fetched>>(
        &self,
        size: [u32; 2],
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<(Transformed, Option<VfmSamples>)> {
        check_output_size(size)?;
        let fetch_owned = |i| fetch(i).map(FetchedSample::Owned);
        let Some(cfg) = &self.augment else {
            let f = fetch_owned(index)?;
            let opts = LetterboxOptions::default();
            let (image, lb_img) = letterbox(&f.sample().image, size[0], size[1], &opts);
            let (boxes, letterbox) = map_letterbox_boxes(f.sample(), f.orig_size(), lb_img, size, &opts);
            let weights = f.sample().weights.clone();
            let (out_index, orig_size) = (f.index(), f.orig_size());
            let vfm_out = vfm
                .map(|ctx| {
                    let tile = letterbox_vfm_tile(out_index, lb_img);
                    warp_vfm_from_tiles(ctx, &[tile], &Affine::IDENTITY, size, false, false)
                })
                .transpose()?;
            f.recycle();
            return Ok((
                Transformed {
                    index: out_index,
                    sample: Sample { image, boxes, weights },
                    orig_size,
                    letterbox,
                },
                vfm_out,
            ));
        };
        let (mut out, mut vfm_out) = self.one(cfg, size, index, len, &fetch_owned, rng, vfm)?;
        if self.mosaic && rng.chance(cfg.copy_paste) {
            let donor = fetch_owned(rng.below(len))?.into_fit_rect(size);
            let (donor_idx, donor_sz) = (donor.index(), [donor.image().width, donor.image().height]);
            let mut ops = vfm.is_some().then(Vec::new);
            copy_paste_recording(&mut out.sample, donor.sample(), &cfg.box_filter(), rng, ops.as_mut());
            donor.recycle();
            if let (Some(ctx), Some(v), Some(p)) = (vfm, vfm_out.as_mut(), ops.as_deref()) {
                apply_copy_paste_vfm(ctx, v, donor_idx, donor_sz, p)?;
            }
        }
        if self.mosaic && rng.chance(cfg.mixup) {
            let (other, other_vfm) = self.one(cfg, size, rng.below(len), len, &fetch_owned, rng, vfm)?;
            let wa = mixup_weight(rng);
            let n = out.sample.image.data.len().min(other.sample.image.data.len());
            mixup_blend_u8(&mut out.sample.image.data[..n], &other.sample.image.data[..n], wa);
            extend_boxes_and_weights(
                &mut out.sample.boxes,
                &mut out.sample.weights,
                &other.sample.boxes,
                other.sample.weights.as_deref(),
            );
            buffers::recycle(other.sample.image.data);
            if let (Some(v), Some(ov)) = (vfm_out.as_mut(), other_vfm.as_ref()) {
                blend_mixup_vfm(v, ov, wa);
            }
        }
        random_hsv(&mut out.sample.image, cfg.hsv, rng);
        let (ud, lr) = (rng.chance(cfg.flipud), rng.chance(cfg.fliplr));
        if ud {
            flip_ud(&mut out.sample);
        }
        if lr {
            flip_lr(&mut out.sample);
        }
        if let Some(v) = vfm_out.as_mut() {
            flip_vfm_in_place(v, ud, lr);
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
        Ok((out, vfm_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn warp_or_fuse_plane(
        &self,
        plane: &Plane,
        vfm_tiles: &[VfmTile],
        [ow, oh]: [u32; 2],
        boxes: &mut Vec<BBox>,
        weights: &mut Option<Vec<f32>>,
        orig_areas: Option<&[f32]>,
        cfg: &AugmentConfig,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<PlaneOutcome> {
        let m = random_affine_matrix(plane.width, plane.height, ow, oh, cfg, rng);
        let is_id = m.is_identity() && (plane.width, plane.height) == (ow, oh);
        if !is_id {
            transform_boxes_in_place(
                boxes,
                weights.as_mut(),
                orig_areas,
                plane.width,
                plane.height,
                &m,
                ow,
                oh,
                &cfg.box_filter(),
            );
        }
        let render_or_warp = || if is_id { plane.render() } else { warp_plane(plane, &m, ow, oh) };
        if self.mosaic && rng.chance(cfg.copy_paste) {
            let vfm_out =
                vfm.map(|c| warp_vfm_from_tiles(c, vfm_tiles, &m, [ow, oh], false, false)).transpose()?;
            return Ok(PlaneOutcome::NeedsCopyPaste(render_or_warp(), vfm_out));
        }
        if self.mosaic && rng.chance(cfg.mixup) {
            let vfm_out =
                vfm.map(|c| warp_vfm_from_tiles(c, vfm_tiles, &m, [ow, oh], false, false)).transpose()?;
            return Ok(PlaneOutcome::NeedsMixup(render_or_warp(), vfm_out));
        }
        let ops = PostOps::sample(cfg, boxes, rng);
        let vfm_out =
            vfm.map(|c| warp_vfm_from_tiles(c, vfm_tiles, &m, [ow, oh], ops.ud, ops.lr)).transpose()?;
        if ops.blur || ops.gray {
            let mut img = render_or_warp();
            ops.finish_image(&mut img, boxes, weights.as_mut(), rng, dst);
            buffers::recycle(img.data);
            return Ok(PlaneOutcome::Fused(vfm_out));
        }
        warp_plane_fused(plane, &m, ow, oh, ops.hsv.as_ref(), ops.ud, ops.lr, dst);
        ops.erase_planar(dst, boxes, weights.as_mut(), ow, oh, rng);
        Ok(PlaneOutcome::Fused(vfm_out))
    }

    /// Write directly into planar `dst` for `[width, height]`, matching [`Self::apply_rect`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_into_planar<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        size: [u32; 2],
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<ProducedMeta> {
        check_output_size(size)?;
        let Some(cfg) = &self.augment else {
            return fetch(index)?.letterbox_into(size, dst, vfm);
        };

        let (meta, boxes, weights, outcome) = if self.mosaic && rng.chance(cfg.mosaic) {
            let (parts, meta) = fetch_mosaic_parts(index, len, size, fetch, rng)?;
            let (plane, mut boxes, mut weights, orig_areas, tile_parts) = mosaic_plane_rect_parts(
                [parts[0].sample(), parts[1].sample(), parts[2].sample(), parts[3].sample()],
                size,
                rng,
            );
            let (v_tiles, vn) = if vfm.is_some() {
                mosaic_vfm_tiles(&plane, &parts, tile_parts)
            } else {
                ([VfmTile { dataset_index: 0, dst: [0; 4], src: [0; 2], img_size: [0; 2] }; 4], 0)
            };
            let outcome = self.warp_or_fuse_plane(
                &plane,
                &v_tiles[..vn],
                size,
                &mut boxes,
                &mut weights,
                Some(&orig_areas),
                cfg,
                rng,
                dst,
                vfm,
            );
            parts.into_iter().for_each(FetchedSample::recycle);
            (meta, boxes, weights, outcome?)
        } else {
            let mut tile = LetterboxTile::prepare(fetch(index)?, size);
            let (meta, mut boxes, mut weights) =
                (tile.meta, std::mem::take(&mut tile.boxes), tile.weights.take());
            let v_tile = [tile.vfm_tile()];
            let outcome = self.warp_or_fuse_plane(
                &tile.plane(size),
                &v_tile,
                size,
                &mut boxes,
                &mut weights,
                None,
                cfg,
                rng,
                dst,
                vfm,
            );
            tile.recycle();
            (meta, boxes, weights, outcome?)
        };

        match outcome {
            PlaneOutcome::Fused(vfm_out) => Ok(meta.into_produced(boxes, weights, vfm_out)),
            PlaneOutcome::NeedsCopyPaste(img, vfm_out) => self.finish_copy_paste_into_planar(
                cfg, size, meta, img, boxes, weights, vfm_out, len, fetch, rng, dst, vfm,
            ),
            PlaneOutcome::NeedsMixup(img, vfm_out) => self.finish_mixup_into_planar(
                cfg, size, meta, img, boxes, weights, vfm_out, len, fetch, rng, dst, vfm,
            ),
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
        weights: Option<Vec<f32>>,
        mut vfm_out: Option<VfmSamples>,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<ProducedMeta> {
        let donor = match fetch(rng.below(len)) {
            Ok(d) => d.into_fit_rect(size),
            Err(e) => {
                buffers::recycle(img.data);
                return Err(e);
            }
        };
        let (donor_idx, donor_sz) = (donor.index(), [donor.image().width, donor.image().height]);
        let mut sample = Sample { image: img, boxes, weights };
        let mut paste_ops: Option<Vec<PasteOp>> = vfm.is_some().then(Vec::new);
        copy_paste_recording(&mut sample, donor.sample(), &cfg.box_filter(), rng, paste_ops.as_mut());
        donor.recycle();
        let Sample { mut image, mut boxes, mut weights } = sample;
        if let (Some(ctx), Some(v), Some(p)) = (vfm, vfm_out.as_mut(), paste_ops.as_deref())
            && let Err(e) = apply_copy_paste_vfm(ctx, v, donor_idx, donor_sz, p)
        {
            buffers::recycle(image.data);
            return Err(e);
        }
        if self.mosaic && rng.chance(cfg.mixup) {
            return self.finish_mixup_into_planar(
                cfg, size, meta, image, boxes, weights, vfm_out, len, fetch, rng, dst, vfm,
            );
        }
        let ops = PostOps::sample(cfg, &mut boxes, rng);
        ops.finish_image(&mut image, &mut boxes, weights.as_mut(), rng, dst);
        buffers::recycle(image.data);
        if let Some(v) = vfm_out.as_mut() {
            flip_vfm_in_place(v, ops.ud, ops.lr);
        }
        Ok(meta.into_produced(boxes, weights, vfm_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mixup_into_planar<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        cfg: &AugmentConfig,
        size: [u32; 2],
        meta: PrimaryMeta,
        mut img: Image,
        mut boxes: Vec<BBox>,
        mut weights: Option<Vec<f32>>,
        mut vfm_out: Option<VfmSamples>,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<ProducedMeta> {
        let (other, other_vfm) = match self.one(cfg, size, rng.below(len), len, fetch, rng, vfm) {
            Ok(o) => o,
            Err(e) => {
                buffers::recycle(img.data);
                return Err(e);
            }
        };
        let wa = mixup_weight(rng);
        extend_boxes_and_weights(
            &mut boxes,
            &mut weights,
            &other.sample.boxes,
            other.sample.weights.as_deref(),
        );
        if let (Some(v), Some(ov)) = (vfm_out.as_mut(), other_vfm.as_ref()) {
            blend_mixup_vfm(v, ov, wa);
        }
        let ops = PostOps::sample(cfg, &mut boxes, rng);
        if ops.blur || ops.gray {
            let n = img.data.len().min(other.sample.image.data.len());
            mixup_blend_u8(&mut img.data[..n], &other.sample.image.data[..n], wa);
            buffers::recycle(other.sample.image.data);
            ops.finish_image(&mut img, &mut boxes, weights.as_mut(), rng, dst);
            buffers::recycle(img.data);
        } else {
            mixup_to_planar_fused(&img, &other.sample.image, wa, ops.hsv.as_ref(), ops.ud, ops.lr, dst);
            buffers::recycle(other.sample.image.data);
            buffers::recycle(img.data);
            ops.erase_planar(dst, &mut boxes, weights.as_mut(), size[0], size[1], rng);
        }
        if let Some(v) = vfm_out.as_mut() {
            flip_vfm_in_place(v, ops.ud, ops.lr);
        }
        Ok(meta.into_produced(boxes, weights, vfm_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn one<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        cfg: &AugmentConfig,
        out: [u32; 2],
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<(Transformed, Option<VfmSamples>)> {
        let [ow, oh] = out;
        if self.mosaic && rng.chance(cfg.mosaic) {
            let (parts, meta) = fetch_mosaic_parts(index, len, out, fetch, rng)?;
            let (plane, mut boxes, mut weights, orig_areas, tile_parts) = mosaic_plane_rect_parts(
                [parts[0].sample(), parts[1].sample(), parts[2].sample(), parts[3].sample()],
                out,
                rng,
            );
            let m = random_affine_matrix(plane.width, plane.height, ow, oh, cfg, rng);
            let is_id = m.is_identity() && (plane.width, plane.height) == (ow, oh);
            let image = if is_id {
                plane.render()
            } else {
                transform_boxes_in_place(
                    &mut boxes,
                    weights.as_mut(),
                    Some(&orig_areas),
                    plane.width,
                    plane.height,
                    &m,
                    ow,
                    oh,
                    &cfg.box_filter(),
                );
                warp_plane(&plane, &m, ow, oh)
            };
            let vfm_out = vfm
                .map(|ctx| {
                    let (v_tiles, vn) = mosaic_vfm_tiles(&plane, &parts, tile_parts);
                    warp_vfm_from_tiles(ctx, &v_tiles[..vn], &m, out, false, false)
                })
                .transpose();
            parts.into_iter().for_each(FetchedSample::recycle);
            let vfm_out = match vfm_out {
                Ok(v) => v,
                Err(e) => {
                    buffers::recycle(image.data);
                    return Err(e);
                }
            };
            Ok((meta.into_transformed(Sample { image, boxes, weights }), vfm_out))
        } else {
            let mut tile = LetterboxTile::prepare(fetch(index)?, out);
            let (meta, mut boxes, mut weights) =
                (tile.meta, std::mem::take(&mut tile.boxes), tile.weights.take());
            let m = random_affine_matrix(ow, oh, ow, oh, cfg, rng);
            let plane = tile.plane(out);
            let image = if m.is_identity() {
                plane.render()
            } else {
                transform_boxes_in_place(
                    &mut boxes,
                    weights.as_mut(),
                    None,
                    ow,
                    oh,
                    &m,
                    ow,
                    oh,
                    &cfg.box_filter(),
                );
                warp_plane(&plane, &m, ow, oh)
            };
            let vfm_out = vfm
                .map(|ctx| warp_vfm_from_tiles(ctx, &[tile.vfm_tile()], &m, out, false, false))
                .transpose();
            tile.recycle();
            let vfm_out = match vfm_out {
                Ok(v) => v,
                Err(e) => {
                    buffers::recycle(image.data);
                    return Err(e);
                }
            };
            Ok((meta.into_transformed(Sample { image, boxes, weights }), vfm_out))
        }
    }
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
