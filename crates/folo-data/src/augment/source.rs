//! Source sample wrappers, viewport-cropped tile preparation, and sample metadata for [`super::TrainTransform`].

use super::geometry::fit_rect_dims;
use super::mosaic::MosaicPlan;
use super::pipeline::Transformed;
use crate::bbox::BBox;
use crate::buffers;
use crate::dataset::Dataset;
use crate::dataset::file_log::read_image_file;
use crate::error::Result;
use crate::image::{Image, Sample, decode_with_path};
use crate::jpeg::{Deferred, RowStarts};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE};
use crate::ram_cache::Entry as RamEntry;
use crate::resize::{region_source, resize_region};
use crate::rng::Rng;
use crate::simd::PlanarDst;
use crate::vfm::{VfmContext, VfmSamples, VfmTile, warp_vfm_from_tiles};
use crate::warp::{Affine, Plane, PlaneTiles, Projective, Tile};
use std::sync::Arc;

crate::data_structs! {
    /// A sample as the transform's `fetch` delivers it.
    @plain Clone, Debug Fetched {
        pub index: usize => "Dataset index of the sample actually loaded.",
        pub sample: Sample => "The sample: as decoded, or already resized so its long side is the transform's `imgsz`.",
        pub orig_size: [u32; 2] => "Size `[width, height]` of the image as decoded (before any resize).",
    }
}

impl Fetched {
    /// A sample as decoded.
    pub fn decoded(index: usize, sample: Sample) -> Self {
        let orig_size = [sample.image.width, sample.image.height];
        Fetched { index, sample, orig_size }
    }
}

/// Internal fetched sample: owned (pixel buffer recycled after use), a shared read-only RAM-cache entry, or a JPEG
/// whose pixels are still encoded.
pub(crate) enum FetchedSample {
    Owned(Fetched),
    Shared {
        index: usize,
        entry: RamEntry,
    },
    /// `sample.image` has the upright size and no pixels: read them through [`FetchedSample::pixels`].
    Encoded {
        sample: Fetched,
        jpeg: Box<Deferred>,
    },
}

/// Pixels of a [`FetchedSample`]: its own, or decoded for the occasion and recycled on drop.
pub(super) enum Pixels<'a> {
    Held(&'a Image),
    Decoded(Image),
}

impl std::ops::Deref for Pixels<'_> {
    type Target = Image;
    fn deref(&self) -> &Image {
        match self {
            Pixels::Held(img) => img,
            Pixels::Decoded(img) => img,
        }
    }
}

impl Drop for Pixels<'_> {
    fn drop(&mut self) {
        if let Pixels::Decoded(img) = self {
            buffers::recycle(std::mem::take(&mut img.data));
        }
    }
}

impl FetchedSample {
    pub(crate) fn decoded(index: usize, sample: Sample) -> Self {
        FetchedSample::Owned(Fetched::decoded(index, sample))
    }

    /// Sample `index` of `ds`, equal to [`Dataset::get`] (also in failing), but with a JPEG's pixels left encoded
    /// when the dataset names its file. `notes` about the dataset's JPEGs make decoding them again cheaper.
    pub(crate) fn load(ds: &dyn Dataset, index: usize, notes: Option<&Arc<RowStarts>>) -> Result<Self> {
        let Some(path) = ds.encoded_image(index) else {
            return ds.get(index).map(|s| FetchedSample::decoded(index, s));
        };
        let sample = |image| Sample {
            image,
            boxes: ds.boxes(index).to_vec(),
            weights: ds.weights(index).map(<[f32]>::to_vec),
        };
        match Deferred::new(read_image_file(ds, path)?, path) {
            Ok(mut jpeg) => {
                if let Some(notes) = notes {
                    jpeg = jpeg.with_notes(notes, index);
                }
                let [width, height] = jpeg.size();
                let sample = Fetched::decoded(index, sample(Image { width, height, data: Vec::new() }));
                Ok(FetchedSample::Encoded { sample, jpeg: Box::new(jpeg) })
            }
            Err(bytes) => {
                let image = decode_with_path(&bytes, path);
                buffers::recycle_file(bytes);
                Ok(FetchedSample::decoded(index, sample(image?)))
            }
        }
    }

    /// The image, of which the caller reads only the pixels `[x0, y0, x1, y1)`.
    pub(super) fn pixels(&self, region: [u32; 4]) -> Result<Pixels<'_>> {
        match self {
            FetchedSample::Encoded { jpeg, .. } => jpeg.pixels(region).map(Pixels::Decoded),
            _ => Ok(Pixels::Held(&self.sample().image)),
        }
    }

    /// The sample with every pixel in memory.
    pub(crate) fn into_decoded(self) -> Result<Self> {
        let FetchedSample::Encoded { mut sample, jpeg } = self else { return Ok(self) };
        let image = jpeg.pixels([0, 0, sample.sample.image.width, sample.sample.image.height]);
        jpeg.recycle();
        sample.sample.image = image?;
        Ok(FetchedSample::Owned(sample))
    }

    pub(super) fn index(&self) -> usize {
        match self {
            FetchedSample::Owned(f) | FetchedSample::Encoded { sample: f, .. } => f.index,
            FetchedSample::Shared { index, .. } => *index,
        }
    }

    pub(super) fn sample(&self) -> &Sample {
        match self {
            FetchedSample::Owned(f) | FetchedSample::Encoded { sample: f, .. } => &f.sample,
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
        lb.apply_planar_dst(&*self.pixels([0, 0, src.image.width, src.image.height])?, PAD_VALUE, dst);
        let (orig_size, index) = (self.orig_size(), self.index());
        let (boxes, letterbox) = map_letterbox_boxes(src, orig_size, lb, size, &opts);
        let weights = src.weights.clone();
        let vfm_out = warp_vfm_opt(
            vfm,
            &[letterbox_vfm_tile(index, lb)],
            &Affine::IDENTITY.into(),
            size,
            false,
            false,
        )?;
        self.recycle();
        Ok(ProducedMeta { index, orig_size, letterbox, boxes, weights, vfm: vfm_out })
    }

    pub(super) fn orig_size(&self) -> [u32; 2] {
        match self {
            FetchedSample::Owned(f) | FetchedSample::Encoded { sample: f, .. } => f.orig_size,
            FetchedSample::Shared { entry, .. } => entry.1,
        }
    }

    pub(crate) fn into_fit_rect(self, [out_w, out_h]: [u32; 2]) -> Result<Self> {
        let (w, h) = (self.sample().image.width, self.sample().image.height);
        let (nw, nh) = fit_rect_dims(w, h, out_w, out_h);
        if (nw, nh) == (w, h) {
            return self.into_decoded();
        }
        let (index, orig_size) = (self.index(), self.orig_size());
        let image = crate::resize::resize(&*self.pixels([0, 0, w, h])?, nw, nh);
        let (boxes, weights) = match self {
            FetchedSample::Owned(f) => {
                buffers::recycle(f.sample.image.data);
                (f.sample.boxes, f.sample.weights)
            }
            FetchedSample::Encoded { sample, jpeg } => {
                jpeg.recycle();
                (sample.sample.boxes, sample.sample.weights)
            }
            FetchedSample::Shared { entry, .. } => (entry.0.boxes.clone(), entry.0.weights.clone()),
        };
        Ok(FetchedSample::Owned(Fetched { index, sample: Sample { image, boxes, weights }, orig_size }))
    }

    pub(super) fn recycle(self) {
        match self {
            FetchedSample::Owned(f) => buffers::recycle(f.sample.image.data),
            FetchedSample::Encoded { jpeg, .. } => jpeg.recycle(),
            FetchedSample::Shared { .. } => {}
        }
    }
}

pub(super) fn map_letterbox_boxes(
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
pub(super) struct PrimaryMeta {
    pub index: usize,
    pub orig_size: [u32; 2],
    pub letterbox: Letterbox,
}

impl PrimaryMeta {
    pub(super) fn into_produced(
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

    pub(super) fn into_transformed(self, sample: Sample) -> Transformed {
        Transformed { index: self.index, sample, orig_size: self.orig_size, letterbox: self.letterbox }
    }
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

pub(super) fn warp_vfm_opt(
    vfm: Option<&VfmContext<'_>>,
    tiles: &[VfmTile],
    m: &Projective,
    size: [u32; 2],
    flip_ud: bool,
    flip_lr: bool,
) -> Result<Option<VfmSamples>> {
    vfm.map(|ctx| warp_vfm_from_tiles(ctx, tiles, m, size, flip_ud, flip_lr)).transpose()
}

pub(super) fn letterbox_vfm_tile(dataset_index: usize, lb: Letterbox) -> VfmTile {
    let ([rw, rh], [left, top]) = (lb.resized, lb.pad.map(|v| v as i64));
    VfmTile {
        dataset_index,
        dst: [left, top, left + rw as i64, top + rh as i64],
        src: [0, 0],
        img_size: [rw, rh],
    }
}

pub(super) fn mosaic_vfm_tiles(plan: &MosaicPlan, parts: &[FetchedSample; 4]) -> ([VfmTile; 4], usize) {
    let mut out = [VfmTile { dataset_index: 0, dst: [0; 4], src: [0; 2], img_size: [0; 2] }; 4];
    let mut n = 0;
    for spec in plan.tiles[..plan.tile_count].iter().flatten() {
        out[n] = VfmTile {
            dataset_index: parts[spec.part_idx as usize].index(),
            dst: spec.dst,
            src: spec.src,
            img_size: spec.fitted_size,
        };
        n += 1;
    }
    (out, n)
}

#[inline]
pub(super) fn intersect_dst(dst: [i64; 4], vp: Option<[i64; 4]>) -> Option<[i64; 4]> {
    let [vx0, vy0, vx1, vy1] = vp?;
    let (cx0, cy0, cx1, cy1) = (dst[0].max(vx0), dst[1].max(vy0), dst[2].min(vx1), dst[3].min(vy1));
    (cx0 < cx1 && cy0 < cy1).then_some([cx0, cy0, cx1, cy1])
}

/// Part of an image on a plane: `(pixels, dst, src)` of a [`Tile`], where `None` stands for the image's own pixels.
pub(super) type TilePart = (Option<Image>, [i64; 4], [i64; 2]);

/// Makes the pixels of `f`, resized to `fitted` and placed at `dst` from its pixel `src` on, that `visible` (inside
/// `dst`) covers. Resizes, and decodes, no more than that.
pub(super) fn visible_tile(
    f: &FetchedSample,
    fitted: [u32; 2],
    dst: [i64; 4],
    src: [i64; 2],
    visible: [i64; 4],
) -> Result<TilePart> {
    let size = [f.image().width, f.image().height];
    let (x, y) = ((src[0] + visible[0] - dst[0]) as u32, (src[1] + visible[1] - dst[1]) as u32);
    let (w, h) = ((visible[2] - visible[0]) as u32, (visible[3] - visible[1]) as u32);
    if size != fitted {
        let pixels = f.pixels(region_source(size, fitted, [x, y, w, h]))?;
        let part = resize_region(&pixels, fitted[0], fitted[1], x, y, w, h);
        return Ok((Some(part), visible, [0, 0]));
    }
    let mut pixels = f.pixels([x, y, x + w, y + h])?;
    Ok(match &mut pixels {
        Pixels::Held(_) => (None, dst, src),
        Pixels::Decoded(img) => {
            let img = Image { width: img.width, height: img.height, data: std::mem::take(&mut img.data) };
            (Some(img), visible, [i64::from(x), i64::from(y)])
        }
    })
}

pub(super) struct LetterboxTile {
    f: FetchedSample,
    /// Pixels made for the plane, when `f`'s own do not serve.
    part: Option<Image>,
    dst_rect: [i64; 4],
    pub boxes: Vec<BBox>,
    pub weights: Option<Vec<f32>>,
    pub meta: PrimaryMeta,
}

impl LetterboxTile {
    pub(super) fn prepare(f: FetchedSample, out: [u32; 2]) -> Self {
        let (opts, src) = (LetterboxOptions::default(), f.sample());
        let lb_img = Letterbox::compute(src.image.width, src.image.height, out[0], out[1], &opts);
        let (boxes, letterbox) = map_letterbox_boxes(src, f.orig_size(), lb_img, out, &opts);
        let weights = src.weights.clone();
        let ([rw, rh], [left, top]) = (lb_img.resized, lb_img.pad.map(|v| v as i64));
        let dst_rect = [left, top, left + rw as i64, top + rh as i64];
        let meta = PrimaryMeta { index: f.index(), orig_size: f.orig_size(), letterbox };
        LetterboxTile { f, part: None, dst_rect, boxes, weights, meta }
    }

    pub(super) fn plane_for_viewport(
        &mut self,
        [ow, oh]: [u32; 2],
        vp: Option<[i64; 4]>,
    ) -> Result<Plane<'_>> {
        let mut tiles = PlaneTiles::new();
        if let Some(visible) = intersect_dst(self.dst_rect, vp) {
            let fitted = self.vfm_tile().img_size;
            let (part, dst, src) = visible_tile(&self.f, fitted, self.dst_rect, [0, 0], visible)?;
            self.part = part;
            tiles.push(Tile { img: self.part.as_ref().unwrap_or(self.f.image()), dst, src });
        }
        Ok(Plane { width: ow, height: oh, fill: [PAD_VALUE; 3], tiles })
    }

    pub(super) fn vfm_tile(&self) -> VfmTile {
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

    pub(super) fn recycle(self) {
        if let Some(part) = self.part {
            buffers::recycle(part.data);
        }
        self.f.recycle();
    }
}

pub(super) fn fetch_mosaic_raw<F: Fn(usize) -> Result<FetchedSample>>(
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
    let p1 = match fetch(ids[1]) {
        Ok(p) => p,
        Err(e) => {
            p0.recycle();
            return Err(e);
        }
    };
    let p2 = match fetch(ids[2]) {
        Ok(p) => p,
        Err(e) => {
            p0.recycle();
            p1.recycle();
            return Err(e);
        }
    };
    let p3 = match fetch(ids[3]) {
        Ok(p) => p,
        Err(e) => {
            p0.recycle();
            p1.recycle();
            p2.recycle();
            return Err(e);
        }
    };
    Ok(([p0, p1, p2, p3], meta))
}
