//! The training transform: mosaic → affine and perspective → copy-paste → mixup → CutMix → HSV → flips → photometric
//! jitter → channel swap, ending at `imgsz x imgsz`.

use super::AugmentConfig;
use super::copy_paste::copy_paste_recording;
use super::cutmix::cutmix_rect;
use super::geometry::{fit_rect_dims, flip_lr_image, flip_ud_image, transform_boxes_in_place};
use super::hsv::{HsvTables, apply_hsv_tables, random_hsv_tables};
use super::mosaic::{extend_boxes_and_weights, mixup_weight, plan_mosaic_rect, warp_viewport};
use super::perspective::random_projective_matrix;
use super::photometric::{
    apply_erasing_image, apply_erasing_planar, box_blur_3x3, filter_erased_boxes, plan_erasing,
    swap_red_blue, to_grayscale,
};
use super::source::{
    Fetched, FetchedSample, LetterboxTile, PrimaryMeta, ProducedMeta, TilePart, fetch_mosaic_raw,
    intersect_dst, letterbox_vfm_tile, map_letterbox_boxes, mosaic_vfm_tiles, visible_tile, warp_vfm_opt,
};
use crate::bbox::BBox;
use crate::buffers::{self, scratch_u8};
use crate::dataset::Dataset;
use crate::error::Result;
use crate::image::{Image, Sample};
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE, letterbox};
use crate::rng::Rng;
use crate::simd::hsv::rgb_row_to_planar_fused;
use crate::simd::planar::{mixup_blend_u8, mixup_blend_u8_into};
use crate::simd::{PlanarDst, for_planar_bands};
use crate::vfm::{
    PasteOp, VfmContext, VfmSample, VfmSamples, VfmStore, VfmTile, apply_copy_paste_vfm, blend_mixup_vfm,
    flip_vfm_in_place, paste_vfm_rect,
};
use crate::warp::{Affine, Plane, PlaneTiles, Projective, Tile, warp_plane, warp_plane_fused};

fn check_output_size([ow, oh]: [u32; 2]) -> Result<()> {
    if ow == 0 || oh == 0 || ow > u32::MAX / 2 || oh > u32::MAX / 2 {
        crate::error::bail_cfg!("output size must be in 1..={} per side, got {ow}x{oh}", u32::MAX / 2);
    }
    if u64::from(ow) * u64::from(oh) > (isize::MAX as u64) / 3 {
        crate::error::bail_cfg!("output {ow}x{oh} overflows the RGB buffer");
    }
    Ok(())
}

#[inline(always)]
fn planar_fused_inner<const BLEND: bool>(
    a: &Image,
    b: &Image,
    wa: u32,
    hsv: Option<&HsvTables>,
    flip_ud: bool,
    flip_lr: bool,
    dst: &mut PlanarDst<'_>,
) {
    let (w, h, stride) = (a.width as usize, a.height as usize, a.stride());
    for_planar_bands(dst, w, h, |dy0, band| {
        let mut row_buf = if BLEND { scratch_u8(stride) } else { buffers::ScratchU8::empty() };
        for bi in 0..band.rows(w) {
            let off = if flip_ud { h - 1 - (dy0 + bi) } else { dy0 + bi } * stride;
            let row = if BLEND {
                mixup_blend_u8_into(&a.data[off..off + stride], &b.data[off..off + stride], wa, &mut row_buf);
                &row_buf
            } else {
                &a.data[off..off + stride]
            };
            rgb_row_to_planar_fused(row, hsv, flip_lr, &mut band.row_slices(bi, w));
        }
    });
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
    match wa {
        256 => planar_fused_inner::<false>(a, a, 256, hsv, flip_ud, flip_lr, dst),
        0 => planar_fused_inner::<false>(b, b, 256, hsv, flip_ud, flip_lr, dst),
        _ => planar_fused_inner::<true>(a, b, wa, hsv, flip_ud, flip_lr, dst),
    }
}

fn image_to_planar_fused(
    img: &Image,
    hsv: Option<&HsvTables>,
    flip_ud: bool,
    flip_lr: bool,
    dst: &mut PlanarDst<'_>,
) {
    planar_fused_inner::<false>(img, img, 256, hsv, flip_ud, flip_lr, dst);
}

struct PostOps {
    hsv: Option<HsvTables>,
    ud: bool,
    lr: bool,
    blur: bool,
    gray: bool,
    erase: bool,
    bgr: bool,
}

impl PostOps {
    fn sample(cfg: &AugmentConfig, boxes: &mut [BBox], rng: &mut Rng) -> Self {
        let hsv = random_hsv_tables(cfg.hsv, rng);
        let (ud, lr) = (rng.chance(cfg.flipud), rng.chance(cfg.fliplr));
        let (blur, gray, erase) =
            (rng.chance(cfg.blur_prob), rng.chance(cfg.gray_prob), rng.chance(cfg.erasing_prob));
        let bgr = rng.chance(cfg.bgr_prob);
        for b in boxes.iter_mut() {
            if ud {
                b.cy = 1.0 - b.cy;
            }
            if lr {
                b.cx = 1.0 - b.cx;
            }
        }
        PostOps { hsv, ud, lr, blur, gray, erase, bgr }
    }

    /// The planes to write red, green and blue to, so that the channel swap costs nothing.
    fn planes<'d>(&self, dst: &'d mut PlanarDst<'_>) -> PlanarDst<'d> {
        if self.bgr { dst.swapped() } else { dst.reborrow() }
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

    fn apply_to_image(
        &self,
        img: &mut Image,
        boxes: &mut Vec<BBox>,
        weights: Option<&mut Vec<f32>>,
        rng: &mut Rng,
    ) {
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
            let plan = plan_erasing(img.width, img.height, rng);
            apply_erasing_image(img, &plan);
            filter_erased_boxes(boxes, weights, img.width, img.height, &plan);
        }
        if self.bgr {
            swap_red_blue(img);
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
        if !self.blur && !self.gray {
            let (w, h) = (img.width, img.height);
            let dst = &mut self.planes(dst);
            image_to_planar_fused(img, self.hsv.as_ref(), self.ud, self.lr, dst);
            self.erase_planar(dst, boxes, weights, w, h, rng);
            return;
        }
        self.apply_to_image(img, boxes, weights, rng);
        image_to_planar_fused(img, None, false, false, dst);
    }
}

struct PrimaryPlaneResult<T> {
    meta: PrimaryMeta,
    boxes: Vec<BBox>,
    weights: Option<Vec<f32>>,
    value: T,
}

/// The steps that mix in another sample, in order.
#[derive(Clone, Copy, PartialEq)]
enum Step {
    CopyPaste,
    Mixup,
    Cutmix,
}

enum PlaneOutcome {
    Fused(Option<VfmSamples>),
    /// The warped image, which other samples join from step `first` on.
    Deferred {
        img: Image,
        vfm: Option<VfmSamples>,
        first: Step,
    },
}

crate::data_structs! {
    /// A transformed sample plus the letterbox geometry of its primary image.
    @plain Clone, Debug Transformed {
        pub index: usize => "Dataset index of the primary image actually used.",
        pub sample: Sample => "The `imgsz x imgsz` result.",
        pub orig_size: [u32; 2] => "Size `[width, height]` of the primary source image as decoded (also when it came pre-resized).",
        pub letterbox: Letterbox => "The letterbox step applied to the primary image (maps predictions back for unaugmented validation samples).",
    }
    /// YOLO-style training (or validation) transform producing square `imgsz` images.
    @plain Clone, Copy, Debug TrainTransform {
        pub imgsz: u32 => "Output side in pixels.",
        pub augment: Option<AugmentConfig> => "Augmentation parameters; `None` means validation: letterbox only.",
        pub mosaic: bool => "Whether mosaic (and copy-paste, mixup and CutMix) may run; see [`AugmentConfig::mosaic_active`].",
    }
}

impl TrainTransform {
    /// A training transform for zero-based `epoch`, applying decay and closure when `epochs` is known (nonzero).
    pub fn train(imgsz: u32, augment: AugmentConfig, epoch: u32, epochs: u32) -> Self {
        let augment = augment.for_epoch(epoch, epochs);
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

    fn apply_dataset_vfm_inner(
        &self,
        size: [u32; 2],
        ds: &dyn Dataset,
        index: usize,
        store: &VfmStore,
        rng: &mut Rng,
        want_p4: bool,
    ) -> Result<(Transformed, VfmSamples)> {
        let lookup = |i: usize| ds.image_path(i).and_then(|p| store.lookup_path(p));
        let vfm_ctx = VfmContext { store, lookup: &lookup, want_p4, want_p3: false };
        let (tr, vfm) = self.apply_rect_inner(
            size,
            index,
            ds.len(),
            &|i| ds.get(i).map(|s| Fetched::decoded(i, s)),
            rng,
            Some(&vfm_ctx),
        )?;
        Ok((tr, vfm.expect("vfm context always produces VfmSamples")))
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
        let (tr, vfm) = self.apply_dataset_vfm_inner(size, ds, index, store, rng, false)?;
        Ok((tr, vfm.p5))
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
        let (tr, VfmSamples { p5, p4, .. }) =
            self.apply_dataset_vfm_inner(size, ds, index, store, rng, true)?;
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
            let vfm_out = warp_vfm_opt(
                vfm,
                &[letterbox_vfm_tile(out_index, lb_img)],
                &Affine::IDENTITY.into(),
                size,
                false,
                false,
            )?;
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
            copy_paste_step(cfg, size, len, &fetch_owned, rng, &mut out.sample, vfm_out.as_mut(), vfm)?;
        }
        if self.mosaic && rng.chance(cfg.mixup) {
            let (other, other_vfm) = self.one(cfg, size, rng.below(len), len, &fetch_owned, rng, vfm)?;
            let wa = mixup_weight(rng);
            extend_boxes_and_weights(
                &mut out.sample.boxes,
                &mut out.sample.weights,
                &other.sample.boxes,
                other.sample.weights.as_deref(),
            );
            blend_mixed(&mut out.sample.image, Some((other.sample.image, wa)));
            if let (Some(v), Some(ov)) = (vfm_out.as_mut(), other_vfm.as_ref()) {
                blend_mixup_vfm(v, ov, wa);
            }
        }
        if self.mosaic && rng.chance(cfg.cutmix) {
            self.cutmix_step(cfg, size, len, &fetch_owned, rng, &mut out.sample, vfm_out.as_mut(), vfm)?;
        }
        let ops = PostOps::sample(cfg, &mut out.sample.boxes, rng);
        ops.apply_to_image(&mut out.sample.image, &mut out.sample.boxes, out.sample.weights.as_mut(), rng);
        if let Some(v) = vfm_out.as_mut() {
            flip_vfm_in_place(v, ops.ud, ops.lr);
        }
        Ok((out, vfm_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn with_primary_plane<F, T, G>(
        &self,
        cfg: &AugmentConfig,
        out: [u32; 2],
        index: usize,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        need_vfm_tiles: bool,
        run: G,
    ) -> Result<PrimaryPlaneResult<T>>
    where
        F: Fn(usize) -> Result<FetchedSample>,
        G: FnOnce(
            &Plane<'_>,
            &Projective,
            &[VfmTile],
            &mut Vec<BBox>,
            &mut Option<Vec<f32>>,
            Option<&[f32]>,
            &mut Rng,
        ) -> Result<T>,
    {
        if self.mosaic && rng.chance(cfg.mosaic) {
            let (parts, meta) = fetch_mosaic_raw(index, len, out, fetch, rng)?;
            let fitted_sizes = parts.each_ref().map(|p| {
                let (w, h) = (p.image().width, p.image().height);
                let (nw, nh) = fit_rect_dims(w, h, out[0], out[1]);
                [nw, nh]
            });
            let mut plan = plan_mosaic_rect(
                [parts[0].sample(), parts[1].sample(), parts[2].sample(), parts[3].sample()],
                fitted_sizes,
                out,
                rng,
            );
            let [pw, ph] = plan.plane_size;
            let m = random_projective_matrix(pw, ph, out[0], out[1], cfg, rng);
            let vp = warp_viewport(&m, pw, ph, out[0], out[1]);
            let mut made: [Option<TilePart>; 4] = [const { None }; 4];
            for (made, spec) in made.iter_mut().zip(plan.tiles[..plan.tile_count].iter().flatten()) {
                let Some(visible) = intersect_dst(spec.dst, vp) else { continue };
                let part = &parts[spec.part_idx as usize];
                *made = Some(visible_tile(part, spec.fitted_size, spec.dst, spec.src, visible)?);
            }
            let mut tiles = PlaneTiles::new();
            for (made, spec) in made.iter().zip(plan.tiles.iter().flatten()) {
                let Some((pixels, dst, src)) = made else { continue };
                let img = pixels.as_ref().unwrap_or(parts[spec.part_idx as usize].image());
                tiles.push(Tile { img, dst: *dst, src: *src });
            }
            let plane = Plane { width: pw, height: ph, fill: [PAD_VALUE; 3], tiles };
            let (v_tiles, vn) = if need_vfm_tiles {
                mosaic_vfm_tiles(&plan, &parts)
            } else {
                ([VfmTile { dataset_index: 0, dst: [0; 4], src: [0; 2], img_size: [0; 2] }; 4], 0)
            };
            let res = run(
                &plane,
                &m,
                &v_tiles[..vn],
                &mut plan.boxes,
                &mut plan.weights,
                Some(&plan.orig_areas),
                rng,
            );
            made.into_iter().flatten().filter_map(|t| t.0).for_each(|img| buffers::recycle(img.data));
            parts.into_iter().for_each(FetchedSample::recycle);
            Ok(PrimaryPlaneResult { meta, boxes: plan.boxes, weights: plan.weights, value: res? })
        } else {
            let mut tile = LetterboxTile::prepare(fetch(index)?, out);
            let (meta, mut boxes, mut weights) =
                (tile.meta, std::mem::take(&mut tile.boxes), tile.weights.take());
            let v_tile = [tile.vfm_tile()];
            let m = random_projective_matrix(out[0], out[1], out[0], out[1], cfg, rng);
            let vp = warp_viewport(&m, out[0], out[1], out[0], out[1]);
            let plane = tile.plane_for_viewport(out, vp)?;
            let res = run(&plane, &m, &v_tile, &mut boxes, &mut weights, None, rng);
            tile.recycle();
            Ok(PrimaryPlaneResult { meta, boxes, weights, value: res? })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn warp_or_fuse_plane(
        &self,
        plane: &Plane,
        m: &Projective,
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
        let is_id = m.is_identity() && (plane.width, plane.height) == (ow, oh);
        if !is_id {
            transform_boxes_in_place(
                boxes,
                weights.as_mut(),
                orig_areas,
                plane.width,
                plane.height,
                m,
                ow,
                oh,
                &cfg.box_filter(),
            );
        }
        let render_or_warp = || if is_id { plane.render() } else { warp_plane(plane, m, ow, oh) };
        let steps = [(Step::CopyPaste, cfg.copy_paste), (Step::Mixup, cfg.mixup), (Step::Cutmix, cfg.cutmix)];
        if let Some((first, _)) = steps.into_iter().find(|&(_, p)| self.mosaic && rng.chance(p)) {
            let vfm_out = warp_vfm_opt(vfm, vfm_tiles, m, [ow, oh], false, false)?;
            return Ok(PlaneOutcome::Deferred { img: render_or_warp(), vfm: vfm_out, first });
        }
        let ops = PostOps::sample(cfg, boxes, rng);
        let vfm_out = warp_vfm_opt(vfm, vfm_tiles, m, [ow, oh], ops.ud, ops.lr)?;
        if ops.blur || ops.gray {
            let mut img = render_or_warp();
            ops.finish_image(&mut img, boxes, weights.as_mut(), rng, dst);
            buffers::recycle(img.data);
            return Ok(PlaneOutcome::Fused(vfm_out));
        }
        let dst = &mut ops.planes(dst);
        warp_plane_fused(plane, m, ow, oh, ops.hsv.as_ref(), ops.ud, ops.lr, dst);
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
        let PrimaryPlaneResult { meta, boxes, weights, value: outcome } = self.with_primary_plane(
            cfg,
            size,
            index,
            len,
            fetch,
            rng,
            vfm.is_some(),
            |plane, m, v_tiles, boxes, weights, orig_areas, rng| {
                self.warp_or_fuse_plane(
                    plane, m, v_tiles, size, boxes, weights, orig_areas, cfg, rng, dst, vfm,
                )
            },
        )?;
        match outcome {
            PlaneOutcome::Fused(vfm_out) => Ok(meta.into_produced(boxes, weights, vfm_out)),
            PlaneOutcome::Deferred { img, vfm: vfm_out, first } => self.finish_deferred_into_planar(
                cfg,
                size,
                meta,
                Sample { image: img, boxes, weights },
                vfm_out,
                first,
                len,
                fetch,
                rng,
                dst,
                vfm,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_deferred_into_planar<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        cfg: &AugmentConfig,
        size: [u32; 2],
        meta: PrimaryMeta,
        mut sample: Sample,
        mut vfm_out: Option<VfmSamples>,
        first: Step,
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        dst: &mut PlanarDst<'_>,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<ProducedMeta> {
        // The image of a mixup and its weight, blended on the way to `dst` if nothing needs the result before.
        let mut mixed: Option<(Image, u32)> = None;
        let mut mix = || -> Result<()> {
            if first == Step::CopyPaste {
                copy_paste_step(cfg, size, len, fetch, rng, &mut sample, vfm_out.as_mut(), vfm)?;
            }
            if first == Step::Mixup || (first == Step::CopyPaste && rng.chance(cfg.mixup)) {
                let (Transformed { sample: other, .. }, other_vfm) =
                    self.one(cfg, size, rng.below(len), len, fetch, rng, vfm)?;
                let wa = mixup_weight(rng);
                let weights = other.weights.as_deref();
                extend_boxes_and_weights(&mut sample.boxes, &mut sample.weights, &other.boxes, weights);
                if let (Some(v), Some(ov)) = (vfm_out.as_mut(), other_vfm.as_ref()) {
                    blend_mixup_vfm(v, ov, wa);
                }
                mixed = Some((other.image, wa));
            }
            if first == Step::Cutmix || rng.chance(cfg.cutmix) {
                blend_mixed(&mut sample.image, mixed.take());
                self.cutmix_step(cfg, size, len, fetch, rng, &mut sample, vfm_out.as_mut(), vfm)?;
            }
            Ok(())
        };
        if let Err(e) = mix() {
            buffers::recycle(sample.image.data);
            mixed.into_iter().for_each(|(other, _)| buffers::recycle(other.data));
            return Err(e);
        }
        let Sample { mut image, mut boxes, mut weights } = sample;
        let ops = PostOps::sample(cfg, &mut boxes, rng);
        if ops.blur || ops.gray {
            blend_mixed(&mut image, mixed.take());
        }
        if let Some((other, wa)) = mixed {
            let dst = &mut ops.planes(dst);
            mixup_to_planar_fused(&image, &other, wa, ops.hsv.as_ref(), ops.ud, ops.lr, dst);
            buffers::recycle(other.data);
            ops.erase_planar(dst, &mut boxes, weights.as_mut(), size[0], size[1], rng);
        } else {
            ops.finish_image(&mut image, &mut boxes, weights.as_mut(), rng, dst);
        }
        buffers::recycle(image.data);
        if let Some(v) = vfm_out.as_mut() {
            flip_vfm_in_place(v, ops.ud, ops.lr);
        }
        Ok(meta.into_produced(boxes, weights, vfm_out))
    }

    /// Cuts a rectangle of another augmented sample into `sample`.
    #[allow(clippy::too_many_arguments)]
    fn cutmix_step<F: Fn(usize) -> Result<FetchedSample>>(
        &self,
        cfg: &AugmentConfig,
        size: [u32; 2],
        len: usize,
        fetch: &F,
        rng: &mut Rng,
        sample: &mut Sample,
        vfm_out: Option<&mut VfmSamples>,
        vfm: Option<&VfmContext<'_>>,
    ) -> Result<()> {
        let (other, other_vfm) = self.one(cfg, size, rng.below(len), len, fetch, rng, vfm)?;
        let rect = cutmix_rect(sample, &other.sample, &cfg.box_filter(), rng);
        buffers::recycle(other.sample.image.data);
        if let (Some(rect), Some(v), Some(ov)) = (rect, vfm_out, other_vfm.as_ref()) {
            paste_vfm_rect(v, ov, rect);
        }
        Ok(())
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
        let PrimaryPlaneResult { meta, boxes, weights, value: (image, vfm_out) } = self.with_primary_plane(
            cfg,
            out,
            index,
            len,
            fetch,
            rng,
            vfm.is_some(),
            |plane, m, v_tiles, boxes, weights, orig_areas, _rng| {
                let is_id = m.is_identity() && (plane.width, plane.height) == (ow, oh);
                let image = if is_id {
                    plane.render()
                } else {
                    transform_boxes_in_place(
                        boxes,
                        weights.as_mut(),
                        orig_areas,
                        plane.width,
                        plane.height,
                        m,
                        ow,
                        oh,
                        &cfg.box_filter(),
                    );
                    warp_plane(plane, m, ow, oh)
                };
                match warp_vfm_opt(vfm, v_tiles, m, out, false, false) {
                    Ok(v) => Ok((image, v)),
                    Err(e) => {
                        buffers::recycle(image.data);
                        Err(e)
                    }
                }
            },
        )?;
        Ok((meta.into_transformed(Sample { image, boxes, weights }), vfm_out))
    }
}

/// Blends the other image of a mixup, if there is one, into `image`.
fn blend_mixed(image: &mut Image, mixed: Option<(Image, u32)>) {
    if let Some((other, wa)) = mixed {
        let n = image.data.len().min(other.data.len());
        mixup_blend_u8(&mut image.data[..n], &other.data[..n], wa);
        buffers::recycle(other.data);
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_paste_step<F: Fn(usize) -> Result<FetchedSample>>(
    cfg: &AugmentConfig,
    size: [u32; 2],
    len: usize,
    fetch: &F,
    rng: &mut Rng,
    sample: &mut Sample,
    vfm_out: Option<&mut VfmSamples>,
    vfm: Option<&VfmContext<'_>>,
) -> Result<()> {
    let donor = fetch(rng.below(len))?;
    if donor.sample().boxes.is_empty() {
        donor.recycle();
        return Ok(());
    }
    let donor = donor.into_fit_rect(size)?;
    let (donor_idx, donor_sz) = (donor.index(), [donor.image().width, donor.image().height]);
    let mut paste_ops: Option<Vec<PasteOp>> = vfm.is_some().then(Vec::new);
    copy_paste_recording(
        sample,
        donor.sample(),
        &cfg.box_filter(),
        cfg.copy_paste_min_weight,
        rng,
        paste_ops.as_mut(),
    );
    donor.recycle();
    if let (Some(ctx), Some(v), Some(p)) = (vfm, vfm_out, paste_ops.as_deref()) {
        apply_copy_paste_vfm(ctx, v, donor_idx, donor_sz, p)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
