//! SAHI-style tiled high-resolution detection ([`detect_image_tiled`]) for [`crate::FoloOmniModel`]
//! and [`crate::LatentOmniModel`].
//!
//! Large real-world frames (720p, 1080p, 4K) are sliced into deterministic overlapping tiles via
//! [`folo_vision::tile::compute_tiles`], letterboxed to the model's operating resolution without
//! distorting aspect ratio, evaluated in configurable GPU/CPU batches (`tile.tile_batch`),
//! unmapped back into full-image `[0, width] x [0, height]` pixel coordinates, and merged with an
//! optional full-frame global pass using [`folo_vision::tile::TiledBoxes`].

use std::ops::Range;

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::v2::HeadOutputV2;
use folo_vision::nms::{Detection, NmsConfig, NmsKind};
use folo_vision::tile::{TileConfig, TileMergeMetric, TileRect, TiledBoxes, compute_tiles, crop_tile_into};
use serde::{Deserialize, Serialize};

use super::{
    OmniModel, cast_dtype_device,
    helpers::{self, U8_TO_NEG_ONE_LUT as U8_TO_NEG_ONE_ONE},
};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, check_ge1, check_prob_f32, ensure_omni};

/// Configuration for SAHI-style tiled high-resolution detection ([`detect_image_tiled`]).
///
/// Wraps [`folo_vision::tile::TileConfig`] (tile dimensions, overlap ratios, optional full-frame
/// global pass, batch size `tile.tile_batch`, IoS/IoU merge metric/threshold/fusion, and global
/// `max_det`) alongside Omni's letterbox padding byte.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniTileConfig {
    /// Underlying SAHI slicing, full-frame pass, batching, and cross-tile merge configuration.
    #[serde(flatten)]
    pub tile: TileConfig,
    /// Padding grey level used when letterboxing views into `model.config().image_size` (default `114`).
    pub pad_value: u8,
}

impl Default for OmniTileConfig {
    fn default() -> Self {
        Self { tile: TileConfig::default(), pad_value: PAD_VALUE }
    }
}

impl OmniTileConfig {
    /// Create a tiled config with explicit tile dimensions (`tile_width x tile_height`) and
    /// default overlap (`0.2`), full-image pass (`true`), batch size (`8`), and IoS merge.
    pub fn new(tile_width: u32, tile_height: u32) -> Self {
        Self { tile: TileConfig { tile_width, tile_height, ..TileConfig::default() }, pad_value: PAD_VALUE }
    }

    /// Create a tiled config whose tile dimensions match `model_cfg.image_size` (`[W, H]`) 1:1
    /// so every interior tile runs at native resolution with zero downscaling loss.
    pub fn for_model(model_cfg: &OmniModelConfig) -> Self {
        let [w, h] = model_cfg.image_size;
        Self::new(w.min(u32::MAX as usize) as u32, h.min(u32::MAX as usize) as u32)
    }

    /// Wrap an existing [`folo_vision::tile::TileConfig`] with the default letterbox padding value.
    pub fn from_tile_config(tile: TileConfig) -> Self {
        Self { tile, pad_value: PAD_VALUE }
    }

    /// Set tile crop dimensions (`width x height` in original-image pixels).
    pub fn with_tile_size(mut self, width: u32, height: u32) -> Self {
        self.tile.tile_width = width;
        self.tile.tile_height = height;
        self
    }

    /// Set horizontal and vertical overlap ratios in `[0.0, 1.0)`.
    pub fn with_overlap(mut self, overlap_x: f32, overlap_y: f32) -> Self {
        self.tile.overlap_x = overlap_x;
        self.tile.overlap_y = overlap_y;
        self
    }

    /// Set the letterbox padding grey level (default `114`).
    pub fn with_pad_value(mut self, pad_value: u8) -> Self {
        self.pad_value = pad_value;
        self
    }

    /// Maximum number of tile/frame views evaluated per forward batch (`tile.tile_batch`).
    pub const fn batch_tiles(&self) -> usize {
        self.tile.tile_batch
    }

    /// Validate all slicing, batching, and merging parameters.
    pub fn validate(&self) -> Result<()> {
        self.tile.validate()?;
        Ok(())
    }
}

macro_rules! tile_field_setters {
    ($( $(#[$doc:meta])* $fn_name:ident($arg:ident: $ty:ty) -> $field:ident; )*) => {
        impl OmniTileConfig {
            $(
                $(#[$doc])*
                pub fn $fn_name(mut self, $arg: $ty) -> Self {
                    self.tile.$field = $arg;
                    self
                }
            )*
        }
    };
}

tile_field_setters! {
    /// Enable or disable the full-frame global pass alongside tiles (default `true`).
    with_full_image(full_image: bool) -> full_image;
    /// Set maximum number of views evaluated together in one forward batch (`>= 1`).
    with_batch_tiles(batch_tiles: usize) -> tile_batch;
    /// Set the overlap metric (`Ios` or `Iou`) used to merge detections across tiles.
    with_merge_metric(metric: TileMergeMetric) -> merge_metric;
    /// Set the cross-tile merge overlap threshold in `[0.0, 1.0]`.
    with_merge_threshold(threshold: f32) -> merge_threshold;
    /// Set box refinement mode across agreeing cross-tile detections.
    with_merge_fusion(fusion: BoxFusion) -> merge_fusion;
    /// Set whether cross-tile merging suppresses across different classes.
    with_class_agnostic(class_agnostic: bool) -> class_agnostic;
    /// Set the maximum number of merged detections returned per image (`>= 1`).
    with_max_det(max_det: usize) -> max_det;
}

/// Output of SAHI-style tiled high-resolution detection ([`detect_image_tiled`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniTiledOutput {
    /// Final merged detections in original-image pixel coordinates `[0, width] x [0, height]`,
    /// ordered deterministically by descending score with total-order tie-breaking.
    pub detections: Vec<Detection>,
    /// Deterministic tile grid evaluated over the input image (in original-image pixels).
    pub tiles: Vec<TileRect>,
    /// Number of tiles evaluated (`tiles.len()`).
    pub tile_count: usize,
    /// Whether an additional full-frame global pass was executed alongside the tiles.
    ///
    /// Always `false` when the image fits in a single tile (`tile_count == 1`).
    pub full_frame_included: bool,
    /// Original input image dimensions `[width, height]` in pixels.
    pub image_size: [u32; 2],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ViewSpec {
    pub(super) crop: Option<TileRect>,
    pub(super) letterbox: Letterbox,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct VisionExecSpec {
    pub(super) device: Device,
    pub(super) dtype: DType,
}

pub(super) use super::tta::cmp_detection_desc as cmp_det_desc;

pub(super) fn validate_image_for(image: &Image, caller: &str) -> Result<()> {
    helpers::validate_rgb24_image(image, caller).map(|_| ())
}

pub(super) fn validate_nms_and_alpha_for(nms: &NmsConfig, iou_alpha: f32, caller: &str) -> Result<()> {
    for (name, v) in [
        ("iou_alpha", iou_alpha),
        ("nms.conf", nms.conf),
        ("nms.iou", nms.iou),
        ("nms.fusion_iou", nms.fusion_iou),
    ] {
        check_prob_f32(caller, name, v)?;
    }
    check_ge1(caller, "nms.max_det", nms.max_det)?;
    if let Some(map) = &nms.per_class_conf {
        for (&cls, &thr) in map {
            check_prob_f32(caller, &format!("nms.per_class_conf[{cls}]"), thr)?;
        }
    }
    if let NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } = nms.nms_kind {
        ensure_omni!(
            sigma.is_finite() && sigma > 0.0,
            "{caller}: Gaussian NMS sigma must be finite and > 0, got {sigma}"
        );
    }
    Ok(())
}

/// Unmap detections from a model-resolution view (`letterbox.out`) back into full-image
/// `[0, image_size[0]] x [0, image_size[1]]` pixel coordinates, cleanly dropping any non-finite
/// or zero-area boxes.
pub fn unmap_tile_detections(
    dets: &[Detection],
    letterbox: &Letterbox,
    tile: Option<TileRect>,
    image_size: [u32; 2],
) -> Result<Vec<Detection>> {
    let [img_w, img_h] = image_size;
    ensure_omni!(
        img_w > 0 && img_h > 0,
        "unmap_tile_detections: image_size must be positive, got {image_size:?}"
    );
    ensure_omni!(
        letterbox.ratio[0].is_finite()
            && letterbox.ratio[0] > 0.0
            && letterbox.ratio[1].is_finite()
            && letterbox.ratio[1] > 0.0
            && letterbox.pad[0].is_finite()
            && letterbox.pad[1].is_finite()
            && letterbox.out[0] > 0
            && letterbox.out[1] > 0
            && letterbox.resized[0] > 0
            && letterbox.resized[1] > 0,
        "unmap_tile_detections: invalid letterbox geometry {letterbox:?}"
    );
    let (ox, oy) = match tile {
        Some(r) => {
            ensure_omni!(
                r.width > 0
                    && r.height > 0
                    && r.x.checked_add(r.width).is_some_and(|e| e <= img_w)
                    && r.y.checked_add(r.height).is_some_and(|e| e <= img_h),
                "unmap_tile_detections: tile {r:?} is out of bounds for {img_w}x{img_h} image"
            );
            ensure_omni!(
                letterbox.orig == [r.width, r.height],
                "unmap_tile_detections: letterbox.orig {:?} != tile size [{}, {}]",
                letterbox.orig,
                r.width,
                r.height
            );
            (r.x as f32, r.y as f32)
        }
        None => {
            ensure_omni!(
                letterbox.orig == [img_w, img_h],
                "unmap_tile_detections: letterbox.orig {:?} != image_size [{img_w}, {img_h}]",
                letterbox.orig
            );
            (0.0, 0.0)
        }
    };
    Ok(dets.iter().filter_map(|&d| unmap_one_detection(d, letterbox, ox, oy, img_w, img_h)).collect())
}

#[inline]
fn unmap_one_detection(
    det: Detection,
    lb: &Letterbox,
    offset_x: f32,
    offset_y: f32,
    img_w: u32,
    img_h: u32,
) -> Option<Detection> {
    let b = det.bbox;
    if ![det.score, b.x1, b.y1, b.x2, b.y2].iter().all(|v| v.is_finite()) {
        return None;
    }
    let [lx1, ly1, lx2, ly2] = lb.unmap_xyxy([b.x1, b.y1, b.x2, b.y2]);
    let (fw, fh) = (img_w as f32, img_h as f32);
    let [x1, y1, x2, y2] = [
        (lx1 + offset_x).clamp(0.0, fw),
        (ly1 + offset_y).clamp(0.0, fh),
        (lx2 + offset_x).clamp(0.0, fw),
        (ly2 + offset_y).clamp(0.0, fh),
    ];
    ([x1, y1, x2, y2].iter().all(|v| v.is_finite()) && x2 > x1 && y2 > y1)
        .then_some(Detection { bbox: Xyxy::new(x1, y1, x2, y2), ..det })
}

/// Pack interleaved RGB24 bytes of a full `[W, H]` image directly into planar `[-1.0, 1.0]` `[3, H, W]`.
#[inline]
fn pack_rgb24_neg_one(rgb: &[u8], dst: &mut [f32], plane: usize) {
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for (idx, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = U8_TO_NEG_ONE_ONE[px[0] as usize];
        g[idx] = U8_TO_NEG_ONE_ONE[px[1] as usize];
        b[idx] = U8_TO_NEG_ONE_ONE[px[2] as usize];
    }
}

/// Pack a bounds-checked `TileRect` directly from `image` into planar `[-1.0, 1.0]` `[3, th, tw]`
/// without an intermediate tile copy (used when the tile matches `model.config().image_size` 1:1).
fn pack_tile_direct_neg_one(image: &Image, rect: TileRect, dst: &mut [f32]) {
    let (tw, th) = (rect.width as usize, rect.height as usize);
    let plane = tw * th;
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let (src_stride, x_off, row_bytes) = (image.stride(), rect.x as usize * 3, tw * 3);
    for row in 0..th {
        let src_start = (rect.y as usize + row) * src_stride + x_off;
        let src_row = &image.data[src_start..src_start + row_bytes];
        let dst_off = row * tw;
        for (col, px) in src_row.as_chunks::<3>().0.iter().enumerate() {
            r[dst_off + col] = U8_TO_NEG_ONE_ONE[px[0] as usize];
            g[dst_off + col] = U8_TO_NEG_ONE_ONE[px[1] as usize];
            b[dst_off + col] = U8_TO_NEG_ONE_ONE[px[2] as usize];
        }
    }
}

/// Letterbox `src` into planar `[-1.0, 1.0]` `[3, out_h, out_w]`, matching `lb.apply` +
/// `U8_TO_NEG_ONE_ONE` bit-for-bit without allocating an intermediate RGB image.
fn pack_letterboxed_neg_one(src: &Image, lb: &Letterbox, pad_value: u8, dst: &mut [f32]) {
    lb.apply_planar_f32(src, pad_value, 2.0 / 255.0, dst);
    for v in dst.iter_mut() {
        *v = (*v - 1.0).clamp(-1.0, 1.0);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_view_chunk(
    image: &Image,
    chunk: &[ViewSpec],
    target_w: u32,
    target_h: u32,
    pad_value: u8,
    crop_scratch: &mut Image,
    caller: &str,
) -> Result<Tensor> {
    let (k, tw, th) = (chunk.len(), target_w as usize, target_h as usize);
    helpers::checked_shape_bytes(&[k, 3, th, tw], DType::F32, caller)?;
    let (plane, view_elems) = (tw * th, 3 * tw * th);
    let total_elems = k * view_elems;
    // From the cache that the tensor's buffer goes to when it is dropped.
    let mut planar = folo_core::cpu::take_buffer(total_elems);

    for (i, view) in chunk.iter().enumerate() {
        let dst = &mut planar[i * view_elems..(i + 1) * view_elems];
        let direct_fit = view.letterbox.resized == [target_w, target_h] && view.letterbox.pad == [0.0, 0.0];
        match view.crop {
            Some(rect) if direct_fit && rect.width == target_w && rect.height == target_h => {
                pack_tile_direct_neg_one(image, rect, dst);
            }
            Some(rect) => {
                crop_tile_into(image, rect, crop_scratch)?;
                pack_letterboxed_neg_one(crop_scratch, &view.letterbox, pad_value, dst);
            }
            None if direct_fit && image.width == target_w && image.height == target_h => {
                pack_rgb24_neg_one(&image.data, dst, plane);
            }
            None => pack_letterboxed_neg_one(image, &view.letterbox, pad_value, dst),
        }
    }
    Ok(Tensor::from_vec(planar, [k, 3, th, tw])?)
}

#[inline]
fn has_letterbox_padding(lb: &Letterbox) -> bool {
    lb.pad[0] > 0.0 || lb.pad[1] > 0.0 || lb.resized != lb.out
}

/// Whether `b` is a valid box that reaches into the image of a letterboxed view, not only onto the padding around it.
fn is_on_image(b: &Xyxy, lb: &Letterbox) -> bool {
    let [x1, y1] = lb.pad;
    let (x2, y2) = (x1 + lb.resized[0] as f32, y1 + lb.resized[1] as f32);
    let valid = b.to_array().iter().all(|v| v.is_finite()) && b.x2 > b.x1 && b.y2 > b.y1;
    valid && b.x2 > x1 && b.x1 < x2 && b.y2 > y1 && b.y1 < y2
}

/// `head` without a score for the boxes that lie only on the padding of their view. This way they take no place of
/// `max_det`, suppress no other box, and have no part in its score or position.
fn without_padding(mut head: HeadOutputV2, chunk: &[ViewSpec], nms: &NmsConfig) -> Result<HeadOutputV2> {
    let padded = |v: &ViewSpec| has_letterbox_padding(&v.letterbox);
    let (Some(first), Some(last)) = (chunk.iter().position(padded), chunk.iter().rposition(padded)) else {
        return Ok(head);
    };
    let (anchors, n) = (head.num_anchors(), last + 1 - first);
    // Only the boxes are needed, so one class is enough.
    let part = HeadOutputV2 {
        box_raw: head.box_raw.narrow(0, first, n)?,
        cls_raw: head.cls_raw.narrow(0, first, n)?.narrow(1, 0, 1)?,
        iou_raw: None,
        aux_box_raw: Vec::new(),
        o2o: None,
        anchors: head.anchors.clone(),
        num_classes: 1,
        ..head
    };
    let mut mask = vec![0.0f32; chunk.len() * anchors];
    for (i, (boxes, _)) in (first..).zip(part.decode_images(0.0)?) {
        if padded(&chunk[i]) {
            for (m, b) in mask[i * anchors..].iter_mut().zip(&boxes) {
                *m = f32::from(!is_on_image(b, &chunk[i].letterbox));
            }
        }
    }
    // On the CPU, NaN is never a candidate. A shader may not tell it apart, so the GPU gets a logit with a score of
    // zero, which half precision can store. Only an inclusive cutoff of zero lets that pass: then the CPU selects.
    if nms.conf_inclusive && nms.min_conf() <= 0.0 {
        for t in [&mut head.box_raw, &mut head.cls_raw].into_iter().chain(&mut head.iou_raw) {
            *t = t.to_device(Device::Cpu)?.to_dtype(DType::F32)?;
        }
    }
    let device = head.cls_raw.device();
    let no_score = if device.is_cpu() { f32::NAN } else { -1e4 };
    let mask = Tensor::from_vec(mask, [chunk.len(), 1, anchors])?.to_device(device)?;
    head.cls_raw = head.cls_raw.masked_fill(&mask, no_score)?;
    head.iou_raw = head.iou_raw.map(|t| t.masked_fill(&mask, no_score)).transpose()?;
    Ok(head)
}

fn is_gpu_oom_or_limit(err: &OmniError) -> bool {
    if let OmniError::Vision(v) = err
        && v.is_gpu_out_of_memory()
    {
        return true;
    }
    let core = match err {
        OmniError::Core(e) | OmniError::Nn(folo_nn::Error::Core(e)) => Some(e),
        _ => None,
    };
    if matches!(
        core,
        Some(folo_core::Error::Backend { backend: "wgpu", msg })
            if msg.contains("bytes exceeds the device limit")
    ) {
        return true;
    }
    matches!(err, OmniError::Core(_) | OmniError::Nn(_) | OmniError::World(_)) && {
        let m = err.to_string().to_ascii_lowercase();
        m.contains("out of memory") || m.contains("outofmemory")
    }
}

pub(super) fn release_gpu_pool(device: Device) {
    #[cfg(not(target_arch = "wasm32"))]
    if !device.is_cpu()
        && let Some(ctx) = folo_gpu::context_for(device)
    {
        let _ = ctx.release_memory();
    }
    #[cfg(target_arch = "wasm32")]
    let _ = device;
}

/// Execute view index `range`, recursively splitting in half on GPU OOM / buffer-limit failures.
pub(super) fn run_range_with_oom_fallback<T>(
    range: Range<usize>,
    on_oom: &mut impl FnMut(),
    run_chunk: &mut impl FnMut(Range<usize>) -> Result<Vec<T>>,
) -> Result<Vec<T>> {
    match run_chunk(range.clone()) {
        Ok(out) => Ok(out),
        Err(e) if range.len() > 1 && is_gpu_oom_or_limit(&e) => {
            on_oom();
            let mid = range.start + range.len() / 2;
            let mut left = run_range_with_oom_fallback(range.start..mid, on_oom, run_chunk)?;
            left.extend(run_range_with_oom_fallback(mid..range.end, on_oom, run_chunk)?);
            Ok(left)
        }
        Err(e) => Err(e),
    }
}

fn run_vision_batch<M: OmniModel + ?Sized>(
    model: &M,
    neg1_cpu: &Tensor,
    chunk: &[ViewSpec],
    exec: VisionExecSpec,
    nms: &NmsConfig,
    iou_alpha: f32,
    caller: &str,
) -> Result<Vec<Vec<Detection>>> {
    let omni = model.omni_model();
    let batch = neg1_cpu.dims4()?.0;
    let neg1_dev = cast_dtype_device(neg1_cpu.clone(), exec.dtype, exec.device)?;
    let model_in = if model.codec().is_pixel_identity() || omni.config().pixel_perception {
        neg1_dev
    } else {
        helpers::encode_neg_one_batch_via_codec(model, &neg1_dev, batch, exec.device, exec.dtype, caller)?
    };
    let (head, _, _) = omni.forward_vision_inner(&model_in, None, true)?;
    Ok(without_padding(head, chunk, nms)?.detections(nms, iou_alpha)?)
}

pub(super) fn target_dims_u32(image_size: [usize; 2], caller: &str) -> Result<(u32, u32)> {
    let [w, h] = image_size;
    let tw = u32::try_from(w)
        .map_err(|_| OmniError::Invalid(format!("{caller}: model width {w} exceeds u32::MAX")))?;
    let th = u32::try_from(h)
        .map_err(|_| OmniError::Invalid(format!("{caller}: model height {h} exceeds u32::MAX")))?;
    Ok((tw, th))
}

#[inline]
pub(super) fn view_letterbox(
    w: u32,
    h: u32,
    target_w: u32,
    target_h: u32,
    opts: &LetterboxOptions,
) -> Letterbox {
    if w == target_w && h == target_h {
        Letterbox::identity(target_w, target_h)
    } else {
        Letterbox::compute(w, h, target_w, target_h, opts)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_views_batched<M: OmniModel + ?Sized>(
    model: &M,
    image: &Image,
    views: &[ViewSpec],
    exec: VisionExecSpec,
    target_wh: [u32; 2],
    pad_value: u8,
    batch_size: usize,
    nms: &NmsConfig,
    iou_alpha: f32,
    crop_scratch: &mut Image,
    caller: &str,
) -> Result<Vec<(Option<TileRect>, Vec<Detection>)>> {
    let mut out = Vec::with_capacity(views.len());
    let mut on_oom = || release_gpu_pool(exec.device);
    let mut start = 0usize;
    while start < views.len() {
        let end = (start + batch_size).min(views.len());
        let chunk = run_range_with_oom_fallback(start..end, &mut on_oom, &mut |sub| {
            let sub_views = &views[sub];
            let batch_t = pack_view_chunk(
                image,
                sub_views,
                target_wh[0],
                target_wh[1],
                pad_value,
                crop_scratch,
                caller,
            )?;
            let batch_dets = run_vision_batch(model, &batch_t, sub_views, exec, nms, iou_alpha, caller)?;
            ensure_omni!(
                batch_dets.len() == sub_views.len(),
                "{caller}: head returned {} detection lists for {} views",
                batch_dets.len(),
                sub_views.len()
            );
            let mut pairs = Vec::with_capacity(sub_views.len());
            for (dets_raw, view) in batch_dets.into_iter().zip(sub_views) {
                let image_size = [image.width, image.height];
                let mapped = unmap_tile_detections(&dets_raw, &view.letterbox, view.crop, image_size)?;
                pairs.push((view.crop, mapped));
            }
            Ok(pairs)
        })?;
        out.extend(chunk);
        start = end;
    }
    Ok(out)
}

/// Detect objects on an arbitrary-resolution RGB [`Image`] using SAHI-style tiled high-resolution
/// inference over either [`crate::FoloOmniModel`] or [`crate::LatentOmniModel`].
///
/// - Images fitting within a single tile (`width <= tile_width && height <= tile_height`) take a
///   single-pass fast path with `full_frame_included = false` and zero redundant tiling.
/// - Larger images are sliced deterministically with [`folo_vision::tile::compute_tiles`],
///   letterboxed to `model.config().image_size` preserving aspect ratio, evaluated in batches up
///   to `tile_cfg.batch_tiles()`, unmapped into `[0, image.width] x [0, image.height]`, and merged
///   with an optional full-frame global pass via [`folo_vision::tile::TiledBoxes`], which looks at boxes cut off
///   at an edge between tiles last.
/// - On `wasm32-unknown-unknown`, CPU-resident models are supported; GPU (WebGPU) models return
///   [`OmniError::Invalid`] because synchronous GPU readback is unsupported on WebGPU.
pub fn detect_image_tiled<M: OmniModel + ?Sized>(
    model: &M,
    image: &Image,
    nms: &NmsConfig,
    iou_alpha: f32,
    tile_cfg: &OmniTileConfig,
) -> Result<OmniTiledOutput> {
    const CALLER: &str = "detect_image_tiled";
    tile_cfg.validate()?;
    validate_nms_and_alpha_for(nms, iou_alpha, CALLER)?;
    validate_image_for(image, CALLER)?;
    helpers::validate_omni_model_codec(model, CALLER)?;

    let omni = model.omni_model();
    let exec = VisionExecSpec { device: omni.device(), dtype: omni.weight_dtype() };
    helpers::check_wasm_gpu_readback(exec.device, CALLER)?;
    let (target_w, target_h) = target_dims_u32(omni.config().image_size, CALLER)?;
    let tiles = compute_tiles(image.width, image.height, &tile_cfg.tile)?;
    let tile_count = tiles.len();
    let lb_opts =
        LetterboxOptions { scale_up: true, stride: None, center: true, pad_value: tile_cfg.pad_value };
    let full_lb = view_letterbox(image.width, image.height, target_w, target_h, &lb_opts);
    let _ng = no_grad();
    let (detections, full_frame_included) = if tile_count == 1
        && image.width == target_w
        && image.height == target_h
        && model.codec().is_pixel_identity()
    {
        let dets_raw = omni.detect_image(image, nms, iou_alpha)?;
        let mut detections = unmap_tile_detections(&dets_raw, &full_lb, None, [image.width, image.height])?;
        detections.sort_unstable_by(cmp_det_desc);
        detections.truncate(tile_cfg.tile.max_det);
        (detections, false)
    } else {
        with_autocast(false, || -> Result<(Vec<Detection>, bool)> {
            let mut crop_scratch = Image { width: 0, height: 0, data: Vec::new() };
            let full_frame_included = tile_count > 1 && tile_cfg.tile.full_image;
            let views: Vec<ViewSpec> = if tile_count == 1 {
                vec![ViewSpec { crop: None, letterbox: full_lb }]
            } else {
                let mut v = Vec::with_capacity(tile_count + usize::from(full_frame_included));
                for &rect in &tiles {
                    let lb = view_letterbox(rect.width, rect.height, target_w, target_h, &lb_opts);
                    v.push(ViewSpec { crop: Some(rect), letterbox: lb });
                }
                if full_frame_included {
                    v.push(ViewSpec { crop: None, letterbox: full_lb });
                }
                v
            };
            let per_view = run_views_batched(
                model,
                image,
                &views,
                exec,
                [target_w, target_h],
                tile_cfg.pad_value,
                tile_cfg.batch_tiles(),
                nms,
                iou_alpha,
                &mut crop_scratch,
                CALLER,
            )?;
            let detections = if tile_count == 1 {
                let mut dets = per_view.into_iter().next().map_or_else(Vec::new, |(_, d)| d);
                dets.sort_unstable_by(cmp_det_desc);
                dets.truncate(tile_cfg.tile.max_det);
                dets
            } else {
                let mut boxes = TiledBoxes::new(image.width, image.height);
                per_view.into_iter().for_each(|(tile, dets)| boxes.add(tile, dets));
                boxes.merge(&tile_cfg.tile)?
            };
            Ok((detections, full_frame_included))
        })?
    };
    Ok(OmniTiledOutput {
        detections,
        tiles,
        tile_count,
        full_frame_included,
        image_size: [image.width, image.height],
    })
}

#[cfg(test)]
mod tests {
    use folo_core::DType;
    use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
    use folo_vision::boxes::{Xyxy, box_iou};
    use folo_vision::fusion::{BoxFusion, ScoreRule};
    use folo_vision::nms::{Detection, NmsConfig, postprocess};
    use folo_vision::tile::{TileRect, TiledBoxes, compute_tiles, crop_tile, merge_tiled_detections};

    use folo_nn::Module;

    use super::{
        OmniTileConfig, ViewSpec, VisionExecSpec, detect_image_tiled, has_letterbox_padding, is_on_image,
        pack_letterboxed_neg_one, pack_rgb24_neg_one, pack_tile_direct_neg_one, pack_view_chunk,
        run_range_with_oom_fallback, run_views_batched, unmap_tile_detections, view_letterbox,
    };
    use crate::FoloOmniModel;
    use crate::error::OmniError;

    /// Class 1 is the best only on the finest level, and class 0 has the highest scores.
    fn o2o_model() -> FoloOmniModel {
        let cfg = crate::test_util::tiny_disc_cfg(2).with_o2o_head(true);
        let model = FoloOmniModel::new(cfg, &mut folo_core::rng::Rng::seed(91)).unwrap();
        let _ng = folo_core::no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("detect_head.o2o.") && name.ends_with(".out.bias") {
                let bias = if name.contains(".p3.") { [-2.0f32, 0.8] } else { [2.5, 0.2] };
                p.copy_from(&folo_core::Tensor::from_slice(&bias, [2]).unwrap()).unwrap();
            }
        }
        model.eval();
        model
    }

    fn o2m_model() -> FoloOmniModel {
        let cfg = crate::test_util::tiny_disc_cfg(2);
        let model = FoloOmniModel::new(cfg, &mut folo_core::rng::Rng::seed(91)).unwrap();
        model.eval();
        model
    }

    /// `max_det` counts only boxes of the wanted classes, with and without padding around a view.
    #[test]
    fn o2o_class_filter_applies_before_max_det() {
        let model = o2o_model();
        let all = NmsConfig { conf: 0.05, max_det: 10_000, ..NmsConfig::default() };
        let tiles = OmniTileConfig::new(64, 64).with_full_image(false).with_max_det(10_000);
        // Tiles that fill the model input, and one narrow image with padding at its sides.
        for (w, h, count) in [(128, 64, 3), (40, 64, 1)] {
            let mut img = Image::new(w, h, [40, 50, 60]);
            img.fill_rect(8, 12, 30, 44, [200, 90, 30]);
            let views = |nms: &NmsConfig| {
                let out = detect_image_tiled(&model, &img, nms, 0.5, &tiles).unwrap();
                assert_eq!(out.tile_count, count, "{w}x{h}");
                out.detections
            };
            let top = views(&NmsConfig { max_det: 2, ..all.clone() });
            assert!(!top.is_empty() && top.iter().all(|d| d.class == 0), "{w}x{h}: {top:?}");
            let one = views(&NmsConfig { max_det: 2, classes: Some(vec![1]), ..all.clone() });
            assert!(!one.is_empty() && one.iter().all(|d| d.class == 1), "{w}x{h}: {one:?}");
            if count == 1 {
                let mut want = views(&all);
                want.retain(|d| d.class == 1);
                want.truncate(2);
                assert_eq!(one, want, "{w}x{h}");
            }
        }
    }

    /// Tiles without padding share a batch with the letterboxed full image. The limit per view stays the same.
    #[test]
    fn detections_do_not_depend_on_the_tile_batch() {
        let mut img = Image::new(128, 64, [40, 50, 60]);
        img.fill_rect(8, 12, 30, 44, [200, 90, 30]);
        for (name, model) in [("o2o", o2o_model()), ("o2m", o2m_model())] {
            for (score, limit) in [
                (ScoreRule::None, None),
                (ScoreRule::Consensus, None),
                (ScoreRule::Consensus, Some([(0, 1.0)].into())),
            ] {
                let case = format!("{name} {score:?} {limit:?}");
                // A one-to-one head applies the limit per class to its best boxes, here all of class 0.
                let empty = name == "o2o" && limit.is_some();
                let nms = NmsConfig {
                    conf: 0.001,
                    max_det: 2,
                    classes: Some(vec![0, 1]),
                    per_class_conf: limit,
                    score,
                    ..NmsConfig::default()
                };
                let detect = |batch| {
                    let cfg = OmniTileConfig::new(64, 64).with_max_det(10_000).with_batch_tiles(batch);
                    let out = detect_image_tiled(&model, &img, &nms, 0.5, &cfg).unwrap();
                    assert_eq!((out.tile_count, out.full_frame_included), (3, true));
                    out.detections
                };
                let one = detect(1);
                assert_eq!(one.is_empty(), empty, "{case}");
                for batch in [2, 3, 8] {
                    assert_eq!(detect(batch), one, "{case}, batches of {batch}");
                }
            }
        }
    }

    /// A view of 64x64 pixels that shows a part of an image, with padding if its shape is another.
    fn view([x, y, width, height]: [u32; 4]) -> ViewSpec {
        let opts = LetterboxOptions { scale_up: true, stride: None, center: true, pad_value: PAD_VALUE };
        let letterbox = view_letterbox(width, height, 64, 64, &opts);
        ViewSpec { crop: Some(TileRect { x, y, width, height }), letterbox }
    }

    fn detect_views(
        model: &FoloOmniModel,
        img: &Image,
        views: &[ViewSpec],
        nms: &NmsConfig,
        batch: usize,
    ) -> Vec<Vec<Detection>> {
        let exec = VisionExecSpec { device: model.device(), dtype: model.weight_dtype() };
        let (size, crop) = ([64, 64], &mut Image::new(1, 1, [0; 3]));
        let out = run_views_batched(model, img, views, exec, size, PAD_VALUE, batch, nms, 0.5, crop, "test");
        out.unwrap().into_iter().map(|(_, dets)| dets).collect()
    }

    /// An image, and views of it with and without padding.
    fn mixed_views() -> (Image, [ViewSpec; 5]) {
        let mut img = Image::new(160, 96, [40, 50, 60]);
        img.fill_rect(8, 12, 60, 44, [200, 90, 30]);
        let parts = [[0, 0, 64, 64], [4, 0, 24, 64], [50, 20, 64, 64], [0, 10, 90, 30], [96, 32, 64, 64]];
        (img, parts.map(view))
    }

    /// Boxes on the padding of a view take no place of `max_det` and change no other box, whatever is in the batch.
    #[test]
    fn boxes_on_padding_have_no_effect() {
        let (model, (img, views)) = (o2m_model(), mixed_views());
        for (score, fusion) in [
            (ScoreRule::None, BoxFusion::None),
            (ScoreRule::Consensus, BoxFusion::Vote),
            (ScoreRule::DflConsensus, BoxFusion::Dfl),
        ] {
            let nms = NmsConfig { conf: 0.001, iou: 0.5, max_det: 4, score, fusion, ..NmsConfig::default() };
            let one = detect_views(&model, &img, &views, &nms, 1);
            assert!(one.iter().all(|dets| dets.len() == nms.max_det), "{score:?}: {one:?}");
            for batch in [2, 3, 4, 8] {
                let dets = detect_views(&model, &img, &views, &nms, batch);
                assert_eq!(dets, one, "{score:?}, batches of {batch}");
            }
            if score == ScoreRule::DflConsensus {
                continue;
            }
            for (view, got) in views.iter().zip(one) {
                let crop = &mut Image::new(1, 1, [0; 3]);
                let x = pack_view_chunk(&img, &[*view], 64, 64, PAD_VALUE, crop, "test").unwrap();
                let (head, _, _) = model.forward_vision_inner(&x, None, true).unwrap();
                let (boxes, scores) = head.decode_images(0.5).unwrap().remove(0);
                // The boxes found when only those that `keep` accepts exist.
                let found = |keep: &dyn Fn(&Xyxy) -> bool| {
                    let rows = boxes.iter().zip(scores.as_chunks::<2>().0).filter(|(b, _)| keep(b));
                    let (boxes, scores): (Vec<_>, Vec<_>) = rows.map(|(b, s)| (*b, s.to_vec())).unzip();
                    let dets = postprocess(&boxes, &scores.concat(), 2, &nms, head.mode);
                    unmap_tile_detections(&dets, &view.letterbox, view.crop, [160, 96]).unwrap()
                };
                assert_eq!(got, found(&|b| is_on_image(b, &view.letterbox)), "{score:?} {:?}", view.crop);
                let padded = has_letterbox_padding(&view.letterbox);
                assert_eq!(got != found(&|_| true), padded, "{score:?} {:?}", view.crop);
            }
        }
    }

    /// On a GPU these boxes get a very low logit instead of NaN. The boxes found are those of the CPU.
    #[test]
    fn boxes_on_padding_have_no_effect_on_a_gpu() {
        let Some((gpu, ctx)) = crate::test_util::gpu_ctx() else { return };
        let (mut model, (img, views)) = (o2m_model(), mixed_views());
        let nms = NmsConfig { conf: 0.001, iou: 0.5, max_det: 4, ..NmsConfig::default() };
        let cpu = detect_views(&model, &img, &views, &nms, 1);
        let same = |a: &Detection, b: &Detection| a.class == b.class && box_iou(&a.bbox, &b.bbox) > 0.95;
        model.to_device(gpu).unwrap();
        let half = ctx.caps().shader_f16.then_some(DType::F16);
        for dtype in [DType::F32].into_iter().chain(half) {
            model.to_dtype(dtype).unwrap();
            for batch in [1, 5] {
                let gpu = detect_views(&model, &img, &views, &nms, batch);
                assert_eq!(gpu.len(), cpu.len(), "{dtype:?}: views");
                for (a, b) in cpu.iter().zip(&gpu) {
                    // In any order: rounding can swap boxes with nearly equal scores.
                    let found = a.iter().all(|a| b.iter().any(|b| same(a, b)));
                    assert!(a.len() == b.len() && found, "{dtype:?}: {a:?} {b:?}");
                }
            }
        }
    }

    /// A score of zero passes an inclusive cutoff of zero. Boxes on the padding must not win such a tie either.
    #[test]
    fn padding_never_wins_a_tie_at_zero() {
        let (img, views) =
            (Image::new(64, 64, [90; 3]), [[0, 0, 24, 64], [0, 0, 64, 64], [0, 0, 64, 20]].map(view));
        for model in [o2m_model(), o2o_model()] {
            for (name, p) in model.named_parameters() {
                let scores = name.contains("detect_head.cls.") || name.contains("detect_head.o2o.");
                if scores && name.ends_with(".out.bias") {
                    folo_nn::init::constant_(&p, -200.0).unwrap();
                }
            }
            for (conf, per_class) in [(0.0, None), (0.5, Some([(0, 0.0)].into()))] {
                let mut nms = NmsConfig { conf, conf_inclusive: true, max_det: 1, ..Default::default() };
                nms.per_class_conf = per_class;
                for batch in [1, 3] {
                    let out = detect_views(&model, &img, &views, &nms, batch);
                    assert!(
                        out.iter().all(|dets| dets.len() == 1 && dets[0].score == 0.0),
                        "{nms:?}: {out:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn boxes_cut_between_tiles_come_last() {
        let model = o2o_model();
        let nms = NmsConfig { conf: 0.05, ..NmsConfig::default() };
        let mut img = Image::new(128, 64, [40, 50, 60]);
        img.fill_rect(30, 12, 90, 44, [200, 90, 30]);
        let detect = |img: &Image, cfg: &OmniTileConfig| {
            let out = detect_image_tiled(&model, img, &nms, 0.5, cfg).unwrap();
            (out.detections, out.full_frame_included)
        };
        // The same views one by one, each with one tile for everything.
        let (whole, cfg) = (OmniTileConfig::new(128, 64), OmniTileConfig::new(64, 64).with_batch_tiles(1));
        let (mut all, mut boxes) = (detect(&img, &whole).0, TiledBoxes::new(128, 64));
        boxes.add(None, all.iter().copied());
        for tile in compute_tiles(128, 64, &cfg.tile).unwrap() {
            let (x, y) = (tile.x as f32, tile.y as f32);
            let dets = detect(&crop_tile(&img, tile).unwrap(), &whole).0;
            let moved: Vec<_> =
                dets.into_iter().map(|d| Detection { bbox: d.bbox.translate(x, y), ..d }).collect();
            all.extend(moved.iter().copied());
            boxes.add(Some(tile), moved);
        }
        let want = boxes.merge(&cfg.tile).unwrap();
        assert_ne!(want, merge_tiled_detections(all, 128, 64, &cfg.tile).unwrap(), "no cut box matters");
        assert_eq!(detect(&img, &cfg), (want, true));
    }

    #[test]
    fn tiled_config_packing_unmap_oom_and_padding_filter() {
        // 1. Config serde default & round-trip.
        let def: OmniTileConfig = serde_json::from_str("{}").unwrap();
        assert!(def == OmniTileConfig::default() && def.pad_value == PAD_VALUE);
        let custom = OmniTileConfig::new(128, 96)
            .with_overlap(0.25, 0.15)
            .with_full_image(false)
            .with_batch_tiles(4)
            .with_max_det(42)
            .with_pad_value(64);
        assert_eq!(
            serde_json::from_str::<OmniTileConfig>(&serde_json::to_string(&custom).unwrap()).unwrap(),
            custom
        );

        // 2. Planar letterbox & direct tile packing bit-exact parity.
        let mut img = Image::new(73, 41, [0, 0, 0]);
        for y in 0..41u32 {
            for x in 0..73u32 {
                img.set_pixel(
                    x,
                    y,
                    [
                        if (x + y) % 11 == 0 { 255 } else { ((x * 13 + y * 5) & 0xFF) as u8 },
                        if (x * y) % 17 == 0 { 0 } else { ((y * 19 + 7) & 0xFF) as u8 },
                        ((x * 3 + y * 23) & 0xFF) as u8,
                    ],
                );
            }
        }
        let lb = Letterbox::compute(73, 41, 64, 32, &LetterboxOptions::default());
        let (mut ref_b, mut fast_b) = (vec![0.0f32; 3 * 64 * 32], vec![0.0f32; 3 * 64 * 32]);
        pack_rgb24_neg_one(&lb.apply(&img, PAD_VALUE).data, &mut ref_b, 64 * 32);
        pack_letterboxed_neg_one(&img, &lb, PAD_VALUE, &mut fast_b);
        assert!(fast_b.iter().zip(&ref_b).all(|(a, b)| a.to_bits() == b.to_bits()));
        let rect = TileRect { x: 11, y: 7, width: 32, height: 16 };
        let (mut crop_r, mut direct) = (vec![0.0f32; 3 * 32 * 16], vec![0.0f32; 3 * 32 * 16]);
        pack_rgb24_neg_one(&folo_vision::tile::crop_tile(&img, rect).unwrap().data, &mut crop_r, 32 * 16);
        pack_tile_direct_neg_one(&img, rect, &mut direct);
        assert_eq!(direct, crop_r);

        // 3. Unmap rejects non-finite and degenerate boxes cleanly.
        let lb2 = Letterbox::compute(160, 90, 64, 64, &LetterboxOptions::default());
        let [mx1, my1, mx2, my2] = lb2.map_xyxy([20.0, 10.0, 100.0, 70.0]);
        let mk = |x1, y1, x2, y2, score, class| Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class };
        let dets = [
            mk(mx1, my1, mx2, my2, 0.9, 1),
            mk(f32::NAN, 10.0, 30.0, 40.0, 0.95, 0),
            mk(10.0, f32::INFINITY, 30.0, 40.0, 0.85, 0),
            mk(10.0, 10.0, 30.0, 40.0, f32::NAN, 0),
            mk(30.0, 30.0, 10.0, 40.0, 0.8, 0),
        ];
        let mapped = unmap_tile_detections(
            &dets,
            &lb2,
            Some(TileRect { x: 40, y: 20, width: 160, height: 90 }),
            [320, 180],
        )
        .unwrap();
        assert_eq!(mapped.len(), 1);
        assert!(
            mapped[0]
                .bbox
                .to_array()
                .into_iter()
                .zip([60.0f32, 30.0, 140.0, 90.0])
                .all(|(a, b)| (a - b).abs() < 1e-4)
        );

        // 4. OOM batch splitting halves on GPU OOM and propagates other errors.
        let oom = |msg: &str| OmniError::Core(folo_core::Error::Backend { backend: "wgpu", msg: msg.into() });
        let (mut sizes, mut releases, mut calls) = (Vec::new(), 0usize, 0usize);
        let out = run_range_with_oom_fallback(0..6, &mut || releases += 1, &mut |r| {
            sizes.push(r.len());
            if r.len() > 2 {
                Err(oom("buffer of 400000000 bytes exceeds the device limit (268435456)"))
            } else {
                Ok(r.collect::<Vec<_>>())
            }
        })
        .unwrap();
        assert!(out == vec![0, 1, 2, 3, 4, 5] && sizes.contains(&6) && releases >= 2);
        assert!(
            run_range_with_oom_fallback::<usize>(0..4, &mut || {}, &mut |_| {
                calls += 1;
                Err(OmniError::Invalid("bad".into()))
            })
            .is_err()
        );
        assert_eq!(calls, 1);
        assert!(
            run_range_with_oom_fallback::<usize>(0..1, &mut || {}, &mut |_| Err(oom("Out of Memory")))
                .is_err()
        );
    }
}
