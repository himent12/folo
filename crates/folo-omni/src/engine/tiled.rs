//! SAHI-style tiled high-resolution detection ([`detect_image_tiled`]) for [`crate::FoloOmniModel`]
//! and [`crate::LatentOmniModel`].
//!
//! Large real-world frames (720p, 1080p, 4K) are sliced into deterministic overlapping tiles via
//! [`folo_vision::tile::compute_tiles`], letterboxed to the model's operating resolution without
//! distorting aspect ratio, evaluated in configurable GPU/CPU batches (`tile.tile_batch`),
//! unmapped back into full-image `[0, width] x [0, height]` pixel coordinates, and merged with an
//! optional full-frame global pass using [`folo_vision::tile::merge_tiled_detections`].

use std::cmp::Ordering;
use std::ops::Range;

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Detection, NmsConfig, NmsKind, postprocess};
use folo_vision::tile::{
    TileConfig, TileMergeMetric, TileRect, compute_tiles, crop_tile_into, merge_tiled_detections,
};
use serde::{Deserialize, Serialize};

use super::{OmniModel, cast_dtype_device, helpers};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};

/// Exact `u8 -> [-1.0, 1.0]` lookup table matching `folo_world::image_to_neg_one_tensor`.
const U8_TO_NEG_ONE_ONE: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    table[255] = 1.0;
    table
};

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

    /// Enable or disable the full-frame global pass alongside tiles (default `true`).
    pub fn with_full_image(mut self, full_image: bool) -> Self {
        self.tile.full_image = full_image;
        self
    }

    /// Set maximum number of views evaluated together in one forward batch (`>= 1`).
    pub fn with_batch_tiles(mut self, batch_tiles: usize) -> Self {
        self.tile.tile_batch = batch_tiles;
        self
    }

    /// Set the overlap metric (`Ios` or `Iou`) used to merge detections across tiles.
    pub fn with_merge_metric(mut self, metric: TileMergeMetric) -> Self {
        self.tile.merge_metric = metric;
        self
    }

    /// Set the cross-tile merge overlap threshold in `[0.0, 1.0]`.
    pub fn with_merge_threshold(mut self, threshold: f32) -> Self {
        self.tile.merge_threshold = threshold;
        self
    }

    /// Set box refinement mode across agreeing cross-tile detections.
    pub fn with_merge_fusion(mut self, fusion: BoxFusion) -> Self {
        self.tile.merge_fusion = fusion;
        self
    }

    /// Set whether cross-tile merging suppresses across different classes.
    pub fn with_class_agnostic(mut self, class_agnostic: bool) -> Self {
        self.tile.class_agnostic = class_agnostic;
        self
    }

    /// Set the maximum number of merged detections returned per image (`>= 1`).
    pub fn with_max_det(mut self, max_det: usize) -> Self {
        self.tile.max_det = max_det;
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
    pub(super) c_z: usize,
    pub(super) latent_hw: [usize; 2],
}

#[inline]
pub(super) fn cmp_det_desc(a: &Detection, b: &Detection) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.class.cmp(&b.class))
        .then_with(|| a.bbox.x1.total_cmp(&b.bbox.x1))
        .then_with(|| a.bbox.y1.total_cmp(&b.bbox.y1))
        .then_with(|| a.bbox.x2.total_cmp(&b.bbox.x2))
        .then_with(|| a.bbox.y2.total_cmp(&b.bbox.y2))
}

pub(super) fn validate_image_for(image: &Image, caller: &str) -> Result<()> {
    ensure_omni!(
        image.width > 0 && image.height > 0,
        "{caller}: image dimensions must be positive, got {}x{}",
        image.width,
        image.height
    );
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| {
        OmniError::Invalid(format!(
            "{caller}: image dimensions {}x{} overflow RGB24 byte length",
            image.width, image.height
        ))
    })?;
    ensure_omni!(
        image.data.len() == expected,
        "{caller}: image buffer has {} bytes, expected {}x{}x3 ({expected})",
        image.data.len(),
        image.width,
        image.height
    );
    Ok(())
}

fn validate_image(image: &Image) -> Result<()> {
    validate_image_for(image, "detect_image_tiled")
}

pub(super) fn validate_nms_and_alpha_for(nms: &NmsConfig, iou_alpha: f32, caller: &str) -> Result<()> {
    ensure_omni!(
        iou_alpha.is_finite() && (0.0..=1.0).contains(&iou_alpha),
        "{caller}: iou_alpha must be finite and in [0.0, 1.0], got {iou_alpha}"
    );
    ensure_omni!(
        nms.conf.is_finite() && (0.0..=1.0).contains(&nms.conf),
        "{caller}: nms.conf must be finite and in [0.0, 1.0], got {}",
        nms.conf
    );
    ensure_omni!(
        nms.iou.is_finite() && (0.0..=1.0).contains(&nms.iou),
        "{caller}: nms.iou must be finite and in [0.0, 1.0], got {}",
        nms.iou
    );
    ensure_omni!(
        nms.fusion_iou.is_finite() && (0.0..=1.0).contains(&nms.fusion_iou),
        "{caller}: nms.fusion_iou must be finite and in [0.0, 1.0], got {}",
        nms.fusion_iou
    );
    ensure_omni!(nms.max_det >= 1, "{caller}: nms.max_det must be at least 1");
    if let Some(map) = &nms.per_class_conf {
        for (&cls, &thr) in map {
            ensure_omni!(
                thr.is_finite() && (0.0..=1.0).contains(&thr),
                "{caller}: nms.per_class_conf[{cls}] must be finite and in [0.0, 1.0], got {thr}"
            );
        }
    }
    match nms.nms_kind {
        NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } => {
            ensure_omni!(
                sigma.is_finite() && sigma > 0.0,
                "{caller}: Gaussian NMS sigma must be finite and > 0, got {sigma}"
            );
        }
        _ => {}
    }
    Ok(())
}

fn validate_nms_and_alpha(nms: &NmsConfig, iou_alpha: f32) -> Result<()> {
    validate_nms_and_alpha_for(nms, iou_alpha, "detect_image_tiled")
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
    let mut out = Vec::with_capacity(dets.len());
    for &d in dets {
        if let Some(mapped) = unmap_one_detection(d, letterbox, ox, oy, img_w, img_h) {
            out.push(mapped);
        }
    }
    Ok(out)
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
    if !det.score.is_finite()
        || !det.bbox.x1.is_finite()
        || !det.bbox.y1.is_finite()
        || !det.bbox.x2.is_finite()
        || !det.bbox.y2.is_finite()
    {
        return None;
    }
    let [lx1, ly1, lx2, ly2] = lb.unmap_xyxy([det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2]);
    let (fw, fh) = (img_w as f32, img_h as f32);
    let x1 = (lx1 + offset_x).clamp(0.0, fw);
    let y1 = (ly1 + offset_y).clamp(0.0, fh);
    let x2 = (lx2 + offset_x).clamp(0.0, fw);
    let y2 = (ly2 + offset_y).clamp(0.0, fh);
    if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite() && x2 > x1 && y2 > y1) {
        return None;
    }
    Some(Detection { bbox: Xyxy::new(x1, y1, x2, y2), score: det.score, class: det.class })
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
    planar_buf: &mut Vec<f32>,
    caller: &str,
) -> Result<Tensor> {
    let k = chunk.len();
    let (tw, th) = (target_w as usize, target_h as usize);
    helpers::checked_shape_bytes(&[k, 3, th, tw], DType::F32, caller)?;
    let plane = tw
        .checked_mul(th)
        .ok_or_else(|| OmniError::Invalid(format!("{caller}: tile plane {tw}x{th} overflows usize")))?;
    let view_elems = plane.checked_mul(3).ok_or_else(|| {
        OmniError::Invalid(format!("{caller}: view buffer [3, {th}, {tw}] overflows usize"))
    })?;
    let total_elems = k.checked_mul(view_elems).ok_or_else(|| {
        OmniError::Invalid(format!("{caller}: batch buffer [{k}, 3, {th}, {tw}] overflows usize"))
    })?;
    planar_buf.resize(total_elems, 0.0);

    for (i, view) in chunk.iter().enumerate() {
        let dst = &mut planar_buf[i * view_elems..(i + 1) * view_elems];
        match view.crop {
            Some(rect) => {
                if rect.width == target_w
                    && rect.height == target_h
                    && view.letterbox.resized == [target_w, target_h]
                    && view.letterbox.pad == [0.0, 0.0]
                {
                    pack_tile_direct_neg_one(image, rect, dst);
                } else {
                    crop_tile_into(image, rect, crop_scratch)?;
                    pack_letterboxed_neg_one(crop_scratch, &view.letterbox, pad_value, dst);
                }
            }
            None => {
                if image.width == target_w
                    && image.height == target_h
                    && view.letterbox.resized == [target_w, target_h]
                    && view.letterbox.pad == [0.0, 0.0]
                {
                    pack_rgb24_neg_one(&image.data, dst, plane);
                } else {
                    pack_letterboxed_neg_one(image, &view.letterbox, pad_value, dst);
                }
            }
        }
    }
    Ok(Tensor::from_slice(&planar_buf[..total_elems], [k, 3, th, tw])?)
}

#[inline]
pub(super) fn has_letterbox_padding(lb: &Letterbox) -> bool {
    lb.pad[0] > 0.0 || lb.pad[1] > 0.0 || lb.resized != lb.out
}

#[inline]
pub(super) fn uses_dfl_aux(nms: &NmsConfig) -> bool {
    !matches!(nms.fusion, BoxFusion::None | BoxFusion::Vote | BoxFusion::Sebf)
        || !matches!(nms.score, ScoreRule::None)
}

/// Zero per-anchor class scores for decoded boxes that do not intersect the letterboxed view's
/// active content rectangle `[pad_x, pad_y, pad_x + resized_w, pad_y + resized_h]`.
///
/// Running this before per-view NMS / `max_det` ensures padding-only detections never suppress
/// real content boxes or consume top-k slots on narrow letterboxed edge tiles.
fn zero_padding_only_candidates(boxes: &[Xyxy], scores: &mut [f32], nc: usize, lb: &Letterbox) {
    let cx1 = lb.pad[0];
    let cy1 = lb.pad[1];
    let cx2 = cx1 + lb.resized[0] as f32;
    let cy2 = cy1 + lb.resized[1] as f32;
    for (a, b) in boxes.iter().enumerate() {
        let valid = b.x1.is_finite()
            && b.y1.is_finite()
            && b.x2.is_finite()
            && b.y2.is_finite()
            && b.x2 > b.x1
            && b.y2 > b.y1
            && b.x2 > cx1
            && b.x1 < cx2
            && b.y2 > cy1
            && b.y1 < cy2;
        if !valid {
            let start = a * nc;
            if let Some(row) = scores.get_mut(start..start + nc) {
                row.fill(0.0);
            }
        }
    }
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

pub(super) fn run_vision_batch<M: OmniModel + ?Sized>(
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
        let unit = neg1_dev.add_scalar(1.0)?.mul_scalar(0.5)?;
        let z = model.codec().encode(&unit)?;
        let (lb, lc, lh, lw) = z.dims4()?;
        ensure_omni!(
            (lb, lc, lh, lw) == (batch, exec.c_z, exec.latent_hw[0], exec.latent_hw[1]),
            "{caller}: codec::encode returned {:?}, expected [{batch}, {}, {}, {}]",
            z.dims(),
            exec.c_z,
            exec.latent_hw[0],
            exec.latent_hw[1]
        );
        cast_dtype_device(z, exec.dtype, exec.device)?
    };
    let (head, _, _) = omni.forward_vision_inner(&model_in, None, true)?;
    let any_padded = chunk.iter().any(|v| has_letterbox_padding(&v.letterbox));
    let o2o_class_expand = head.mode == HeadMode::O2o && nms.classes.is_some();
    if !any_padded {
        if o2o_class_expand {
            let mut expanded = nms.clone();
            expanded.max_det = expanded.max_det.max(head.num_anchors());
            let mut batch = head.detections(&expanded, iou_alpha)?;
            for dets in &mut batch {
                dets.truncate(nms.max_det);
            }
            return Ok(batch);
        }
        return Ok(head.detections(nms, iou_alpha)?);
    }
    if !uses_dfl_aux(nms) {
        let decoded = head.decode_images(iou_alpha)?;
        ensure_omni!(
            decoded.len() == chunk.len(),
            "{caller}: head decoded {} images for {} views",
            decoded.len(),
            chunk.len()
        );
        let nc = head.num_classes;
        let mode = head.mode;
        let eff_nms = if o2o_class_expand {
            let mut expanded = nms.clone();
            expanded.max_det = expanded.max_det.max(head.num_anchors());
            std::borrow::Cow::Owned(expanded)
        } else {
            std::borrow::Cow::Borrowed(nms)
        };
        return Ok(decoded
            .into_iter()
            .zip(chunk)
            .map(|((boxes, mut scores), view)| {
                if has_letterbox_padding(&view.letterbox) {
                    zero_padding_only_candidates(&boxes, &mut scores, nc, &view.letterbox);
                }
                let mut dets = postprocess(&boxes, &scores, nc, &eff_nms, mode);
                if o2o_class_expand {
                    dets.truncate(nms.max_det);
                }
                dets
            })
            .collect());
    }
    let mut expanded = nms.clone();
    expanded.max_det = expanded.max_det.max(head.num_anchors());
    Ok(head.detections(&expanded, iou_alpha)?)
}

/// Detect objects on an arbitrary-resolution RGB [`Image`] using SAHI-style tiled high-resolution
/// inference over either [`crate::FoloOmniModel`] or [`crate::LatentOmniModel`].
///
/// - Images fitting within a single tile (`width <= tile_width && height <= tile_height`) take a
///   single-pass fast path with `full_frame_included = false` and zero redundant tiling.
/// - Larger images are sliced deterministically with [`folo_vision::tile::compute_tiles`],
///   letterboxed to `model.config().image_size` preserving aspect ratio, evaluated in batches up
///   to `tile_cfg.batch_tiles()`, unmapped into `[0, image.width] x [0, image.height]`, and merged
///   with an optional full-frame global pass via [`folo_vision::tile::merge_tiled_detections`].
/// - On `wasm32-unknown-unknown`, CPU-resident models are supported; GPU (WebGPU) models return
///   [`OmniError::Invalid`] because synchronous GPU readback is unsupported on WebGPU.
pub fn detect_image_tiled<M: OmniModel + ?Sized>(
    model: &M,
    image: &Image,
    nms: &NmsConfig,
    iou_alpha: f32,
    tile_cfg: &OmniTileConfig,
) -> Result<OmniTiledOutput> {
    tile_cfg.validate()?;
    validate_nms_and_alpha(nms, iou_alpha)?;
    validate_image(image)?;
    let (c_z, _ds, latent_h, latent_w) = helpers::validate_omni_model_codec(model, "detect_image_tiled")?;

    let omni = model.omni_model();
    let exec = VisionExecSpec {
        device: omni.device(),
        dtype: omni.weight_dtype(),
        c_z,
        latent_hw: [latent_h, latent_w],
    };
    helpers::check_wasm_gpu_readback(exec.device, "detect_image_tiled")?;

    let [target_w_usize, target_h_usize] = omni.config().image_size;
    let target_w = u32::try_from(target_w_usize).map_err(|_| {
        OmniError::Invalid(format!("detect_image_tiled: model width {target_w_usize} exceeds u32::MAX"))
    })?;
    let target_h = u32::try_from(target_h_usize).map_err(|_| {
        OmniError::Invalid(format!("detect_image_tiled: model height {target_h_usize} exceeds u32::MAX"))
    })?;

    let tiles = compute_tiles(image.width, image.height, &tile_cfg.tile)?;
    let tile_count = tiles.len();
    let lb_opts =
        LetterboxOptions { scale_up: true, stride: None, center: true, pad_value: tile_cfg.pad_value };

    let full_lb = if image.width == target_w && image.height == target_h {
        Letterbox::identity(target_w, target_h)
    } else {
        Letterbox::compute(image.width, image.height, target_w, target_h, &lb_opts)
    };

    let _ng = no_grad();
    if tile_count == 1
        && image.width == target_w
        && image.height == target_h
        && model.codec().is_pixel_identity()
    {
        let dets_raw = omni.detect_image(image, nms, iou_alpha)?;
        let mut detections = unmap_tile_detections(&dets_raw, &full_lb, None, [image.width, image.height])?;
        detections.sort_unstable_by(cmp_det_desc);
        detections.truncate(tile_cfg.tile.max_det);
        return Ok(OmniTiledOutput {
            detections,
            tiles,
            tile_count,
            full_frame_included: false,
            image_size: [image.width, image.height],
        });
    }

    with_autocast(false, || -> Result<OmniTiledOutput> {
        let mut crop_scratch = Image { width: 0, height: 0, data: Vec::new() };
        let mut planar_buf = Vec::<f32>::new();

        if tile_count == 1 {
            let single = [ViewSpec { crop: None, letterbox: full_lb }];
            let batch_t = pack_view_chunk(
                image,
                &single,
                target_w,
                target_h,
                tile_cfg.pad_value,
                &mut crop_scratch,
                &mut planar_buf,
                "detect_image_tiled",
            )?;
            let mut raw =
                run_vision_batch(model, &batch_t, &single, exec, nms, iou_alpha, "detect_image_tiled")?;
            ensure_omni!(
                raw.len() == 1,
                "detect_image_tiled: head returned {} detection lists for 1 view",
                raw.len()
            );
            let dets_raw = raw.pop().expect("len == 1");
            let mut detections =
                unmap_tile_detections(&dets_raw, &full_lb, None, [image.width, image.height])?;
            if has_letterbox_padding(&full_lb) && uses_dfl_aux(nms) {
                detections.sort_unstable_by(cmp_det_desc);
                detections.truncate(nms.max_det);
            }
            detections.sort_unstable_by(cmp_det_desc);
            detections.truncate(tile_cfg.tile.max_det);
            return Ok(OmniTiledOutput {
                detections,
                tiles,
                tile_count,
                full_frame_included: false,
                image_size: [image.width, image.height],
            });
        }

        let full_frame_included = tile_cfg.tile.full_image;
        let mut views = Vec::with_capacity(tile_count + usize::from(full_frame_included));
        for &rect in &tiles {
            let lb = if rect.width == target_w && rect.height == target_h {
                Letterbox::identity(target_w, target_h)
            } else {
                Letterbox::compute(rect.width, rect.height, target_w, target_h, &lb_opts)
            };
            views.push(ViewSpec { crop: Some(rect), letterbox: lb });
        }
        if full_frame_included {
            views.push(ViewSpec { crop: None, letterbox: full_lb });
        }

        let dfl_aux = uses_dfl_aux(nms);
        let mut all_dets = Vec::<Detection>::new();
        let batch_tiles = tile_cfg.batch_tiles();
        let mut on_oom = || release_gpu_pool(exec.device);
        let mut start = 0usize;
        while start < views.len() {
            let end = (start + batch_tiles).min(views.len());
            let chunk_mapped = run_range_with_oom_fallback(start..end, &mut on_oom, &mut |sub| {
                let sub_views = &views[sub];
                let batch_t = pack_view_chunk(
                    image,
                    sub_views,
                    target_w,
                    target_h,
                    tile_cfg.pad_value,
                    &mut crop_scratch,
                    &mut planar_buf,
                    "detect_image_tiled",
                )?;
                let batch_dets =
                    run_vision_batch(model, &batch_t, sub_views, exec, nms, iou_alpha, "detect_image_tiled")?;
                ensure_omni!(
                    batch_dets.len() == sub_views.len(),
                    "detect_image_tiled: head returned {} detection lists for {} views",
                    batch_dets.len(),
                    sub_views.len()
                );
                let mut mapped_all = Vec::new();
                for (dets_raw, view) in batch_dets.into_iter().zip(sub_views) {
                    let mut mapped = unmap_tile_detections(
                        &dets_raw,
                        &view.letterbox,
                        view.crop,
                        [image.width, image.height],
                    )?;
                    if dfl_aux && has_letterbox_padding(&view.letterbox) && mapped.len() > nms.max_det {
                        mapped.sort_unstable_by(cmp_det_desc);
                        mapped.truncate(nms.max_det);
                    }
                    mapped_all.extend(mapped);
                }
                Ok(mapped_all)
            })?;
            all_dets.extend(chunk_mapped);
            start = end;
        }

        let detections = merge_tiled_detections(all_dets, image.width, image.height, &tile_cfg.tile)?;
        Ok(OmniTiledOutput {
            detections,
            tiles,
            tile_count,
            full_frame_included,
            image_size: [image.width, image.height],
        })
    })
}

#[cfg(test)]
mod tests {
    use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
    use folo_vision::boxes::Xyxy;
    use folo_vision::nms::Detection;
    use folo_vision::tile::TileRect;

    use super::{
        OmniTileConfig, pack_letterboxed_neg_one, pack_rgb24_neg_one, pack_tile_direct_neg_one,
        run_range_with_oom_fallback, unmap_tile_detections, zero_padding_only_candidates,
    };
    use crate::error::OmniError;
    use folo_vision::model::HeadMode;
    use folo_vision::nms::{NmsConfig, postprocess};

    #[test]
    fn config_serde_default_and_roundtrip() {
        let def: OmniTileConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(def, OmniTileConfig::default());
        assert_eq!(def.pad_value, PAD_VALUE);
        let custom = OmniTileConfig::new(128, 96)
            .with_overlap(0.25, 0.15)
            .with_full_image(false)
            .with_batch_tiles(4)
            .with_max_det(42)
            .with_pad_value(64);
        let json = serde_json::to_string(&custom).unwrap();
        let back: OmniTileConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, custom);
    }

    #[test]
    fn planar_letterbox_packing_matches_apply_and_lut_bit_for_bit() {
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
        let applied = lb.apply(&img, PAD_VALUE);
        let mut ref_buf = vec![0.0f32; 3 * 64 * 32];
        pack_rgb24_neg_one(&applied.data, &mut ref_buf, 64 * 32);
        let mut fast_buf = vec![0.0f32; 3 * 64 * 32];
        pack_letterboxed_neg_one(&img, &lb, PAD_VALUE, &mut fast_buf);
        assert_eq!(fast_buf.len(), ref_buf.len());
        for (i, (a, b)) in fast_buf.iter().zip(&ref_buf).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at {i}: {a} vs {b}");
        }

        let rect = TileRect { x: 11, y: 7, width: 32, height: 16 };
        let crop = folo_vision::tile::crop_tile(&img, rect).unwrap();
        let mut crop_ref = vec![0.0f32; 3 * 32 * 16];
        pack_rgb24_neg_one(&crop.data, &mut crop_ref, 32 * 16);
        let mut direct = vec![0.0f32; 3 * 32 * 16];
        pack_tile_direct_neg_one(&img, rect, &mut direct);
        assert_eq!(direct, crop_ref);
    }

    #[test]
    fn unmap_rejects_non_finite_and_degenerate_boxes_cleanly() {
        let lb = Letterbox::compute(160, 90, 64, 64, &LetterboxOptions::default());
        let tile = TileRect { x: 40, y: 20, width: 160, height: 90 };
        let valid_orig = [20.0f32, 10.0, 100.0, 70.0];
        let [mx1, my1, mx2, my2] = lb.map_xyxy(valid_orig);
        let dets = vec![
            Detection { bbox: Xyxy::new(mx1, my1, mx2, my2), score: 0.9, class: 1 },
            Detection { bbox: Xyxy::new(f32::NAN, 10.0, 30.0, 40.0), score: 0.95, class: 0 },
            Detection { bbox: Xyxy::new(10.0, f32::INFINITY, 30.0, 40.0), score: 0.85, class: 0 },
            Detection { bbox: Xyxy::new(10.0, 10.0, 30.0, 40.0), score: f32::NAN, class: 0 },
            Detection { bbox: Xyxy::new(30.0, 30.0, 10.0, 40.0), score: 0.8, class: 0 },
        ];
        let mapped = unmap_tile_detections(&dets, &lb, Some(tile), [320, 180]).unwrap();
        assert_eq!(mapped.len(), 1);
        let b = mapped[0].bbox;
        assert!((b.x1 - 60.0).abs() < 1e-4 && (b.y1 - 30.0).abs() < 1e-4);
        assert!((b.x2 - 140.0).abs() < 1e-4 && (b.y2 - 90.0).abs() < 1e-4);
    }

    #[test]
    fn oom_batch_splitting_halves_on_gpu_oom_and_propagates_other_errors() {
        let oom =
            |msg: &str| OmniError::Core(folo_core::Error::Backend { backend: "wgpu", msg: msg.to_string() });
        let mut sizes = Vec::new();
        let mut releases = 0usize;
        let out = run_range_with_oom_fallback(0..6, &mut || releases += 1, &mut |r| {
            sizes.push(r.len());
            if r.len() > 2 {
                return Err(oom("buffer of 400000000 bytes exceeds the device limit (268435456)"));
            }
            Ok(r.collect::<Vec<_>>())
        })
        .unwrap();
        assert_eq!(out, vec![0, 1, 2, 3, 4, 5]);
        assert!(sizes.contains(&6) && releases >= 2);

        // Non-OOM errors must propagate immediately without retrying.
        let mut calls = 0usize;
        assert!(
            run_range_with_oom_fallback::<usize>(0..4, &mut || {}, &mut |_| {
                calls += 1;
                Err(OmniError::Invalid("bad input".into()))
            })
            .is_err()
        );
        assert_eq!(calls, 1);

        // Single-view OOM cannot split further and returns the error.
        assert!(
            run_range_with_oom_fallback::<usize>(0..1, &mut || {}, &mut |_| Err(oom("Out of Memory")))
                .is_err()
        );
    }

    #[test]
    fn padding_only_candidates_are_excluded_before_per_view_max_det() {
        // Narrow 24x96 strip letterboxed into 64x64 has resized=[16, 64], pad=[24.0, 0.0].
        // Active content x-span is [24.0, 40.0]; x in [0, 24] or [40, 64] is pure padding.
        let lb = Letterbox::compute(24, 96, 64, 64, &LetterboxOptions::default());
        assert!(lb.pad[0] > 10.0);
        let boxes = vec![
            Xyxy::new(2.0, 10.0, 18.0, 30.0),  // pure left padding (high score 0.99)
            Xyxy::new(45.0, 10.0, 60.0, 30.0), // pure right padding (high score 0.95)
            Xyxy::new(26.0, 12.0, 38.0, 44.0), // inside real content (score 0.60)
        ];
        let mut scores = vec![0.99f32, 0.95, 0.60];
        zero_padding_only_candidates(&boxes, &mut scores, 1, &lb);
        let nms = NmsConfig { conf: 0.25, iou: 0.5, max_det: 1, ..NmsConfig::default() };
        let kept = postprocess(&boxes, &scores, 1, &nms, HeadMode::O2m);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].bbox, boxes[2]);
        assert!((kept[0].score - 0.60).abs() < 1e-6);
    }
}
