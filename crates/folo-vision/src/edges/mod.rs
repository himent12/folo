//! Optional single-pass box localization from RGB strips around each edge.
//! Fitting and the frozen settings are described in docs/notes/box-edges.md.
use folo_data::{Image, ImageMeta, Letterbox};
use rayon::prelude::*;

use crate::{Detection, Error, Prediction, Predictor, Result, Xyxy};

mod table;
mod weights;
#[cfg(test)]
use weights::*;

use table::EdgeParams;
pub use table::{
    EDGE_BOX_HIDDEN, EDGE_BOX_INPUT, EDGE_FEATURES, EDGE_SIDE_HIDDEN, EdgeRefineOptions, LoadedEdgeTable,
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fit;
#[cfg(test)]
mod tests;

const STEPS: usize = 20;
const ALONG: usize = 16;
const COLS: usize = 16 + 6 * STEPS;
const LIMIT: usize = 32;
const FLOOR: f32 = 0.02;

impl Predictor {
    /// Run one prediction and use local RGB contrast to refine up to 32 boxes.
    /// This keeps the detector's scores, classes and ordering. The adjustment
    /// runs on the host and is included in postprocessing time. It was fitted
    /// on COCO with 640-pixel Nano detections, SEBF and DFL-Rank.
    pub fn predict_refined_edges(&self, img: &Image) -> Result<Prediction> {
        Ok(self.predict_batch_refined_edges(std::slice::from_ref(img))?.pop().expect("one image"))
    }

    /// Like [`Self::predict_refined_edges`] for a batch, in input order.
    /// Uses the same canvas selection and memory limits as [`Self::predict_batch`].
    pub fn predict_batch_refined_edges(&self, imgs: &[Image]) -> Result<Vec<Prediction>> {
        self.predict_images(imgs, true)
    }
}

/// Validate optional Box-Edges area-fraction gate (`(0.0, 1.0]`, finite).
pub fn validate_edge_max_area_frac(frac: Option<f32>) -> Result<()> {
    if let Some(v) = frac
        && (!v.is_finite() || v <= 0.0 || v > 1.0)
    {
        return Err(crate::Error::Config(format!(
            "edge_max_area_frac must be finite and in (0, 1], got {v}"
        )));
    }
    Ok(())
}

#[inline]
fn exceeds_max_area(bbox: Xyxy, bounds: [f32; 4], max_area_frac: Option<f32>) -> bool {
    let Some(max_frac) = max_area_frac else {
        return false;
    };
    let img_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]);
    img_area > 0.0 && bbox.area() / img_area > max_frac
}

impl EdgeRefineOptions<'_> {
    pub(crate) fn validate(self, refine_edges: bool) -> Result<()> {
        validate_edge_max_area_frac(self.max_area_frac)?;
        if self.max_area_frac.is_some() && !refine_edges {
            return Err(Error::Config("edge_max_area_frac requires refine_edges = true".into()));
        }
        if let Some(table) = self.table {
            table.validate()?;
            if !refine_edges {
                return Err(Error::Config("edge_table requires refine_edges = true".into()));
            }
        }
        Ok(())
    }
}

/// Refine up to 32 network-canvas detections in place using RGB edge contrast from `img` and `lb`.
/// Keeps classes, scores, ordering, and detection count unchanged.
pub fn refine_image_boxes(img: &Image, lb: &Letterbox, dets: &mut [Detection]) {
    refine_image_inner(img, lb, dets, true, None, EdgeParams::from_option(None));
}

/// Like [`refine_image_boxes`], optionally skipping boxes whose clamped area exceeds
/// `max_area_frac * image_area` (`max_area_frac` in `(0.0, 1.0]`).
pub fn refine_image_boxes_with_max_area(
    img: &Image,
    lb: &Letterbox,
    dets: &mut [Detection],
    max_area_frac: Option<f32>,
) -> Result<()> {
    refine_image_boxes_with_options(img, lb, dets, EdgeRefineOptions { max_area_frac, table: None })
}

/// Like [`refine_image_boxes`], accepting an optional area-fraction gate and runtime [`LoadedEdgeTable`].
pub fn refine_image_boxes_with_options(
    img: &Image,
    lb: &Letterbox,
    dets: &mut [Detection],
    opts: EdgeRefineOptions<'_>,
) -> Result<()> {
    opts.validate(true)?;
    refine_image_inner(img, lb, dets, true, opts.max_area_frac, EdgeParams::from_option(opts.table));
    Ok(())
}

/// Refine up to 32 network-canvas detections in place from a host `[3, H, W]` planar `f32` (`0..1`)
/// letterboxed canvas without reallocating or resizing the source image.
pub fn refine_planar_f32_boxes(
    pixels: &[f32],
    height: usize,
    width: usize,
    lb: &Letterbox,
    dets: &mut [Detection],
) {
    assert_eq!(pixels.len(), 3 * height * width, "refine_planar_f32_boxes: pixel buffer length mismatch");
    refine(&Canvas::planar_f32(pixels, height, width, lb), dets, true, None, EdgeParams::from_option(None));
}

/// Like [`refine_planar_f32_boxes`], optionally skipping boxes whose clamped area exceeds
/// `max_area_frac * image_area` (`max_area_frac` in `(0.0, 1.0]`).
pub fn refine_planar_f32_boxes_with_max_area(
    pixels: &[f32],
    height: usize,
    width: usize,
    lb: &Letterbox,
    dets: &mut [Detection],
    max_area_frac: Option<f32>,
) -> Result<()> {
    refine_planar_f32_boxes_with_options(
        pixels,
        height,
        width,
        lb,
        dets,
        EdgeRefineOptions { max_area_frac, table: None },
    )
}

/// Like [`refine_planar_f32_boxes`], accepting an optional area-fraction gate and runtime [`LoadedEdgeTable`].
pub fn refine_planar_f32_boxes_with_options(
    pixels: &[f32],
    height: usize,
    width: usize,
    lb: &Letterbox,
    dets: &mut [Detection],
    opts: EdgeRefineOptions<'_>,
) -> Result<()> {
    opts.validate(true)?;
    assert_eq!(pixels.len(), 3 * height * width, "refine_planar_f32_boxes: pixel buffer length mismatch");
    refine(
        &Canvas::planar_f32(pixels, height, width, lb),
        dets,
        true,
        opts.max_area_frac,
        EdgeParams::from_option(opts.table),
    );
    Ok(())
}

pub(super) fn refine_batch(
    imgs: &[&Image],
    boxes: &[Letterbox],
    dets: &mut [Vec<Detection>],
    max_area_frac: Option<f32>,
    edge_table: Option<&LoadedEdgeTable>,
) {
    let params = EdgeParams::from_option(edge_table);
    if let [img] = imgs {
        refine_image_inner(img, &boxes[0], &mut dets[0], true, max_area_frac, params);
    } else {
        dets.par_iter_mut()
            .zip_eq(imgs)
            .zip_eq(boxes)
            .for_each(|((ds, img), lb)| refine_image_inner(img, lb, ds, false, max_area_frac, params));
    }
}

fn refine_batch_chunks<T: Sync>(
    buf: &[T],
    img_len: usize,
    boxes: &[Letterbox],
    dets: &mut [Vec<Detection>],
    opts: EdgeRefineOptions<'_>,
    label: &str,
    make_canvas: impl for<'a> Fn(&'a [T], &'a Letterbox) -> Canvas<'a> + Sync,
) {
    assert_eq!(buf.len(), boxes.len() * img_len, "{label} buffer length mismatch");
    let params = EdgeParams::from_option(opts.table);
    if let ([lb], [ds]) = (boxes, &mut *dets) {
        refine(&make_canvas(buf, lb), ds, true, opts.max_area_frac, params);
    } else {
        dets.par_iter_mut().zip_eq(boxes).zip_eq(buf.par_chunks_exact(img_len)).for_each(
            |((ds, lb), chunk)| refine(&make_canvas(chunk, lb), ds, false, opts.max_area_frac, params),
        );
    }
}

/// Refine detections directly from a host `[B, 3, H, W]` `f32` network-input tensor (`0..1`, `u8 * (1/255)`),
/// avoiding any redundant CPU image resize or allocation.
pub(super) fn refine_batch_planar_f32(
    pixels: &[f32],
    height: usize,
    width: usize,
    boxes: &[Letterbox],
    dets: &mut [Vec<Detection>],
    max_area_frac: Option<f32>,
    edge_table: Option<&LoadedEdgeTable>,
) {
    refine_batch_chunks(
        pixels,
        3 * height * width,
        boxes,
        dets,
        EdgeRefineOptions { max_area_frac, table: edge_table },
        "refine_batch_planar_f32: pixel",
        |px, lb| Canvas::planar_f32(px, height, width, lb),
    );
}

/// Refine detections directly from host packed `[B, H, W]` `u32` `[R, G, B, 0]` canvases (direct CPU int8 stem),
/// avoiding any redundant CPU image resize or allocation.
pub(super) fn refine_batch_rgb0(
    words: &[u32],
    height: usize,
    width: usize,
    boxes: &[Letterbox],
    dets: &mut [Vec<Detection>],
    max_area_frac: Option<f32>,
    edge_table: Option<&LoadedEdgeTable>,
) {
    refine_batch_chunks(
        words,
        height * width,
        boxes,
        dets,
        EdgeRefineOptions { max_area_frac, table: edge_table },
        "refine_batch_rgb0: word",
        |w, lb| Canvas::rgb0(w, width, lb),
    );
}

#[inline]
fn clamp_eligible_box(d: &Detection, bounds: [f32; 4], max_area_frac: Option<f32>) -> Option<[f32; 4]> {
    if !(FLOOR..=1.).contains(&d.score) || !good(d.bbox) {
        return None;
    }
    let b = d.bbox.to_array();
    let x = std::array::from_fn(|i| b[i].clamp(bounds[i % 2], bounds[i % 2 + 2]));
    let clamped = Xyxy::from_array(x);
    (good(clamped) && !exceeds_max_area(clamped, bounds, max_area_frac)).then_some(x)
}

#[cfg(test)]
fn refine_image(img: &Image, lb: &Letterbox, dets: &mut [Detection]) {
    refine_image_inner(img, lb, dets, false, None, EdgeParams::from_option(None));
}

#[inline]
fn lb_bounds(lb: &Letterbox) -> [f32; 4] {
    [lb.pad[0], lb.pad[1], lb.pad[0] + lb.resized[0] as f32, lb.pad[1] + lb.resized[1] as f32]
}

/// Collect the sorted unique resized-window row indices (`0..rh`) sampled by eligible detections in `dets[..LIMIT]`.
fn collect_required_rows(
    lb: &Letterbox,
    dets: &[Detection],
    max_area_frac: Option<f32>,
) -> (Vec<usize>, Vec<u32>) {
    let [_, rh] = lb.resized.map(|v| v as usize);
    let pad_yi = lb.pad[1] as usize;
    let bounds = lb_bounds(lb);
    let mut bits = vec![0u64; rh.div_ceil(64)];
    let mut mark_y = |at: f32| {
        let v = (at - 0.5).clamp(bounds[1], bounds[3] - 1.);
        let pos = v as usize;
        let ry = pos - pad_yi;
        bits[ry / 64] |= 1u64 << (ry % 64);
        if v - pos as f32 != 0. && ry + 1 < rh {
            let ry1 = ry + 1;
            bits[ry1 / 64] |= 1u64 << (ry1 % 64);
        }
    };
    for d in dets.iter().take(LIMIT) {
        let Some(x) = clamp_eligible_box(d, bounds, max_area_frac) else {
            continue;
        };
        // Left & right edges (axis == 0) scan ALONG tangential positions on y (perp == 1).
        let y_span = x[3] - x[1];
        for r in 0..ALONG {
            mark_y(x[1] + y_span * (r as f32 + 0.5) / ALONG as f32);
        }
        // Top & bottom edges (axis == 1) sample STEPS + 1 normal taps on y.
        let y_scale = normal(y_span);
        for (side, sign) in [(1usize, -1.0f32), (3usize, 1.0f32)] {
            for j in 0..=STEPS {
                mark_y(x[side] + y_scale * sign * offset(j as i32 - 10));
            }
        }
    }
    let count: usize = bits.iter().map(|w| w.count_ones() as usize).sum();
    let mut selected = Vec::with_capacity(count);
    let mut row_map = vec![u32::MAX; rh];
    for (wi, &word) in bits.iter().enumerate() {
        let mut m = word;
        while m != 0 {
            let ry = wi * 64 + m.trailing_zeros() as usize;
            m &= m - 1;
            row_map[ry] = selected.len() as u32;
            selected.push(ry);
        }
    }
    (selected, row_map)
}

fn refine_image_inner(
    img: &Image,
    lb: &Letterbox,
    dets: &mut [Detection],
    parallel: bool,
    max_area_frac: Option<f32>,
    params: EdgeParams<'_>,
) {
    let bounds = lb_bounds(lb);
    if !dets.iter().take(LIMIT).any(|d| clamp_eligible_box(d, bounds, max_area_frac).is_some()) {
        return;
    }
    // Recreate only the visible pixels. Keep the original canvas coordinates
    // through the two-pixel cutoff, exactly as in validation.
    if lb.orig == lb.resized {
        refine(&Canvas::rgb(img, lb.pad), dets, parallel, max_area_frac, params);
        return;
    }
    let rh = lb.resized[1] as usize;
    let integer_pad = lb.pad[0].is_finite()
        && lb.pad[1].is_finite()
        && lb.pad[0] >= 0.0
        && lb.pad[1] >= 0.0
        && lb.pad[0].fract() == 0.0
        && lb.pad[1].fract() == 0.0;
    if integer_pad && rh > 0 {
        let (selected, row_map) = collect_required_rows(lb, dets, max_area_frac);
        if selected.is_empty() {
            return;
        }
        if selected.len() * 10 < rh * 7 {
            let compact = lb.apply_selected_rows(img, &selected);
            refine(&Canvas::sparse_rgb(&compact, &row_map, lb), dets, parallel, max_area_frac, params);
            return;
        }
    }
    let resized = Letterbox { out: lb.resized, pad: [0.; 2], ..*lb }.apply(img, 114);
    refine(&Canvas::rgb(&resized, lb.pad), dets, parallel, max_area_frac, params);
}

/// Validation still has the exact planar input. Keep its boxes in network
/// coordinates so scoring, samples and COCO export use the same corners.
pub(super) fn refine_planar(
    pixels: &[u8],
    width: usize,
    meta: &ImageMeta,
    dets: &mut [Detection],
    max_area_frac: Option<f32>,
    edge_table: Option<&LoadedEdgeTable>,
) {
    refine(
        &Canvas::planar(pixels, width, meta),
        dets,
        false,
        max_area_frac,
        EdgeParams::from_option(edge_table),
    );
}

fn refine(
    canvas: &Canvas<'_>,
    dets: &mut [Detection],
    parallel: bool,
    max_area_frac: Option<f32>,
    params: EdgeParams<'_>,
) {
    let limit = dets.len().min(LIMIT);
    let slice = &mut dets[..limit];
    let eligible =
        slice.iter().filter(|d| clamp_eligible_box(d, canvas.bounds, max_area_frac).is_some()).count();
    if eligible == 0 {
        return;
    }
    if parallel && eligible >= 8 {
        folo_core::cpu::in_pool(|| {
            slice.par_iter_mut().enumerate().for_each(|(i, d)| {
                if let Some(b) = canvas.adjust(d, i, max_area_frac, params) {
                    d.bbox = b;
                }
            });
        });
    } else {
        for (i, d) in slice.iter_mut().enumerate() {
            if let Some(b) = canvas.adjust(d, i, max_area_frac, params) {
                d.bbox = b;
            }
        }
    }
}

// A strip uses each normal position on all 16 scans, and each tangential
// position for all 21 samples. Split the bilinear address calculation by axis.
#[derive(Clone, Copy)]
struct Tap {
    index: usize,
    next: usize,
    fraction: f32,
}

#[derive(Clone, Copy)]
enum Pixels<'a> {
    PlanarU8 { data: &'a [u8], plane: usize },
    RgbU8 { data: &'a [u8], origin: usize },
    SparseRgbU8 { data: &'a [u8], row_map: &'a [u32], pad_x: usize, pad_y: usize },
    PlanarF32 { data: &'a [f32], plane: usize },
    Rgb0U32 { data: &'a [u32] },
}

// A planar, interleaved, sparse-row, or packed-u32 grid with the real image inside integer bounds.
struct Canvas<'a> {
    pixels: Pixels<'a>,
    row: usize,
    bounds: [f32; 4],
}

#[inline(always)]
fn f32_norm_to_u8_f32(v: f32) -> f32 {
    // Inline SSE2 float-to-u8-to-f32 (avoids libm `rintf` calls on x86_64 without SSE4.1)
    // and recovers every `0u8..=255u8` bit-exactly from both `b * (1/255)` and `b / 255`.
    f32::from((v * 255.0 + 0.5) as u8)
}

#[inline(always)]
fn bilinear_planar(x: Tap, y: Tap, plane: usize, load: impl Fn(usize) -> f32) -> [f32; 3] {
    let (u, v) = (x.fraction, y.fraction);
    let (iu, iv) = (1. - u, 1. - v);
    let (i00, i10, i01, i11) = (y.index + x.index, y.index + x.next, y.next + x.index, y.next + x.next);
    std::array::from_fn(|k| {
        let off = k * plane;
        iv * (iu * load(off + i00) + u * load(off + i10)) + v * (iu * load(off + i01) + u * load(off + i11))
    })
}

#[inline(always)]
fn bilinear_interleaved(x: Tap, y: Tap, origin: usize, data: &[u8]) -> [f32; 3] {
    let (u, v) = (x.fraction, y.fraction);
    let (iu, iv) = (1. - u, 1. - v);
    let (i00, i10, i01, i11) = (
        y.index + x.index - origin,
        y.index + x.next - origin,
        y.next + x.index - origin,
        y.next + x.next - origin,
    );
    std::array::from_fn(|k| {
        iv * (iu * f32::from(data[i00 + k]) + u * f32::from(data[i10 + k]))
            + v * (iu * f32::from(data[i01 + k]) + u * f32::from(data[i11 + k]))
    })
}

#[inline(always)]
fn bilinear_rgb0(x: Tap, y: Tap, data: &[u32]) -> [f32; 3] {
    let (u, v) = (x.fraction, y.fraction);
    let (iu, iv) = (1. - u, 1. - v);
    let (p00, p10, p01, p11) = (
        data[y.index + x.index].to_le_bytes(),
        data[y.index + x.next].to_le_bytes(),
        data[y.next + x.index].to_le_bytes(),
        data[y.next + x.next].to_le_bytes(),
    );
    std::array::from_fn(|k| {
        iv * (iu * f32::from(p00[k]) + u * f32::from(p10[k]))
            + v * (iu * f32::from(p01[k]) + u * f32::from(p11[k]))
    })
}

#[cfg(test)]
impl Pixels<'_> {
    #[inline(always)]
    fn sample_at(&self, x: Tap, y: Tap) -> [f32; 3] {
        match *self {
            Pixels::PlanarU8 { data, plane } => bilinear_planar(x, y, plane, |i| f32::from(data[i])),
            Pixels::RgbU8 { data, origin } => bilinear_interleaved(x, y, origin, data),
            Pixels::SparseRgbU8 { data, .. } => bilinear_interleaved(x, y, 0, data),
            Pixels::PlanarF32 { data, plane } => {
                bilinear_planar(x, y, plane, |i| f32_norm_to_u8_f32(data[i]))
            }
            Pixels::Rgb0U32 { data } => bilinear_rgb0(x, y, data),
        }
    }
}

impl<'a> Canvas<'a> {
    fn planar(pixels: &'a [u8], width: usize, meta: &ImageMeta) -> Self {
        let [x, y] = meta.pad;
        let [w, h] = std::array::from_fn(|i| (meta.orig_size[i] as f32 * meta.ratio[i]).round());
        Self {
            pixels: Pixels::PlanarU8 { data: pixels, plane: pixels.len() / 3 },
            row: width,
            bounds: [x, y, x + w, y + h],
        }
    }

    fn planar_f32(pixels: &'a [f32], height: usize, width: usize, lb: &Letterbox) -> Self {
        Self {
            pixels: Pixels::PlanarF32 { data: pixels, plane: height * width },
            row: width,
            bounds: lb_bounds(lb),
        }
    }

    fn rgb0(words: &'a [u32], width: usize, lb: &Letterbox) -> Self {
        Self { pixels: Pixels::Rgb0U32 { data: words }, row: width, bounds: lb_bounds(lb) }
    }

    fn rgb(img: &'a Image, [x, y]: [f32; 2]) -> Self {
        Self {
            pixels: Pixels::RgbU8 {
                data: &img.data,
                origin: (y as usize * img.width as usize + x as usize) * 3,
            },
            row: img.width as usize * 3,
            bounds: [x, y, x + img.width as f32, y + img.height as f32],
        }
    }

    fn sparse_rgb(data: &'a [u8], row_map: &'a [u32], lb: &Letterbox) -> Self {
        let [x, y] = lb.pad;
        Self {
            pixels: Pixels::SparseRgbU8 { data, row_map, pad_x: x as usize, pad_y: y as usize },
            row: lb.resized[0] as usize * 3,
            bounds: lb_bounds(lb),
        }
    }

    #[inline(always)]
    fn tap(&self, at: f32, axis: usize) -> Tap {
        // Clamp to the real image, even in a padded canvas. At the
        // final pixel the second tap has zero weight and can alias it.
        let v = (at - 0.5).clamp(self.bounds[axis], self.bounds[axis + 2] - 1.);
        let pos = v as usize;
        let fraction = v - pos as f32;
        if let Pixels::SparseRgbU8 { row_map, pad_x, pad_y, .. } = self.pixels {
            return if axis == 0 {
                let index = (pos - pad_x) * 3;
                Tap { index, next: if fraction == 0. { index } else { index + 3 }, fraction }
            } else {
                let ry = pos - pad_y;
                let index = row_map[ry] as usize * self.row;
                let next = if fraction == 0. { index } else { row_map[ry + 1] as usize * self.row };
                Tap { index, next, fraction }
            };
        }
        let elem = usize::from(matches!(self.pixels, Pixels::RgbU8 { .. })) * 2 + 1;
        let stride = if axis == 0 { elem } else { self.row };
        let index = pos * stride;
        Tap { index, next: if fraction == 0. { index } else { index + stride }, fraction }
    }

    #[cfg(test)]
    #[inline(always)]
    fn sample(&self, x: Tap, y: Tap) -> [f32; 3] {
        self.pixels.sample_at(x, y)
    }

    #[inline(always)]
    fn sample_row(&self, taps: &[Tap; STEPS + 1], along: Tap, axis: usize) -> [[f32; 3]; STEPS + 1] {
        #[inline(always)]
        fn map_row(
            taps: &[Tap; STEPS + 1],
            along: Tap,
            axis: usize,
            f: impl Fn(Tap, Tap) -> [f32; 3],
        ) -> [[f32; 3]; STEPS + 1] {
            taps.map(|t| if axis == 0 { f(t, along) } else { f(along, t) })
        }
        let rgb_row = |data: &[u8], origin| {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was checked above.
                return unsafe { simd::rgb_row_avx2(taps, along, axis, origin, data) };
            }
            map_row(taps, along, axis, |x, y| bilinear_interleaved(x, y, origin, data))
        };
        match self.pixels {
            Pixels::PlanarU8 { data, plane } => {
                map_row(taps, along, axis, |x, y| bilinear_planar(x, y, plane, |i| f32::from(data[i])))
            }
            Pixels::RgbU8 { data, origin } => rgb_row(data, origin),
            Pixels::SparseRgbU8 { data, .. } => rgb_row(data, 0),
            Pixels::PlanarF32 { data, plane } => map_row(taps, along, axis, |x, y| {
                bilinear_planar(x, y, plane, |i| f32_norm_to_u8_f32(data[i]))
            }),
            Pixels::Rgb0U32 { data } => map_row(taps, along, axis, |x, y| bilinear_rgb0(x, y, data)),
        }
    }

    fn adjust(
        &self,
        d: &Detection,
        rank: usize,
        max_area_frac: Option<f32>,
        params: EdgeParams<'_>,
    ) -> Option<Xyxy> {
        let x = clamp_eligible_box(d, self.bounds, max_area_frac)?;
        let bbox = Xyxy::from_array(x);
        let delta = shifts(self, &Detection { bbox, ..*d }, rank, params);
        let next = Xyxy::from_array(std::array::from_fn(|i| {
            let axis = i % 2;
            let len = x[axis + 2] - x[axis];
            let shift = (delta[i] * normal(len)).clamp(-0.15 * len, 0.15 * len);
            (x[i] + if i < 2 { -shift } else { shift }).clamp(self.bounds[axis], self.bounds[axis + 2])
        }));
        (next.area() > 0. && next.to_array().iter().all(|v| v.is_finite())).then_some(next)
    }
}

fn offset(t: i32) -> f32 {
    let x = t as f32;
    x * (0.008 + 0.00095 * x.abs())
}
fn normal(width: f32) -> f32 {
    width.clamp(32., 200.)
}

// Orient every strip from inside to outside. Each of 16 parallel scans
// straddles the edge at the midpoint of a different tangential interval.
fn features(img: &Canvas<'_>, d: &Detection, side: usize, rank: usize) -> [f32; COLS] {
    let bound = img.bounds;
    let b = d.bbox.to_array();
    let axis = side % 2;
    let perp = 1 - axis;
    let width = b[axis + 2] - b[axis];
    let span = b[perp + 2] - b[perp];
    let sign = if side < 2 { -1. } else { 1. };
    let scale = normal(width);
    let near = (bound[side] - b[side]) * sign;
    let other = ((bound[axis] + bound[axis + 2] - b[axis] - b[axis + 2]) * 0.5).abs();
    let mut out = [0f32; COLS];
    let s = d.score.clamp(0.0001, 0.9999);
    out[..12].copy_from_slice(&[
        s,
        (s / (1. - s)).ln(),
        axis as f32,
        if axis == 1 { sign } else { 0. },
        width.ln(),
        span.ln(),
        (width / span).ln(),
        (near / scale).clamp(0., 0.25),
        near.max(0.).ln_1p(),
        other / 320.,
        (rank as f32).ln_1p(),
        scale / width,
    ]);
    let taps: [_; STEPS + 1] =
        std::array::from_fn(|j| img.tap(b[side] + scale * sign * offset(j as i32 - 10), axis));
    let dx: [f32; STEPS] = std::array::from_fn(|j| {
        let dist = (offset(j as i32 - 9) - offset(j as i32 - 10)) * scale;
        (1. / dist.max(0.5)).sqrt()
    });
    // Per interval, accumulate contrast, relative contrast, its square,
    // luminance slope, adjacent-scan agreement and peak-normalized contrast.
    let [mut contrast, mut relative, mut squared, mut slope_sum, mut agreement, mut peak] =
        [[0f32; STEPS]; 6];
    let mut raw = 0.;
    let mut front = 0.;
    let mut den = 0.;
    let mut den2 = 0.;
    let mut last_along = [0f32; STEPS];
    for r in 0..ALONG {
        let at = b[perp] + span * (r as f32 + 0.5) / ALONG as f32;
        let along = img.tap(at, perp);
        // Interpolate along x first on both orientations.
        let row = img.sample_row(&taps, along, axis);
        let mut diff = [0f32; STEPS];
        let mut color = [0f32; STEPS];
        let mut total = 0.;
        let mut best = 0.;
        for j in 0..STEPS {
            let p = row[j];
            let q = row[j + 1];
            let factor = dx[j];
            let strength = ((p[0] - q[0]).abs() + (p[1] - q[1]).abs() + (p[2] - q[2]).abs()) * (1. / 3.);
            diff[j] = strength * factor;
            color[j] = ((p[0] - q[0]) + (p[1] - q[1]) * 2. + (p[2] - q[2])) * 0.25 * factor;
        }
        // Preserve left-to-right sums. Keeping the reductions separate
        // lets the compiler vectorize arithmetic across positions.
        for &v in &diff {
            total += v;
            best = v.max(best);
        }
        let mut direction = 0.;
        for j in 0..STEPS {
            let v = diff[j];
            let norm = v / (total + 36.);
            let slope = color[j] / (v + 8.);
            contrast[j] += v;
            relative[j] += norm;
            squared[j] += norm * norm;
            slope_sum[j] += slope;
            if r > 0 {
                agreement[j] += slope * last_along[j];
            }
            peak[j] += v / (best + 9.);
            last_along[j] = slope;
        }
        for j in 0..STEPS {
            let v = diff[j];
            raw += v;
            front += if j < STEPS / 2 { v } else { -v };
            direction += color[j];
        }
        den += total;
        den2 += direction.abs();
    }
    out[12] = (raw / ALONG as f32).ln_1p();
    out[13] = front / (raw + 128.);
    out[14] = den2 / (den + 128.);
    let mass = relative.iter().sum::<f32>();
    out[15] = mass;
    for j in 0..STEPS {
        out[16 + 6 * j..22 + 6 * j].copy_from_slice(&[
            contrast[j].ln_1p(),
            relative[j],
            squared[j] * 10.,
            slope_sum[j].abs(),
            agreement[j],
            peak[j],
        ]);
    }
    out
}
fn good(b: Xyxy) -> bool {
    b.width() >= 2. && b.height() >= 2. && b.to_array().iter().all(|x| x.is_finite())
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;

    use super::{STEPS, Tap, bilinear_interleaved};
    use crate::decode::silu8_fma;

    // Interpolate the top and bottom RGB pairs in the two halves of a YMM
    // register. Keep the scalar multiply/add order, including x before y.
    #[target_feature(enable = "avx2")]
    pub(super) fn rgb_row_avx2(
        taps: &[Tap; STEPS + 1],
        along: Tap,
        axis: usize,
        origin: usize,
        data: &[u8],
    ) -> [[f32; 3]; STEPS + 1] {
        std::array::from_fn(|j| {
            let (x, y) = if axis == 0 { (taps[j], along) } else { (along, taps[j]) };
            let top = y.index + x.index - origin;
            let bottom = y.next + x.index - origin;
            // Each load includes a neighboring pixel and two unused bytes.
            // At the right edge the neighbor has zero weight. At the end
            // of the buffer fall back to the exact three-byte reads.
            let (Some(a), Some(b)) = (data[top..].first_chunk::<8>(), data[bottom..].first_chunk::<8>())
            else {
                return bilinear_interleaved(x, y, origin, data);
            };
            let a = _mm_cvtsi64_si128(i64::from_le_bytes(*a));
            let b = _mm_cvtsi64_si128(i64::from_le_bytes(*b));
            // Widen [top RGB_, bottom RGB_]. The fourth lane of each half is ignored.
            let widen = |a, b| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_unpacklo_epi32(a, b)));
            let left = widen(a, b);
            let right = widen(_mm_srli_si128::<3>(a), _mm_srli_si128::<3>(b));
            let rows = _mm256_add_ps(
                _mm256_mul_ps(_mm256_set1_ps(1. - x.fraction), left),
                _mm256_mul_ps(_mm256_set1_ps(x.fraction), right),
            );
            let rgb = _mm_add_ps(
                _mm_mul_ps(_mm_set1_ps(1. - y.fraction), _mm256_castps256_ps128(rows)),
                _mm_mul_ps(_mm_set1_ps(y.fraction), _mm256_extractf128_ps::<1>(rows)),
            );
            // SAFETY: __m128 contains four f32 lanes, all bit patterns valid.
            let [r, g, b, _]: [f32; 4] = unsafe { std::mem::transmute(rgb) };
            [r, g, b]
        })
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn load_i8x8_as_f32(ptr: *const i8) -> __m256 {
        let v8 = unsafe { _mm_loadl_epi64(ptr.cast::<__m128i>()) };
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v8))
    }

    /// AVX2+FMA `4 × WIDTH × OUTPUT` `i8 -> f32` GEMM + scale/bias + SiLU for `OUTPUT` divisible by 24.
    /// Tiles 24 output columns across all 4 sides simultaneously (12 YMM accumulators, zero stack spills,
    /// widening each `i8` weight once across all 4 sides).
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn project_avx2_fma<const WIDTH: usize, const OUTPUT: usize>(
        x: &[[f32; WIDTH]; 4],
        matrix: &[[i8; OUTPUT]; WIDTH],
        scale: &[f32; OUTPUT],
        bias: &[f32; OUTPUT],
    ) -> [[f32; OUTPUT]; 4] {
        debug_assert!(OUTPUT.is_multiple_of(24));
        let mut y = [[0f32; OUTPUT]; 4];
        let mut j0 = 0usize;
        while j0 < OUTPUT {
            let mut accs = [[_mm256_setzero_ps(); 3]; 4];
            for (k, row) in matrix.iter().enumerate() {
                let rp = unsafe { row.as_ptr().add(j0) };
                let ws = [unsafe { load_i8x8_as_f32(rp) }, unsafe { load_i8x8_as_f32(rp.add(8)) }, unsafe {
                    load_i8x8_as_f32(rp.add(16))
                }];
                for side in 0..4 {
                    let xv = _mm256_set1_ps(x[side][k]);
                    for t in 0..3 {
                        accs[side][t] = _mm256_fmadd_ps(xv, ws[t], accs[side][t]);
                    }
                }
            }
            #[inline]
            #[target_feature(enable = "avx2")]
            unsafe fn load3(p: *const f32) -> [__m256; 3] {
                unsafe { [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(p.add(16))] }
            }
            let (sc, bi) = unsafe { (load3(scale.as_ptr().add(j0)), load3(bias.as_ptr().add(j0))) };
            for (side, cols) in accs.into_iter().enumerate() {
                let dst = unsafe { y[side].as_mut_ptr().add(j0) };
                for (t, acc) in cols.into_iter().enumerate() {
                    let act = unsafe { silu8_fma(_mm256_fmadd_ps(acc, sc[t], bi[t])) };
                    unsafe { _mm256_storeu_ps(dst.add(t * 8), act) };
                }
            }
            j0 += 24;
        }
        y
    }
}

// One read and conversion per coefficient for all four sides (scalar fallback & reference).
fn project_scalar<const WIDTH: usize, const OUTPUT: usize>(
    x: &[[f32; WIDTH]; 4],
    matrix: &[[i8; OUTPUT]; WIDTH],
    scale: &[f32; OUTPUT],
    bias: &[f32; OUTPUT],
) -> [[f32; OUTPUT]; 4] {
    let mut y = [[0f32; OUTPUT]; 4];
    for (k, row) in matrix.iter().enumerate() {
        for (j, &q) in row.iter().enumerate() {
            let w = f32::from(q);
            for i in 0..4 {
                y[i][j] += x[i][k] * w;
            }
        }
    }
    y.map(|row| {
        std::array::from_fn(|j| {
            let a = row[j] * scale[j] + bias[j];
            a / (1.0 + (-a).exp())
        })
    })
}

fn project<const WIDTH: usize, const OUTPUT: usize>(
    x: &[[f32; WIDTH]; 4],
    matrix: &[[i8; OUTPUT]; WIDTH],
    scale: &[f32; OUTPUT],
    bias: &[f32; OUTPUT],
) -> [[f32; OUTPUT]; 4] {
    #[cfg(target_arch = "x86_64")]
    if OUTPUT.is_multiple_of(24)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: `OUTPUT` is a multiple of 24 and AVX2+FMA were checked above.
        return unsafe { simd::project_avx2_fma(x, matrix, scale, bias) };
    }
    project_scalar(x, matrix, scale, bias)
}

// The second layer sees this side, its opposite and the mean of the two
// perpendicular sides. All four predictions see the same initial box.
fn shifts(img: &Canvas<'_>, d: &Detection, i: usize, params: EdgeParams<'_>) -> [f32; 4] {
    let x = std::array::from_fn(|side| {
        let mut x = features(img, d, side, i);
        for j in 0..COLS {
            x[j] = ((x[j] - params.center[j]) * params.gain[j]).clamp(-4., 4.);
        }
        x
    });
    let first = project(&x, params.side, params.side_scale, params.side_bias);
    let linked = std::array::from_fn(|side| {
        let mut row = [0.; 144];
        row[..48].copy_from_slice(&first[side]);
        row[48..96].copy_from_slice(&first[side ^ 2]);
        for (j, val) in row[96..].iter_mut().enumerate() {
            *val = (first[side ^ 1][j] + first[side ^ 3][j]) * 0.5;
        }
        row
    });
    project(&linked, params.box_w, params.box_scale, params.box_bias).map(|h| {
        let pred = h.iter().zip(params.out).fold(params.offset, |sum, (v, w)| sum + v * w);
        pred.clamp(-2., 2.) * (0.75 / 20.)
    })
}
