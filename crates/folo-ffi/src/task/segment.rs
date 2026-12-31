//! Segmentation models: boxes with masks, each cut to the window that holds its pixels.

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_data::dataset::seg::BitMask;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::Result;
use folo_vision::segment::{self, SegDetection, SegOutput, SegPredictConfig};
use rayon::prelude::*;
use serde_json::json;

use super::{About, BoxSettings, RESULT_BYTES, Source, TaskHandle, TaskNet};
use crate::error::{FfiError, FfiResult};
use crate::options::TaskOptions;
use crate::results::{BOX_BYTES, Json, write_box};
use crate::types::{
    FoloDetection, FoloMask, FoloMaskFormat, FoloSegmentModel, FoloSegmentResult, HandleTable, StagedMasks,
    alloc_segment_result,
};

/// Bytes reserved for the JSON of one mask window.
const MASK_BYTES: usize = 64;

pub(crate) type SegmentHandle = TaskHandle<segment::FoloSegmentModel>;
pub(crate) static SEGMENT_MODELS: HandleTable<SegmentHandle, FoloSegmentModel> =
    HandleTable::new("segmentation model");

impl TaskNet for segment::FoloSegmentModel {
    const TASK: &'static str = segment::TASK;
    type Output = SegOutput;
    type Found = SegDetection;
    type Settings = SegPredictConfig;

    fn read(file: &FoloFile) -> Result<Self> {
        Self::from_file(file, Purpose::Inference)
    }

    fn fuse(&mut self) -> Result<()> {
        segment::FoloSegmentModel::fuse(self)
    }

    fn about(&self) -> Result<About> {
        Ok(About::on_detector(&self.detector, Self::TASK))
    }

    fn is_fused(&self) -> bool {
        self.detector.is_fused()
    }

    fn forward(&self, input: &Tensor) -> Result<SegOutput> {
        segment::FoloSegmentModel::forward(self, input)
    }

    fn finish(
        &self,
        out: SegOutput,
        lb: Letterbox,
        cfg: &SegPredictConfig,
    ) -> Result<Vec<Vec<SegDetection>>> {
        segment::postprocess(&out, &[lb], cfg)
    }
}

pub(crate) fn segment_info_json(handle: &SegmentHandle) -> FfiResult<String> {
    handle.info_json(|m| json!({ "num_protos": m.num_protos() }))
}

/// Writes the window of `mask` that starts at `[left, top]`, rows of `stride` bytes.
fn write_mask(mask: &BitMask, [left, top]: [usize; 2], width: usize, format: FoloMaskFormat, out: &mut [u8]) {
    let stride = match format {
        FoloMaskFormat::Bits => width.div_ceil(8),
        FoloMaskFormat::Bytes => width,
    };
    for (y, row) in (top..).zip(out.chunks_exact_mut(stride)) {
        let set = |x: usize| x < width && mask.get(left + x, y);
        match format {
            FoloMaskFormat::Bits => {
                for (i, byte) in row.iter_mut().enumerate() {
                    *byte = (0..8).fold(0, |b, bit| b << 1 | u8::from(set(8 * i + bit)));
                }
            }
            FoloMaskFormat::Bytes => {
                for (x, byte) in row.iter_mut().enumerate() {
                    *byte = if set(x) { 255 } else { 0 };
                }
            }
        }
    }
}

/// Packs the masks into one buffer.
fn stage_masks(objects: &[SegDetection], format: FoloMaskFormat) -> FfiResult<StagedMasks> {
    let too_large = || {
        FfiError::invalid_config(
            "the masks of this image do not fit in memory; lower max_det, raise conf, or use mask_format bits",
        )
    };
    let windows: Vec<_> = objects.par_iter().map(|d| (d.mask.bounds(), d.mask.count())).collect();
    let (mut masks, mut offsets, mut total) = (Vec::new(), Vec::new(), 0usize);
    for &(bounds, area) in &windows {
        let [x0, y0, x1, y1] = bounds.unwrap_or_default();
        let (width, height) = (x1 - x0, y1 - y0);
        let stride_bytes = match format {
            FoloMaskFormat::Bits => width.div_ceil(8),
            FoloMaskFormat::Bytes => width,
        };
        offsets.push(total);
        total = stride_bytes.checked_mul(height).and_then(|n| total.checked_add(n)).ok_or_else(too_large)?;
        let [x, y, width, height] = [x0, y0, width, height].map(|v| v as u32);
        masks.push(FoloMask { x, y, width, height, stride_bytes, area, data: std::ptr::null() });
    }
    let mut data = Vec::new();
    data.try_reserve_exact(total).map_err(|_| too_large())?;
    data.resize(total, 0);

    let mut rest = &mut data[..];
    let mut jobs = Vec::with_capacity(objects.len());
    for (d, m) in objects.iter().zip(&masks).filter(|(_, m)| m.width > 0) {
        let (own, tail) = std::mem::take(&mut rest).split_at_mut(m.stride_bytes * m.height as usize);
        jobs.push((&d.mask, [m.x as usize, m.y as usize], m.width as usize, own));
        rest = tail;
    }
    jobs.into_par_iter().for_each(|(mask, at, width, out)| write_mask(mask, at, width, format, out));
    Ok(StagedMasks { format, masks, offsets, data })
}

/// Predicts one image. The result JSON has each mask's window and size, and its outlines if asked for.
pub(crate) fn predict_segment(
    handle: &SegmentHandle,
    source: Source<'_>,
    opts: &TaskOptions,
) -> FfiResult<*mut FoloSegmentResult> {
    let cfg = opts.segment()?;
    let format = opts.mask_format.unwrap_or(FoloMaskFormat::Bits);
    handle.predict(source, opts.call(), &cfg, |_, mut found| {
        let start = std::time::Instant::now();
        let ([width, height], objects) = (found.size, &found.objects);
        let staged = stage_masks(objects, format)?;
        let t = &found.timing;
        let packing = start.elapsed().as_secs_f64() * 1e3;
        found.timing = folo_vision::Timing::new(t.preprocess_ms, t.inference_ms, t.postprocess_ms + packing);

        let object_bytes = BOX_BYTES + MASK_BYTES;
        let mut out = Json::with_capacity(RESULT_BYTES + objects.len() * object_bytes);
        out.field("{\"image\":", &json!({ "width": width, "height": height }))?;
        out.text(",\"boxes\":[");
        out.list(objects.iter().zip(&staged.masks), |out, (d, m)| {
            write_box(out, &d.detection, &handle.about.classes)?;
            out.field(",\"mask\":{\"x\":", &m.x)?;
            out.field(",\"y\":", &m.y)?;
            out.field(",\"width\":", &m.width)?;
            out.field(",\"height\":", &m.height)?;
            out.field(",\"area\":", &m.area)?;
            out.text("}");
            if let Some(polygons) = &d.polygons {
                out.field(",\"polygons\":", polygons)?;
            }
            out.text("}");
            Ok(())
        })?;
        out.text("]");
        let settings = BoxSettings::new(found.imgsz, &cfg.nms, Some(cfg.mask_threshold));
        let json = handle.close(out, &found.timing, &settings)?;
        let detections = objects.iter().map(|d| FoloDetection::from(&d.detection)).collect();
        Ok(alloc_segment_result(found.size, detections, staged, found.timing, json))
    })
}

#[cfg(test)]
mod tests {
    use folo_vision::{Detection, Xyxy};

    use super::*;

    fn object(mask: BitMask) -> SegDetection {
        let detection = Detection { bbox: Xyxy::new(0.0, 0.0, 1.0, 1.0), score: 0.5, class: 0 };
        SegDetection { detection, mask, probs: None, polygons: None }
    }

    #[test]
    fn masks_are_cut_to_their_pixels_and_packed_one_after_the_other() {
        // Windows that start inside a byte and a word, end on and off a byte, and one mask without pixels.
        let mut masks = [(70, 9), (130, 5), (16, 2), (40, 3)].map(|(w, h)| BitMask::new(w, h));
        for (y, from, to) in [(2, 5, 9), (3, 60, 70), (6, 63, 65)] {
            masks[0].fill_span(y, from, to);
        }
        masks[1].fill_span(4, 64, 72);
        masks[2].fill_span(0, 0, 16);
        masks[2].fill_span(1, 3, 4);
        let objects = masks.map(object);
        for format in [FoloMaskFormat::Bits, FoloMaskFormat::Bytes] {
            let staged = stage_masks(&objects, format).unwrap();
            let window = |i: usize| {
                let m: &FoloMask = &staged.masks[i];
                [m.x, m.y, m.width, m.height, m.area as u32]
            };
            assert_eq!(
                [0, 1, 2, 3].map(window),
                [[5, 2, 65, 5, 16], [64, 4, 8, 1, 8], [0, 0, 16, 2, 17], [0; 5]]
            );
            let mut end = 0;
            for ((object, m), &offset) in objects.iter().zip(&staged.masks).zip(&staged.offsets) {
                assert_eq!(offset, end);
                end += m.stride_bytes * m.height as usize;
                let data = &staged.data[offset..end];
                for (y, row) in data.chunks_exact(m.stride_bytes.max(1)).enumerate() {
                    for x in 0..m.stride_bytes * if format == FoloMaskFormat::Bits { 8 } else { 1 } {
                        let set = x < m.width as usize && object.mask.get(m.x as usize + x, m.y as usize + y);
                        match format {
                            FoloMaskFormat::Bits => assert_eq!(row[x / 8] >> (7 - x % 8) & 1 == 1, set),
                            FoloMaskFormat::Bytes => assert_eq!(row[x], if set { 255 } else { 0 }),
                        }
                    }
                }
            }
            assert_eq!(end, staged.data.len());
        }
        let none = stage_masks(&[], FoloMaskFormat::Bits).unwrap();
        assert!(none.masks.is_empty() && none.data.is_empty());
    }
}
