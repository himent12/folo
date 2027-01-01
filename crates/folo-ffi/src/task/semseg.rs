//! Semantic segmentation models: the class of every pixel, and how much of the image each class covers.

use std::cmp::Reverse;

use folo_core::{DType, Device, Tensor};
use folo_data::Letterbox;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::Result;
use folo_vision::semseg::{self, ClassMask, FoloSemSegModel, class_masks};
use rayon::prelude::*;
use serde_json::json;

use super::{About, RESULT_BYTES, Source, TaskHandle, TaskNet, all_finite, c_name};
use crate::error::FfiResult;
use crate::options::MapOptions;
use crate::results::Json;
use crate::types::{FoloSemsegModel, FoloSemsegResult, HandleTable, alloc_semseg_result};

/// Bytes reserved for the JSON of one class.
const CLASS_BYTES: usize = 96;

pub(crate) type SemsegHandle = TaskHandle<FoloSemSegModel>;
pub(crate) static SEMSEG_MODELS: HandleTable<SemsegHandle, FoloSemsegModel> =
    HandleTable::new("semantic segmentation model");

/// The class of every pixel, row by row, and the size of the classes that have any: the largest first, equal ones by
/// id.
pub(crate) struct ClassMap {
    map: Vec<u8>,
    pixels: Vec<(u32, u64)>,
}

impl ClassMap {
    fn new(mask: ClassMask) -> Self {
        let map = mask.into_data();
        let count = |mut pixels: [u64; 256], part: &[u8]| {
            part.iter().for_each(|&class| pixels[usize::from(class)] += 1);
            pixels
        };
        let pixels = map
            .par_chunks(1 << 16)
            .fold(|| [0; 256], count)
            .reduce(|| [0; 256], |a, b| std::array::from_fn(|class| a[class] + b[class]));
        let mut pixels: Vec<_> = (0..).zip(pixels).filter(|&(_, n)| n > 0).collect();
        pixels.sort_by_key(|&(_, n)| Reverse(n));
        ClassMap { map, pixels }
    }
}

impl TaskNet for FoloSemSegModel {
    const TASK: &'static str = semseg::TASK;
    type Output = Tensor;
    type Found = ClassMap;
    type Settings = ();

    fn read(file: &FoloFile) -> Result<Self> {
        Self::from_file(file, Purpose::Inference)
    }

    fn about(&self) -> Result<About> {
        Ok(About::on_detector(&self.detector, Self::TASK))
    }

    fn is_fused(&self) -> bool {
        FoloSemSegModel::is_fused(self)
    }

    fn fuse(&mut self) -> Result<()> {
        FoloSemSegModel::fuse(self)
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        FoloSemSegModel::forward(self, input)
    }

    /// Finds nothing if the scores are not finite numbers. Those pixels would get class 0.
    fn finish(&self, scores: Tensor, letterbox: Letterbox, (): &()) -> Result<Vec<Vec<ClassMap>>> {
        let downloaded = !scores.device().is_cpu();
        let host = scores.to_dtype(DType::F32)?.to_device(Device::Cpu)?;
        drop(scores);
        let finite = host.with_f32_slice(all_finite)?;
        let masks = if finite { class_masks(&host, &[letterbox])? } else { Vec::new() };
        if downloaded {
            // Freed here. Otherwise it would go to the buffer cache, which nothing takes it from again.
            drop(host.try_into_unique_cpu_f32());
        }
        Ok(vec![masks.into_iter().map(ClassMap::new).collect()])
    }
}

pub(crate) fn semseg_info_json(handle: &SemsegHandle) -> FfiResult<String> {
    handle.info_json(|m| json!({ "ignore_index": m.ignore_index() }))
}

/// Gives every pixel of one image a class. The result JSON lists the classes in it.
pub(crate) fn predict_semseg(
    handle: &SemsegHandle,
    source: Source<'_>,
    opts: &MapOptions,
) -> FfiResult<*mut FoloSemsegResult> {
    let classes = &handle.about.classes;
    handle.predict(source, opts.call(), &(), |_, mut found| {
        let [width, height] = found.size;
        let ClassMap { map, pixels } = found.objects.pop().ok_or_else(|| handle.not_finite("scores"))?;
        let mut out = Json::with_capacity(RESULT_BYTES + pixels.len() * CLASS_BYTES);
        out.field("{\"image\":", &json!({ "width": width, "height": height }))?;
        out.text(",\"classes\":[");
        let mut shares = Vec::with_capacity(pixels.len());
        out.list(pixels, |out, (id, pixels)| {
            let name = &classes[id as usize];
            let fraction = pixels as f64 / map.len() as f64;
            out.field("{\"class\":", &id)?;
            out.field(",\"name\":", name)?;
            out.field(",\"pixels\":", &pixels)?;
            out.field(",\"fraction\":", &fraction)?;
            out.text("}");
            shares.push((id, pixels, fraction, c_name(name)?));
            Ok(())
        })?;
        out.text("]");
        let json = handle.close(
            out,
            &found.timing,
            &json!({ "imgsz": found.input.imgsz, "rect": found.input.rect }),
        )?;
        Ok(alloc_semseg_result(found.size, map, shares, found.timing, json))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_counted_and_the_largest_comes_first() {
        // More than one chunk. Classes 3 and 200 have the same size.
        let size = 90_000;
        let class = |i: usize| match i % 9 {
            0 => 200,
            4 => 3,
            _ => 7,
        };
        let map: Vec<u8> = (0..size).map(class).collect();
        let counted = ClassMap::new(ClassMask::from_raw(300, 300, map.clone()).unwrap());
        assert_eq!(counted.pixels, [(7, 70_000), (3, 10_000), (200, 10_000)]);
        assert_eq!(counted.map, map);
    }
}
