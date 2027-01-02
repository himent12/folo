//! Depth models: how far away every pixel is.

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_vision::Result;
use folo_vision::depth;
use rayon::prelude::*;
use serde_json::json;

use super::{About, Source, TaskHandle, TaskNet, begin_json, task_net_io};
use crate::error::FfiResult;
use crate::options::MapOptions;
use crate::types::{FoloDepthModel, FoloDepthResult, HandleTable, alloc_depth_result};

pub(crate) type DepthHandle = TaskHandle<depth::FoloDepthModel>;
pub(crate) static DEPTH_MODELS: HandleTable<DepthHandle, FoloDepthModel> = HandleTable::new("depth model");

/// The depth of every pixel of an image, row by row, with the nearest, the farthest and the mean depth.
pub(crate) struct Depths {
    pub(crate) map: Vec<f32>,
    pub(crate) min: f32,
    pub(crate) max: f32,
    pub(crate) mean: f32,
}

impl Depths {
    fn new(map: Vec<f32>) -> Self {
        let part = |depths: &[f32]| {
            let add =
                |(min, max, sum): (f32, f32, f64), &d: &f32| (min.min(d), max.max(d), sum + f64::from(d));
            depths.iter().fold((f32::INFINITY, f32::NEG_INFINITY, 0.0), add)
        };
        // Added in the order of the image, so that the mean does not depend on which thread is done first.
        let parts: Vec<_> = map.par_chunks(1 << 14).map(part).collect();
        let (min, max, sum) = parts
            .into_iter()
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2))
            .expect("an image has pixels");
        let mean = (sum / map.len() as f64) as f32;
        Depths { map, min, max, mean }
    }
}

impl TaskNet for depth::FoloDepthModel {
    const TASK: &'static str = depth::TASK;
    type Output = Tensor;
    type Found = Depths;
    type Settings = ();
    task_net_io!(is_fused: |s| Self::is_fused(s), forward: forward);

    /// Without the classes of the detector that the network is built on.
    fn about(&self) -> Result<About> {
        Ok(About { classes: Vec::new(), ..About::on_detector(self.detector(), Self::TASK) })
    }

    /// Finds nothing if the depths are not finite numbers.
    fn finish(&self, depths: Tensor, letterbox: Letterbox, (): &()) -> Result<Vec<Vec<Depths>>> {
        let maps = depth::depth_maps(&depths, &[letterbox])?;
        let found = maps.into_iter().map(|map| Depths::new(map.data));
        // One depth that is not finite makes the sum, and so the mean, not finite.
        Ok(vec![found.filter(|depths| depths.mean.is_finite()).collect()])
    }
}

pub(crate) fn depth_info_json(handle: &DepthHandle) -> FfiResult<String> {
    handle.info_json(|m| {
        let depth::DepthRange { min_depth, max_depth } = m.range();
        json!({ "min_depth": min_depth, "max_depth": max_depth })
    })
}

/// Measures the depth of every pixel of one image. The result JSON has the nearest, the farthest and the mean depth.
pub(crate) fn predict_depth(
    handle: &DepthHandle,
    source: Source<'_>,
    opts: &MapOptions,
) -> FfiResult<*mut FoloDepthResult> {
    handle.predict(source, opts.call(), &(), |_, mut found| {
        let depths = found.objects.pop().ok_or_else(|| handle.not_finite("depths"))?;
        let mut out = begin_json(found.size, 0)?;
        out.field(",\"depth\":{\"min\":", &depths.min)?;
        out.field(",\"max\":", &depths.max)?;
        out.field(",\"mean\":", &depths.mean)?;
        out.text("}");
        let json = handle.close(
            out,
            &found.timing,
            &json!({ "imgsz": found.input.imgsz, "rect": found.input.rect }),
        )?;
        Ok(alloc_depth_result(found.size, depths, found.timing, json))
    })
}
