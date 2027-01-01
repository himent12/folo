//! Oriented-box detectors: boxes with an angle.

use std::mem::replace;

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_data::dataset::obb::unletterbox;
use folo_nn::io::{FoloFile, Purpose};
use folo_vision::Result;
use folo_vision::model::HeadMode;
use folo_vision::obb::{self, ObbDetection, ObbNmsConfig, ObbOutput, obb_nms};
use serde::Serialize;
use serde_json::json;

use super::{About, RESULT_BYTES, Source, TaskHandle, TaskNet};
use crate::error::FfiResult;
use crate::options::ObbOptions;
use crate::results::{Json, write_class};
use crate::types::{FoloObbModel, FoloObbResult, HandleTable, alloc_obb_result};

/// Bytes reserved for the JSON of one oriented box.
const OBB_BYTES: usize = 288;

pub(crate) type ObbHandle = TaskHandle<obb::FoloObbModel>;
pub(crate) static OBB_MODELS: HandleTable<ObbHandle, FoloObbModel> = HandleTable::new("oriented-box model");

pub(crate) struct ObbSettings {
    nms: ObbNmsConfig,
    /// Look only for these classes.
    classes: Option<Vec<u32>>,
}

impl TaskNet for obb::FoloObbModel {
    const TASK: &'static str = "obb";
    type Output = ObbOutput;
    type Found = ObbDetection;
    type Settings = ObbSettings;

    fn read(file: &FoloFile) -> Result<Self> {
        Ok(Self::from_file(file, Purpose::Inference)?)
    }

    fn about(&self) -> Result<About> {
        Ok(About {
            arch: self.arch(),
            classes: self.classes().to_vec(),
            imgsz: self.imgsz(),
            in_channels: self.config()?.in_channels,
        })
    }

    fn is_fused(&self) -> bool {
        obb::FoloObbModel::is_fused(self)
    }

    fn fuse(&mut self) -> Result<()> {
        Ok(obb::FoloObbModel::fuse(self)?)
    }

    fn forward(&self, input: &Tensor) -> Result<ObbOutput> {
        Ok(obb::FoloObbModel::forward(self, input)?)
    }

    fn finish(
        &self,
        out: ObbOutput,
        lb: Letterbox,
        settings: &ObbSettings,
    ) -> Result<Vec<Vec<ObbDetection>>> {
        let mut images = detections(out, settings)?;
        for found in &mut images {
            found.retain_mut(|d| unletterbox(&d.bbox, &lb).map(|b| d.bbox = b).is_some());
        }
        Ok(images)
    }
}

/// [`ObbOutput::detections`] of the wanted classes alone. Those of other classes neither suppress one of these nor count
/// towards `max_det`.
fn detections(
    mut out: ObbOutput,
    ObbSettings { nms, classes }: &ObbSettings,
) -> Result<Vec<Vec<ObbDetection>>> {
    let Some(classes) = classes else { return out.detections(nms) };
    // Read as an NMS-free output without a limit, it gives every candidate, best first.
    let head = replace(&mut out.mode, HeadMode::O2o);
    let mut images = out.detections(&ObbNmsConfig { max_det: usize::MAX, ..*nms })?;
    for found in &mut images {
        found.retain(|d| classes.binary_search(&d.class).is_ok());
        match head {
            HeadMode::O2m => *found = obb_nms(found, nms),
            HeadMode::O2o => found.truncate(nms.max_det),
        }
    }
    Ok(images)
}

/// The settings in use, as results report them.
#[derive(Serialize)]
struct Effective<'a> {
    imgsz: u32,
    rect: bool,
    conf: f32,
    iou: f32,
    max_det: usize,
    agnostic_nms: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    classes: &'a Option<Vec<u32>>,
}

pub(crate) fn obb_info_json(handle: &ObbHandle) -> FfiResult<String> {
    handle.info_json(|m| json!({ "head_mode": m.head_mode().as_str(), "has_o2o": m.has_o2o() }))
}

/// Detects the oriented boxes of one image. A corner of the result JSON is `[x, y]`.
pub(crate) fn predict_obb(
    handle: &ObbHandle,
    source: Source<'_>,
    opts: &ObbOptions,
) -> FfiResult<*mut FoloObbResult> {
    let (nms, classes) = opts.resolve(&handle.about.classes)?;
    let settings = ObbSettings { nms, classes };
    handle.predict(source, opts.call(), &settings, |_, found| {
        let ([width, height], objects) = (found.size, &found.objects);
        let mut out = Json::with_capacity(RESULT_BYTES + objects.len() * OBB_BYTES);
        out.field("{\"image\":", &json!({ "width": width, "height": height }))?;
        out.text(",\"boxes\":[");
        out.list(objects, |out, d| {
            write_class(out, d.class, d.score, &handle.about.classes)?;
            out.field(",\"cx\":", &d.bbox.cx)?;
            out.field(",\"cy\":", &d.bbox.cy)?;
            out.field(",\"w\":", &d.bbox.w)?;
            out.field(",\"h\":", &d.bbox.h)?;
            out.field(",\"angle\":", &d.bbox.angle)?;
            out.field(",\"corners\":", &d.bbox.corners())?;
            out.text("}");
            Ok(())
        })?;
        out.text("]");
        let effective = Effective {
            imgsz: found.input.imgsz,
            rect: found.input.rect,
            conf: nms.conf,
            iou: nms.iou,
            max_det: nms.max_det,
            agnostic_nms: nms.agnostic,
            classes: &settings.classes,
        };
        let json = handle.close(out, &found.timing, &effective)?;
        Ok(alloc_obb_result(found.size, objects, found.timing, json))
    })
}
