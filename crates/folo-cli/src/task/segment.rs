//! Instance segmentation: boxes with a mask each (`folo_vision::segment`).

use std::path::Path;

use folo_core::rng::Rng;
use folo_data::Image;
use folo_data::dataset::seg::{BitMask, LoadedSeg, open_seg};
use folo_nn::io::{CustomMetadata, FoloFile, Purpose};
use folo_vision::export::onnx::{DynamicAxes, OnnxExport, OnnxOptions};
use folo_vision::segment::{FoloSegmentModel, NUM_PROTOS, SegDetection, SegPredictConfig, SegReport, TASK};
use folo_vision::{Detector, InputSize, NmsConfig};
use serde_json::{Value, json};

use super::heads::{self, HeadTask, Names, measured};
use super::{Evaluation, FindTask, Measured, Task, draw};
use crate::cli::TrainArgs;
use crate::draw::{annotate, class_color};
use crate::output::{CliError, Out};

pub(super) struct Segment;

impl Task for Segment {
    const NAME: &'static str = TASK;
    type Model = FoloSegmentModel;

    fn load(file: &FoloFile, purpose: Purpose) -> folo_vision::Result<Self::Model> {
        FoloSegmentModel::from_file(file, purpose)
    }

    fn fuse(model: &mut Self::Model) -> folo_vision::Result<()> {
        model.fuse()
    }

    fn evaluate(model: &Self::Model, on: &Evaluation<'_>) -> Result<Measured, CliError> {
        heads::evaluate::<Self>(model, on)
    }

    fn to_onnx(
        model: &Self::Model,
        opts: &OnnxOptions,
        axes: DynamicAxes,
    ) -> folo_vision::Result<OnnxExport> {
        model.to_onnx_with_axes(opts, axes)
    }
}

impl FindTask for Segment {
    type Found = SegDetection;

    fn train(args: &TrainArgs, out: Out) -> Result<(), CliError> {
        heads::train::<Self>(args, out)
    }

    fn predict(
        model: &Self::Model,
        images: &[Image],
        size: InputSize,
        nms: &NmsConfig,
    ) -> folo_vision::Result<Vec<Vec<SegDetection>>> {
        model.predict(images, size, &SegPredictConfig { nms: nms.clone(), ..Default::default() })
    }

    fn label(found: &SegDetection) -> (u32, f32) {
        (found.detection.class, found.detection.score)
    }

    fn place(found: &SegDetection) -> Value {
        let b = found.detection.bbox;
        json!({ "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2, "mask": rle(&found.mask) })
    }

    fn draw(_: &Self::Model, canvas: &mut Image, found: &[SegDetection]) {
        // The best object is drawn last, on top.
        for f in found.iter().rev() {
            draw::mask(canvas, &f.mask, class_color(f.detection.class));
        }
        annotate(canvas, &found.iter().map(|f| f.detection).collect::<Vec<_>>());
    }
}

impl HeadTask for Segment {
    fn open(path: &Path) -> folo_data::Result<LoadedSeg> {
        open_seg(path)
    }

    fn attach(
        detector: Detector,
        (): &(),
        source: Option<&FoloSegmentModel>,
        rng: &mut Rng,
    ) -> folo_vision::Result<FoloSegmentModel> {
        let protos = source.map_or(NUM_PROTOS, FoloSegmentModel::num_protos);
        FoloSegmentModel::from_detector(detector, protos, rng)
    }

    fn metadata(model: &FoloSegmentModel) -> folo_vision::Result<CustomMetadata> {
        model.metadata()
    }

    fn measured(report: SegReport) -> Measured {
        const NAMES: Names =
            Names { key: "masks", fitness: "masks.map50_95", columns: ["mask mAP50", "mask mAP50-95"] };
        measured(&NAMES, &report.boxes, &report.masks, &report.unreadable)
    }
}

/// A mask as COCO's uncompressed RLE, with its number of pixels: `counts` are the lengths of the runs of unset and set
/// pixels in turn, down each column and from left to right, starting with the unset ones.
fn rle(mask: &BitMask) -> Value {
    let (w, h) = (mask.width(), mask.height());
    let mut counts = Vec::new();
    let mut run = w * h;
    if let Some([left, top, right, bottom]) = mask.bounds() {
        run = left * h;
        let mut set = false;
        for x in left..right {
            for y in 0..h {
                // Outside the bounds no pixel is set.
                let here = (top..bottom).contains(&y) && mask.get(x, y);
                if here != set {
                    counts.push(std::mem::take(&mut run));
                    set = here;
                }
                run += 1;
            }
        }
        if set {
            counts.push(std::mem::take(&mut run));
        }
        run += (w - right) * h;
    }
    if run > 0 {
        counts.push(run);
    }
    json!({ "area": mask.count(), "size": [h, w], "counts": counts })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mask that `counts` describe, row by row.
    fn decode(rle: &Value) -> Vec<Vec<bool>> {
        let [h, w] = [0, 1].map(|i| rle["size"][i].as_u64().unwrap() as usize);
        let mut rows = vec![vec![false; w]; h];
        let runs = rle["counts"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize);
        let pixels: Vec<bool> = runs.enumerate().flat_map(|(i, n)| vec![i % 2 == 1; n]).collect();
        assert_eq!(pixels.len(), w * h, "the counts cover the image");
        for (i, set) in pixels.into_iter().enumerate() {
            rows[i % h][i / h] = set;
        }
        rows
    }

    #[test]
    fn rle_counts_go_down_the_columns_and_start_with_unset_pixels() {
        let mut m = BitMask::new(4, 3);
        m.fill_span(1, 1, 3);
        m.fill_span(2, 1, 2);
        assert_eq!(rle(&m), json!({ "area": 3, "size": [3, 4], "counts": [4, 2, 1, 1, 4] }));
        assert_eq!(rle(&BitMask::new(2, 2)), json!({ "area": 0, "size": [2, 2], "counts": [4] }));
        let mut full = BitMask::new(2, 2);
        (0..2).for_each(|y| full.fill_span(y, 0, 2));
        assert_eq!(rle(&full), json!({ "area": 4, "size": [2, 2], "counts": [0, 4] }));
    }

    #[test]
    fn rle_gives_back_the_mask() {
        // Shapes that touch no border, one border, and opposite borders, with holes.
        for spans in [vec![(2, 3, 9), (4, 5, 6)], vec![(0, 0, 4), (6, 0, 1)], vec![(0, 0, 12), (3, 11, 12)]] {
            let mut m = BitMask::new(12, 7);
            spans.into_iter().for_each(|(y, x0, x1)| m.fill_span(y, x0, x1));
            for (y, row) in decode(&rle(&m)).into_iter().enumerate() {
                assert_eq!(row, (0..12).map(|x| m.get(x, y)).collect::<Vec<_>>(), "row {y}");
            }
        }
    }
}
