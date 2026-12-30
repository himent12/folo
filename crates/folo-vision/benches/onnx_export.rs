//! ONNX export of fused folo-s and folo2-s models with random weights, in memory. Run with
//! `cargo bench -p folo-vision --bench onnx_export`.

mod common;

use common::bench_med_p90_min as bench;
use folo_vision::export::onnx::{OnnxOptions, export_detector};
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, FoloModel, ModelConfig};

fn main() {
    let mut v1 = FoloModel::new(ModelConfig::new("s", 80).expect("config")).expect("model");
    v1.fuse().expect("fuse");
    let mut v2 = FoloV2Model::new(FoloV2Config::new("s", 80).expect("config")).expect("model");
    v2.fuse().expect("fuse");
    for (name, model) in [("folo-s", Detector::from(v1)), ("folo2-s", Detector::from(v2))] {
        for half in [false, true] {
            let opts = OnnxOptions { half, ..OnnxOptions::new(640) };
            let mb = export_detector(&model, &opts).expect("export").bytes.len() as f64 / 1e6;
            let precision = if half { "f16" } else { "f32" };
            bench(&format!("{name} {precision}, {mb:.1} MB"), 40, || {
                export_detector(&model, &opts).expect("export")
            });
        }
    }
}
