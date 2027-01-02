//! Inference, int8 quantization, candidate-first head, NMS/fusion/ELC post-processing, COCO metrics,
//! SAHI tiling, TTA, multi-object tracking, and per-class threshold calibration integration tests.

mod borrowed;
#[path = "../common/mod.rs"]
mod common;
mod elc;
mod ensemble;
mod int8;
mod int8_v2;
mod metrics_coco;
mod nms_fusion;
mod o2o_classes;
mod plot_inputs;
mod plots;
mod presets;
mod tile_tta;
mod track_advanced;
mod track_scenes;
mod track_skip;
mod track_tasks;
mod track_thresholds;

pub(crate) use common::*;
pub(crate) use folo_core::{Tensor, no_grad};
pub(crate) use folo_vision::model::HeadMode;
use folo_vision::model::quant::Method;
pub(crate) use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
pub(crate) use folo_vision::nms::Detection;
pub(crate) use folo_vision::{PredictConfig, Predictor};

/// Run `f` inside a `no_grad()` guard.
pub(crate) fn ng<R>(f: impl FnOnce() -> R) -> R {
    let _g = no_grad();
    f()
}

/// Convert a batch of detection slices into bit-exact `[u32; 6]` vectors.
pub(crate) fn batch_det_bits(d: &[Vec<Detection>]) -> Vec<Vec<[u32; 6]>> {
    d.iter().map(|v| det_bits(v)).collect()
}

/// Convert a [`folo_vision::Prediction`] into bit-exact `[u32; 6]` entries.
pub(crate) fn pred_bits(p: &folo_vision::Prediction) -> Vec<[u32; 6]> {
    det_bits(&p.detections)
}

/// Convert a slice of [`folo_vision::Prediction`]s into bit-exact `[u32; 6]` vectors.
pub(crate) fn batch_pred_bits(ps: &[folo_vision::Prediction]) -> Vec<Vec<[u32; 6]>> {
    ps.iter().map(pred_bits).collect()
}

/// Build an int8-calibrated FOLO v1 nano [`Predictor`] on CPU.
pub(crate) fn q8_v1_pred(seed: u64, cal_seed: u64, zero_bias: bool, cfg: PredictConfig) -> Predictor {
    let mut m = fused_v1("n", 2, HeadMode::O2m, seed, zero_bias);
    let cal = calibrate_v1(&m, &rand_img_tensor(1, 64, 64, cal_seed), Method::MinMax);
    assert!(cal.u8_stem);
    m.set_int8(Some(cal)).unwrap();
    Predictor::new(m, cfg).unwrap()
}

/// Assert every timing field is finite, non-negative, and sums to `total_ms`.
#[track_caller]
pub(crate) fn assert_timing_sum(t: &folo_vision::Timing) {
    let parts = [t.preprocess_ms, t.inference_ms, t.postprocess_ms];
    assert!(t.total_ms.is_finite() && parts.iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!((t.total_ms - parts.iter().sum::<f64>()).abs() < 1e-6);
}

/// Overwrite each present bias tensor with `vals`.
pub(crate) fn set_biases(opts: impl IntoIterator<Item = Option<Tensor>>, vals: &[f32]) {
    let _g = no_grad();
    let src = Tensor::from_vec(vals.to_vec(), [vals.len()]).unwrap();
    for b in opts.into_iter().flatten() {
        b.copy_from(&src).unwrap();
    }
}

/// Build a fused FOLO v2 nano model with staggered per-class output biases.
pub(crate) fn build_v2_biased(seed: u64, nc: usize, head: HeadMode, iou_head: bool) -> FoloV2Model {
    let cfg = FoloV2Config::new("n", nc).unwrap().with_head(head).with_iou_head(iou_head);
    let m = fused_v2(cfg, seed, None);
    let biases: Vec<f32> = (0..nc).map(|c| -0.6 + 0.55 * c as f32).collect();
    let mut targets: Vec<Option<Tensor>> =
        m.head.levels.iter().map(|lv| lv.cls_branch.out.bias.clone()).collect();
    if let Some(o2o) = &m.head.o2o_cls {
        targets.extend(o2o.iter().map(|lv| lv.cls_branch.out.bias.clone()));
    }
    set_biases(targets, &biases);
    m
}
