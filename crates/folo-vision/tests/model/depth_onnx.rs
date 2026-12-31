//! ONNX export of depth models: parity with FOLO in onnxruntime, also on a ConvNeXt backbone.

use folo_test_support::TestDir;
use folo_vision::depth::{DepthRange, FoloDepthModel, depth_loss};
use folo_vision::export::onnx::{DynamicAxes, OnnxOptions};
use folo_vision::model::Detector;
use serde_json::json;

use crate::onnx::{
    dump, push_case, python_or_skip, randomize_and_copy, required, run_onnx_check, small_convnext_v2,
};
use crate::*;

fn images(dims: [usize; 4], seed: u64) -> Tensor {
    Tensor::rand_uniform(dims, 0.0, 1.0, &mut CoreRng::seed(seed))
}

/// A fused model with varied weights and batch statistics that fit them.
fn depth(cfg: &ModelConfig, seed: u64) -> FoloDepthModel {
    let range = DepthRange { min_depth: 0.5, max_depth: 12.0 };
    let new = |c: &ModelConfig| FoloDepthModel::new(c, range, &mut CoreRng::seed(0)).unwrap();
    let (cal, mut m) = (new(&ModelConfig { bn_momentum: 0.999, ..cfg.clone() }), new(cfg));
    let warmup = || drop(cal.forward(&images([4, 3, 128, 128], seed + 500)).unwrap());
    randomize_and_copy(&cal, &m, seed, false, warmup);
    m.fuse().unwrap();
    m
}

#[test]
fn depth_graphs_match_folo_in_onnxruntime() {
    let Some(py) = onnx_python() else {
        let why = "no ONNX Python (set FOLO_ONNX_PYTHON or create the venv at D:/folo-venvs/onnx)";
        assert!(!required(), "FOLO_ONNX_REQUIRED is set but there is {why}");
        eprintln!("skipped: {why}");
        return;
    };
    let (dir, mut cases) = (TestDir::new("vision-onnx-depth"), Vec::new());
    let full = OnnxOptions::new(64);
    let half = OnnxOptions { half: true, ..full.clone() };
    let one = [images([1, 3, 64, 64], 3)];
    let any = [images([1, 3, 64, 96], 4), images([3, 3, 96, 32], 5)];
    let _g = no_grad();
    let v2 = v2_cfg("n", 1).with_mhc_neck(true).to_model_config().unwrap();
    for (version, cfg) in [ModelConfig::new("n", 1).unwrap(), v2].iter().enumerate() {
        let m = depth(cfg, 27 + version as u64);
        for (kind, opts, axes, xs) in [
            ("fixed", &full, DynamicAxes::STATIC, &one[..]),
            ("dynamic", &full, DynamicAxes::ALL, &any[..]),
            ("half", &half, DynamicAxes::STATIC, &one[..]),
        ] {
            let name = format!("depth-v{}-{kind}", version + 1);
            let exp = m.to_onnx_with_axes(opts, axes).unwrap();
            push_case(
                &mut cases,
                &dir,
                &name,
                &exp,
                opts,
                xs,
                |i, x| json!({ "depth": dump(&dir, &format!("{name}-{i}.f32"), &m.forward(x).unwrap()) }),
            );
        }
    }
    run_onnx_check(&py, &dir, cases);
}

#[test]
fn convnext_depth_trains_and_matches_folo_in_onnxruntime() {
    let range = DepthRange { min_depth: 0.5, max_depth: 12.0 };
    let detector = Detector::V2(Box::new(small_convnext_v2(111)));
    let mut m = FoloDepthModel::from_detector(detector, range, &mut CoreRng::seed(112)).unwrap();
    randomize_bn_params(&m, 113, (0.4, 0.5), (-0.1, 0.1));

    // The decoder reads P2 to P5, so every weight learns.
    let pred = m.forward(&images([2, 3, 64, 64], 114)).unwrap();
    let truth = Tensor::rand_uniform([2, 1, 16, 16], 1.0, 9.0, &mut CoreRng::seed(115));
    let grads = depth_loss(&pred, &truth, &range, &Default::default()).unwrap().total.backward().unwrap();
    for (name, p) in m.named_parameters() {
        let grad = grads.get(&p).map(f32s).unwrap_or_default();
        assert!(grad.iter().all(|v| v.is_finite()), "{name}: the gradient is not finite");
        assert!(grad.iter().any(|v| *v != 0.0), "{name} does not learn");
    }

    m.fuse().unwrap();
    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases) = (TestDir::new("vision-onnx-convnext-depth"), Vec::new());
    let full = OnnxOptions::new(64);
    let half = OnnxOptions { half: true, ..full.clone() };
    let any = [images([1, 3, 64, 96], 116), images([3, 3, 96, 32], 117)];
    let one = [images([1, 3, 64, 64], 118)];
    let _g = no_grad();
    for (name, opts, axes, xs) in [
        ("cnx-depth-dynamic", &full, DynamicAxes::ALL, &any[..]),
        ("cnx-depth-half", &half, DynamicAxes::STATIC, &one[..]),
    ] {
        let exp = m.to_onnx_with_axes(opts, axes).unwrap();
        push_case(
            &mut cases,
            &dir,
            name,
            &exp,
            opts,
            xs,
            |i, x| json!({ "depth": dump(&dir, &format!("{name}-{i}.f32"), &m.forward(x).unwrap()) }),
        );
    }
    run_onnx_check(&py, &dir, cases);
}
