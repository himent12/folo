//! Monocular depth model training gradient check and ONNX export / onnxruntime parity (v1, v2+mHC, ConvNeXt).

use folo_test_support::TestDir;
use folo_vision::depth::{DepthRange, FoloDepthModel, depth_loss};
use folo_vision::export::onnx::{DynamicAxes, OnnxOptions};
use folo_vision::model::Detector;
use serde_json::json;

use crate::onnx::{
    calibrated, dump, push_case, python_or_skip, rand_images, run_onnx_check, small_convnext_v2,
};
use crate::*;

#[test]
fn depth_models_grad_and_onnxruntime_parity() {
    let range = DepthRange { min_depth: 0.5, max_depth: 12.0 };
    let mut cnx_depth = FoloDepthModel::from_detector(
        Detector::V2(Box::new(small_convnext_v2(111))),
        range,
        &mut CoreRng::seed(112),
    )
    .unwrap();
    randomize_bn_params(&cnx_depth, 113, (0.4, 0.5), (-0.1, 0.1));
    let pred = cnx_depth.forward(&rand_images([2, 3, 64, 64], 114)).unwrap();
    let truth = Tensor::rand_uniform([2, 1, 16, 16], 1.0, 9.0, &mut CoreRng::seed(115));
    let grads = depth_loss(&pred, &truth, &range, &Default::default()).unwrap().total.backward().unwrap();
    for (name, p) in cnx_depth.named_parameters() {
        let g = grads.get(&p).map(f32s).unwrap_or_default();
        assert!(g.iter().all(|v| v.is_finite()) && g.iter().any(|&v| v != 0.0), "{name}");
    }
    cnx_depth.fuse().unwrap();

    let Some(py) = python_or_skip() else { return };
    let (dir, mut cases, _g) = (TestDir::new("vision-onnx-depth"), Vec::new(), no_grad());
    let raw = OnnxOptions::new(64);
    let half_raw = OnnxOptions { half: true, ..raw.clone() };
    let (one, any) =
        ([rand_images([1, 3, 64, 64], 3)], [rand_images([1, 3, 64, 96], 4), rand_images([3, 3, 96, 32], 5)]);

    for (ver, cfg) in
        [ModelConfig::new("n", 1).unwrap(), v2_cfg("n", 1).with_mhc_neck(true).to_model_config().unwrap()]
            .iter()
            .enumerate()
    {
        let m = calibrated(
            cfg,
            27 + ver as u64,
            |c| FoloDepthModel::new(c, range, &mut CoreRng::seed(0)).unwrap(),
            |m, x| drop(m.forward(x).unwrap()),
            |m| m.fuse().unwrap(),
        );
        for (kind, opts, ax, xs) in [
            ("dynamic", &raw, DynamicAxes::ALL, &any[..]),
            ("half", &half_raw, DynamicAxes::STATIC, &one[..]),
        ] {
            let name = format!("depth-v{}-{kind}", ver + 1);
            push_case(
                &mut cases,
                &dir,
                &name,
                &m.to_onnx_with_axes(opts, ax).unwrap(),
                opts,
                xs,
                |i, x| json!({ "depth": dump(&dir, &format!("{name}-{i}.f32"), &m.forward(x).unwrap()) }),
            );
        }
    }
    for (name, opts, ax, xs) in [
        ("cnx-depth-dyn", &raw, DynamicAxes::ALL, &any[..]),
        ("cnx-depth-f16", &half_raw, DynamicAxes::STATIC, &one[..]),
    ] {
        push_case(
            &mut cases,
            &dir,
            name,
            &cnx_depth.to_onnx_with_axes(opts, ax).unwrap(),
            opts,
            xs,
            |i, x| json!({ "depth": dump(&dir, &format!("{name}-{i}.f32"), &cnx_depth.forward(x).unwrap()) }),
        );
    }

    run_onnx_check(&py, &dir, cases);
}
