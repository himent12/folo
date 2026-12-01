//! f16 inference on tensor cores against f32 and regular f16 kernels: decoded head and end-to-end predictor.

mod common;

use common::gpu::{assert_decode_gap, assert_f16_predictor_matches_f32, folo_model, gpu_tc_only};
use folo_core::DType;
use folo_core::Tensor;
use folo_core::rng::Rng;
use folo_nn::io::ModelFile;
use folo_test_support::TestFile;
use folo_vision::model::FoloModel;

#[test]
fn tensor_core_decode_matches_f32_and_regular_f16() {
    let Some((dev, ctx, _g)) = gpu_tc_only() else { return };
    let path = TestFile::new("tc-decode", "m.folo");
    folo_model(4, "o2m", Some(0.0)).save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();
    let m32 = FoloModel::from_file_for_inference(&file, dev, DType::F32).unwrap();
    let m16 = FoloModel::from_file_for_inference(&file, dev, DType::F16).unwrap();
    let x = Tensor::rand_uniform([2, 3, 160, 224], 0.0, 1.0, &mut Rng::seed(5))
        .to_device(dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    assert_decode_gap(&m32, &m16, &x, Some((&ctx, false, true)), "f16 tensor cores vs f32");
    assert_decode_gap(&m16, &m16, &x, Some((&ctx, false, true)), "f16 tensor cores vs regular f16");
    assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
}

#[test]
fn tensor_core_predictor_matches_f32_end_to_end() {
    let Some((dev, ctx, _g)) = gpu_tc_only() else { return };
    assert_f16_predictor_matches_f32(dev, Some(&ctx), "tc-predict");
    assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
}
