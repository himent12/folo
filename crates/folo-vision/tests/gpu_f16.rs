//! Half-precision inference (f16 weights and activations, f32 accumulation) against f32 on the GPU.

mod common;

use common::gpu::{assert_decode_gap, assert_f16_predictor_matches_f32, folo_model, gpu_f16};
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::Module;
use folo_nn::io::{FloatDType, ModelFile};
use folo_test_support::TestFile;
use folo_vision::model::FoloModel;
use folo_vision::nms::NmsConfig;
use folo_vision::{Precision, PredictConfig, Predictor};

macro_rules! gpu16 {
    () => {
        match gpu_f16() {
            Some(d) => d,
            None => return,
        }
    };
}

#[test]
fn f16_decode_matches_f32() {
    let dev = gpu16!();
    let path = TestFile::new("f16-decode", "m.folo");
    folo_model(4, "o2m", Some(0.0)).save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();
    let m32 = FoloModel::from_file_for_inference(&file, dev, DType::F32).unwrap();
    let m16 = FoloModel::from_file_for_inference(&file, dev, DType::F16).unwrap();
    assert_eq!((m32.dtype(), m16.dtype()), (DType::F32, DType::F16));
    assert!(m16.is_fused() && !m16.is_training());
    let x = Tensor::rand_uniform([2, 3, 64, 96], 0.0, 1.0, &mut Rng::seed(5)).to_device(dev).unwrap();
    let out = {
        let _g = no_grad();
        m16.forward(&x.to_dtype(DType::F16).unwrap()).unwrap()
    };
    assert_eq!((out.box_raw.dtype(), out.cls_raw.dtype()), (DType::F16, DType::F16));
    assert_decode_gap(
        &m32,
        &m16,
        &x.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap(),
        None,
        "f16 vs f32",
    );
}

#[test]
fn f16_predictor_matches_f32_end_to_end() {
    let dev = gpu16!();
    let (p16, img) = assert_f16_predictor_matches_f32(dev, None, "f16-predict");
    let batch = p16.predict_batch(&[img.clone(), img]).unwrap();
    assert_eq!(batch.len(), 2);
    assert_eq!(batch[0].detections, batch[1].detections);
}

#[test]
fn f16_export_loads_straight_as_f16() {
    let dev = gpu16!();
    let (src, exp) = (TestFile::new("f16-src", "m.folo"), TestFile::new("f16-export", "m.folo"));
    let m = folo_model(2, "o2m", Some(0.0));
    m.save(&src).unwrap();
    m.export(&exp, FloatDType::F16).unwrap();
    let from_export =
        FoloModel::from_file_for_inference(&ModelFile::open(&exp).unwrap(), dev, DType::F16).unwrap();
    let from_f32 =
        FoloModel::from_file_for_inference(&ModelFile::open(&src).unwrap(), dev, DType::F16).unwrap();
    for ((n, a), (_, b)) in from_export.state().iter().zip(from_f32.state()) {
        assert_eq!((a.dtype(), a.device()), (DType::F16, dev), "{n}");
        let (a, b) = (a.to_vec::<folo_core::f16>().unwrap(), b.to_vec::<folo_core::f16>().unwrap());
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{n} differs");
    }
    let x = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(9))
        .to_device(dev)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let nms = NmsConfig::default();
    assert_eq!(
        from_export.predict_detections(&x, &nms).unwrap(),
        from_f32.predict_detections(&x, &nms).unwrap()
    );
}

#[test]
fn f16_falls_back_to_f32_on_the_cpu() {
    let p = Predictor::new_f16(folo_model(2, "o2m", Some(0.0)), PredictConfig::default()).unwrap();
    assert_eq!(p.precision(), Precision::F32);
    assert!(p.fallback().is_some_and(|w| w.contains("GPU")), "{:?}", p.fallback());
    assert!(
        Predictor::new(folo_model(2, "o2m", Some(0.0)), PredictConfig::default())
            .unwrap()
            .fallback()
            .is_none()
    );
    assert_eq!("fp16".parse::<Precision>().unwrap(), Precision::F16);
    assert_eq!("F32".parse::<Precision>().unwrap(), Precision::F32);
    assert!("int8".parse::<Precision>().is_err());
    assert_eq!(serde_json::to_string(&Precision::F16).unwrap(), "\"f16\"");
}

#[test]
fn f16_predictor_converts_an_f32_model() {
    let dev = gpu16!();
    let mut m = folo_model(2, "o2m", Some(0.0));
    m.to_device(dev).unwrap();
    let p = Predictor::new_f16(m, PredictConfig { imgsz: 64, ..PredictConfig::default() }).unwrap();
    assert_eq!(p.precision(), Precision::F16);
    assert!(p.model().is_fused());
    p.predict(&folo_data::Image::from_raw(64, 64, vec![90; 64 * 64 * 3]).unwrap()).unwrap();
}
