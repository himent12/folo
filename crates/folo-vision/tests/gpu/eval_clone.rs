//! The fused copy that every epoch validates: one readback for all layers, and the same bits as on the CPU.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_nn::io::FloatDType;
use folo_nn::{Module, init};
use folo_test_support::TestFile;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, HeadMode};

use crate::common::gpu::{folo_model, gpu_f16, with_locked_gpu};
use crate::common::randomize_bn_params;

type State = Vec<(String, DType, Vec<usize>, Vec<u8>)>;

fn state(m: &Detector) -> State {
    m.named_tensors()
        .into_iter()
        .map(|t| {
            let host = t.tensor.to_cpu_storage().unwrap();
            (t.name, t.tensor.dtype(), t.tensor.dims().to_vec(), host.as_bytes().to_vec())
        })
        .collect()
}

/// An unfused model with every kind of layer that fusing rewrites. `v2 vit` also has a token backbone it leaves alone.
fn model(what: &str) -> Detector {
    let v2 = |head| FoloV2Config::new("n", 3).unwrap().with_head(head);
    let v2_model = |cfg| Detector::from(FoloV2Model::with_rng(cfg, &mut Rng::seed(5)).unwrap());
    let mut m = match what {
        "v1" => Detector::from(folo_model(3, "o2m", None)),
        "v1 o2o" => Detector::from(folo_model(3, "o2o", None)),
        "v2" => v2_model(v2(HeadMode::O2m)),
        "v2 o2o" => v2_model(v2(HeadMode::O2o)),
        _ => v2_model(v2(HeadMode::O2m).with_vit_backbone(Some("vit_t".into())).with_sta_rich(true)),
    };
    m.set_head_mode(if what.ends_with("o2o") { HeadMode::O2o } else { HeadMode::O2m }).unwrap();
    m.set_classes(["a", "b", "c"].map(String::from).to_vec()).unwrap();
    m.set_imgsz(320);
    randomize_bn_params(&m, 6, (0.3, 1.7), (-0.4, 0.4));
    for (_, p) in m.named_parameters().into_iter().filter(|(n, _)| n.ends_with(".gamma")) {
        let gamma = Tensor::rand_uniform(p.shape().clone(), 0.2, 0.6, &mut Rng::seed(7));
        init::copy_(&p, &gamma).unwrap();
    }
    m
}

#[test]
fn fused_eval_clone_reads_back_once_and_matches_the_cpu() {
    with_locked_gpu(|dev, ctx| {
        let waits = || {
            let s = ctx.work_stats();
            s.spin_waits + s.blocked_waits
        };
        let half = gpu_f16().is_some();
        for (what, dtype) in [
            ("v1", DType::F32),
            ("v1", DType::F16),
            ("v1 o2o", DType::F32),
            ("v2", DType::F32),
            ("v2", DType::F16),
            ("v2 o2o", DType::F32),
            ("v2 vit", DType::F32),
        ] {
            if dtype == DType::F16 && !half {
                continue;
            }
            let mut m = model(what);
            m.to_dtype(dtype).unwrap();
            let want = state(&m.fused_eval_clone().unwrap());
            m.to_device(dev).unwrap();
            m.train();
            let (what, source) = (format!("{what} {dtype}"), state(&m));
            let before = waits();
            let clone = m.fused_eval_clone().unwrap();
            assert_eq!(waits() - before, 1, "{what}: one readback");
            assert!(clone.is_fused() && !clone.is_training(), "{what}");
            assert!(clone.parameters().iter().all(|p| !p.requires_grad()), "{what}");
            assert!(clone.named_tensors().iter().all(|t| t.tensor.device() == dev), "{what}");
            assert_eq!((clone.head_mode(), clone.imgsz()), (m.head_mode(), 320), "{what}");
            assert_eq!(clone.classes(), m.classes(), "{what}");
            assert!(state(&clone) == want, "{what}: weights");

            let before = waits();
            let again = clone.fused_eval_clone().unwrap();
            assert_eq!(waits() - before, 0, "{what}: a fused model is copied on the GPU");
            assert!(state(&again) == want, "{what}: copy of a fused model");

            // The copies are independent, and the source still trains.
            for t in clone.named_tensors() {
                t.tensor.copy_from(&t.tensor.zeros_like().unwrap()).unwrap();
            }
            assert!(state(&again) == want, "{what}: second copy");
            assert!(!m.is_fused() && m.is_training() && state(&m) == source, "{what}: source");
        }
    });
}

#[test]
fn v2_export_reads_back_once() {
    with_locked_gpu(|dev, ctx| {
        let cfg = FoloV2Config::new("n", 2).unwrap();
        let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(3)).unwrap();
        randomize_bn_params(&m, 4, (0.3, 1.7), (-0.4, 0.4));
        let (cpu, gpu) = (TestFile::new("export-cpu", "m.folo"), TestFile::new("export-gpu", "m.folo"));
        m.export(&cpu, FloatDType::F16).unwrap();
        m.to_device(dev).unwrap();
        let s = ctx.work_stats();
        m.export(&gpu, FloatDType::F16).unwrap();
        let e = ctx.work_stats();
        assert_eq!(e.spin_waits + e.blocked_waits - s.spin_waits - s.blocked_waits, 1);
        assert!(std::fs::read(&gpu).unwrap() == std::fs::read(&cpu).unwrap());
    });
}
