//! Fused GPU `eval_clone` single-readback bit-exact parity and v2 export parity.

use crate::common::gpu::{folo_model, gpu_f16, with_locked_gpu};
use crate::common::randomize_bn_params;
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::io::FloatDType;
use folo_nn::{Module, init};
use folo_test_support::TestFile;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, HeadMode};

#[test]
fn gpu_fused_eval_clone_and_v2_export_single_readback_match_cpu() {
    with_locked_gpu(|dev, ctx| {
        let _g = no_grad();
        let waits = || {
            let s = ctx.work_stats();
            s.spin_waits + s.blocked_waits
        };
        let state = |m: &Detector| -> Vec<(String, DType, Vec<usize>, Vec<u8>)> {
            m.named_tensors()
                .into_iter()
                .map(|t| {
                    (
                        t.name,
                        t.tensor.dtype(),
                        t.tensor.dims().to_vec(),
                        t.tensor.to_cpu_storage().unwrap().as_bytes().to_vec(),
                    )
                })
                .collect()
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
            let v2 = |h| FoloV2Config::new("n", 3).unwrap().with_head(h);
            let v2_m = |cfg| Detector::from(FoloV2Model::with_rng(cfg, &mut Rng::seed(5)).unwrap());
            let mut dm = match what {
                "v1" => Detector::from(folo_model(3, "o2m", None)),
                "v1 o2o" => Detector::from(folo_model(3, "o2o", None)),
                "v2" => v2_m(v2(HeadMode::O2m)),
                "v2 o2o" => v2_m(v2(HeadMode::O2o)),
                _ => v2_m(v2(HeadMode::O2m).with_vit_backbone(Some("vit_t".into())).with_sta_rich(true)),
            };
            dm.set_head_mode(if what.ends_with("o2o") { HeadMode::O2o } else { HeadMode::O2m }).unwrap();
            dm.set_classes(["a", "b", "c"].map(String::from).to_vec()).unwrap();
            dm.set_imgsz(320);
            randomize_bn_params(&dm, 6, (0.3, 1.7), (-0.4, 0.4));
            for (_, p) in dm.named_parameters().into_iter().filter(|(n, _)| n.ends_with(".gamma")) {
                init::copy_(&p, &Tensor::rand_uniform(p.shape().clone(), 0.2, 0.6, &mut Rng::seed(7)))
                    .unwrap();
            }
            dm.to_dtype(dtype).unwrap();
            let want = state(&dm.fused_eval_clone().unwrap());
            dm.to_device(dev).unwrap();
            dm.train();
            let source = state(&dm);
            let b0 = waits();
            let clone = dm.fused_eval_clone().unwrap();
            assert_eq!(waits() - b0, 1, "{what}");
            assert!(
                clone.is_fused()
                    && !clone.is_training()
                    && clone.parameters().iter().all(|p| !p.requires_grad())
                    && clone.named_tensors().iter().all(|t| t.tensor.device() == dev)
            );
            assert_eq!(
                (clone.head_mode(), clone.imgsz(), clone.classes()),
                (dm.head_mode(), 320, dm.classes())
            );
            assert!(state(&clone) == want);

            let b1 = waits();
            let again = clone.fused_eval_clone().unwrap();
            assert!(waits() - b1 == 0 && state(&again) == want);
            clone
                .named_tensors()
                .iter()
                .for_each(|t| t.tensor.copy_from(&t.tensor.zeros_like().unwrap()).unwrap());
            assert!(state(&again) == want && !dm.is_fused() && dm.is_training() && state(&dm) == source);
        }

        // v2 export reads back once and matches CPU bytes
        let mut mv2 = FoloV2Model::with_rng(FoloV2Config::new("n", 2).unwrap(), &mut Rng::seed(3)).unwrap();
        randomize_bn_params(&mv2, 4, (0.3, 1.7), (-0.4, 0.4));
        let (cpu_f, gpu_f) = (TestFile::new("export-cpu", "m.folo"), TestFile::new("export-gpu", "m.folo"));
        mv2.export(&cpu_f, FloatDType::F16).unwrap();
        mv2.to_device(dev).unwrap();
        let b2 = waits();
        mv2.export(&gpu_f, FloatDType::F16).unwrap();
        assert_eq!(waits() - b2, 1);
        assert!(std::fs::read(&gpu_f).unwrap() == std::fs::read(&cpu_f).unwrap());
    });
}
