//! GPU integration tests: forward/backward/f16/tensor-cores/in-place parity, recorded `ForwardPlans`,
//! candidate-first GPU head (v1 & v2), GPU assigner & detection loss, GPU training & AMP, and GPU distillation.

#[path = "../common/mod.rs"]
mod common;
mod distill;
mod lazy_head;
mod loss;
mod loss_math;
mod plan;
mod train_amp;

use common::gpu::{
    assert_decode_gap, assert_f16_predictor_matches_f32, close_tensor, folo_model, noisy_image, on_dev,
    with_locked_gpu,
};
use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::{Letterbox, LetterboxOptions};
use folo_nn::Module;
use folo_nn::io::{FloatDType, ModelFile};
use folo_test_support::TestFile;
use folo_vision::Precision;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, LossConfig, detection_loss};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor, letterbox_on_device, letterbox_on_host};

macro_rules! gpu {
    () => {{
        let g = crate::common::gpu::gpu_lock();
        match crate::common::gpu::gpu_dev() {
            Some(d) => (d, g),
            None => return,
        }
    }};
}
macro_rules! gpu16 {
    () => {{
        let g = crate::common::gpu::gpu_lock();
        match crate::common::gpu::gpu_f16() {
            Some(d) => (d, g),
            None => return,
        }
    }};
}
macro_rules! gpu_tc {
    () => {
        match crate::common::gpu::gpu_tc_only() {
            Some(v) => v,
            None => return,
        }
    };
}
pub(crate) use {gpu, gpu_tc};

#[test]
fn eval_forward_matches_cpu() {
    let (dev, _lock) = gpu!();
    let x = Tensor::rand_uniform([2, 3, 96, 64], 0.0, 1.0, &mut Rng::seed(1));
    let mut m = folo_model(4, "o2m", None);
    m.eval();
    let _g = no_grad();
    let want = m.forward(&x).unwrap();
    let ids: Vec<_> = m.parameters().iter().map(Tensor::id).collect();
    m.to_device(dev).unwrap();
    assert_eq!(m.device(), dev);
    assert_eq!(m.parameters().iter().map(Tensor::id).collect::<Vec<_>>(), ids);
    let xg = on_dev(&x, dev);
    for (tag, fuse) in [("folded", false), ("fused", true)] {
        if fuse {
            m.fuse().unwrap();
        }
        let got = m.forward(&xg).unwrap();
        assert_eq!(got.box_raw.device(), dev);
        close_tensor(&got.box_raw, &want.box_raw, 2e-3, 2e-3, &format!("box_raw ({tag})"));
        close_tensor(&got.cls_raw, &want.cls_raw, 2e-3, 2e-3, &format!("cls_raw ({tag})"));
    }
}

#[test]
fn train_step_matches_cpu() {
    let (dev, _lock) = gpu!();
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(2));
    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4., 6., 30., 40.), Xyxy::new(20., 20., 60., 50.)],
            labels: vec![0, 2],
        },
        ImageTargets { boxes: vec![Xyxy::new(10., 12., 44., 58.)], labels: vec![1] },
    ];
    let run = |m: &FoloModel, x: &Tensor| {
        let out = m.forward(x).unwrap();
        let loss = detection_loss(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &LossConfig::default())
            .unwrap();
        assert!(loss.is_finite());
        let grads = loss.total.backward().unwrap();
        (
            loss.total_value,
            m.parameters().iter().map(|p| grads.get(p).expect("grad").clone()).collect::<Vec<_>>(),
        )
    };
    let (cpu, mut gm) = (folo_model(3, "o2m", None), folo_model(3, "o2m", None));
    let (cl, cg) = run(&cpu, &x);
    gm.to_device(dev).unwrap();
    let (gl, gg) = run(&gm, &on_dev(&x, dev));
    assert!((cl - gl).abs() <= 1e-3 * cl.abs(), "loss {gl} vs {cl}");
    let params = cpu.named_parameters();
    assert_eq!((cg.len(), gg.len()), (params.len(), params.len()));
    for ((c, g), (n, _)) in cg.iter().zip(&gg).zip(params) {
        assert_eq!(g.device(), dev);
        let scale = c.abs().unwrap().max_all().unwrap().item::<f32>().unwrap().max(1e-3);
        close_tensor(g, c, 5e-3 * scale, 5e-3, &format!("grad {n}"));
    }
    let (cb, gb) = (cpu.named_buffers(), gm.named_buffers());
    assert_eq!(cb.len(), gb.len());
    for ((n, c), (gn, g)) in cb.iter().zip(&gb) {
        assert_eq!(n, gn);
        close_tensor(g, c, 1e-4, 1e-4, n);
    }
}

#[test]
fn open_on_device_matches_cpu_predictions() {
    let (dev, _lock) = gpu!();
    let path = TestFile::new("gpu-open", "m.folo");
    folo_model(2, "o2m", None).save(&path).unwrap();
    let (cpu, gm) = (FoloModel::open(&path).unwrap(), FoloModel::open_on(&path, dev).unwrap());
    assert!(gm.device() == dev && !gm.is_training());
    let x = Tensor::rand_uniform([1, 3, 64, 96], 0.0, 1.0, &mut Rng::seed(5));
    let nms = NmsConfig { conf: 0.0, ..NmsConfig::default() };
    let (want, got) = (cpu.predict_raw(&x, &nms).unwrap(), gm.predict_raw(&on_dev(&x, dev), &nms).unwrap());
    let (w, g) = (&want.images[0], &got.images[0]);
    assert_eq!((w.scores.len(), w.boxes.len()), (g.scores.len(), g.boxes.len()));
    assert!(w.scores.iter().chain(&g.scores).all(|v| v.is_finite()));
    assert!(w.scores.iter().zip(&g.scores).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) <= 1e-3);
    for (a, b) in w.boxes.iter().zip(&g.boxes) {
        assert!(a.to_array().iter().zip(b.to_array()).all(|(u, v)| (u - v).abs() <= 0.05));
    }
    assert!(!w.detections.is_empty() && g.detections.len() == w.detections.len());
}

#[test]
fn letterbox_on_device_is_exact() {
    let (dev, _lock) = gpu!();
    let square = LetterboxOptions::default();
    let rect = LetterboxOptions { stride: Some(32), ..LetterboxOptions::default() };
    type Case<'a> = (&'a [(u32, u32)], &'a LetterboxOptions, u32);
    let cases: [Case; 5] = [
        (&[(640, 640)], &square, 640),
        (&[(301, 211)], &rect, 640),
        (&[(1920, 1080)], &rect, 640),
        (&[(1001, 333)], &square, 320),
        (&[(640, 480), (333, 777), (2000, 1500), (17, 9)], &square, 256),
    ];
    for (k, (sizes, opts, s)) in cases.iter().chain(&cases).enumerate() {
        let imgs: Vec<_> =
            sizes.iter().enumerate().map(|(i, &(w, h))| noisy_image(w, h, (i + k) as u32)).collect();
        let boxes: Vec<_> =
            imgs.iter().map(|i| Letterbox::compute(i.width, i.height, *s, *s, opts)).collect();
        let want = letterbox_on_host(&imgs, &boxes).unwrap();
        let got = letterbox_on_device(&imgs, &boxes, dev).unwrap().expect("GPU letterbox");
        assert_eq!((got.device(), got.dims()), (dev, want.dims()), "case {k}");
        common::assert_bits_eq(&got, &want, &format!("case {k}"));
    }
}

#[test]
fn rect_batch_on_device_matches_single_images() {
    let (dev, _lock) = gpu!();
    let _g = no_grad();
    let mut m = folo_model(2, "o2m", None);
    m.to_device(dev).unwrap();
    let p = Predictor::new(m, PredictConfig { imgsz: 128, ..PredictConfig::default() }).unwrap();
    let imgs: Vec<_> = [(160, 90), (150, 84), (120, 66)]
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| noisy_image(w, h, i as u32))
        .collect();
    let batch = p.prepare(&imgs, true).unwrap();
    assert_eq!(batch.input.dims(), [3, 3, 96, 128]);
    let out = p.forward(&batch).unwrap();
    for (i, img) in imgs.iter().enumerate() {
        let one = p.prepare(std::slice::from_ref(img), true).unwrap();
        common::assert_bits_eq(&batch.input.narrow(0, i, 1).unwrap(), &one.input, &format!("image {i}"));
        let single = p.forward(&one).unwrap();
        close_tensor(&out.box_raw.narrow(0, i, 1).unwrap(), &single.box_raw, 1e-3, 1e-3, "box_raw");
        close_tensor(&out.cls_raw.narrow(0, i, 1).unwrap(), &single.cls_raw, 1e-3, 1e-3, "cls_raw");
    }
}

#[test]
#[ignore = "uploads more than the device's buffer limit (about 2 GiB)"]
fn letterbox_on_device_splits_a_batch_above_the_buffer_limit() {
    let (dev, _lock) = gpu!();
    let caps = *folo_gpu::GpuContext::shared().unwrap().caps();
    let limit = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size) as usize;
    let w = 8192u32;
    let h = (limit / 4 + 1).div_ceil(3 * w as usize) as u32;
    let imgs: Vec<_> = (0..4u32)
        .map(|seed| {
            let data = (0..3 * w as usize * h as usize)
                .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 24) as u8)
                .collect();
            folo_data::Image::from_raw(w, h, data).unwrap()
        })
        .collect();
    assert!(imgs.iter().map(|i| i.data.len()).sum::<usize>() > limit);
    let opts = LetterboxOptions::default();
    let boxes: Vec<_> = imgs.iter().map(|i| Letterbox::compute(i.width, i.height, 128, 128, &opts)).collect();
    let want = letterbox_on_host(&imgs, &boxes).unwrap();
    let got = letterbox_on_device(&imgs, &boxes, dev).unwrap().expect("GPU letterbox");
    common::assert_bits_eq(&got, &want, "split letterbox");
}

#[test]
fn device_candidates_and_detections_match_cpu() {
    use folo_core::DetectDecode;
    use folo_vision::fusion::BoxFusion;
    let (dev, _lock) = gpu!();
    let _g = no_grad();
    for (b, side, nc, conf) in [(2usize, 8usize, 5usize, 0.25f32), (3, 40, 80, 0.05), (1, 40, 80, 0.5)] {
        let rng = &mut Rng::seed((side * nc) as u64);
        let anchors = FoloModel::new(ModelConfig::new("n", nc).unwrap()).unwrap().anchors(side * 8, side * 8);
        let a = anchors.len();
        let cpu = HeadOutput {
            box_raw: Tensor::randn([b, 64, a], 0.0, 2.0, rng),
            cls_raw: Tensor::randn([b, nc, a], -2.5, 2.0, rng),
            anchors,
            reg_max: 16,
            num_classes: nc,
            mode: HeadMode::O2m,
            o2o: None,
        };
        let gpu = HeadOutput {
            box_raw: on_dev(&cpu.box_raw, dev),
            cls_raw: on_dev(&cpu.cls_raw, dev),
            ..cpu.clone()
        };
        let decoded = cpu.decode_images().unwrap();
        let at_vec: Vec<f32> = cpu
            .anchors
            .points
            .iter()
            .map(|p| p[0])
            .chain(cpu.anchors.points.iter().map(|p| p[1]))
            .chain(cpu.anchors.strides.iter().copied())
            .collect();
        let at = on_dev(&Tensor::from_vec(at_vec, [3, a]).unwrap(), dev);
        let p = DetectDecode { reg_max: 16, num_classes: nc, conf };
        let words = Tensor::detect_candidates(&gpu.box_raw, &gpu.cls_raw, &at, &p)
            .unwrap()
            .expect("GPU")
            .to_vec::<u32>()
            .unwrap();
        for (img, (boxes, scores)) in decoded.iter().enumerate() {
            let row = &words[img * (1 + 7 * a)..(img + 1) * (1 + 7 * a)];
            let mut got: Vec<&[u32; 7]> = row[1..1 + 7 * row[0] as usize].as_chunks::<7>().0.iter().collect();
            got.sort_by_key(|r| r[0]);
            let want: Vec<_> = scores
                .chunks_exact(nc)
                .enumerate()
                .filter_map(|(i, s)| {
                    let (bc, bv) = s.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bc, bv), (c, &v)| {
                        if v > bv { (c, v) } else { (bc, bv) }
                    });
                    (bv > conf).then_some((i, bc, bv))
                })
                .collect();
            assert_eq!(got.len(), want.len());
            for (r, &(i, c, s)) in got.iter().zip(&want) {
                assert_eq!((r[0] as usize, r[1] as usize), (i, c));
                assert!((f32::from_bits(r[2]) - s).abs() <= 1e-6);
                assert!(
                    r[3..]
                        .iter()
                        .map(|&v| f32::from_bits(v))
                        .zip(boxes[i].to_array())
                        .all(|(g, w)| (g - w).abs() <= 1e-3 * (1.0 + w.abs()))
                );
            }
        }
        for fusion in [BoxFusion::None, BoxFusion::Dfl] {
            let nms = NmsConfig { conf, iou: 0.6, fusion, fusion_iou: 0.5, ..NmsConfig::default() };
            let (want, got) = (cpu.detections(&nms).unwrap(), gpu.detections(&nms).unwrap());
            assert_eq!(got.len(), want.len());
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.len(), w.len());
                for (x, y) in g.iter().zip(w) {
                    assert!(x.class == y.class && (x.score - y.score).abs() <= 1e-6);
                    assert!(
                        x.bbox.to_array().iter().zip(y.bbox.to_array()).all(|(a, b)| (a - b).abs() <= 1e-2)
                    );
                }
            }
        }
    }
}

// ---- f16, tensor cores, and in-place forward ----

#[test]
fn f16_decode_matches_f32() {
    let (dev, _lock) = gpu16!();
    let path = TestFile::new("f16-decode", "m.folo");
    folo_model(4, "o2m", Some(0.0)).save(&path).unwrap();
    let file = ModelFile::open(&path).unwrap();
    let m32 = FoloModel::from_file_for_inference(&file, dev, DType::F32).unwrap();
    let m16 = FoloModel::from_file_for_inference(&file, dev, DType::F16).unwrap();
    assert!(m32.dtype() == DType::F32 && m16.dtype() == DType::F16 && m16.is_fused() && !m16.is_training());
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
    let (dev, _lock) = gpu16!();
    let (p16, img) = assert_f16_predictor_matches_f32(dev, None, "f16-predict");
    let batch = p16.predict_batch(&[img.clone(), img]).unwrap();
    assert!(batch.len() == 2 && batch[0].detections == batch[1].detections);
}

#[test]
fn f16_export_loads_straight_as_f16() {
    let (dev, _lock) = gpu16!();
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
        assert!(
            a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{n} differs"
        );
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
    assert_eq!(
        ("fp16".parse::<Precision>().unwrap(), "F32".parse::<Precision>().unwrap()),
        (Precision::F16, Precision::F32)
    );
    assert!(
        "int8".parse::<Precision>().is_err() && serde_json::to_string(&Precision::F16).unwrap() == "\"f16\""
    );
}

#[test]
fn f16_predictor_converts_an_f32_model() {
    let (dev, _lock) = gpu16!();
    let mut m = folo_model(2, "o2m", Some(0.0));
    m.to_device(dev).unwrap();
    let p = Predictor::new_f16(m, PredictConfig { imgsz: 64, ..PredictConfig::default() }).unwrap();
    assert!(p.precision() == Precision::F16 && p.model().is_fused());
    p.predict(&folo_data::Image::from_raw(64, 64, vec![90; 64 * 64 * 3]).unwrap()).unwrap();
}

#[test]
fn tensor_core_decode_matches_f32_and_regular_f16() {
    let (dev, ctx, _g) = gpu_tc!();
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
    let (dev, ctx, _g) = gpu_tc!();
    assert_f16_predictor_matches_f32(dev, Some(&ctx), "tc-predict");
    assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
}

#[test]
fn fused_forward_reads_concatenations_in_place() {
    with_locked_gpu(|dev, ctx| {
        let _g = no_grad();
        let mut m = FoloModel::new(ModelConfig::new("n", 4).unwrap()).unwrap();
        m.eval();
        m.fuse().unwrap();
        let x = Tensor::rand_uniform([1, 3, 96, 64], 0.0, 1.0, &mut Rng::seed(1));
        let want = m.forward(&x).unwrap();
        m.to_device(dev).unwrap();
        let xg = x.to_device(dev).unwrap();
        m.forward(&xg).unwrap();
        ctx.trace_begin();
        let got = m.forward(&xg).unwrap();
        let names: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
        assert_eq!(names.iter().filter(|n| **n == "copy").count(), 0, "buffer copies: {names:?}");
        assert!(names.iter().any(|n| n.ends_with("gemm_cat")), "no in-place concat: {names:?}");
        close_tensor(&got.box_raw, &want.box_raw, 2e-3, 2e-3, "box_raw");
        close_tensor(&got.cls_raw, &want.cls_raw, 2e-3, 2e-3, "cls_raw");
    });
}
