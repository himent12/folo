//! GPU integration tests: forward/backward/f16/TC/in-place parity, borrowed frames, fused eval clone,
//! `ForwardPlans`, candidate-first head (v1 & v2), GPU assigner & loss, GPU training & AMP, and distillation.

mod borrowed;
#[path = "../common/mod.rs"]
mod common;
mod distill;
mod eval_clone;
mod lazy_head;
mod loss;
mod loss_math;
mod plan;
mod soft_weights;
mod stal;
mod train_amp;
mod v2_residual;

pub(crate) use common::gpu::*;
pub(crate) use common::{
    assert_batch_det_bits_eq, assert_bits_eq, assert_dets_close, assert_frontier_v2_gauge_norm_and_fuse,
    frontier_v2_gauge_fixture, fused_v1, lazy_dets_v2, patch_safetensors_meta, randomize_bn_params,
    save_v2_iou_seed_checkpoint, shapes_cfg, write_soft_yolo_dataset, write_vfm_bank, yolo_data,
};
pub(crate) use folo_core::rng::Rng;
pub(crate) use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::{Letterbox, LetterboxOptions};
pub(crate) use folo_nn::Module;
use folo_nn::io::{FloatDType, ModelFile};
pub(crate) use folo_test_support::{TestDir, TestFile};
use folo_vision::Precision;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, LossConfig, detection_loss};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor, letterbox_on_device, letterbox_on_host};

/// Returns `(dev, lock)` for the default GPU or returns early if no GPU is available.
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
/// Returns `(dev, ctx, lock)` for a tensor-core GPU or returns early if unavailable.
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
fn spatial_pe_autocast_matches_f32_residual_dtype() {
    use folo_core::autocast;
    use folo_vision::model::{blocks::Init, v2::HyperContext};
    let (dev, _lock) = gpu16!();
    let mut rng = Rng::seed(61);
    let mut block = HyperContext::new_with_pe(16, 4, true, &mut Init::new(&mut rng));
    block.eval();
    block.to_device(dev).unwrap();
    let input = Tensor::rand_uniform([1, 16, 4, 4], -0.5, 0.5, &mut rng).to_device(dev).unwrap();
    let (_ng, _amp) = (no_grad(), autocast());
    let (out, _) = block.forward_with_scene(&input).unwrap();
    assert_eq!((out.dtype(), out.dims()), (input.dtype(), input.dims()));
}

#[test]
fn gpu_eval_train_open_letterbox_borrowed_and_in_place_concat_match_cpu() {
    let (dev, _lock) = gpu!();

    // 1. Folded & fused eval forward + open_on parity
    let x = Tensor::rand_uniform([2, 3, 96, 64], 0.0, 1.0, &mut Rng::seed(1));
    let mut m = folo_model(4, "o2m", None);
    m.eval();
    folo_core::with_no_grad(|| {
        let want = m.forward(&x).unwrap();
        let ids: Vec<_> = m.parameters().iter().map(Tensor::id).collect();
        m.to_device(dev).unwrap();
        assert_eq!((m.device(), m.parameters().iter().map(Tensor::id).collect::<Vec<_>>()), (dev, ids));
        let xg = on_dev(&x, dev);
        for (tag, fuse) in [("folded", false), ("fused", true)] {
            if fuse {
                m.fuse().unwrap();
            }
            let got = m.forward(&xg).unwrap();
            close_tensor(&got.box_raw, &want.box_raw, 2e-3, 2e-3, tag);
            close_tensor(&got.cls_raw, &want.cls_raw, 2e-3, 2e-3, tag);
        }
    });

    let path = TestFile::new("gpu-open", "m.folo");
    folo_model(2, "o2m", None).save(&path).unwrap();
    let (cpu, gm) = (FoloModel::open(&path).unwrap(), FoloModel::open_on(&path, dev).unwrap());
    let (x2, nms) = (
        Tensor::rand_uniform([1, 3, 64, 96], 0., 1., &mut Rng::seed(5)),
        NmsConfig { conf: 0.0, ..Default::default() },
    );
    let (w, g) = (
        &cpu.predict_raw(&x2, &nms).unwrap().images[0],
        &gm.predict_raw(&on_dev(&x2, dev), &nms).unwrap().images[0],
    );
    assert!(gm.device() == dev && !w.detections.is_empty() && g.detections.len() == w.detections.len());
    assert!(w.scores.iter().zip(&g.scores).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) <= 1e-3);

    // 2. Train step forward + backward + BN buffers parity
    let xt = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(2));
    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4., 6., 30., 40.), Xyxy::new(20., 20., 60., 50.)],
            labels: vec![0, 2],
            weights: None,
        },
        ImageTargets { boxes: vec![Xyxy::new(10., 12., 44., 58.)], labels: vec![1], weights: None },
    ];
    let run = |m: &FoloModel, x: &Tensor| {
        let out = m.forward(x).unwrap();
        let loss = detection_loss(&out.box_raw, &out.cls_raw, &out.anchors, &targets, &LossConfig::default())
            .unwrap();
        let grads = loss.total.backward().unwrap();
        (loss.total_value, m.parameters().iter().map(|p| grads.get(p).unwrap().clone()).collect::<Vec<_>>())
    };
    let (cpu_t, mut gpu_t) = (folo_model(3, "o2m", None), folo_model(3, "o2m", None));
    let (cl, cg) = run(&cpu_t, &xt);
    gpu_t.to_device(dev).unwrap();
    let (gl, gg) = run(&gpu_t, &on_dev(&xt, dev));
    assert!((cl - gl).abs() <= 1e-3 * cl.abs());
    for ((c, g), (n, _)) in cg.iter().zip(&gg).zip(cpu_t.named_parameters()) {
        let scale = c.abs().unwrap().max_all().unwrap().item::<f32>().unwrap().max(1e-3);
        close_tensor(g, c, 5e-3 * scale, 5e-3, &n);
    }
    cpu_t
        .named_buffers()
        .iter()
        .zip(gpu_t.named_buffers())
        .for_each(|((n, c), (_, g))| close_tensor(&g, c, 1e-4, 1e-4, n));

    // 3. Exact GPU letterbox & rect batch parity
    type LbCase<'a> = (&'a [(u32, u32)], &'a LetterboxOptions, u32);
    let (square, rect) =
        (LetterboxOptions::default(), LetterboxOptions { stride: Some(32), ..Default::default() });
    let lb_cases: &[LbCase<'_>] = &[
        (&[(640, 640)], &square, 640),
        (&[(301, 211)], &rect, 640),
        (&[(1920, 1080)], &rect, 640),
        (&[(640, 480), (333, 777), (17, 9)], &square, 256),
    ];
    for (k, &(sizes, opts, s)) in lb_cases.iter().enumerate() {
        let imgs: Vec<_> =
            sizes.iter().enumerate().map(|(i, &(w, h))| noisy_image(w, h, (i + k) as u32)).collect();
        let boxes: Vec<_> = imgs.iter().map(|i| Letterbox::compute(i.width, i.height, s, s, opts)).collect();
        assert_bits_eq(
            &letterbox_on_device(&imgs, &boxes, dev).unwrap().unwrap(),
            &letterbox_on_host(&imgs, &boxes).unwrap(),
            &format!("lb {k}"),
        );
    }
    let (_g, mut mr) = (no_grad(), folo_model(2, "o2m", None));
    mr.to_device(dev).unwrap();
    let pr = Predictor::new(mr, PredictConfig { imgsz: 128, ..Default::default() }).unwrap();
    let rimgs: Vec<_> = [(160, 90), (150, 84), (120, 66)]
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| noisy_image(w, h, i as u32))
        .collect();
    let batch = pr.prepare(&rimgs, true).unwrap();
    let out = pr.forward(&batch).unwrap();
    for (i, img) in rimgs.iter().enumerate() {
        let one = pr.prepare(std::slice::from_ref(img), true).unwrap();
        assert_bits_eq(&batch.input.narrow(0, i, 1).unwrap(), &one.input, "rect batch");
        close_tensor(
            &out.cls_raw.narrow(0, i, 1).unwrap(),
            &pr.forward(&one).unwrap().cls_raw,
            1e-3,
            1e-3,
            "rect cls",
        );
    }
}

#[test]
fn fused_forward_concat_in_place_and_upload_submissions() {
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
        assert!(names.iter().all(|n| *n != "copy") && names.iter().any(|n| n.ends_with("gemm_cat")));
        close_tensor(&got.box_raw, &want.box_raw, 2e-3, 2e-3, "box_raw");
        close_tensor(&got.cls_raw, &want.cls_raw, 2e-3, 2e-3, "cls_raw");

        // Repeated detector loads submit weights in 1 submission without forward
        let up_path = TestFile::new("f16-upload", "m.folo");
        folo_model(3, "o2m", Some(0.0)).export(&up_path, FloatDType::F16).unwrap();
        let file = ModelFile::open(&up_path).unwrap();
        ctx.flush();
        for dtype in [DType::F16, DType::F16, DType::F32] {
            let before = ctx.work_stats().submissions;
            let model = FoloModel::from_file_for_inference(&file, dev, dtype).unwrap();
            assert_eq!(ctx.work_stats().submissions - before, 1);
            drop(model);
        }
        ctx.sync().unwrap();
    });
}

#[test]
#[ignore = "uploads more than the device's buffer limit (about 2 GiB)"]
fn letterbox_on_device_splits_a_batch_above_the_buffer_limit() {
    let (dev, _lock) = gpu!();
    let caps = *folo_gpu::GpuContext::shared().unwrap().caps();
    let limit = caps.max_buffer_size.min(caps.max_storage_buffer_binding_size) as usize;
    let (w, h) = (8192u32, (limit / 4 + 1).div_ceil(3 * 8192) as u32);
    let imgs: Vec<_> = (0..4u32)
        .map(|seed| {
            folo_data::Image::from_raw(
                w,
                h,
                (0..3 * w as usize * h as usize)
                    .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 24) as u8)
                    .collect(),
            )
            .unwrap()
        })
        .collect();
    let opts = LetterboxOptions::default();
    let boxes: Vec<_> = imgs.iter().map(|i| Letterbox::compute(i.width, i.height, 128, 128, &opts)).collect();
    assert_bits_eq(
        &letterbox_on_device(&imgs, &boxes, dev).unwrap().unwrap(),
        &letterbox_on_host(&imgs, &boxes).unwrap(),
        "split lb",
    );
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
            box_raw: Tensor::randn([b, 64, a], 0., 2., rng),
            cls_raw: Tensor::randn([b, nc, a], -2.5, 2., rng),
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
        let at_v: Vec<f32> = cpu
            .anchors
            .points
            .iter()
            .map(|p| p[0])
            .chain(cpu.anchors.points.iter().map(|p| p[1]))
            .chain(cpu.anchors.strides.iter().copied())
            .collect();
        let at_t = on_dev(&Tensor::from_vec(at_v, [3, a]).unwrap(), dev);
        let dec = DetectDecode { reg_max: 16, num_classes: nc, conf };
        let words = Tensor::detect_candidates(&gpu.box_raw, &gpu.cls_raw, &at_t, &dec)
            .unwrap()
            .unwrap()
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
                assert!((r[0] as usize, r[1] as usize) == (i, c) && (f32::from_bits(r[2]) - s).abs() <= 1e-6);
                let ok = r[3..]
                    .iter()
                    .map(|&v| f32::from_bits(v))
                    .zip(boxes[i].to_array())
                    .all(|(g, w)| (g - w).abs() <= 1e-3 * (1. + w.abs()));
                assert!(ok);
            }
        }
        for fusion in [BoxFusion::None, BoxFusion::Dfl] {
            let nms = NmsConfig { conf, iou: 0.6, fusion, fusion_iou: 0.5, ..Default::default() };
            for (g, w) in gpu.detections(&nms).unwrap().iter().zip(cpu.detections(&nms).unwrap()) {
                let ok = g.len() == w.len()
                    && g.iter().zip(&w).all(|(x, y)| {
                        x.class == y.class
                            && (x.score - y.score).abs() <= 1e-6
                            && x.bbox
                                .to_array()
                                .iter()
                                .zip(y.bbox.to_array())
                                .all(|(a, b)| (a - b).abs() <= 1e-2)
                    });
                assert!(ok);
            }
        }
    }
}

#[test]
fn f16_export_predictor_cpu_fallback_and_tensor_core_parity() {
    let p_cpu = Predictor::new_f16(folo_model(2, "o2m", Some(0.0)), PredictConfig::default()).unwrap();
    assert!(p_cpu.precision() == Precision::F32 && p_cpu.fallback().is_some_and(|w| w.contains("GPU")));
    assert_eq!(
        ("fp16".parse::<Precision>().unwrap(), "F32".parse::<Precision>().unwrap()),
        (Precision::F16, Precision::F32)
    );
    assert!("int8".parse::<Precision>().is_err());

    let load_pair = |path: &std::path::Path, dev: Device| {
        let mf = ModelFile::open(path).unwrap();
        (
            FoloModel::from_file_for_inference(&mf, dev, DType::F32).unwrap(),
            FoloModel::from_file_for_inference(&mf, dev, DType::F16).unwrap(),
        )
    };
    let f16_rt = |x: &Tensor| x.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();
    {
        let (dev, _lock) = gpu16!();
        let (src, exp, m) = (
            TestFile::new("f16-src", "m.folo"),
            TestFile::new("f16-exp", "m.folo"),
            folo_model(4, "o2m", Some(0.0)),
        );
        m.save(&src).unwrap();
        m.export(&exp, FloatDType::F16).unwrap();
        let (m32, m16) = load_pair(&src, dev);
        let m16_e =
            FoloModel::from_file_for_inference(&ModelFile::open(&exp).unwrap(), dev, DType::F16).unwrap();
        let x = on_dev(&Tensor::rand_uniform([2, 3, 64, 96], 0., 1., &mut Rng::seed(5)), dev);
        assert_decode_gap(&m32, &m16, &f16_rt(&x), None, "f16 vs f32");
        let x16 = x.to_dtype(DType::F16).unwrap();
        assert_eq!(
            m16_e.predict_detections(&x16, &NmsConfig::default()).unwrap(),
            m16.predict_detections(&x16, &NmsConfig::default()).unwrap()
        );
        let (p16, img) = assert_f16_predictor_matches_f32(dev, None, "f16-predict");
        let b = p16.predict_batch(&[img.clone(), img]).unwrap();
        assert_eq!(b[0].detections, b[1].detections);
        let mut mc = folo_model(2, "o2m", Some(0.0));
        mc.to_device(dev).unwrap();
        assert_eq!(
            Predictor::new_f16(mc, PredictConfig { imgsz: 64, ..Default::default() }).unwrap().precision(),
            Precision::F16
        );
    }

    let (dev, ctx, _g) = gpu_tc!();
    let path = TestFile::new("tc-decode", "m.folo");
    folo_model(4, "o2m", Some(0.0)).save(&path).unwrap();
    let (m32, m16) = load_pair(&path, dev);
    let x = f16_rt(&on_dev(&Tensor::rand_uniform([2, 3, 160, 224], 0., 1., &mut Rng::seed(5)), dev));
    assert_decode_gap(&m32, &m16, &x, Some((&ctx, false, true)), "tc vs f32");
    assert_decode_gap(&m16, &m16, &x, Some((&ctx, false, true)), "tc vs f16");
    assert_f16_predictor_matches_f32(dev, Some(&ctx), "tc-predict");
    assert!(ctx.tensor_cores(), "{}", ctx.tensor_cores_status());
}
