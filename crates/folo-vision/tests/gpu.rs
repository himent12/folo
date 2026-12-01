//! The FOLO detector on the GPU against the CPU: eval forward (folded and fused), train-mode forward + loss +
//! backward, `.folo` loading straight onto the device, GPU letterbox, and fused device candidate decode + NMS.

mod common;

use common::gpu::{close_tensor, f32s, folo_model, gpu_dev, noisy_image, on_dev};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_data::{Letterbox, LetterboxOptions};
use folo_nn::Module;
use folo_test_support::TestFile;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, LossConfig, detection_loss};
use folo_vision::model::{FoloModel, HeadMode, HeadOutput, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor, letterbox_on_device, letterbox_on_host};

macro_rules! gpu {
    () => {
        match gpu_dev() {
            Some(d) => d,
            None => return,
        }
    };
}

#[test]
fn eval_forward_matches_cpu() {
    let dev = gpu!();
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
    let dev = gpu!();
    let x = Tensor::rand_uniform([2, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(2));
    let targets = vec![
        ImageTargets {
            boxes: vec![Xyxy::new(4.0, 6.0, 30.0, 40.0), Xyxy::new(20.0, 20.0, 60.0, 50.0)],
            labels: vec![0, 2],
        },
        ImageTargets { boxes: vec![Xyxy::new(10.0, 12.0, 44.0, 58.0)], labels: vec![1] },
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
    for ((c, g), (n, _)) in cg.iter().zip(&gg).zip(cpu.named_parameters()) {
        assert_eq!(g.device(), dev);
        let scale = c.abs().unwrap().max_all().unwrap().item::<f32>().unwrap().max(1e-3);
        close_tensor(g, c, 5e-3 * scale, 5e-3, &format!("grad {n}"));
    }
    for ((n, c), (_, g)) in cpu.named_buffers().iter().zip(gm.named_buffers()) {
        close_tensor(&g, c, 1e-4, 1e-4, n);
    }
}

#[test]
fn open_on_device_matches_cpu_predictions() {
    let dev = gpu!();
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
    let dev = gpu!();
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
        assert!(f32s(&got).iter().zip(f32s(&want)).all(|(a, b)| a.to_bits() == b.to_bits()), "case {k}");
    }
}

#[test]
fn rect_batch_on_device_matches_single_images() {
    let dev = gpu!();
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
        let (a, b) = (f32s(&batch.input.narrow(0, i, 1).unwrap()), f32s(&one.input));
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "image {i}");
        let single = p.forward(&one).unwrap();
        close_tensor(&out.box_raw.narrow(0, i, 1).unwrap(), &single.box_raw, 1e-3, 1e-3, "box_raw");
        close_tensor(&out.cls_raw.narrow(0, i, 1).unwrap(), &single.cls_raw, 1e-3, 1e-3, "cls_raw");
    }
}

#[test]
#[ignore = "uploads more than the device's buffer limit (about 2 GiB)"]
fn letterbox_on_device_splits_a_batch_above_the_buffer_limit() {
    let dev = gpu!();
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
    let want = f32s(&letterbox_on_host(&imgs, &boxes).unwrap());
    let got = f32s(&letterbox_on_device(&imgs, &boxes, dev).unwrap().expect("GPU letterbox"));
    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn device_candidates_and_detections_match_cpu() {
    use folo_core::DetectDecode;
    use folo_vision::fusion::BoxFusion;
    let dev = gpu!();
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
