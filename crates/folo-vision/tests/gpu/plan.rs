//! Recorded GPU forwards (`folo_gpu::ForwardPlans` behind a fused eval-mode `FoloModel`).

use crate::common::gpu::{f32s, gpu_modes, rand_input, with_locked_gpu};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_gpu::GpuContext;
use folo_nn::Module;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::{FoloModel, HeadMode, ImageCandidates, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor};

fn bare(dev: Device, nc: usize, seed: u64) -> FoloModel {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", nc).unwrap(), &mut Rng::seed(seed)).unwrap();
    m.fuse().unwrap();
    m.to_device(dev).unwrap();
    m
}
fn model(dev: Device, nc: usize, seed: u64) -> FoloModel {
    let m = bare(dev, nc, seed);
    m.set_forward_plans(true);
    m
}
fn scored(m: FoloModel) -> FoloModel {
    let _g = no_grad();
    for t in m.named_tensors() {
        if t.name.contains("cls") && t.name.ends_with(".out.bias") {
            t.tensor.copy_from(&t.tensor.zeros_like().unwrap()).unwrap();
        }
    }
    m
}
fn bits(m: &FoloModel, x: &Tensor) -> Vec<u32> {
    let o = m.forward(x).unwrap();
    [&o.box_raw, &o.cls_raw]
        .into_iter()
        .flat_map(|t| f32s(&t.to_dtype(DType::F32).unwrap()).into_iter().map(f32::to_bits))
        .collect()
}
fn unplanned(m: &FoloModel, x: &Tensor) -> Vec<u32> {
    m.set_forward_plans(false);
    let b = bits(m, x);
    m.set_forward_plans(true);
    b
}
#[track_caller]
fn assert_replays<T: PartialEq + std::fmt::Debug>(m: &FoloModel, mut run: impl FnMut() -> T, want: &T) {
    let before = m.plan_replays();
    for call in 0..3 {
        assert_eq!(&run(), want, "call {call}");
    }
    assert!(m.plan_replays() > before, "no replay: {:?}", m.plan_refusal());
}
#[track_caller]
fn until_replayed(m: &FoloModel, x: &Tensor, want: &[u32]) {
    assert_replays(m, || bits(m, x), &want.to_vec());
}
#[track_caller]
fn not_replayed(m: &FoloModel, x: &Tensor) -> Vec<u32> {
    let before = m.plan_replays();
    let b = bits(m, x);
    assert_eq!(m.plan_replays(), before, "stale plan answered");
    b
}
fn cand_bits(c: &[ImageCandidates]) -> Vec<Vec<u32>> {
    c.iter()
        .map(|ic| {
            let mut v = Vec::new();
            for c in &ic.cands {
                v.extend([c.anchor, c.class, c.score.to_bits()]);
                v.extend(c.bbox.to_array().map(f32::to_bits));
            }
            v.push(u32::MAX);
            for opt in [&ic.precisions, &ic.bin_precisions] {
                opt.iter().flatten().for_each(|p| v.extend(p.map(f32::to_bits)));
                v.push(opt.is_some() as u32);
            }
            for opt in [&ic.entropies, &ic.strides] {
                opt.iter().flatten().for_each(|f| v.push(f.to_bits()));
                v.push(opt.is_some() as u32);
            }
            v
        })
        .collect()
}
fn low_conf(conf: f32, fusion: BoxFusion) -> NmsConfig {
    NmsConfig { conf, fusion, max_candidates: usize::MAX, ..Default::default() }
}

#[test]
fn dense_forward_plans_shapes_modes_retirement_threads_and_refusals() {
    with_locked_gpu(|dev, ctx| {
        let (_g, tc) = (no_grad(), ctx.tensor_cores());
        // 1. Bit-identical across shapes, dtypes, and tensor cores
        for (dtype, cores) in gpu_modes(&ctx, Some(dev)) {
            ctx.set_tensor_cores(cores);
            let mut m = model(dev, 4, 0);
            m.to_dtype(dtype).unwrap();
            for dims in [[1, 3, 64, 96], [16, 3, 64, 64]] {
                let x = rand_input(dims, 3, dev, dtype);
                until_replayed(&m, &x, &unplanned(&m, &x));
            }
        }
        ctx.set_tensor_cores(tc);

        // 2. Alternating shapes, models, and O2O/O2M head modes + held output safety
        let (a, b) = (model(dev, 4, 0), model(dev, 4, 1));
        let xs =
            [rand_input([1, 3, 64, 64], 1, dev, DType::F32), rand_input([1, 3, 32, 96], 2, dev, DType::F32)];
        let want: Vec<Vec<_>> =
            [&a, &b].iter().map(|m| xs.iter().map(|x| unplanned(m, x)).collect()).collect();
        for _ in 0..4 {
            for (mi, m) in [&a, &b].iter().enumerate() {
                for (xi, x) in xs.iter().enumerate() {
                    assert_eq!(bits(m, x), want[mi][xi]);
                }
            }
        }
        assert!(a.plan_replays() >= 4 && b.plan_replays() >= 4);

        let held = a.forward(&xs[0]).unwrap();
        let y = rand_input([1, 3, 64, 64], 6, dev, DType::F32);
        let wy = unplanned(&a, &y);
        for i in 0..200 {
            let o = a.forward(&y).unwrap();
            if i % 50 == 0 {
                drop(o);
                assert_eq!(bits(&a, &y), wy);
            }
        }
        let held_bits: Vec<u32> =
            f32s(&held.box_raw).into_iter().chain(f32s(&held.cls_raw)).map(f32::to_bits).collect();
        assert_eq!(held_bits, want[0][0]);

        let mut cfg = ModelConfig::new("n", 4).unwrap();
        cfg.head = "o2o".into();
        let mut mo = FoloModel::new(cfg).unwrap();
        mo.fuse().unwrap();
        mo.to_device(dev).unwrap();
        let o2o = unplanned(&mo, &xs[0]);
        mo.set_head_mode(HeadMode::O2m).unwrap();
        let o2m = unplanned(&mo, &xs[0]);
        assert_ne!(o2o, o2m);
        for _ in 0..3 {
            mo.set_head_mode(HeadMode::O2o).unwrap();
            assert_eq!(bits(&mo, &xs[0]), o2o);
            mo.set_head_mode(HeadMode::O2m).unwrap();
            assert_eq!(bits(&mo, &xs[0]), o2m);
        }
        assert!(mo.plan_replays() >= 2);

        // 3. Weight/device/dtype mutations and context switches/release retire plans
        let (mut m, mut r) = (model(dev, 4, 0), bare(dev, 4, 0));
        let x7 = rand_input([1, 3, 64, 64], 7, dev, DType::F32);
        let mut prev = bits(&r, &x7);
        until_replayed(&m, &x7, &prev);
        let mut check_retire = |m: &mut FoloModel, r: &mut FoloModel, diff: bool| {
            let next = bits(r, &x7);
            assert!(!diff || next != prev);
            assert_eq!(not_replayed(m, &x7), next);
            until_replayed(m, &x7, &next);
            prev = next;
        };
        for t in [&mut m, &mut r] {
            t.backbone.stem.conv.weight.mul_scalar_assign(0.5).unwrap();
        }
        check_retire(&mut m, &mut r, true);
        let old = m.backbone.stem.conv.weight.clone();
        for t in [&mut m, &mut r] {
            t.backbone.stem.conv.weight = t.backbone.stem.conv.weight.mul_scalar(2.0).unwrap();
        }
        check_retire(&mut m, &mut r, true);
        drop(old);
        m.to_device(Device::Cpu).unwrap();
        m.to_device(dev).unwrap();
        check_retire(&mut m, &mut r, false);
        ctx.trim_pool();
        let b0 = m.plan_replays();
        assert!(bits(&m, &x7) == prev && m.plan_replays() > b0);
        ctx.release_memory().unwrap();
        assert_eq!(ctx.plan_stats(), (0, 0));
        until_replayed(&m, &x7, &prev);
        ctx.set_forward_plans(false);
        let b1 = m.plan_replays();
        (0..3).for_each(|_| assert_eq!(bits(&m, &x7), prev));
        assert_eq!(m.plan_replays(), b1);
        ctx.set_forward_plans(true);
        let tc0 = ctx.tensor_cores();
        ctx.set_tensor_cores(!tc0);
        assert!(bits(&m, &x7).len() == prev.len());
        ctx.set_tensor_cores(tc0);
        let held = ctx.plan_stats().0;
        drop(m);
        assert!(ctx.plan_stats().0 < held || held == 0);

        // 4. Multi-threaded forwarding on one model + refusals (grad, train, trace) + Predictor opt-in
        let mt = model(dev, 4, 0);
        let mxs: Vec<_> = (0..4).map(|i| rand_input([1, 3, 32, 64], 20 + i, dev, DType::F32)).collect();
        let mwant: Vec<_> = mxs.iter().map(|x| unplanned(&mt, x)).collect();
        std::thread::scope(|s| {
            for (x, w) in mxs.iter().zip(&mwant) {
                let mt = &mt;
                s.spawn(move || {
                    let _g = no_grad();
                    (0..30).for_each(|_| assert_eq!(&bits(mt, x), w));
                });
            }
        });
        assert!(mt.plan_replays() > 0);
        let x9 = rand_input([1, 3, 32, 32], 9, dev, DType::F32);
        let mr = model(dev, 4, 0);
        mr.train();
        (0..4).for_each(|_| {
            let _ = mr.forward(&x9).unwrap();
        });
        assert_eq!(mr.plan_replays(), 0);
        // Trace refusal
        let mtr = model(dev, 4, 0);
        ctx.trace_begin();
        (0..4).for_each(|_| {
            let _ = mtr.forward(&x9).unwrap();
        });
        let _ = ctx.trace_end();
        assert_eq!(mtr.plan_replays(), 0);
        // Autograd-enabled refusal (explicitly drop _g or run inside with_grad)
        let mg = model(dev, 4, 0);
        let xg_req = x9.detach().requires_grad_();
        folo_core::with_grad(|| {
            for _ in 0..4 {
                let _ = mg.forward(&xg_req).unwrap();
            }
        });
        assert_eq!(mg.plan_replays(), 0);
        let mp = bare(dev, 4, 0);
        let pred = Predictor::new(mp, PredictConfig::default()).unwrap();
        (0..4).for_each(|_| {
            let _ = pred.model().forward(&x9).unwrap();
        });
        assert!(pred.model().plan_replays() > 0);
    });
}

#[test]
fn candidate_first_forward_plans_dfl_thresholds_overflow_and_reregister() {
    with_locked_gpu(|dev, ctx| {
        let (_g, tc) = (no_grad(), ctx.tensor_cores());
        for (dtype, cores) in gpu_modes(&ctx, Some(dev)) {
            ctx.set_tensor_cores(cores);
            let (mut m, mut r) = (scored(model(dev, 4, 0)), scored(bare(dev, 4, 0)));
            m.to_dtype(dtype).unwrap();
            r.to_dtype(dtype).unwrap();
            let x = rand_input([2, 3, 96, 64], 12, dev, dtype);
            for (fusion, score) in [
                (BoxFusion::None, ScoreRule::None),
                (BoxFusion::Dfl, ScoreRule::None),
                (BoxFusion::Dfl, ScoreRule::DflRepulse),
                (BoxFusion::Sebf, ScoreRule::DflCgr),
            ] {
                let nms = NmsConfig { score, ..low_conf(0.3, fusion) };
                let want = cand_bits(&r.predict_candidates(&x, &nms).unwrap());
                assert!(want.iter().all(|v| v.len() > 5));
                assert_replays(&m, || cand_bits(&m.predict_candidates(&x, &nms).unwrap()), &want);
            }
            assert_eq!(r.plan_replays(), 0);
        }
        ctx.set_tensor_cores(tc);

        // Threshold change gets its own plan + overflow fallback to dense head
        let (m, r) = (scored(model(dev, 4, 0)), scored(bare(dev, 4, 0)));
        let x13 = rand_input([1, 3, 64, 64], 13, dev, DType::F32);
        let (ca, cb) = (low_conf(0.45, BoxFusion::None), low_conf(0.5, BoxFusion::None));
        let (wa, wb) = (
            cand_bits(&r.predict_candidates(&x13, &ca).unwrap()),
            cand_bits(&r.predict_candidates(&x13, &cb).unwrap()),
        );
        assert_ne!(wa, wb);
        assert_replays(&m, || cand_bits(&m.predict_candidates(&x13, &ca).unwrap()), &wa);
        assert_replays(&m, || cand_bits(&m.predict_candidates(&x13, &cb).unwrap()), &wb);
        let b0 = m.plan_replays();
        assert_eq!((cand_bits(&m.predict_candidates(&x13, &ca).unwrap()), m.plan_replays()), (wa, b0 + 1));

        let x320 = rand_input([1, 3, 320, 320], 14, dev, DType::F32);
        for fusion in [BoxFusion::None, BoxFusion::Dfl] {
            let nms = low_conf(0.0, fusion);
            let got = r.predict_candidates(&x320, &nms).unwrap();
            assert!(got[0].cands.iter().filter(|c| c.anchor < 1600).count() > 1024);
            assert_replays(&m, || cand_bits(&m.predict_candidates(&x320, &nms).unwrap()), &cand_bits(&got));
        }

        // Re-registered context at same device slot refreshes DFL bin cache
        let (dev7, nms, mut first) = (Device::Gpu(7), low_conf(0.3, BoxFusion::Dfl), None);
        for _ in 0..2 {
            folo_gpu::register(GpuContext::new().unwrap(), dev7).unwrap();
            let got = cand_bits(
                &scored(model(dev7, 4, 0))
                    .predict_candidates(&rand_input([1, 3, 64, 96], 12, dev7, DType::F32), &nms)
                    .unwrap(),
            );
            assert!(got[0].len() > 5);
            if let Some(w) = &first {
                assert_eq!(&got, w);
            } else {
                first = Some(got);
            }
        }
    });
}
