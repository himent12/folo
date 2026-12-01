//! Recorded GPU forwards ([`folo_gpu::ForwardPlans`] behind a fused eval-mode `FoloModel`): bit-identical replays,
//! staleness retirement on weight/dtype/context switches, thread safety, refusal modes, and candidate-first plans.

mod common;

use common::gpu::{f32s, gpu_modes, rand_input, with_locked_gpu};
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
    NmsConfig { conf, fusion, max_candidates: usize::MAX, ..NmsConfig::default() }
}

#[test]
fn replays_are_bit_identical_across_shapes_dtypes_and_tensor_cores() {
    with_locked_gpu(|dev, ctx| {
        let _g = no_grad();
        let tc = ctx.tensor_cores();
        for (dtype, cores) in gpu_modes(&ctx, Some(dev)) {
            ctx.set_tensor_cores(cores);
            let mut m = model(dev, 4, 0);
            m.to_dtype(dtype).unwrap();
            for dims in [[1, 3, 64, 96], [1, 3, 96, 64], [16, 3, 64, 64]] {
                let x = rand_input(dims, 3, dev, dtype);
                until_replayed(&m, &x, &unplanned(&m, &x));
            }
        }
        ctx.set_tensor_cores(tc);
    });
}

#[test]
fn two_shapes_two_models_and_two_head_modes_alternate() {
    with_locked_gpu(|dev, _| {
        let _g = no_grad();
        let (a, b) = (model(dev, 4, 0), model(dev, 4, 1));
        let xs =
            [rand_input([1, 3, 64, 64], 1, dev, DType::F32), rand_input([1, 3, 32, 96], 2, dev, DType::F32)];
        let want: Vec<Vec<_>> =
            [&a, &b].iter().map(|m| xs.iter().map(|x| unplanned(m, x)).collect()).collect();
        for r in 0..4 {
            for (mi, m) in [&a, &b].iter().enumerate() {
                for (xi, x) in xs.iter().enumerate() {
                    assert_eq!(bits(m, x), want[mi][xi], "r{r} m{mi} x{xi}");
                }
            }
        }
        assert!(a.plan_replays() >= 4 && b.plan_replays() >= 4);

        let mut cfg = ModelConfig::new("n", 4).unwrap();
        cfg.head = "o2o".into();
        let mut m = FoloModel::new(cfg).unwrap();
        m.fuse().unwrap();
        m.to_device(dev).unwrap();
        let o2o = unplanned(&m, &xs[0]);
        m.set_head_mode(HeadMode::O2m).unwrap();
        let o2m = unplanned(&m, &xs[0]);
        assert_ne!(o2o, o2m);
        for _ in 0..3 {
            m.set_head_mode(HeadMode::O2o).unwrap();
            assert_eq!(bits(&m, &xs[0]), o2o);
            m.set_head_mode(HeadMode::O2m).unwrap();
            assert_eq!(bits(&m, &xs[0]), o2m);
        }
        assert!(m.plan_replays() >= 2, "{:?}", m.plan_refusal());
    });
}

#[test]
fn a_thousand_replays_keep_their_bits_and_results_stay_put() {
    with_locked_gpu(|dev, _| {
        let _g = no_grad();
        let m = model(dev, 4, 0);
        let (x, y) =
            (rand_input([1, 3, 32, 32], 5, dev, DType::F32), rand_input([1, 3, 32, 32], 6, dev, DType::F32));
        let (want_x, want_y) = (unplanned(&m, &x), unplanned(&m, &y));
        until_replayed(&m, &x, &want_x);
        let held = m.forward(&x).unwrap();
        let before = m.plan_replays();
        for i in 0..1000 {
            let o = m.forward(&y).unwrap();
            if i % 250 == 0 {
                drop(o);
                assert_eq!(bits(&m, &y), want_y, "replay {i}");
            }
        }
        assert!(m.plan_replays() >= before + 1000);
        let got: Vec<u32> =
            f32s(&held.box_raw).into_iter().chain(f32s(&held.cls_raw)).map(f32::to_bits).collect();
        assert_eq!(got, want_x);
    });
}

#[test]
fn weight_changes_retire_the_plan() {
    with_locked_gpu(|dev, _| {
        let _g = no_grad();
        let (mut m, mut r) = (model(dev, 4, 0), bare(dev, 4, 0));
        let x = rand_input([1, 3, 64, 64], 7, dev, DType::F32);
        let mut prev = bits(&r, &x);
        until_replayed(&m, &x, &prev);
        let mut check = |m: &mut FoloModel, r: &mut FoloModel, diff: bool| {
            let next = bits(r, &x);
            assert!(!diff || next != prev);
            assert_eq!(not_replayed(m, &x), next);
            until_replayed(m, &x, &next);
            prev = next;
        };
        for t in [&mut m, &mut r] {
            t.backbone.stem.conv.weight.mul_scalar_assign(0.5).unwrap();
        }
        check(&mut m, &mut r, true);
        let old = m.backbone.stem.conv.weight.clone();
        for t in [&mut m, &mut r] {
            t.backbone.stem.conv.weight = t.backbone.stem.conv.weight.mul_scalar(2.0).unwrap();
        }
        check(&mut m, &mut r, true);
        drop(old);
        m.to_device(Device::Cpu).unwrap();
        m.to_device(dev).unwrap();
        check(&mut m, &mut r, false);
        for t in [&mut m, &mut r] {
            t.to_dtype(DType::F16).unwrap();
            t.to_dtype(DType::F32).unwrap();
        }
        check(&mut m, &mut r, true);
    });
}

#[test]
fn context_switches_retire_plans_and_release_frees_them() {
    with_locked_gpu(|dev, ctx| {
        let _g = no_grad();
        let mut m = model(dev, 4, 0);
        m.to_dtype(DType::F16).ok();
        let x = rand_input([1, 3, 64, 64], 8, dev, m.dtype());
        let tc = ctx.tensor_cores();
        let want = unplanned(&m, &x);
        let other = (m.dtype() == DType::F16 && ctx.can_enable_tensor_cores()).then(|| {
            ctx.set_tensor_cores(!tc);
            let o = unplanned(&m, &x);
            ctx.set_tensor_cores(tc);
            o
        });
        until_replayed(&m, &x, &want);
        assert!(ctx.plan_stats().0 >= 1 && ctx.plan_stats().1 > 0);
        if let Some(other) = other {
            ctx.set_tensor_cores(!tc);
            assert_eq!(not_replayed(&m, &x), other);
            until_replayed(&m, &x, &other);
            ctx.set_tensor_cores(tc);
            let b = m.plan_replays();
            assert_eq!((bits(&m, &x), m.plan_replays()), (want.clone(), b + 1));
        }
        ctx.trim_pool();
        let b = m.plan_replays();
        assert!(bits(&m, &x) == want && m.plan_replays() > b);
        ctx.release_memory().unwrap();
        assert_eq!(ctx.plan_stats(), (0, 0));
        until_replayed(&m, &x, &want);
        ctx.set_forward_plans(false);
        let b = m.plan_replays();
        (0..3).for_each(|_| assert_eq!(bits(&m, &x), want));
        assert_eq!(m.plan_replays(), b);
        ctx.set_forward_plans(true);
        until_replayed(&m, &x, &want);
        let held = ctx.plan_stats().0;
        drop(m);
        assert_eq!(ctx.plan_stats().0, held - 1);
    });
}

#[test]
fn threads_forwarding_one_model_get_their_own_results() {
    with_locked_gpu(|dev, _| {
        let m = model(dev, 4, 0);
        let xs: Vec<Tensor> = (0..4).map(|i| rand_input([1, 3, 32, 64], 20 + i, dev, DType::F32)).collect();
        let want: Vec<Vec<u32>> = {
            let _g = no_grad();
            xs.iter().map(|x| unplanned(&m, x)).collect()
        };
        std::thread::scope(|s| {
            for (x, want) in xs.iter().zip(&want) {
                let m = &m;
                s.spawn(move || {
                    let _g = no_grad();
                    (0..100).for_each(|c| assert_eq!(&bits(m, x), want, "call {c}"));
                });
            }
        });
        assert!(m.plan_replays() > 0, "{:?}", m.plan_refusal());
    });
}

#[test]
fn plan_refusals_and_predictor_opt_in() {
    with_locked_gpu(|dev, ctx| {
        let x = rand_input([1, 3, 32, 32], 9, dev, DType::F32);
        // Gradients enabled & training mode both refuse planning.
        let m = model(dev, 4, 0);
        (0..4).for_each(|_| {
            let _ = m.forward(&x).unwrap();
        });
        assert_eq!(m.plan_replays(), 0);
        let _g = no_grad();
        m.train();
        (0..4).for_each(|_| {
            let _ = m.forward(&x).unwrap();
        });
        assert_eq!(m.plan_replays(), 0);

        // Tracing refuses planning.
        let m = model(dev, 4, 0);
        let want = bits(&m, &x);
        ctx.trace_begin();
        (0..4).for_each(|_| assert_eq!(bits(&m, &x), want));
        assert!(!ctx.trace_end().is_empty() && m.plan_replays() == 0);

        // Standalone model has plans off; Predictor enables them.
        let m = bare(dev, 4, 0);
        (0..4).for_each(|_| {
            let _ = m.forward(&x).unwrap();
        });
        assert_eq!((m.plan_replays(), m.plan_refusal()), (0, None));
        let pred = Predictor::new(m, PredictConfig::default()).unwrap();
        (0..4).for_each(|_| {
            let _ = pred.model().forward(&x).unwrap();
        });
        assert!(pred.model().plan_replays() > 0, "{:?}", pred.model().plan_refusal());
    });
}

#[test]
fn candidate_first_replays_are_bit_identical_with_and_without_dfl_precisions() {
    with_locked_gpu(|dev, ctx| {
        let _g = no_grad();
        let tc = ctx.tensor_cores();
        for (dtype, cores) in gpu_modes(&ctx, Some(dev)) {
            ctx.set_tensor_cores(cores);
            let (mut m, mut r) = (scored(model(dev, 4, 0)), scored(bare(dev, 4, 0)));
            m.to_dtype(dtype).unwrap();
            r.to_dtype(dtype).unwrap();
            for dims in [[1, 3, 64, 96], [2, 3, 96, 64]] {
                let x = rand_input(dims, 12, dev, dtype);
                for (fusion, score) in [
                    (BoxFusion::None, ScoreRule::None),
                    (BoxFusion::Dfl, ScoreRule::None),
                    (BoxFusion::None, ScoreRule::DflRepulse),
                    (BoxFusion::Dfl, ScoreRule::DflRepulse),
                    (BoxFusion::Sebf, ScoreRule::DflCgr),
                ] {
                    let nms = NmsConfig { score, ..low_conf(0.3, fusion) };
                    let want = cand_bits(&r.predict_candidates(&x, &nms).unwrap());
                    assert!(want.iter().all(|v| v.len() > 5));
                    assert_replays(&m, || cand_bits(&m.predict_candidates(&x, &nms).unwrap()), &want);
                }
            }
            assert_eq!(r.plan_replays(), 0);
        }
        ctx.set_tensor_cores(tc);
    });
}

#[test]
fn a_threshold_change_gets_its_own_candidate_plan() {
    with_locked_gpu(|dev, _| {
        let _g = no_grad();
        let (m, r) = (scored(model(dev, 4, 0)), scored(bare(dev, 4, 0)));
        let x = rand_input([1, 3, 64, 64], 13, dev, DType::F32);
        let (a, b) = (low_conf(0.45, BoxFusion::None), low_conf(0.5, BoxFusion::None));
        let cands = |m: &FoloModel, nms: &NmsConfig| cand_bits(&m.predict_candidates(&x, nms).unwrap());
        let (want_a, want_b) = (cands(&r, &a), cands(&r, &b));
        assert_ne!(want_a, want_b);
        assert_replays(&m, || cands(&m, &a), &want_a);
        let before = m.plan_replays();
        assert_eq!((cands(&m, &b), m.plan_replays()), (want_b.clone(), before));
        assert_replays(&m, || cands(&m, &b), &want_b);
        let before = m.plan_replays();
        assert_eq!((cands(&m, &a), m.plan_replays()), (want_a, before + 1));
    });
}

#[test]
fn an_image_over_its_slots_is_answered_by_the_dense_head_after_a_replay() {
    with_locked_gpu(|dev, _| {
        let _g = no_grad();
        let (m, r) = (model(dev, 4, 0), bare(dev, 4, 0));
        let x = rand_input([1, 3, 320, 320], 14, dev, DType::F32);
        for fusion in [BoxFusion::None, BoxFusion::Dfl] {
            let nms = low_conf(0.0, fusion);
            let got = r.predict_candidates(&x, &nms).unwrap();
            assert!(got[0].cands.iter().filter(|c| c.anchor < 1600).count() > 1024);
            assert_replays(&m, || cand_bits(&m.predict_candidates(&x, &nms).unwrap()), &cand_bits(&got));
        }
    });
}

#[test]
fn dfl_bins_follow_a_context_registered_again_at_the_same_device() {
    with_locked_gpu(|_, _| {
        let _g = no_grad();
        let (dev, nms, mut first) = (Device::Gpu(7), low_conf(0.3, BoxFusion::Dfl), None);
        for round in 0..2 {
            folo_gpu::register(GpuContext::new().unwrap(), dev).unwrap();
            let m = scored(model(dev, 4, 0));
            let x = rand_input([1, 3, 64, 96], 12, dev, DType::F32);
            let got = cand_bits(&m.predict_candidates(&x, &nms).unwrap());
            assert!(got[0].len() > 5, "round {round}");
            match &first {
                None => first = Some(got),
                Some(want) => assert_eq!(&got, want),
            }
        }
    });
}
