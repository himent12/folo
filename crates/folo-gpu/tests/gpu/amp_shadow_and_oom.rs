//! Integration tests for `cast_many_f32_to_f16`, `Tensor::prewarm_f16_caches`, optimizer F16 shadow
//! auto-refresh (`AdamW`/`Sgd`/`MuSgd`), and VRAM stats/limits/soft-trim + `ForwardPlans` safety.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, autocast, no_grad};
use folo_gpu::kernels::cast_many::{CastPair, MAX_PAIRS, cast_many_f32_to_f16, cast_many_f32_to_f16_capped};
use folo_gpu::{ForwardPlans, GpuError, is_out_of_memory};
use folo_nn::optim::{AdamW, MuSgd, Optimizer, Sgd, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, Forward, Linear, Module, TensorKind};
use half::f16;

use super::{
    TEST_LOCK, assert_registered, dev_randn, f16_bits, f32s, full_on, gpu_vec, private_dev,
    private_no_f16_dev, to_dev, trace_ops,
};

fn edge_f32s(len: usize, rng: &mut Rng) -> Vec<f32> {
    let sp = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        65504.0,
        -65504.0,
        65519.996,
        -65519.996,
        65520.0,
        -65520.0,
        1e10,
        -1e10,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_0123),
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0x387f_f000),
        f32::from_bits(0x387f_e000),
        2.0f32.powi(-14),
        -2.0f32.powi(-14),
        2.0f32.powi(-24),
        2.0f32.powi(-25),
        2.0f32.powi(-26),
        1.0 + 2.0f32.powi(-11),
        1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11),
    ];
    (0..len).map(|i| sp.get(i).copied().unwrap_or_else(|| rng.uniform(-100.0, 100.0))).collect()
}

#[test]
fn cast_many_and_prewarm_f16_caches() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let mut rng = Rng::seed(2026);

    // 1. cast_many bit-exact across aligned/odd/edge sizes + aliasing rejection.
    let sizes = [0, 1, 2, 3, 4, 7, 16, 257, 4096];
    let srcs: Vec<_> = sizes.iter().map(|&n| edge_f32s(n, &mut rng)).collect();
    let sbufs: Vec<_> = srcs.iter().map(|v| ctx.upload(bytemuck::cast_slice(v)).unwrap()).collect();
    for cap in [4usize, MAX_PAIRS] {
        let dbufs: Vec<_> =
            sizes.iter().map(|&n| ctx.alloc((n * 2).next_multiple_of(4).max(4) as u64).unwrap()).collect();
        let pairs: Vec<_> = sbufs
            .iter()
            .zip(&dbufs)
            .zip(&sizes)
            .map(|((s, d), &n)| CastPair { src: s.raw(), dst: d.raw(), n })
            .collect();
        let (res, ops) = trace_ops(&ctx, || {
            if cap == MAX_PAIRS {
                cast_many_f32_to_f16(&ctx, &pairs)
            } else {
                cast_many_f32_to_f16_capped(&ctx, &pairs, cap)
            }
        });
        res.unwrap();
        ctx.sync().unwrap();
        let cast_ops = ops.iter().filter(|o| o.name == "cast_many_f32_to_f16").count();
        assert!(cast_ops > 0 && cast_ops <= sizes.iter().filter(|&&n| n > 0).count() / 2);
        for ((vals, dst), &n) in srcs.iter().zip(&dbufs).zip(&sizes).filter(|&(_, &n)| n > 0) {
            let raw = ctx.read(dst.raw(), 0, (n * 2).next_multiple_of(4) as u64).unwrap();
            let (got, ref_b): (&[u16], _) =
                (bytemuck::cast_slice(&raw), f16_bits(&gpu_vec(vals.clone(), [n], dev, DType::F16)));
            for (i, &f) in vals.iter().enumerate() {
                assert_eq!((got[i], got[i]), (f16::from_f32(f).to_bits(), ref_b[i]));
            }
            if n % 2 == 1 {
                assert_eq!(got[n], 0);
            }
        }
    }
    let b: Vec<_> = (0..5).map(|_| ctx.alloc(64).unwrap()).collect();
    let p = |s: usize, d: usize, n: usize| CastPair { src: b[s].raw(), dst: b[d].raw(), n };
    for (pairs, cap) in [
        (vec![p(0, 0, 8), p(1, 1, 8)], MAX_PAIRS),
        (vec![p(0, 1, 8), p(0, 1, 8)], MAX_PAIRS),
        (vec![p(0, 1, 8), p(2, 2, 8)], 1),
        (vec![p(0, 1, 8), p(1, 2, 3)], MAX_PAIRS),
        (vec![p(0, 1, 8), p(2, 3, 8), p(4, 1, 8)], 2),
    ] {
        let (res, ops) = trace_ops(&ctx, || cast_many_f32_to_f16_capped(&ctx, &pairs, cap));
        assert!(matches!(res, Err(GpuError::Shape(_))) && ops.is_empty());
    }

    // 2. prewarm_f16_caches batching & write invalidation.
    if ctx.caps().shader_f16 {
        let shapes: [&[usize]; 4] = [&[16, 8, 3, 3], &[32, 16], &[17], &[3, 5, 3]];
        let params: Vec<_> =
            (0..32).map(|i| dev_randn(shapes[i % 4], 1.0, dev, DType::F32, &mut rng)).collect();
        let (lazy, lops) =
            trace_ops(&ctx, || params.iter().map(|p| p.to_f16_cached().unwrap()).collect::<Vec<_>>());
        assert_eq!(lops.iter().filter(|o| o.name.starts_with("cast")).count(), params.len());
        {
            let _g = no_grad();
            for p in &params {
                p.mul_scalar_assign(1.25).unwrap();
                assert!(!p.has_f16_cache());
            }
        }
        let (cpu_t, f16_t, sub_t) = (
            Tensor::randn([8], 0.0, 1.0, &mut rng),
            params[0].to_dtype(DType::F16).unwrap(),
            params[1].narrow(0, 1, 4).unwrap(),
        );
        let mut list: Vec<&Tensor> = params.iter().collect();
        list.extend([&params[0], &cpu_t, &f16_t, &sub_t]);
        let (pop, bops) = trace_ops(&ctx, || Tensor::prewarm_f16_caches(&list).unwrap());
        assert!(
            pop == params.len()
                && bops.len() * 4 <= params.len()
                && bops.iter().all(|o| o.name == "cast_many_f32_to_f16")
        );

        let ((ht, hits), hops) = trace_ops(&ctx, || {
            assert_eq!(Tensor::prewarm_f16_caches(&list).unwrap(), 0);
            (
                params[1].t().unwrap().to_f16_cached().unwrap(),
                params.iter().map(|p| p.to_f16_cached().unwrap()).collect::<Vec<_>>(),
            )
        });
        assert!(hops.is_empty() && ht.same_storage(&hits[1]));
        for (p, h) in params.iter().zip(&hits) {
            assert!(
                p.has_f16_cache()
                    && f16_bits(h) == f16_bits(&p.to_dtype(DType::F16).unwrap())
                    && !h.same_storage(&lazy[0])
            );
        }
        {
            let _g = no_grad();
            params[0].copy_from(&full_on([16, 8, 3, 3], 3.5, DType::F32, dev)).unwrap();
            params[2].fill_assign(-2.25).unwrap();
        }
        assert!(!params[0].has_f16_cache() && params[1].has_f16_cache() && !params[2].has_f16_cache());
        let [h0, h1, h2] = [0, 1, 2].map(|i| params[i].to_f16_cached().unwrap());
        assert!(
            !h0.same_storage(&hits[0])
                && h1.same_storage(&hits[1])
                && !h2.same_storage(&hits[2])
                && f32s(&h0).iter().all(|&v| v == 3.5)
                && f32s(&h2).iter().all(|&v| v == -2.25)
        );
        {
            let _g = no_grad();
            params[0].mul_scalar_assign(1.0).unwrap();
        }
        let psub = params[0].narrow(0, 0, 4).unwrap();
        assert!(
            psub.is_contiguous()
                && psub.layout().offset() == 0
                && Tensor::prewarm_f16_caches(&[&psub, &params[0]]).unwrap() == 1
                && params[0].has_f16_cache()
        );
        if let Some((dev_nf, ctx_nf)) = private_no_f16_dev() {
            let t = dev_randn([16, 16], 1.0, dev_nf, DType::F32, &mut rng);
            let (n, ops) = trace_ops(&ctx_nf, || Tensor::prewarm_f16_caches(&[&t]).unwrap());
            assert_eq!((n, ops.len(), t.has_f16_cache()), (0, 0, false));
        }
    }
    assert_registered(&ctx, "cast_many");
}

struct TinyNet {
    convs: [Conv2d; 4],
    fcs: [Linear; 4],
    unused: Tensor,
}
impl TinyNet {
    fn new(seed: u64) -> Self {
        let mut r = Rng::seed(seed);
        Self {
            convs: [(4, 16, 3, 1), (16, 16, 3, 1), (16, 17, 1, 0), (17, 16, 1, 0)]
                .map(|(ci, co, k, p)| Conv2d::new(Conv2dConfig::new(ci, co, k).padding(p), &mut r)),
            fcs: [(16, 16), (16, 17), (17, 16), (16, 8)].map(|(i, o)| Linear::new(i, o, true, &mut r)),
            unused: Tensor::randn([8, 8], 0.0, 1.0, &mut r).requires_grad_(),
        }
    }
    fn fwd(&self, x: &Tensor) -> Tensor {
        let y = self.convs.iter().fold(x.clone(), |y, c| c.forward(&y).unwrap().silu().unwrap());
        let y = y.sum(3, false).unwrap().sum(2, false).unwrap().mul_scalar(1.0 / 64.0).unwrap();
        self.fcs[3]
            .forward(&self.fcs[..3].iter().fold(y, |y, fc| fc.forward(&y).unwrap().silu().unwrap()))
            .unwrap()
    }
}
impl Module for TinyNet {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("unused", &self.unused, TensorKind::Parameter);
    }
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        self.convs.iter().enumerate().for_each(|(i, c)| f(&format!("c{}", i + 1), c));
        self.fcs.iter().enumerate().for_each(|(i, fc)| f(&format!("fc{}", i + 1), fc));
    }
}

#[test]
fn optimizers_auto_refresh_f16_shadows_and_vram_soft_trim_safety() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };

    // 1. Optimizer F16 shadow auto-refresh parity (AdamW / Sgd / MuSgd).
    if ctx.caps().shader_f16 {
        let loss_of = |y: &Tensor| y.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap();
        let x_cpu = Tensor::randn([2, 4, 8, 8], 0.0, 0.5, &mut Rng::seed(77));
        let x_f16 = to_dev(&x_cpu, dev, DType::F16);
        for kind in ["adamw", "sgd", "musgd"] {
            let (mut ng, mut nl, nc) = (TinyNet::new(901), TinyNet::new(901), TinyNet::new(901));
            ng.to_device(dev).unwrap();
            nl.to_device(dev).unwrap();
            let mk = |m: &TinyNet| -> Box<dyn Optimizer> {
                let g = StandardGroups::from_module(m).into_groups(1e-2, 0.9, 1e-3);
                match kind {
                    "adamw" => Box::new(AdamW::new(g).unwrap()),
                    "sgd" => Box::new(Sgd::new(g).unwrap()),
                    _ => Box::new(MuSgd::new(g).unwrap()),
                }
            };
            let (mut og, mut ol, mut oc) = (mk(&ng), mk(&nl), mk(&nc));
            let g1 = {
                let _ac = autocast();
                loss_of(&ng.fwd(&x_f16))
            }
            .backward()
            .unwrap();
            let (sr, sops) = trace_ops(&ctx, || og.step(&g1));
            sr.unwrap();
            assert!(
                (1..=4).contains(&sops.iter().filter(|o| o.name == "cast_many_f32_to_f16").count())
                    && sops.iter().all(|o| !matches!(o.name, "cast_f16_vec4" | "cast_any"))
            );
            assert!(
                ng.convs[0].weight.has_f16_cache()
                    && ng.fcs[3].weight.has_f16_cache()
                    && !ng.unused.has_f16_cache()
            );
            let (out2, fops) = trace_ops(&ctx, || {
                let _ac = autocast();
                ng.fwd(&x_f16)
            });
            assert!(
                fops.iter().all(|o| !matches!(o.name, "cast_f16_vec4" | "cast_any" | "cast_many_f32_to_f16"))
            );
            let l2 = loss_of(&out2);
            og.step(&l2.backward().unwrap()).unwrap();

            let lg1 = {
                let _ac = autocast();
                loss_of(&nl.fwd(&x_f16))
            }
            .backward()
            .unwrap();
            ol.step(&lg1).unwrap();
            {
                let _g = no_grad();
                for p in nl.parameters() {
                    p.mul_scalar_assign(1.0).unwrap();
                    assert!(!p.has_f16_cache());
                }
            }
            let (lout2, lops) = trace_ops(&ctx, || {
                let _ac = autocast();
                nl.fwd(&x_f16)
            });
            assert_eq!(
                (
                    lops.iter().filter(|o| matches!(o.name, "cast_f16_vec4" | "cast_any")).count(),
                    f16_bits(&out2)
                ),
                (16, f16_bits(&lout2))
            );
            ol.step(&loss_of(&lout2).backward().unwrap()).unwrap();
            for ((_, pg), (_, pl)) in ng.named_parameters().into_iter().zip(nl.named_parameters()) {
                assert_eq!(pg.to_vec::<f32>().unwrap(), pl.to_vec::<f32>().unwrap());
            }
            let mut cl2 = 0.0f32;
            for step in 0..2 {
                let lr = loss_of(&nc.fwd(&x_cpu));
                if step == 1 {
                    cl2 = lr.item::<f32>().unwrap();
                }
                oc.step(&lr.backward().unwrap()).unwrap();
            }
            assert!((l2.item::<f32>().unwrap() - cl2).abs() < 1e-2);

            let mut nf = TinyNet::new(902);
            nf.to_device(dev).unwrap();
            let mut of = mk(&nf);
            let gf = loss_of(&nf.fwd(&to_dev(&x_cpu, dev, DType::F32))).backward().unwrap();
            let (rf, opsf) = trace_ops(&ctx, || of.step(&gf));
            rf.unwrap();
            assert!(opsf.iter().all(|o| o.name != "cast_many_f32_to_f16"));
        }
    }

    // 2. OOM classifier, alloc limits, VRAM soft-trim & ForwardPlans safety.
    const MIB: u64 = 1 << 20;
    assert!(is_out_of_memory(&GpuError::OutOfMemory("v".into()).into()));
    for e in [GpuError::Wgpu("v".into()), GpuError::DeviceLost("t".into()), GpuError::Limit("b".into())] {
        assert!(!is_out_of_memory(&e.into()));
    }
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();
    let (v0, over, mut ran) = (ctx.vram_stats(), ctx.caps().max_buffer_size.saturating_add(4096), false);
    assert!(
        matches!(ctx.alloc(over), Err(GpuError::Limit(_)))
            && matches!(ctx.alloc(u64::MAX - 3), Err(GpuError::Limit(_)))
    );
    assert!(
        matches!(ctx.upload_with(over, |_| ran = true), Err(GpuError::Limit(_)))
            && !ran
            && ctx.vram_stats().live_bytes == v0.live_bytes
    );

    let mut rng = Rng::seed(3030);
    let (mut c1, mut c2) = (
        Conv2d::new(Conv2dConfig::new(4, 16, 3).padding(1), &mut rng),
        Conv2d::new(Conv2dConfig::new(16, 8, 3).padding(1), &mut rng),
    );
    c1.to_device(dev).unwrap();
    c2.to_device(dev).unwrap();
    let (x, state, plans) = (
        dev_randn([2, 4, 16, 16], 1.0, dev, DType::F32, &mut rng),
        c1.parameters().into_iter().chain(c2.parameters()).collect::<Vec<_>>(),
        ForwardPlans::with_enabled(true),
    );
    let run_p = || {
        let _g = no_grad();
        plans
            .run::<folo_nn::Error>(&[1], &x, &|f| state.iter().for_each(f), |i| {
                Ok(vec![c2.forward(&c1.forward(i)?.silu()?)?])
            })
            .unwrap()
            .pop()
            .unwrap()
    };
    let ref_out = run_p().to_vec::<f32>().unwrap();
    let _ = (run_p(), run_p());
    assert!(ctx.plan_stats().0 >= 1 && plans.replays() >= 1);

    let svals: Vec<f32> = (0..65_536).map(|i| i as f32 * 0.01 - 100.0).collect();
    let sentinel = gpu_vec(svals.clone(), [65_536], dev, DType::F32);
    ctx.set_vram_soft_limit(Some(0));
    {
        let temps = [8, 10, 12, 14].map(|m| ctx.alloc(m * MIB).unwrap());
        assert_eq!(
            (ctx.vram_stats().live_bytes, ctx.vram_stats().peak_live_bytes),
            (ctx.pool_stats().live_bytes, ctx.pool_stats().peak_live_bytes)
        );
        drop(temps);
    }
    let before = ctx.vram_stats();
    let soft = before.live_bytes + 24 * MIB;
    assert!(before.pooled_bytes >= 40 * MIB);
    ctx.set_vram_soft_limit(Some(soft));
    assert_eq!(ctx.vram_stats().soft_limit_bytes, soft);
    let fresh = ctx.alloc(16 * MIB).unwrap();
    let after = ctx.vram_stats();
    assert!(
        after.pressure_trims > before.pressure_trims
            && after.pooled_bytes < before.pooled_bytes
            && after.live_bytes + after.pooled_bytes <= soft
    );
    let rep0 = plans.replays();
    assert_eq!(
        (sentinel.to_vec::<f32>().unwrap(), run_p().to_vec::<f32>().unwrap(), plans.replays()),
        (svals, ref_out, rep0 + 1)
    );
    assert!(ctx.plan_stats().0 >= 1);
    drop(fresh);
    ctx.set_vram_soft_limit(None);
    if ctx.summary().memory_bytes > 0 {
        let sl = ctx.vram_stats().soft_limit_bytes;
        assert!(sl > 0 && sl < ctx.summary().memory_bytes);
    }
}
