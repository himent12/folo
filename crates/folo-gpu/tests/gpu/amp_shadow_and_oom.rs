//! Integration tests for `cast_many_f32_to_f16`, `Tensor::prewarm_f16_caches`, optimizer F16 shadow
//! auto-refresh (`AdamW`/`Sgd`/`MuSgd`), and VRAM stats/limits/soft-trim + `ForwardPlans` safety.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, autocast, no_grad};
use folo_gpu::kernels::cast_many::{CastPair, MAX_PAIRS, cast_many_f32_to_f16, cast_many_f32_to_f16_capped};
use folo_gpu::{ForwardPlans, GpuError, is_out_of_memory};
use folo_nn::optim::{AdamW, MuSgd, Optimizer, Sgd, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, Forward, Linear, Module, TensorKind};
use half::f16;

use super::{TEST_LOCK, assert_registered, f16_bits, private_dev, private_no_f16_dev, to_dev, trace_ops};

fn edge_f32_values(len: usize, rng: &mut Rng) -> Vec<f32> {
    let specials: &[f32] = &[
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
        f32::from_bits(0x7fc2_4000),
        f32::from_bits(0xffc0_2000),
        f32::from_bits(0x7f80_0001),
        f32::from_bits(0x7f80_2000),
        f32::from_bits(0x387f_f000),
        f32::from_bits(0x387f_efff),
        f32::from_bits(0x387f_e000),
        f32::from_bits(0x387f_dfff),
        2.0f32.powi(-14),
        -2.0f32.powi(-14),
        2.0f32.powi(-15),
        2.0f32.powi(-24),
        2.0f32.powi(-25),
        2.0f32.powi(-25) * 1.001,
        2.0f32.powi(-26),
        -2.0f32.powi(-26),
        1.0 + 2.0f32.powi(-11),
        1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11),
    ];
    (0..len).map(|i| specials.get(i).copied().unwrap_or_else(|| rng.uniform(-100.0, 100.0))).collect()
}

#[test]
fn cast_many_bit_exact_aligned_odd_edges_and_webgpu_cap() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let mut rng = Rng::seed(2026);
    let sizes = [0, 1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 64, 255, 256, 257, 513, 1023, 1024, 4096];
    let srcs_cpu: Vec<Vec<f32>> = sizes.iter().map(|&n| edge_f32_values(n, &mut rng)).collect();
    let src_bufs: Vec<_> = srcs_cpu.iter().map(|v| ctx.upload(bytemuck::cast_slice(v)).unwrap()).collect();

    for &cap in &[4usize, MAX_PAIRS] {
        let dst_bufs: Vec<_> =
            sizes.iter().map(|&n| ctx.alloc((n * 2).next_multiple_of(4).max(4) as u64).unwrap()).collect();
        let pairs: Vec<CastPair<'_>> = src_bufs
            .iter()
            .zip(&dst_bufs)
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
        let non_empty = sizes.iter().filter(|&&n| n > 0).count();
        let cast_ops = ops.iter().filter(|o| o.name == "cast_many_f32_to_f16").count();
        assert!(cast_ops > 0 && cast_ops <= non_empty / 2, "cap={cap}: got {cast_ops}");

        for ((vals, dst), &n) in srcs_cpu.iter().zip(&dst_bufs).zip(&sizes) {
            if n == 0 {
                continue;
            }
            let raw = ctx.read(dst.raw(), 0, (n * 2).next_multiple_of(4) as u64).unwrap();
            let got: &[u16] = bytemuck::cast_slice(&raw);
            let ref_bits = f16_bits(&to_dev(&Tensor::from_vec(vals.clone(), [n]).unwrap(), dev, DType::F16));
            for (i, &f) in vals.iter().enumerate() {
                assert_eq!(got[i], f16::from_f32(f).to_bits(), "cap={cap} size={n} idx={i}");
                assert_eq!(got[i], ref_bits[i], "cap={cap} size={n} idx={i}: mismatch vs strided::cast");
            }
            if n % 2 == 1 {
                assert_eq!(got[n], 0, "cap={cap} size={n}: trailing halfword padding must be zero");
            }
        }
    }

    // Aliasing rejection before any dispatch.
    let b: Vec<_> = (0..5).map(|_| ctx.alloc(64).unwrap()).collect();
    let p = |s: usize, d: usize, n: usize| CastPair { src: b[s].raw(), dst: b[d].raw(), n };
    for (label, pairs, cap) in [
        ("same-chunk self-alias", vec![p(0, 0, 8), p(1, 1, 8)], MAX_PAIRS),
        ("same-chunk dup dst", vec![p(0, 1, 8), p(0, 1, 8)], MAX_PAIRS),
        ("j_max=1 self-alias", vec![p(0, 1, 8), p(2, 2, 8)], 1),
        ("cross-part dst==src", vec![p(0, 1, 8), p(1, 2, 3)], MAX_PAIRS),
        ("cross-part dup dst", vec![p(0, 1, 8), p(2, 1, 3)], MAX_PAIRS),
        ("cross-chunk dup dst", vec![p(0, 1, 8), p(2, 3, 8), p(4, 1, 8)], 2),
        ("cross-chunk dst==src", vec![p(0, 1, 8), p(2, 3, 8), p(1, 4, 8)], 2),
    ] {
        let (res, ops) = trace_ops(&ctx, || cast_many_f32_to_f16_capped(&ctx, &pairs, cap));
        assert!(matches!(res, Err(GpuError::Shape(_))), "{label}: expected Shape error");
        assert!(ops.is_empty(), "{label}: expected 0 dispatches before alias rejection");
    }
    assert_registered(&ctx, "cast_many");
}

#[test]
fn prewarm_f16_caches_batches_dispatches_and_invalidates_on_write() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if !ctx.caps().shader_f16 {
        return;
    }
    let mut rng = Rng::seed(2027);
    let params: Vec<Tensor> = (0..32)
        .map(|i| {
            let sh: &[usize] = match i % 4 {
                0 => &[16, 8, 3, 3],
                1 => &[32, 16],
                2 => &[17],
                _ => &[3, 5, 3],
            };
            Tensor::randn(sh, 0.0, 1.0, &mut rng).to_device(dev).unwrap()
        })
        .collect();

    let (lazy_f16s, lazy_ops) =
        trace_ops(&ctx, || params.iter().map(|p| p.to_f16_cached().unwrap()).collect::<Vec<_>>());
    let lazy_casts = lazy_ops.iter().filter(|o| o.name.starts_with("cast")).count();
    assert_eq!(lazy_casts, params.len());

    {
        let _g = no_grad();
        for p in &params {
            p.mul_scalar_assign(1.25).unwrap();
            assert!(!p.has_f16_cache());
        }
    }
    let cpu_t = Tensor::randn([8], 0.0, 1.0, &mut rng);
    let f16_t = params[0].to_dtype(DType::F16).unwrap();
    let sub_t = params[1].narrow(0, 1, 4).unwrap();
    let mut prewarm_list: Vec<&Tensor> = params.iter().collect();
    prewarm_list.extend([&params[0], &cpu_t, &f16_t, &sub_t]);

    let (populated, batch_ops) = trace_ops(&ctx, || Tensor::prewarm_f16_caches(&prewarm_list).unwrap());
    assert_eq!(populated, params.len());
    assert!(batch_ops.len() * 4 <= lazy_casts);
    assert!(batch_ops.iter().all(|o| o.name == "cast_many_f32_to_f16"));

    let (hits, hit_ops) = trace_ops(&ctx, || {
        assert_eq!(Tensor::prewarm_f16_caches(&prewarm_list).unwrap(), 0);
        (
            params[1].t().unwrap().to_f16_cached().unwrap(),
            params.iter().map(|p| p.to_f16_cached().unwrap()).collect::<Vec<_>>(),
        )
    });
    assert!(hit_ops.is_empty());
    assert!(hits.0.same_storage(&hits.1[1]));
    for (p, h) in params.iter().zip(&hits.1) {
        assert!(p.has_f16_cache());
        assert_eq!(f16_bits(h), f16_bits(&p.to_dtype(DType::F16).unwrap()));
        assert!(!h.same_storage(&lazy_f16s[0]));
    }

    let replacement = Tensor::full([16, 8, 3, 3], 3.5).to_device(dev).unwrap();
    {
        let _g = no_grad();
        params[0].copy_from(&replacement).unwrap();
        params[2].fill_assign(-2.25).unwrap();
    }
    assert!(!params[0].has_f16_cache() && params[1].has_f16_cache() && !params[2].has_f16_cache());
    let (h0, h1, h2) = (
        params[0].to_f16_cached().unwrap(),
        params[1].to_f16_cached().unwrap(),
        params[2].to_f16_cached().unwrap(),
    );
    assert!(!h0.same_storage(&hits.1[0]) && h1.same_storage(&hits.1[1]) && !h2.same_storage(&hits.1[2]));
    assert!(h0.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 3.5));
    assert!(h2.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == -2.25));

    // Prefix subview before full tensor must not block prewarming full tensor.
    {
        let _g = no_grad();
        params[0].mul_scalar_assign(1.0).unwrap();
    }
    let prefix_sub = params[0].narrow(0, 0, 4).unwrap();
    assert!(prefix_sub.is_contiguous() && prefix_sub.layout().offset() == 0);
    assert_eq!(Tensor::prewarm_f16_caches(&[&prefix_sub, &params[0]]).unwrap(), 1);
    assert!(params[0].has_f16_cache());

    // `!shader_f16` context: strict no-op.
    if let Some((dev_no16, ctx_no16)) = private_no_f16_dev() {
        assert!(!ctx_no16.caps().shader_f16);
        let t = Tensor::randn([16, 16], 0.0, 1.0, &mut rng).to_device(dev_no16).unwrap();
        let (n, ops) = trace_ops(&ctx_no16, || Tensor::prewarm_f16_caches(&[&t]).unwrap());
        assert_eq!((n, ops.len(), t.has_f16_cache()), (0, 0, false));
    }
}

struct TinyNet {
    convs: [Conv2d; 4],
    fcs: [Linear; 4],
    unused: Tensor,
}

impl TinyNet {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        Self {
            convs: [
                Conv2d::new(Conv2dConfig::new(4, 16, 3).padding(1), &mut rng),
                Conv2d::new(Conv2dConfig::new(16, 16, 3).padding(1), &mut rng),
                Conv2d::new(Conv2dConfig::new(16, 17, 1), &mut rng),
                Conv2d::new(Conv2dConfig::new(17, 16, 1), &mut rng),
            ],
            fcs: [
                Linear::new(16, 16, true, &mut rng),
                Linear::new(16, 17, true, &mut rng),
                Linear::new(17, 16, true, &mut rng),
                Linear::new(16, 8, true, &mut rng),
            ],
            unused: Tensor::randn([8, 8], 0.0, 1.0, &mut rng).requires_grad_(),
        }
    }

    fn forward_net(&self, x: &Tensor) -> Tensor {
        let mut y = x.clone();
        for c in &self.convs {
            y = c.forward(&y).unwrap().silu().unwrap();
        }
        y = y.sum(3, false).unwrap().sum(2, false).unwrap().mul_scalar(1.0 / 64.0).unwrap();
        for fc in &self.fcs[..3] {
            y = fc.forward(&y).unwrap().silu().unwrap();
        }
        self.fcs[3].forward(&y).unwrap()
    }
}

impl Module for TinyNet {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("unused", &self.unused, TensorKind::Parameter);
    }
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, c) in self.convs.iter().enumerate() {
            f(&format!("c{}", i + 1), c);
        }
        for (i, fc) in self.fcs.iter().enumerate() {
            f(&format!("fc{}", i + 1), fc);
        }
    }
}

#[test]
fn optimizers_auto_refresh_f16_shadows_with_zero_forward_weight_casts_and_parity() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    if !ctx.caps().shader_f16 {
        return;
    }

    let loss_of = |y: &Tensor| y.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap();
    for kind in ["adamw", "sgd", "musgd"] {
        let (mut net_gpu, mut net_lazy, net_cpu) = (TinyNet::new(901), TinyNet::new(901), TinyNet::new(901));
        net_gpu.to_device(dev).unwrap();
        net_lazy.to_device(dev).unwrap();
        let make_opt = |m: &TinyNet| -> Box<dyn Optimizer> {
            let g = StandardGroups::from_module(m).into_groups(1e-2, 0.9, 1e-3);
            match kind {
                "adamw" => Box::new(AdamW::new(g).unwrap()),
                "sgd" => Box::new(Sgd::new(g).unwrap()),
                _ => Box::new(MuSgd::new(g).unwrap()),
            }
        };
        let (mut opt_gpu, mut opt_lazy, mut opt_cpu) =
            (make_opt(&net_gpu), make_opt(&net_lazy), make_opt(&net_cpu));
        let x_cpu = Tensor::randn([2, 4, 8, 8], 0.0, 0.5, &mut Rng::seed(77));
        let x_gpu_f16 = to_dev(&x_cpu, dev, DType::F16);

        let grads1 = {
            let _ac = autocast();
            loss_of(&net_gpu.forward_net(&x_gpu_f16))
        }
        .backward()
        .unwrap();
        let (step_res, step_ops) = trace_ops(&ctx, || opt_gpu.step(&grads1));
        step_res.unwrap();
        let many = step_ops.iter().filter(|o| o.name == "cast_many_f32_to_f16").count();
        let single = step_ops.iter().filter(|o| matches!(o.name, "cast_f16_vec4" | "cast_any")).count();
        assert!((1..=4).contains(&many) && single == 0, "{kind}: many={many} single={single}");
        assert!(
            net_gpu.convs[0].weight.has_f16_cache()
                && net_gpu.fcs[3].weight.has_f16_cache()
                && !net_gpu.unused.has_f16_cache()
        );

        let (out2, fwd_ops) = trace_ops(&ctx, || {
            let _ac = autocast();
            net_gpu.forward_net(&x_gpu_f16)
        });
        assert!(
            fwd_ops.iter().all(|o| !matches!(o.name, "cast_f16_vec4" | "cast_any" | "cast_many_f32_to_f16"))
        );
        let loss2 = loss_of(&out2);
        opt_gpu.step(&loss2.backward().unwrap()).unwrap();

        // Bit-for-bit parity vs invalidated lazy path.
        let lazy_g1 = {
            let _ac = autocast();
            loss_of(&net_lazy.forward_net(&x_gpu_f16))
        }
        .backward()
        .unwrap();
        opt_lazy.step(&lazy_g1).unwrap();
        {
            let _g = no_grad();
            for p in net_lazy.parameters() {
                p.mul_scalar_assign(1.0).unwrap();
                assert!(!p.has_f16_cache());
            }
        }
        let (lazy_out2, lazy_fwd_ops) = trace_ops(&ctx, || {
            let _ac = autocast();
            net_lazy.forward_net(&x_gpu_f16)
        });
        assert_eq!(
            lazy_fwd_ops.iter().filter(|o| matches!(o.name, "cast_f16_vec4" | "cast_any")).count(),
            16
        );
        assert_eq!(f16_bits(&out2), f16_bits(&lazy_out2));
        opt_lazy.step(&loss_of(&lazy_out2).backward().unwrap()).unwrap();
        for ((name, pg), (_, pl)) in net_gpu.named_parameters().into_iter().zip(net_lazy.named_parameters()) {
            assert_eq!(pg.to_vec::<f32>().unwrap(), pl.to_vec::<f32>().unwrap(), "{kind}: {name} mismatch");
        }

        // Loss parity vs pure F32 CPU reference.
        let mut cpu_loss2 = 0.0f32;
        for step in 0..2 {
            let lr = loss_of(&net_cpu.forward_net(&x_cpu));
            if step == 1 {
                cpu_loss2 = lr.item::<f32>().unwrap();
            }
            opt_cpu.step(&lr.backward().unwrap()).unwrap();
        }
        assert!((loss2.item::<f32>().unwrap() - cpu_loss2).abs() < 1e-2, "{kind}: loss drift");

        // Non-AMP F32 step must never dispatch `cast_many_f32_to_f16`.
        let mut net_f32 = TinyNet::new(902);
        net_f32.to_device(dev).unwrap();
        let mut opt_f32 = make_opt(&net_f32);
        let g_f32 = loss_of(&net_f32.forward_net(&to_dev(&x_cpu, dev, DType::F32))).backward().unwrap();
        let (res_f32, ops_f32) = trace_ops(&ctx, || opt_f32.step(&g_f32));
        res_f32.unwrap();
        assert!(ops_f32.iter().all(|o| o.name != "cast_many_f32_to_f16"));
    }
}

#[test]
fn vram_limits_soft_trim_and_forward_plan_safety() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    const MIB: u64 = 1 << 20;

    assert!(is_out_of_memory(&GpuError::OutOfMemory("vram".into()).into()));
    for err in [GpuError::Wgpu("v".into()), GpuError::DeviceLost("t".into()), GpuError::Limit("b".into())] {
        assert!(!is_out_of_memory(&err.into()));
    }

    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();
    let v0 = ctx.vram_stats();
    let over = ctx.caps().max_buffer_size.saturating_add(4096);
    assert!(matches!(ctx.alloc(over), Err(GpuError::Limit(_))));
    assert!(matches!(ctx.alloc(u64::MAX - 3), Err(GpuError::Limit(_))));
    let mut fill_ran = false;
    assert!(matches!(ctx.upload_with(over, |_| fill_ran = true), Err(GpuError::Limit(_))));
    assert!(!fill_ran && ctx.vram_stats().live_bytes == v0.live_bytes);

    let mut rng = Rng::seed(3030);
    let mut c1 = Conv2d::new(Conv2dConfig::new(4, 16, 3).padding(1), &mut rng);
    let mut c2 = Conv2d::new(Conv2dConfig::new(16, 8, 3).padding(1), &mut rng);
    c1.to_device(dev).unwrap();
    c2.to_device(dev).unwrap();
    let x = Tensor::randn([2, 4, 16, 16], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let state: Vec<Tensor> = c1.parameters().into_iter().chain(c2.parameters()).collect();
    let plans = ForwardPlans::with_enabled(true);
    let run_plan = || -> Tensor {
        let _g = no_grad();
        plans
            .run::<folo_nn::Error>(&[1], &x, &|f| state.iter().for_each(f), |inp| {
                Ok(vec![c2.forward(&c1.forward(inp)?.silu()?)?])
            })
            .unwrap()
            .pop()
            .unwrap()
    };
    let ref_out = run_plan().to_vec::<f32>().unwrap();
    let _ = (run_plan(), run_plan());
    assert!(ctx.plan_stats().0 >= 1 && plans.replays() >= 1);

    let sentinel_vals: Vec<f32> = (0..65_536).map(|i| (i as f32) * 0.01 - 100.0).collect();
    let sentinel = Tensor::from_vec(sentinel_vals.clone(), [65_536]).unwrap().to_device(dev).unwrap();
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
    assert!(before.pooled_bytes >= 40 * MIB);

    let soft_limit = before.live_bytes + 24 * MIB;
    ctx.set_vram_soft_limit(Some(soft_limit));
    assert_eq!(ctx.vram_stats().soft_limit_bytes, soft_limit);

    let fresh = ctx.alloc(16 * MIB).unwrap();
    let after = ctx.vram_stats();
    assert!(after.pressure_trims > before.pressure_trims && after.pooled_bytes < before.pooled_bytes);
    assert!(after.live_bytes + after.pooled_bytes <= soft_limit);

    assert_eq!(sentinel.to_vec::<f32>().unwrap(), sentinel_vals);
    assert!(ctx.plan_stats().0 >= 1);
    let rep0 = plans.replays();
    assert_eq!(run_plan().to_vec::<f32>().unwrap(), ref_out);
    assert_eq!(plans.replays(), rep0 + 1);

    drop(fresh);
    ctx.set_vram_soft_limit(None);
    if ctx.summary().memory_bytes > 0 {
        assert!(
            ctx.vram_stats().soft_limit_bytes > 0
                && ctx.vram_stats().soft_limit_bytes < ctx.summary().memory_bytes
        );
    }
}
