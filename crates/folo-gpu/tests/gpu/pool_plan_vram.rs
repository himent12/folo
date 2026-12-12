//! GPU integration tests for cross-size `ForwardPlans` aliasing under `poison_uninit(true)`,
//! `BufferPool` 1-bucket-up reuse accounting, and training-wave VRAM soft-limit enforcement.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::ForwardPlans;
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module, Result};

use super::{PoisonGuard, TEST_LOCK, f16_bits, f32_bits, private_dev, to_dev};

const MIB: u64 = 1 << 20;

fn raw_bits(ts: &[Tensor], dt: DType) -> Vec<Vec<u32>> {
    match dt {
        DType::F32 => ts.iter().map(f32_bits).collect(),
        DType::F16 => ts.iter().map(|t| f16_bits(t).into_iter().map(u32::from).collect()).collect(),
        _ => unreachable!(),
    }
}

struct MultiResNet {
    stages: [(Conv2d, GroupNorm, Conv2d, GroupNorm); 4],
    dec: [(Conv2d, GroupNorm); 3],
    out_conv: Conv2d,
}

impl MultiResNet {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        let c =
            |ci, co, k, s, p, r: &mut Rng| Conv2d::new(Conv2dConfig::new(ci, co, k).stride(s).padding(p), r);
        let gn = |ch| GroupNorm::new(8, ch).unwrap();
        let stage = |ci, co, s, r: &mut Rng| (c(ci, co, 3, s, 1, r), gn(co), c(co, co, 3, 1, 1, r), gn(co));
        Self {
            stages: [
                stage(16, 48, 1, &mut rng),
                stage(48, 64, 2, &mut rng),
                stage(64, 96, 2, &mut rng),
                stage(96, 128, 2, &mut rng),
            ],
            dec: [
                (c(224, 96, 3, 1, 1, &mut rng), gn(96)),
                (c(160, 64, 3, 1, 1, &mut rng), gn(64)),
                (c(112, 48, 3, 1, 1, &mut rng), gn(48)),
            ],
            out_conv: c(48, 16, 1, 1, 0, &mut rng),
        }
    }

    fn forward_pyramid(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        let mut skips = Vec::with_capacity(4);
        let mut h = x.clone();
        for (c0, g0, c1, g1) in &self.stages {
            let a = g0.forward(&c0.forward(&h)?)?.silu()?;
            h = g1.forward(&c1.forward(&a)?)?.silu()?;
            skips.push(h.clone());
        }
        let d2 = self.dec[0]
            .1
            .forward(&self.dec[0].0.forward(&Tensor::cat(&[&h.upsample_nearest2d(2)?, &skips[2]], 1)?)?)?
            .silu()?;
        let d1 = self.dec[1]
            .1
            .forward(&self.dec[1].0.forward(&Tensor::cat(&[&d2.upsample_nearest2d(2)?, &skips[1]], 1)?)?)?
            .silu()?;
        let d0 = self.dec[2]
            .1
            .forward(&self.dec[2].0.forward(&Tensor::cat(&[&d1.upsample_nearest2d(2)?, &skips[0]], 1)?)?)?
            .silu()?;
        Ok(vec![self.out_conv.forward(&d0)?, d2])
    }
}

impl Module for MultiResNet {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, (c0, g0, c1, g1)) in self.stages.iter().enumerate() {
            f(&format!("s{i}_c0"), c0);
            f(&format!("s{i}_g0"), g0);
            f(&format!("s{i}_c1"), c1);
            f(&format!("s{i}_g1"), g1);
        }
        for (i, (c, g)) in self.dec.iter().enumerate() {
            f(&format!("d{i}_c"), c);
            f(&format!("d{i}_g"), g);
        }
        f("out_conv", &self.out_conv);
    }
}

#[test]
fn forward_plan_cross_size_aliasing_poisoned_bit_exact_and_saves_vram() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    let _g = no_grad();

    let mut net = MultiResNet::new(404);
    net.to_device(dev).unwrap();
    net.eval();

    let mut rng = Rng::seed(505);
    let x1 = Tensor::randn([2, 16, 64, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let x2 = Tensor::randn([2, 16, 64, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let (ref1, ref2) = (
        raw_bits(&net.forward_pyramid(&x1).unwrap(), DType::F32),
        raw_bits(&net.forward_pyramid(&x2).unwrap(), DType::F32),
    );

    let params = net.parameters();
    let visit = |f: &mut dyn FnMut(&Tensor)| params.iter().for_each(f);
    let plans = ForwardPlans::new();
    for _ in 0..2 {
        assert_eq!(
            raw_bits(&plans.run(&[1], &x1, &visit, |i| net.forward_pyramid(i)).unwrap(), DType::F32),
            ref1
        );
    }
    assert_eq!(plans.refusal(), None);
    let rep1 = plans.run(&[1], &x1, &visit, |i| net.forward_pyramid(i)).unwrap();
    let rep2 = plans.run(&[1], &x2, &visit, |i| net.forward_pyramid(i)).unwrap();
    assert_eq!(plans.replays(), 2);
    assert_eq!(raw_bits(&rep1, DType::F32), ref1);
    assert_eq!(raw_bits(&rep2, DType::F32), ref2);
    assert_eq!(raw_bits(&rep1, DType::F32), ref1, "held replay outputs must stay isolated");

    let (plan_count, plan_pinned) = ctx.plan_stats();
    let plan_exclusive = ctx.memory_usage().plan_bytes;
    assert_eq!(plan_count, 1);

    // 6-stage sequential pyramid across 6 distinct activation classes: verify >= 35% VRAM reduction.
    drop(plans);
    ctx.release_memory().unwrap();
    let mut rng_s = Rng::seed(606);
    let mk_c = |ci, co, k, s, p, r: &mut Rng| {
        let mut c = Conv2d::new(Conv2dConfig::new(ci, co, k).stride(s).padding(p), r);
        c.to_device(dev).unwrap();
        c
    };
    let mk_gn = |c| {
        let mut n = GroupNorm::new(8, c).unwrap();
        n.to_device(dev).unwrap();
        n
    };
    let stages = [
        (mk_c(16, 64, 3, 1, 1, &mut rng_s), mk_c(64, 64, 1, 1, 0, &mut rng_s), mk_gn(64)),
        (mk_c(64, 48, 1, 1, 0, &mut rng_s), mk_c(48, 48, 1, 1, 0, &mut rng_s), mk_gn(48)),
        (mk_c(48, 128, 3, 2, 1, &mut rng_s), mk_c(128, 128, 1, 1, 0, &mut rng_s), mk_gn(128)),
        (mk_c(128, 96, 1, 1, 0, &mut rng_s), mk_c(96, 96, 1, 1, 0, &mut rng_s), mk_gn(96)),
        (mk_c(96, 256, 3, 2, 1, &mut rng_s), mk_c(256, 256, 1, 1, 0, &mut rng_s), mk_gn(256)),
        (mk_c(256, 192, 1, 1, 0, &mut rng_s), mk_c(192, 192, 1, 1, 0, &mut rng_s), mk_gn(192)),
    ];
    let (up0, up1) = (mk_c(192, 48, 1, 1, 0, &mut rng_s), mk_c(48, 16, 1, 1, 0, &mut rng_s));
    let seq_params: Vec<Tensor> = stages
        .iter()
        .flat_map(|(a, b, g)| a.parameters().into_iter().chain(b.parameters()).chain(g.parameters()))
        .chain(up0.parameters())
        .chain(up1.parameters())
        .collect();
    let seq_visit = |f: &mut dyn FnMut(&Tensor)| seq_params.iter().for_each(f);
    let run_seq = |inp: &Tensor| -> Result<Vec<Tensor>> {
        let mut h = inp.clone();
        for (a, b, g) in &stages {
            h = g.forward(&b.forward(&a.forward(&h)?.silu()?)?)?.silu()?;
        }
        let h = up0.forward(&h.upsample_nearest2d(2)?)?.silu()?;
        Ok(vec![up1.forward(&h.upsample_nearest2d(2)?)?])
    };
    let sx1 = Tensor::randn([4, 16, 64, 64], 0.0, 0.5, &mut rng_s).to_device(dev).unwrap();
    let sx2 = Tensor::randn([4, 16, 64, 64], 0.0, 0.5, &mut rng_s).to_device(dev).unwrap();
    let (sref1, sref2) =
        (raw_bits(&run_seq(&sx1).unwrap(), DType::F32), raw_bits(&run_seq(&sx2).unwrap(), DType::F32));

    let seq_plans = ForwardPlans::new();
    for _ in 0..3 {
        assert_eq!(raw_bits(&seq_plans.run(&[2], &sx1, &seq_visit, run_seq).unwrap(), DType::F32), sref1);
    }
    assert_eq!(seq_plans.replays(), 1);
    assert_eq!(raw_bits(&seq_plans.run(&[2], &sx2, &seq_visit, run_seq).unwrap(), DType::F32), sref2);

    let (_, seq_pinned) = ctx.plan_stats();
    let exact_size_lb = 2 * (4 * MIB + 3 * MIB + 2 * MIB + 1536 * 1024 + MIB + 768 * 1024);
    assert!(seq_pinned * 100 <= exact_size_lb * 65, "seq_pinned={seq_pinned} lb={exact_size_lb}");
    assert!(plan_exclusive < 14 * MIB, "plan_exclusive={plan_exclusive} pinned={plan_pinned}");

    if ctx.caps().shader_f16 {
        let mut net_f16 = MultiResNet::new(404);
        net_f16.to_dtype(DType::F16).unwrap();
        net_f16.to_device(dev).unwrap();
        net_f16.eval();
        let (x1_f16, x2_f16) = (x1.to_dtype(DType::F16).unwrap(), x2.to_dtype(DType::F16).unwrap());
        let (r1, r2) = (
            raw_bits(&net_f16.forward_pyramid(&x1_f16).unwrap(), DType::F16),
            raw_bits(&net_f16.forward_pyramid(&x2_f16).unwrap(), DType::F16),
        );
        let p_f16 = net_f16.parameters();
        let plans_f16 = ForwardPlans::new();
        for _ in 0..3 {
            assert_eq!(
                raw_bits(
                    &plans_f16
                        .run(&[3], &x1_f16, &|f| p_f16.iter().for_each(f), |i| net_f16.forward_pyramid(i))
                        .unwrap(),
                    DType::F16
                ),
                r1
            );
        }
        assert_eq!(plans_f16.replays(), 1);
        assert_eq!(
            raw_bits(
                &plans_f16
                    .run(&[3], &x2_f16, &|f| p_f16.iter().for_each(f), |i| net_f16.forward_pyramid(i))
                    .unwrap(),
                DType::F16
            ),
            r2
        );
    }

    // Odd/unaligned multi-stage F32 + F16 cross-size aliasing under `poison_uninit(true)`.
    drop(seq_plans);
    let dts: &[DType] = if ctx.caps().shader_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for (idx, &dtype) in dts.iter().enumerate() {
        ctx.release_memory().unwrap();
        let mut r = Rng::seed(707 + idx as u64);
        let mut cs = [
            Conv2d::new(Conv2dConfig::new(13, 29, 3).padding(1), &mut r),
            Conv2d::new(Conv2dConfig::new(29, 19, 3).stride(2).padding(1), &mut r),
            Conv2d::new(Conv2dConfig::new(19, 14, 3).stride(2).padding(1), &mut r),
            Conv2d::new(Conv2dConfig::new(19, 7, 1), &mut r),
        ];
        for c in &mut cs {
            c.to_dtype(dtype).unwrap();
            c.to_device(dev).unwrap();
            c.eval();
        }
        let odd_params: Vec<Tensor> = cs.iter().flat_map(Module::parameters).collect();
        let run_odd = |inp: &Tensor| -> Result<Vec<Tensor>> {
            let h0 = cs[0].forward(inp)?.silu()?;
            let h1 = cs[1].forward(&h0)?.silu()?;
            let h2 = cs[2].forward(&h1)?.silu()?;
            let mid = h0
                .reshape([29 * 17 * 19])?
                .narrow(0, 0, 1025)?
                .silu()?
                .narrow(0, 0, 513)?
                .add_scalar(0.25)?
                .relu()?;
            let out_1d =
                Tensor::cat(&[&mid, &h2.reshape([14 * 5 * 5])?], 0)?.mul_scalar(0.5)?.add_scalar(-0.1)?;
            Ok(vec![cs[3].forward(&h1)?, out_1d])
        };
        let ox1 = to_dev(&Tensor::randn([1, 13, 17, 19], 0.0, 0.5, &mut r), dev, dtype);
        let ox2 = to_dev(&Tensor::randn([1, 13, 17, 19], 0.0, 0.5, &mut r), dev, dtype);
        let (or1, or2) = (raw_bits(&run_odd(&ox1).unwrap(), dtype), raw_bits(&run_odd(&ox2).unwrap(), dtype));
        let odd_plans = ForwardPlans::new();
        for _ in 0..3 {
            assert_eq!(
                raw_bits(
                    &odd_plans
                        .run(&[4 + idx as u64], &ox1, &|f| odd_params.iter().for_each(f), run_odd)
                        .unwrap(),
                    dtype
                ),
                or1
            );
        }
        assert_eq!((odd_plans.refusal(), odd_plans.replays()), (None, 1));
        assert_eq!(
            raw_bits(
                &odd_plans.run(&[4 + idx as u64], &ox2, &|f| odd_params.iter().for_each(f), run_odd).unwrap(),
                dtype
            ),
            or2
        );
        assert_eq!(odd_plans.replays(), 2);
    }
}

#[test]
fn pool_one_bucket_up_reuse_accounting_and_bounds() {
    let _no_poison = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();

    // 1. 1-bucket-up reuse (4 MiB -> 5 MiB): hit, exact accounting, data integrity.
    let five = ctx.alloc(5 * MIB).unwrap();
    assert_eq!(five.size(), 5 * MIB);
    drop(five);
    let before = ctx.pool_stats();
    assert_eq!((before.live_bytes, before.cached_bytes), (0, 5 * MIB));

    let reused = ctx.alloc(4 * MIB).unwrap();
    let (during, v_during) = (ctx.pool_stats(), ctx.vram_stats());
    assert_eq!((reused.size(), reused.raw().size()), (5 * MIB, 5 * MIB));
    assert_eq!((during.hits, during.misses), (before.hits + 1, before.misses));
    assert_eq!(
        (during.live_bytes, during.cached_bytes, v_during.live_bytes, v_during.pooled_bytes),
        (5 * MIB, 0, 5 * MIB, 0)
    );

    let payload: Vec<u8> = (0..(64 * 1024)).map(|i| ((i * 29 + 7) % 251) as u8).collect();
    ctx.write(&reused, 0, &payload).unwrap();
    assert_eq!(ctx.read(reused.raw(), 0, payload.len() as u64).unwrap(), payload);

    let before_drop = ctx.pool_stats();
    drop(reused);
    assert_eq!(
        (ctx.pool_stats().live_bytes, ctx.pool_stats().cached_bytes),
        (0, before_drop.cached_bytes + 5 * MIB)
    );
    assert_eq!(
        (ctx.vram_stats().live_bytes, ctx.vram_stats().pooled_bytes),
        (0, before_drop.cached_bytes + 5 * MIB)
    );

    // 2. Two buckets up (3 MiB) and below 1 KiB (256 B vs 512 B) must miss.
    let m0 = ctx.pool_stats().misses;
    let three = ctx.alloc(3 * MIB).unwrap();
    assert_eq!((three.size(), ctx.pool_stats().misses), (3 * MIB, m0 + 1));
    drop(three);

    ctx.release_memory().unwrap();
    drop(ctx.alloc(512).unwrap());
    let ms = ctx.pool_stats().misses;
    let b256 = ctx.alloc(256).unwrap();
    assert_eq!((b256.size(), ctx.pool_stats().misses), (256, ms + 1));
    drop(b256);
    assert_eq!((ctx.pool_stats().live_bytes, ctx.vram_stats().live_bytes), (0, 0));

    // 3. ForwardPlans forward + reverse 1-bucket-up input compatibility (4 KiB <-> 5 KiB).
    let _g = no_grad();
    let w = Tensor::full([1024], 2.0f32).to_device(dev).unwrap();
    let x_exact = Tensor::full([1024], 3.0f32).to_device(dev).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&x_exact).unwrap().size(), 4 * 1024);
    let plans = ForwardPlans::new();
    let run = |x: &Tensor| plans.run::<folo_core::Error>(&[99], x, &|f| f(&w), |i| Ok(vec![i.mul(&w)?]));
    for _ in 0..3 {
        assert_eq!(run(&x_exact).unwrap()[0].to_vec::<f32>().unwrap(), vec![6.0; 1024]);
    }
    assert_eq!(plans.replays(), 1);
    ctx.trim_pool();
    drop(ctx.alloc(5 * 1024).unwrap());
    let x_up = Tensor::full([1024], 4.0f32).to_device(dev).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&x_up).unwrap().size(), 5 * 1024);
    let out_up = run(&x_up).unwrap();
    assert_eq!((plans.replays(), out_up[0].to_vec::<f32>().unwrap()), (2, vec![8.0; 1024]));

    drop((x_exact, x_up, out_up, plans));
    ctx.trim_pool();
    drop((ctx.alloc(5 * 1024).unwrap(), ctx.alloc(5 * 1024).unwrap()));
    let x_rec_5k = Tensor::full([1024], 5.0f32).to_device(dev).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&x_rec_5k).unwrap().size(), 5 * 1024);
    let rev_plans = ForwardPlans::new();
    let rev_run =
        |x: &Tensor| rev_plans.run::<folo_core::Error>(&[100], x, &|f| f(&w), |i| Ok(vec![i.mul(&w)?]));
    for _ in 0..2 {
        let out = rev_run(&x_rec_5k).unwrap();
        assert_eq!(
            (folo_gpu::dense_buffer(&out[0]).unwrap().size(), out[0].to_vec::<f32>().unwrap()),
            (5 * 1024, vec![10.0; 1024])
        );
    }
    assert_eq!((rev_plans.refusal(), rev_plans.replays()), (None, 0));
    ctx.trim_pool();
    let x_tight = Tensor::full([1024], 6.0f32).to_device(dev).unwrap();
    let out_tight = rev_run(&x_tight).unwrap();
    assert_eq!((rev_plans.replays(), folo_gpu::dense_buffer(&out_tight[0]).unwrap().size()), (1, 4 * 1024));
    assert_eq!(out_tight[0].to_vec::<f32>().unwrap(), vec![12.0; 1024]);
}

#[test]
fn pool_training_waves_bound_vram_and_enforce_soft_limit() {
    let _no_poison = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();

    let mut net = MultiResNet::new(707);
    net.to_device(dev).unwrap();
    let mut opt = AdamW::new(StandardGroups::from_module(&net).into_groups(1e-3, 0.9, 1e-2)).unwrap();
    let mut rng = Rng::seed(808);
    let train_step = |b: usize, rng: &mut Rng, opt: &mut AdamW| {
        let x = Tensor::randn([b, 16, 64, 64], 0.0, 0.5, rng).to_device(dev).unwrap();
        let outs = net.forward_pyramid(&x).unwrap();
        let loss = outs[0]
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&outs[1].square().unwrap().mean_all().unwrap())
            .unwrap();
        opt.step(&loss.backward().unwrap()).unwrap();
        ctx.sync().unwrap();
    };

    let mut steady_misses = 0u64;
    for step in 0..5 {
        train_step(2, &mut rng, &mut opt);
        let (p, v) = (ctx.pool_stats(), ctx.vram_stats());
        assert_eq!(
            (v.live_bytes, v.pooled_bytes, v.peak_live_bytes),
            (p.live_bytes, p.cached_bytes, p.peak_live_bytes)
        );
        assert!(
            p.peak_live_bytes > 0
                && p.held_bytes() <= p.need_bytes
                && p.peak_held_bytes <= p.peak_live_bytes.saturating_mul(2)
        );
        if step == 2 {
            steady_misses = p.misses;
        } else if step > 2 {
            assert_eq!(p.misses, steady_misses, "step {step}: steady-state training should not thrash");
        }
    }

    let tight_limit = ctx.pool_stats().peak_live_bytes.max(32 * MIB);
    let trims_before = ctx.vram_stats().pressure_trims;
    ctx.set_vram_soft_limit(Some(tight_limit));
    train_step(4, &mut rng, &mut opt);
    let after_spike = ctx.vram_stats();
    assert!(
        after_spike.pressure_trims > trims_before
            && after_spike.live_bytes + after_spike.pooled_bytes <= tight_limit
    );

    drop((opt, net));
    ctx.release_memory().unwrap();
    ctx.set_vram_soft_limit(Some(64 * MIB));
    for wave in 0..4 {
        let sz = (16 + wave * 4) * MIB;
        let (_a, _b) = (ctx.alloc(sz).unwrap(), ctx.alloc(sz).unwrap());
        let v = ctx.vram_stats();
        assert!(v.live_bytes + v.pooled_bytes <= 64 * MIB);
    }
    ctx.set_vram_soft_limit(None);
    ctx.release_memory().unwrap();
}
