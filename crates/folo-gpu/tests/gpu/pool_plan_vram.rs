//! GPU integration tests for cross-size `ForwardPlans` aliasing under `poison_uninit(true)`,
//! `BufferPool` 1-bucket-up reuse accounting, and training-wave VRAM soft-limit enforcement.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::ForwardPlans;
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module, Result};

use super::{
    PoisonGuard, TEST_LOCK, dev_randn, f16_bits, f32_bits, float_dtypes, full_on, private_dev, to_dev,
};

const MIB: u64 = 1 << 20;

fn raw_bits(ts: &[Tensor], dt: DType) -> Vec<Vec<u32>> {
    match dt {
        DType::F32 => ts.iter().map(f32_bits).collect(),
        DType::F16 => ts.iter().map(|t| f16_bits(t).into_iter().map(u32::from).collect()).collect(),
        _ => unreachable!(),
    }
}

#[track_caller]
fn verify_plan_2x(
    key: u64,
    dt: DType,
    x1: &Tensor,
    x2: &Tensor,
    params: &[Tensor],
    run: impl Fn(&Tensor) -> Result<Vec<Tensor>>,
) -> ForwardPlans {
    let (r1, r2) = (raw_bits(&run(x1).unwrap(), dt), raw_bits(&run(x2).unwrap(), dt));
    let plans = ForwardPlans::new();
    let visit = |f: &mut dyn FnMut(&Tensor)| params.iter().for_each(f);
    for _ in 0..2 {
        assert_eq!(raw_bits(&plans.run(&[key], x1, &visit, &run).unwrap(), dt), r1);
    }
    assert_eq!(plans.refusal(), None);
    let rep1 = plans.run(&[key], x1, &visit, &run).unwrap();
    let rep2 = plans.run(&[key], x2, &visit, &run).unwrap();
    assert_eq!(plans.replays(), 2);
    assert_eq!(raw_bits(&rep1, dt), r1);
    assert_eq!(raw_bits(&rep2, dt), r2);
    assert_eq!(raw_bits(&rep1, dt), r1, "held replay outputs must stay isolated");
    plans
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
            stages: [(16, 48, 1), (48, 64, 2), (64, 96, 2), (96, 128, 2)]
                .map(|(ci, co, s)| stage(ci, co, s, &mut rng)),
            dec: [(224, 96), (160, 64), (112, 48)].map(|(ci, co)| (c(ci, co, 3, 1, 1, &mut rng), gn(co))),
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
        let up_dec = |idx: usize, cur: &Tensor, skip: &Tensor| -> Result<Tensor> {
            self.dec[idx]
                .1
                .forward(&self.dec[idx].0.forward(&Tensor::cat(&[&cur.upsample_nearest2d(2)?, skip], 1)?)?)?
                .silu()
                .map_err(Into::into)
        };
        let d2 = up_dec(0, &h, &skips[2])?;
        let d1 = up_dec(1, &d2, &skips[1])?;
        let d0 = up_dec(2, &d1, &skips[0])?;
        Ok(vec![self.out_conv.forward(&d0)?, d2])
    }
}

impl Module for MultiResNet {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, (c0, g0, c1, g1)) in self.stages.iter().enumerate() {
            for (tag, m) in [("c0", c0 as &dyn Module), ("g0", g0), ("c1", c1), ("g1", g1)] {
                f(&format!("s{i}_{tag}"), m);
            }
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
    let mk_c = |ci, co, k, s, p, dt, r: &mut Rng| {
        let mut c = Conv2d::new(Conv2dConfig::new(ci, co, k).stride(s).padding(p), r);
        if dt != DType::F32 {
            c.to_dtype(dt).unwrap();
        }
        c.to_device(dev).unwrap();
        c.eval();
        c
    };
    let mk_gn = |c| {
        let mut n = GroupNorm::new(8, c).unwrap();
        n.to_device(dev).unwrap();
        n
    };
    let mut net = MultiResNet::new(404);
    net.to_device(dev).unwrap();
    net.eval();
    let mut rng = Rng::seed(505);
    let [x1, x2] = [0, 1].map(|_| dev_randn([2, 16, 64, 64], 0.5, dev, DType::F32, &mut rng));
    let plans = verify_plan_2x(1, DType::F32, &x1, &x2, &net.parameters(), |i| net.forward_pyramid(i));
    let ((plan_count, plan_pinned), plan_exclusive) = (ctx.plan_stats(), ctx.memory_usage().plan_bytes);
    assert_eq!(plan_count, 1);

    // 6-stage sequential pyramid across 6 distinct activation classes: verify >= 35% VRAM reduction.
    drop(plans);
    ctx.release_memory().unwrap();
    let mut rng_s = Rng::seed(606);
    let stages = [
        (16, 64, 3, 1, 1),
        (64, 48, 1, 1, 0),
        (48, 128, 3, 2, 1),
        (128, 96, 1, 1, 0),
        (96, 256, 3, 2, 1),
        (256, 192, 1, 1, 0),
    ]
    .map(|(ci, co, k, s, p)| {
        (
            mk_c(ci, co, k, s, p, DType::F32, &mut rng_s),
            mk_c(co, co, 1, 1, 0, DType::F32, &mut rng_s),
            mk_gn(co),
        )
    });
    let (up0, up1) =
        (mk_c(192, 48, 1, 1, 0, DType::F32, &mut rng_s), mk_c(48, 16, 1, 1, 0, DType::F32, &mut rng_s));
    let seq_params: Vec<Tensor> = stages
        .iter()
        .flat_map(|(a, b, g)| a.parameters().into_iter().chain(b.parameters()).chain(g.parameters()))
        .chain(up0.parameters())
        .chain(up1.parameters())
        .collect();
    let run_seq = |inp: &Tensor| -> Result<Vec<Tensor>> {
        let mut h = inp.clone();
        for (a, b, g) in &stages {
            h = g.forward(&b.forward(&a.forward(&h)?.silu()?)?)?.silu()?;
        }
        Ok(vec![up1.forward(&up0.forward(&h.upsample_nearest2d(2)?)?.silu()?.upsample_nearest2d(2)?)?])
    };
    let [sx1, sx2] = [0, 1].map(|_| dev_randn([4, 16, 64, 64], 0.5, dev, DType::F32, &mut rng_s));
    let seq_plans = verify_plan_2x(2, DType::F32, &sx1, &sx2, &seq_params, run_seq);
    let (_, seq_pinned) = ctx.plan_stats();
    let exact_size_lb = 2 * (4 * MIB + 3 * MIB + 2 * MIB + 1536 * 1024 + MIB + 768 * 1024);
    assert!(seq_pinned * 100 <= exact_size_lb * 65, "seq_pinned={seq_pinned} lb={exact_size_lb}");
    assert!(plan_exclusive < 14 * MIB, "plan_exclusive={plan_exclusive} pinned={plan_pinned}");

    if ctx.caps().shader_f16 {
        let mut net_f16 = MultiResNet::new(404);
        net_f16.to_dtype(DType::F16).unwrap();
        net_f16.to_device(dev).unwrap();
        net_f16.eval();
        let [x1f, x2f] = [&x1, &x2].map(|t| t.to_dtype(DType::F16).unwrap());
        verify_plan_2x(3, DType::F16, &x1f, &x2f, &net_f16.parameters(), |i| net_f16.forward_pyramid(i));
    }

    drop(seq_plans);
    for (idx, &dt) in float_dtypes(ctx.caps().shader_f16).iter().enumerate() {
        ctx.release_memory().unwrap();
        let mut r = Rng::seed(707 + idx as u64);
        let cs = [(13, 29, 3, 1, 1), (29, 19, 3, 2, 1), (19, 14, 3, 2, 1), (19, 7, 1, 1, 0)]
            .map(|(ci, co, k, s, p)| mk_c(ci, co, k, s, p, dt, &mut r));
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
        let [ox1, ox2] = [0, 1].map(|_| to_dev(&Tensor::randn([1, 13, 17, 19], 0.0, 0.5, &mut r), dev, dt));
        verify_plan_2x(4 + idx as u64, dt, &ox1, &ox2, &odd_params, run_odd);
    }
}

#[test]
fn pool_one_bucket_up_reuse_accounting_and_bounds() {
    let _no_poison = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();

    let five = ctx.alloc(5 * MIB).unwrap();
    assert_eq!(five.size(), 5 * MIB);
    drop(five);
    let before = ctx.pool_stats();
    assert_eq!((before.live_bytes, before.cached_bytes), (0, 5 * MIB));
    let reused = ctx.alloc(4 * MIB).unwrap();
    let (during, v_during) = (ctx.pool_stats(), ctx.vram_stats());
    assert_eq!(
        (reused.size(), reused.raw().size(), during.hits, during.misses),
        (5 * MIB, 5 * MIB, before.hits + 1, before.misses)
    );
    assert_eq!(
        (during.live_bytes, during.cached_bytes, v_during.live_bytes, v_during.pooled_bytes),
        (5 * MIB, 0, 5 * MIB, 0)
    );
    let payload: Vec<u8> = (0..(64 * 1024)).map(|i| ((i * 29 + 7) % 251) as u8).collect();
    ctx.write(&reused, 0, &payload).unwrap();
    assert_eq!(ctx.read(reused.raw(), 0, payload.len() as u64).unwrap(), payload);
    let cached0 = ctx.pool_stats().cached_bytes;
    drop(reused);
    let (p, v) = (ctx.pool_stats(), ctx.vram_stats());
    assert_eq!(
        (p.live_bytes, p.cached_bytes, v.live_bytes, v.pooled_bytes),
        (0, cached0 + 5 * MIB, 0, cached0 + 5 * MIB)
    );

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

    let _g = no_grad();
    let buf_sz = |t: &Tensor| folo_gpu::dense_buffer(t).unwrap().size();
    let (w, x_exact) = (full_on([1024], 2.0, DType::F32, dev), full_on([1024], 3.0, DType::F32, dev));
    assert_eq!(buf_sz(&x_exact), 4 * 1024);
    let plans = ForwardPlans::new();
    let run = |x: &Tensor| plans.run::<folo_core::Error>(&[99], x, &|f| f(&w), |i| Ok(vec![i.mul(&w)?]));
    (0..3).for_each(|_| assert_eq!(run(&x_exact).unwrap()[0].to_vec::<f32>().unwrap(), vec![6.0; 1024]));
    assert_eq!(plans.replays(), 1);
    ctx.trim_pool();
    drop(ctx.alloc(5 * 1024).unwrap());
    let x_up = full_on([1024], 4.0, DType::F32, dev);
    assert_eq!(buf_sz(&x_up), 5 * 1024);
    let out_up = run(&x_up).unwrap();
    assert_eq!((plans.replays(), out_up[0].to_vec::<f32>().unwrap()), (2, vec![8.0; 1024]));

    drop((x_exact, x_up, out_up, plans));
    ctx.trim_pool();
    drop((ctx.alloc(5 * 1024).unwrap(), ctx.alloc(5 * 1024).unwrap()));
    let x_rec_5k = full_on([1024], 5.0, DType::F32, dev);
    assert_eq!(buf_sz(&x_rec_5k), 5 * 1024);
    let rev_plans = ForwardPlans::new();
    let rev_run =
        |x: &Tensor| rev_plans.run::<folo_core::Error>(&[100], x, &|f| f(&w), |i| Ok(vec![i.mul(&w)?]));
    for _ in 0..2 {
        let out = rev_run(&x_rec_5k).unwrap();
        assert_eq!((buf_sz(&out[0]), out[0].to_vec::<f32>().unwrap()), (5 * 1024, vec![10.0; 1024]));
    }
    assert_eq!((rev_plans.refusal(), rev_plans.replays()), (None, 0));
    ctx.trim_pool();
    let out_tight = rev_run(&full_on([1024], 6.0, DType::F32, dev)).unwrap();
    assert_eq!(
        (rev_plans.replays(), buf_sz(&out_tight[0]), out_tight[0].to_vec::<f32>().unwrap()),
        (1, 4 * 1024, vec![12.0; 1024])
    );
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
        let outs = net.forward_pyramid(&dev_randn([b, 16, 64, 64], 0.5, dev, DType::F32, rng)).unwrap();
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
            assert_eq!(p.misses, steady_misses);
        }
    }
    let (tight_limit, trims_before) =
        (ctx.pool_stats().peak_live_bytes.max(32 * MIB), ctx.vram_stats().pressure_trims);
    ctx.set_vram_soft_limit(Some(tight_limit));
    train_step(4, &mut rng, &mut opt);
    let after = ctx.vram_stats();
    assert!(after.pressure_trims > trims_before && after.live_bytes + after.pooled_bytes <= tight_limit);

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
