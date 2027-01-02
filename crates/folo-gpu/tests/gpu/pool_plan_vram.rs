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
    if dt == DType::F32 {
        ts.iter().map(f32_bits).collect()
    } else {
        ts.iter().map(|t| f16_bits(t).into_iter().map(u32::from).collect()).collect()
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
    let (r1, r2, plans) =
        (raw_bits(&run(x1).unwrap(), dt), raw_bits(&run(x2).unwrap(), dt), ForwardPlans::new());
    let visit = |f: &mut dyn FnMut(&Tensor)| params.iter().for_each(f);
    for _ in 0..2 {
        assert_eq!(raw_bits(&plans.run(&[key], x1, &visit, &run).unwrap(), dt), r1);
    }
    assert_eq!(plans.refusal(), None);
    let (rep1, rep2) =
        (plans.run(&[key], x1, &visit, &run).unwrap(), plans.run(&[key], x2, &visit, &run).unwrap());
    assert_eq!((plans.replays(), raw_bits(&rep1, dt), raw_bits(&rep2, dt)), (2, r1.clone(), r2));
    assert_eq!(raw_bits(&rep1, dt), r1, "held replay outputs must stay isolated");
    plans
}

struct MultiResNet {
    stages: [(Conv2d, GroupNorm, Conv2d, GroupNorm); 4],
    dec: [(Conv2d, GroupNorm); 3],
    out: Conv2d,
}
impl MultiResNet {
    fn new(seed: u64) -> Self {
        let mut r = Rng::seed(seed);
        let c =
            |ci, co, k, s, p, r: &mut Rng| Conv2d::new(Conv2dConfig::new(ci, co, k).stride(s).padding(p), r);
        let gn = |ch| GroupNorm::new(8, ch).unwrap();
        Self {
            stages: [(16, 48, 1), (48, 64, 2), (64, 96, 2), (96, 128, 2)]
                .map(|(ci, co, s)| (c(ci, co, 3, s, 1, &mut r), gn(co), c(co, co, 3, 1, 1, &mut r), gn(co))),
            dec: [(224, 96), (160, 64), (112, 48)].map(|(ci, co)| (c(ci, co, 3, 1, 1, &mut r), gn(co))),
            out: c(48, 16, 1, 1, 0, &mut r),
        }
    }
    fn fwd(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        let (mut skips, mut h) = (Vec::with_capacity(4), x.clone());
        for (c0, g0, c1, g1) in &self.stages {
            h = g1.forward(&c1.forward(&g0.forward(&c0.forward(&h)?)?.silu()?)?)?.silu()?;
            skips.push(h.clone());
        }
        let dec = |i: usize, cur: &Tensor, sk: &Tensor| -> Result<Tensor> {
            self.dec[i]
                .1
                .forward(&self.dec[i].0.forward(&Tensor::cat(&[&cur.upsample_nearest2d(2)?, sk], 1)?)?)?
                .silu()
                .map_err(Into::into)
        };
        let d2 = dec(0, &h, &skips[2])?;
        let d0 = dec(2, &dec(1, &d2, &skips[1])?, &skips[0])?;
        Ok(vec![self.out.forward(&d0)?, d2])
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
        f("out", &self.out);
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
    let plans = verify_plan_2x(1, DType::F32, &x1, &x2, &net.parameters(), |i| net.fwd(i));
    let ((pc, pp), pe) = (ctx.plan_stats(), ctx.memory_usage().plan_bytes);
    assert_eq!(pc, 1);

    drop(plans);
    ctx.release_memory().unwrap();
    let mut rs = Rng::seed(606);
    let stages = [
        (16, 64, 3, 1, 1),
        (64, 48, 1, 1, 0),
        (48, 128, 3, 2, 1),
        (128, 96, 1, 1, 0),
        (96, 256, 3, 2, 1),
        (256, 192, 1, 1, 0),
    ]
    .map(|(ci, co, k, s, p)| {
        (mk_c(ci, co, k, s, p, DType::F32, &mut rs), mk_c(co, co, 1, 1, 0, DType::F32, &mut rs), mk_gn(co))
    });
    let (up0, up1) =
        (mk_c(192, 48, 1, 1, 0, DType::F32, &mut rs), mk_c(48, 16, 1, 1, 0, DType::F32, &mut rs));
    let sp: Vec<_> = stages
        .iter()
        .flat_map(|(a, b, g)| a.parameters().into_iter().chain(b.parameters()).chain(g.parameters()))
        .chain(up0.parameters())
        .chain(up1.parameters())
        .collect();
    let [sx1, sx2] = [0, 1].map(|_| dev_randn([4, 16, 64, 64], 0.5, dev, DType::F32, &mut rs));
    let seq_p = verify_plan_2x(2, DType::F32, &sx1, &sx2, &sp, |inp| {
        let mut h = inp.clone();
        for (a, b, g) in &stages {
            h = g.forward(&b.forward(&a.forward(&h)?.silu()?)?)?.silu()?;
        }
        Ok(vec![up1.forward(&up0.forward(&h.upsample_nearest2d(2)?)?.silu()?.upsample_nearest2d(2)?)?])
    });
    let lb = 2 * (4 * MIB + 3 * MIB + 2 * MIB + 1536 * 1024 + MIB + 768 * 1024);
    assert!(ctx.plan_stats().1 * 100 <= lb * 65 && pe < 14 * MIB, "pe={pe} pp={pp}");

    if ctx.caps().shader_f16 {
        let mut nf = MultiResNet::new(404);
        nf.to_dtype(DType::F16).unwrap();
        nf.to_device(dev).unwrap();
        nf.eval();
        let [x1f, x2f] = [&x1, &x2].map(|t| t.to_dtype(DType::F16).unwrap());
        verify_plan_2x(3, DType::F16, &x1f, &x2f, &nf.parameters(), |i| nf.fwd(i));
    }
    drop(seq_p);
    for (idx, &dt) in float_dtypes(ctx.caps().shader_f16).iter().enumerate() {
        ctx.release_memory().unwrap();
        let mut r = Rng::seed(707 + idx as u64);
        let cs = [(13, 29, 3, 1, 1), (29, 19, 3, 2, 1), (19, 14, 3, 2, 1), (19, 7, 1, 1, 0)]
            .map(|(ci, co, k, s, p)| mk_c(ci, co, k, s, p, dt, &mut r));
        let op: Vec<_> = cs.iter().flat_map(Module::parameters).collect();
        let [ox1, ox2] = [0, 1].map(|_| to_dev(&Tensor::randn([1, 13, 17, 19], 0.0, 0.5, &mut r), dev, dt));
        verify_plan_2x(4 + idx as u64, dt, &ox1, &ox2, &op, |inp| {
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
            Ok(vec![
                cs[3].forward(&h1)?,
                Tensor::cat(&[&mid, &h2.reshape([14 * 5 * 5])?], 0)?.mul_scalar(0.5)?.add_scalar(-0.1)?,
            ])
        });
    }
}

#[test]
fn pool_one_bucket_up_reuse_and_training_waves_soft_limit() {
    let _no_poison = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();

    // 1. 1-bucket-up reuse accounting & bounds.
    let five = ctx.alloc(5 * MIB).unwrap();
    assert_eq!(five.size(), 5 * MIB);
    drop(five);
    let b0 = ctx.pool_stats();
    assert_eq!((b0.live_bytes, b0.cached_bytes), (0, 5 * MIB));
    let reused = ctx.alloc(4 * MIB).unwrap();
    let (dur, vd) = (ctx.pool_stats(), ctx.vram_stats());
    assert_eq!(
        (reused.size(), reused.raw().size(), dur.hits, dur.misses),
        (5 * MIB, 5 * MIB, b0.hits + 1, b0.misses)
    );
    assert_eq!((dur.live_bytes, dur.cached_bytes, vd.live_bytes, vd.pooled_bytes), (5 * MIB, 0, 5 * MIB, 0));
    let payload: Vec<u8> = (0..65_536).map(|i| ((i * 29 + 7) % 251) as u8).collect();
    ctx.write(&reused, 0, &payload).unwrap();
    assert_eq!(ctx.read(reused.raw(), 0, payload.len() as u64).unwrap(), payload);
    let c0 = ctx.pool_stats().cached_bytes;
    drop(reused);
    assert_eq!(
        (
            ctx.pool_stats().live_bytes,
            ctx.pool_stats().cached_bytes,
            ctx.vram_stats().live_bytes,
            ctx.vram_stats().pooled_bytes
        ),
        (0, c0 + 5 * MIB, 0, c0 + 5 * MIB)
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

    // ForwardPlans with 1-bucket-up oversized input/output buffers.
    {
        let _g = no_grad();
        let bsz = |t: &Tensor| folo_gpu::dense_buffer(t).unwrap().size();
        let (w, xe, plans) = (
            full_on([1024], 2.0, DType::F32, dev),
            full_on([1024], 3.0, DType::F32, dev),
            ForwardPlans::new(),
        );
        assert_eq!(bsz(&xe), 4096);
        let run = |x: &Tensor| plans.run::<folo_core::Error>(&[99], x, &|f| f(&w), |i| Ok(vec![i.mul(&w)?]));
        (0..3).for_each(|_| assert_eq!(run(&xe).unwrap()[0].to_vec::<f32>().unwrap(), vec![6.0; 1024]));
        assert_eq!(plans.replays(), 1);
        ctx.trim_pool();
        drop(ctx.alloc(5120).unwrap());
        let xup = full_on([1024], 4.0, DType::F32, dev);
        assert_eq!(bsz(&xup), 5120);
        assert_eq!((run(&xup).unwrap()[0].to_vec::<f32>().unwrap(), plans.replays()), (vec![8.0; 1024], 2));

        drop((xe, xup, plans));
        ctx.trim_pool();
        drop((ctx.alloc(5120).unwrap(), ctx.alloc(5120).unwrap()));
        let (xr, rp) = (full_on([1024], 5.0, DType::F32, dev), ForwardPlans::new());
        let rrun = |x: &Tensor| rp.run::<folo_core::Error>(&[100], x, &|f| f(&w), |i| Ok(vec![i.mul(&w)?]));
        for _ in 0..2 {
            let o = rrun(&xr).unwrap();
            assert_eq!((bsz(&o[0]), o[0].to_vec::<f32>().unwrap()), (5120, vec![10.0; 1024]));
        }
        assert_eq!((rp.refusal(), rp.replays()), (None, 0));
        ctx.trim_pool();
        let ot = rrun(&full_on([1024], 6.0, DType::F32, dev)).unwrap();
        assert_eq!((rp.replays(), bsz(&ot[0]), ot[0].to_vec::<f32>().unwrap()), (1, 4096, vec![12.0; 1024]));
    }

    // 2. Training waves bound VRAM & enforce soft-limit.
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();
    let mut net = MultiResNet::new(707);
    net.to_device(dev).unwrap();
    let (mut opt, mut rng, mut steady) = (
        AdamW::new(StandardGroups::from_module(&net).into_groups(1e-3, 0.9, 1e-2)).unwrap(),
        Rng::seed(808),
        0u64,
    );
    let step_fn = |b: usize, rng: &mut Rng, opt: &mut AdamW| {
        let o = net.fwd(&dev_randn([b, 16, 64, 64], 0.5, dev, DType::F32, rng)).unwrap();
        let l = o[0]
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&o[1].square().unwrap().mean_all().unwrap())
            .unwrap();
        opt.step(&l.backward().unwrap()).unwrap();
        ctx.sync().unwrap();
    };
    for step in 0..5 {
        step_fn(2, &mut rng, &mut opt);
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
            steady = p.misses;
        } else if step > 2 {
            assert_eq!(p.misses, steady);
        }
    }
    let (tight, trims0) = (ctx.pool_stats().peak_live_bytes.max(32 * MIB), ctx.vram_stats().pressure_trims);
    ctx.set_vram_soft_limit(Some(tight));
    step_fn(4, &mut rng, &mut opt);
    let af = ctx.vram_stats();
    assert!(af.pressure_trims > trims0 && af.live_bytes + af.pooled_bytes <= tight);
    drop((opt, net));
    ctx.release_memory().unwrap();
    ctx.set_vram_soft_limit(Some(64 * MIB));
    for w in 0..4 {
        let sz = (16 + w * 4) * MIB;
        let (_a, _b) = (ctx.alloc(sz).unwrap(), ctx.alloc(sz).unwrap());
        let v = ctx.vram_stats();
        assert!(v.live_bytes + v.pooled_bytes <= 64 * MIB);
    }
    ctx.set_vram_soft_limit(None);
    ctx.release_memory().unwrap();
}
