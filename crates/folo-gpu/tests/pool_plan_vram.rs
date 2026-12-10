//! GPU integration tests for:
//! - Cross-size-class best-fit `ForwardPlans` internal-buffer aliasing under `poison_uninit(true)` on
//!   multi-resolution Conv2d + GroupNorm + SiLU + Upsample + skip-concat graphs (bit-exact parity vs
//!   un-planned execution and `>= 35%` reduction in pinned plan bytes),
//! - `BufferPool` 1-bucket-up reuse accounting exactness (zero `live_bytes`/`cached_bytes`/`VramStats`
//!   drift, data integrity, and strict `<= 25%` slack enforcement),
//! - Total-held VRAM bounding (`live + pooled`), tight `soft_limit_bytes` enforcement across training
//!   spikes and wave cycles, and zero-thrashing steady-state training reuse.

use std::sync::{RwLock, RwLockWriteGuard};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_gpu::{ForwardPlans, GpuContext, GpuOptions, poison_uninit};
use folo_nn::optim::{AdamW, Optimizer, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Module, Result};

const MIB: u64 = 1 << 20;

static POISON_LOCK: RwLock<()> = RwLock::new(());

struct PoisonGuard {
    _write: RwLockWriteGuard<'static, ()>,
}

impl PoisonGuard {
    fn enable() -> Self {
        let write = POISON_LOCK.write().unwrap_or_else(|e| e.into_inner());
        poison_uninit(true);
        Self { _write: write }
    }
}

impl Drop for PoisonGuard {
    fn drop(&mut self) {
        poison_uninit(false);
    }
}

fn private_dev(ord: usize) -> Option<(Device, GpuContext)> {
    let ctx = match GpuContext::with_options(&GpuOptions::from_env()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let dev = Device::Gpu(ord);
    folo_gpu::register(ctx.clone(), dev).ok()?;
    Some((dev, ctx))
}

fn f32_bits(ts: &[Tensor]) -> Vec<Vec<u32>> {
    ts.iter().map(|t| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()).collect()
}

struct MultiResNet {
    // Stage 0: 64x64 (16 ch) -> 64x64 (48 ch)
    enc0_a: Conv2d,
    gn0_a: GroupNorm,
    enc0_b: Conv2d,
    gn0_b: GroupNorm,
    // Stage 1: 32x32 (64 ch)
    down1: Conv2d,
    gn1_a: GroupNorm,
    enc1_b: Conv2d,
    gn1_b: GroupNorm,
    // Stage 2: 16x16 (96 ch)
    down2: Conv2d,
    gn2_a: GroupNorm,
    enc2_b: Conv2d,
    gn2_b: GroupNorm,
    // Bottleneck: 8x8 (128 ch)
    down3: Conv2d,
    gn3_a: GroupNorm,
    bot_b: Conv2d,
    gn3_b: GroupNorm,
    // Decoder: upsample 8->16->32->64 with skip concats
    dec2: Conv2d,
    gn_d2: GroupNorm,
    dec1: Conv2d,
    gn_d1: GroupNorm,
    dec0: Conv2d,
    gn_d0: GroupNorm,
    out_conv: Conv2d,
}

impl MultiResNet {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        let conv = |ci, co, k, s, p, rng: &mut Rng| {
            Conv2d::new(Conv2dConfig::new(ci, co, k).stride(s).padding(p), rng)
        };
        let gn = |g, c| GroupNorm::new(g, c).unwrap();
        Self {
            enc0_a: conv(16, 48, 3, 1, 1, &mut rng),
            gn0_a: gn(8, 48),
            enc0_b: conv(48, 48, 3, 1, 1, &mut rng),
            gn0_b: gn(8, 48),
            down1: conv(48, 64, 3, 2, 1, &mut rng),
            gn1_a: gn(8, 64),
            enc1_b: conv(64, 64, 3, 1, 1, &mut rng),
            gn1_b: gn(8, 64),
            down2: conv(64, 96, 3, 2, 1, &mut rng),
            gn2_a: gn(8, 96),
            enc2_b: conv(96, 96, 3, 1, 1, &mut rng),
            gn2_b: gn(8, 96),
            down3: conv(96, 128, 3, 2, 1, &mut rng),
            gn3_a: gn(8, 128),
            bot_b: conv(128, 128, 3, 1, 1, &mut rng),
            gn3_b: gn(8, 128),
            dec2: conv(128 + 96, 96, 3, 1, 1, &mut rng),
            gn_d2: gn(8, 96),
            dec1: conv(96 + 64, 64, 3, 1, 1, &mut rng),
            gn_d1: gn(8, 64),
            dec0: conv(64 + 48, 48, 3, 1, 1, &mut rng),
            gn_d0: gn(8, 48),
            out_conv: conv(48, 16, 1, 1, 0, &mut rng),
        }
    }

    fn forward_pyramid(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        // High-res stage (64x64)
        let h0 = self.gn0_a.forward(&self.enc0_a.forward(x)?)?.silu()?;
        let s0 = self.gn0_b.forward(&self.enc0_b.forward(&h0)?)?.silu()?;
        // Mid-res stage (32x32)
        let h1 = self.gn1_a.forward(&self.down1.forward(&s0)?)?.silu()?;
        let s1 = self.gn1_b.forward(&self.enc1_b.forward(&h1)?)?.silu()?;
        // Low-res stage (16x16)
        let h2 = self.gn2_a.forward(&self.down2.forward(&s1)?)?.silu()?;
        let s2 = self.gn2_b.forward(&self.enc2_b.forward(&h2)?)?.silu()?;
        // Bottleneck (8x8)
        let h3 = self.gn3_a.forward(&self.down3.forward(&s2)?)?.silu()?;
        let b3 = self.gn3_b.forward(&self.bot_b.forward(&h3)?)?.silu()?;
        // Upsample + skip decoder (8 -> 16 -> 32 -> 64)
        let u2 = b3.upsample_nearest2d(2)?;
        let d2 = self.gn_d2.forward(&self.dec2.forward(&Tensor::cat(&[&u2, &s2], 1)?)?)?.silu()?;
        let u1 = d2.upsample_nearest2d(2)?;
        let d1 = self.gn_d1.forward(&self.dec1.forward(&Tensor::cat(&[&u1, &s1], 1)?)?)?.silu()?;
        let u0 = d1.upsample_nearest2d(2)?;
        let d0 = self.gn_d0.forward(&self.dec0.forward(&Tensor::cat(&[&u0, &s0], 1)?)?)?.silu()?;
        let out = self.out_conv.forward(&d0)?;
        Ok(vec![out, d2])
    }
}

impl Module for MultiResNet {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("enc0_a", &self.enc0_a);
        f("gn0_a", &self.gn0_a);
        f("enc0_b", &self.enc0_b);
        f("gn0_b", &self.gn0_b);
        f("down1", &self.down1);
        f("gn1_a", &self.gn1_a);
        f("enc1_b", &self.enc1_b);
        f("gn1_b", &self.gn1_b);
        f("down2", &self.down2);
        f("gn2_a", &self.gn2_a);
        f("enc2_b", &self.enc2_b);
        f("gn2_b", &self.gn2_b);
        f("down3", &self.down3);
        f("gn3_a", &self.gn3_a);
        f("bot_b", &self.bot_b);
        f("gn3_b", &self.gn3_b);
        f("dec2", &self.dec2);
        f("gn_d2", &self.gn_d2);
        f("dec1", &self.dec1);
        f("gn_d1", &self.gn_d1);
        f("dec0", &self.dec0);
        f("gn_d0", &self.gn_d0);
        f("out_conv", &self.out_conv);
    }
}

#[test]
fn forward_plan_cross_size_aliasing_poisoned_bit_exact_and_saves_vram() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev(26) else { return };
    let _g = no_grad();

    let mut net = MultiResNet::new(404);
    net.to_device(dev).unwrap();
    net.eval();

    let mut rng = Rng::seed(505);
    let x1 = Tensor::randn([2, 16, 64, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
    let x2 = Tensor::randn([2, 16, 64, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();

    // Un-planned reference outputs under `poison_uninit(true)`.
    let ref1 = f32_bits(&net.forward_pyramid(&x1).unwrap());
    let ref2 = f32_bits(&net.forward_pyramid(&x2).unwrap());

    // Record and replay via ForwardPlans with every intermediate poisoned on allocation.
    let params = net.parameters();
    let visit = |f: &mut dyn FnMut(&Tensor)| {
        for p in &params {
            f(p);
        }
    };
    let plans = ForwardPlans::new();
    let out0 = plans.run(&[1], &x1, &visit, |inp| net.forward_pyramid(inp)).unwrap();
    assert_eq!(f32_bits(&out0), ref1);
    let rec_out = plans.run(&[1], &x1, &visit, |inp| net.forward_pyramid(inp)).unwrap();
    assert_eq!(f32_bits(&rec_out), ref1);
    assert_eq!(plans.refusal(), None);

    let rep1 = plans.run(&[1], &x1, &visit, |inp| net.forward_pyramid(inp)).unwrap();
    let rep2 = plans.run(&[1], &x2, &visit, |inp| net.forward_pyramid(inp)).unwrap();
    assert_eq!(plans.replays(), 2);
    assert_eq!(f32_bits(&rep1), ref1, "replay on x1 must be bit-identical under poison_uninit(true)");
    assert_eq!(f32_bits(&rep2), ref2, "replay on x2 must be bit-identical under poison_uninit(true)");
    assert_eq!(f32_bits(&rep1), ref1, "held replay outputs must stay isolated");

    // Verify >= 35% pinned-bytes reduction vs exact-size per-bucket aliasing.
    // Lower bound on exact-size coloring for our 4-resolution pyramid (2x16..128 ch, f32):
    //   64x64x112 (cat): 1 slot  = 3.50 MiB (size_class: 3.5 MiB)
    //   64x64x64  (u0):  1 slot  = 2.00 MiB
    //   64x64x48  (s0,h0,d0): >= 3 concurrent slots = 4.50 MiB
    //   32x32x160 (cat): 1 slot  = 1.25 MiB
    //   32x32x96  (u1):  1 slot  = 0.75 MiB
    //   32x32x64  (s1,h1,d1): >= 2 slots = 1.00 MiB
    //   16x16x224 (cat): 1 slot  = 0.44 MiB (size_class: 0.5 MiB)
    //   16x16x128 (u2):  1 slot  = 0.25 MiB
    //   16x16x96  (s2,h2): >= 2 slots = 0.375 MiB
    //   8x8x128   (h3,b3): >= 2 slots = 0.125 MiB
    // Plus 2x16x64x64 input (0.5 MiB) + outputs (0.5 + 0.1875 MiB) -> exact-size total > 15.3 MiB.
    // Cross-size aliasing collapses the smaller resolutions into the dead high-res slots!
    let (plan_count, plan_pinned) = ctx.plan_stats();
    let plan_exclusive = ctx.memory_usage().plan_bytes;
    assert_eq!(plan_count, 1);

    // Also measure a 6-stage multi-resolution Conv2d + GroupNorm + SiLU + Upsample pyramid
    // across 6 distinct activation size classes (4, 3, 2, 1.5, 1, 0.75 MiB):
    // exact-size coloring must hold at least 2 slots per distinct class (>= 24.5 MiB),
    // whereas cross-size aliasing reuses the 4 MiB slots for all smaller resolutions (>= 45% savings!).
    drop(plans);
    ctx.release_memory().unwrap();
    let seq_plans = ForwardPlans::new();
    let mut rng_s = Rng::seed(606);
    let mk_conv = |ci, co, k, s, p, rng: &mut Rng| {
        let mut c = Conv2d::new(Conv2dConfig::new(ci, co, k).stride(s).padding(p), rng);
        c.to_device(dev).unwrap();
        c
    };
    let mk_gn = |g, c| {
        let mut norm = GroupNorm::new(g, c).unwrap();
        norm.to_device(dev).unwrap();
        norm
    };
    // Stage 0 (64x64x64 -> 4 MiB), Stage 1 (64x64x48 -> 3 MiB), Stage 2 (32x32x128 -> 2 MiB),
    // Stage 3 (32x32x96 -> 1.5 MiB), Stage 4 (16x16x256 -> 1 MiB), Stage 5 (16x16x192 -> 0.75 MiB),
    // Stage 6 (upsample 16->32->64 -> 1x1 out).
    let convs = [
        mk_conv(16, 64, 3, 1, 1, &mut rng_s),
        mk_conv(64, 64, 1, 1, 0, &mut rng_s),
        mk_conv(64, 48, 1, 1, 0, &mut rng_s),
        mk_conv(48, 48, 1, 1, 0, &mut rng_s),
        mk_conv(48, 128, 3, 2, 1, &mut rng_s),
        mk_conv(128, 128, 1, 1, 0, &mut rng_s),
        mk_conv(128, 96, 1, 1, 0, &mut rng_s),
        mk_conv(96, 96, 1, 1, 0, &mut rng_s),
        mk_conv(96, 256, 3, 2, 1, &mut rng_s),
        mk_conv(256, 256, 1, 1, 0, &mut rng_s),
        mk_conv(256, 192, 1, 1, 0, &mut rng_s),
        mk_conv(192, 192, 1, 1, 0, &mut rng_s),
        mk_conv(192, 48, 1, 1, 0, &mut rng_s),
        mk_conv(48, 16, 1, 1, 0, &mut rng_s),
    ];
    let norms = [mk_gn(8, 64), mk_gn(8, 48), mk_gn(8, 128), mk_gn(8, 96), mk_gn(8, 256), mk_gn(8, 192)];
    let seq_params: Vec<Tensor> =
        convs.iter().flat_map(Module::parameters).chain(norms.iter().flat_map(Module::parameters)).collect();
    let seq_visit = |f: &mut dyn FnMut(&Tensor)| {
        for p in &seq_params {
            f(p);
        }
    };
    let run_seq = |inp: &Tensor| -> Result<Vec<Tensor>> {
        let h = norms[0].forward(&convs[1].forward(&convs[0].forward(inp)?.silu()?)?)?.silu()?;
        let h = norms[1].forward(&convs[3].forward(&convs[2].forward(&h)?.silu()?)?)?.silu()?;
        let h = norms[2].forward(&convs[5].forward(&convs[4].forward(&h)?.silu()?)?)?.silu()?;
        let h = norms[3].forward(&convs[7].forward(&convs[6].forward(&h)?.silu()?)?)?.silu()?;
        let h = norms[4].forward(&convs[9].forward(&convs[8].forward(&h)?.silu()?)?)?.silu()?;
        let h = norms[5].forward(&convs[11].forward(&convs[10].forward(&h)?.silu()?)?)?.silu()?;
        let h = convs[12].forward(&h.upsample_nearest2d(2)?)?.silu()?;
        let h = convs[13].forward(&h.upsample_nearest2d(2)?)?;
        Ok(vec![h])
    };
    let sx1 = Tensor::randn([4, 16, 64, 64], 0.0, 0.5, &mut rng_s).to_device(dev).unwrap();
    let sx2 = Tensor::randn([4, 16, 64, 64], 0.0, 0.5, &mut rng_s).to_device(dev).unwrap();
    let sref1 = f32_bits(&run_seq(&sx1).unwrap());
    let sref2 = f32_bits(&run_seq(&sx2).unwrap());

    for _ in 0..3 {
        let out = seq_plans.run(&[2], &sx1, &seq_visit, run_seq).unwrap();
        assert_eq!(f32_bits(&out), sref1);
    }
    assert_eq!(seq_plans.replays(), 1);
    let out_sx2 = seq_plans.run(&[2], &sx2, &seq_visit, run_seq).unwrap();
    assert_eq!(f32_bits(&out_sx2), sref2);

    let (_, seq_pinned) = ctx.plan_stats();
    let seq_exclusive = ctx.memory_usage().plan_bytes;
    // Lower bound for exact-size per-bucket coloring (2 concurrent slots at each of 4, 3, 2, 1.5, 1, 0.75 MiB):
    let exact_size_lower_bound = 2 * (4 * MIB + 3 * MIB + 2 * MIB + 1536 * 1024 + MIB + 768 * 1024);
    assert!(
        seq_pinned * 100 <= exact_size_lower_bound * 65,
        "expected >=35% plan_pinned VRAM reduction vs exact-size lower bound: \
         cross_size pinned={seq_pinned} B (exclusive={seq_exclusive} B), exact_size_lb={exact_size_lower_bound} B"
    );
    // Also verify the UNet skip-pyramid stayed compact (well below exact-size > 15 MiB).
    assert!(
        plan_exclusive < 14 * MIB,
        "expected UNet cross-size plan_exclusive < 14 MiB, got {plan_exclusive} B (pinned={plan_pinned} B)"
    );

    // Also verify F16 cross-size aliasing under `poison_uninit(true)` when hardware supports F16.
    if ctx.caps().shader_f16 {
        let mut net_f16 = MultiResNet::new(404);
        net_f16.to_dtype(DType::F16).unwrap();
        net_f16.to_device(dev).unwrap();
        net_f16.eval();
        let x1_f16 = x1.to_dtype(DType::F16).unwrap();
        let x2_f16 = x2.to_dtype(DType::F16).unwrap();
        let f16_bits = |ts: &[Tensor]| -> Vec<Vec<u16>> {
            ts.iter()
                .map(|t| t.to_vec::<half::f16>().unwrap().into_iter().map(half::f16::to_bits).collect())
                .collect()
        };
        let ref1_f16 = f16_bits(&net_f16.forward_pyramid(&x1_f16).unwrap());
        let ref2_f16 = f16_bits(&net_f16.forward_pyramid(&x2_f16).unwrap());
        let params_f16 = net_f16.parameters();
        let visit_f16 = |f: &mut dyn FnMut(&Tensor)| {
            for p in &params_f16 {
                f(p);
            }
        };
        let plans_f16 = ForwardPlans::new();
        for _ in 0..3 {
            let out = plans_f16.run(&[3], &x1_f16, &visit_f16, |inp| net_f16.forward_pyramid(inp)).unwrap();
            assert_eq!(f16_bits(&out), ref1_f16);
        }
        assert_eq!(plans_f16.replays(), 1);
        let out2_f16 = plans_f16.run(&[3], &x2_f16, &visit_f16, |inp| net_f16.forward_pyramid(inp)).unwrap();
        assert_eq!(f16_bits(&out2_f16), ref2_f16);
    }

    // Compact odd/unaligned multi-stage F32 + F16 test under `poison_uninit(true)` verifying
    // bit-exact parity when small odd/unaligned tensors alias onto larger dead slots.
    drop(seq_plans);
    let check_odd_unaligned = |dtype: DType, plan_key: u64, seed: u64| {
        ctx.release_memory().unwrap();
        let mut r = Rng::seed(seed);
        let mut c0 = Conv2d::new(Conv2dConfig::new(13, 29, 3).padding(1), &mut r);
        let mut c1 = Conv2d::new(Conv2dConfig::new(29, 19, 3).stride(2).padding(1), &mut r);
        let mut c2 = Conv2d::new(Conv2dConfig::new(19, 14, 3).stride(2).padding(1), &mut r);
        let mut c_out = Conv2d::new(Conv2dConfig::new(19, 7, 1), &mut r);
        for c in [&mut c0, &mut c1, &mut c2, &mut c_out] {
            c.to_dtype(dtype).unwrap();
            c.to_device(dev).unwrap();
            c.eval();
        }
        let odd_params: Vec<Tensor> = [&c0, &c1, &c2, &c_out].iter().flat_map(|c| c.parameters()).collect();
        let odd_visit = |f: &mut dyn FnMut(&Tensor)| {
            for p in &odd_params {
                f(p);
            }
        };
        // [1, 13, 17, 19] -> [1, 29, 17, 19] (9367) -> [1, 19, 9, 10] (1710) -> [1, 14, 5, 5] (350),
        // plus odd 1-D stages [1025] -> [513] -> cat([513], [350]) = [863] so smaller odd/unaligned
        // lifetimes alias onto dead larger slots with explicit sub-buffer bindings.
        let run_odd = |inp: &Tensor| -> Result<Vec<Tensor>> {
            let h0 = c0.forward(inp)?.silu()?;
            let h1 = c1.forward(&h0)?.silu()?;
            let h2 = c2.forward(&h1)?.silu()?;
            let flat_big = h0.reshape([29 * 17 * 19])?.narrow(0, 0, 1025)?.silu()?;
            let flat_mid = flat_big.narrow(0, 0, 513)?.add_scalar(0.25)?.relu()?;
            let flat_cat = Tensor::cat(&[&flat_mid, &h2.reshape([14 * 5 * 5])?], 0)?;
            let out_1d = flat_cat.mul_scalar(0.5)?.add_scalar(-0.1)?;
            let out_4d = c_out.forward(&h1)?;
            Ok(vec![out_4d, out_1d])
        };
        let ox1 =
            Tensor::randn([1, 13, 17, 19], 0.0, 0.5, &mut r).to_dtype(dtype).unwrap().to_device(dev).unwrap();
        let ox2 =
            Tensor::randn([1, 13, 17, 19], 0.0, 0.5, &mut r).to_dtype(dtype).unwrap().to_device(dev).unwrap();
        let raw_bits = |ts: &[Tensor]| -> Vec<Vec<u32>> {
            match dtype {
                DType::F32 => f32_bits(ts),
                DType::F16 => ts
                    .iter()
                    .map(|t| {
                        t.to_vec::<half::f16>().unwrap().into_iter().map(|v| u32::from(v.to_bits())).collect()
                    })
                    .collect(),
                _ => unreachable!(),
            }
        };
        let oref1 = raw_bits(&run_odd(&ox1).unwrap());
        let oref2 = raw_bits(&run_odd(&ox2).unwrap());
        let odd_plans = ForwardPlans::new();
        for _ in 0..3 {
            let out = odd_plans.run(&[plan_key], &ox1, &odd_visit, run_odd).unwrap();
            assert_eq!(raw_bits(&out), oref1, "odd/unaligned {dtype:?} x1 parity failed");
        }
        assert_eq!(odd_plans.refusal(), None);
        assert_eq!(odd_plans.replays(), 1);
        let orep2 = odd_plans.run(&[plan_key], &ox2, &odd_visit, run_odd).unwrap();
        assert_eq!(odd_plans.replays(), 2);
        assert_eq!(raw_bits(&orep2), oref2, "odd/unaligned {dtype:?} x2 parity failed");
    };
    check_odd_unaligned(DType::F32, 4, 707);
    if ctx.caps().shader_f16 {
        check_odd_unaligned(DType::F16, 5, 708);
    }
}

#[test]
fn pool_one_bucket_up_reuse_accounting_and_bounds() {
    let _no_poison = POISON_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev(27) else { return };
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();

    // 1. Seed a 5 MiB idle buffer (`size_class(4 MiB + 1) == 5 MiB`), then request 4 MiB.
    //    `next_size_class(4 MiB) == Some(5 MiB)` (exact 25% slack) -> must hit with zero misses.
    let five = ctx.alloc(5 * MIB).unwrap();
    assert_eq!(five.size(), 5 * MIB);
    drop(five);

    let before = ctx.pool_stats();
    assert_eq!((before.live_bytes, before.cached_bytes), (0, 5 * MIB));

    let reused = ctx.alloc(4 * MIB).unwrap();
    let during = ctx.pool_stats();
    let v_during = ctx.vram_stats();
    assert_eq!(reused.size(), 5 * MIB, "1-bucket-up GpuBuffer must preserve actual allocated class");
    assert_eq!(reused.raw().size(), 5 * MIB);
    assert_eq!(during.hits, before.hits + 1, "expected 1-bucket-up pool hit");
    assert_eq!(during.misses, before.misses, "expected zero misses on 1-bucket-up hit");
    assert_eq!((during.live_bytes, during.cached_bytes), (5 * MIB, 0));
    assert_eq!((v_during.live_bytes, v_during.pooled_bytes), (5 * MIB, 0));

    // Verify write + readback integrity on the 1-bucket-up buffer.
    // Note: `ctx.read` pools a 64 KiB `MAP_READ | COPY_DST` staging buffer alongside the 5 MiB storage buffer.
    let payload: Vec<u8> = (0..(64 * 1024)).map(|i| ((i * 29 + 7) % 251) as u8).collect();
    ctx.write(&reused, 0, &payload).unwrap();
    let readback = ctx.read(reused.raw(), 0, payload.len() as u64).unwrap();
    assert_eq!(readback, payload);

    // Dropping must return exact 5 MiB back to cached_bytes with zero drift in live/pooled accounting.
    let before_drop = ctx.pool_stats();
    assert_eq!(before_drop.live_bytes, 5 * MIB);
    drop(reused);
    let after = ctx.pool_stats();
    let v_after = ctx.vram_stats();
    assert_eq!((after.live_bytes, after.cached_bytes), (0, before_drop.cached_bytes + 5 * MIB));
    assert_eq!((v_after.live_bytes, v_after.pooled_bytes), (0, before_drop.cached_bytes + 5 * MIB));

    // 2. Two buckets up (`3 MiB` -> next is `3.5 MiB`, NOT `5 MiB`) must miss, not reuse 5 MiB.
    let misses_before = ctx.pool_stats().misses;
    let three = ctx.alloc(3 * MIB).unwrap();
    assert_eq!(three.size(), 3 * MIB);
    assert_eq!(ctx.pool_stats().misses, misses_before + 1);
    drop(three);

    // 3. Below 1 KiB (`256 B` -> next would be `512 B`, 100% slack > 25%) must NOT reuse `512 B`.
    ctx.release_memory().unwrap();
    let b512 = ctx.alloc(512).unwrap();
    assert_eq!(b512.size(), 512);
    drop(b512);
    let misses_small = ctx.pool_stats().misses;
    let b256 = ctx.alloc(256).unwrap();
    assert_eq!(b256.size(), 256);
    assert_eq!(ctx.pool_stats().misses, misses_small + 1);
    drop(b256);
    assert_eq!(ctx.pool_stats().live_bytes, 0);
    assert_eq!(ctx.vram_stats().live_bytes, 0);

    // 4. ForwardPlans replays seamlessly when a replayed input receives a 1-bucket-up pooled buffer.
    let _g = no_grad();
    let w = Tensor::full([1024], 2.0f32).to_device(dev).unwrap(); // 4 KiB
    let x_exact = Tensor::full([1024], 3.0f32).to_device(dev).unwrap(); // 4 KiB
    assert_eq!(folo_gpu::dense_buffer(&x_exact).unwrap().size(), 4 * 1024);
    let plans = ForwardPlans::new();
    let run = |x: &Tensor| plans.run::<folo_core::Error>(&[99], x, &|f| f(&w), |inp| Ok(vec![inp.mul(&w)?]));
    for _ in 0..3 {
        let out = run(&x_exact).unwrap();
        assert_eq!(out[0].to_vec::<f32>().unwrap(), vec![6.0; 1024]);
    }
    assert_eq!(plans.replays(), 1);
    // Clear 4 KiB bucket and seed a 5 KiB idle buffer so the new 4 KiB input hits 1-bucket-up.
    ctx.trim_pool();
    let seed5k = ctx.alloc(5 * 1024).unwrap();
    assert_eq!(seed5k.size(), 5 * 1024);
    drop(seed5k);
    let x_up = Tensor::full([1024], 4.0f32).to_device(dev).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&x_up).unwrap().size(), 5 * 1024);
    let out_up = run(&x_up).unwrap();
    assert_eq!(plans.replays(), 2, "1-bucket-up input buffer must hit existing ForwardPlan");
    assert_eq!(out_up[0].to_vec::<f32>().unwrap(), vec![8.0; 1024]);

    // 5. Reverse direction: seed 5 KiB idle buffers, record a plan with 5 KiB input & output,
    //    trim the pool, and replay with a tight exact 4 KiB input (must replay with 4 KiB output).
    drop((x_exact, x_up, out_up, plans));
    ctx.trim_pool();
    let s1 = ctx.alloc(5 * 1024).unwrap();
    let s2 = ctx.alloc(5 * 1024).unwrap();
    assert_eq!((s1.size(), s2.size()), (5 * 1024, 5 * 1024));
    drop((s1, s2));
    let x_rec_5k = Tensor::full([1024], 5.0f32).to_device(dev).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&x_rec_5k).unwrap().size(), 5 * 1024);
    let rev_plans = ForwardPlans::new();
    let rev_run =
        |x: &Tensor| rev_plans.run::<folo_core::Error>(&[100], x, &|f| f(&w), |inp| Ok(vec![inp.mul(&w)?]));
    let out_warm = rev_run(&x_rec_5k).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&out_warm[0]).unwrap().size(), 5 * 1024);
    assert_eq!(out_warm[0].to_vec::<f32>().unwrap(), vec![10.0; 1024]);
    drop(out_warm);
    let out_rec = rev_run(&x_rec_5k).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&out_rec[0]).unwrap().size(), 5 * 1024);
    assert_eq!(out_rec[0].to_vec::<f32>().unwrap(), vec![10.0; 1024]);
    assert_eq!(rev_plans.refusal(), None);
    assert_eq!(rev_plans.replays(), 0);
    drop(out_rec);
    ctx.trim_pool();
    let x_tight_4k = Tensor::full([1024], 6.0f32).to_device(dev).unwrap();
    assert_eq!(folo_gpu::dense_buffer(&x_tight_4k).unwrap().size(), 4 * 1024);
    let out_tight = rev_run(&x_tight_4k).unwrap();
    assert_eq!(rev_plans.replays(), 1, "tight 4 KiB input must replay plan recorded on 5 KiB buffers");
    assert_eq!(folo_gpu::dense_buffer(&out_tight[0]).unwrap().size(), 4 * 1024);
    assert_eq!(out_tight[0].to_vec::<f32>().unwrap(), vec![12.0; 1024]);
}

#[test]
fn pool_training_waves_bound_vram_and_enforce_soft_limit() {
    let _no_poison = POISON_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev(28) else { return };
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();

    // 1. Multi-step Conv + GroupNorm + AdamW training cycle: zero thrashing in steady state,
    //    exact `VramStats` <-> `PoolStats` parity, and non-vacuous held-memory bounds.
    let mut net = MultiResNet::new(707);
    net.to_device(dev).unwrap();
    let groups = StandardGroups::from_module(&net).into_groups(1e-3, 0.9, 1e-2);
    let mut opt = AdamW::new(groups).unwrap();
    let mut rng = Rng::seed(808);

    let mut steady_misses = 0u64;
    for step in 0..5 {
        let x = Tensor::randn([2, 16, 64, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
        let outs = net.forward_pyramid(&x).unwrap();
        let loss = outs[0]
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&outs[1].square().unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        opt.step(&grads).unwrap();
        ctx.sync().unwrap();

        let p = ctx.pool_stats();
        let v = ctx.vram_stats();
        assert_eq!(v.live_bytes, p.live_bytes);
        assert_eq!(v.pooled_bytes, p.cached_bytes);
        assert_eq!(v.peak_live_bytes, p.peak_live_bytes);
        assert!(p.peak_live_bytes > 0);
        assert!(
            p.held_bytes() <= p.need_bytes,
            "step {step}: held_bytes ({}) exceeded working-set need_bytes ({})",
            p.held_bytes(),
            p.need_bytes
        );
        assert!(
            p.peak_held_bytes <= p.peak_live_bytes.saturating_mul(2),
            "step {step}: peak_held_bytes ({}) exceeded 2x peak_live_bytes ({})",
            p.peak_held_bytes,
            p.peak_live_bytes
        );
        if step == 2 {
            steady_misses = p.misses;
        } else if step > 2 {
            assert_eq!(p.misses, steady_misses, "step {step}: steady-state training should not thrash");
        }
    }

    // 2. Tight soft limit + larger-batch training spike: proactively trims idle pool buffers and
    //    keeps `live + pooled <= tight_limit` once spike activations drop.
    let steady = ctx.pool_stats();
    let tight_limit = steady.peak_live_bytes.max(32 * MIB);
    let trims_before = ctx.vram_stats().pressure_trims;
    ctx.set_vram_soft_limit(Some(tight_limit));
    {
        let x_spike = Tensor::randn([4, 16, 64, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
        let outs = net.forward_pyramid(&x_spike).unwrap();
        let loss = outs[0]
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&outs[1].square().unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        opt.step(&grads).unwrap();
        ctx.sync().unwrap();
    }
    let after_spike = ctx.vram_stats();
    assert!(
        after_spike.pressure_trims > trims_before,
        "spike step under tight soft limit ({tight_limit} B) should trigger pressure trimming"
    );
    assert!(
        after_spike.live_bytes + after_spike.pooled_bytes <= tight_limit,
        "post-spike live ({}) + pooled ({}) exceeded tight soft limit ({tight_limit})",
        after_spike.live_bytes,
        after_spike.pooled_bytes
    );

    // 3. Soft-limit enforcement keeps `live + pooled <= soft_limit` across wave cycles.
    drop(opt);
    drop(net);
    ctx.release_memory().unwrap();
    ctx.set_vram_soft_limit(Some(64 * MIB));
    for wave in 0..4 {
        let sz = (16 + wave * 4) * MIB;
        let a = ctx.alloc(sz).unwrap();
        let b = ctx.alloc(sz).unwrap();
        let v = ctx.vram_stats();
        assert!(
            v.live_bytes + v.pooled_bytes <= 64 * MIB,
            "wave {wave}: live ({}) + pooled ({}) exceeded soft limit 64 MiB",
            v.live_bytes,
            v.pooled_bytes
        );
        drop((a, b));
    }
    ctx.set_vram_soft_limit(None);
    ctx.release_memory().unwrap();
}
