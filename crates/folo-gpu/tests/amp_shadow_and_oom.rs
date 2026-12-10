//! Integration tests for:
//! - Batched `F32 -> F16` cast kernel (`cast_many_f32_to_f16`) bit-exactness across aligned, odd/unaligned,
//!   edge IEEE-754 values, and WebGPU 8-storage-buffer (`max_pairs = 4`) chunking,
//! - `Tensor::prewarm_f16_caches` dispatch reduction, deduplication, `!shader_f16` no-op, and invalidation,
//! - Automatic batched `F16` shadow refresh in `AdamW`, `Sgd`, and `MuSgd` with zero forward weight casts
//!   and CPU parity,
//! - Lock-free `GpuContext::vram_stats()`, `max_buffer_size` limit guards, `is_out_of_memory`, and
//!   high-water soft-limit pool trimming without corrupting live tensors or `ForwardPlans`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, autocast, no_grad};
use folo_gpu::kernels::cast_many::{CastPair, cast_many_f32_to_f16, cast_many_f32_to_f16_capped};
use folo_gpu::{ForwardPlans, GpuContext, GpuError, GpuOptions, is_out_of_memory};
use folo_nn::optim::{AdamW, MuSgd, Optimizer, Sgd, StandardGroups};
use folo_nn::{Conv2d, Conv2dConfig, Forward, Linear, Module, TensorKind};
use half::f16;

fn private_dev(ord: usize) -> Option<(Device, GpuContext)> {
    private_dev_with(ord, GpuOptions::from_env())
}

fn private_dev_with(ord: usize, opts: GpuOptions) -> Option<(Device, GpuContext)> {
    let ctx = match GpuContext::with_options(&opts) {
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

fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<folo_gpu::TracedOp>) {
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end();
    (r, ops)
}

fn f16_bits(t: &Tensor) -> Vec<u16> {
    t.to_vec::<f16>().unwrap().into_iter().map(f16::to_bits).collect()
}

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
        f32::from_bits(0x7fc0_0001), // quiet NaN with low payload
        f32::from_bits(0xffc0_0123), // negative quiet NaN with low payload
        f32::from_bits(0x7fc2_4000), // upper-payload quiet NaN
        f32::from_bits(0xffc0_2000), // negative upper-payload quiet NaN
        f32::from_bits(0x7f80_0001), // signaling NaN with low payload
        f32::from_bits(0x7f80_2000), // signaling NaN with upper payload
        f32::from_bits(0x387f_f000), // subnormal-to-normal RNE boundary
        f32::from_bits(0x387f_efff), // subnormal-to-normal RNE boundary - 1 ULP
        f32::from_bits(0x387f_e000), // exact subnormal-to-normal RNE tie (1023.5 * 2^-24)
        f32::from_bits(0x387f_dfff), // 1 ULP below subnormal-to-normal tie
        2.0f32.powi(-14),            // smallest normal f16
        -2.0f32.powi(-14),
        2.0f32.powi(-15), // subnormal f16
        2.0f32.powi(-24), // smallest subnormal f16
        2.0f32.powi(-25), // tie to even -> 0
        2.0f32.powi(-25) * 1.001,
        2.0f32.powi(-26), // underflows to +0
        -2.0f32.powi(-26),
        1.0 + 2.0f32.powi(-11), // tie to even (mantissa LSB 0 -> rounds down)
        1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11), // tie to even (mantissa LSB 1 -> rounds up)
    ];
    let mut v = Vec::with_capacity(len);
    for i in 0..len {
        if i < specials.len() {
            v.push(specials[i]);
        } else {
            v.push(rng.uniform(-100.0, 100.0));
        }
    }
    v
}

#[test]
fn cast_many_bit_exact_aligned_odd_edges_and_webgpu_cap() {
    let Some((dev, ctx)) = private_dev(20) else { return };
    let mut rng = Rng::seed(2026);
    let sizes = [0usize, 1, 2, 3, 4, 5, 7, 8, 13, 16, 31, 64, 255, 256, 257, 513, 1023, 1024, 4096];

    let srcs_cpu: Vec<Vec<f32>> = sizes.iter().map(|&n| edge_f32_values(n, &mut rng)).collect();
    let src_bufs: Vec<_> = srcs_cpu
        .iter()
        .map(|v| {
            let bytes = bytemuck::cast_slice(v);
            ctx.upload(bytes).unwrap()
        })
        .collect();

    for &cap in &[4usize, folo_gpu::kernels::cast_many::MAX_PAIRS] {
        let dst_bufs: Vec<_> =
            sizes.iter().map(|&n| ctx.alloc((n * 2).next_multiple_of(4).max(4) as u64).unwrap()).collect();
        let pairs: Vec<CastPair<'_>> = src_bufs
            .iter()
            .zip(&dst_bufs)
            .zip(&sizes)
            .map(|((s, d), &n)| CastPair { src: s.raw(), dst: d.raw(), n })
            .collect();

        let (res, ops) = trace_ops(&ctx, || {
            if cap == folo_gpu::kernels::cast_many::MAX_PAIRS {
                cast_many_f32_to_f16(&ctx, &pairs)
            } else {
                cast_many_f32_to_f16_capped(&ctx, &pairs, cap)
            }
        });
        res.unwrap();
        ctx.sync().unwrap();

        let non_empty = sizes.iter().filter(|&&n| n > 0).count();
        let cast_ops = ops.iter().filter(|o| o.name == "cast_many_f32_to_f16").count();
        assert!(
            cast_ops > 0 && cast_ops <= non_empty / 2,
            "cap={cap}: expected batched dispatches, got {cast_ops}"
        );

        for ((vals, dst), &n) in srcs_cpu.iter().zip(&dst_bufs).zip(&sizes) {
            if n == 0 {
                continue;
            }
            let raw = ctx.read(dst.raw(), 0, (n * 2).next_multiple_of(4) as u64).unwrap();
            let got: &[u16] = bytemuck::cast_slice(&raw);
            let t_gpu = Tensor::from_vec(vals.clone(), [n]).unwrap().to_device(dev).unwrap();
            let ref_gpu_bits = f16_bits(&t_gpu.to_dtype(DType::F16).unwrap());
            for (i, &f) in vals.iter().enumerate() {
                let want_host = f16::from_f32(f).to_bits();
                assert_eq!(
                    got[i],
                    want_host,
                    "cap={cap} size={n} idx={i} val={f:?} (0x{:08x}): got 0x{:04x}, want 0x{:04x}",
                    f.to_bits(),
                    got[i],
                    want_host
                );
                assert_eq!(got[i], ref_gpu_bits[i], "cap={cap} size={n} idx={i}: mismatch vs strided::cast");
            }
            if n % 2 == 1 {
                assert_eq!(got[n], 0, "cap={cap} size={n}: trailing halfword padding must be zero");
            }
        }
    }

    // Aliasing destination with source or another destination must fail cleanly BEFORE any dispatch:
    // covers same-chunk, `j_max = 1` fallback, cross-partition (aligned vs unaligned), and cross-chunk.
    let b0 = ctx.alloc(64).unwrap();
    let b1 = ctx.alloc(64).unwrap();
    let b2 = ctx.alloc(64).unwrap();
    let b3 = ctx.alloc(64).unwrap();
    let b4 = ctx.alloc(64).unwrap();
    let assert_alias_rejected = |label: &str, pairs: &[CastPair<'_>], cap: usize| {
        let (res, ops) = trace_ops(&ctx, || cast_many_f32_to_f16_capped(&ctx, pairs, cap));
        let err = res.unwrap_err();
        assert!(matches!(err, GpuError::Shape(_)), "{label}: expected Shape error on alias, got {err:?}");
        assert!(
            ops.is_empty(),
            "{label}: expected 0 dispatches before alias rejection, got {:?}",
            ops.iter().map(|o| o.name).collect::<Vec<_>>()
        );
    };
    assert_alias_rejected(
        "same-chunk self-alias",
        &[CastPair { src: b0.raw(), dst: b0.raw(), n: 8 }, CastPair { src: b1.raw(), dst: b1.raw(), n: 8 }],
        folo_gpu::kernels::cast_many::MAX_PAIRS,
    );
    assert_alias_rejected(
        "same-chunk duplicate dst",
        &[CastPair { src: b0.raw(), dst: b1.raw(), n: 8 }, CastPair { src: b0.raw(), dst: b1.raw(), n: 8 }],
        folo_gpu::kernels::cast_many::MAX_PAIRS,
    );
    assert_alias_rejected(
        "j_max=1 self-alias after valid item",
        &[CastPair { src: b0.raw(), dst: b1.raw(), n: 8 }, CastPair { src: b2.raw(), dst: b2.raw(), n: 8 }],
        1,
    );
    assert_alias_rejected(
        "cross-partition aligned dst == unaligned src",
        &[CastPair { src: b0.raw(), dst: b1.raw(), n: 8 }, CastPair { src: b1.raw(), dst: b2.raw(), n: 3 }],
        folo_gpu::kernels::cast_many::MAX_PAIRS,
    );
    assert_alias_rejected(
        "cross-partition aligned dst == unaligned dst",
        &[CastPair { src: b0.raw(), dst: b1.raw(), n: 8 }, CastPair { src: b2.raw(), dst: b1.raw(), n: 3 }],
        folo_gpu::kernels::cast_many::MAX_PAIRS,
    );
    assert_alias_rejected(
        "cross-chunk duplicate dst",
        &[
            CastPair { src: b0.raw(), dst: b1.raw(), n: 8 },
            CastPair { src: b2.raw(), dst: b3.raw(), n: 8 },
            CastPair { src: b4.raw(), dst: b1.raw(), n: 8 },
        ],
        2,
    );
    assert_alias_rejected(
        "cross-chunk dst == src",
        &[
            CastPair { src: b0.raw(), dst: b1.raw(), n: 8 },
            CastPair { src: b2.raw(), dst: b3.raw(), n: 8 },
            CastPair { src: b1.raw(), dst: b4.raw(), n: 8 },
        ],
        2,
    );

    // Ensure cast_many_f32_to_f16 is registered in the precompile registry.
    assert!(
        ctx.kernels_without_registry().is_empty(),
        "unregistered kernels: {:?}",
        ctx.kernels_without_registry()
    );
}

#[test]
fn prewarm_f16_caches_batches_dispatches_and_invalidates_on_write() {
    let Some((dev, ctx)) = private_dev(21) else { return };
    if !ctx.caps().shader_f16 {
        return;
    }
    let mut rng = Rng::seed(2027);
    let shapes: Vec<Vec<usize>> = (0..32)
        .map(|i| match i % 4 {
            0 => vec![16, 8, 3, 3], // 4-aligned conv weight
            1 => vec![32, 16],      // 4-aligned linear weight
            2 => vec![17],          // odd bias
            _ => vec![3, 5, 3],     // odd 3-D weight
        })
        .collect();
    let params: Vec<Tensor> = shapes
        .iter()
        .map(|sh| Tensor::randn(sh.as_slice(), 0.0, 1.0, &mut rng).to_device(dev).unwrap())
        .collect();

    // Baseline: lazy individual `to_f16_cached()` dispatches one cast per tensor.
    let (lazy_f16s, lazy_ops) =
        trace_ops(&ctx, || params.iter().map(|p| p.to_f16_cached().unwrap()).collect::<Vec<_>>());
    let lazy_casts = lazy_ops.iter().filter(|o| o.name.starts_with("cast")).count();
    assert_eq!(lazy_casts, params.len(), "expected 1 lazy cast per tensor, got {lazy_casts}");

    // Invalidate all cached shadows via in-place mutation.
    {
        let _g = no_grad();
        for p in &params {
            p.mul_scalar_assign(1.25).unwrap();
            assert!(!p.has_f16_cache());
        }
    }

    // Mix in ineligible inputs (CPU, F16, sub-view, duplicate) to verify strict filtering & dedup.
    let cpu_t = Tensor::randn([8], 0.0, 1.0, &mut rng);
    let f16_t = params[0].to_dtype(DType::F16).unwrap();
    let sub_t = params[1].narrow(0, 1, 4).unwrap();
    let mut prewarm_list: Vec<&Tensor> = params.iter().collect();
    prewarm_list.push(&params[0]); // duplicate
    prewarm_list.push(&cpu_t);
    prewarm_list.push(&f16_t);
    prewarm_list.push(&sub_t);

    let (populated, batch_ops) = trace_ops(&ctx, || Tensor::prewarm_f16_caches(&prewarm_list).unwrap());
    assert_eq!(populated, params.len());
    let batch_casts = batch_ops.iter().filter(|o| o.name.starts_with("cast")).count();
    assert!(
        batch_casts * 4 <= lazy_casts,
        "expected >=4x cast dispatch reduction (lazy={lazy_casts}, batched={batch_casts})"
    );
    assert!(batch_ops.iter().all(|o| o.name == "cast_many_f32_to_f16"));

    // Subsequent `to_f16_cached()` (including transposed views) and repeated prewarm must do zero GPU work.
    let (hits, hit_ops) = trace_ops(&ctx, || {
        let again = Tensor::prewarm_f16_caches(&prewarm_list).unwrap();
        assert_eq!(again, 0);
        let t_view = params[1].t().unwrap().to_f16_cached().unwrap();
        let all: Vec<Tensor> = params.iter().map(|p| p.to_f16_cached().unwrap()).collect();
        (t_view, all)
    });
    assert!(
        hit_ops.is_empty(),
        "expected 0 GPU dispatches on prewarmed cache hits, got {:?}",
        hit_ops.iter().map(|o| o.name).collect::<Vec<_>>()
    );
    assert!(hits.0.same_storage(&hits.1[1]));
    for (p, h) in params.iter().zip(&hits.1) {
        assert!(p.has_f16_cache());
        assert_eq!(f16_bits(h), f16_bits(&p.to_dtype(DType::F16).unwrap()));
        assert!(!h.same_storage(&lazy_f16s[0]));
    }

    // Mutate params[0] via `copy_from` and params[2] via `fill_assign`: their shadows must invalidate,
    // while params[1] retains its cached shadow.
    let replacement = Tensor::full([16, 8, 3, 3], 3.5).to_device(dev).unwrap();
    {
        let _g = no_grad();
        params[0].copy_from(&replacement).unwrap();
        params[2].fill_assign(-2.25).unwrap();
    }
    assert!(!params[0].has_f16_cache());
    assert!(params[1].has_f16_cache());
    assert!(!params[2].has_f16_cache());
    let h0_new = params[0].to_f16_cached().unwrap();
    let h1_same = params[1].to_f16_cached().unwrap();
    let h2_new = params[2].to_f16_cached().unwrap();
    assert!(!h0_new.same_storage(&hits.1[0]));
    assert!(h1_same.same_storage(&hits.1[1]));
    assert!(!h2_new.same_storage(&hits.1[2]));
    assert!(h0_new.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == 3.5));
    assert!(h2_new.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().iter().all(|&v| v == -2.25));

    // A contiguous offset-0 prefix subview placed BEFORE the full tensor sharing its storage must
    // not block prewarming the full tensor.
    {
        let _g = no_grad();
        params[0].mul_scalar_assign(1.0).unwrap();
    }
    assert!(!params[0].has_f16_cache());
    let prefix_sub = params[0].narrow(0, 0, 4).unwrap();
    assert!(prefix_sub.is_contiguous() && prefix_sub.layout().offset() == 0);
    assert_eq!(Tensor::prewarm_f16_caches(&[&prefix_sub, &params[0]]).unwrap(), 1);
    assert!(params[0].has_f16_cache());

    // On a `!shader_f16` context (`computes_f16 == false`), `prewarm_f16_caches` must be a strict no-op.
    let no_f16_opts = GpuOptions { enable_f16: false, tensor_cores: false, ..GpuOptions::from_env() };
    if let Some((dev_no16, ctx_no16)) = private_dev_with(22, no_f16_opts) {
        assert!(!ctx_no16.caps().shader_f16);
        let t = Tensor::randn([16, 16], 0.0, 1.0, &mut rng).to_device(dev_no16).unwrap();
        let (n, ops) = trace_ops(&ctx_no16, || Tensor::prewarm_f16_caches(&[&t]).unwrap());
        assert_eq!(n, 0);
        assert!(ops.is_empty());
        assert!(!t.has_f16_cache());
    }
}

struct TinyNet {
    c1: Conv2d,
    c2: Conv2d,
    c3: Conv2d,
    c4: Conv2d,
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
    fc4: Linear,
    unused: Tensor,
}

impl TinyNet {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::seed(seed);
        Self {
            c1: Conv2d::new(Conv2dConfig::new(4, 16, 3).padding(1), &mut rng),
            c2: Conv2d::new(Conv2dConfig::new(16, 16, 3).padding(1), &mut rng),
            c3: Conv2d::new(Conv2dConfig::new(16, 17, 1), &mut rng),
            c4: Conv2d::new(Conv2dConfig::new(17, 16, 1), &mut rng),
            fc1: Linear::new(16, 16, true, &mut rng),
            fc2: Linear::new(16, 17, true, &mut rng),
            fc3: Linear::new(17, 16, true, &mut rng),
            fc4: Linear::new(16, 8, true, &mut rng),
            unused: Tensor::randn([8, 8], 0.0, 1.0, &mut rng).requires_grad_(),
        }
    }

    fn forward_net(&self, x: &Tensor) -> Tensor {
        let y = self.c1.forward(x).unwrap().silu().unwrap();
        let y = self.c2.forward(&y).unwrap().silu().unwrap();
        let y = self.c3.forward(&y).unwrap().silu().unwrap();
        let y = self.c4.forward(&y).unwrap().silu().unwrap();
        let y = y.sum(3, false).unwrap().sum(2, false).unwrap().mul_scalar(1.0 / 64.0).unwrap();
        let y = self.fc1.forward(&y).unwrap().silu().unwrap();
        let y = self.fc2.forward(&y).unwrap().silu().unwrap();
        let y = self.fc3.forward(&y).unwrap().silu().unwrap();
        self.fc4.forward(&y).unwrap()
    }
}

impl Module for TinyNet {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("unused", &self.unused, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("c1", &self.c1);
        f("c2", &self.c2);
        f("c3", &self.c3);
        f("c4", &self.c4);
        f("fc1", &self.fc1);
        f("fc2", &self.fc2);
        f("fc3", &self.fc3);
        f("fc4", &self.fc4);
    }
}

#[test]
fn optimizers_auto_refresh_f16_shadows_with_zero_forward_weight_casts_and_parity() {
    let Some((dev, ctx)) = private_dev(23) else { return };
    if !ctx.caps().shader_f16 {
        return;
    }

    for kind in ["adamw", "sgd", "musgd"] {
        let mut net_gpu = TinyNet::new(901);
        let mut net_lazy = TinyNet::new(901);
        let net_cpu = TinyNet::new(901);
        net_gpu.to_device(dev).unwrap();
        net_lazy.to_device(dev).unwrap();

        let make_opt = |m: &TinyNet| -> Box<dyn Optimizer> {
            let groups = StandardGroups::from_module(m).into_groups(1e-2, 0.9, 1e-3);
            match kind {
                "adamw" => Box::new(AdamW::new(groups).unwrap()),
                "sgd" => Box::new(Sgd::new(groups).unwrap()),
                "musgd" => Box::new(MuSgd::new(groups).unwrap()),
                _ => unreachable!(),
            }
        };
        let mut opt_gpu = make_opt(&net_gpu);
        let mut opt_lazy = make_opt(&net_lazy);
        let mut opt_cpu = make_opt(&net_cpu);

        let mut rng = Rng::seed(77);
        let x_cpu = Tensor::randn([2, 4, 8, 8], 0.0, 0.5, &mut rng);
        let x_gpu_f16 = x_cpu.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();

        // Step 1: AMP forward populates f16 shadows on all 16 active conv/linear weights & biases.
        let loss1 = {
            let _ac = autocast();
            net_gpu
                .forward_net(&x_gpu_f16)
                .to_dtype(DType::F32)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
        };
        let grads1 = loss1.backward().unwrap();

        // Optimizer step must batch-refresh all active F16 shadows with >=4x fewer cast dispatches.
        let (step_res, step_ops) = trace_ops(&ctx, || opt_gpu.step(&grads1));
        step_res.unwrap();
        let step_cast_many = step_ops.iter().filter(|o| o.name == "cast_many_f32_to_f16").count();
        let step_single_casts =
            step_ops.iter().filter(|o| o.name == "cast_f16_vec4" || o.name == "cast_any").count();
        assert!(
            (1..=4).contains(&step_cast_many) && step_single_casts == 0,
            "{kind}: expected 1..=4 cast_many dispatches and 0 single casts during step, got many={step_cast_many}, single={step_single_casts}"
        );
        // Active weights/biases have refreshed F16 shadows; unused parameter was untouched.
        assert!(net_gpu.c1.weight.has_f16_cache());
        assert!(net_gpu.fc4.weight.has_f16_cache());
        assert!(!net_gpu.unused.has_f16_cache());

        // Step 2 forward with F16 input: ZERO weight/bias casts must be dispatched!
        let (out2, fwd_ops) = trace_ops(&ctx, || {
            let _ac = autocast();
            net_gpu.forward_net(&x_gpu_f16)
        });
        let fwd_casts: Vec<_> = fwd_ops
            .iter()
            .filter(|o| o.name == "cast_f16_vec4" || o.name == "cast_any" || o.name == "cast_many_f32_to_f16")
            .map(|o| o.name)
            .collect();
        assert!(
            fwd_casts.is_empty(),
            "{kind}: expected 0 cast dispatches during prewarmed AMP forward, got {fwd_casts:?}"
        );
        let loss2 = out2.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap();
        let grads2 = loss2.backward().unwrap();
        opt_gpu.step(&grads2).unwrap();

        // Compare bit-for-bit against an identical GPU AMP run whose F16 caches are invalidated via an
        // identity `* 1.0` write before step 2 so step 2 falls back to lazy per-parameter `to_f16_cached()`.
        let lazy_loss1 = {
            let _ac = autocast();
            net_lazy
                .forward_net(&x_gpu_f16)
                .to_dtype(DType::F32)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
        };
        let lazy_grads1 = lazy_loss1.backward().unwrap();
        opt_lazy.step(&lazy_grads1).unwrap();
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
        let lazy_fwd_casts =
            lazy_fwd_ops.iter().filter(|o| o.name == "cast_f16_vec4" || o.name == "cast_any").count();
        assert_eq!(lazy_fwd_casts, 16, "{kind}: expected 16 lazy forward casts when caches cleared");
        assert_eq!(
            f16_bits(&out2),
            f16_bits(&lazy_out2),
            "{kind}: prewarmed batched shadow forward must match lazy cast forward bit-for-bit"
        );
        let lazy_grads2 =
            lazy_out2.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap().backward().unwrap();
        opt_lazy.step(&lazy_grads2).unwrap();
        for ((name, pg), (_, pl)) in net_gpu.named_parameters().into_iter().zip(net_lazy.named_parameters()) {
            assert_eq!(
                pg.to_vec::<f32>().unwrap(),
                pl.to_vec::<f32>().unwrap(),
                "{kind}: parameter `{name}` must match bit-for-bit after 2 AMP steps"
            );
        }

        // Cross-check loss parity against pure F32 CPU reference over the same 2 steps.
        let mut cpu_loss2 = 0.0f32;
        for step in 0..2 {
            let loss_ref = net_cpu.forward_net(&x_cpu).square().unwrap().mean_all().unwrap();
            if step == 1 {
                cpu_loss2 = loss_ref.item::<f32>().unwrap();
            }
            let g_ref = loss_ref.backward().unwrap();
            opt_cpu.step(&g_ref).unwrap();
        }
        let gpu_loss2 = loss2.item::<f32>().unwrap();
        assert!(
            (gpu_loss2 - cpu_loss2).abs() < 1e-2,
            "{kind}: AMP step-2 loss drifted from CPU F32: gpu={gpu_loss2}, cpu={cpu_loss2}"
        );

        // Non-AMP F32 step must never dispatch `cast_many_f32_to_f16`.
        let mut net_f32 = TinyNet::new(902);
        net_f32.to_device(dev).unwrap();
        let mut opt_f32 = make_opt(&net_f32);
        let x_f32 = x_cpu.to_device(dev).unwrap();
        let g_f32 = net_f32.forward_net(&x_f32).square().unwrap().mean_all().unwrap().backward().unwrap();
        let (res_f32, ops_f32) = trace_ops(&ctx, || opt_f32.step(&g_f32));
        res_f32.unwrap();
        assert!(
            ops_f32.iter().all(|o| o.name != "cast_many_f32_to_f16"),
            "{kind}: F32 step must not dispatch cast_many_f32_to_f16"
        );
    }
}

#[test]
fn vram_limits_soft_trim_and_forward_plan_safety() {
    let Some((dev, ctx)) = private_dev(24) else { return };
    const MIB: u64 = 1 << 20;

    // 1. OutOfMemory predicate distinguishes OOM from other GPU errors.
    assert!(is_out_of_memory(&GpuError::OutOfMemory("vram exhausted".into()).into()));
    assert!(!is_out_of_memory(&GpuError::Wgpu("validation".into()).into()));
    assert!(!is_out_of_memory(&GpuError::DeviceLost("tdr".into()).into()));
    assert!(!is_out_of_memory(&GpuError::Limit("too big".into()).into()));

    // 2. Exceeding `max_buffer_size` returns a clean `GpuError::Limit` without panicking or leaking stats.
    ctx.release_memory().unwrap();
    ctx.reset_peak_memory();
    let v0 = ctx.vram_stats();
    let over = ctx.caps().max_buffer_size.saturating_add(4096);
    assert!(matches!(ctx.alloc(over), Err(GpuError::Limit(_))));
    assert!(matches!(ctx.alloc(u64::MAX - 3), Err(GpuError::Limit(_))));
    let mut fill_ran = false;
    assert!(matches!(ctx.upload_with(over, |_| fill_ran = true), Err(GpuError::Limit(_))));
    assert!(!fill_ran);
    assert_eq!(ctx.vram_stats().live_bytes, v0.live_bytes);

    // 3. Build a cached ForwardPlan and a live sentinel tensor before inducing soft VRAM pressure.
    let mut rng = Rng::seed(3030);
    let mut c1 = Conv2d::new(Conv2dConfig::new(4, 16, 3).padding(1), &mut rng);
    let mut c2 = Conv2d::new(Conv2dConfig::new(16, 8, 3).padding(1), &mut rng);
    c1.to_device(dev).unwrap();
    c2.to_device(dev).unwrap();
    let x = Tensor::randn([2, 4, 16, 16], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
    let state: Vec<Tensor> = c1.parameters().into_iter().chain(c2.parameters()).collect();
    let plans = ForwardPlans::with_enabled(true);
    let visit_state = |f: &mut dyn FnMut(&Tensor)| {
        for t in &state {
            f(t);
        }
    };
    let run_plan = || -> Tensor {
        let _g = no_grad();
        plans
            .run::<folo_nn::Error>(&[1], &x, &visit_state, |inp| {
                let h = c1.forward(inp)?.silu()?;
                Ok(vec![c2.forward(&h)?])
            })
            .unwrap()
            .pop()
            .unwrap()
    };
    let ref_out = run_plan().to_vec::<f32>().unwrap();
    let _ = run_plan();
    let _ = run_plan();
    assert!(
        ctx.plan_stats().0 >= 1 && plans.replays() >= 1,
        "expected ForwardPlan to be recorded and replayed"
    );

    let sentinel_vals: Vec<f32> = (0..65_536).map(|i| (i as f32) * 0.01 - 100.0).collect();
    let sentinel = Tensor::from_vec(sentinel_vals.clone(), [65_536]).unwrap().to_device(dev).unwrap();

    // Disable proactive soft-limit trimming while populating idle pool buckets so an external
    // `FOLO_GPU_VRAM_SOFT_LIMIT_MB` environment variable cannot make this test flaky.
    ctx.set_vram_soft_limit(Some(0));

    // Populate >= 40 MiB of idle pooled buffers across distinct size classes.
    {
        let temps = [
            ctx.alloc(8 * MIB).unwrap(),
            ctx.alloc(10 * MIB).unwrap(),
            ctx.alloc(12 * MIB).unwrap(),
            ctx.alloc(14 * MIB).unwrap(),
        ];
        let v_peak = ctx.vram_stats();
        let p_peak = ctx.pool_stats();
        assert_eq!(v_peak.live_bytes, p_peak.live_bytes);
        assert_eq!(v_peak.peak_live_bytes, p_peak.peak_live_bytes);
        drop(temps);
    }
    let before_trim = ctx.vram_stats();
    assert!(before_trim.pooled_bytes >= 40 * MIB, "expected >=40 MiB pooled, got {:?}", before_trim);

    // Lower soft high-water limit so a fresh 16 MiB miss triggers proactive idle-pool trimming.
    let soft_limit = before_trim.live_bytes + 24 * MIB;
    ctx.set_vram_soft_limit(Some(soft_limit));
    assert_eq!(ctx.vram_stats().soft_limit_bytes, soft_limit);

    let fresh = ctx.alloc(16 * MIB).unwrap();
    let after_trim = ctx.vram_stats();
    assert!(
        after_trim.pressure_trims > before_trim.pressure_trims,
        "expected pressure trim counter to increment: before={before_trim:?}, after={after_trim:?}"
    );
    assert!(
        after_trim.pooled_bytes < before_trim.pooled_bytes,
        "expected idle pooled bytes to shrink: before={before_trim:?}, after={after_trim:?}"
    );
    assert!(
        after_trim.live_bytes + after_trim.pooled_bytes <= soft_limit,
        "expected live + pooled <= soft_limit ({soft_limit}), got {after_trim:?}"
    );

    // Live sentinel tensor AND cached ForwardPlan must remain completely intact and bit-exact.
    assert_eq!(sentinel.to_vec::<f32>().unwrap(), sentinel_vals);
    assert!(ctx.plan_stats().0 >= 1, "soft pool pressure trim must not evict ForwardPlans");
    let replays_before = plans.replays();
    let after_plan_out = run_plan().to_vec::<f32>().unwrap();
    assert_eq!(plans.replays(), replays_before + 1, "ForwardPlan must still replay after high-water trim");
    assert_eq!(after_plan_out, ref_out, "ForwardPlan output drifted after high-water pool trim");

    drop(fresh);
    ctx.set_vram_soft_limit(None);
    if ctx.summary().memory_bytes > 0 {
        assert!(ctx.vram_stats().soft_limit_bytes > 0);
        assert!(ctx.vram_stats().soft_limit_bytes < ctx.summary().memory_bytes);
    }
}
