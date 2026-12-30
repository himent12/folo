//! Paired alternating A/B GPU benchmark for Wave-2 training fusions:
//! 1. Standalone `try_bias_act` (`GELU` for `VitBlock::fc1`, `SiLU` for `SparseRefineLayer::ffn1`)
//!    and `try_bias_mask_softmax` (`SparseRefineLayer` attention scores + `geo_bias` + optional CDN mask).
//! 2. Full 2-layer `SparseRefineLayer` stack (`B=24, K=300, L=2, d_q=256/192, heads=8/6`, matching
//!    and CDN-masked, `F16` AMP and `F32`) forward + backward speedup, dispatch reduction, and peak VRAM.
//!
//! Run with: `FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-gpu --bench bias_act`.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast, with_no_grad};
use folo_gpu::{
    BiasAct, GpuContext, try_bias_act, try_bias_mask_softmax, try_gated_residual_add,
    try_norm_residual_affine, try_qkv_split_heads,
};
use folo_nn::{Forward, LayerNorm, Linear};

fn bench_train_pair(
    ctx: &GpuContext,
    label: &str,
    pairs: usize,
    warmup: usize,
    repeats: usize,
    mut run_step: impl FnMut(bool) -> (Tensor, folo_core::Grads),
) {
    let measure = |fused: bool, f: &mut dyn FnMut(bool) -> (Tensor, folo_core::Grads)| {
        ctx.sync().unwrap();
        let base = ctx.vram_stats().live_bytes;
        let d0 = ctx.work_stats().dispatches;
        ctx.reset_peak_memory();
        let (y, gs) = f(fused);
        ctx.sync().unwrap();
        let peak = ctx.peak_memory().peak_live_bytes.saturating_sub(base) as f64 / (1024.0 * 1024.0);
        let disp = ctx.work_stats().dispatches - d0;
        let out_copy = y.detach().to_device(Device::Cpu).unwrap();
        drop((gs, y));
        ctx.sync().unwrap();
        (out_copy, peak, disp)
    };
    let (yu, peak_u, disp_u) = measure(false, &mut run_step);
    let (yf, peak_f, disp_f) = measure(true, &mut run_step);
    let err = common::max_abs_err(&yu, &yf);

    let mut u_samples = Vec::with_capacity(pairs);
    let mut f_samples = Vec::with_capacity(pairs);
    let mut wins = 0usize;
    for i in 0..pairs {
        let mut pair = [0.0f64; 2];
        for side in [i % 2, 1 - i % 2] {
            let is_fused = side == 1;
            for _ in 0..warmup {
                let (y, gs) = run_step(is_fused);
                drop((gs, y));
            }
            ctx.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..repeats {
                let (y, gs) = run_step(is_fused);
                drop((gs, y));
            }
            ctx.sync().unwrap();
            pair[side] = t0.elapsed().as_secs_f64() * 1e3 / repeats as f64;
        }
        if pair[1] < pair[0] {
            wins += 1;
        }
        u_samples.push(pair[0]);
        f_samples.push(pair[1]);
    }
    let (u_ms, f_ms) = (common::median(u_samples), common::median(f_samples));
    println!(
        "{label:<46} {u_ms:>8.2} {f_ms:>8.2} {:>7.2}x {:>3}/{pairs:<2} {:>11} {:>15} {err:>8.2e}",
        u_ms / f_ms,
        wins,
        format!("{disp_u}->{disp_f}"),
        format!("{peak_u:.0}->{peak_f:.0}MB"),
    );
}

struct BenchSparseLayer {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    gamma1: Tensor,
    norm2: LayerNorm,
    ffn1: Linear,
    ffn2: Linear,
    gamma2: Tensor,
    heads: usize,
}

impl BenchSparseLayer {
    fn new(dev: Device, d_q: usize, heads: usize, rng: &mut Rng) -> Self {
        let mk_lin = |i: usize, o: usize, rng: &mut Rng| -> Linear {
            let std = (1.0 / i as f32).sqrt() * 0.5;
            Linear {
                weight: common::dev_leaf(dev, &[o, i], 0.0, std, DType::F32, rng),
                bias: Some(common::dev_leaf(dev, &[o], 0.0, 0.05, DType::F32, rng)),
            }
        };
        let mk_ln = |rng: &mut Rng| -> LayerNorm {
            let w = common::dev_leaf(dev, &[d_q], 1.0, 0.05, DType::F32, rng);
            let b = common::dev_leaf(dev, &[d_q], 0.0, 0.05, DType::F32, rng);
            LayerNorm::from_tensors(d_q, Some(w), Some(b), 1e-5).unwrap()
        };
        Self {
            norm1: mk_ln(rng),
            qkv: mk_lin(d_q, 3 * d_q, rng),
            proj: mk_lin(d_q, d_q, rng),
            gamma1: common::dev_leaf(dev, &[d_q], 0.05, 0.02, DType::F32, rng),
            norm2: mk_ln(rng),
            ffn1: mk_lin(d_q, 2 * d_q, rng),
            ffn2: mk_lin(2 * d_q, d_q, rng),
            gamma2: common::dev_leaf(dev, &[d_q], 0.05, 0.02, DType::F32, rng),
            heads,
        }
    }

    fn forward(&self, x: &Tensor, geo_bias: &Tensor, attn_mask: Option<&Tensor>, fused: bool) -> Tensor {
        let (b, k, d_q) = x.dims3().unwrap();
        let hd = d_q / self.heads;
        let scale = (hd as f64).powf(-0.5) as f32;
        let ln_f32 = |norm: &LayerNorm, inp: &Tensor| {
            with_autocast(false, || {
                inp.layer_norm(norm.weight.as_ref(), norm.bias.as_ref(), norm.epsilon() as f32).unwrap()
            })
        };
        let lin_f32 = |l: &Linear, inp: &Tensor| common::to_f32(&l.forward(inp).unwrap());
        fn linear_nb<'a>(l: &'a Linear, inp: &Tensor) -> (Tensor, &'a Tensor) {
            let (o, i) = l.weight.dims2().unwrap();
            let rows = inp.numel() / i;
            let mut sh = inp.dims().to_vec();
            *sh.last_mut().unwrap() = o;
            let y =
                inp.reshape([rows, i]).unwrap().matmul(&l.weight.t().unwrap()).unwrap().reshape(sh).unwrap();
            (y, l.bias.as_ref().unwrap())
        }

        let h1 = ln_f32(&self.norm1, x);
        let qkv = lin_f32(&self.qkv, &h1);
        let attn_out = with_autocast(false, || {
            if fused {
                let (q, k_t, v) = try_qkv_split_heads(&qkv, self.heads).unwrap().unwrap();
                let scores = q.matmul_scaled_as(&k_t.transpose(2, 3).unwrap(), scale, DType::F32).unwrap();
                let probs = try_bias_mask_softmax(&scores, geo_bias, attn_mask).unwrap().unwrap();
                probs
                    .matmul(&v)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .reshape([b, k, d_q])
                    .unwrap()
            } else {
                let hv = |off| {
                    qkv.narrow(2, off, d_q)
                        .unwrap()
                        .reshape([b, k, self.heads, hd])
                        .unwrap()
                        .transpose(1, 2)
                        .unwrap()
                };
                let (q, k_t, v) = (hv(0), hv(d_q).transpose(2, 3).unwrap(), hv(2 * d_q));
                let mut scores = q.matmul(&k_t).unwrap().mul_scalar(scale).unwrap().add(geo_bias).unwrap();
                if let Some(m) = attn_mask {
                    scores = scores.add(m).unwrap();
                }
                let probs = scores.softmax(3).unwrap();
                probs
                    .matmul(&v)
                    .unwrap()
                    .transpose(1, 2)
                    .unwrap()
                    .contiguous()
                    .unwrap()
                    .reshape([b, k, d_q])
                    .unwrap()
            }
        });

        if fused {
            let (proj_d, proj_b) = linear_nb(&self.proj, &attn_out);
            let (t1_o, h2) = try_norm_residual_affine(
                x,
                &proj_d,
                Some(proj_b),
                Some(&self.gamma1),
                self.norm2.weight.as_ref(),
                self.norm2.bias.as_ref(),
                self.norm2.epsilon() as f32,
                true,
                DType::F32,
            )
            .unwrap()
            .unwrap();
            let t1 = t1_o.unwrap();
            let (f1_d, f1_b) = linear_nb(&self.ffn1, &h2);
            let f1 = try_bias_act(&f1_d, Some(f1_b), BiasAct::Silu, DType::F32).unwrap().unwrap();
            let (f2_d, f2_b) = linear_nb(&self.ffn2, &f1);
            try_gated_residual_add(&t1, &f2_d, Some(f2_b), Some(&self.gamma2), DType::F32).unwrap().unwrap()
        } else {
            let attn_proj = lin_f32(&self.proj, &attn_out);
            let t1 = with_autocast(false, || {
                x.add(&attn_proj.mul(&self.gamma1.reshape([1, 1, d_q]).unwrap()).unwrap()).unwrap()
            });
            let h2 = ln_f32(&self.norm2, &t1);
            let f1 = lin_f32(&self.ffn1, &h2).silu().unwrap();
            let f2 = lin_f32(&self.ffn2, &f1);
            with_autocast(false, || {
                t1.add(&f2.mul(&self.gamma2.reshape([1, 1, d_q]).unwrap()).unwrap()).unwrap()
            })
        }
    }
}

/// AMP bias addition as a node of its own: `to_f16_cached()` in `no_grad`, and a backward that sums straight to
/// F32. `folo_nn::Linear` runs the same kernels inside its one `linear` node.
fn unfused_amp_linear_bias(x: &Tensor, b: &Tensor) -> Tensor {
    let shape = x.dims().to_vec();
    let d = *shape.last().unwrap();
    let rows = x.numel() / d;
    let y2 = x.reshape([rows, d]).unwrap();
    let out = with_no_grad(|| {
        let b16 = b.to_f16_cached().unwrap();
        y2.add(&b16).unwrap()
    });
    let (y_req, b_req) = (y2.requires_grad(), b.requires_grad());
    Tensor::custom_op("linear_bias_autocast", &[&y2, b], out, move |g| {
        let gy = y_req.then(|| g.clone());
        let gb = b_req.then(|| g.reduce_sum_as([0], false, DType::F32)).transpose()?;
        Ok(vec![gy, gb])
    })
    .unwrap()
    .reshape(shape)
    .unwrap()
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("bias_act", 9) else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    println!("tensor_cores: {} ({}), shader_f16: {}", ctx.tensor_cores(), ctx.tensor_cores_status(), has_f16);
    let mut rng = Rng::seed(2027);

    println!("\n=== 1. Standalone Kernel Micro-Benchmarks (fwd+bwd) ===");
    println!(
        "{:<46} {:>8} {:>8} {:>8} {:>6} {:>11} {:>15} {:>8}",
        "op", "unfus_ms", "fused_ms", "speedup", "wins", "dispatches", "peak_vram", "max_err"
    );

    if has_f16 {
        for &(label, b, n, d, act, out_dt) in &[
            (
                "bias_act GELU DINOv2-S B=16 [16,1604,1536]",
                16usize,
                1604usize,
                1536usize,
                BiasAct::Gelu,
                DType::F16,
            ),
            ("bias_act GELU DINOv2-S B=24 [24,1604,1536]", 24, 1604, 1536, BiasAct::Gelu, DType::F16),
            ("bias_act SiLU SparseFFN B=24 [24,300,512]", 24, 300, 512, BiasAct::Silu, DType::F32),
        ] {
            let x_base = common::dev_randn(dev, &[b, n, d], 0.0, 0.8, DType::F16, &mut rng);
            let b_base = common::dev_randn(dev, &[d], 0.0, 0.2, DType::F32, &mut rng);
            let _ = b_base.to_f16_cached().unwrap();
            let g_base = common::dev_randn(dev, &[b, n, d], 0.0, 0.3, out_dt, &mut rng);
            bench_train_pair(&ctx, label, 7, 2, 3, |fused| {
                let (x, bi) = (x_base.detach().requires_grad_(), b_base.detach().requires_grad_());
                let y = if fused {
                    try_bias_act(&x, Some(&bi), act, out_dt).unwrap().unwrap()
                } else {
                    // The kernels of `Linear`'s AMP bias addition, an optional cast to F32 and the activation.
                    let pre = unfused_amp_linear_bias(&x, &bi);
                    let pre = if pre.dtype() == out_dt { pre } else { pre.to_dtype(out_dt).unwrap() };
                    match act {
                        BiasAct::Gelu => pre.gelu().unwrap(),
                        BiasAct::Silu => pre.silu().unwrap(),
                    }
                };
                let gs = y.backward_with(&g_base).unwrap();
                (y, gs)
            });
        }
    }

    {
        let (b, h, k) = (24usize, 6usize, 300usize);
        let sc_base = common::dev_randn(dev, &[b, h, k, k], 0.0, 0.5, DType::F32, &mut rng);
        let bi_base = common::dev_randn(dev, &[b, h, k, k], 0.0, 0.4, DType::F32, &mut rng);
        let mk_base = Tensor::zeros([b, 1, k, k]).to_device(dev).unwrap();
        let go_base = common::dev_randn(dev, &[b, h, k, k], 0.0, 0.3, DType::F32, &mut rng);
        for &(label, use_mask) in &[
            ("bias_mask_softmax [24,6,300,300] (no mask)", false),
            ("bias_mask_softmax [24,6,300,300] (+CDN mask)", true),
        ] {
            let mk = use_mask.then_some(&mk_base);
            bench_train_pair(&ctx, label, 7, 2, 3, |fused| {
                let (sc, bi) = (sc_base.detach().requires_grad_(), bi_base.detach().requires_grad_());
                let y = if fused {
                    try_bias_mask_softmax(&sc, &bi, mk).unwrap().unwrap()
                } else {
                    let mut s = sc.add(&bi).unwrap();
                    if let Some(m) = mk {
                        s = s.add(m).unwrap();
                    }
                    s.softmax(3).unwrap()
                };
                let gs = y.backward_with(&go_base).unwrap();
                (y, gs)
            });
        }
    }

    println!("\n=== 2. Full SparseRefineLayer Stack (B=24, K=300, L=2, fwd+bwd) ===");
    println!(
        "{:<46} {:>8} {:>8} {:>8} {:>6} {:>11} {:>15} {:>8}",
        "workload (L=2 SparseRefineLayer)",
        "unfus_ms",
        "fused_ms",
        "speedup",
        "wins",
        "dispatches",
        "peak_vram",
        "max_err"
    );
    let workloads: &[(&str, usize, usize, usize, usize, bool, bool)] = if has_f16 {
        &[
            ("folo2-l B=24 K=300 L=2 d=192 h=6 AMP", 24, 300, 192, 6, true, false),
            ("folo2-l B=24 K=300 L=2 d=192 h=6 AMP +mask", 24, 300, 192, 6, true, true),
            ("folo2-x B=24 K=300 L=2 d=256 h=8 AMP", 24, 300, 256, 8, true, false),
            ("folo2-l B=24 K=300 L=2 d=192 h=6 F32", 24, 300, 192, 6, false, false),
        ]
    } else {
        &[("folo2-l B=24 K=300 L=2 d=192 h=6 F32", 24, 300, 192, 6, false, false)]
    };
    for &(label, b, k, d_q, heads, use_amp, use_mask) in workloads {
        let layers: Vec<BenchSparseLayer> =
            (0..2).map(|_| BenchSparseLayer::new(dev, d_q, heads, &mut rng)).collect();
        let x_in = common::dev_randn(dev, &[b, k, d_q], 0.0, 0.5, DType::F32, &mut rng);
        let gb_in: Vec<Tensor> = (0..2)
            .map(|_| common::dev_randn(dev, &[b, heads, k, k], 0.0, 0.3, DType::F32, &mut rng))
            .collect();
        let mk_in = use_mask.then(|| Tensor::zeros([b, 1, k, k]).to_device(dev).unwrap());
        let go_in = common::dev_randn(dev, &[b, k, d_q], 0.0, 0.2, DType::F32, &mut rng);

        bench_train_pair(&ctx, label, 7, 1, 2, |fused| {
            let x0 = x_in.detach().requires_grad_();
            let gbs: Vec<Tensor> = gb_in.iter().map(|t| t.detach().requires_grad_()).collect();
            let y = with_autocast(use_amp, || {
                let mut cur = x0.clone();
                for (l, gb) in layers.iter().zip(&gbs) {
                    cur = l.forward(&cur, gb, mk_in.as_ref(), fused);
                }
                cur
            });
            let gs = y.backward_with(&go_in).unwrap();
            (y, gs)
        });
    }

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
