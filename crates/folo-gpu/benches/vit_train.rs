//! Paired alternating A/B GPU benchmark for differentiable ViT training fusions:
//! - `vit_qkv_split` + `flash_attn` + `vit_win_unpart_{fwd,bwd}` + `vit_qkv_pack_bwd`
//! - `vit_qkv_split_bias` + `vit_qkv_pack_bias_bwd`: the `qkv` bias inside the split and pack, at `C = 384` and `768`
//! - `norm_res_train_fwd` + `norm_bwd_one_pass` + `gated_res_add` + `gated_res_bwd` + `split_col_sum_finish`
//!
//! Compares fused vs unfused:
//! 1. Standalone kernel-level `DINOv2-S reg4` `B=16` (`[16, 1604, 384]`) AMP fwd+bwd micro-benchmarks.
//! 2. Full 12-block `DINOv2-S reg4` (`dim=384, heads=6, mlp=4x, ws=10, gh=gw=40, reg=4, global=[2,5,8,11]`):
//!    - `B=16` 640×640 `F16` AMP forward + backward (uncheckpointed and `grad_checkpoint=true`)
//!    - `B=24` 640×640 `F16` AMP forward + backward (`grad_checkpoint=true`)
//!    - `B=1` 640×640 `F16` & `F32` inference (`no_grad`)
//!
//! Run with: `FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-gpu --bench vit_train`.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast, with_no_grad};
use folo_gpu::{
    BiasAct, GpuContext, try_bias_act, try_gated_residual_add, try_norm_residual_affine,
    try_vit_qkv_bias_flash_attn, try_vit_qkv_flash_attn,
};
use folo_nn::{Forward, LayerNorm, Linear, Module, TensorKind, checkpoint_module};

const DIM: usize = 384;
const HEADS: usize = 6;
const HD: usize = DIM / HEADS;
const MLP_DIM: usize = DIM * 4;
const DEPTH: usize = 12;
const GH: usize = 40;
const GW: usize = 40;
const WS: usize = 10;
const NUM_REG: usize = 4;
const TOTAL_N: usize = NUM_REG + GH * GW;
const EPS: f32 = 1e-6;
const GLOBAL_LAYERS: [usize; 4] = [2, 5, 8, 11];

struct BenchVitBlock {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ls1: Tensor,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    ls2: Tensor,
    is_global: bool,
}

impl BenchVitBlock {
    fn new(dev: Device, is_global: bool, rng: &mut Rng) -> Self {
        let mk_lin = |i: usize, o: usize, rng: &mut Rng| -> Linear {
            let std = (1.0 / i as f32).sqrt() * 0.5;
            Linear {
                weight: common::dev_leaf(dev, &[o, i], 0.0, std, DType::F32, rng),
                bias: Some(common::dev_leaf(dev, &[o], 0.0, 0.05, DType::F32, rng)),
            }
        };
        let mk_ln = |rng: &mut Rng| -> LayerNorm {
            let w = common::dev_leaf(dev, &[DIM], 1.0, 0.05, DType::F32, rng);
            let b = common::dev_leaf(dev, &[DIM], 0.0, 0.05, DType::F32, rng);
            LayerNorm::from_tensors(DIM, Some(w), Some(b), EPS as f64).unwrap()
        };
        Self {
            norm1: mk_ln(rng),
            qkv: mk_lin(DIM, 3 * DIM, rng),
            proj: mk_lin(DIM, DIM, rng),
            ls1: common::dev_leaf(dev, &[DIM], 0.01, 0.005, DType::F32, rng),
            norm2: mk_ln(rng),
            fc1: mk_lin(DIM, MLP_DIM, rng),
            fc2: mk_lin(MLP_DIM, DIM, rng),
            ls2: common::dev_leaf(dev, &[DIM], 0.01, 0.005, DType::F32, rng),
            is_global,
        }
    }

    fn shallow_clone(&self) -> Self {
        let lin = |l: &Linear| Linear { weight: l.weight.clone(), bias: l.bias.clone() };
        let ln = |n: &LayerNorm| {
            LayerNorm::from_tensors(n.dim(), n.weight.clone(), n.bias.clone(), n.epsilon()).unwrap()
        };
        Self {
            norm1: ln(&self.norm1),
            qkv: lin(&self.qkv),
            proj: lin(&self.proj),
            ls1: self.ls1.clone(),
            norm2: ln(&self.norm2),
            fc1: lin(&self.fc1),
            fc2: lin(&self.fc2),
            ls2: self.ls2.clone(),
            is_global: self.is_global,
        }
    }

    fn to_dtype_clone(&self, dt: DType) -> Self {
        let c = |t: &Tensor| if t.dtype() == dt { t.detach() } else { t.detach().to_dtype(dt).unwrap() };
        let lin = |l: &Linear| Linear { weight: c(&l.weight), bias: l.bias.as_ref().map(c) };
        let ln = |n: &LayerNorm| {
            LayerNorm::from_tensors(n.dim(), n.weight.as_ref().map(c), n.bias.as_ref().map(c), n.epsilon())
                .unwrap()
        };
        Self {
            norm1: ln(&self.norm1),
            qkv: lin(&self.qkv),
            proj: lin(&self.proj),
            ls1: self.ls1.detach(),
            norm2: ln(&self.norm2),
            fc1: lin(&self.fc1),
            fc2: lin(&self.fc2),
            ls2: self.ls2.detach(),
            is_global: self.is_global,
        }
    }

    fn forward_impl(&self, x: &Tensor, attn_dt: DType, fused: bool) -> Tensor {
        let (b, n, c) = x.dims3().unwrap();
        let scale = (HD as f64).powf(-0.5) as f32;
        let ln_f32 = |norm: &LayerNorm, inp: &Tensor| -> Tensor {
            with_autocast(false, || {
                let w = norm.weight.as_ref().map(common::to_f32);
                let bi = norm.bias.as_ref().map(common::to_f32);
                inp.layer_norm(w.as_ref(), bi.as_ref(), EPS).unwrap()
            })
        };
        let active_ac = folo_core::autocast_dtype().is_some() && folo_core::backend::computes_f16(x.device());
        let align = |t: &Tensor, target: DType| -> Tensor {
            if t.dtype() != target && !active_ac { t.to_dtype(target).unwrap() } else { t.clone() }
        };
        let to_dt = |t: Tensor, dt: DType| if t.dtype() == dt { t } else { t.to_dtype(dt).unwrap() };
        fn linear_nb<'a>(layer: &'a Linear, inp: &Tensor) -> (Tensor, &'a Tensor) {
            let (o, i) = layer.weight.dims2().unwrap();
            let rows = inp.numel() / i;
            let mut sh = inp.dims().to_vec();
            *sh.last_mut().unwrap() = o;
            let y = inp
                .reshape([rows, i])
                .unwrap()
                .matmul(&layer.weight.t().unwrap())
                .unwrap()
                .reshape(sh)
                .unwrap();
            (y, layer.bias.as_ref().unwrap())
        }
        let res_scale = |base: &Tensor, delta: &Tensor, ls: &Tensor| -> Tensor {
            with_autocast(false, || base.add(&delta.mul(&ls.reshape([1, 1, c]).unwrap()).unwrap()).unwrap())
        };

        let n1 = ln_f32(&self.norm1, x);
        let qkv_in = align(&n1, self.qkv.weight.dtype());
        let (qkv, qkv_bias) = if fused {
            let (y, bias) = linear_nb(&self.qkv, &qkv_in);
            (y, Some(bias))
        } else {
            (self.qkv.forward(&qkv_in).unwrap(), None)
        };
        let qkv = to_dt(qkv, attn_dt);

        let win = (!self.is_global).then_some((GH, GW, WS, WS, NUM_REG));
        let attn = with_autocast(false, || {
            if fused {
                return try_vit_qkv_bias_flash_attn(&qkv, qkv_bias, HEADS, scale, win).unwrap().unwrap();
            }
            let run_fa = |qkv_t: &Tensor, batch: usize, seq: usize| -> Tensor {
                let hv = |off| {
                    qkv_t
                        .narrow(2, off, c)
                        .unwrap()
                        .reshape([batch, seq, HEADS, HD])
                        .unwrap()
                        .transpose(1, 2)
                        .unwrap()
                        .contiguous()
                        .unwrap()
                };
                let (q, k, v) = (hv(0), hv(c), hv(2 * c));
                Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)
                    .unwrap()
                    .reshape([batch, seq, c])
                    .unwrap()
            };
            if self.is_global {
                return run_fa(&qkv, b, n);
            }
            let (nw_h, nw_w) = (GH / WS, GW / WS);
            let num_win = nw_h * nw_w;
            let win_tok = WS * WS;
            let c3 = 3 * c;
            let qkv_reg = qkv.narrow(1, 0, NUM_REG).unwrap();
            let qkv_sp = qkv.narrow(1, NUM_REG, GH * GW).unwrap();
            let qkv_reg_w = qkv_reg
                .unsqueeze(1)
                .unwrap()
                .repeat(&[1, num_win, 1, 1])
                .unwrap()
                .reshape([b * num_win, NUM_REG, c3])
                .unwrap();
            let qkv_sp_w = qkv_sp
                .reshape([b * nw_h, WS, nw_w, WS * c3])
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape([b * num_win, win_tok, c3])
                .unwrap();
            let qkv_w = Tensor::cat(&[&qkv_reg_w, &qkv_sp_w], 1).unwrap();
            let out_w = run_fa(&qkv_w, b * num_win, NUM_REG + win_tok);
            let out_reg = out_w
                .narrow(1, 0, NUM_REG)
                .unwrap()
                .reshape([b, num_win, NUM_REG, c])
                .unwrap()
                .mean(1, false)
                .unwrap();
            let out_sp = out_w
                .narrow(1, NUM_REG, win_tok)
                .unwrap()
                .reshape([b * nw_h, nw_w, WS, WS * c])
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape([b, GH * GW, c])
                .unwrap();
            Tensor::cat(&[&out_reg, &out_sp], 1).unwrap()
        });

        let (t1, fc1_in) = if fused {
            let (proj_d, proj_b) = linear_nb(&self.proj, &align(&attn, self.proj.weight.dtype()));
            let n2_dt = if active_ac { DType::F32 } else { self.fc1.weight.dtype() };
            let (t1_o, n2) = try_norm_residual_affine(
                x,
                &proj_d,
                Some(proj_b),
                Some(&self.ls1),
                self.norm2.weight.as_ref(),
                self.norm2.bias.as_ref(),
                EPS,
                true,
                n2_dt,
            )
            .unwrap()
            .unwrap();
            (t1_o.unwrap(), n2)
        } else {
            let p_out = self.proj.forward(&align(&attn, self.proj.weight.dtype())).unwrap();
            let t1 = res_scale(x, &common::to_f32(&p_out), &self.ls1);
            let n2 = align(&ln_f32(&self.norm2, &t1), self.fc1.weight.dtype());
            (t1, n2)
        };
        let h = if fused {
            let (fc1_d, fc1_b) = linear_nb(&self.fc1, &fc1_in);
            try_bias_act(&fc1_d, Some(fc1_b), BiasAct::Gelu, attn_dt).unwrap().unwrap()
        } else {
            to_dt(self.fc1.forward(&fc1_in).unwrap(), attn_dt).gelu().unwrap()
        };
        if fused {
            let (fc2_d, fc2_b) = linear_nb(&self.fc2, &align(&h, self.fc2.weight.dtype()));
            try_gated_residual_add(&t1, &fc2_d, Some(fc2_b), Some(&self.ls2), DType::F32).unwrap().unwrap()
        } else {
            let f2 = self.fc2.forward(&align(&h, self.fc2.weight.dtype())).unwrap();
            res_scale(&t1, &common::to_f32(&f2), &self.ls2)
        }
    }

    fn forward_ckpt(&self, x: &Tensor, attn_dt: DType, fused: bool) -> Tensor {
        let blk = self.shallow_clone();
        checkpoint_module(self, &[x], move |xs| Ok(blk.forward_impl(&xs[0], attn_dt, fused))).unwrap()
    }
}

impl Module for BenchVitBlock {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("ls1", &self.ls1, TensorKind::Parameter);
        f("ls2", &self.ls2, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm1", &self.norm1);
        f("qkv", &self.qkv);
        f("proj", &self.proj);
        f("norm2", &self.norm2);
        f("fc1", &self.fc1);
        f("fc2", &self.fc2);
    }
}

fn run_stack(blocks: &[BenchVitBlock], x: &Tensor, attn_dt: DType, fused: bool, ckpt: bool) -> Tensor {
    let mut cur = x.clone();
    for blk in blocks {
        cur = if ckpt {
            blk.forward_ckpt(&cur, attn_dt, fused)
        } else {
            blk.forward_impl(&cur, attn_dt, fused)
        };
    }
    cur
}

/// The kernels of `Linear`'s bias add under AMP: an `F16` add, and an `F32` sum over the rows for the gradient.
fn amp_bias_add(x: &Tensor, bias: &Tensor) -> Tensor {
    let d = bias.numel();
    let rows = x.reshape([x.numel() / d, d]).unwrap();
    let out = with_no_grad(|| rows.add(&bias.to_f16_cached().unwrap()).unwrap());
    Tensor::custom_op("linear_bias_autocast", &[&rows, bias], out, |g| {
        Ok(vec![Some(g.clone()), Some(g.reduce_sum_as([0], false, DType::F32)?)])
    })
    .unwrap()
    .reshape(x.dims().to_vec())
    .unwrap()
}

/// The `qkv` bias of a ViT block added before the fused attention, against inside it, at `B = 8`.
fn bench_qkv_bias(ctx: &GpuContext, dev: Device, rng: &mut Rng) {
    let b = 8usize;
    for dim in [384usize, 768] {
        let qkv = common::dev_randn(dev, &[b, TOTAL_N, 3 * dim], 0.0, 0.3, DType::F16, rng);
        let bias = common::dev_randn(dev, &[3 * dim], 0.0, 0.05, DType::F32, rng);
        let go = common::dev_randn(dev, &[b, TOTAL_N, dim], 0.0, 0.3, DType::F16, rng);
        let (heads, scale) = (dim / HD, (HD as f32).powf(-0.5));
        for (kind, win) in [("window", Some((GH, GW, WS, WS, NUM_REG))), ("global", None)] {
            bench_train_pair(
                ctx,
                &format!("qkv bias in {kind} attention (B=8, C={dim})"),
                9,
                2,
                8,
                |fused| {
                    let (q, bi) = (qkv.detach().requires_grad_(), bias.detach().requires_grad_());
                    let y = if fused {
                        try_vit_qkv_bias_flash_attn(&q, Some(&bi), heads, scale, win)
                    } else {
                        try_vit_qkv_flash_attn(&amp_bias_add(&q, &bi), heads, scale, win)
                    };
                    let y = y.unwrap().unwrap();
                    let gs = y.backward_with(&go).unwrap();
                    (y, gs)
                },
            );
        }
    }
}

fn bench_train_pair(
    ctx: &GpuContext,
    label: &str,
    pairs: usize,
    warmup: usize,
    repeats: usize,
    mut run_step: impl FnMut(bool) -> (Tensor, folo_core::Grads),
) {
    // 1. Correctness + VRAM + dispatch count comparison.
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

    // 2. Paired alternating A/B timing.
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
        "{label:<44} {u_ms:>8.2} {f_ms:>8.2} {:>7.2}x {:>3}/{pairs:<2} {:>11} {:>15} {err:>8.2e}",
        u_ms / f_ms,
        wins,
        format!("{disp_u}->{disp_f}"),
        format!("{peak_u:.0}->{peak_f:.0}MB"),
    );
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("vit_train", 9) else { return };
    println!(
        "tensor_cores: {} ({}), shader_f16: {}",
        ctx.tensor_cores(),
        ctx.tensor_cores_status(),
        ctx.caps().shader_f16
    );
    let has_f16 = folo_core::backend::computes_f16(dev);
    let mut rng = Rng::seed(2026);

    // 1. Standalone kernel-level micro-benchmarks at DINOv2-S 640p B=16 (`[16, 1604, 384]` F16 AMP fwd+bwd).
    if has_f16 {
        println!(
            "\n=== 1. Standalone ViT Training Op Micro-Benchmarks (DINOv2-S reg4, B=16, 1604x384, F16 AMP fwd+bwd) ==="
        );
        println!(
            "{:<44} {:>8} {:>8} {:>8} {:>6} {:>11} {:>15} {:>8}",
            "op (B=16, 1604x384)",
            "unfus_ms",
            "fused_ms",
            "speedup",
            "wins",
            "dispatches",
            "peak_vram",
            "max_err"
        );
        let b = 16usize;
        let qkv_base = common::dev_randn(dev, &[b, TOTAL_N, 3 * DIM], 0.0, 0.3, DType::F16, &mut rng);
        let go_attn = common::dev_randn(dev, &[b, TOTAL_N, DIM], 0.0, 0.3, DType::F16, &mut rng);
        let scale = (HD as f64).powf(-0.5) as f32;
        for (lbl, win) in [
            ("windowed QKV+FlashAttn+Unpart (ws=10,r=4)", Some((GH, GW, WS, WS, NUM_REG))),
            ("global QKV+FlashAttn (N=1604)", None),
        ] {
            bench_train_pair(&ctx, lbl, 7, 2, 2, |fused| {
                let qkv = qkv_base.detach().requires_grad_();
                let y = if fused {
                    try_vit_qkv_flash_attn(&qkv, HEADS, scale, win).unwrap().unwrap()
                } else {
                    let hv = |t: &Tensor, batch: usize, seq: usize, off: usize| {
                        t.narrow(2, off, DIM)
                            .unwrap()
                            .reshape([batch, seq, HEADS, HD])
                            .unwrap()
                            .transpose(1, 2)
                            .unwrap()
                            .contiguous()
                            .unwrap()
                    };
                    match win {
                        None => {
                            let (q, k, v) = (
                                hv(&qkv, b, TOTAL_N, 0),
                                hv(&qkv, b, TOTAL_N, DIM),
                                hv(&qkv, b, TOTAL_N, 2 * DIM),
                            );
                            Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)
                                .unwrap()
                                .reshape([b, TOTAL_N, DIM])
                                .unwrap()
                        }
                        Some((gh, gw, wh, ww, nr)) => {
                            let (nw_h, nw_w) = (gh / wh, gw / ww);
                            let nw = nw_h * nw_w;
                            let wt = wh * ww;
                            let c3 = 3 * DIM;
                            let qr = qkv
                                .narrow(1, 0, nr)
                                .unwrap()
                                .unsqueeze(1)
                                .unwrap()
                                .repeat(&[1, nw, 1, 1])
                                .unwrap()
                                .reshape([b * nw, nr, c3])
                                .unwrap();
                            let qs = qkv
                                .narrow(1, nr, gh * gw)
                                .unwrap()
                                .reshape([b * nw_h, wh, nw_w, ww * c3])
                                .unwrap()
                                .transpose(1, 2)
                                .unwrap()
                                .contiguous()
                                .unwrap()
                                .reshape([b * nw, wt, c3])
                                .unwrap();
                            let qw = Tensor::cat(&[&qr, &qs], 1).unwrap();
                            let sw = nr + wt;
                            let (q, k, v) = (
                                hv(&qw, b * nw, sw, 0),
                                hv(&qw, b * nw, sw, DIM),
                                hv(&qw, b * nw, sw, 2 * DIM),
                            );
                            let ow = Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true)
                                .unwrap()
                                .reshape([b * nw, sw, DIM])
                                .unwrap();
                            let or = ow
                                .narrow(1, 0, nr)
                                .unwrap()
                                .reshape([b, nw, nr, DIM])
                                .unwrap()
                                .mean(1, false)
                                .unwrap();
                            let os = ow
                                .narrow(1, nr, wt)
                                .unwrap()
                                .reshape([b * nw_h, nw_w, wh, ww * DIM])
                                .unwrap()
                                .transpose(1, 2)
                                .unwrap()
                                .contiguous()
                                .unwrap()
                                .reshape([b, gh * gw, DIM])
                                .unwrap();
                            Tensor::cat(&[&or, &os], 1).unwrap()
                        }
                    }
                };
                let gs = y.backward_with(&go_attn).unwrap();
                (y, gs)
            });
        }

        bench_qkv_bias(&ctx, dev, &mut rng);

        let x32 = common::dev_randn(dev, &[b, TOTAL_N, DIM], 0.0, 0.5, DType::F32, &mut rng);
        let dl16 = common::dev_randn(dev, &[b, TOTAL_N, DIM], 0.0, 0.5, DType::F16, &mut rng);
        let db32 = common::dev_randn(dev, &[DIM], 0.0, 0.1, DType::F32, &mut rng);
        let ls32 = common::dev_randn(dev, &[DIM], 0.01, 0.01, DType::F32, &mut rng);
        let w32 = common::dev_randn(dev, &[DIM], 1.0, 0.1, DType::F32, &mut rng);
        let b32 = common::dev_randn(dev, &[DIM], 0.0, 0.1, DType::F32, &mut rng);
        let g32 = common::dev_randn(dev, &[b, TOTAL_N, DIM], 0.0, 0.3, DType::F32, &mut rng);

        bench_train_pair(&ctx, "norm_res_affine (bias+ls1+LN, F32 out)", 7, 2, 4, |fused| {
            let (x, dl, db, ls, w, bi) = (
                x32.detach().requires_grad_(),
                dl16.detach().requires_grad_(),
                db32.detach().requires_grad_(),
                ls32.detach().requires_grad_(),
                w32.detach().requires_grad_(),
                b32.detach().requires_grad_(),
            );
            let n2 = if fused {
                try_norm_residual_affine(
                    &x,
                    &dl,
                    Some(&db),
                    Some(&ls),
                    Some(&w),
                    Some(&bi),
                    EPS,
                    true,
                    DType::F32,
                )
                .unwrap()
                .unwrap()
                .1
            } else {
                let d_f = dl.to_dtype(DType::F32).unwrap().add(&db).unwrap();
                let t1 = x.add(&d_f.mul(&ls.reshape([1, 1, DIM]).unwrap()).unwrap()).unwrap();
                t1.layer_norm(Some(&w), Some(&bi), EPS).unwrap()
            };
            let gs = n2.backward_with(&g32).unwrap();
            (n2, gs)
        });

        bench_train_pair(&ctx, "gated_res_add (bias+ls2+add, F32 out)", 7, 2, 4, |fused| {
            let (x, dl, db, ls) = (
                x32.detach().requires_grad_(),
                dl16.detach().requires_grad_(),
                db32.detach().requires_grad_(),
                ls32.detach().requires_grad_(),
            );
            let y = if fused {
                try_gated_residual_add(&x, &dl, Some(&db), Some(&ls), DType::F32).unwrap().unwrap()
            } else {
                let d_f = dl.to_dtype(DType::F32).unwrap().add(&db).unwrap();
                x.add(&d_f.mul(&ls.reshape([1, 1, DIM]).unwrap()).unwrap()).unwrap()
            };
            let gs = y.backward_with(&g32).unwrap();
            (y, gs)
        });

        let fc1_d16 = common::dev_randn(dev, &[b, TOTAL_N, MLP_DIM], 0.0, 0.8, DType::F16, &mut rng);
        let fc1_b32 = common::dev_randn(dev, &[MLP_DIM], 0.0, 0.2, DType::F32, &mut rng);
        let _ = fc1_b32.to_f16_cached().unwrap();
        let fc1_g16 = common::dev_randn(dev, &[b, TOTAL_N, MLP_DIM], 0.0, 0.3, DType::F16, &mut rng);
        bench_train_pair(&ctx, "bias_act GELU (fc1 bias+GELU, F16 out)", 7, 2, 4, |fused| {
            let (x, bi) = (fc1_d16.detach().requires_grad_(), fc1_b32.detach().requires_grad_());
            let y = if fused {
                try_bias_act(&x, Some(&bi), BiasAct::Gelu, DType::F16).unwrap().unwrap()
            } else {
                amp_bias_add(&x, &bi).gelu().unwrap()
            };
            let gs = y.backward_with(&fc1_g16).unwrap();
            (y, gs)
        });
    }

    // 2. Full 12-block DINOv2-S reg4 end-to-end training & inference benchmarks.
    println!(
        "\n=== 2. Full 12-Block DINOv2-S reg4 (dim=384, h=6, ws=10, 40x40+4=1604 tok) Fused vs Unfused ==="
    );
    println!(
        "{:<44} {:>8} {:>8} {:>8} {:>6} {:>11} {:>15} {:>8}",
        "workload (12 blocks)",
        "unfus_ms",
        "fused_ms",
        "speedup",
        "wins",
        "dispatches",
        "peak_vram",
        "max_err"
    );
    let blocks: Vec<BenchVitBlock> =
        (0..DEPTH).map(|i| BenchVitBlock::new(dev, GLOBAL_LAYERS.contains(&i), &mut rng)).collect();

    if has_f16 {
        for &(label, b, ckpt) in &[
            ("B=16 640p F16 AMP train (uncheckpointed)", 16usize, false),
            ("B=16 640p F16 AMP train (grad_checkpoint)", 16, true),
            ("B=24 640p F16 AMP train (grad_checkpoint)", 24, true),
        ] {
            let x_in = common::dev_randn(dev, &[b, TOTAL_N, DIM], 0.0, 0.5, DType::F32, &mut rng);
            let go = common::dev_randn(dev, &[b, TOTAL_N, DIM], 0.0, 0.1, DType::F32, &mut rng);
            bench_train_pair(&ctx, label, 7, 1, 1, |fused| {
                let x = x_in.detach().requires_grad_();
                let y = with_autocast(true, || run_stack(&blocks, &x, DType::F16, fused, ckpt));
                let gs = y.backward_with(&go).unwrap();
                (y, gs)
            });
        }
    }

    // 3. B=1 640p Inference (`no_grad`) in F16 and F32.
    let x1 = common::dev_randn(dev, &[1, TOTAL_N, DIM], 0.0, 0.5, DType::F32, &mut rng);
    let infer_modes: &[DType] = if has_f16 { &[DType::F16, DType::F32] } else { &[DType::F32] };
    for &dt in infer_modes {
        let blocks_inf: Vec<BenchVitBlock> = blocks.iter().map(|b| b.to_dtype_clone(dt)).collect();
        let label = format!("B=1 640p {} inference (no_grad)", common::dt_label(dt));
        let (yu, du) =
            common::trace_count(&ctx, || with_no_grad(|| run_stack(&blocks_inf, &x1, dt, false, false)));
        let (yf, df) =
            common::trace_count(&ctx, || with_no_grad(|| run_stack(&blocks_inf, &x1, dt, true, false)));
        let err = common::max_abs_err(&yu, &yf);
        const PAIRS: usize = 7;
        const WARMUP: usize = 3;
        let repeats = if dt == DType::F16 { 8 } else { 4 };
        let mut u_s = Vec::with_capacity(PAIRS);
        let mut f_s = Vec::with_capacity(PAIRS);
        let mut wins = 0usize;
        for i in 0..PAIRS {
            let mut pair = [0.0f64; 2];
            for side in [i % 2, 1 - i % 2] {
                let is_fused = side == 1;
                for _ in 0..WARMUP {
                    with_no_grad(|| drop(run_stack(&blocks_inf, &x1, dt, is_fused, false)));
                }
                ctx.sync().unwrap();
                let t0 = Instant::now();
                for _ in 0..repeats {
                    with_no_grad(|| drop(run_stack(&blocks_inf, &x1, dt, is_fused, false)));
                }
                ctx.sync().unwrap();
                pair[side] = t0.elapsed().as_secs_f64() * 1e3 / repeats as f64;
            }
            if pair[1] < pair[0] {
                wins += 1;
            }
            u_s.push(pair[0]);
            f_s.push(pair[1]);
        }
        let (u_ms, f_ms) = (common::median(u_s), common::median(f_s));
        println!(
            "{label:<44} {u_ms:>8.2} {f_ms:>8.2} {:>7.2}x {:>3}/{PAIRS:<2} {:>11} {:>15} {err:>8.2e}",
            u_ms / f_ms,
            wins,
            format!("{du}->{df}"),
            "infer",
        );
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
