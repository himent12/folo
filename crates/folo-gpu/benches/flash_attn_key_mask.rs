//! Paired alternating A/B GPU benchmark for key-padding masked FlashAttention-2
//! (`folo_gpu::try_vit_qkv_flash_attn_key_mask` & `try_flash_attn_key_mask`) on non-divisible
//! multi-scale padded ViT windows (`608×608` -> `38×38`, 16 windows; `736×736` -> `46×46`, 25 windows;
//! `DINOv2-S reg4`: `dim=384, heads=6, hd=64, mlp=4x, ws=10, num_reg=4, seq=104`).
//!
//! Compares unfused `Q @ K^T + mask + softmax + P @ V` vs fused Tensor-Core
//! `try_vit_qkv_flash_attn_key_mask` (`F16` AMP `fwd+bwd`) on:
//! 1. Standalone `run_masked_attn` (`qkv_w -> out_w`) at `608×608` & `736×736`, `B=16` & `B=24`.
//! 2. Full padded windowed `VitBlock` (`norm1 + qkv + pad/part + masked attn + unpart + proj +
//!    norm_res + MLP + gated_res`) at `608×608` & `736×736`, `B=16` & `B=24`.
//! 3. Masked vs unmasked Tensor-Core FlashAttention-2 overhead at the exact same shapes.
//!
//! Run with: `FOLO_GPU_TENSOR_CORES=1 cargo bench -p folo-gpu --bench flash_attn_key_mask`.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use folo_gpu::{
    GpuContext, try_flash_attn_key_mask, try_gated_residual_add, try_norm_residual_affine,
    try_vit_qkv_flash_attn_key_mask,
};
use folo_nn::{Forward, LayerNorm, Linear};

const DIM: usize = 384;
const HEADS: usize = 6;
const HD: usize = DIM / HEADS;
const MLP_DIM: usize = DIM * 4;
const WS: usize = 10;
const NUM_REG: usize = 4;
const EPS: f32 = 1e-6;

fn build_vit_window_mask(gh: usize, gw: usize, ws: usize, num_reg: usize) -> (usize, usize, Vec<f32>) {
    let (wh, ww) = (ws.min(gh), ws.min(gw));
    let (nw_h, nw_w) = (gh.div_ceil(wh), gw.div_ceil(ww));
    let (num_win, seq) = (nw_h * nw_w, num_reg + wh * ww);
    let mut m = vec![0.0f32; num_win * seq];
    for wy in 0..nw_h {
        for wx in 0..nw_w {
            let base = (wy * nw_w + wx) * seq;
            for ry in 0..wh {
                for rx in 0..ww {
                    if wy * wh + ry >= gh || wx * ww + rx >= gw {
                        m[base + num_reg + ry * ww + rx] = -1e9;
                    }
                }
            }
        }
    }
    (num_win, seq, m)
}

fn run_masked_attn(
    qkv: &Tensor,
    (b, num_win, seq): (usize, usize, usize),
    scale: f32,
    mask_4d: &Tensor,
    fused: bool,
) -> Tensor {
    let batch = b * num_win;
    let attn_dt = qkv.dtype();
    if fused {
        let key_mask = mask_4d.reshape([num_win, seq]).unwrap();
        return try_vit_qkv_flash_attn_key_mask(qkv, HEADS, &key_mask, scale).unwrap().unwrap();
    }
    let view = |off| {
        qkv.narrow(2, off, DIM).unwrap().reshape([batch, seq, HEADS, HD]).unwrap().transpose(1, 2).unwrap()
    };
    let (q, k, v) = (view(0), view(DIM), view(2 * DIM));
    let probs = q
        .matmul_scaled_as(&k.transpose(2, 3).unwrap(), scale, DType::F32)
        .unwrap()
        .reshape([b, num_win, HEADS * seq, seq])
        .unwrap()
        .add(mask_4d)
        .unwrap()
        .reshape([batch, HEADS, seq, seq])
        .unwrap()
        .softmax(3)
        .unwrap();
    let probs_mm = probs.to_dtype(attn_dt).unwrap();
    probs_mm
        .matmul(&v)
        .unwrap()
        .transpose(1, 2)
        .unwrap()
        .contiguous()
        .unwrap()
        .reshape([batch, seq, DIM])
        .unwrap()
}

struct PaddedVitBlock {
    norm1: LayerNorm,
    qkv: Linear,
    proj: Linear,
    ls1: Tensor,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    ls2: Tensor,
}

impl PaddedVitBlock {
    fn new(dev: Device, rng: &mut Rng) -> Self {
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
        }
    }

    fn forward_amp(&self, x: &Tensor, gh: usize, gw: usize, mask_4d: &Tensor, fused_attn: bool) -> Tensor {
        let (b, _, c) = x.dims3().unwrap();
        let (wh, ww) = (WS, WS);
        let pad_h = (wh - gh % wh) % wh;
        let pad_w = (ww - gw % ww) % ww;
        let (ph, pw) = (gh + pad_h, gw + pad_w);
        let (nw_h, nw_w) = (ph / wh, pw / ww);
        let (num_win, win_tok, sp_n, c3) = (nw_h * nw_w, wh * ww, gh * gw, 3 * c);
        let scale = (HD as f64).powf(-0.5) as f32;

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

        let n1 = with_autocast(false, || {
            x.layer_norm(self.norm1.weight.as_ref(), self.norm1.bias.as_ref(), EPS).unwrap()
        });
        let qkv = self.qkv.forward(&n1).unwrap().to_dtype(DType::F16).unwrap();

        let attn = with_autocast(false, || {
            let qkv_reg = qkv.narrow(1, 0, NUM_REG).unwrap();
            let qkv_sp = qkv.narrow(1, NUM_REG, sp_n).unwrap();
            let qkv_reg_w = qkv_reg
                .unsqueeze(1)
                .unwrap()
                .repeat(&[1, num_win, 1, 1])
                .unwrap()
                .reshape([b * num_win, NUM_REG, c3])
                .unwrap();
            let padded =
                qkv_sp.reshape([b, gh, gw, c3]).unwrap().pad(&[(0, pad_h), (0, pad_w), (0, 0)], 0.0).unwrap();
            let qkv_sp_w = padded
                .reshape([b * nw_h, wh, nw_w, ww * c3])
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape([b * num_win, win_tok, c3])
                .unwrap();
            let qkv_w = Tensor::cat(&[&qkv_reg_w, &qkv_sp_w], 1).unwrap();
            let out_w = run_masked_attn(&qkv_w, (b, num_win, NUM_REG + win_tok), scale, mask_4d, fused_attn);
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
                .reshape([b * nw_h, nw_w, wh, ww * c])
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape([b, ph, pw, c])
                .unwrap()
                .narrow(1, 0, gh)
                .unwrap()
                .narrow(2, 0, gw)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape([b, sp_n, c])
                .unwrap();
            Tensor::cat(&[&out_reg, &out_sp], 1).unwrap()
        });

        let (proj_d, proj_b) = linear_nb(&self.proj, &attn);
        let (t1, n2) = try_norm_residual_affine(
            x,
            &proj_d,
            Some(proj_b),
            Some(&self.ls1),
            self.norm2.weight.as_ref(),
            self.norm2.bias.as_ref(),
            EPS,
            true,
            DType::F32,
        )
        .unwrap()
        .unwrap();
        let t1 = t1.unwrap();
        let h = self.fc1.forward(&n2).unwrap().to_dtype(DType::F16).unwrap().gelu().unwrap();
        let (fc2_d, fc2_b) = linear_nb(&self.fc2, &h);
        try_gated_residual_add(&t1, &fc2_d, Some(fc2_b), Some(&self.ls2), DType::F32).unwrap().unwrap()
    }
}

fn bench_pair(
    ctx: &GpuContext,
    label: &str,
    pairs: usize,
    warmup: usize,
    repeats: usize,
    mut run_step: impl FnMut(bool) -> (Tensor, folo_core::Grads),
) {
    // Pre-warm both paths once so one-time pipeline compiles and F16 parameter shadow caches are
    // populated equally before measuring dispatch counts and peak VRAM.
    for is_fused in [false, true] {
        let (y, gs) = run_step(is_fused);
        drop((gs, y));
        ctx.sync().unwrap();
    }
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
        "{label:<44} {u_ms:>8.2} {f_ms:>8.2} {:>7.2}x {:>3}/{pairs:<2} {:>11} {:>17} {err:>8.2e}",
        u_ms / f_ms,
        wins,
        format!("{disp_u}->{disp_f}"),
        format!("{peak_u:.0}->{peak_f:.0}MB"),
    );
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("flash_attn_key_mask", 9) else { return };
    println!(
        "tensor_cores: {} ({}), shader_f16: {}",
        ctx.tensor_cores(),
        ctx.tensor_cores_status(),
        ctx.caps().shader_f16
    );
    if !folo_core::backend::computes_f16(dev) {
        eprintln!("skipping F16 AMP benchmark (shader_f16 unavailable)");
        return;
    }

    let pairs = common::env_usize("FOLO_BENCH_PAIRS", 7).max(1);
    let mut rng = Rng::seed(2026);
    let scale = (HD as f64).powf(-0.5) as f32;
    let shapes = [("608x608 (38x38, 16win)", 38usize, 38usize), ("736x736 (46x46, 25win)", 46usize, 46usize)];

    println!(
        "\n=== 1. Standalone Padded Window Attention (`run_masked_attn`: unfused vs fused QKV + key-mask FlashAttn-2 TC, F16 fwd+bwd) ==="
    );
    println!(
        "{:<44} {:>8} {:>8} {:>8} {:>6} {:>11} {:>17} {:>8}",
        "case (dim=384, h=6, hd=64, ws=10, reg=4)",
        "unfus_ms",
        "fused_ms",
        "speedup",
        "wins",
        "dispatches",
        "peak_vram",
        "max_err"
    );
    for &(res_lbl, gh, gw) in &shapes {
        let (num_win, seq, mask_v) = build_vit_window_mask(gh, gw, WS, NUM_REG);
        let mask_4d = Tensor::from_vec(mask_v, [1, num_win, 1, seq]).unwrap().to_device(dev).unwrap();
        for &b in &[16usize, 24usize] {
            let batch = b * num_win;
            let qkv_base = common::dev_randn(dev, &[batch, seq, 3 * DIM], 0.0, 0.3, DType::F16, &mut rng);
            let go_base = common::dev_randn(dev, &[batch, seq, DIM], 0.0, 0.3, DType::F16, &mut rng);
            let lbl = format!("run_masked_attn B={b:<2} {res_lbl}");
            bench_pair(&ctx, &lbl, pairs, 2, 2, |fused| {
                let qkv = qkv_base.detach().requires_grad_();
                let y = run_masked_attn(&qkv, (b, num_win, seq), scale, &mask_4d, fused);
                let gs = y.backward_with(&go_base).unwrap();
                (y, gs)
            });
        }
    }

    println!(
        "\n=== 2. Full Padded Windowed VitBlock (`DINOv2-S reg4`, F16 AMP fwd+bwd: unfused vs masked FlashAttn-2 TC) ==="
    );
    println!(
        "{:<44} {:>8} {:>8} {:>8} {:>6} {:>11} {:>17} {:>8}",
        "workload (single VitBlock, AMP fwd+bwd)",
        "unfus_ms",
        "fused_ms",
        "speedup",
        "wins",
        "dispatches",
        "peak_vram",
        "max_err"
    );
    let blk = PaddedVitBlock::new(dev, &mut rng);
    for &(res_lbl, gh, gw) in &shapes {
        let (num_win, seq, mask_v) = build_vit_window_mask(gh, gw, WS, NUM_REG);
        let mask_4d = Tensor::from_vec(mask_v, [1, num_win, 1, seq]).unwrap().to_device(dev).unwrap();
        let total_n = NUM_REG + gh * gw;
        for &b in &[16usize, 24usize] {
            let x_base = common::dev_randn(dev, &[b, total_n, DIM], 0.0, 0.4, DType::F32, &mut rng);
            let go_base = common::dev_randn(dev, &[b, total_n, DIM], 0.0, 0.1, DType::F32, &mut rng);
            let lbl = format!("VitBlock B={b:<2} {res_lbl}");
            bench_pair(&ctx, &lbl, pairs, 2, 2, |fused| {
                let x = x_base.detach().requires_grad_();
                let y = with_autocast(true, || blk.forward_amp(&x, gh, gw, &mask_4d, fused));
                let gs = y.backward_with(&go_base).unwrap();
                (y, gs)
            });
        }
    }

    println!(
        "\n=== 3. Key-Mask Overhead vs Unmasked FlashAttention-2 TC (`[B*num_win, 6, 104, 64]`, F16 fwd+bwd) ==="
    );
    println!(
        "{:<44} {:>8} {:>8} {:>8} {:>6} {:>11} {:>17} {:>8}",
        "comparison (unmasked vs key-masked FA2 TC)",
        "unmsk_ms",
        "maskd_ms",
        "ratio",
        "wins",
        "dispatches",
        "peak_vram",
        "max_err"
    );
    for &(res_lbl, gh, gw) in &shapes {
        let (num_win, seq, mask_v) = build_vit_window_mask(gh, gw, WS, NUM_REG);
        let mask_2d = Tensor::from_vec(mask_v, [num_win, seq]).unwrap().to_device(dev).unwrap();
        let batch = 16 * num_win;
        let q_b = common::dev_randn(dev, &[batch, HEADS, seq, HD], 0.0, 0.5, DType::F16, &mut rng);
        let k_b = common::dev_randn(dev, &[batch, HEADS, seq, HD], 0.0, 0.5, DType::F16, &mut rng);
        let v_b = common::dev_randn(dev, &[batch, HEADS, seq, HD], 0.0, 0.5, DType::F16, &mut rng);
        let go_b = common::dev_randn(dev, &[batch, seq, HEADS, HD], 0.0, 0.3, DType::F16, &mut rng);
        let lbl = format!("FA2 TC unmasked vs masked B=16 {res_lbl}");
        bench_pair(&ctx, &lbl, pairs, 2, 3, |masked| {
            let (q, k, v) =
                (q_b.detach().requires_grad_(), k_b.detach().requires_grad_(), v_b.detach().requires_grad_());
            let y = if masked {
                try_flash_attn_key_mask(&q, &k, &v, &mask_2d, scale, false, 0, true).unwrap().unwrap()
            } else {
                Tensor::flash_attn_with(&q, &k, &v, scale, false, 0, true).unwrap()
            };
            let gs = y.backward_with(&go_b).unwrap();
            (y, gs)
        });
    }

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
