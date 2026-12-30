//! Paired A/B timing, dispatch count, and peak/tape VRAM benchmark for fused differentiable GPU
//! `fdr_summary` and `FdrStepFilm` (`fdr_film_silu`) against the unfused tensor references on
//! `folo2-l`/`folo2-x` `B=64, 640p` (`P3=80×80`, `P4=40×40`, `P5=20×20`, `c_box=64`, `reg_max=16`,
//! `fdr_loops=2`, 6 calls/step) in `F16` AMP and `F32`, plus the edge-sampling kernels alone and the fused
//! refinement-step kernels against the separate ops they replace. `FOLO_BENCH_ONLY=edge|refine` runs one part.

mod common;

use folo_core::backend::Conv2dParams;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::{
    GpuContext, fdr_dwfilm, fdr_dwfilm_backward, fdr_dwfilm_table, fdr_edge_feat_backward, fdr_edge_summary,
    fdr_edge_summary_backward, fdr_refine_supported, try_fdr_edge_sample, try_fdr_film_silu, try_fdr_summary,
};

fn fdr_summary_ref(box_logits: &Tensor, reg_max: usize, bins: &Tensor, out_dt: DType) -> Tensor {
    let (b, _, h, w) = box_logits.dims4().unwrap();
    let l5 = common::to_f32(box_logits).reshape([b, 4, reg_max, h, w]).unwrap();
    let (p, log_p) = (l5.softmax(2).unwrap(), l5.log_softmax(2).unwrap());
    let dist = p.mul(bins).unwrap().sum(2, false).unwrap();
    let zeros = with_no_grad(|| Tensor::zeros_like(&p).unwrap());
    let safe_lp = p.gt_scalar(0.0).unwrap().where_cond(&log_p, &zeros).unwrap();
    let ent =
        p.mul(&safe_lp).unwrap().sum(2, false).unwrap().mul_scalar(-1.0 / (reg_max as f32).ln()).unwrap();
    let out = Tensor::cat(&[&dist, &ent], 1).unwrap();
    if out_dt == DType::F32 { out } else { out.to_dtype(out_dt).unwrap() }
}

fn fdr_film_ref(h: &Tensor, step_gamma: &Tensor, bias: &Tensor) -> Tensor {
    let (dt, c) = (h.dtype(), step_gamma.numel());
    let scale =
        common::to_f32(step_gamma).tanh().unwrap().add_scalar(1.0).unwrap().reshape([1, c, 1, 1]).unwrap();
    let out = common::to_f32(h)
        .mul(&scale)
        .unwrap()
        .add(&common::to_f32(bias).reshape([1, c, 1, 1]).unwrap())
        .unwrap()
        .silu()
        .unwrap();
    if dt == DType::F32 { out } else { out.to_dtype(dt).unwrap() }
}

struct LevelInputs {
    box_logits: Tensor,
    grad_summary: Tensor,
    h: Tensor,
    grad_h: Tensor,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Summary,
    Film,
    Combined,
}

struct FdrStepBench {
    levels: Vec<LevelInputs>, // 6 calls = 3 pyramid levels x 2 loops
    step_gamma: [Tensor; 2],
    bias: [Tensor; 2],
    bins: Tensor,
    act_dt: DType,
    reg_max: usize,
}

impl FdrStepBench {
    fn new(
        dev: Device,
        b: usize,
        c_box: usize,
        reg_max: usize,
        img: usize,
        act_dt: DType,
        rng: &mut Rng,
    ) -> Self {
        let mk_p = |r: &mut Rng| common::dev_leaf(dev, &[c_box], 0.0, 0.25, DType::F32, r);
        let levels = [8usize, 16, 32]
            .into_iter()
            .flat_map(|st| [img / st; 2])
            .map(|s| LevelInputs {
                box_logits: common::dev_leaf(dev, &[b, 4 * reg_max, s, s], 0.0, 0.5, act_dt, rng),
                grad_summary: common::dev_randn(dev, &[b, 8, s, s], 0.0, 0.5, act_dt, rng).detach(),
                h: common::dev_leaf(dev, &[b, c_box, s, s], 0.0, 0.5, act_dt, rng),
                grad_h: common::dev_randn(dev, &[b, c_box, s, s], 0.0, 0.5, act_dt, rng).detach(),
            })
            .collect();
        let bins = with_no_grad(|| {
            let v: Vec<f32> = (0..reg_max).map(|r| r as f32 / (reg_max - 1) as f32).collect();
            Tensor::from_vec(v, [1, 1, reg_max, 1, 1]).unwrap().to_device(dev).unwrap()
        });
        Self {
            levels,
            step_gamma: [mk_p(rng), mk_p(rng)],
            bias: [mk_p(rng), mk_p(rng)],
            bins,
            act_dt,
            reg_max,
        }
    }

    fn forward(&self, op: Op, fused: bool) -> Vec<Tensor> {
        let outputs = if op == Op::Combined { 2 } else { 1 };
        let mut outs = Vec::with_capacity(self.levels.len() * outputs);
        for (i, l) in self.levels.iter().enumerate() {
            if op != Op::Film {
                outs.push(if fused {
                    try_fdr_summary(&l.box_logits, self.reg_max, self.act_dt).unwrap().unwrap()
                } else {
                    fdr_summary_ref(&l.box_logits, self.reg_max, &self.bins, self.act_dt)
                });
            }
            if op != Op::Summary {
                let k = i % 2;
                outs.push(if fused {
                    try_fdr_film_silu(&l.h, &self.step_gamma[k], &self.bias[k]).unwrap().unwrap()
                } else {
                    fdr_film_ref(&l.h, &self.step_gamma[k], &self.bias[k])
                });
            }
        }
        outs
    }

    fn backward<T: std::borrow::Borrow<Tensor>>(
        &self,
        op: Op,
        outs: impl IntoIterator<Item = T>,
    ) -> Vec<folo_core::Grads> {
        let mut outs = outs.into_iter();
        let mut grads = Vec::with_capacity(outs.size_hint().0);
        for level in &self.levels {
            if op != Op::Film {
                grads.push(outs.next().unwrap().borrow().backward_with(&level.grad_summary).unwrap());
            }
            if op != Op::Summary {
                grads.push(outs.next().unwrap().borrow().backward_with(&level.grad_h).unwrap());
            }
        }
        grads
    }

    fn run(&self, op: Op, fused: bool) {
        let outs = self.forward(op, fused);
        let grads = self.backward(op, &outs);
        drop((outs, grads));
    }
}

fn main() {
    let Some((dev, ctx)) = common::init_with_buffers("fdr_train", 6) else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);
    let mut rng = Rng::seed(3390);
    let only = std::env::var("FOLO_BENCH_ONLY").ok();

    let on = |part: &str| only.as_deref().is_none_or(|o| o == part);

    if on("ops") {
        println!(
            "\n=== LoopedFdrHead Training Step (folo2-l/x B=64 640p, P3/P4/P5 x 2 loops = 6 calls/step, c_box=64, reg_max=16) ==="
        );
        println!(
            "{:<22} {:<7} {:>8} {:>8} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>10}",
            "op",
            "mode",
            "unf_ms",
            "fus_ms",
            "speedup",
            "u_disp",
            "f_disp",
            "u_tapeMB",
            "f_tapeMB",
            "u_peakMB",
            "f_peakMB"
        );

        let configs: &[(usize, usize, DType)] = if has_f16 {
            &[(64, 640, DType::F16), (64, 800, DType::F16), (64, 640, DType::F32)]
        } else {
            &[(64, 640, DType::F32)]
        };

        for &(b, img, dt) in configs {
            let mode = if dt == DType::F16 { "F16-AMP" } else { "F32" };
            let bench = FdrStepBench::new(dev, b, 64, 16, img, dt, &mut rng);
            bench.run(Op::Combined, false);
            bench.run(Op::Combined, true);
            ctx.release_memory().unwrap();

            for (op, name) in
                [(Op::Summary, "fdr_summary"), (Op::Film, "fdr_film_silu"), (Op::Combined, "combined")]
            {
                let measure = |fused| {
                    common::measure_step(
                        &ctx,
                        || bench.forward(op, fused),
                        |outs| {
                            if op == Op::Combined {
                                bench.backward(op, &outs)
                            } else {
                                bench.backward(op, outs)
                            }
                        },
                    )
                };
                let ((u_tape, u_peak, u_disp), (f_tape, f_peak, f_disp)) = (measure(false), measure(true));
                let (u_ms, f_ms) =
                    common::time_pair::<5, 2>(&ctx, 5, 1e3, || bench.run(op, false), || bench.run(op, true));
                println!(
                    "{:<22} {:<7} {:>8.2} {:>8.2} {:>7.2}x {:>8} {:>8} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
                    format!("{name} B{b}/{img}"),
                    mode,
                    u_ms,
                    f_ms,
                    u_ms / f_ms,
                    u_disp,
                    f_disp,
                    u_tape,
                    f_tape,
                    u_peak,
                    f_peak
                );
            }
            drop(bench);
            ctx.release_memory().unwrap();
        }
    }

    if on("edge") {
        bench_fdr_edge_sample(dev, &ctx, has_f16, &mut rng);
    }
    if on("refine") {
        bench_fdr_refine(dev, &ctx, has_f16, &mut rng);
    }
}

/// Forward and backward of the fused refinement-step kernels, paired with the separate ops.
fn bench_fdr_refine(dev: Device, ctx: &GpuContext, has_f16: bool, rng: &mut Rng) {
    println!(
        "\n=== Fused refinement-step kernels (forward + backward, one level, c_box=64, C_e=16, reg_max=16) ==="
    );
    println!(
        "{:<28} {:<5} {:>9} {:>9} {:>8} {:>7} {:>7}",
        "part", "dtype", "sep_us", "fused_us", "speedup", "s_disp", "f_disp"
    );
    let dts: &[DType] = if has_f16 { &[DType::F16, DType::F32] } else { &[DType::F32] };
    let dw = Conv2dParams { stride: [1, 1], padding: [1, 1], dilation: [1, 1], groups: 64 };
    for (&dt, (b, s)) in dts.iter().flat_map(|dt| [(24usize, 80usize), (24, 40)].map(|c| (dt, c))) {
        if !fdr_refine_supported(dev, dt, [b, 64, s, s], 16, 16) {
            println!("(fused refinement step unsupported on this adapter)");
            return;
        }
        let map = |c: usize, rng: &mut Rng| common::dev_leaf(dev, &[b, c, s, s], 0.0, 0.5, dt, rng);
        let (bx, ef, pre, cls) = (map(64, rng), map(16, rng), map(64, rng), map(64, rng));
        let (g_edges, g_h, res) = (map(72, rng).detach(), map(64, rng).detach(), map(64, rng).detach());
        let edges_separate = || {
            let summary = try_fdr_summary(&bx, 16, DType::F32).unwrap().unwrap();
            let edges = try_fdr_edge_sample(&ef, &summary, 15.0).unwrap().unwrap();
            let out = Tensor::cat(&[&summary.to_dtype(dt).unwrap(), &edges], 1).unwrap();
            let g = out.backward_with(&g_edges).unwrap();
            let d_box = with_no_grad(|| g.get(&bx).unwrap().add(&res).unwrap());
            drop((out, g, d_box));
        };
        let edges_fused = || {
            let (out, dist) = fdr_edge_summary(&bx, &ef, true).unwrap();
            let d_box = fdr_edge_summary_backward(&bx, &ef, &g_edges, &res).unwrap();
            let d_feat = fdr_edge_feat_backward(&dist.unwrap(), &g_edges, 16).unwrap();
            drop((out, d_box, d_feat));
        };
        let mut param = |shape: &[usize]| common::dev_leaf(dev, shape, 0.0, 0.3, DType::F32, rng);
        let (w, bias, gamma, shift) = (param(&[64, 1, 3, 3]), param(&[64]), param(&[64]), param(&[64]));
        let table = fdr_dwfilm_table(&w, &bias, &gamma, &shift).unwrap();
        let hidden_separate = || {
            let h = folo_core::with_autocast(dt == DType::F16, || {
                let z = pre.add(&cls).unwrap().silu().unwrap().conv2d_with(&w, Some(&bias), &dw).unwrap();
                try_fdr_film_silu(&z, &gamma, &shift).unwrap().unwrap()
            });
            let g = h.backward_with(&g_h).unwrap();
            drop((h, g));
        };
        let hidden_fused = || {
            let h = fdr_dwfilm(&pre, Some(&cls), &table).unwrap();
            let g = fdr_dwfilm_backward(&pre, Some(&cls), &g_h, &table).unwrap();
            drop((h, g));
        };
        type Step<'a> = &'a dyn Fn();
        let parts: [(&str, Step, Step); 2] = [
            ("summary + edge samples", &edges_separate, &edges_fused),
            ("add + SiLU + dw3x3 + FiLM", &hidden_separate, &hidden_fused),
        ];
        for (name, separate, fused) in parts {
            let ((), s_disp) = common::trace_count(ctx, separate);
            let ((), f_disp) = common::trace_count(ctx, fused);
            let (s_us, f_us) = common::time_pair::<5, 2>(ctx, 10, 1e6, separate, fused);
            println!(
                "{:<28} {:<5} {s_us:>9.1} {f_us:>9.1} {:>7.2}x {s_disp:>7} {f_disp:>7}",
                format!("{name} {s}x{s}"),
                common::dt_label(dt),
                s_us / f_us
            );
        }
        ctx.release_memory().unwrap();
    }
}

fn bench_fdr_edge_sample(dev: Device, ctx: &GpuContext, has_f16: bool, rng: &mut Rng) {
    println!("\n=== fdr_edge_sample GPU Micro-Benchmark (640p P3 & P3+P4+P5, offset_scale=15.0) ===");
    println!(
        "{:<24} {:<5} {:>10} {:>10} {:>10} {:>9}",
        "case", "dtype", "fwd_us", "bwd_us", "total_us", "disp_fb"
    );
    let dts: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
    let cases: &[(&str, usize, usize, &[usize])] = &[
        ("folo2-n P3 B=1", 1, 8, &[80]),
        ("folo2-n P3 B=16", 16, 8, &[80]),
        ("folo2-n P3-P5 B=1", 1, 8, &[80, 40, 20]),
        ("folo2-n P3-P5 B=16", 16, 8, &[80, 40, 20]),
        ("folo2-l P3 B=1", 1, 16, &[80]),
        ("folo2-l P3 B=16", 16, 16, &[80]),
        ("folo2-l P3-P5 B=1", 1, 16, &[80, 40, 20]),
        ("folo2-l P3-P5 B=16", 16, 16, &[80, 40, 20]),
    ];
    for &dt in dts {
        for &(label, b, c_e, sizes) in cases {
            let lvls: Vec<_> = sizes
                .iter()
                .map(|&s| {
                    let feat = common::dev_leaf(dev, &[b, c_e, s, s], 0.0, 0.5, dt, rng);
                    let off = Tensor::rand_uniform([b, 4, s, s], 0.0, 1.0, rng)
                        .to_device(dev)
                        .unwrap()
                        .detach()
                        .requires_grad_();
                    let go = common::dev_randn(dev, &[b, 4 * c_e, s, s], 0.0, 0.5, dt, rng).detach();
                    (feat, off, go)
                })
                .collect();
            let fwd_infer = || {
                with_no_grad(|| {
                    for (feat, off, _) in &lvls {
                        let _ = try_fdr_edge_sample(feat, off, 15.0).unwrap().unwrap();
                    }
                });
            };
            let fwd_bwd = || {
                for (feat, off, go) in &lvls {
                    let y = try_fdr_edge_sample(feat, off, 15.0).unwrap().unwrap();
                    let _ = y.backward_with(go).unwrap();
                }
            };
            let (_, disp_fb) = common::trace_count(ctx, fwd_bwd);
            let fwd_us = common::time_ctx(ctx, common::FAST, fwd_infer) * 1e6;
            let total_us = common::time_ctx(ctx, common::FAST, fwd_bwd) * 1e6;
            let bwd_us = (total_us - fwd_us).max(0.0);
            println!(
                "{:<24} {:<5} {:>10.1} {:>10.1} {:>10.1} {:>9}",
                label,
                common::dt_label(dt),
                fwd_us,
                bwd_us,
                total_us,
                disp_fb
            );
        }
        ctx.release_memory().unwrap();
    }
}
