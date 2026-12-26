//! Paired A/B timing, dispatch count, and peak/tape VRAM benchmark for fused differentiable GPU
//! `fdr_summary` and `FdrStepFilm` (`fdr_film_silu`) against the unfused tensor references on
//! `folo2-l`/`folo2-x` `B=64, 640p` (`P3=80×80`, `P4=40×40`, `P5=20×20`, `c_box=64`, `reg_max=16`,
//! `fdr_loops=2`, 6 calls/step) in `F16` AMP and `F32`.

mod common;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_gpu::{GpuContext, try_fdr_film_silu, try_fdr_summary};

fn fdr_summary_ref(box_logits: &Tensor, reg_max: usize, bins: &Tensor, out_dt: DType) -> Tensor {
    let (b, _, h, w) = box_logits.dims4().unwrap();
    let l_f32 = if box_logits.dtype() == DType::F32 {
        box_logits.clone()
    } else {
        box_logits.to_dtype(DType::F32).unwrap()
    };
    let l5 = l_f32.reshape([b, 4, reg_max, h, w]).unwrap();
    let p = l5.softmax(2).unwrap();
    let log_p = l5.log_softmax(2).unwrap();
    let dist = p.mul(bins).unwrap().sum(2, false).unwrap();
    let inv_log_r = -1.0f32 / (reg_max as f32).ln();
    let zeros = with_no_grad(|| Tensor::zeros_like(&p).unwrap());
    let safe_log_p = p.gt_scalar(0.0).unwrap().where_cond(&log_p, &zeros).unwrap();
    let ent = p.mul(&safe_log_p).unwrap().sum(2, false).unwrap().mul_scalar(inv_log_r).unwrap();
    let out = Tensor::cat(&[&dist, &ent], 1).unwrap();
    if out_dt == DType::F32 { out } else { out.to_dtype(out_dt).unwrap() }
}

fn fdr_film_ref(h: &Tensor, step_gamma: &Tensor, bias: &Tensor) -> Tensor {
    let dt = h.dtype();
    let c = step_gamma.numel();
    let h_f32 = if dt == DType::F32 { h.clone() } else { h.to_dtype(DType::F32).unwrap() };
    let g_f32 = if step_gamma.dtype() == DType::F32 {
        step_gamma.clone()
    } else {
        step_gamma.to_dtype(DType::F32).unwrap()
    };
    let b_f32 = if bias.dtype() == DType::F32 { bias.clone() } else { bias.to_dtype(DType::F32).unwrap() };
    let scale = g_f32.tanh().unwrap().add_scalar(1.0).unwrap().reshape([1, c, 1, 1]).unwrap();
    let shift = b_f32.reshape([1, c, 1, 1]).unwrap();
    let out = h_f32.mul(&scale).unwrap().add(&shift).unwrap().silu().unwrap();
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
        let mk_act = |shape: &[usize], req_grad: bool, rng: &mut Rng| {
            let t = Tensor::randn(shape, 0.0, 0.5, rng).to_device(dev).unwrap();
            let t = if act_dt == DType::F16 { t.to_dtype(DType::F16).unwrap() } else { t };
            let t = t.detach();
            if req_grad { t.requires_grad_() } else { t }
        };
        let mk_param = |rng: &mut Rng| {
            Tensor::randn([c_box], 0.0, 0.25, rng).to_device(dev).unwrap().detach().requires_grad_()
        };
        let mut levels = Vec::with_capacity(6);
        for stride in [8usize, 16, 32] {
            let s = img / stride;
            for _loop in 0..2 {
                levels.push(LevelInputs {
                    box_logits: mk_act(&[b, 4 * reg_max, s, s], true, rng),
                    grad_summary: mk_act(&[b, 8, s, s], false, rng),
                    h: mk_act(&[b, c_box, s, s], true, rng),
                    grad_h: mk_act(&[b, c_box, s, s], false, rng),
                });
            }
        }
        let bins = with_no_grad(|| {
            let v: Vec<f32> = (0..reg_max).map(|r| r as f32 / (reg_max - 1) as f32).collect();
            Tensor::from_vec(v, [1, 1, reg_max, 1, 1]).unwrap().to_device(dev).unwrap()
        });
        Self {
            levels,
            step_gamma: [mk_param(rng), mk_param(rng)],
            bias: [mk_param(rng), mk_param(rng)],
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

fn measure_step(
    ctx: &GpuContext,
    run_fwd: impl Fn() -> Vec<Tensor>,
    run_bwd: impl Fn(Vec<Tensor>) -> Vec<folo_core::Grads>,
) -> (f64, f64, u64) {
    ctx.sync().unwrap();
    let base = ctx.vram_stats().live_bytes;
    let d0 = ctx.work_stats().dispatches;
    ctx.reset_peak_memory();

    let outs = run_fwd();
    ctx.sync().unwrap();
    let tape_bytes = ctx.vram_stats().live_bytes.saturating_sub(base);

    let gs = run_bwd(outs);
    ctx.sync().unwrap();
    let peak_bytes = ctx.peak_memory().peak_live_bytes.saturating_sub(base);
    let dispatches = ctx.work_stats().dispatches - d0;
    drop(gs);
    ctx.sync().unwrap();
    (tape_bytes as f64 / (1024.0 * 1024.0), peak_bytes as f64 / (1024.0 * 1024.0), dispatches)
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("fdr_train") else { return };
    if ctx.caps().max_storage_buffers < 6 {
        eprintln!("fdr_train: skipping (max_storage_buffers {} < 6)", ctx.caps().max_storage_buffers);
        return;
    }
    let has_f16 = folo_core::backend::computes_f16(dev);
    let mut rng = Rng::seed(3390);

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

    let configs: Vec<(usize, usize, DType)> = if has_f16 {
        vec![(64, 640, DType::F16), (64, 800, DType::F16), (64, 640, DType::F32)]
    } else {
        vec![(64, 640, DType::F32)]
    };

    for &(b, img, dt) in &configs {
        let mode = if dt == DType::F16 { "F16-AMP" } else { "F32" };
        let repeats = 5usize;
        let bench = FdrStepBench::new(dev, b, 64, 16, img, dt, &mut rng);

        bench.run(Op::Combined, false);
        bench.run(Op::Combined, true);
        ctx.release_memory().unwrap();

        for (op, name) in
            [(Op::Summary, "fdr_summary"), (Op::Film, "fdr_film_silu"), (Op::Combined, "combined")]
        {
            let measure = |fused| {
                measure_step(
                    &ctx,
                    || bench.forward(op, fused),
                    |outs| {
                        // The combined VRAM measurement retains all outputs until both backwards finish.
                        // The individual measurements consume each output as its gradient is computed.
                        if op == Op::Combined { bench.backward(op, &outs) } else { bench.backward(op, outs) }
                    },
                )
            };
            let (u_tape, u_peak, u_disp) = measure(false);
            let (f_tape, f_peak, f_disp) = measure(true);
            let (u_ms, f_ms) = common::time_pair::<5, 2>(
                &ctx,
                repeats,
                1e3,
                || bench.run(op, false),
                || bench.run(op, true),
            );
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
