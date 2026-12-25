//! Paired A/B timing, dispatch count, and peak/tape VRAM benchmark for fused differentiable GPU
//! `fdr_summary` and `FdrStepFilm` (`fdr_film_silu`) against the unfused tensor references on
//! `folo2-l`/`folo2-x` `B=64, 640p` (`P3=80×80`, `P4=40×40`, `P5=20×20`, `c_box=64`, `reg_max=16`,
//! `fdr_loops=2`, 6 calls/step) in `F16` AMP and `F32`.

mod common;

use std::time::Instant;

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

    fn run_summary_step(&self, fused: bool) -> (Vec<Tensor>, Vec<folo_core::Grads>) {
        let mut outs = Vec::with_capacity(self.levels.len());
        for l in &self.levels {
            let s = if fused {
                try_fdr_summary(&l.box_logits, self.reg_max, self.act_dt).unwrap().unwrap()
            } else {
                fdr_summary_ref(&l.box_logits, self.reg_max, &self.bins, self.act_dt)
            };
            outs.push(s);
        }
        let mut gs = Vec::with_capacity(self.levels.len());
        for (l, s) in self.levels.iter().zip(outs.iter()) {
            gs.push(s.backward_with(&l.grad_summary).unwrap());
        }
        (outs, gs)
    }

    fn run_film_step(&self, fused: bool) -> (Vec<Tensor>, Vec<folo_core::Grads>) {
        let mut outs = Vec::with_capacity(self.levels.len());
        for (i, l) in self.levels.iter().enumerate() {
            let k = i % 2;
            let y = if fused {
                try_fdr_film_silu(&l.h, &self.step_gamma[k], &self.bias[k]).unwrap().unwrap()
            } else {
                fdr_film_ref(&l.h, &self.step_gamma[k], &self.bias[k])
            };
            outs.push(y);
        }
        let mut gs = Vec::with_capacity(self.levels.len());
        for (l, y) in self.levels.iter().zip(outs.iter()) {
            gs.push(y.backward_with(&l.grad_h).unwrap());
        }
        (outs, gs)
    }

    fn run_combined_step(&self, fused: bool) -> (Vec<Tensor>, Vec<folo_core::Grads>) {
        let mut outs = Vec::with_capacity(self.levels.len() * 2);
        for (i, l) in self.levels.iter().enumerate() {
            let k = i % 2;
            let s = if fused {
                try_fdr_summary(&l.box_logits, self.reg_max, self.act_dt).unwrap().unwrap()
            } else {
                fdr_summary_ref(&l.box_logits, self.reg_max, &self.bins, self.act_dt)
            };
            let y = if fused {
                try_fdr_film_silu(&l.h, &self.step_gamma[k], &self.bias[k]).unwrap().unwrap()
            } else {
                fdr_film_ref(&l.h, &self.step_gamma[k], &self.bias[k])
            };
            outs.push(s);
            outs.push(y);
        }
        let mut gs = Vec::with_capacity(self.levels.len() * 2);
        for (i, l) in self.levels.iter().enumerate() {
            gs.push(outs[2 * i].backward_with(&l.grad_summary).unwrap());
            gs.push(outs[2 * i + 1].backward_with(&l.grad_h).unwrap());
        }
        (outs, gs)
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

fn time_ab_ms(
    ctx: &GpuContext,
    repeats: usize,
    mut unfused: impl FnMut(),
    mut fused: impl FnMut(),
) -> (f64, f64) {
    const PAIRS: usize = 5;
    let mut su = Vec::with_capacity(PAIRS);
    let mut sf = Vec::with_capacity(PAIRS);
    for i in 0..PAIRS {
        for j in 0..2 {
            let is_fused = (i + j) % 2 == 1;
            for _ in 0..2 {
                if is_fused { fused() } else { unfused() }
            }
            ctx.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..repeats {
                if is_fused { fused() } else { unfused() }
            }
            ctx.sync().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / repeats as f64;
            if is_fused { sf.push(ms) } else { su.push(ms) }
        }
    }
    (common::median(su), common::median(sf))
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

        // Warmup
        drop(bench.run_combined_step(false));
        drop(bench.run_combined_step(true));
        ctx.release_memory().unwrap();

        // 1. fdr_summary (6 calls/step)
        let (u_tape, u_peak, u_disp) = measure_step(
            &ctx,
            || {
                bench
                    .levels
                    .iter()
                    .map(|l| fdr_summary_ref(&l.box_logits, bench.reg_max, &bench.bins, bench.act_dt))
                    .collect()
            },
            |outs| {
                bench
                    .levels
                    .iter()
                    .zip(outs)
                    .map(|(l, s)| s.backward_with(&l.grad_summary).unwrap())
                    .collect()
            },
        );
        let (f_tape, f_peak, f_disp) = measure_step(
            &ctx,
            || {
                bench
                    .levels
                    .iter()
                    .map(|l| try_fdr_summary(&l.box_logits, bench.reg_max, bench.act_dt).unwrap().unwrap())
                    .collect()
            },
            |outs| {
                bench
                    .levels
                    .iter()
                    .zip(outs)
                    .map(|(l, s)| s.backward_with(&l.grad_summary).unwrap())
                    .collect()
            },
        );
        let (u_ms, f_ms) = time_ab_ms(
            &ctx,
            repeats,
            || {
                drop(bench.run_summary_step(false));
            },
            || {
                drop(bench.run_summary_step(true));
            },
        );
        println!(
            "{:<22} {:<7} {:>8.2} {:>8.2} {:>7.2}x {:>8} {:>8} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            format!("fdr_summary B{b}/{img}"),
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

        // 2. FdrStepFilm (6 calls/step)
        let (u_tape, u_peak, u_disp) = measure_step(
            &ctx,
            || {
                bench
                    .levels
                    .iter()
                    .enumerate()
                    .map(|(i, l)| fdr_film_ref(&l.h, &bench.step_gamma[i % 2], &bench.bias[i % 2]))
                    .collect()
            },
            |outs| bench.levels.iter().zip(outs).map(|(l, y)| y.backward_with(&l.grad_h).unwrap()).collect(),
        );
        let (f_tape, f_peak, f_disp) = measure_step(
            &ctx,
            || {
                bench
                    .levels
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        try_fdr_film_silu(&l.h, &bench.step_gamma[i % 2], &bench.bias[i % 2])
                            .unwrap()
                            .unwrap()
                    })
                    .collect()
            },
            |outs| bench.levels.iter().zip(outs).map(|(l, y)| y.backward_with(&l.grad_h).unwrap()).collect(),
        );
        let (u_ms, f_ms) = time_ab_ms(
            &ctx,
            repeats,
            || {
                drop(bench.run_film_step(false));
            },
            || {
                drop(bench.run_film_step(true));
            },
        );
        println!(
            "{:<22} {:<7} {:>8.2} {:>8.2} {:>7.2}x {:>8} {:>8} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            format!("fdr_film_silu B{b}/{img}"),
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

        // 3. Combined (6x fdr_summary + 6x FdrStepFilm)
        let (u_tape, u_peak, u_disp) = measure_step(
            &ctx,
            || {
                let mut v = Vec::with_capacity(12);
                for (i, l) in bench.levels.iter().enumerate() {
                    v.push(fdr_summary_ref(&l.box_logits, bench.reg_max, &bench.bins, bench.act_dt));
                    v.push(fdr_film_ref(&l.h, &bench.step_gamma[i % 2], &bench.bias[i % 2]));
                }
                v
            },
            |outs| {
                let mut gs = Vec::with_capacity(12);
                for (i, l) in bench.levels.iter().enumerate() {
                    gs.push(outs[2 * i].backward_with(&l.grad_summary).unwrap());
                    gs.push(outs[2 * i + 1].backward_with(&l.grad_h).unwrap());
                }
                gs
            },
        );
        let (f_tape, f_peak, f_disp) = measure_step(
            &ctx,
            || {
                let mut v = Vec::with_capacity(12);
                for (i, l) in bench.levels.iter().enumerate() {
                    v.push(try_fdr_summary(&l.box_logits, bench.reg_max, bench.act_dt).unwrap().unwrap());
                    v.push(
                        try_fdr_film_silu(&l.h, &bench.step_gamma[i % 2], &bench.bias[i % 2])
                            .unwrap()
                            .unwrap(),
                    );
                }
                v
            },
            |outs| {
                let mut gs = Vec::with_capacity(12);
                for (i, l) in bench.levels.iter().enumerate() {
                    gs.push(outs[2 * i].backward_with(&l.grad_summary).unwrap());
                    gs.push(outs[2 * i + 1].backward_with(&l.grad_h).unwrap());
                }
                gs
            },
        );
        let (u_ms, f_ms) = time_ab_ms(
            &ctx,
            repeats,
            || {
                drop(bench.run_combined_step(false));
            },
            || {
                drop(bench.run_combined_step(true));
            },
        );
        println!(
            "{:<22} {:<7} {:>8.2} {:>8.2} {:>7.2}x {:>8} {:>8} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            format!("combined B{b}/{img}"),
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

        drop(bench);
        ctx.release_memory().unwrap();
    }
}
