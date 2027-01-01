//! The residual additions of FOLO-n's Bottlenecks as GPU steps of their own, or inside the convolution before them
//! (`cargo bench -p folo-gpu --bench residual_add`).
//!
//! Each row replays one recorded chain of dependent Bottlenecks at batch 1, as a prediction does. `separate` is the
//! code of today (conv, conv, add), `fused` adds in the second convolution through `conv2d_input_add`. That function
//! adds before the activation and the model adds after it: the same work in another order, so the times count and the
//! values don't. `control` is `separate` once more, and its difference shows the noise. Each of the three has a
//! device context of its own, so the control also has compiled pipelines and buffers of its own.
//!
//! An argument keeps only the rows whose name contains it. `FOLO_BENCH_ORDER` (0 to 5) picks which form is set up
//! first and where the balanced order of the timed runs starts.

mod common;

use std::time::Instant;

use folo_core::BinaryOp;
use folo_core::rng::Rng;
use folo_gpu::kernels::conv::{self, Conv2dDesc, ConvInput};
use folo_gpu::kernels::ew::{self, EwInput, EwOp};
use folo_gpu::kernels::pooling::Window2d;
use folo_gpu::kernels::strided::Strided;
use folo_gpu::{DType, Frozen, GpuContext, UnaryOp};

/// `(name, channels, hidden channels, side of the map, how many of them one picture needs)`.
const SHAPES: [(&str, usize, usize, usize, usize); 5] = [
    ("stage2", 16, 8, 160, 1),
    ("stage3, out3", 32, 16, 80, 2),
    ("stage4", 32, 32, 40, 2),
    ("td4, out4", 64, 32, 40, 2),
    ("stage5, out5", 64, 64, 20, 4),
];
/// Bottlenecks in one recorded chain.
const CHAIN: usize = 16;
/// All orders of the three forms, arranged so that over six rounds each form follows each other form equally often.
const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [2, 1, 0], [1, 0, 2], [1, 2, 0], [2, 0, 1]];

fn record(ctx: &GpuContext, (c, hidden, side): (usize, usize, usize), dtype: DType, fused: bool) -> Frozen {
    let desc = |c_in, c_out| Conv2dDesc {
        n: 1,
        c_in,
        h: side,
        w: side,
        c_out,
        groups: 1,
        win: Window2d::square(3, 1, 1),
        act: UnaryOp::Silu,
        dtype,
    };
    let (d1, d2, shape) = (desc(c, hidden), desc(hidden, c), [1, c, side, side]);
    let dense = Strided::dense(&shape);
    let rng = &mut Rng::seed(7);
    let w1 = common::upload_rand(ctx, hidden * c * 9, dtype, rng);
    let w2 = common::upload_rand(ctx, hidden * c * 9, dtype, rng);
    let (b1, b2) = (common::upload_rand(ctx, hidden, dtype, rng), common::upload_rand(ctx, c, dtype, rng));
    let input = common::upload_rand(ctx, c * side * side, dtype, rng);
    let bytes = dtype.bytes(c * side * side);
    let maps = [0; 2].map(|_| ctx.alloc(bytes).unwrap());
    let (mid, out) = (ctx.alloc(dtype.bytes(hidden * side * side)).unwrap(), ctx.alloc(bytes).unwrap());

    ctx.trace_begin();
    for i in 0..CHAIN {
        let x = if i == 0 { input.raw() } else { maps[i % 2].raw() };
        let y = maps[(i + 1) % 2].raw();
        conv::conv2d(ctx, &d1, x, w1.raw(), Some(b1.raw()), mid.raw()).unwrap();
        if fused {
            let at = ConvInput { offset: 0, n_stride: hidden * side * side };
            conv::conv2d_input_add(ctx, &d2, (mid.raw(), at), w2.raw(), Some(b2.raw()), x, y).unwrap();
        } else {
            conv::conv2d(ctx, &d2, mid.raw(), w2.raw(), Some(b2.raw()), out.raw()).unwrap();
            let inputs = [out.raw(), x].map(|buf| EwInput { buf, view: &dense });
            ew::elementwise(ctx, EwOp::Binary(BinaryOp::Add), &shape, &inputs, y, dtype).unwrap();
        }
    }
    ctx.freeze(&ctx.trace_end()).unwrap()
}

/// Mean and 95% interval of `v` from 4000 resamples.
fn interval(v: &[f64]) -> [f64; 3] {
    let mean = |it: &mut dyn Iterator<Item = f64>| it.sum::<f64>() / v.len() as f64;
    let rng = &mut Rng::seed(11);
    let mut means: Vec<f64> = (0..4000)
        .map(|_| {
            mean(&mut (0..v.len()).map(|_| v[((rng.next_f32() * v.len() as f32) as usize).min(v.len() - 1)]))
        })
        .collect();
    means.sort_by(f64::total_cmp);
    [mean(&mut v.iter().copied()), means[100], means[3899]]
}

fn main() {
    let first = common::env_usize("FOLO_BENCH_ORDER", 0) % ORDERS.len();
    let mut contexts = [const { None }; 3];
    for which in ORDERS[first] {
        let Some(ctx) = common::init_ctx("residual_add") else { return };
        contexts[which] = Some(ctx);
    }
    let contexts = contexts.map(|ctx| ctx.expect("every order names all three forms"));
    let ctx = &contexts[0];
    if ctx.caps().max_storage_buffers < 5 {
        eprintln!("skipping residual_add bench: fewer than 5 storage buffers per shader stage");
        return;
    }
    let _guard = folo_core::no_grad();
    let only = std::env::args().skip(1).find(|a| !a.starts_with('-')).unwrap_or_default();
    let (rounds, repeats) = (
        common::env_usize("FOLO_BENCH_PAIRS", 24).max(2),
        common::env_usize("FOLO_BENCH_REPEATS", 24).max(1),
    );
    for (label, dtype, tensor_cores) in
        [("f16 tensor cores", DType::F16, true), ("f16", DType::F16, false), ("f32", DType::F32, false)]
    {
        if dtype == DType::F16 && !ctx.caps().shader_f16 || tensor_cores && !ctx.caps().coop_f16 {
            println!("\n{label}: not available on this adapter");
            continue;
        }
        contexts.iter().for_each(|ctx| {
            ctx.set_tensor_cores(tensor_cores);
        });
        println!("\n{label}, batch 1, {CHAIN} Bottlenecks in a chain, {rounds} rounds, us per Bottleneck");
        println!(
            "{:<14} {:>3} {:>9} {:>9} {:>9} {:>26} {:>26}",
            "layers", "x", "separate", "fused", "steps", "saved (95%)", "control (95%)"
        );
        let mut total = 0.0;
        for (name, c, hidden, side, times) in SHAPES.into_iter().filter(|s| s.0.contains(&only)) {
            let shape = (c, hidden, side);
            let mut plans = [const { None }; 3];
            for which in ORDERS[first] {
                plans[which] = Some(record(&contexts[which], shape, dtype, which == 1));
            }
            let plans = plans.map(|plan| plan.expect("every order names all three forms"));
            let mut samples = [const { Vec::new() }; 3];
            for round in 0..rounds {
                for which in ORDERS[(first + round) % ORDERS.len()] {
                    let ctx = &contexts[which];
                    let run = |n| (0..n).for_each(|_| ctx.replay_frozen(&plans[which]));
                    run(4);
                    ctx.sync().unwrap();
                    let start = Instant::now();
                    run(repeats);
                    ctx.sync().unwrap();
                    samples[which].push(start.elapsed().as_secs_f64() * 1e6 / (repeats * CHAIN) as f64);
                }
            }
            let against = |k: usize| {
                interval(&samples[0].iter().zip(&samples[k]).map(|(a, b)| a - b).collect::<Vec<_>>())
            };
            let ([saved, lo, hi], [same, same_lo, same_hi]) = (against(1), against(2));
            if lo > 0.0 {
                total += saved * times as f64;
            }
            println!(
                "{name:<14} {times:>3} {:>9.2} {:>9.2} {:>4}->{:<3} {saved:>9.2} ({lo:>6.2} .. {hi:>6.2}) {same:>9.2} ({same_lo:>6.2} .. {same_hi:>6.2})",
                common::median(samples[0].clone()),
                common::median(samples[1].clone()),
                plans[0].len(),
                plans[1].len(),
            );
            println!(
                "row;{label};{name};{times};{saved:.4};{same:.4};{}",
                common::median(samples[0].clone())
            );
        }
        println!("saved per picture, only rows whose whole interval is above zero: {total:.1} us");
    }
}
