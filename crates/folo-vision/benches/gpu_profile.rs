//! Where the GPU time of a fused inference forward goes, step by step. Run with
//! `cargo bench -p folo-vision --bench gpu_profile` (`FOLO_BENCH_SCALES=n,s`, `FOLO_BENCH_PRECISION=f32,f16,f16tc`,
//! `FOLO_BENCH_BATCH=1,16`, `FOLO_BENCH_ROUNDS` of at least 2). `FOLO_BENCH_WEIGHTS` names a model file to time in
//! place of random weights (`{scale}` is filled in).
//!
//! Each step is timed alone: many repeats in a row, each waiting for the one before. With `FOLO_GPU_PROFILE=1` the
//! times are GPU timestamps around every step of a whole forward instead. Both include the wait for the step before.
//! `FOLO_BENCH_OPS=1` prints `step;INDEX;NAME;WORKGROUPS;SPEC;US;US` for each step: the medians of the even and of the
//! odd rounds, which show the noise.

mod common;

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use common::{
    env, env_flag, env_opt, env_parsed_list, for_gpu_configs, gpu_banner, gpu_fused_model, gpu_init,
    gpu_rand_input, gpu_throughput, gpu_timed_call, gpu_warmup, median, ms, pct_ref, prec_label,
};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{Device, no_grad};
use folo_gpu::{Frozen, GpuContext, TracedOp};
use folo_nn::io::ModelFile;
use folo_vision::model::FoloModel;
use folo_vision::predict::Precision;

/// Repeats of a step in one frozen row.
const ROW: usize = 32;

/// Times in ms, by round.
type Rounds = Vec<f64>;

/// The time of `lead` whole forwards and the work queued behind them.
fn timed(dev: Device, ctx: &GpuContext, forward: &Frozen, lead: usize, behind: impl FnOnce()) -> f64 {
    let t = Instant::now();
    (0..lead).for_each(|_| ctx.replay_frozen(forward));
    behind();
    synchronize(dev).expect("sync");
    ms(t.elapsed())
}

/// The times of each step alone, and of the whole forward. A row of repeats is queued behind `lead` whole forwards, so
/// that the GPU never waits for the CPU to encode it, and the time of those forwards is subtracted. Odd rounds wait
/// behind twice as many: where they come out shorter, the CPU was too slow and the even rounds are wrong.
fn alone(
    dev: Device,
    ctx: &GpuContext,
    ops: &[TracedOp],
    (rounds, lead, rows): (usize, usize, usize),
) -> (Vec<Rounds>, Rounds) {
    let freeze = |ops: &[TracedOp]| ctx.freeze(ops).expect("freeze");
    let forward = freeze(ops);
    let steps: Vec<Frozen> = ops.iter().map(|op| freeze(&vec![op.clone(); ROW])).collect();
    let (mut times, mut whole) = (vec![Rounds::new(); ops.len()], Rounds::new());
    for round in 0..rounds {
        let lead = lead << (round % 2);
        let mut forwards = Rounds::new();
        for (step, times) in steps.iter().zip(&mut times) {
            let before = timed(dev, ctx, &forward, lead, || ());
            let with = timed(dev, ctx, &forward, lead, || (0..rows).for_each(|_| ctx.replay_frozen(step)));
            times.push((with - before) / (ROW * rows) as f64);
            forwards.push(before / lead as f64);
        }
        whole.push(median(&mut forwards));
    }
    (times, whole)
}

/// The times between the GPU timestamps around each step, in the order of the forward, and of the whole forward
/// without timestamps, which cost time themselves. Odd rounds of the latter run twice as many forwards.
fn stamped(dev: Device, ctx: &GpuContext, ops: &[TracedOp], rounds: usize) -> (Vec<Rounds>, Rounds) {
    let forward = ctx.freeze(ops).expect("freeze");
    let whole = (0..40).map(|round| {
        let lead = 3 << (round % 2);
        timed(dev, ctx, &forward, lead, || ()) / lead as f64
    });
    let (mut times, whole) = (vec![Rounds::new(); ops.len()], whole.collect());
    // A step after a cut between two submissions doesn't wait for the one before it. So a round counts only if it was
    // one submission, which it is once the batches have grown, and the last step runs first too.
    let every = ctx.flush_interval();
    ctx.set_flush_interval(u32::MAX);
    ctx.profile_take();
    let mut left = rounds;
    for _ in 0..rounds + 20 {
        if left == 0 {
            break;
        }
        let before = ctx.work_stats().submissions;
        for (i, op) in ops.last().map(|op| (ops.len(), op)).into_iter().chain(ops.iter().enumerate()) {
            let _tag = folo_gpu::profile::scope(|| i.to_string());
            ctx.replay(op).expect("replay");
        }
        let rows = ctx.profile_take();
        if ctx.work_stats().submissions != before + 1 {
            continue;
        }
        // A failed readback drops the times of a submission.
        let complete = rows.len() == ops.len() + 1 && rows.iter().all(|row| row.count == 1);
        assert!(complete, "only {} of {} GPU timestamps could be read", rows.len(), ops.len() + 1);
        left -= 1;
        for row in rows {
            let (i, _) = row.label.split_once('/').expect("tag");
            if let Some(times) = times.get_mut(i.parse::<usize>().expect("index")) {
                times.push(row.ms);
            }
        }
    }
    assert_eq!(left, 0, "a forward has to fit into one submission");
    ctx.set_flush_interval(every);
    (times, whole)
}

/// The medians of the even and of the odd rounds in us.
fn halves(times: &[f64]) -> [f64; 2] {
    [0, 1].map(|i| pct_ref(&times.iter().skip(i).step_by(2).copied().collect::<Vec<_>>(), 0.5) * 1e3)
}

fn profile(scale: &str, dev: Device, ctx: &GpuContext, prec: Precision, tc: bool, batch: usize, list: bool) {
    ctx.set_tensor_cores(tc);
    let label = prec_label(prec, tc);
    let model = match env_opt::<String>("FOLO_BENCH_WEIGHTS") {
        Some(path) => {
            let file = ModelFile::open(path.replace("{scale}", scale)).expect("FOLO_BENCH_WEIGHTS");
            FoloModel::from_file_for_inference(&file, dev, prec.dtype()).expect("model")
        }
        None => gpu_fused_model(scale, dev, prec),
    };
    let _g = no_grad();
    let x = gpu_rand_input(batch, dev, prec, &mut Rng::seed(0));
    let forward = || drop(black_box(model.forward(&x).expect("forward")));
    gpu_warmup(dev, 20, forward);
    let iters = if batch == 1 { 100 } else { 30 };
    let (mut enc, mut sub, mut wait) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..iters {
        let (e, s, w) = gpu_timed_call(dev, ctx, forward);
        enc.push(e);
        sub.push(s);
        wait.push(w);
    }
    let (enc, sub, wait) = (median(&mut enc), median(&mut sub), median(&mut wait));
    let piped = gpu_throughput(dev, 0, iters, forward);
    println!(
        "\n{} {label} b{batch}: encode {enc:.2} ms, submit {sub:.2} ms, wait {wait:.2} ms (sum {:.2}); \
         pipelined {piped:.2} ms/call = {:.0} img/s",
        model.arch(),
        enc + sub + wait,
        batch as f64 * 1e3 / piped
    );

    ctx.trace_begin();
    forward();
    let ops = ctx.trace_end();
    synchronize(dev).expect("sync");
    let rounds = |default| {
        let rounds: usize = env("FOLO_BENCH_ROUNDS", default);
        assert!(rounds >= 2, "FOLO_BENCH_ROUNDS has to be at least 2, one even and one odd round");
        rounds
    };
    let (times, whole) = if ctx.profiling() {
        stamped(dev, ctx, &ops, rounds(200))
    } else {
        // At batch 1 the CPU can need longer to encode a row than one forward takes.
        let (default, lead, rows) = if batch == 1 { (8, 3, 4) } else { (4, 1, 1) };
        alone(dev, ctx, &ops, (rounds(default), lead, rows))
    };
    if list {
        for (i, (op, t)) in ops.iter().zip(&times).enumerate() {
            let ([even, odd], groups) = (halves(t), op.groups.iter().product::<u32>());
            println!("step;{i};{};{groups};{};{even:.3};{odd:.3}", op.name, op.spec);
        }
        let [even, odd] = halves(&whole);
        println!("whole;{even:.2};{odd:.2}");
    }
    let times: Vec<f64> = times.iter().map(|t| pct_ref(t, 0.5)).collect();
    let total: f64 = times.iter().sum();
    println!(
        "  {} steps, {total:.3} ms in all {}; whole forward {:.3} ms",
        ops.len(),
        if ctx.profiling() { "between GPU timestamps" } else { "when each runs alone" },
        pct_ref(&whole, 0.5)
    );
    let (mut by_name, mut by_spec) =
        (BTreeMap::<&str, (usize, f64)>::new(), BTreeMap::<(&str, &str), (usize, f64)>::new());
    for (op, &t) in ops.iter().zip(&times) {
        let e = by_name.entry(op.name).or_default();
        *e = (e.0 + 1, e.1 + t);
        let e = by_spec.entry((op.name, op.spec.as_str())).or_default();
        *e = (e.0 + 1, e.1 + t);
    }
    let mut names: Vec<_> = by_name.into_iter().collect();
    names.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    for (name, (n, t)) in names {
        println!("  {name:<24} {n:>4} x  {t:>8.3} ms  {:>5.1}%", 100.0 * t / total);
    }
    let mut specs: Vec<_> = by_spec.into_iter().collect();
    specs.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    println!("  top kernel variants:");
    for ((name, spec), (n, t)) in specs.into_iter().take(14) {
        println!("    {t:>8.3} ms {:>5.1}%  {n:>3} x {name} [{spec}]", 100.0 * t / total);
    }
}

fn main() {
    let Some((dev, ctx)) = gpu_init("profile") else { return };
    gpu_banner("folo-vision GPU profile", &ctx);
    let list = env_flag("FOLO_BENCH_OPS");
    let batches: Vec<usize> = env_parsed_list("FOLO_BENCH_BATCH", "1,16");
    for_gpu_configs(dev, &ctx, "n", "f32,f16tc", "\n", |scale, _, prec, on| {
        for &batch in &batches {
            profile(scale, dev, &ctx, prec, on, batch, list);
        }
    });
}
