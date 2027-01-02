//! Per-op GPU inference forward profiler (`cargo bench -p folo-vision --bench gpu_profile`).
//! Env: `FOLO_BENCH_SCALES`, `FOLO_BENCH_PRECISION`, `FOLO_BENCH_BATCH`, `FOLO_BENCH_ROUNDS`,
//! `FOLO_BENCH_WEIGHTS`, `FOLO_GPU_PROFILE=1`, `FOLO_BENCH_OPS=1`.

mod common;

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use common::{
    env, env_flag, env_parsed_list, for_gpu_configs, gpu_banner, gpu_init, gpu_load_or_fused, gpu_rand_input,
    gpu_throughput, gpu_timed_call, gpu_warmup, median, ms, pct_ref, prec_label,
};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{Device, no_grad};
use folo_gpu::{Frozen, GpuContext, TracedOp};
use folo_vision::predict::Precision;

const ROW: usize = 32;
type Rounds = Vec<f64>;

crate::common::short_fns!(
    fn timed(dev: Device, ctx: &GpuContext, forward: &Frozen, lead: usize, behind: impl FnOnce()) -> f64 => { let t = Instant::now(); (0..lead).for_each(|_| ctx.replay_frozen(forward)); behind(); synchronize(dev).expect("sync"); ms(t.elapsed()) };
);

fn alone(
    dev: Device,
    ctx: &GpuContext,
    ops: &[TracedOp],
    (rounds, lead, rows): (usize, usize, usize),
) -> (Vec<Rounds>, Rounds) {
    let freeze = |ops: &[TracedOp]| ctx.freeze(ops).expect("freeze");
    let (forward, steps) =
        (freeze(ops), ops.iter().map(|op| freeze(&vec![op.clone(); ROW])).collect::<Vec<_>>());
    let (mut times, mut whole) = (vec![Rounds::new(); ops.len()], Rounds::new());
    for round in 0..rounds {
        let (lead, mut forwards) = (lead << (round % 2), Rounds::new());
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

fn stamped(dev: Device, ctx: &GpuContext, ops: &[TracedOp], rounds: usize) -> (Vec<Rounds>, Rounds) {
    let forward = ctx.freeze(ops).expect("freeze");
    let whole: Rounds = (0..40)
        .map(|round| {
            let lead = 3 << (round % 2);
            timed(dev, ctx, &forward, lead, || ()) / lead as f64
        })
        .collect();
    let (mut times, every, mut left) = (vec![Rounds::new(); ops.len()], ctx.flush_interval(), rounds);
    ctx.set_flush_interval(u32::MAX);
    ctx.profile_take();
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
        assert!(
            rows.len() == ops.len() + 1 && rows.iter().all(|r| r.count == 1),
            "only {} of {} GPU timestamps read",
            rows.len(),
            ops.len() + 1
        );
        left -= 1;
        for row in rows {
            let (i, _) = row.label.split_once('/').expect("tag");
            if let Some(t) = times.get_mut(i.parse::<usize>().expect("index")) {
                t.push(row.ms);
            }
        }
    }
    assert_eq!(left, 0, "a forward has to fit into one submission");
    ctx.set_flush_interval(every);
    (times, whole)
}

fn halves(times: &[f64]) -> [f64; 2] {
    [0, 1].map(|i| pct_ref(&times.iter().skip(i).step_by(2).copied().collect::<Vec<_>>(), 0.5) * 1e3)
}

fn profile(scale: &str, dev: Device, ctx: &GpuContext, prec: Precision, tc: bool, batch: usize, list: bool) {
    ctx.set_tensor_cores(tc);
    let (label, model, _g) = (prec_label(prec, tc), gpu_load_or_fused(scale, dev, prec), no_grad());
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
        "\n{} {label} b{batch}: encode {enc:.2} ms, submit {sub:.2} ms, wait {wait:.2} ms (sum {:.2}); pipelined {piped:.2} ms/call = {:.0} img/s",
        model.arch(),
        enc + sub + wait,
        batch as f64 * 1e3 / piped
    );
    ctx.trace_begin();
    forward();
    let ops = ctx.trace_end();
    synchronize(dev).expect("sync");
    let rounds = |default| {
        let r: usize = env("FOLO_BENCH_ROUNDS", default);
        assert!(r >= 2, "FOLO_BENCH_ROUNDS >= 2");
        r
    };
    let (times, whole) = if ctx.profiling() {
        stamped(dev, ctx, &ops, rounds(200))
    } else {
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
    names
        .into_iter()
        .for_each(|(n, (c, t))| println!("  {n:<24} {c:>4} x  {t:>8.3} ms  {:>5.1}%", 100.0 * t / total));
    let mut specs: Vec<_> = by_spec.into_iter().collect();
    specs.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    println!("  top kernel variants:");
    for ((name, spec), (n, t)) in specs.into_iter().take(14) {
        println!("    {t:>8.3} ms {:>5.1}%  {n:>3} x {name} [{spec}]", 100.0 * t / total);
    }
}

crate::common::short_fns!(
    fn main() => { let Some((dev, ctx)) = gpu_init("profile") else { return }; gpu_banner("folo-vision GPU profile", &ctx); let (list, batches): (_, Vec<usize>) = (env_flag("FOLO_BENCH_OPS"), env_parsed_list("FOLO_BENCH_BATCH", "1,16")); for_gpu_configs(dev, &ctx, "n", "f32,f16tc", "\n", |scale, _, prec, on| { batches.iter().for_each(|&b| profile(scale, dev, &ctx, prec, on, b, list)); }); };
);
