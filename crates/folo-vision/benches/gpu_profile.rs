//! Where the GPU time of a fused inference forward goes, dispatch by dispatch. Run with
//! `cargo bench -p folo-vision --bench gpu_profile` (`FOLO_BENCH_SCALES=n,s`, `FOLO_BENCH_PRECISION=f32,f16,f16tc`,
//! `FOLO_BENCH_BATCH=1,16`, `FOLO_BENCH_OPS=1`).

mod common;

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use common::{
    env_flag, env_list, gpu_fused_model, gpu_init, gpu_prec_ready, gpu_rand_input, median_dur, ms,
    parse_precisions,
};
use folo_core::backend::synchronize;
use folo_core::rng::Rng;
use folo_core::{Device, no_grad};
use folo_gpu::GpuContext;
use folo_vision::predict::Precision;

fn profile(scale: &str, dev: Device, ctx: &GpuContext, prec: Precision, tc: bool, batch: usize, list: bool) {
    ctx.set_tensor_cores(tc);
    let label = if tc { format!("{prec}, tensor cores") } else { prec.to_string() };
    let model = gpu_fused_model(scale, dev, prec);
    let _g = no_grad();
    let x = gpu_rand_input(batch, dev, prec, &mut Rng::seed(0));
    let forward = || drop(black_box(model.forward(&x).expect("forward")));
    for _ in 0..20 {
        forward();
        synchronize(dev).expect("sync");
    }
    let iters = if batch == 1 { 100 } else { 30 };
    let (mut enc, mut sub, mut wait) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..iters {
        let t0 = Instant::now();
        forward();
        let t1 = Instant::now();
        ctx.flush();
        let t2 = Instant::now();
        synchronize(dev).expect("sync");
        enc.push(t1 - t0);
        sub.push(t2 - t1);
        wait.push(t2.elapsed());
    }
    let (enc, sub, wait) = (median_dur(enc), median_dur(sub), median_dur(wait));
    let t = Instant::now();
    for _ in 0..iters {
        forward();
    }
    synchronize(dev).expect("sync");
    let piped = ms(t.elapsed()) / iters as f64;
    println!(
        "\nfolo-{scale} {label} b{batch}: encode {enc:.2} ms, submit {sub:.2} ms, wait {wait:.2} ms (sum {:.2}); \
         pipelined {piped:.2} ms/call = {:.0} img/s",
        enc + sub + wait,
        batch as f64 * 1e3 / piped
    );

    ctx.trace_begin();
    forward();
    let ops = ctx.trace_end();
    synchronize(dev).expect("sync");
    let reps = if batch == 1 { 200 } else { 40 };
    let times: Vec<f64> = ops
        .iter()
        .map(|op| {
            (0..3)
                .map(|_| {
                    for _ in 0..reps {
                        ctx.replay(op).expect("replay");
                    }
                    let t = Instant::now();
                    synchronize(dev).expect("sync");
                    ms(t.elapsed()) / reps as f64
                })
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let total: f64 = times.iter().sum();
    println!("  {} dispatches, {total:.3} ms when each runs alone (best of 3 x {reps})", ops.len());
    if list {
        for (i, (op, t)) in ops.iter().zip(&times).enumerate() {
            println!("  {i:>4} {:>8.1} us  {:<22} {:?}  {}", t * 1e3, op.name, op.groups, op.spec);
        }
    }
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
    let s = ctx.summary();
    println!("folo-vision GPU profile on {} ({}, driver {})", s.name, s.backend, s.driver);
    let list = env_flag("FOLO_BENCH_OPS");
    let batches: Vec<usize> = env_list("FOLO_BENCH_BATCH", "1,16")
        .iter()
        .map(|b| b.parse().expect("FOLO_BENCH_BATCH: batch sizes"))
        .collect();
    let tc = ctx.tensor_cores();
    for scale in env_list("FOLO_BENCH_SCALES", "n") {
        for (_, prec, on) in parse_precisions("f32,f16tc") {
            if !gpu_prec_ready(dev, &ctx, &scale, prec, on, "\n") {
                continue;
            }
            for &batch in &batches {
                profile(&scale, dev, &ctx, prec, on, batch, list);
            }
        }
    }
    ctx.set_tensor_cores(tc);
}
