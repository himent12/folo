//! Host cost of the GPU runtime: eager dispatches, frozen replays, the buffer pool, and a small training step
//! (`cargo bench -p folo-gpu --bench runtime`).
//!
//! Every row runs with the submission threads off and on, interleaved in one process, so load on the machine hits
//! both sides alike. `FOLO_BENCH_ROUNDS` sets the rounds (default 40), `FOLO_BENCH_SECTIONS` picks sections.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_gpu::GpuContext;

/// Runs `f` with the submission threads off and on in turn and prints both medians.
fn paired(ctx: &GpuContext, name: &str, rounds: usize, mut f: impl FnMut()) {
    let (mut off, mut on) = (Vec::new(), Vec::new());
    ctx.sync().unwrap();
    let before = ctx.work_stats();
    f();
    ctx.sync().unwrap();
    let n = ctx.work_stats().dispatches - before.dispatches;
    for round in 0..rounds + 3 {
        for threaded in [round % 2 == 0, round % 2 != 0] {
            ctx.set_submit_threads(threaded);
            let t = Instant::now();
            let ms = || t.elapsed().as_secs_f64() * 1e3;
            f();
            let enc = ms();
            ctx.flush();
            let queued = ms();
            ctx.sync().unwrap();
            if round >= 3 {
                (if threaded { &mut on } else { &mut off }).push([enc, queued, ms()]);
            }
        }
    }
    ctx.set_submit_threads(true);
    let med = |rows: &[[f64; 3]], i: usize| common::median(rows.iter().map(|s| s[i]).collect());
    let us = |ms: f64| ms * 1e3 / n as f64;
    for (label, rows) in [("calling thread", &off), ("submission threads", &on)] {
        let [enc, queued, done] = [0, 1, 2].map(|i| med(rows, i));
        println!(
            "| {name} | {n} | {label} | {enc:.3} ({:.2}) | {queued:.3} ({:.2}) | {done:.3} |",
            us(enc),
            us(queued)
        );
    }
    let gain = |i| 100.0 * (1.0 - med(&on, i) / med(&off, i));
    println!("| | | change | {:+.0}% | {:+.0}% | {:+.0}% |", -gain(0), -gain(1), -gain(2));
}

fn run_train(ctx: &GpuContext, dev: Device, rounds: usize) {
    let rng = &mut Rng::seed(5);
    for (blocks, c, batch, side) in [(40, 16, 1, 32), (40, 32, 4, 80), (20, 64, 16, 80)] {
        let layers: Vec<_> = (0..blocks)
            .map(|_| {
                [(&[c, c, 3, 3][..], 0.0, 0.05), (&[1, c, 1, 1], 1.0, 0.0), (&[1, c, 1, 1], 0.0, 0.0)]
                    .map(|(sh, m, s)| common::dev_leaf(dev, sh, m, s, folo_core::DType::F32, rng))
            })
            .collect();
        let x = Tensor::randn([batch, c, side, side], 0.0, 1.0, rng).to_device(dev).unwrap();
        paired(
            ctx,
            &format!("train step, {blocks} blocks, {batch}x{c}x{side}x{side}"),
            rounds.min(30),
            || {
                let y = layers.iter().fold(x.clone(), |x, [w, g, b]| {
                    x.conv2d(w, None, 1, 1, 1, 1)
                        .unwrap()
                        .mul(g)
                        .unwrap()
                        .add(b)
                        .unwrap()
                        .silu()
                        .unwrap()
                        .add(&x)
                        .unwrap()
                });
                drop(y.square().unwrap().mean_all().unwrap().backward().unwrap());
            },
        );
    }
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("runtime") else { return };
    let rounds = common::env_usize("FOLO_BENCH_ROUNDS", 40).max(1);
    let sections = std::env::var("FOLO_BENCH_SECTIONS").unwrap_or_else(|_| "eager,frozen,train,pool".into());
    ctx.set_submit_threads(true);
    if !ctx.submit_threads() {
        println!(
            "note: no submission threads (profiling, or one logical processor): both sides submit inline"
        );
    }
    println!(
        "\n| work | dispatches | submitted by | encoded ms (us each) | on the queue ms (us each) | GPU done ms |\n|---|---|---|---|---|---|"
    );
    if sections.contains("eager") {
        let (_g, rng) = (no_grad(), &mut Rng::seed(3));
        let [a, b] = [0, 1].map(|_| Tensor::randn([256], 0.0, 1.0, rng).to_device(dev).unwrap());
        for n in [116usize, 1024] {
            paired(&ctx, &format!("eager, {n} small ops"), rounds, || {
                drop((0..n / 2).fold(a.clone(), |x, _| x.mul(&b).unwrap().add(&a).unwrap()));
            });
        }
    }
    if sections.contains("frozen") {
        let _g = no_grad();
        let a = Tensor::randn([256], 0.0, 1.0, &mut Rng::seed(4)).to_device(dev).unwrap();
        for n in [117usize, 1024] {
            ctx.trace_begin();
            let kept = (0..n).fold(a.clone(), |x, _| x.add_scalar(0.5).unwrap());
            let frozen = ctx.freeze(&ctx.trace_end()).unwrap();
            paired(&ctx, &format!("frozen replay, {n} ops"), rounds, || ctx.replay_frozen(&frozen));
            drop(kept);
        }
    }
    if sections.contains("train") {
        run_train(&ctx, dev, rounds);
    }
    if sections.contains("pool") {
        let multi: Vec<u64> = (15..=25)
            .flat_map(|g: u64| [(8, 64), (16, 128), (32, 256)].map(|(s, c)| 4 * 4 * c * (32 * g / s).pow(2)))
            .collect();
        println!("\n| pool hits | requests | ns per alloc + drop |\n|---|---|---|");
        for (name, sizes) in [("one size", vec![1 << 20; 33]), ("11 scales x 3 levels", multi)] {
            let round = || sizes.iter().map(|&s| ctx.alloc(s).unwrap()).collect::<Vec<_>>();
            drop(round());
            let (misses, reps, t) = (ctx.pool_stats().misses, 2000, Instant::now());
            (0..reps).for_each(|_| drop(round()));
            let ns = t.elapsed().as_secs_f64() * 1e9 / (reps * sizes.len()) as f64;
            assert_eq!(ctx.pool_stats().misses, misses, "every request must be a hit");
            println!("| {name} | {} | {ns:.0} |", sizes.len());
        }
    }
}
