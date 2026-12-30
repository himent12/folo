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

/// Milliseconds from the start until the caller has encoded everything, until all of it is on the queue, and until
/// the GPU is done.
#[derive(Clone, Copy)]
struct Sample([f64; 3]);

fn sample(ctx: &GpuContext, f: impl FnOnce()) -> Sample {
    let t = Instant::now();
    let ms = || t.elapsed().as_secs_f64() * 1e3;
    f();
    let encoded = ms();
    ctx.flush();
    let queued = ms();
    ctx.sync().unwrap();
    Sample([encoded, queued, ms()])
}

fn median(rows: &[Sample], i: usize) -> f64 {
    let mut v: Vec<f64> = rows.iter().map(|s| s.0[i]).collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Runs `f` with the submission threads off and on in turn and prints both medians.
fn paired(ctx: &GpuContext, name: &str, rounds: usize, mut f: impl FnMut()) {
    let (mut off, mut on) = (Vec::new(), Vec::new());
    ctx.sync().unwrap();
    let before = ctx.work_stats();
    f();
    ctx.sync().unwrap();
    let after = ctx.work_stats();
    let n = after.dispatches - before.dispatches;
    for round in 0..rounds + 3 {
        for threaded in [round % 2 == 0, round % 2 != 0] {
            ctx.set_submit_threads(threaded);
            let s = sample(ctx, &mut f);
            // The first rounds fill the pool and the bind-group cache.
            if round >= 3 {
                if threaded { on.push(s) } else { off.push(s) }
            }
        }
    }
    ctx.set_submit_threads(true);
    let us = |ms: f64| ms * 1e3 / n as f64;
    for (label, rows) in [("calling thread", &off), ("submission threads", &on)] {
        let [enc, queued, done] = [0, 1, 2].map(|i| median(rows, i));
        println!(
            "| {name} | {n} | {label} | {enc:.3} ({:.2}) | {queued:.3} ({:.2}) | {done:.3} |",
            us(enc),
            us(queued)
        );
    }
    let gain = |i| 100.0 * (1.0 - median(&on, i) / median(&off, i));
    println!("| | | change | {:+.0}% | {:+.0}% | {:+.0}% |", -gain(0), -gain(1), -gain(2));
}

struct Net(Vec<(Tensor, Tensor, Tensor)>);

impl Net {
    /// `blocks` residual conv + scale + bias blocks of `c` channels.
    fn new(dev: Device, blocks: usize, c: usize, rng: &mut Rng) -> Self {
        let leaf = |shape: &[usize], mean: f32, std: f32, rng: &mut Rng| {
            common::dev_leaf(dev, shape, mean, std, folo_core::DType::F32, rng)
        };
        Self(
            (0..blocks)
                .map(|_| {
                    (
                        leaf(&[c, c, 3, 3], 0.0, 0.05, rng),
                        leaf(&[1, c, 1, 1], 1.0, 0.0, rng),
                        leaf(&[1, c, 1, 1], 0.0, 0.0, rng),
                    )
                })
                .collect(),
        )
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.0.iter().fold(x.clone(), |x, (w, g, b)| {
            let y = x.conv2d(w, None, 1, 1, 1, 1).unwrap().mul(g).unwrap().add(b).unwrap();
            y.silu().unwrap().add(&x).unwrap()
        })
    }
}

fn eager(ctx: &GpuContext, dev: Device, rounds: usize) {
    let _g = no_grad();
    let rng = &mut Rng::seed(3);
    let a = Tensor::randn([256], 0.0, 1.0, rng).to_device(dev).unwrap();
    let b = Tensor::randn([256], 0.0, 1.0, rng).to_device(dev).unwrap();
    for n in [116usize, 1024] {
        let name = format!("eager, {n} small ops");
        paired(ctx, &name, rounds, || {
            drop((0..n / 2).fold(a.clone(), |x, _| x.mul(&b).unwrap().add(&a).unwrap()));
        });
    }
}

fn frozen(ctx: &GpuContext, dev: Device, rounds: usize) {
    let _g = no_grad();
    let a = Tensor::randn([256], 0.0, 1.0, &mut Rng::seed(4)).to_device(dev).unwrap();
    for n in [117usize, 1024] {
        ctx.trace_begin();
        let kept = (0..n).fold(a.clone(), |x, _| x.add_scalar(0.5).unwrap());
        let frozen = ctx.freeze(&ctx.trace_end()).unwrap();
        paired(ctx, &format!("frozen replay, {n} ops"), rounds, || ctx.replay_frozen(&frozen));
        drop(kept);
    }
}

fn train(ctx: &GpuContext, dev: Device, rounds: usize) {
    let rng = &mut Rng::seed(5);
    for (blocks, c, batch, side) in [(40, 16, 1, 32), (40, 32, 4, 80), (20, 64, 16, 80)] {
        let net = Net::new(dev, blocks, c, rng);
        let x = Tensor::randn([batch, c, side, side], 0.0, 1.0, rng).to_device(dev).unwrap();
        let name = format!("train step, {blocks} blocks, {batch}x{c}x{side}x{side}");
        paired(ctx, &name, rounds.min(30), || {
            let loss = net.forward(&x).square().unwrap().mean_all().unwrap();
            drop(loss.backward().unwrap());
        });
    }
}

/// Nanoseconds per `alloc` + drop on pool hits, at one size and across the feature maps of `[480..800]` training.
fn pool(ctx: &GpuContext) {
    let multi: Vec<u64> = (15..=25)
        .flat_map(|g: u64| [(8, 64), (16, 128), (32, 256)].map(|(s, c)| 4 * 4 * c * (32 * g / s).pow(2)))
        .collect();
    println!("\n| pool hits | requests | ns per alloc + drop |\n|---|---|---|");
    for (name, sizes) in [("one size", vec![1 << 20; 33]), ("11 scales x 3 levels", multi)] {
        let round = || sizes.iter().map(|&s| ctx.alloc(s).unwrap()).collect::<Vec<_>>();
        drop(round());
        let misses = ctx.pool_stats().misses;
        let reps = 2000;
        let t = Instant::now();
        for _ in 0..reps {
            drop(round());
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / (reps * sizes.len()) as f64;
        assert_eq!(ctx.pool_stats().misses, misses, "every request must be a hit");
        println!("| {name} | {} | {ns:.0} |", sizes.len());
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
        "\n| work | dispatches | submitted by | encoded ms (us each) | on the queue ms (us each) | GPU done ms |\n\
         |---|---|---|---|---|---|"
    );
    if sections.contains("eager") {
        eager(&ctx, dev, rounds);
    }
    if sections.contains("frozen") {
        frozen(&ctx, dev, rounds);
    }
    if sections.contains("train") {
        train(&ctx, dev, rounds);
    }
    if sections.contains("pool") {
        pool(&ctx);
    }
}
