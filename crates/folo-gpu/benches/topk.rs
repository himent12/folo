//! GPU `topk` latency and throughput across detector (`SparseQueryRefiner`) and general shapes.

mod common;

use std::time::Instant;

use folo_core::rng::Rng;
use folo_gpu::DType;
use folo_gpu::kernels::reduce;

fn bench_shape(ctx: &folo_gpu::GpuContext, label: &str, rows: usize, d: usize, k: usize, data: &[f32]) {
    let x = ctx.upload(bytemuck::cast_slice(data)).unwrap();
    let v = ctx.alloc(DType::F32.bytes(rows * k)).unwrap();
    let idx = ctx.alloc(DType::F32.bytes(rows * k * 2)).unwrap();

    // Warm up & compile pipeline.
    for _ in 0..8 {
        reduce::topk(ctx, x.raw(), v.raw(), idx.raw(), rows, d, k, true).unwrap();
    }
    ctx.sync().unwrap();

    // Calibrate iterations per round to ~30 ms so each round is well above timer noise.
    let probe_t = Instant::now();
    for _ in 0..8 {
        reduce::topk(ctx, x.raw(), v.raw(), idx.raw(), rows, d, k, true).unwrap();
    }
    ctx.sync().unwrap();
    let per_call = probe_t.elapsed().as_secs_f64() / 8.0;
    let iters = ((0.030 / per_call.max(1e-7)) as usize).clamp(8, 2000);

    let rounds = 7;
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            reduce::topk(ctx, x.raw(), v.raw(), idx.raw(), rows, d, k, true).unwrap();
        }
        ctx.sync().unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    let med_us = common::median(samples);

    // Also measure synchronized single-call latency (e.g. B=1 inference with readback/sync).
    let mut sync_samples = Vec::with_capacity(5);
    let sync_iters = iters.min(200);
    for _ in 0..5 {
        let t0 = Instant::now();
        for _ in 0..sync_iters {
            reduce::topk(ctx, x.raw(), v.raw(), idx.raw(), rows, d, k, true).unwrap();
            ctx.sync().unwrap();
        }
        sync_samples.push(t0.elapsed().as_secs_f64() * 1e6 / sync_iters as f64);
    }
    let sync_us = common::median(sync_samples);

    let gb_s = (rows * d * 4) as f64 / (med_us * 1e-6) / 1e9;
    println!("{label:<34} {med_us:>10.2} µs  {sync_us:>10.2} µs  {gb_s:>8.1} GB/s");
}

fn main() {
    let Some(ctx) = common::init_ctx("topk") else { return };
    let mut rng = Rng::seed(42);

    println!(
        "{:<34} {:>13}  {:>13}  {:>13}",
        "shape (batched / synced)", "batched", "synced", "eff. in GB/s"
    );
    println!("{}", "-".repeat(80));

    let shapes: &[(&str, usize, usize, usize)] = &[
        ("[1, 8400] k=300 (640p b1)", 1, 8400, 300),
        ("[1, 8400] k=300 (normal b1)", 1, 8400, 300),
        ("[16, 8400] k=300 (640p b16)", 16, 8400, 300),
        ("[32, 8400] k=300 (640p b32)", 32, 8400, 300),
        ("[1, 2100] k=300 (320p b1)", 1, 2100, 300),
        ("[1, 13125] k=300 (800p b1)", 1, 13125, 300),
        ("[16, 13125] k=300 (800p b16)", 16, 13125, 300),
        ("[1, 8400] k=512", 1, 8400, 512),
        ("[4, 8400] k=512", 4, 8400, 512),
        ("[1, 8400] k=1", 1, 8400, 1),
        ("[1, 8400] k=2", 1, 8400, 2),
        ("[1, 8400] k=3", 1, 8400, 3),
        ("[1, 8400] k=4", 1, 8400, 4),
        ("[1, 8400] k=8", 1, 8400, 8),
        ("[1, 8400] k=16", 1, 8400, 16),
        ("[16, 8400] k=8", 16, 8400, 8),
        ("[16, 8400] k=16", 16, 8400, 16),
        ("[1, 8400] k=1000", 1, 8400, 1000),
        ("[1, 8400] k=2000", 1, 8400, 2000),
        ("[1, 65536] k=300", 1, 65536, 300),
        ("[1, 8400] k=300 (all-equal)", 1, 8400, 300),
    ];

    for &(label, rows, d, k) in shapes {
        let data: Vec<f32> = if label.contains("all-equal") {
            vec![1.0f32; rows * d]
        } else if label.contains("normal") {
            (0..rows * d).map(|_| rng.normal()).collect()
        } else {
            (0..rows * d).map(|_| rng.next_f32() * 10.0 - 5.0).collect()
        };
        bench_shape(&ctx, label, rows, d, k, &data);
    }
}
