//! Benchmarks multi-tensor batched readbacks (`download_many`) and pipelined deferred readbacks (`download_deferred`).

mod common;

use std::hint::black_box;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};

const ROUNDS: usize = 3;

fn compare_rounds(warmup: usize, iters: usize, mut a: impl FnMut(), mut b: impl FnMut()) -> (f64, f64) {
    let (mut ra, mut rb) = (Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS));
    for _ in 0..ROUNDS {
        ra.push(common::time_ms(warmup, iters, &mut a));
        rb.push(common::time_ms(warmup, iters, &mut b));
    }
    (common::median(ra), common::median(rb))
}

fn main() {
    let Some((dev, ctx)) = common::init_dev("readback") else { return };
    let (_g, mut rng) = (no_grad(), Rng::seed(7));

    println!(
        "\n=== 1. Multi-tensor readback: sequential vs single-submission batched (medians of {ROUNDS} rounds) ==="
    );
    println!("{:<34} {:>10} {:>10} {:>8} {:>12}", "case", "seq ms", "batch ms", "speedup", "subs (s->b)");

    let cases: &[(&str, &[&[usize]])] = &[
        ("folo2 iou_head (2: dec + iou)", &[&[1, 84, 8400], &[1, 1, 8400]]),
        ("4 small stats (4 x 1 KiB)", &[&[256][..]; 4]),
        ("8 candidate overflows (8 x 16 KiB)", &[&[4096][..]; 8]),
        ("4 medium tensors (4 x 256 KiB)", &[&[65536][..]; 4]),
    ];

    for &(name, shapes) in cases {
        let tensors: Vec<_> =
            shapes.iter().map(|&s| Tensor::randn(s, 0.0, 1.0, &mut rng).to_device(dev).unwrap()).collect();
        let refs: Vec<&Tensor> = tensors.iter().collect();
        ctx.sync().unwrap();
        let (mut seq_r, mut bat_r, mut seq_subs, mut bat_subs) =
            (Vec::with_capacity(ROUNDS), Vec::with_capacity(ROUNDS), 0u64, 0u64);
        for _ in 0..ROUNDS {
            let s0 = ctx.work_stats().submissions;
            seq_r.push(common::time_ms(5, 30, || {
                for t in &refs {
                    black_box(pollster::block_on(folo_gpu::download_async(&ctx, t)).unwrap());
                }
            }));
            seq_subs = (ctx.work_stats().submissions - s0) / 35;
            let s1 = ctx.work_stats().submissions;
            bat_r.push(common::time_ms(5, 30, || {
                black_box(folo_gpu::download_many(&ctx, &refs).unwrap());
            }));
            bat_subs = (ctx.work_stats().submissions - s1) / 35;
        }
        let (seq_ms, bat_ms) = (common::median(seq_r), common::median(bat_r));
        println!(
            "{name:<34} {seq_ms:>10.3} {bat_ms:>10.3} {:>7.2}x {seq_subs:>5} -> {bat_subs:<4}",
            seq_ms / bat_ms
        );
    }

    println!("\n=== 2. Pipelined compute + deferred readback (submission-targeted) vs sync readback ===");
    println!("{:<34} {:>10} {:>10} {:>8}", "workload (8 steps)", "sync ms", "pipe ms", "speedup");

    for &(label, m, out_elems) in &[
        ("matmul 512x512 + 256 KiB read", 512usize, 65536usize),
        ("matmul 1024x1024 + 1 MiB read", 1024usize, 262144usize),
    ] {
        let a = Tensor::randn([m, m], 0.0, 0.02, &mut rng).to_device(dev).unwrap();
        let b = Tensor::randn([m, m], 0.0, 0.02, &mut rng).to_device(dev).unwrap();
        let steps = 8usize;
        let run_step = || {
            a.matmul(&b).unwrap().matmul(&b).unwrap().flatten(0, 1).unwrap().narrow(0, 0, out_elems).unwrap()
        };
        ctx.sync().unwrap();
        let (s_ms, p_ms) = compare_rounds(
            2,
            10,
            || {
                for _ in 0..steps {
                    black_box(pollster::block_on(folo_gpu::download_async(&ctx, &run_step())).unwrap());
                }
            },
            || {
                let mut prev = folo_gpu::download_deferred(&ctx, &run_step()).unwrap();
                for _ in 1..steps {
                    let next = folo_gpu::download_deferred(&ctx, &run_step()).unwrap();
                    black_box(prev.finish().unwrap());
                    prev = next;
                }
                black_box(prev.finish().unwrap());
            },
        );
        println!("{label:<34} {s_ms:>10.3} {p_ms:>10.3} {:>7.2}x", s_ms / p_ms);
    }
}
