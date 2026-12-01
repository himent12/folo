//! Benchmarks multi-tensor batched readbacks (`download_many`) and pipelined deferred readbacks (`download_deferred`).

mod common;

use std::hint::black_box;

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};

const ROUNDS: usize = 3;

fn main() {
    let Some((dev, ctx)) = common::init_dev("readback") else { return };
    let _g = no_grad();
    let mut rng = Rng::seed(7);

    println!("readback bench on {}\n", ctx.summary());
    println!(
        "=== 1. Multi-tensor readback: sequential vs single-submission batched (medians of {ROUNDS} rounds) ==="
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

        let (mut seq_rounds, mut bat_rounds) = (Vec::new(), Vec::new());
        let (mut seq_subs, mut bat_subs) = (0u64, 0u64);
        for _ in 0..ROUNDS {
            let b0 = ctx.work_stats().submissions;
            seq_rounds.push(common::time_ms(5, 30, || {
                for t in &refs {
                    black_box(pollster::block_on(folo_gpu::download_async(&ctx, t)).unwrap());
                }
            }));
            seq_subs = (ctx.work_stats().submissions - b0) / 35;

            let b1 = ctx.work_stats().submissions;
            bat_rounds.push(common::time_ms(5, 30, || {
                black_box(folo_gpu::download_many(&ctx, &refs).unwrap());
            }));
            bat_subs = (ctx.work_stats().submissions - b1) / 35;
        }
        let (seq_ms, bat_ms) = (common::median(seq_rounds), common::median(bat_rounds));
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
            let x = a.matmul(&b).unwrap().matmul(&b).unwrap();
            x.flatten(0, 1).unwrap().narrow(0, 0, out_elems).unwrap()
        };
        ctx.sync().unwrap();

        let (mut sync_rounds, mut pipe_rounds) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            sync_rounds.push(common::time_ms(2, 10, || {
                for _ in 0..steps {
                    black_box(pollster::block_on(folo_gpu::download_async(&ctx, &run_step())).unwrap());
                }
            }));
            pipe_rounds.push(common::time_ms(2, 10, || {
                let mut prev = folo_gpu::download_deferred(&ctx, &run_step()).unwrap();
                for _ in 1..steps {
                    let cur = run_step();
                    let next = folo_gpu::download_deferred(&ctx, &cur).unwrap();
                    black_box(prev.finish().unwrap());
                    prev = next;
                }
                black_box(prev.finish().unwrap());
            }));
        }
        let (s_ms, p_ms) = (common::median(sync_rounds), common::median(pipe_rounds));
        println!("{label:<34} {s_ms:>10.3} {p_ms:>10.3} {:>7.2}x", s_ms / p_ms);
    }
}
