//! Pooling micro-benchmarks (`max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d`):
//! `cargo bench -p folo-core --bench pool`. `FOLO_BENCH_BUDGET_MS` (default 80) sets budget per case.

use std::hint::black_box;

use folo_core::rng::Rng;
use folo_core::{Pool2dParams, Tensor, no_grad};

mod common;

fn main() {
    folo_core::cpu::in_pool(run);
}

fn run() {
    let (budget, mut rng) = (common::budget(80), Rng::seed(42));
    println!(
        "pool bench ({} threads, median ms, budget {} ms):",
        rayon::current_num_threads(),
        budget.as_millis()
    );
    for &(name, shape, k, s, pad, grad) in &[
        ("max_val SPPF 5x5 s1 [1,256,20,20]", [1, 256, 20, 20], 5, 1, 2, false),
        ("max_val SPPF 5x5 s1 [8,256,20,20]", [8, 256, 20, 20], 5, 1, 2, false),
        ("max_val 2x2 s2 [4,64,80,80]", [4, 64, 80, 80], 2, 2, 0, false),
        ("max_val 3x3 s1 [4,64,80,80]", [4, 64, 80, 80], 3, 1, 1, false),
        ("max_idx SPPF 5x5 s1 [8,256,20,20]", [8, 256, 20, 20], 5, 1, 2, true),
        ("max_idx 2x2 s2 [4,64,80,80]", [4, 64, 80, 80], 2, 2, 0, true),
        ("max_idx 3x3 s1 [4,64,80,80]", [4, 64, 80, 80], 3, 1, 1, true),
    ] {
        let x = Tensor::randn(shape, 0.0, 1.0, &mut rng);
        let x = if grad { x.requires_grad_() } else { x };
        let p = Pool2dParams { kernel: [k, k], stride: [s, s], padding: [pad, pad] };
        let _g = (!grad).then(no_grad);
        let ms = common::median_ms(budget, || {
            black_box(x.max_pool2d_with(&p).unwrap());
        });
        println!("  {name:<42}: {ms:8.3} ms");
    }

    let x = Tensor::randn([4, 64, 80, 80], 0.0, 1.0, &mut rng).requires_grad_();
    let y = x.avg_pool2d(3, 1, 1).unwrap();
    let g = Tensor::randn(y.dims(), 0.0, 1.0, &mut rng);
    println!(
        "  {:<42}: {:8.3} ms",
        "avg_bwd 3x3 s1 [4,64,80,80]",
        common::median_ms(budget, || {
            black_box(y.backward_with(&g).unwrap());
        })
    );

    for &(name, shape, out_hw) in &[
        ("adap_avg GAP 1x1 [8,512,20,20]", [8, 512, 20, 20], [1, 1]),
        ("adap_avg 7x7 [8,256,40,40]", [8, 256, 40, 40], [7, 7]),
    ] {
        let x = Tensor::randn(shape, 0.0, 1.0, &mut rng).requires_grad_();
        let y = x.adaptive_avg_pool2d(out_hw).unwrap();
        let g = Tensor::randn(y.dims(), 0.0, 1.0, &mut rng);
        let fwd_ms = {
            let _g = no_grad();
            common::median_ms(budget, || {
                black_box(x.adaptive_avg_pool2d(out_hw).unwrap());
            })
        };
        let bwd_ms = common::median_ms(budget, || {
            black_box(y.backward_with(&g).unwrap());
        });
        println!("  {name:<42}: {fwd_ms:8.3} ms (fwd)  {bwd_ms:8.3} ms (bwd)");
    }
}
