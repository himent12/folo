//! SGEMM throughput: `cargo bench -p folo-core --bench gemm`.

use std::time::Duration;

use folo_core::cpu::gemm::{sgemm, uses_avx2, uses_avx512};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};

mod common;

fn main() {
    println!(
        "sgemm, {} threads, avx2+fma kernel: {}, avx512f pair: {}",
        rayon::current_num_threads(),
        uses_avx2(),
        uses_avx512(),
    );
    println!("{:>14} {:>12} {:>12} {:>14}", "m x n x k", "best ms", "GFLOPS", "Tensor GFLOPS");
    let (_g, mut rng, budget) = (no_grad(), Rng::seed(1), Duration::from_millis(1500));
    // Squares, then ViT-S at 1600 tokens: qkv and the two layers of the MLP.
    let squares = [256usize, 512, 1024, 2048].map(|n| (n, n, n));
    for (m, n, k) in squares.into_iter().chain([(1600, 1152, 384), (1600, 1536, 384), (1600, 384, 1536)]) {
        let (a, b) = (Tensor::randn([m, k], 0.0, 1.0, &mut rng), Tensor::randn([k, n], 0.0, 1.0, &mut rng));
        let (av, bv, mut c) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap(), vec![0f32; m * n]);
        let flops = 2.0 * (m * n * k) as f64 / 1e9;
        let t = common::best_dur(budget, 3, || sgemm(m, n, k, &av, k, 1, &bv, n, 1, &mut c, n)).as_secs_f64();
        let tt = common::best_dur(budget, 3, || {
            std::hint::black_box(a.matmul(&b).unwrap());
        })
        .as_secs_f64();
        let size = format!("{m}x{n}x{k}");
        println!("{size:>14} {:>12.3} {:>12.1} {:>14.1}", t * 1e3, flops / t, flops / tt);
    }
}
