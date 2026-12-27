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
    println!("{:>6} {:>12} {:>12} {:>14}", "size", "best ms", "GFLOPS", "Tensor GFLOPS");
    let (_g, mut rng, budget) = (no_grad(), Rng::seed(1), Duration::from_millis(1500));
    for n in [256usize, 512, 1024, 2048] {
        let (a, b) = (Tensor::randn([n, n], 0.0, 1.0, &mut rng), Tensor::randn([n, n], 0.0, 1.0, &mut rng));
        let (av, bv, mut c) = (a.to_vec::<f32>().unwrap(), b.to_vec::<f32>().unwrap(), vec![0f32; n * n]);
        let flops = 2.0 * (n as f64).powi(3) / 1e9;
        let t = common::best_dur(budget, 3, || sgemm(n, n, n, &av, n, 1, &bv, n, 1, &mut c, n)).as_secs_f64();
        let tt = common::best_dur(budget, 3, || {
            std::hint::black_box(a.matmul(&b).unwrap());
        })
        .as_secs_f64();
        println!("{n:>6} {:>12.3} {:>12.1} {:>14.1}", t * 1e3, flops / t, flops / tt);
    }
}
