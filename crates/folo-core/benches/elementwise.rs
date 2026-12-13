//! Micro-benchmark for elementwise activations, math ops, broadcasting binary ops, and `where_cond`.

use std::hint::black_box;
use std::time::Instant;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};

fn bench(name: &str, elems: usize, iters: usize, mut f: impl FnMut() -> Tensor) {
    (0..5).for_each(|_| {
        black_box(f());
    });
    let t0 = Instant::now();
    (0..iters).for_each(|_| {
        black_box(f());
    });
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    println!("{name:<30} {:8.2} us  ({:6.2} Gelem/s)", dt * 1e6, elems as f64 / dt / 1e9);
}

fn main() {
    let (_g, mut rng) = (no_grad(), Rng::seed(42));
    for &(label, rows, cols, iters) in &[("16k (serial)", 64, 256, 500), ("262k (parallel)", 256, 1024, 200)]
    {
        let n = rows * cols;
        println!("\n=== {label} [{rows} x {cols}] ===");
        let (x, xp, y) = (
            Tensor::randn([rows, cols], 0.0, 2.0, &mut rng),
            Tensor::rand_uniform([rows, cols], 0.1, 10.0, &mut rng),
            Tensor::randn([rows, cols], 0.0, 2.0, &mut rng),
        );
        let (b_row, b_col) =
            (Tensor::randn([1, cols], 0.0, 2.0, &mut rng), Tensor::randn([rows, 1], 0.0, 2.0, &mut rng));
        let cond_f = x.gt_scalar(0.0).unwrap();
        let cond_u = cond_f.to_dtype(DType::U8).unwrap();
        let run = |name: &str, f: &mut dyn FnMut() -> Tensor| bench(name, n, iters, f);
        run("relu", &mut || x.relu().unwrap());
        run("leaky_relu", &mut || x.leaky_relu(0.1).unwrap());
        run("hardswish", &mut || x.hardswish().unwrap());
        run("clamp(-1, 1)", &mut || x.clamp(-1.0, 1.0).unwrap());
        run("sqrt", &mut || xp.sqrt().unwrap());
        run("rsqrt", &mut || xp.rsqrt().unwrap());
        run("recip", &mut || xp.recip().unwrap());
        run("floor", &mut || x.floor().unwrap());
        run("ceil", &mut || x.ceil().unwrap());
        run("round", &mut || x.round().unwrap());
        run("sign", &mut || x.sign().unwrap());
        run("add (contig)", &mut || x.add(&y).unwrap());
        run("add (bc row)", &mut || x.add(&b_row).unwrap());
        run("add (bc col)", &mut || x.add(&b_col).unwrap());
        run("maximum (contig)", &mut || x.maximum(&y).unwrap());
        run("where_cond (f32)", &mut || cond_f.where_cond(&x, &y).unwrap());
        run("where_cond (u8)", &mut || cond_u.where_cond(&x, &y).unwrap());
    }
}
