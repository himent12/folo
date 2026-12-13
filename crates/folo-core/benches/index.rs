//! `index_select` / `gather` forward + backward: `cargo bench -p folo-core --bench index`.

use std::time::{Duration, Instant};

use folo_core::rng::Rng;
use folo_core::{Result, Tensor};

fn bench(budget: Duration, mut f: impl FnMut()) -> f64 {
    f();
    let (mut best, start, mut runs) = (Duration::MAX, Instant::now(), 0);
    while runs < 5 || start.elapsed() < budget {
        let t = Instant::now();
        f();
        (best, runs) = (best.min(t.elapsed()), runs + 1);
    }
    best.as_secs_f64() * 1e3
}

fn main() -> Result<()> {
    let (budget, mut rng) = (Duration::from_millis(1000), Rng::seed(5));
    println!("index ops, {} threads, best times (forward, backward)", rayon::current_num_threads());
    for (rows, cols, sel) in
        [(200_000, 64, 256), (50_000, 64, 200_000), (8400, 144, 8400), (64, 8400 * 8, 64)]
    {
        let x = Tensor::randn([rows, cols], 0.0, 1.0, &mut rng).requires_grad_();
        let idx = Tensor::from_vec((0..sel).map(|_| rng.below(rows as u64) as i64).collect(), [sel])?;
        let y = x.index_select(0, &idx)?;
        let g = Tensor::randn(y.dims(), 0.0, 1.0, &mut rng);
        let fwd = bench(budget, || {
            std::hint::black_box(x.detach().index_select(0, &idx).unwrap());
        });
        let bwd = bench(budget, || {
            std::hint::black_box(y.backward_with(&g).unwrap());
        });
        println!("  index_select [{rows}, {cols}] pick {sel:>6}: {fwd:7.3} ms  {bwd:7.3} ms");
    }
    for (shape, dim, k) in
        [(&[8, 8400, 80][..], 2, 1), (&[8, 8400, 4, 16][..], 3, 2), (&[4096, 2048][..], 0, 512)]
    {
        let x = Tensor::randn(shape, 0.0, 1.0, &mut rng).requires_grad_();
        let mut ishape = shape.to_vec();
        ishape[dim] = k;
        let n: usize = ishape.iter().product();
        let idx = Tensor::from_vec(
            (0..n).map(|_| rng.below(shape[dim] as u64) as i64).collect(),
            ishape.as_slice(),
        )?;
        let y = x.gather(dim, &idx)?;
        let g = Tensor::randn(y.dims(), 0.0, 1.0, &mut rng);
        let fwd = bench(budget, || {
            std::hint::black_box(x.detach().gather(dim, &idx).unwrap());
        });
        let bwd = bench(budget, || {
            std::hint::black_box(y.backward_with(&g).unwrap());
        });
        println!("  gather {shape:?} dim {dim} k {k}: {fwd:7.3} ms  {bwd:7.3} ms");
    }
    Ok(())
}
