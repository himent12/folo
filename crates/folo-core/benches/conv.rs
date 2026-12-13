//! conv2d throughput at YOLO-typical shapes: `cargo bench -p folo-core --bench conv`.

use std::time::{Duration, Instant};

use folo_core::rng::Rng;
use folo_core::{Result, Tensor, no_grad};

fn bench(budget: Duration, mut f: impl FnMut()) -> Duration {
    f();
    let (mut best, start, mut runs) = (Duration::MAX, Instant::now(), 0);
    while runs < 3 || start.elapsed() < budget {
        let t = Instant::now();
        f();
        (best, runs) = (best.min(t.elapsed()), runs + 1);
    }
    best
}

fn main() -> Result<()> {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));
    // (name, n, c, o, hw, k, stride, groups)
    #[rustfmt::skip]
    let cases = [
        ("3x3 s1", 8, 64, 128, 80, 3, 1, 1), ("3x3 s2", 8, 64, 128, 80, 3, 2, 1),
        ("1x1", 8, 64, 128, 80, 1, 1, 1), ("3x3 s1 deep", 8, 256, 256, 20, 3, 1, 1),
        ("dw 3x3", 8, 128, 128, 80, 3, 1, 128),
        // folo-n training shapes at 320 px, batch 8.
        ("n stem", 8, 3, 16, 320, 3, 2, 1), ("n down2", 8, 16, 32, 160, 3, 2, 1),
        ("n b3x3 80", 8, 16, 8, 80, 3, 1, 1), ("n b3x3 40", 8, 64, 64, 40, 3, 1, 1),
        ("n b3x3 10", 8, 64, 64, 10, 3, 1, 1), ("n 1x1 80", 8, 48, 64, 80, 1, 1, 1),
        ("n 1x1 10", 8, 384, 256, 10, 1, 1, 1), ("n dw 40", 8, 64, 64, 40, 3, 1, 64),
        // folo-n inference shapes at 640 px, batch 1.
        ("i stem", 1, 3, 16, 640, 3, 2, 1), ("i b3x3 80", 1, 64, 64, 80, 3, 1, 1),
        ("i b3x3 20", 1, 128, 128, 20, 3, 1, 1), ("i 1x1 160", 1, 32, 64, 160, 1, 1, 1),
        ("i 1x1 20", 1, 384, 256, 20, 1, 1, 1),
    ];
    println!(
        "conv2d, {} threads (NCHW f32, padding k/2), best times in ms (GFLOP/s)",
        rayon::current_num_threads()
    );
    println!("{:<12} {:>26} {:>16} {:>16} {:>16}", "case", "shape", "forward", "grad input", "grad weight");
    let (mut rng, budget) = (Rng::seed(2), Duration::from_millis(1000));
    for &(name, n, c, o, hw, k, stride, groups) in
        cases.iter().filter(|c| filter.as_ref().is_none_or(|f| c.0.contains(f.as_str())))
    {
        let (x, w, p) = (
            Tensor::randn([n, c, hw, hw], 0.0, 1.0, &mut rng),
            Tensor::randn([o, c / groups, k, k], 0.0, 0.1, &mut rng),
            k / 2,
        );
        let oh = (hw + 2 * p - k) / stride + 1;
        let flops = 2.0 * (n * o * oh * oh * (c / groups) * k * k) as f64;
        let fwd = {
            let _g = no_grad();
            bench(budget, || {
                std::hint::black_box(x.conv2d(&w, None, stride, p, 1, groups).unwrap());
            })
        };
        let gy = Tensor::randn([n, o, oh, oh], 0.0, 1.0, &mut rng);
        let back = |xr: &Tensor, wr: &Tensor| {
            let y = xr.conv2d(wr, None, stride, p, 1, groups).unwrap();
            bench(budget, || {
                std::hint::black_box(y.backward_with(&gy).unwrap());
            })
        };
        let (dx, dw) = (back(&x.detach().requires_grad_(), &w), back(&x, &w.detach().requires_grad_()));
        let cell =
            |d: Duration| format!("{:.2} ({:.0})", d.as_secs_f64() * 1e3, flops / d.as_secs_f64() / 1e9);
        println!(
            "{name:<12} {:>26} {:>16} {:>16} {:>16}",
            format!("{n}x{c}x{hw}x{hw}->{o} k{k}"),
            cell(fwd),
            cell(dx),
            cell(dw)
        );
    }
    Ok(())
}
