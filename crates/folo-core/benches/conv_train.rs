//! All 87 convs of one folo-n training step (320 px, batch 8, 80 classes), C2PSA's included, forward and both
//! gradients, weighted by their call counts:
//! `cargo bench -p folo-core --bench conv_train`. `RAYON_NUM_THREADS` sets the pool, `FOLO_BENCH_BUDGET_MS` (default
//! 40) the time per shape and direction, and an argument filters by group (`k3s1`, `k3s2`, `1x1`, `dw`) or by a
//! shape prefix such as `"64->64 k3 s2"`.
//! `FOLO_BENCH_TOTALS=1` prints the group totals only, for alternating two builds. On a shared machine, link both
//! versions of the crate into one program and alternate them call by call, as for the ratios in docs/CORE.md.

use std::hint::black_box;

use folo_core::rng::Rng;
use folo_core::{Result, Tensor};

mod common;

/// Group, input channels, output channels, kernel, stride, input size, calls per step.
type Shape = (&'static str, usize, usize, usize, usize, usize, usize);

#[rustfmt::skip]
const SHAPES: &[Shape] = &[
    ("k3s2", 3, 16, 3, 2, 320, 1),   ("k3s2", 16, 32, 3, 2, 160, 1),  ("k3s2", 64, 64, 3, 2, 80, 1),
    ("k3s2", 128, 128, 3, 2, 40, 1), ("k3s2", 128, 256, 3, 2, 20, 1), ("k3s2", 64, 64, 3, 2, 40, 1),
    ("k3s2", 128, 128, 3, 2, 20, 1),
    ("k3s1", 16, 8, 3, 1, 80, 1),    ("k3s1", 8, 16, 3, 1, 80, 1),    ("k3s1", 32, 16, 3, 1, 40, 2),
    ("k3s1", 16, 32, 3, 1, 40, 2),   ("k3s1", 32, 32, 3, 1, 20, 4),   ("k3s1", 64, 32, 3, 1, 20, 2),
    ("k3s1", 32, 64, 3, 1, 20, 2),   ("k3s1", 64, 64, 3, 1, 10, 9),   ("k3s1", 64, 64, 3, 1, 40, 2),
    ("k3s1", 128, 64, 3, 1, 20, 1),  ("k3s1", 64, 64, 3, 1, 20, 1),   ("k3s1", 256, 64, 3, 1, 10, 1),
    ("1x1", 32, 32, 1, 1, 80, 1),    ("1x1", 48, 64, 1, 1, 80, 1),    ("1x1", 64, 64, 1, 1, 40, 2),
    ("1x1", 96, 128, 1, 1, 40, 1),   ("1x1", 256, 64, 1, 1, 40, 1),   ("1x1", 96, 64, 1, 1, 40, 1),
    ("1x1", 64, 80, 1, 1, 40, 1),    ("1x1", 80, 80, 1, 1, 40, 2),    ("1x1", 128, 128, 1, 1, 20, 1),
    ("1x1", 64, 32, 1, 1, 20, 2),    ("1x1", 64, 64, 1, 1, 20, 2),    ("1x1", 192, 128, 1, 1, 20, 4),
    ("1x1", 384, 128, 1, 1, 20, 1),  ("1x1", 128, 80, 1, 1, 20, 1),   ("1x1", 80, 80, 1, 1, 20, 2),
    ("1x1", 256, 256, 1, 1, 10, 3),  ("1x1", 128, 64, 1, 1, 10, 4),   ("1x1", 128, 128, 1, 1, 10, 3),
    ("1x1", 384, 256, 1, 1, 10, 3),  ("1x1", 256, 128, 1, 1, 10, 2),  ("1x1", 512, 256, 1, 1, 10, 1),
    ("1x1", 256, 80, 1, 1, 10, 1),   ("1x1", 80, 80, 1, 1, 10, 2),    ("1x1", 64, 64, 1, 1, 10, 1),
    ("1x1", 128, 256, 1, 1, 10, 2),
    ("dw", 64, 64, 3, 1, 40, 1),     ("dw", 80, 80, 3, 1, 40, 1),     ("dw", 128, 128, 3, 1, 20, 1),
    ("dw", 80, 80, 3, 1, 20, 1),     ("dw", 256, 256, 3, 1, 10, 1),   ("dw", 80, 80, 3, 1, 10, 1),
    ("dw", 128, 128, 3, 1, 10, 1),
];

const BATCH: usize = 8;

fn main() -> Result<()> {
    folo_core::cpu::in_pool(run)
}

fn run() -> Result<()> {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));
    let (budget, totals_only) = (common::budget(40), common::env_u64("FOLO_BENCH_TOTALS", 0) != 0);
    println!(
        "conv_train: folo-n convs, 320 px, batch {BATCH}, {} threads, best ms (GFLOP/s)",
        rayon::current_num_threads()
    );
    if !totals_only {
        println!(
            "{:<5} {:>22} {:>5} {:>15} {:>15} {:>15}",
            "group", "shape", "calls", "forward", "grad input", "grad weight"
        );
    }
    let mut rng = Rng::seed(5);
    let mut totals: Vec<(&str, [f64; 3])> = Vec::new();
    for &(group, c, o, k, s, hw, calls) in SHAPES {
        let shape = format!("{c}->{o} k{k} s{s} {hw}");
        if filter.as_deref().is_some_and(|f| f != group && !shape.starts_with(f)) {
            continue;
        }
        let groups = if group == "dw" { c } else { 1 };
        let x = Tensor::randn([BATCH, c, hw, hw], 0.0, 1.0, &mut rng);
        let w = Tensor::randn([o, c / groups, k, k], 0.0, 0.1, &mut rng);
        let (xg, wg) = (x.detach().requires_grad_(), w.detach().requires_grad_());
        let conv = |x: &Tensor, w: &Tensor| x.conv2d(w, None, s, k / 2, 1, groups);
        let (yx, yw) = (conv(&xg, &w)?, conv(&x, &wg)?);
        let gy = Tensor::randn(yx.dims(), 0.0, 1.0, &mut rng);
        let flops = 2.0 * (yx.numel() * (c / groups) * k * k) as f64;
        let best = |f: &dyn Fn() -> Result<()>| common::median_and_min(budget, || f().unwrap()).1 * 1e3;
        let ms = [
            best(&|| conv(&xg, &wg).map(|y| drop(black_box(y)))),
            // The gradient of the image is never needed.
            if c == 3 { 0.0 } else { best(&|| yx.backward_with(&gy).map(|g| drop(black_box(g)))) },
            best(&|| yw.backward_with(&gy).map(|g| drop(black_box(g)))),
        ];
        if !totals_only {
            let cell =
                |ms: f64| if ms > 0.0 { format!("{ms:.3} ({:.0})", flops / ms / 1e6) } else { "-".into() };
            println!(
                "{group:<5} {:>22} {calls:>5} {:>15} {:>15} {:>15}",
                shape,
                cell(ms[0]),
                cell(ms[1]),
                cell(ms[2])
            );
        }
        if totals.last().is_none_or(|t| t.0 != group) {
            totals.push((group, [0.0; 3]));
        }
        let t = &mut totals.last_mut().unwrap().1;
        (0..3).for_each(|i| t[i] += ms[i] * calls as f64);
    }
    let mut all = ("all", [0.0; 3]);
    for (_, t) in &totals {
        (0..3).for_each(|i| all.1[i] += t[i]);
    }
    for (group, [f, dx, dw]) in totals.iter().chain([&all]) {
        println!(
            "total {group:<5} forward {f:>8.2}  grad input {dx:>8.2}  grad weight {dw:>8.2}  sum {:>8.2} ms",
            f + dx + dw
        );
    }
    Ok(())
}
