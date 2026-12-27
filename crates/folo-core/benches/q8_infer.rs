//! int8 against `f32` on the folo-n inference convs (640×640, batch 1, SiLU): `cargo bench -p folo-core --bench
//! q8_infer`. `RAYON_NUM_THREADS` sets the pool; `FOLO_BENCH_BUDGET_MS` (default 100) the time per shape, side and
//! round; an argument filters shapes by group name (`k3s1`, `k3s2`, `1x1`) or by a shape prefix such as `48->64`.
//! Pass `folo2-s-3x3` to time the 3×3 layers of the Small v2 Plus backbone and neck at 640×640.

use std::time::{Duration, Instant};

use folo_core::cpu::q8::{self, C4, Grid, QConv, QOut};
use folo_core::rng::Rng;
use folo_core::{Conv2dParams, Tensor, UnaryOp, no_grad};

type Shape = (&'static str, usize, usize, usize, usize, usize, usize);

#[rustfmt::skip]
const SHAPES: &[Shape] = &[
    ("k3s2", 16, 32, 3, 2, 320, 1),  ("k3s2", 64, 64, 3, 2, 160, 1),
    ("k3s2", 128, 128, 3, 2, 80, 1), ("k3s2", 64, 64, 3, 2, 80, 1),
    ("k3s2", 128, 256, 3, 2, 40, 1), ("k3s2", 128, 128, 3, 2, 40, 1),
    ("k3s1", 8, 16, 3, 1, 160, 1),   ("k3s1", 16, 8, 3, 1, 160, 1),
    ("k3s1", 16, 32, 3, 1, 80, 2),   ("k3s1", 32, 16, 3, 1, 80, 2),
    ("k3s1", 64, 64, 3, 1, 80, 2),   ("k3s1", 32, 32, 3, 1, 40, 4),
    ("k3s1", 32, 64, 3, 1, 40, 2),   ("k3s1", 64, 32, 3, 1, 40, 2),
    ("k3s1", 64, 64, 3, 1, 40, 1),   ("k3s1", 128, 64, 3, 1, 40, 1),
    ("k3s1", 64, 64, 3, 1, 20, 9),   ("k3s1", 256, 64, 3, 1, 20, 1),
    ("1x1", 32, 32, 1, 1, 160, 1),   ("1x1", 48, 64, 1, 1, 160, 1),
    ("1x1", 64, 64, 1, 1, 80, 2),    ("1x1", 96, 64, 1, 1, 80, 1),
    ("1x1", 96, 128, 1, 1, 80, 1),   ("1x1", 64, 32, 1, 1, 40, 2),
    ("1x1", 64, 64, 1, 1, 40, 2),    ("1x1", 128, 128, 1, 1, 40, 1),
    ("1x1", 192, 128, 1, 1, 40, 4),  ("1x1", 384, 128, 1, 1, 40, 1),
    ("1x1", 64, 64, 1, 1, 20, 1),    ("1x1", 128, 64, 1, 1, 20, 4),
    ("1x1", 128, 128, 1, 1, 20, 3),  ("1x1", 128, 256, 1, 1, 20, 2),
    ("1x1", 256, 128, 1, 1, 20, 2),  ("1x1", 256, 256, 1, 1, 20, 3),
    ("1x1", 384, 256, 1, 1, 20, 3),  ("1x1", 512, 256, 1, 1, 20, 1),
];

// Spec 3, plus=true, max_channels=768. Count fused rep blocks and downsampling
// convs before the calibration policy selects any layers to keep in f32.
#[rustfmt::skip]
const SMALL_3X3: &[Shape] = &[
    ("k3s2", 32, 64, 3, 2, 320, 1),    ("k3s2", 64, 128, 3, 2, 160, 1),
    ("k3s2", 256, 256, 3, 2, 80, 1),   ("k3s2", 256, 384, 3, 2, 40, 1),
    ("k3s2", 128, 128, 3, 2, 80, 1),   ("k3s2", 256, 256, 3, 2, 40, 1),
    ("k3s1", 32, 32, 3, 1, 160, 1),    ("k3s1", 64, 64, 3, 1, 80, 5),
    ("k3s1", 128, 128, 3, 1, 40, 5),   ("k3s1", 192, 192, 3, 1, 20, 6),
];

const ROUNDS: usize = 3;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn time(budget: Duration, mut f: impl FnMut()) -> f64 {
    (0..3).for_each(|_| f());
    let (mut t, start) = (Vec::new(), Instant::now());
    while t.len() < 7 || start.elapsed() < budget {
        let s = Instant::now();
        f();
        t.push(s.elapsed().as_secs_f64());
    }
    median(t)
}

fn main() {
    folo_core::cpu::in_pool(run);
}

fn run() {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));
    let (model, shapes, filter) = match filter.as_deref() {
        Some("folo2-s-3x3") => ("folo2-s Plus 3×3", SMALL_3X3, None),
        f => ("folo-n", SHAPES, f),
    };
    let budget = Duration::from_millis(
        std::env::var("FOLO_BENCH_BUDGET_MS").ok().and_then(|s| s.parse().ok()).unwrap_or(100),
    );
    let silu = std::env::var("Q8_BENCH_ACT").map_or(true, |v| v != "none");
    println!(
        "q8_infer: {model} convs, {} threads, {}, int8 {} vs f32, medians of {ROUNDS} alternated rounds",
        rayon::current_num_threads(),
        if silu { "SiLU" } else { "identity" },
        q8::kernel_name()
    );
    println!("{:<6} {:>24} {:>6} {:>9} {:>9} {:>7}", "group", "shape", "calls", "f32 ms", "int8 ms", "ratio");
    let (_g, mut rng, (mut tf, mut tq)) = (no_grad(), Rng::seed(3), (0.0, 0.0));
    let (gin, gout) = (Grid::from_range(-0.3, 4.0), Grid::from_range(-0.3, 6.0));
    for &(group, c, o, k, s, hw, calls) in shapes {
        let shape = format!("{c}->{o} k{k} s{s} {hw}x{hw}");
        if filter.is_some_and(|f| f != group && !shape.starts_with(f)) {
            continue;
        }
        let (x, w, b) = (
            Tensor::randn([1, c, hw, hw], 0.0, 1.0, &mut rng),
            Tensor::randn([o, c, k, k], 0.0, 0.1, &mut rng),
            Tensor::randn([o], 0.0, 0.1, &mut rng),
        );
        let p = Conv2dParams { stride: [s, s], padding: [k / 2, k / 2], dilation: [1, 1], groups: 1 };
        let mut xq = q8::alloc(1, c, hw * hw);
        q8::quantize(&x.to_vec::<f32>().unwrap(), 1, c, hw * hw, gin, &mut xq);
        let cv = QConv::new(
            &w.to_vec::<f32>().unwrap(),
            &b.to_vec::<f32>().unwrap(),
            (o, c, k),
            s,
            k / 2,
            silu,
            &vec![gin; c],
        );
        let (oh, ow) = cv.out_hw(hw, hw);
        let mut out = q8::alloc(1, o, oh * ow);
        let view = C4 { data: &xq, offset: 0, img_stride: c / 4 * hw * hw, c, zero: gin.zero };
        let (mut f, mut q) = (Vec::new(), Vec::new());
        for _ in 0..ROUNDS {
            f.push(time(budget, || {
                std::hint::black_box(x.conv2d_act(&w, Some(&b), &p, silu.then_some(UnaryOp::Silu)).unwrap());
            }));
            q.push(time(budget, || {
                q8::conv(&[view], 1, hw, hw, &cv, None, QOut::U8 { data: &mut out, grid: gout });
                std::hint::black_box(&out);
            }));
        }
        let (f, q) = (median(f), median(q));
        (tf, tq) = (tf + f * calls as f64, tq + q * calls as f64);
        println!("{group:<6} {shape:>24} {calls:>6} {:>9.3} {:>9.3} {:>7.2}", f * 1e3, q * 1e3, f / q);
    }
    println!("all, weighted by calls: f32 {:.3} ms, int8 {:.3} ms, ratio {:.2}", tf * 1e3, tq * 1e3, tf / tq);
}
