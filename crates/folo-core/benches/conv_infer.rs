//! Per-core conv2d throughput on the folo-n inference convs (640×640, batch 1, fused bias + SiLU):
//! `cargo bench -p folo-core --bench conv_infer`.
//!
//! `RAYON_NUM_THREADS` sets the pool; `FOLO_BENCH_BUDGET_MS` (default 150) the time per shape; an argument filters
//! shapes by group name (`stem`, `k3s1`, `k3s2`, `1x1`, `dw`). Pass `small` for Small's six stride-two layers
//! or `repair` for Nano's down2 with sparse direct tile recovery.
//! Pass `pw-n`, `pw-s` or `pw-v2` for pointwise SiLU layers and bias-only output heads of folo-n, folo-s
//! or folo2-n, including channel concatenations.
//! Pass `flow` for direct 3×3 convolutions in the World and Omni Nano residual blocks.
//! This comparison uses 21 fixed pairs per shape and ignores `FOLO_BENCH_BUDGET_MS`.

use folo_core::rng::Rng;
use folo_core::{Conv2dParams, Tensor, UnaryOp, no_grad};

mod common;

/// `(group, c_in, c_out, k, stride, input h = w, groups, calls per forward)`.
type Shape = (&'static str, usize, usize, usize, usize, usize, usize, usize);

#[rustfmt::skip]
const SHAPES: &[Shape] = &[
    ("stem", 3, 16, 3, 2, 640, 1, 1),     ("k3s2", 16, 32, 3, 2, 320, 1, 1),
    ("k3s2", 64, 64, 3, 2, 160, 1, 1),    ("k3s2", 128, 128, 3, 2, 80, 1, 1),
    ("k3s2", 64, 64, 3, 2, 80, 1, 1),     ("k3s2", 128, 256, 3, 2, 40, 1, 1),
    ("k3s2", 128, 128, 3, 2, 40, 1, 1),   ("k3s1", 8, 16, 3, 1, 160, 1, 1),
    ("k3s1", 16, 8, 3, 1, 160, 1, 1),     ("k3s1", 16, 32, 3, 1, 80, 1, 2),
    ("k3s1", 32, 16, 3, 1, 80, 1, 2),     ("k3s1", 64, 64, 3, 1, 80, 1, 2),
    ("k3s1", 32, 32, 3, 1, 40, 1, 4),     ("k3s1", 32, 64, 3, 1, 40, 1, 2),
    ("k3s1", 64, 32, 3, 1, 40, 1, 2),     ("k3s1", 64, 64, 3, 1, 40, 1, 1),
    ("k3s1", 128, 64, 3, 1, 40, 1, 1),    ("k3s1", 64, 64, 3, 1, 20, 1, 9),
    ("k3s1", 256, 64, 3, 1, 20, 1, 1),    ("1x1", 32, 32, 1, 1, 160, 1, 1),
    ("1x1", 48, 64, 1, 1, 160, 1, 1),     ("1x1", 64, 64, 1, 1, 80, 1, 2),
    ("1x1", 64, 80, 1, 1, 80, 1, 1),      ("1x1", 80, 80, 1, 1, 80, 1, 2),
    ("1x1", 96, 64, 1, 1, 80, 1, 1),      ("1x1", 96, 128, 1, 1, 80, 1, 1),
    ("1x1", 256, 64, 1, 1, 80, 1, 1),     ("1x1", 64, 32, 1, 1, 40, 1, 2),
    ("1x1", 64, 64, 1, 1, 40, 1, 2),      ("1x1", 80, 80, 1, 1, 40, 1, 2),
    ("1x1", 128, 80, 1, 1, 40, 1, 1),     ("1x1", 128, 128, 1, 1, 40, 1, 1),
    ("1x1", 192, 128, 1, 1, 40, 1, 4),    ("1x1", 384, 128, 1, 1, 40, 1, 1),
    ("1x1", 64, 64, 1, 1, 20, 1, 1),      ("1x1", 80, 80, 1, 1, 20, 1, 2),
    ("1x1", 128, 64, 1, 1, 20, 1, 4),     ("1x1", 128, 128, 1, 1, 20, 1, 3),
    ("1x1", 128, 256, 1, 1, 20, 1, 2),    ("1x1", 256, 80, 1, 1, 20, 1, 1),
    ("1x1", 256, 128, 1, 1, 20, 1, 2),    ("1x1", 256, 256, 1, 1, 20, 1, 3),
    ("1x1", 384, 256, 1, 1, 20, 1, 3),    ("1x1", 512, 256, 1, 1, 20, 1, 1),
    ("dw", 64, 64, 3, 1, 80, 64, 1),      ("dw", 80, 80, 3, 1, 80, 80, 1),
    ("dw", 80, 80, 3, 1, 40, 80, 1),      ("dw", 128, 128, 3, 1, 40, 128, 1),
    ("dw", 80, 80, 3, 1, 20, 80, 1),      ("dw", 128, 128, 3, 1, 20, 128, 1),
    ("dw", 256, 256, 3, 1, 20, 256, 1),
];

#[rustfmt::skip]
const SMALL: &[Shape] = &[
    ("small", 32, 64, 3, 2, 320, 1, 1),   ("small", 64, 128, 3, 2, 160, 1, 1),
    ("small", 128, 256, 3, 2, 80, 1, 1),  ("small", 256, 384, 3, 2, 40, 1, 1),
    ("small", 128, 128, 3, 2, 80, 1, 1),  ("small", 256, 256, 3, 2, 40, 1, 1),
];

// (group, input parts, output channels, spatial side, calls) for the ordinary 1×1 + SiLU
// projections at 640 px, excluding the dedicated pyramid kernels. C3k2, FoloBlock and
// the bottom-up neck read independent NCHW pieces without copying the concatenation.
type Pointwise = (&'static str, &'static [usize], usize, usize, usize);
#[rustfmt::skip]
const POINTWISE: &[Pointwise] = &[
    ("pw-n", &[32], 32, 160, 1),             ("pw-n", &[32, 16], 64, 160, 1),
    ("pw-n", &[64], 64, 80, 1),              ("pw-n", &[64, 32], 128, 80, 1),
    ("pw-n", &[64, 32], 64, 80, 1),          ("pw-n", &[64], 80, 80, 1),
    ("pw-n", &[80], 80, 80, 1),              ("pw-n", &[128], 128, 40, 1),
    ("pw-n", &[64], 32, 40, 2),              ("pw-n", &[32, 32], 64, 40, 1),
    ("pw-n", &[128, 64], 128, 40, 3),        ("pw-n", &[64, 128], 128, 40, 1),
    ("pw-n", &[128], 80, 40, 1),             ("pw-n", &[80], 80, 40, 1),
    ("pw-n", &[256], 256, 20, 2),            ("pw-n", &[128, 128], 256, 20, 1),
    ("pw-n", &[128], 64, 20, 4),             ("pw-n", &[64, 64], 128, 20, 2),
    ("pw-n", &[256, 128], 256, 20, 2),       ("pw-n", &[128, 256], 256, 20, 1),
    ("pw-n", &[256], 128, 20, 1),            ("pw-n", &[128, 128, 128, 128], 256, 20, 1),
    ("pw-n", &[128], 256, 20, 1),            ("pw-n", &[256], 80, 20, 1),
    ("pw-n", &[80], 80, 20, 1),
    ("pw-s", &[64], 64, 160, 1),             ("pw-s", &[64, 32], 128, 160, 1),
    ("pw-s", &[128], 128, 80, 3),            ("pw-s", &[128, 64], 256, 80, 1),
    ("pw-s", &[128, 64], 128, 80, 1),        ("pw-s", &[256], 256, 40, 1),
    ("pw-s", &[128], 64, 40, 2),             ("pw-s", &[64, 64], 128, 40, 1),
    ("pw-s", &[256, 128], 256, 40, 3),       ("pw-s", &[512, 256], 256, 40, 1),
    ("pw-s", &[128, 256], 256, 40, 1),       ("pw-s", &[256], 128, 40, 1),
    ("pw-s", &[128], 128, 40, 1),
    ("pw-s", &[512], 512, 20, 2),            ("pw-s", &[256, 256], 512, 20, 1),
    ("pw-s", &[256], 128, 20, 4),            ("pw-s", &[128, 128], 256, 20, 2),
    ("pw-s", &[512, 256], 512, 20, 2),       ("pw-s", &[256, 512], 512, 20, 1),
    ("pw-s", &[512], 256, 20, 1),            ("pw-s", &[256, 256, 256, 256], 512, 20, 1),
    ("pw-s", &[256], 512, 20, 1),            ("pw-s", &[512], 128, 20, 1),
    ("pw-s", &[128], 128, 20, 1),
    ("pw-v2", &[32], 32, 160, 1),            ("pw-v2", &[32, 16], 32, 160, 1),
    ("pw-v2", &[64], 64, 80, 1),             ("pw-v2", &[64, 32], 128, 80, 1),
    ("pw-v2", &[128], 32, 80, 1),            ("pw-v2", &[128, 128, 32], 64, 80, 1),
    ("pw-v2", &[64, 32], 64, 80, 1),         ("pw-v2", &[128], 128, 40, 1),
    ("pw-v2", &[128, 64], 128, 40, 3),       ("pw-v2", &[192, 128], 128, 40, 1),
    ("pw-v2", &[64, 128], 128, 40, 1),       ("pw-v2", &[128], 64, 40, 1),
    ("pw-v2", &[192], 192, 20, 1),           ("pw-v2", &[192, 96, 96], 192, 20, 1),
    ("pw-v2", &[192], 96, 20, 1),            ("pw-v2", &[96, 96, 96, 96], 192, 20, 1),
    ("pw-v2", &[128, 192], 192, 20, 1),      ("pw-v2", &[192, 96], 192, 20, 1),
    ("pw-v2", &[192], 64, 20, 1),
];

fn main() {
    folo_core::cpu::in_pool(run);
}

fn run() {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-'));
    if filter.as_deref() == Some("flow") {
        return flow().unwrap();
    }
    let budget = common::budget(150);
    let threads = rayon::current_num_threads();
    // Box and class branch widths for 80 classes and 16 DFL bins.
    let (name, shapes, heads): (_, &[Shape], _) = match filter.as_deref() {
        Some("small") => ("folo-s", SMALL, None),
        Some("repair") => ("folo-n", &[("repair", 16, 32, 3, 2, 320, 1, 1)], None),
        Some("pw-n") => ("folo-n", &[][..], Some(("pw-n", 64, 80))),
        Some("pw-s") => ("folo-s", &[][..], Some(("pw-s", 64, 128))),
        Some("pw-v2") => ("folo2-n", &[][..], Some(("pw-v2", 32, 64))),
        _ => ("folo-n", SHAPES, None),
    };
    let extra = if heads.is_some() { " and bias-only heads" } else { "" };
    println!("conv_infer: {name} inference convs, {threads} threads, fused bias + SiLU{extra}, medians");
    println!(
        "{:<6} {:>28} {:>6} {:>9} {:>9} {:>10} {:>9}",
        "group", "shape", "calls", "ms", "GF/s", "GF/s/thr", "min ms"
    );
    let (_g, mut rng, mut groups) = (no_grad(), Rng::seed(3), Vec::<(&str, f64, f64, f64)>::new());
    let mut cases: Vec<_> = shapes.iter().map(|&shape| (shape, None, false)).collect();
    if let Some((group, box_c, cls_c)) = heads {
        for &(_, parts, o, hw, calls) in POINTWISE.iter().filter(|row| row.0 == group) {
            cases.push(((group, parts.iter().sum(), o, 1, 1, hw, 1, calls), Some(parts), false));
        }
        for hw in [80, 40, 20] {
            for (c, o) in [(box_c, 64), (cls_c, 80)] {
                cases.push(((group, c, o, 1, 1, hw, 1, 1), None, true));
            }
        }
    }
    for ((group, c, o, k, s, hw, gr, calls), parts, head) in cases {
        if filter.as_ref().is_some_and(|f| f != group) {
            continue;
        }
        let inputs: Vec<_> = parts
            .unwrap_or(&[c])
            .iter()
            .map(|&channels| Tensor::randn([1, channels, hw, hw], 0.0, 1.0, &mut rng))
            .collect();
        let xs: Vec<_> = inputs.iter().collect();
        let w = Tensor::randn([o, c / gr, k, k], 0.0, 0.1, &mut rng);
        let b = Tensor::randn([o], 0.0, 0.1, &mut rng);
        if group == "repair" {
            // A coherent center product of 16 × 5 exceeds the per-tile cutoff
            // (~59). One in ten tiles in one output channel is 1/320 of the
            // grid, below the 1/64 fallback threshold.
            xs[0]
                .update_f32(|data| {
                    for plane in data.chunks_exact_mut(hw * hw) {
                        for tile in (0..hw * hw / 16).step_by(10) {
                            plane[4 * (tile / (hw / 4) * hw + tile % (hw / 4))] = 5.;
                        }
                    }
                })
                .unwrap();
            w.update_f32(|data| {
                for kernel in data[..c * 9].as_chunks_mut::<9>().0 {
                    kernel[4] = 1.;
                }
            })
            .unwrap();
        }
        let p = Conv2dParams { stride: [s, s], padding: [k / 2, k / 2], dilation: [1, 1], groups: gr };
        let oh = (hw + 2 * (k / 2) - k) / s + 1;
        let flops = 2.0 * (o * oh * oh * (c / gr) * k * k) as f64;
        let (t, tmin) = common::median_and_min(budget, || {
            let y = if head {
                xs[0].conv2d_with(&w, Some(&b), &p)
            } else if xs.len() == 1 {
                xs[0].conv2d_act(&w, Some(&b), &p, Some(UnaryOp::Silu))
            } else {
                Tensor::conv2d_act_cat(&xs, &w, Some(&b), &p, Some(UnaryOp::Silu))
            };
            std::hint::black_box(y.unwrap());
        });
        let gfs = flops / t / 1e9;
        let shape = if head {
            format!("{c}->{o} bias {hw}x{hw}")
        } else if let Some(parts) = parts {
            let channels = parts.iter().map(usize::to_string).collect::<Vec<_>>().join("+");
            format!("{channels}->{o} {hw}x{hw}")
        } else {
            format!("{c}->{o} k{k} s{s} {hw}x{hw}{}", if gr > 1 { " dw" } else { "" })
        };
        println!(
            "{group:<6} {shape:>28} {calls:>6} {:>9.3} {gfs:>9.1} {:>10.1} {:>9.3}",
            t * 1e3,
            gfs / threads as f64,
            tmin * 1e3
        );
        let cf = calls as f64;
        match groups.iter_mut().find(|g| g.0 == group) {
            Some(g) => (g.1, g.2, g.3) = (g.1 + t * cf, g.2 + flops * cf, g.3 + tmin * cf),
            None => groups.push((group, t * cf, flops * cf, tmin * cf)),
        }
    }
    println!("\nper forward (weighted by calls):");
    let (mut tt, mut tf, mut tm) = (0.0, 0.0, 0.0);
    let print_sum = |g: &str, t: f64, f: f64, m: f64, extra: &str| {
        let gfs = f / t / 1e9;
        println!(
            "{g:<6} {:>9.3} ms {gfs:>9.1} GF/s {:>8.1} GF/s/thr   fastest calls {:>9.3} ms {:>8.1} GF/s/thr{extra}",
            t * 1e3,
            gfs / threads as f64,
            m * 1e3,
            f / m / 1e9 / threads as f64
        );
    };
    for &(g, t, f, m) in &groups {
        print_sum(g, t, f, m, "");
        (tt, tf, tm) = (tt + t, tf + f, tm + m);
    }
    print_sum("all", tt, tf, tm, &format!(" ({:.2} GFLOP)", tf / 1e9));
}

// A full 64×64 Nano velocity evaluation visits four blocks at 8×8 and two at 16×16.
// Only the first decoder convolution at each level doubles the input channels.
fn flow() -> folo_core::Result<()> {
    let avx2 = folo_core::cpu::gemm::uses_avx2();
    let pairs = folo_core::cpu::gemm::uses_avx512();
    println!("AVX2/FMA: {avx2}, AVX-512 pairs: {pairs}");
    if !avx2 || pairs {
        println!("Compact panels unavailable. Skipping the comparison.");
        return Ok(());
    }
    let mut rng = Rng::seed(2316);
    let p = Conv2dParams { stride: [1; 2], padding: [1; 2], dilation: [1; 2], groups: 1 };
    let mut totals = [0.; 2];
    println!("{} workers, µs per call, direct vs inference", rayon::current_num_threads());
    for (side, c, o, count) in [(8, 192, 192, 7), (8, 384, 192, 1), (16, 128, 128, 3), (16, 256, 128, 1)] {
        let x = Tensor::randn([1, c, side, side], 0., 1., &mut rng);
        let w = Tensor::randn([o, c, 3, 3], 0., 0.03, &mut rng);
        let b = Tensor::randn([o], 0., 0.1, &mut rng);
        // Neither path builds a tape. Recording enabled selects the ordinary shifted rows.
        let run = |infer| {
            let _guard = if infer { no_grad() } else { folo_core::enable_grad() };
            x.conv2d_with(&w, Some(&b), &p)
        };
        common::assert_bits_eq(&run(false)?, &run(true)?, "flow")?;
        let [old, new] = common::paired_medians(21, 1, 5, 1e6, run)?;
        println!("{side}x{side} {c}->{o} ×{count}  {old:.2}  {new:.2}  {:.3}x", old / new);
        totals[0] += old * count as f64;
        totals[1] += new * count as f64;
    }
    let [old, new] = totals;
    println!("weighted layer medians  {old:.2}  {new:.2}  {:.3}x", old / new);
    Ok(())
}
