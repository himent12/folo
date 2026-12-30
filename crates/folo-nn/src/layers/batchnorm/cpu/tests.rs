//! Tests of the plane kernels: bits against the scalar formulas, the accuracy of the statistics, and scheduling.

use folo_core::Tensor;
use folo_core::rng::Rng;
use rayon::prelude::*;

use super::kernels::*;
use super::train_cpu;
use crate::layers::batchnorm::BN_EPS;

fn vals(n: usize, mean: f32, std: f32, seed: u64) -> Vec<f32> {
    Tensor::randn([n], mean, std, &mut Rng::seed(seed)).to_vec::<f32>().unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// The vector SiLU and its gradient on every `stride`-th `f32` bit pattern.
fn silu_bits_match(stride: usize) {
    let id = ChParams { m: 0.0, i: 1.0, s: 1.0, b: 0.0, k: 1.0 };
    const BLOCK: u64 = 4096;
    (0..(1u64 << 32) / stride as u64 / BLOCK).into_par_iter().for_each(|b| {
        let x: Vec<f32> =
            (b * BLOCK..(b + 1) * BLOCK).map(|i| f32::from_bits((i * stride as u64) as u32)).collect();
        let (mut y, mut d, g) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![1.0; x.len()]);
        normalize::<ACT_SILU>(&mut y, &x, id);
        backward_sums::<ACT_SILU>(&mut d, &g, &x, id);
        for ((&x, &y), &d) in x.iter().zip(&y).zip(&d) {
            // The affine step turns -0.0 into 0.0 and leaves everything else alone.
            let (wy, wd) = (folo_core::cpu::silu(x + 0.0), folo_core::cpu::silu_backward(x + 0.0, 1.0));
            let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            assert!(same(y, wy) && same(d, wd), "x {x:e}: y {y:e} vs {wy:e}, slope {d:e} vs {wd:e}");
        }
    });
}

#[test]
fn vector_silu_is_bitwise_the_scalar_one() {
    silu_bits_match(1009);
}

#[test]
#[ignore = "every f32: a few seconds on many cores, minutes on one; run after changing the vector SiLU"]
fn vector_silu_is_bitwise_the_scalar_one_for_every_f32() {
    silu_bits_match(1);
}

/// Mean and variance by the textbook two passes, with compensated `f64` sums.
fn exact_moments(p: &[f32]) -> (f64, f64) {
    let sum = |f: &dyn Fn(f64) -> f64| {
        let (mut s, mut c) = (0f64, 0f64);
        for &v in p {
            let v = f(v as f64);
            let t = s + v;
            c += if s.abs() >= v.abs() { (s - t) + v } else { (v - t) + s };
            s = t;
        }
        s + c
    };
    let mean = sum(&|v| v) / p.len() as f64;
    (mean, sum(&|v| (v - mean) * (v - mean)))
}

#[test]
fn plane_statistics_stay_accurate_at_any_offset() {
    for n in [1usize, 2, 7, 8, 15, 17, 100, 255, 257, 400, 6400, 25_600] {
        for (offset, std) in
            [(0.0, 1.0), (3.0, 1.0), (40.0, 1.0), (300.0, 1.0), (1e5, 1.0), (1e7, 2.0), (-5e3, 1e-2)]
        {
            let p = vals(n, offset, std, n as u64);
            let (sum, m) = plane_stats(&p);
            let (mean, m2) = exact_moments(&p);
            assert!((sum / n as f64 - mean).abs() <= 1e-12 * mean.abs().max(1e-3), "n {n} offset {offset}");
            assert_eq!(m.n, n as f64);
            assert!(m2 == m.m2 || (m.m2 - m2).abs() <= 2e-9 * m2, "n {n} at {offset}: {} vs {m2}", m.m2);
        }
        // Constant planes have no variance at all, wherever they sit.
        for v in [0.0f32, 0.1, -7.3, 1e6] {
            let m = plane_stats(&vec![v; n]).1;
            assert!(m.m2 <= 1e-24 * (v as f64).powi(2) * n as f64, "constant {v}, n {n}: {}", m.m2);
        }
    }
    let mut outlier = vec![0.1f32; 6400];
    outlier[17] = 1e6;
    let (got, want) = (plane_stats(&outlier).1.m2, exact_moments(&outlier).1);
    assert!((got - want).abs() <= 2e-9 * want);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in [0, 33, 99] {
            let mut p = vals(100, 0.0, 1.0, 5);
            p[at] = bad;
            let (sum, m) = plane_stats(&p);
            assert!(!sum.is_finite() && m.m2.is_nan(), "{bad} at {at}");
        }
    }
}

/// The layer's arithmetic value by value, as documented: eight-lane `f64` sums of `x`, squared deviations from
/// block means, `f32` normalisation without FMA, four-lane `f64` backward sums. Returns `y`, `dx`, `dγ`, `dβ`.
fn reference(act: u8, dims: [usize; 4], x: &[f32], g: &[f32], gamma: &[f32], beta: &[f32]) -> [Vec<f32>; 4] {
    let ([nb, c, h, w], mut out) = (dims, [vec![0.0; x.len()], vec![0.0; x.len()], vec![], vec![]]);
    let (hw, n) = (h * w, (nb * h * w) as f64);
    let lanes = |v: &mut dyn Iterator<Item = f64>, len: usize, lanes: usize| {
        let (mut acc, mut tail) = (vec![0f64; lanes], vec![]);
        for (i, v) in v.enumerate() {
            if i < len / lanes * lanes { acc[i % lanes] += v } else { tail.push(v) }
        }
        (acc, tail)
    };
    for ch in 0..c {
        let planes: Vec<_> = (0..nb).map(|b| (b * c + ch) * hw..(b * c + ch + 1) * hw).collect();
        let (mut sum, mut mom) = (0f64, Moments::default());
        for r in &planes {
            let (acc, tail) = lanes(&mut x[r.clone()].iter().map(|&v| v as f64), hw, 8);
            sum += acc.iter().sum::<f64>() + tail.iter().sum::<f64>();
            let (mean, m2) = exact_moments(&x[r.clone()]);
            mom = Moments::merge(mom, Moments { n: hw as f64, mean, m2 });
        }
        let i = (1.0 / (mom.m2 / n + BN_EPS).sqrt()) as f32;
        let (m, s, k) = ((sum / n) as f32, i * gamma[ch], gamma[ch] * i / n as f32);
        let z = |j: usize| (x[j] - m) * s + beta[ch];
        let d = |j: usize| match act {
            ACT_SILU => folo_core::cpu::silu_backward(z(j), g[j]),
            ACT_RELU => {
                if z(j) > 0.0 {
                    g[j]
                } else {
                    0.0
                }
            }
            _ => g[j],
        };
        let xh = |j: usize| (x[j] - m) * i;
        let (mut s0, mut s1) = (0f64, 0f64);
        for r in &planes {
            let total = |f: &dyn Fn(usize) -> f64| {
                let (acc, tail) = lanes(&mut r.clone().map(f), hw, 4);
                tail.iter().fold(acc.iter().sum::<f64>(), |t, v| t + v)
            };
            s0 += total(&|j| d(j) as f64);
            s1 += total(&|j| d(j) as f64 * xh(j) as f64);
        }
        for j in planes.into_iter().flatten() {
            out[0][j] = match act {
                ACT_SILU => folo_core::cpu::silu(z(j)),
                ACT_RELU => z(j).max(0.0),
                _ => z(j),
            };
            out[1][j] = k * (n as f32 * d(j) - s0 as f32 - xh(j) * s1 as f32);
        }
        out[2].push(s1 as f32);
        out[3].push(s0 as f32);
    }
    out
}

fn layer(act: u8, x: &Tensor, g: &Tensor, gamma: &Tensor, beta: &Tensor) -> [Vec<f32>; 4] {
    let y = match act {
        ACT_SILU => train_cpu::<ACT_SILU>(x, gamma, beta, BN_EPS).unwrap().0,
        ACT_RELU => train_cpu::<ACT_RELU>(x, gamma, beta, BN_EPS).unwrap().0,
        _ => train_cpu::<ACT_NONE>(x, gamma, beta, BN_EPS).unwrap().0,
    };
    let gr = y.backward_with(g).unwrap();
    let grad = |t: &Tensor| gr.get(t).unwrap().to_vec::<f32>().unwrap();
    [y.to_vec::<f32>().unwrap(), grad(x), grad(gamma), grad(beta)]
}

/// The bits do not depend on vector width, thread count or schedule, and are those of the scalar formulas.
#[test]
fn layer_reproduces_the_reference_bits_on_any_thread_count() {
    let pools = [1, 3, 8].map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
    // Channels in parallel, images in parallel, one thread below the size threshold, tails of every kind.
    for dims in
        [[2, 64, 19, 17], [4, 2, 96, 97], [3, 5, 7, 5], [2, 40, 20, 20], [5, 3, 1, 1], [1, 130, 11, 13]]
    {
        let (c, n) = (dims[1], dims.iter().product());
        let raw = [vals(n, 0.4, 1.3, 1), vals(n, 0.0, 0.02, 2), vals(c, 1.0, 0.2, 3), vals(c, 0.0, 0.3, 4)];
        let t = |i: usize, d: &[usize]| Tensor::from_vec(raw[i].clone(), d).unwrap();
        let (x, g) = (t(0, &dims).requires_grad_(), t(1, &dims));
        let (gamma, beta) = (t(2, &[c]).requires_grad_(), t(3, &[c]).requires_grad_());
        for act in [ACT_NONE, ACT_SILU, ACT_RELU] {
            let want = reference(act, dims, &raw[0], &raw[1], &raw[2], &raw[3]);
            for pool in &pools {
                let got = pool.install(|| layer(act, &x, &g, &gamma, &beta));
                for (what, (a, b)) in ["y", "dx", "dgamma", "dbeta"].iter().zip(got.iter().zip(&want)) {
                    let threads = pool.current_num_threads();
                    assert!(bits(a) == bits(b), "{what} {dims:?} act {act} on {threads} threads");
                }
            }
        }
    }
}

#[test]
fn a_non_finite_value_spoils_only_its_channel() {
    let dims = [2usize, 3, 9, 7];
    let one = |v: f32| Tensor::full([3], v).requires_grad_();
    let (gamma, beta) = (one(1.0), one(0.0));
    let (clean, g) = (vals(378, 0.2, 1.0, 8), Tensor::from_vec(vals(378, 0.0, 1.0, 9), dims).unwrap());
    let run = |x: &[f32], act: u8| {
        let x = Tensor::from_vec(x.to_vec(), dims).unwrap().requires_grad_();
        layer(act, &x, &g, &gamma, &beta)
    };
    for (act, bad) in [(ACT_SILU, f32::NAN), (ACT_NONE, f32::INFINITY), (ACT_SILU, f32::NEG_INFINITY)] {
        let mut x = clean.clone();
        // Image 1, channel 1, in the vector part of the plane.
        x[4 * 63 + 40] = bad;
        let (want, got) = (run(&clean, act), run(&x, act));
        for ch in 0..3 {
            for (a, b) in got[..2].iter().zip(&want[..2]) {
                for img in 0..2 {
                    let r = (img * 3 + ch) * 63..(img * 3 + ch + 1) * 63;
                    if ch == 1 {
                        assert!(a[r].iter().any(|v| v.is_nan()), "{bad} act {act}");
                    } else {
                        assert_eq!(bits(&a[r.clone()]), bits(&b[r]), "{bad} act {act} channel {ch}");
                    }
                }
            }
            assert_eq!(got[2][ch].is_nan(), ch == 1, "dgamma of channel {ch}");
        }
    }
    // Empty planes are not reachable through the layer (it needs two values per channel) but must not panic.
    let empty = train_cpu::<ACT_SILU>(&Tensor::zeros([2, 3, 0, 4]), &gamma, &beta, BN_EPS).unwrap();
    assert_eq!((empty.0.numel(), empty.1.numel()), (0, 3));
}
