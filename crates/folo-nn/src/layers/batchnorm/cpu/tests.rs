//! Tests of the plane kernels: bits against the scalar formulas, the accuracy of the statistics, and scheduling.

use folo_core::Tensor;
use folo_core::rng::Rng;

use super::kernels::*;
use super::{Plan, Planes, train_cpu};
use crate::layers::batchnorm::BN_EPS;

fn vals(n: usize, mean: f32, std: f32, seed: u64) -> Vec<f32> {
    Tensor::randn([n], mean, std, &mut Rng::seed(seed)).to_vec::<f32>().unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// The AVX2 kernels, called directly, so that no dispatch can put the portable loops in their place. The tests pass
/// without checking anything on a CPU without AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
mod vector {
    use rayon::prelude::*;

    use super::super::avx2;
    use super::*;

    fn detected() -> bool {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }

    /// Coefficients for `z = x`, bit for bit: `b = -0.0` keeps the sign of a zero, which `b = 0.0` would lose.
    const ID: ChParams = ChParams { m: 0.0, i: 1.0, s: 1.0, b: -0.0, k: 1.0 };

    /// SiLU and its gradient at `z = x` against the scalar formulas.
    fn check_silu(x: &[f32]) {
        let (mut y, mut d, g) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![1.0; x.len()]);
        // SAFETY: every caller has checked `detected`.
        unsafe {
            avx2::normalize::<ACT_SILU>(&mut y, x, ID);
            avx2::activation_grad::<ACT_SILU>(&mut d, &g, x, ID);
        }
        for ((&x, &y), &d) in x.iter().zip(&y).zip(&d) {
            let (wy, wd) = (folo_core::cpu::silu(x), folo_core::cpu::silu_backward(x, 1.0));
            let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
            assert!(same(y, wy) && same(d, wd), "x {x:e}: y {y:e} vs {wy:e}, slope {d:e} vs {wd:e}");
        }
    }

    /// [`check_silu`] on every `stride`-th `f32` bit pattern.
    fn silu_bits_match(stride: usize) {
        if !detected() {
            return;
        }
        const BLOCK: u64 = 4096;
        (0..(1u64 << 32) / stride as u64 / BLOCK).into_par_iter().for_each(|b| {
            let bits = (b * BLOCK..(b + 1) * BLOCK).map(|i| (i * stride as u64) as u32);
            check_silu(&bits.map(f32::from_bits).collect::<Vec<_>>());
        });
    }

    #[test]
    fn silu_is_bitwise_the_scalar_one() {
        silu_bits_match(1009);
    }

    #[test]
    #[ignore = "every f32: a few seconds on many cores, minutes on one; run after changing the vector SiLU"]
    fn silu_is_bitwise_the_scalar_one_for_every_f32() {
        silu_bits_match(1);
    }

    /// Signed zeros, subnormals, the ends of the exponential's range and non-finite values, in whole steps of 32
    /// values and in padded tails.
    #[test]
    fn activations_keep_the_scalar_bits_at_special_values() {
        if !detected() {
            return;
        }
        let tiny = f32::from_bits(1);
        let half =
            [0.0, tiny, f32::MIN_POSITIVE, 1.0, 87.3, 88.8, 103.9, 104.0, 104.1, f32::MAX, f32::INFINITY];
        let special: Vec<f32> = half.iter().flat_map(|&v| [-v, v]).chain([f32::NAN]).collect();
        let g: Vec<f32> = (0..64).map(|i| if i % 3 == 0 { -0.0 } else { i as f32 - 20.0 }).collect();
        for len in [1, 7, special.len(), 32, 45, 64] {
            let x: Vec<f32> = special.iter().copied().cycle().take(len).collect();
            check_silu(&x);
            let (mut y, mut d) = (vec![1.0; len], vec![1.0; len]);
            let relu = |z: f32, v: f32| if z > 0.0 { v } else { 0.0 };
            // SAFETY: AVX2 and FMA were detected above.
            unsafe {
                avx2::normalize::<ACT_RELU>(&mut y, &x, ID);
                avx2::activation_grad::<ACT_RELU>(&mut d, &g[..len], &x, ID);
            }
            assert_eq!(
                bits(&y),
                bits(&x.iter().map(|&x| relu(x, x)).collect::<Vec<_>>()),
                "relu, {len} values"
            );
            let want: Vec<f32> = x.iter().zip(&g).map(|(&x, &g)| relu(x, g)).collect();
            assert_eq!(bits(&d), bits(&want), "relu gradient, {len} values");
            // SAFETY: as above.
            unsafe { avx2::normalize::<ACT_NONE>(&mut y, &x, ID) };
            assert!(
                y.iter().zip(&x).all(|(a, b)| a.to_bits() == b.to_bits() || b.is_nan()),
                "z = x must hold"
            );
        }
        assert_eq!((special[0].to_bits(), folo_core::cpu::silu(-0.0).to_bits()), (1 << 31, 1 << 31));
    }
}

/// Dimensions whose product wraps must be refused: a wrapped length matches a short buffer, and the planes would then
/// lie outside it. `1 << (BITS / 2)` squared is 0 in `usize`, as `65536²` is on wasm32.
#[test]
fn plans_refuse_dimensions_that_overflow() {
    let big = 1usize << (usize::BITS / 2);
    for dims in [
        [big, big, 1, 1],
        [big, 1, big, 1],
        [1, big, 1, big],
        [1, 1, big, big],
        [2, big, big / 2, 1],
        // The product is a small number after wrapping, not 0.
        [usize::MAX, usize::MAX, 1, 2],
        // No element, but the plane index would wrap.
        [big, big, 0, 1],
    ] {
        assert!(Plan::new(dims).is_none(), "{dims:?}");
    }
    let plan = Plan::new([2, 3, 4, 5]).unwrap();
    assert_eq!((plan.len, plan.range(1, 2)), (120, 100..120));
    assert_eq!(Plan::new([2, 3, 0, 5]).unwrap().len, 0);
    assert_eq!(Plan::new([1, 1, 1, usize::MAX]).unwrap().len, usize::MAX);
    assert!(std::panic::catch_unwind(|| Planes::new(&mut [0.0; 119], plan).plan.len).is_err());

    // Through the kernel: one stored value, viewed as more elements than `usize` counts.
    let one = Tensor::zeros([1, 1, 1, 1]);
    let huge = one.expand([big, big, 1, 1]).unwrap();
    let (gamma, beta) = (Tensor::ones([1]), Tensor::zeros([1]));
    let err = train_cpu::<ACT_SILU>(&huge, &gamma, &beta, BN_EPS).unwrap_err().to_string();
    assert!(err.contains("too many elements"), "{err}");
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
