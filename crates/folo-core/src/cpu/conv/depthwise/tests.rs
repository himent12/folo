//! Depthwise kernels against the scalar loops, exact sums and finite differences.

use super::*;
use crate::Tensor;
use crate::backend::{Conv2dParams, UnaryOp};
use crate::cpu::conv::ConvPart;
use crate::cpu::conv::kernel_tests::{check_dw_vs_scalar, epi, geom, iso, visit_taps};
use crate::cpu::test_support::{assert_bits_eq, hash_data, with_threads};
use crate::rng::Rng;

#[test]
fn depthwise_k3s1_s2_and_relu_silu_match_scalar() {
    let mut rng = Rng::seed(77);
    #[rustfmt::skip]
    let cases = [
        (1, 8, [17, 19], [3, 3], 1, 1, 1), (2, 16, [40, 40], [3, 3], 1, 1, 1), (1, 8, [3, 5], [3, 3], 1, 0, 1),
        (1, 8, [33, 35], [3, 3], 2, 1, 1), (2, 12, [41, 39], [5, 5], 2, 2, 1), (1, 6, [17, 21], [3, 3], 2, 2, 2),
        (1, 8, [25, 27], [5, 5], 1, 2, 1),
    ];
    for (n, c, hw, k, s, pad, dil) in cases {
        let g = geom(n, c, hw, c, k, iso(s, pad, dil, c));
        let (x, wt, bias): (Vec<f32>, Vec<f32>, Vec<f32>) = (
            (0..n * c * hw[0] * hw[1]).map(|_| rng.normal()).collect(),
            (0..c * k[0] * k[1]).map(|_| rng.normal() * 0.3).collect(),
            (0..c).map(|_| rng.normal() * 0.2).collect(),
        );
        for act in [None, Some(UnaryOp::Relu), Some(UnaryOp::Silu)] {
            for acc in [false, true] {
                let init: Vec<f32> = (0..n * c * g.ohw()).map(|_| rng.normal() * 0.5).collect();
                check_dw_vs_scalar(&x, &wt, &g, init, acc, epi(Some(&bias), act), Some(1e-4));
            }
        }
    }
}

#[test]
fn depthwise_s2_backward_grad_check_and_nonfinite_weight() {
    let mut rng = Rng::seed(88);
    let (x, w, b, w5) = (
        Tensor::randn([2, 8, 19, 21], 0.0, 1.0, &mut rng).requires_grad_(),
        Tensor::randn([8, 1, 3, 3], 0.0, 0.4, &mut rng).requires_grad_(),
        Tensor::randn([8], 0.0, 0.2, &mut rng).requires_grad_(),
        Tensor::randn([8, 1, 5, 5], 0.0, 0.3, &mut rng).requires_grad_(),
    );
    crate::testing::grad_check(|xs| xs[0].conv2d(&xs[1], Some(&xs[2]), 2, 1, 1, 8), &[x.clone(), w, b])
        .unwrap();
    crate::testing::grad_check(|xs| xs[0].conv2d(&xs[1], None, 2, 2, 1, 8), &[x, w5]).unwrap();

    let g = geom(1, 2, [6, 6], 2, [3, 3], iso(2, 1, 1, 2));
    let mut wt = vec![0.5f32; 18];
    wt[0] = f32::INFINITY;
    check_dw_vs_scalar(&[1.0f32; 72], &wt, &g, vec![0.0; 2 * g.ohw()], false, None, None);

    let p_big = Conv2dParams {
        stride: [1, 1],
        padding: [1usize << (usize::BITS - 2), 0],
        dilation: [1usize << (usize::BITS - 1), 1],
        groups: 2,
    };
    let [oh_b, ow_b] = p_big.output_hw(3, 1, 2, 1).unwrap();
    let g_big = ConvGeom { n: 1, c: 2, h: 3, w: 1, o: 2, kh: 2, kw: 1, oh: oh_b, ow: ow_b, p: p_big };
    let mut out_big = vec![0.0; 2 * oh_b * ow_b];
    depthwise_forward(
        ConvInput { parts: &[ConvPart::contiguous(&[1.0f32; 6], 2, 3)] },
        &[f32::INFINITY, 1.0, 1.0, 1.0],
        &mut out_big,
        &g_big,
        false,
        None,
    );
    assert_eq!(out_big, vec![0.0; 2 * oh_b * ow_b]);

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        let (mut g_s2, mut x_s2) = (vec![0.0f32; 16], vec![0.0f32; 31]);
        (g_s2[0], x_s2[0], g_s2[8], x_s2[16], g_s2[9], x_s2[18]) =
            (1.0, (1u32 << 24) as f32, 1.0, -((1u32 << 24) as f32), 1.0, 0.5);
        // SAFETY: AVX2 detected above.
        let got = unsafe { avx2::dot_stride2_avx2(&g_s2, &x_s2) };
        assert_eq!(got.to_bits(), dot_scalar_strided::<2>(&g_s2, &x_s2).to_bits());
    }
}

/// `(n, c, hw, multiplier, k, params)` of planes that cut the tap kernels in every way: 8, 4, 2 and 1 vectors of
/// columns with and without a rest, rows shorter than a vector, several bands, both parities of the padding at
/// stride 2, more taps than one group of sums, and strides that take the row loops instead.
#[rustfmt::skip]
fn tap_cases() -> Vec<ConvGeom> {
    let case = |n, c, hw, mult: usize, k, stride, padding, dilation| {
        geom(n, c, hw, c * mult, k, Conv2dParams { stride, padding, dilation, groups: c })
    };
    vec![
        case(1, 2, [9, 67], 1, [5, 5], [1, 1], [2, 2], [1, 1]),    case(2, 3, [8, 123], 1, [7, 7], [1, 1], [3, 3], [1, 1]),
        case(1, 2, [7, 5], 2, [5, 5], [1, 1], [2, 2], [1, 1]),     case(1, 2, [6, 3], 1, [7, 7], [1, 1], [3, 3], [1, 1]),
        case(1, 2, [160, 161], 1, [3, 3], [1, 1], [1, 1], [1, 1]), case(1, 1, [90, 170], 1, [7, 7], [1, 1], [3, 3], [1, 1]),
        case(1, 1, [131, 150], 2, [3, 3], [2, 2], [1, 1], [1, 1]), case(1, 2, [70, 141], 1, [5, 5], [2, 2], [2, 2], [1, 1]),
        case(2, 2, [16, 33], 1, [7, 7], [2, 2], [3, 3], [1, 1]),   case(1, 2, [15, 34], 1, [3, 3], [2, 2], [0, 0], [1, 1]),
        case(1, 2, [13, 40], 1, [3, 3], [1, 1], [2, 2], [2, 2]),   case(1, 2, [14, 41], 1, [3, 5], [2, 2], [1, 3], [2, 3]),
        case(1, 2, [12, 29], 3, [4, 2], [2, 1], [1, 0], [1, 1]),   case(1, 2, [12, 30], 1, [1, 5], [1, 2], [0, 4], [1, 1]),
        case(1, 2, [20, 38], 1, [3, 3], [3, 1], [1, 1], [1, 1]),   case(1, 2, [20, 38], 1, [5, 5], [3, 3], [2, 2], [1, 1]),
        case(1, 2, [21, 39], 1, [5, 5], [4, 4], [1, 1], [1, 1]),   case(1, 2, [21, 39], 1, [3, 3], [5, 5], [1, 1], [1, 1]),
        case(1, 2, [5, 19], 1, [3, 3], [1, 1], [4, 9], [1, 1]),    case(1, 2, [5, 19], 1, [3, 3], [2, 2], [5, 8], [1, 1]),
        case(1, 2, [1, 1], 1, [3, 3], [1, 1], [1, 1], [1, 1]),     case(1, 2, [1, 8], 1, [1, 1], [1, 1], [0, 0], [1, 1]),
        // Axes shorter than the stride, and phases of the input that no tap reaches.
        case(1, 2, [9, 1], 1, [3, 3], [2, 2], [1, 1], [1, 1]),     case(1, 2, [1, 18], 2, [3, 3], [2, 2], [1, 1], [1, 1]),
        case(1, 2, [10, 2], 1, [3, 3], [3, 3], [1, 1], [1, 1]),    case(1, 2, [9, 34], 1, [1, 1], [2, 2], [0, 0], [1, 1]),
        case(1, 2, [9, 35], 2, [2, 2], [4, 4], [0, 0], [1, 1]),
        case(3, 40, [20, 20], 1, [3, 3], [2, 2], [1, 1], [1, 1]),  case(2, 30, [20, 20], 1, [5, 5], [1, 1], [2, 2], [1, 1]),
    ]
}

/// Every element of `got` is within a few roundings of the exact sum.
fn assert_near(got: &[f32], want: &[(f64, f64)], what: &str) {
    assert_eq!(got.len(), want.len());
    for (q, (&v, &(sum, abs))) in got.iter().zip(want).enumerate() {
        assert!((v as f64 - sum).abs() <= 2e-6 * abs, "{what}[{q}]: {v} vs {sum} (of {abs})");
    }
}

/// What [`depthwise_backward_input`] may find in `gx`: zeros, or anything if it says that it overwrites them.
fn unwritten_gx(g: &ConvGeom) -> Vec<f32> {
    vec![if depthwise_input_overwrites(g) { f32::NAN } else { 0.0 }; g.n * g.c * g.h * g.w]
}

/// `[out, init + out, gx, gw]` of the kernels on hashed data, after a check against the exact sums.
fn checked_results(g: &ConvGeom, seed: u32, threads: usize) -> [Vec<f32>; 4] {
    let (x, wt) = (hash_data(g.n * g.c * g.h * g.w, seed), hash_data(g.o * g.kh * g.kw, seed + 1));
    let (gy, init) = (hash_data(g.n * g.o * g.ohw(), seed + 2), hash_data(g.n * g.o * g.ohw(), seed + 3));
    let mut want = [gy.len(), gy.len(), x.len(), wt.len()].map(|len| vec![(0f64, 0f64); len]);
    want[1].iter_mut().zip(&init).for_each(|(w, &v)| *w = (v as f64, v.abs() as f64));
    visit_taps(g, |yi, xi, wi| {
        let (x, w, y) = (x[xi] as f64, wt[wi] as f64, gy[yi] as f64);
        for (sums, (at, v)) in want.iter_mut().zip([(yi, x * w), (yi, x * w), (xi, y * w), (wi, y * x)]) {
            sums[at] = (sums[at].0 + v, sums[at].1 + v.abs());
        }
    });
    let got = with_threads(threads, || {
        let input = ConvInput { parts: &[ConvPart::contiguous(&x, g.c, g.h * g.w)] };
        let (mut fresh, mut acc) = (vec![f32::NAN; gy.len()], init.clone());
        depthwise_forward(input, &wt, &mut fresh, g, false, None);
        depthwise_forward(input, &wt, &mut acc, g, true, None);
        let (mut dx, mut dw) = (unwritten_gx(g), vec![f32::NAN; wt.len()]);
        depthwise_backward_input(&gy, &wt, &mut dx, g);
        depthwise_backward_weight(&x, &gy, &mut dw, g);
        [fresh, acc, dx, dw]
    });
    for ((got, want), what) in got.iter().zip(&want).zip(["out", "added", "gx", "gw"]) {
        assert_near(got, want, &format!("{what} of {g:?}"));
    }
    got
}

#[test]
fn every_tap_geometry_matches_the_exact_sums_on_any_thread_count() {
    for (i, g) in tap_cases().iter().enumerate() {
        let seed = 900 + 10 * i as u32;
        let one = checked_results(g, seed, 1);
        for threads in [3, 8] {
            for (got, one) in checked_results(g, seed, threads).iter().zip(&one) {
                assert_bits_eq(got, one, &format!("case {i}, {threads} threads"));
            }
        }
    }
}

#[test]
fn every_small_axis_matches_the_exact_sums() {
    // Each size, kernel, stride, padding and dilation of one axis, next to a short other one: taps outside the input,
    // phases without taps, rows of one pixel.
    let mut checked = 0;
    for (size, k, stride) in (1..=9).flat_map(|n| (1..=3).flat_map(move |k| (1..=4).map(move |s| (n, k, s))))
    {
        for (pad, dil) in (0..=3).flat_map(|p| (1..=3).map(move |d| (p, d))) {
            for axis in [0, 1] {
                let pick = |v: usize, other: usize| if axis == 0 { [v, other] } else { [other, v] };
                let p = Conv2dParams {
                    stride: pick(stride, 1),
                    padding: pick(pad, 0),
                    dilation: pick(dil, 1),
                    groups: 1,
                };
                let (hw, kernel) = (pick(size, 3), pick(k, 2));
                if size + 2 * pad > dil * (k - 1) {
                    checked_results(&geom(1, 1, hw, 1, kernel, p), checked, 1);
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 2000, "{checked} geometries");
}

#[test]
fn epilogues_of_every_tap_geometry_match_the_scalar_kernel() {
    for (i, g) in tap_cases().iter().enumerate() {
        let seed = 1900 + 10 * i as u32;
        let (x, wt) = (hash_data(g.n * g.c * g.h * g.w, seed), hash_data(g.o * g.kh * g.kw, seed + 1));
        let (bias, init) = (hash_data(g.o, seed + 2), hash_data(g.n * g.o * g.ohw(), seed + 3));
        // Three in the registers and one that runs after the plane.
        for act in [None, Some(UnaryOp::Relu), Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)] {
            for acc in [false, true] {
                check_dw_vs_scalar(&x, &wt, g, init.clone(), acc, epi(Some(&bias), act), Some(2e-5));
            }
        }
    }
}

#[test]
fn non_finite_inputs_and_weights_reach_only_their_own_taps() {
    // The zeros around a plane are multiplied too: they may not make NaN of an element the infinity never touches.
    let p = |stride, padding, groups| Conv2dParams { stride, padding, dilation: [1, 1], groups };
    let cases = [
        geom(1, 2, [7, 19], 2, [5, 5], p([1, 1], [2, 2], 2)),
        // An infinite first weight here also shows a `gx` that is not cleared before the row loops add to it.
        geom(1, 2, [9, 21], 4, [3, 3], p([2, 2], [1, 1], 2)),
        geom(2, 2, [8, 20], 2, [7, 7], p([2, 2], [3, 3], 2)),
        geom(1, 2, [10, 11], 2, [3, 3], p([3, 3], [1, 1], 2)),
    ];
    let class = |v: f64| (v.is_nan(), v == f64::INFINITY, v == f64::NEG_INFINITY);
    for (i, g) in cases.iter().enumerate() {
        let len = [g.n * g.c * g.h * g.w, g.o * g.kh * g.kw, g.n * g.o * g.ohw()];
        let clean = [hash_data(len[0], 31), hash_data(len[1], 32), hash_data(len[2], 33)];
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for which in 0..3 {
                for at in [0, g.kw - 1, len[which] / 2, len[which] - 1] {
                    let mut data = clean.clone();
                    data[which][at] = bad;
                    let [x, wt, gy] = &data;
                    let (mut out, mut gx, mut gw) =
                        (vec![0f64; len[2]], vec![0f64; len[0]], vec![0f64; len[1]]);
                    visit_taps(g, |yi, xi, wi| {
                        out[yi] += x[xi] as f64 * wt[wi] as f64;
                        gx[xi] += gy[yi] as f64 * wt[wi] as f64;
                        gw[wi] += gy[yi] as f64 * x[xi] as f64;
                    });
                    let input = ConvInput { parts: &[ConvPart::contiguous(x, g.c, g.h * g.w)] };
                    let mut got = [vec![f32::NAN; len[2]], unwritten_gx(g), vec![f32::NAN; len[1]]];
                    depthwise_forward(input, wt, &mut got[0], g, false, None);
                    depthwise_backward_input(gy, wt, &mut got[1], g);
                    depthwise_backward_weight(x, gy, &mut got[2], g);
                    for ((got, want), what) in got.iter().zip([&out, &gx, &gw]).zip(["out", "gx", "gw"]) {
                        for (q, (&v, &w)) in got.iter().zip(want).enumerate() {
                            assert_eq!(
                                class(v as f64),
                                class(w),
                                "case {i} {what}[{q}]: {v} vs {w} ({bad} at {at} of operand {which})"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn gradients_of_larger_kernels_strides_and_multipliers_pass_finite_differences() {
    let mut rng = Rng::seed(91);
    // (hw, multiplier, k, stride, padding, dilation)
    let cases = [
        ([9, 13], 1, 5, 1, 2, 1),
        ([9, 13], 1, 7, 1, 3, 1),
        ([10, 17], 1, 5, 2, 2, 1),
        ([11, 18], 2, 3, 2, 1, 1),
        ([10, 14], 1, 3, 1, 2, 2),
        ([13, 14], 1, 3, 3, 1, 1),
    ];
    for (hw, mult, k, stride, pad, dil) in cases {
        let x = Tensor::randn([2, 3, hw[0], hw[1]], 0.0, 1.0, &mut rng).requires_grad_();
        let w = Tensor::randn([3 * mult, 1, k, k], 0.0, 0.3, &mut rng).requires_grad_();
        crate::testing::grad_check(|xs| xs[0].conv2d(&xs[1], None, stride, pad, dil, 3), &[x, w])
            .unwrap_or_else(|e| panic!("{hw:?} x{mult} k{k} s{stride} p{pad} d{dil}: {e}"));
    }
}

#[test]
fn input_gradient_that_overflows_on_the_way_is_added_in_row_order() {
    // The middle input gets `-a`, `a` and `3a`. That is finite from first to last output, and infinite backwards, since
    // `3a + a` is `2^128`. The row loops go from output row to output row, but from tap to tap within one: the tall
    // plane has to come out finite, and the wide one infinite as ever.
    let a = 2f32.powi(126);
    let wt = [[a, 0.0, a, 0.0, -a], [1.0, 2.0, 3.0, 4.0, 5.0]].concat();
    let gy = [1.0f32, 1.0, 3.0, 1.0, 1.0, 3.0];
    for (hw, k, stride, middle) in
        [([9, 1], [5, 1], [2, 1], 3.0 * a), ([1, 9], [1, 5], [1, 2], f32::INFINITY)]
    {
        let g = geom(1, 2, hw, 2, k, Conv2dParams { stride, padding: [0, 0], dilation: [1, 1], groups: 2 });
        let mut want = vec![0f32; 18];
        for (c, oy, ky) in (0..2).flat_map(|c| (0..g.oh).flat_map(move |y| (0..g.kh).map(move |k| (c, y, k))))
        {
            for (kx, ox) in (0..g.kw).flat_map(|k| (0..g.ow).map(move |x| (k, x))) {
                want[c * 9 + oy * stride[0] + ky + ox * stride[1] + kx] +=
                    gy[c * 3 + oy + ox] * wt[c * 5 + ky + kx];
            }
        }
        assert_eq!(want[4], middle);
        let mut gx = unwritten_gx(&g);
        depthwise_backward_input(&gy, &wt, &mut gx, &g);
        assert_eq!(gx, want, "{g:?}");
    }
}

#[test]
fn strides_too_long_to_multiply_match_the_exact_sums() {
    let far = 1usize << (usize::BITS - 3);
    for (hw, kernel, stride, padding) in [
        ([3, 4], [3, 3], [usize::MAX, 1], [0, 1]),
        ([3, 9], [2, 3], [usize::MAX, 2], [0, 1]),
        // Three output rows, of which one is inside the input.
        ([1, 4], [1, 3], [far, 1], [far, 1]),
    ] {
        let p = Conv2dParams { stride, padding, dilation: [1, 1], groups: 2 };
        checked_results(&geom(2, 2, hw, 2, kernel, p), 77, 1);
    }
}

#[test]
fn kernels_much_larger_than_the_output_take_the_row_loops() {
    // Nearly all of the 16,384 taps of each input would be padding: 65,536 products against a billion.
    let g = geom(1, 2, [256, 256], 2, [256, 256], iso(2, 0, 1, 2));
    assert_eq!([g.oh, g.ow], [1, 1]);
    assert!(!depthwise_input_overwrites(&g));
    let (wt, gy) = (hash_data(2 * 65536, 5), [2.0f32, -3.0]);
    let mut gx = vec![0.0; 2 * 65536];
    depthwise_backward_input(&gy, &wt, &mut gx, &g);
    assert!(gx.iter().zip(&wt).enumerate().all(|(i, (&x, &w))| x == w * gy[i / 65536]));

    // Real shapes stay with the kernels, down to a single output and up to kernels wider than the map.
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::has_avx2_fma() {
        for (hw, k, stride, pad) in [
            (40, 3, 1, 1),
            (3, 3, 1, 0),
            (7, 7, 1, 0),
            (7, 31, 1, 15),
            (20, 5, 2, 2),
            (4, 3, 2, 1),
            (1, 3, 2, 1),
        ] {
            let g = geom(1, 2, [hw, hw], 2, [k, k], iso(stride, pad, 1, 2));
            assert!(depthwise_input_overwrites(&g), "{g:?}");
        }
    }
}

#[test]
#[cfg_attr(target_arch = "aarch64", ignore = "the portable dot product never folds its running sums")]
fn weight_gradient_of_a_long_constant_row_keeps_its_precision() {
    for (w, kw, stride) in [(32768, 1, 1), (32768 + 5, 3, 1), (65536, 1, 2)] {
        let p = Conv2dParams { stride: [1, stride], padding: [0, 0], dilation: [1, 1], groups: 2 };
        let g = geom(1, 2, [1, w], 2, [1, kw], p);
        let (x, gy) = (vec![0.1f32; 2 * w], vec![1.0f32; 2 * g.ow]);
        let mut gw = vec![f32::NAN; 2 * kw];
        depthwise_backward_weight(&x, &gy, &mut gw, &g);
        let want = 0.1f32 as f64 * g.ow as f64;
        // One running sum per lane is off by more than 2e-5.
        assert!(gw.iter().all(|&v| (v as f64 - want).abs() <= 1e-5 * want), "{gw:?} vs {want}");
    }
}

#[test]
fn shapes_without_outputs_or_taps_leave_a_zero_input_gradient() {
    let full = geom(1, 2, [5, 6], 2, [3, 3], iso(1, 1, 1, 2));
    for g in [
        ConvGeom { o: 0, ..full },
        ConvGeom { kh: 0, ..full },
        ConvGeom { kw: 0, ..full },
        ConvGeom { oh: 0, ..full },
        ConvGeom { ow: 0, ..full },
        ConvGeom { c: 0, o: 0, ..full },
    ] {
        assert!(!depthwise_input_overwrites(&g), "{g:?}");
        let mut gx = vec![0.0; g.c * 30];
        depthwise_backward_input(&vec![1.0; g.o * g.ohw()], &vec![1.0; g.o * g.kh * g.kw], &mut gx, &g);
        assert!(gx.iter().all(|&v| v == 0.0), "{g:?}");
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn rows_without_taps_need_no_source() {
    if !crate::cpu::has_avx2_fma() {
        return;
    }
    for n in [0, 1, 7, 8, 9, 16, 70] {
        for (add, epi) in [
            (false, None),
            (true, None),
            (false, Some((Some(UnaryOp::Silu), 0.5))),
            (true, Some((Some(UnaryOp::Relu), -0.25))),
            (true, Some((None, 2.0))),
        ] {
            let init = hash_data(n, 41);
            let mut got = init.clone();
            // SAFETY: AVX2+FMA detected, and there are no taps to read.
            unsafe { taps::sum_taps(&[], &[], &[], &mut got, add, epi) };
            for (&v, &was) in got.iter().zip(&init) {
                let sum = if add { was } else { 0.0 };
                let want = match epi {
                    None => sum,
                    Some((Some(UnaryOp::Silu), b)) => (sum + b) / (1.0 + (-(sum + b)).exp()),
                    Some((Some(_), b)) => (sum + b).max(0.0),
                    Some((None, b)) => sum + b,
                };
                assert!((v - want).abs() <= 1e-6 * want.abs(), "{n} columns, {add}, {epi:?}: {v} vs {want}");
            }
        }
    }
}
