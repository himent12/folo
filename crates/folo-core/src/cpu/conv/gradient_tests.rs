//! Conv gradient unit tests: every path against an `f64` reference over strides, paddings, dilations and groups, the
//! same bits for every thread count, infinities and NaNs reaching exactly the elements they should, and extreme
//! paddings and dilations taking the paths without padded copies.

use super::backward_input::{transposed_dx, uses_phases};
use super::backward_weight::k_parts;
use super::kernel_tests::{geom, iso, params, visit_taps};
use super::shifted::shifted_fits;
use super::*;
use crate::cpu::test_support::{assert_bits_eq, hash_data, with_threads};

/// `(gx, gw)` of the kernels on `threads` threads. A gradient the kernel says it overwrites starts as NaN.
fn grads(x: &[f32], wt: &[f32], gy: &[f32], g: &ConvGeom, threads: usize) -> (Vec<f32>, Vec<f32>) {
    let fill = if backward_input_overwrites(g) { f32::NAN } else { 0.0 };
    let (mut gx, mut gw) = (vec![fill; x.len()], vec![f32::NAN; wt.len()]);
    with_threads(threads, || {
        conv2d_backward_input(gy, wt, &mut gx, g);
        conv2d_backward_weight(x, gy, &mut gw, g);
    });
    (gx, gw)
}

/// The exact `(gx, gw)`, and the sums of the absolute products behind each element.
fn reference(x: &[f32], wt: &[f32], gy: &[f32], g: &ConvGeom) -> [Vec<(f64, f64)>; 2] {
    let (mut gx, mut gw) = (vec![(0f64, 0f64); x.len()], vec![(0f64, 0f64); wt.len()]);
    visit_taps(g, |yi, xi, wi| {
        for (sum, v) in
            [(&mut gx[xi], gy[yi] as f64 * wt[wi] as f64), (&mut gw[wi], gy[yi] as f64 * x[xi] as f64)]
        {
            *sum = (sum.0 + v, sum.1 + v.abs());
        }
    });
    [gx, gw]
}

fn data(g: &ConvGeom, seed: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let len = [g.n * g.c * g.h * g.w, g.o * g.kdim(), g.n * g.o * g.ohw()];
    (hash_data(len[0], seed), hash_data(len[1], seed + 1), hash_data(len[2], seed + 2))
}

#[test]
fn gradients_match_reference_and_do_not_depend_on_threads() {
    #[rustfmt::skip]
    let cases = [
        // Stride 2 by phases: even and odd sizes, one row or column, both paddings, and bands of several sizes.
        (2, 5, [12, 13], 7, [3, 3], iso(2, 1, 1, 1)),   (3, 16, [33, 40], 24, [3, 3], iso(2, 1, 1, 1)),
        (1, 20, [64, 47], 9, [3, 3], iso(2, 1, 1, 1)),  (1, 3, [1, 9], 4, [3, 3], iso(2, 1, 1, 1)),
        (1, 3, [9, 1], 4, [3, 3], iso(2, 1, 1, 1)),     (2, 4, [10, 11], 6, [3, 3], iso(2, 0, 1, 1)),
        (1, 4, [9, 12], 6, [5, 5], iso(2, 2, 1, 1)),    (2, 4, [12, 10], 6, [2, 2], iso(2, 0, 1, 1)),
        (1, 4, [15, 14], 5, [4, 4], iso(2, 1, 1, 1)),   (1, 4, [15, 14], 5, [3, 3], iso(2, 2, 2, 1)),
        (1, 4, [15, 14], 5, [3, 3], iso(2, 3, 3, 1)),   (2, 8, [11, 10], 12, [3, 3], iso(2, 1, 1, 4)),
        (1, 6, [12, 13], 5, [3, 3], params([2, 1], [1, 1], [1, 1], 1)),
        (1, 6, [9, 14], 5, [3, 5], params([1, 2], [1, 2], [1, 1], 1)),
        // Phases no tap reaches, and more padding than the kernel covers.
        (1, 4, [7, 6], 5, [1, 1], iso(2, 0, 1, 1)),     (1, 3, [8, 9], 5, [3, 3], iso(2, 2, 1, 1)),
        (1, 3, [6, 7], 5, [3, 3], iso(1, 3, 1, 1)),     (1, 3, [5, 6], 5, [3, 3], iso(2, 5, 1, 1)),
        // col2im, and the weight gradient's in-place rows at stride 3 and 4.
        (2, 5, [14, 13], 6, [3, 3], iso(3, 1, 1, 1)),   (1, 3, [16, 16], 20, [4, 4], iso(4, 0, 1, 1)),
        // Narrow pointwise convs, more than one part of K, and more outputs than one panel.
        (3, 7, [30, 31], 35, [1, 1], iso(1, 0, 1, 1)),  (2, 48, [40, 40], 64, [1, 1], iso(1, 0, 1, 1)),
        // Few parts: C is cut into rows and columns.
        (1, 70, [12, 12], 70, [3, 3], iso(1, 1, 1, 1)), (1, 70, [23, 24], 70, [3, 3], iso(2, 1, 1, 1)),
        // Few output pixels per image: units of several images, more than one of them, the last one shorter.
        (9, 5, [4, 4], 35, [3, 3], iso(1, 1, 1, 1)),    (70, 6, [2, 3], 17, [3, 3], iso(2, 1, 1, 1)),
        (600, 3, [1, 1], 5, [1, 1], iso(1, 0, 1, 1)),   (37, 4, [6, 6], 8, [3, 3], iso(1, 1, 1, 2)),
        (11, 3, [16, 13], 4, [5, 3], params([3, 2], [2, 0], [1, 2], 1)), (9, 20, [2, 2], 40, [3, 3], iso(2, 1, 1, 1)),
        // Depthwise: the flipped forward conv, the nine-tap weight kernel and the direct loops.
        (2, 6, [9, 37], 6, [3, 3], iso(1, 1, 1, 6)),    (1, 4, [5, 7], 4, [3, 3], iso(1, 0, 1, 4)),
        (1, 4, [3, 2], 4, [3, 3], iso(1, 1, 1, 4)),     (1, 4, [4, 1], 4, [3, 3], iso(1, 1, 1, 4)),
        (2, 4, [11, 19], 4, [3, 3], iso(1, 2, 1, 4)),   (1, 4, [9, 10], 4, [3, 3], iso(1, 4, 1, 4)),
        (1, 4, [12, 21], 4, [5, 5], iso(1, 2, 1, 4)),   (2, 4, [11, 18], 8, [3, 3], iso(1, 1, 1, 4)),
        (2, 4, [11, 18], 4, [3, 3], params([2, 1], [1, 1], [2, 1], 4)),
        (1, 40, [40, 40], 40, [3, 3], iso(1, 1, 1, 40)), (2, 4, [5, 9], 4, [1, 1], iso(1, 0, 1, 4)),
    ];
    let mut paths = [0; 3];
    for (i, (n, c, hw, o, k, p)) in cases.into_iter().enumerate() {
        let g = geom(n, c, hw, o, k, p);
        paths[if uses_phases(&g) {
            0
        } else if transposed_dx(&g) {
            1
        } else {
            2
        }] += 1;
        let (x, wt, gy) = data(&g, 50 * i as u32);
        let (gx, gw) = grads(&x, &wt, &gy, &g, 1);
        for ((got, want), what) in [&gx, &gw].into_iter().zip(reference(&x, &wt, &gy, &g)).zip(["gx", "gw"]) {
            for (q, (&v, (sum, abs))) in got.iter().zip(want).enumerate() {
                // Far below the worst case of `terms * eps * abs`, which would hide a wrong border term.
                assert!((v as f64 - sum).abs() <= 2e-6 * abs, "case {i} {what}[{q}]: {v} vs {sum} ({g:?})");
            }
        }
        for threads in [3, 8] {
            let other = grads(&x, &wt, &gy, &g, threads);
            assert_bits_eq(&other.0, &gx, &format!("case {i} gx, {threads} threads"));
            assert_bits_eq(&other.1, &gw, &format!("case {i} gw, {threads} threads"));
        }
    }
    assert!(paths.iter().all(|&p| p >= 3), "every input-gradient path is covered: {paths:?}");
}

/// An element is NaN, `+inf`, `-inf` or finite exactly when the reference is.
fn assert_same_class(got: &[f32], want: &[(f64, f64)], what: &str) {
    for (q, (&v, w)) in got.iter().zip(want).enumerate() {
        let same = if w.0.is_finite() {
            v.is_finite()
        } else {
            v.is_nan() == w.0.is_nan() && (v as f64 == w.0 || v.is_nan())
        };
        assert!(same, "{what}[{q}]: {v} vs {}", w.0);
    }
}

#[test]
fn non_finite_values_reach_only_their_own_taps() {
    // Neither padding nor dropped columns may meet an infinity: `0 * inf` would make NaN of elements it never touches.
    let cases = [
        geom(1, 4, [9, 18], 4, [3, 3], iso(2, 1, 1, 1)),
        geom(1, 4, [9, 18], 4, [3, 3], iso(1, 1, 1, 4)),
        geom(1, 3, [24, 23], 5, [3, 3], iso(2, 0, 1, 1)),
        geom(6, 3, [5, 6], 5, [3, 3], iso(2, 0, 1, 1)),
        geom(1, 3, [12, 11], 5, [3, 3], iso(1, 1, 1, 1)),
        geom(3, 4, [5, 4], 6, [1, 1], iso(1, 0, 1, 1)),
    ];
    for (i, g) in cases.iter().enumerate() {
        let (x, wt, gy) = data(g, 7);
        // Dense gradients at stride 1 may take Winograd transforms, which spread an infinity over a tile.
        let exact_gx = g.is_depthwise() || g.p.stride == [2, 2];
        for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            for at in [0, g.ow - 1, g.ohw() - 1] {
                let mut gy = gy.clone();
                gy[at] = bad;
                let [want_gx, want_gw] = reference(&x, &wt, &gy, g);
                for threads in [1, 4] {
                    let (gx, gw) = grads(&x, &wt, &gy, g, threads);
                    if exact_gx {
                        assert_same_class(&gx, &want_gx, &format!("case {i} gx, gradient {bad}"));
                    }
                    assert_same_class(&gw, &want_gw, &format!("case {i} gw, gradient {bad}"));
                }
            }
            for at in [0, g.w - 1, g.h * g.w - 1, x.len() - 1] {
                let mut x = x.clone();
                x[at] = bad;
                let [_, want_gw] = reference(&x, &wt, &gy, g);
                for threads in [1, 4] {
                    let (_, gw) = grads(&x, &wt, &gy, g, threads);
                    assert_same_class(&gw, &want_gw, &format!("case {i} gw, input {bad}"));
                }
            }
            for at in [0, 2, 8].into_iter().filter(|_| exact_gx) {
                let mut wt = wt.clone();
                wt[at] = bad;
                let [want_gx, _] = reference(&x, &wt, &gy, g);
                assert_same_class(
                    &grads(&x, &wt, &gy, g, 2).0,
                    &want_gx,
                    &format!("case {i} gx, weight {bad}"),
                );
            }
        }
    }

    // The last column's phase has a dropped column that holds the infinity.
    let g = geom(1, 1, [3, 3], 1, [3, 3], iso(2, 0, 1, 1));
    let mut x = [1.0; 9];
    x[2] = f32::INFINITY;
    let (_, gw) = grads(&x, &[1.0; 9], &[1.0], &g, 1);
    assert_eq!(gw, x);
}

#[test]
fn extreme_geometries_need_no_padded_copy() {
    // A padded plane of 65537 x 65537 floats would take 16 GiB.
    let g = geom(1, 2, [1, 1], 3, [3, 3], iso(2, 65536, 65536, 1));
    assert!(!shifted_fits(&g) && !uses_phases(&g));
    let (x, wt, gy) = data(&g, 3);
    let (gx, gw) = grads(&x, &wt, &gy, &g, 2);
    for (got, want) in [gx, gw].iter().zip(reference(&x, &wt, &gy, &g)) {
        for (&v, (sum, abs)) in got.iter().zip(want) {
            assert!((v as f64 - sum).abs() <= 1e-6 * abs, "{v} vs {sum}");
        }
    }

    // `output_hw` accepts dilations past `isize::MAX`. No tap is inside the input here, on either axis.
    let (far, half) = (1usize << (usize::BITS - 1), 1usize << (usize::BITS - 2));
    for (hw, k, p) in [
        ([3, 1], [2, 1], params([2, 1], [half, 0], [far, 1], 1)),
        ([1, 3], [1, 2], params([1, 2], [0, half], [1, far], 1)),
        ([1, 3], [1, 2], params([1, 2], [0, half], [1, far], 2)),
    ] {
        let [oh, ow] = p.output_hw(hw[0], hw[1], k[0], k[1]).unwrap();
        let g = ConvGeom { n: 1, c: 2, h: hw[0], w: hw[1], o: 2, kh: k[0], kw: k[1], oh, ow, p };
        assert!(!shifted_fits(&g) && !uses_phases(&g));
        let (x, mut wt, gy) = data(&g, 5);
        wt[0] = f32::INFINITY;
        let (gx, gw) = grads(&x, &wt, &gy, &g, 1);
        assert!(gx.iter().chain(&gw).all(|&v| v == 0.0), "{g:?}: {gx:?} {gw:?}");
    }
}

#[test]
fn partial_sums_stay_within_the_limit_when_their_size_overflows() {
    // On a 32-bit target `parts * m * n` wraps to 0 for sizes a caller can reach.
    let side = 1usize << (usize::BITS / 2);
    assert_eq!(k_parts(side, side, 1 << 16), 1);
    assert_eq!(k_parts(1 << 11, 1 << 11, 1 << 16), 1);
    assert!(k_parts(64, 64, 1 << 16) > 1);
}

#[test]
fn depthwise_weight_gradient_of_a_large_constant_plane_keeps_its_precision() {
    let g = geom(1, 2, [640, 640], 2, [3, 3], iso(1, 1, 1, 2));
    let (x, gy) = (vec![0.1f32; 2 * 640 * 640], vec![1.0f32; 2 * 640 * 640]);
    let mut gw = vec![0.0; 18];
    conv2d_backward_weight(&x, &gy, &mut gw, &g);
    for (t, &v) in gw.iter().enumerate() {
        let taps = [639.0, 640.0, 639.0];
        let want = 0.1f32 as f64 * taps[t / 3 % 3] * taps[t % 3];
        assert!((v as f64 - want).abs() <= 2e-5 * want, "tap {t}: {v} vs {want}");
    }
}
