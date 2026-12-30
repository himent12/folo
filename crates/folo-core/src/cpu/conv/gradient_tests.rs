//! Conv gradient unit tests: every path against an `f64` reference over strides, paddings, dilations and groups, the
//! same bits for every thread count, and infinities reaching exactly the elements they should.

use super::backward_input::{transposed_dx, uses_phases};
use super::kernel_tests::{geom, iso, params, visit_taps};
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

/// An element is infinite, NaN or finite exactly when the reference is.
fn assert_same_class(got: &[f32], want: &[(f64, f64)], what: &str) {
    for (q, (v, w)) in got.iter().zip(want).enumerate() {
        let same = if w.0.is_finite() { v.is_finite() } else { v.is_nan() == w.0.is_nan() && !v.is_finite() };
        assert!(same, "{what}[{q}]: {v} vs {}", w.0);
    }
}

#[test]
fn infinities_reach_only_their_own_taps() {
    // Padding must not meet an infinity: `0 * inf` would make NaN of elements it never touches.
    for p in [iso(2, 1, 1, 1), iso(1, 1, 1, 4)] {
        let g = geom(1, 4, [9, 18], 4, [3, 3], p);
        let (x, wt, gy) = data(&g, 7);
        for at in [0, g.ow - 1, g.ohw() - 1] {
            let mut gy = gy.clone();
            gy[at] = f32::INFINITY;
            let [want_gx, want_gw] = reference(&x, &wt, &gy, &g);
            for threads in [1, 4] {
                let (gx, gw) = grads(&x, &wt, &gy, &g, threads);
                assert_same_class(&gx, &want_gx, "gx, infinite gradient");
                if g.is_depthwise() {
                    assert_same_class(&gw, &want_gw, "gw, infinite gradient");
                }
            }
        }
        for at in [0, 2, 8] {
            let mut wt = wt.clone();
            wt[at] = f32::NEG_INFINITY;
            let [want_gx, _] = reference(&x, &wt, &gy, &g);
            assert_same_class(&grads(&x, &wt, &gy, &g, 2).0, &want_gx, "gx, infinite weight");
        }
    }
}
