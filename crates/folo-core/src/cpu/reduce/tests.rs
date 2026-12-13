use super::*;

#[test]
fn minmax_sum_var_and_arg_avx2_match_scalar_and_reference() {
    let mut xs: Vec<f32> = (0..1037).map(|i| ((i as f32) * 0.37).sin() * 100.0).collect();
    let zeros: Vec<f32> = (0..37).map(|i| if i % 2 == 0 { -0.0 } else { 0.0 }).collect();
    let zeros_pos: Vec<f32> = (0..37).map(|i| if i % 2 == 0 { 0.0 } else { -0.0 }).collect();
    for op in [ReduceOp::Max, ReduceOp::Min] {
        for s in [&xs[..], &zeros[..], &zeros_pos[..]] {
            assert_eq!(reduce_block(op, s).to_bits(), minmax_slice_scalar(op, s).to_bits());
        }
    }
    for pos in [0, 7, 8, 15, 512, xs.len() - 1] {
        let mut v = xs.clone();
        v[pos] = f32::from_bits(0x7fc0_0000 + pos as u32);
        for op in [ReduceOp::Max, ReduceOp::Min] {
            let (got, want) = (reduce_block(op, &v), minmax_slice_scalar(op, &v));
            assert!(got.is_nan() && got.to_bits() == want.to_bits(), "{op:?} NaN at {pos}");
        }
    }
    let (outer, d, inner) = (2, 7, 29);
    let mut grid: Vec<f32> = (0..outer * d * inner).map(|i| ((i as f32) * 0.23).cos() * 5.0).collect();
    (grid[inner + 3], grid[3 * inner + 17], grid[4 * inner + 17]) = (f32::from_bits(0x7fc0_1234), -0.0, 0.0);
    for op in [ReduceOp::Max, ReduceOp::Min] {
        let got = reduce_f32(op, &grid, (outer, d, inner));
        for o in 0..outer {
            for c in 0..inner {
                let want = (0..d).fold(identity(op), |a, r| combine(op, a, grid[(o * d + r) * inner + c]));
                assert_eq!(got[o * inner + c].to_bits(), want.to_bits());
            }
        }
    }
    xs[0] = f32::INFINITY;
    assert_eq!(reduce_block(ReduceOp::Max, &xs), f32::INFINITY);

    // Sum + col_sum bitwise parity.
    let ref_sum16 = |x: &[f32]| -> f32 {
        let (mut acc, (chunks, rest)) = ([0f32; 16], x.as_chunks::<16>());
        for c in chunks {
            for i in 0..16 {
                acc[i] += c[i];
            }
        }
        for (i, &v) in rest.iter().enumerate() {
            acc[i] += v;
        }
        acc.into_iter().sum()
    };
    for len in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 255, 257, 1039] {
        let s1: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.41).sin() * 17.5).collect();
        assert_eq!(sum_slice(&s1).to_bits(), ref_sum16(&s1).to_bits());
        let s2: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.19).cos() * 3.25).collect();
        let (mut got, mut want) = (s1.clone(), s1);
        col_sum_slice(&mut got, &s2);
        want.iter_mut().zip(&s2).for_each(|(a, &b)| *a += b);
        assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    let mut special = vec![
        -0.0f32,
        0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        2.0,
        -0.0,
        0.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        10.0,
        11.0,
    ];
    assert_eq!(sum_slice(&special).to_bits(), ref_sum16(&special).to_bits());
    special[9] = f32::NAN;
    assert!(sum_slice(&special).is_nan());

    // reduce_var against f64 reference.
    for &(outer, d, inner) in &[(3, 19, 1), (2, 10003, 1), (2, 17, 300), (1, 1, 5), (0, 7, 3)] {
        let x: Vec<f32> = (0..outer * d * inner).map(|i| ((i as f32) * 0.13).sin() * 4.0 + 10.0).collect();
        for unbiased in [false, true] {
            let (got, denom) = (
                reduce_var_f32(&x, (outer, d, inner), unbiased),
                if unbiased { d.saturating_sub(1) } else { d },
            );
            for o in 0..outer {
                for c in 0..inner {
                    let g = got[o * inner + c];
                    if denom == 0 {
                        assert!(g.is_nan());
                        continue;
                    }
                    let mean = (0..d).map(|r| x[(o * d + r) * inner + c] as f64).sum::<f64>() / d as f64;
                    let var = (0..d).map(|r| (x[(o * d + r) * inner + c] as f64 - mean).powi(2)).sum::<f64>()
                        / denom as f64;
                    assert!((g as f64 - var).abs() <= 1e-4 * var.abs().max(1.0));
                }
            }
        }
    }

    // ArgMax / ArgMin AVX2 vs scalar.
    let ref_arg = |max: bool, x: &[f32], (outer, d, inner): (usize, usize, usize)| -> Vec<i64> {
        let mut out = vec![0i64; outer * inner];
        if out.is_empty() || d <= 1 {
            return out;
        }
        for o in 0..outer {
            let src = &x[o * d * inner..(o + 1) * d * inner];
            for j in 0..inner {
                let (mut bi, mut best) = (0usize, src[j]);
                for r in 1..d {
                    let v = src[r * inner + j];
                    if !best.is_nan() && (v.is_nan() || if max { v > best } else { v < best }) {
                        (best, bi) = (v, r);
                    }
                }
                out[o * inner + j] = bi as i64;
            }
        }
        out
    };
    for &(outer, d, inner) in &[
        (0, 5, 3),
        (2, 1, 7),
        (3, 1, 1),
        (4, 15, 1),
        (4, 16, 1),
        (4, 17, 1),
        (4, 33, 1),
        (64, 577, 1),
        (1, 19, 17),
        (1, 37, 256),
        (1, 37, 257),
        (1, 80, 600),
        (3, 29, 275),
    ] {
        let mut x: Vec<f32> = (0..outer * d * inner).map(|i| (((i * 29) % 23) as f32) - 11.0).collect();
        if !x.is_empty() && d >= 16 {
            let last = x.len() - 1;
            (x[0], x[inner], x[7 * inner], x[9 * inner], x[last]) =
                (-0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0x7fc0_0001));
            if d > 16 {
                x[16 * inner] = f32::from_bits(0x7fc0_0002);
            }
            if inner > 17 {
                (x[3 * inner + 5], x[8 * inner + 5], x[2 * inner + 17], x[4 * inner + 17]) =
                    (f32::NAN, f32::from_bits(0xffc0_0007), -0.0, 0.0);
            }
        }
        for max in [true, false] {
            assert_eq!(reduce_arg(max, &x, (outer, d, inner)), ref_arg(max, &x, (outer, d, inner)));
        }
    }
    for (p1, p2) in [(0, 1), (5, 10), (15, 16), (2, 31), (19, 35)] {
        let mut row = vec![1.0f32; 37];
        (row[p1], row[p2]) = (f32::from_bits(0x7fc0_0011), f32::from_bits(0xffc0_0022));
        for max in [true, false] {
            assert_eq!(reduce_arg(max, &row, (1, 37, 1)), vec![p1 as i64]);
        }
    }
}

#[test]
fn topk_bounded_k_matches_full_sort_with_nans_ties_and_signed_zeros() {
    let ref_topk = |x: &[f32], rows: usize, d: usize, k: usize, largest: bool| {
        let key = |v: f32| if v == 0.0 { 0.0 } else { v };
        let cmp = |a: &(f32, usize), b: &(f32, usize)| {
            (if largest { key(b.0).total_cmp(&key(a.0)) } else { key(a.0).total_cmp(&key(b.0)) })
                .then(a.1.cmp(&b.1))
        };
        let (mut vals, mut idxs) = (Vec::with_capacity(rows * k), Vec::with_capacity(rows * k));
        for r in 0..rows {
            let mut items: Vec<(f32, usize)> = x[r * d..(r + 1) * d].iter().copied().zip(0..).collect();
            items.sort_unstable_by(cmp);
            for &(v, i) in items.iter().take(k) {
                vals.push(v);
                idxs.push(i as i64);
            }
        }
        (vals, idxs)
    };
    let (rows, d) = (6, 257);
    let mut x: Vec<f32> = (0..rows * d).map(|i| (((i * 37) % 19) as f32) - 9.0).collect();
    let specials = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0x7fc0_0002),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0xffc0_0002),
    ];
    for r in 0..rows {
        for (j, &s) in specials.iter().enumerate() {
            x[r * d + (j * 29 + r * 3) % d] = s;
        }
    }
    for k in [0, 1, 2, 3, 10, 32, 100, d] {
        for largest in [true, false] {
            let ((gv, gi), (wv, wi)) = (topk(&x, rows, d, k, largest), ref_topk(&x, rows, d, k, largest));
            assert_eq!(gi, wi);
            assert!(gv.iter().zip(&wv).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
    assert_eq!(topk(&[], 0, 10, 3, true), (vec![], vec![]));
    let px: Vec<f32> = (0..64 * 600).map(|i| ((i as f32) * 0.17).sin()).collect();
    let ((gv, gi), (wv, wi)) = (topk(&px, 64, 600, 12, true), ref_topk(&px, 64, 600, 12, true));
    assert_eq!(gi, wi);
    assert!(gv.iter().zip(&wv).all(|(a, b)| a.to_bits() == b.to_bits()));
}
