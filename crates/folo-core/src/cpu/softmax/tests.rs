use super::*;

fn ref_softmax(x: &[f32], (outer, d, inner): (usize, usize, usize), log: bool) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for o in 0..outer {
        for j in 0..inner {
            let m = (0..d)
                .map(|r| x[(o * d + r) * inner + j] as f64)
                .filter(|v| !v.is_nan())
                .fold(f64::NEG_INFINITY, f64::max);
            let m = if m.is_finite() { m } else { 0.0 };
            let s: f64 = (0..d).map(|r| ((x[(o * d + r) * inner + j] as f64) - m).exp()).sum();
            for r in 0..d {
                let idx = (o * d + r) * inner + j;
                let v = x[idx] as f64;
                out[idx] = if log { ((v - m) - s.ln()) as f32 } else { ((v - m).exp() / s) as f32 };
            }
        }
    }
    out
}

#[test]
fn fast_exp8_is_bitwise_fast_exp() {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        let mut xs: Vec<f32> = (0..10_000).map(|i| -105.0 + i as f32 * 0.02).collect();
        xs.extend([
            f32::NEG_INFINITY,
            -104.0,
            -88.0,
            -0.0,
            0.0,
            88.72,
            89.0,
            f32::INFINITY,
            f32::NAN,
            f32::from_bits(0x7fc0_1234),
        ]);
        for ch in xs.chunks(8) {
            let mut buf = [0f32; 8];
            buf[..ch.len()].copy_from_slice(ch);
            // SAFETY: AVX2 detected; `buf` holds 8 floats.
            let got = unsafe {
                use std::arch::x86_64::*;
                let mut o = [0f32; 8];
                _mm256_storeu_ps(o.as_mut_ptr(), fast_exp8(_mm256_loadu_ps(buf.as_ptr())));
                o
            };
            for (&x, &y) in buf.iter().zip(&got) {
                assert_eq!(y.to_bits(), fast_exp(x).to_bits(), "fast_exp8 mismatch at {x}");
            }
        }
    }
}

#[test]
fn softmax_short_online_and_column_tiled_match_f64_reference() {
    for (outer, d, inner) in [(3, 16, 1), (4, 37, 1), (2, 5003, 1), (1, 13, 600), (3, 19, 275)] {
        let n = outer * d * inner;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.17).sin()) * 6.0 + 100.0).collect();
        let g: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.31).cos()) * 1.5).collect();
        for log in [false, true] {
            let (got, want) = (softmax(&x, (outer, d, inner), log), ref_softmax(&x, (outer, d, inner), log));
            for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= 2e-5 * (1.0 + b.abs()),
                    "{outer}x{d}x{inner} log={log} [{i}]: {a} vs {b}"
                );
            }
            let bwd = softmax_backward(&got, &g, (outer, d, inner), log);
            for o in 0..outer {
                for j in 0..inner {
                    let red: f64 = (0..d)
                        .map(|r| {
                            let idx = (o * d + r) * inner + j;
                            if log { g[idx] as f64 } else { g[idx] as f64 * got[idx] as f64 }
                        })
                        .sum();
                    for r in 0..d {
                        let idx = (o * d + r) * inner + j;
                        let wg = if log {
                            g[idx] as f64 - (got[idx] as f64).exp() * red
                        } else {
                            got[idx] as f64 * (g[idx] as f64 - red)
                        };
                        assert!(
                            (bwd[idx] as f64 - wg).abs() <= 3e-5 * (1.0 + wg.abs()),
                            "bwd {outer}x{d}x{inner} log={log} [{idx}]"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_online_handles_nan_and_infinities() {
    let mut with_nan = vec![f32::NEG_INFINITY; ROW_TILE + 500];
    (with_nan[0], with_nan[ROW_TILE + 100]) = (1.0, f32::NAN);
    let all_neg_inf = vec![f32::NEG_INFINITY; ROW_TILE + 17];
    for log in [false, true] {
        assert!(softmax(&with_nan, (1, with_nan.len(), 1), log).iter().all(|v| v.is_nan()));
        assert!(softmax(&all_neg_inf, (1, all_neg_inf.len(), 1), log).iter().all(|v| v.is_nan()));
    }
    let mut with_pos_inf = vec![1.0f32; ROW_TILE + 17];
    with_pos_inf[ROW_TILE + 5] = f32::INFINITY;
    let y = softmax(&with_pos_inf, (1, with_pos_inf.len(), 1), false);
    assert!(y[ROW_TILE + 5].is_nan() && y[0] == 0.0);
}

#[test]
fn softmax_backward_preserves_reduce_block_precision_on_long_rows() {
    let n = crate::cpu::reduce::REDUCE_BLOCK + 1;
    let mut y_log = vec![-100.0f32; n];
    y_log[n - 1] = 0.0;
    let mut g = vec![0.0f32; n];
    (g[0], g[1], g[n - 1]) = ((1u32 << 24) as f32, -((1u32 << 24) as f32), 1.0);
    assert_eq!(softmax_backward(&y_log, &g, (1, n, 1), true)[n - 1], 0.0);
    assert_eq!(softmax_backward(&vec![1.0f32; n], &g, (1, n, 1), false)[n - 1], 0.0);
}

#[test]
fn softmax_col_tile_edge_widths_nonfinite_and_grad_check() {
    use crate::Tensor;
    use crate::rng::Rng;

    for &inner in &[1usize, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 275] {
        let d = 7usize;
        let mut x: Vec<f32> = (0..d * inner).map(|i| ((i as f32) * 0.19).sin() * 3.0).collect();
        (0..d).for_each(|r| x[r * inner] = f32::NEG_INFINITY);
        x[2 * inner + (inner - 1)] = f32::NAN;
        if inner >= 10 {
            x[3 * inner + 9] = f32::INFINITY;
        }
        for log in [false, true] {
            let (y, want) = (softmax(&x, (1, d, inner), log), ref_softmax(&x, (1, d, inner), log));
            for (idx, (&a, &b)) in y.iter().zip(&want).enumerate() {
                if b.is_nan() {
                    assert!(a.is_nan(), "expected NaN at {idx} inner={inner} log={log}");
                } else if b.is_infinite() {
                    assert_eq!(a.to_bits(), b.to_bits(), "inf mismatch {idx} inner={inner} log={log}");
                } else {
                    assert!(
                        (a - b).abs() <= 2e-5 * (1.0 + b.abs()),
                        "col mismatch {idx} inner={inner} log={log}"
                    );
                }
            }
            for r in 0..d {
                assert!(y[r * inner].is_nan() && y[r * inner + (inner - 1)].is_nan());
            }
            if inner >= 10 && !log {
                assert!(y[3 * inner + 9].is_nan() && y[9] == 0.0);
            }
        }
    }

    let mut rng = Rng::seed(303);
    let x = Tensor::randn([2, 6, 19], 0.0, 1.0, &mut rng).requires_grad_();
    crate::testing::grad_check(|v| v[0].softmax(1), std::slice::from_ref(&x)).unwrap();
    crate::testing::grad_check(|v| v[0].log_softmax(1), &[x]).unwrap();
}
