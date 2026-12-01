//! GEMM unit tests: results against a naive `f64` GEMM on odd sizes and transposed operands, stride overflow
//! checks, portable vs dispatched micro-kernels, register epilogue bit parity, and in-place A / strided-B parity.

use super::kernel::{Kernel, kernel, kernel_generic};
use super::*;

const FUSED_ACTS: [Option<UnaryOp>; 5] =
    [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu), Some(UnaryOp::LeakyRelu(0.1)), Some(UnaryOp::Hardswish)];

fn naive(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for p in 0..k {
                s += a[i * k + p] as f64 * b[p * n + j] as f64;
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

fn data(len: usize, seed: u32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 8) % 1000) as f32 / 500.0 - 1.0)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|idx| a[(idx % rows) * cols + idx / rows]).collect()
}

#[test]
fn matches_naive_on_odd_sizes() {
    for &(m, n, k) in &[(1, 1, 1), (7, 17, 5), (13, 33, 300), (64, 64, 64), (100, 37, 520), (5, 300, 3000)] {
        let (a, b) = (data(m * k, 1), data(k * n, 2));
        let (want, at, bt) = (naive(m, n, k, &a, &b), transpose(&a, m, k), transpose(&b, k, n));
        for (a_buf, rsa, csa, b_buf, rsb, csb) in [(&a, k, 1, &b, n, 1), (&at, 1, m, &bt, 1, k)] {
            let mut c = vec![0f32; m * n];
            sgemm(m, n, k, a_buf, rsa, csa, b_buf, rsb, csb, &mut c, n);
            for (x, y) in c.iter().zip(&want) {
                assert!((x - y).abs() <= 1e-3 * (1.0 + y.abs()), "{m}x{n}x{k}: {x} vs {y}");
            }
        }
    }
}

#[test]
#[should_panic(expected = "C buffer too small")]
fn rejects_overflowing_ldc() {
    let (a, b, mut c) = ([1f32], [1f32], [0f32]);
    gemm(
        3,
        1,
        1,
        &Strided::lhs(&a, 0, 0, 0),
        &Strided::rhs(&b, 0, 0, 0),
        &mut c,
        1usize << (usize::BITS - 1),
        false,
        false,
    );
}

#[test]
#[should_panic(expected = "A buffer too small")]
fn rejects_overflowing_a_row_stride() {
    let mut c = [0f32; 2];
    sgemm(2, 1, 2, &[1.0], usize::MAX, 1, &[1.0, 1.0], 1, 1, &mut c, 1);
}

#[test]
fn generic_kernel_matches() {
    let kc = 9;
    let (a, b) = (data(kc * MR, 3), data(kc * NR, 4));
    let (mut c1, mut c2) = (vec![1f32; MR * NR], vec![1f32; MR * NR]);
    // SAFETY: buffers sized as the kernels require.
    unsafe {
        kernel_generic(kc, a.as_ptr(), b.as_ptr(), c1.as_mut_ptr(), NR, MR, NR, true, None);
        kernel()(kc, a.as_ptr(), b.as_ptr(), c2.as_mut_ptr(), NR, MR, NR, true, None);
    }
    for (x, y) in c1.iter().zip(&c2) {
        assert!((x - y).abs() < 1e-4);
    }
}

#[test]
fn kernel_epilogue_is_bitwise_the_row_pass() {
    let kc = 37;
    let (a, b) = (data(kc * MR, 5), data(kc * NR, 6));
    let bias = [0.0f32, -0.75, 1.5, 0.0, -2.0, 0.25];
    let mut prior = data(MR * NR, 7);
    prior[..7].copy_from_slice(&[-0.0, 0.0, -3.0, 3.0, -10.0, 10.0, f32::NAN]);
    for kern in [kernel_generic as Kernel, kernel()] {
        for (mr, nr) in [(MR, NR), (5, NR), (4, NR), (3, 11), (2, NR), (1, 3)] {
            for acc in [false, true] {
                for act in FUSED_ACTS {
                    for with_bias in [false, true] {
                        let epi = BiasAct { bias: with_bias.then_some(&bias[..]), act };
                        let (mut fused, mut want) = (prior.clone(), prior.clone());
                        let re = epi.kernel_rows(0, mr);
                        // SAFETY: panels and blocks are sized as required.
                        unsafe {
                            kern(kc, a.as_ptr(), b.as_ptr(), fused.as_mut_ptr(), NR, mr, nr, acc, Some(&re));
                            kern(kc, a.as_ptr(), b.as_ptr(), want.as_mut_ptr(), NR, mr, nr, acc, None);
                        }
                        for i in 0..mr {
                            epi.apply(i, &mut want[i * NR..i * NR + nr]);
                        }
                        let same = fused
                            .iter()
                            .zip(&want)
                            .all(|(x, y)| (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits());
                        assert!(same, "mr {mr} nr {nr} acc {acc} act {act:?} bias {with_bias}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_in_place_is_bitwise_the_packed_path() {
    let bias = data(64, 9);
    let split = [(16, 16, 4096), (8, 64, 4096)];
    assert!(split.iter().all(|&(m, n, k)| super::blocked::k_split_parts(m, n, k) > 1));
    for &(m, n, k) in [(13, 37, 5), (6, 16, 256), (13, 37, 300), (64, 50, 600)].iter().chain(&split) {
        let (a, b) = (data(m * k, 1), data(k * n, 2));
        let at = transpose(&a, m, k);
        let (rowmaj, colmaj) = (Strided::lhs(&a, 0, k, 1), Strided::lhs(&at, 0, 1, m));
        assert!(rowmaj.rows_in_place().is_some() && colmaj.rows_in_place().is_none());
        let rows: Vec<*const f32> = (0..k).map(|p| b[p * n..].as_ptr()).collect();
        let (rhs, bp, map) =
            (Strided::rhs(&b, 0, n, 1), RowPtrs { rows: &rows, n }, ColumnMap { wp: n, ow: n });
        for act in FUSED_ACTS {
            let epi = Some(BiasAct { bias: Some(&bias[..m]), act });
            for threads in [1, 8] {
                let (mut c1, mut c2, mut r1, mut r2) =
                    (vec![0f32; m * n], vec![0f32; m * n], vec![0f32; m * n], vec![0f32; m * n]);
                gemm_ex(m, n, k, &rowmaj, &rhs, &mut c1, n, false, threads, epi);
                gemm_ex(m, n, k, &colmaj, &rhs, &mut c2, n, false, threads, epi);
                assert_eq!(bits(&c1), bits(&c2), "gemm_ex {m}x{n}x{k} act {act:?} threads {threads}");
                gemm_rows(m, k, &rowmaj, &bp, &mut r1, map, threads, epi);
                gemm_rows(m, k, &colmaj, &bp, &mut r2, map, threads, epi);
                assert_eq!(bits(&r1), bits(&r2), "gemm_rows {m}x{n}x{k} act {act:?} threads {threads}");
            }
        }
    }
}

#[test]
fn a_rows_kernels_are_bitwise_the_packed_kernel() {
    use super::arows::{ARowsKernel, arows_kernel, arows_kernel_generic};
    use super::rows::{RowsAKernel, rows_a_kernel, rows_a_kernel_generic};
    let bias = [0.5f32, -1.0, 0.0, 2.0, -0.25, 1.0];
    let pairs: [(Kernel, RowsAKernel, ARowsKernel); 2] = [
        (kernel_generic, rows_a_kernel_generic, arows_kernel_generic),
        (kernel(), rows_a_kernel(), arows_kernel()),
    ];
    for (kern, rakern, akern) in pairs {
        for kc in [0, 1, 2, 3, 4, 5, 41] {
            let (arows, b) = (data(MR * kc, 11), data(kc * NR, 12));
            let brows: Vec<*const f32> = (0..kc).map(|p| b[p * NR..].as_ptr()).collect();
            for mr in 1..=MR {
                let mut pa = vec![0f32; kc * MR];
                for p in 0..kc {
                    for i in 0..mr {
                        pa[p * MR + i] = arows[i * kc + p];
                    }
                }
                let ap: [*const f32; MR] =
                    std::array::from_fn(|i| arows[if i < mr { i } else { 0 } * kc..].as_ptr());
                for act in FUSED_ACTS {
                    let re = RegEpi { bias, act };
                    let prior = data(MR * NR, 13);
                    let (mut want, mut got_r, mut got_a) = (prior.clone(), prior.clone(), prior);
                    // SAFETY: panels, row pointers and blocks are sized as required.
                    unsafe {
                        kern(kc, pa.as_ptr(), b.as_ptr(), want.as_mut_ptr(), NR, mr, NR, true, Some(&re));
                        rakern(kc, &ap, brows.as_ptr(), 0, got_r.as_mut_ptr(), NR, mr, true, Some(&re));
                        akern(kc, &ap, b.as_ptr(), got_a.as_mut_ptr(), NR, mr, NR, true, Some(&re));
                    }
                    assert_eq!(bits(&got_r), bits(&want), "rows-A kernel, kc {kc}, mr {mr}, act {act:?}");
                    assert_eq!(bits(&got_a), bits(&want), "A-rows kernel, kc {kc}, mr {mr}, act {act:?}");
                }
            }
        }
    }
}

#[test]
fn packed_a_strided_b_matches_packed_kernel_bitwise() {
    use super::kernel::{StridedBKernel, strided_b_kernel, strided_b_kernel_generic};
    let pairs: [(Kernel, StridedBKernel); 2] =
        [(kernel_generic, strided_b_kernel_generic), (kernel(), strided_b_kernel())];
    for (kern, sbkern) in pairs {
        for kc in [0, 1, 2, 3, 4, 5, 41] {
            let (pa, b_packed) = (data(kc * MR, 21), data(kc * NR, 22));
            let ldb = 3 * NR;
            let mut b_strided = vec![f32::NAN; kc * ldb];
            for p in 0..kc {
                b_strided[p * ldb + NR..p * ldb + 2 * NR].copy_from_slice(&b_packed[p * NR..(p + 1) * NR]);
            }
            for mr in 1..=MR {
                for acc in [false, true] {
                    let prior = data(MR * NR, 23);
                    let (mut want, mut got) = (prior.clone(), prior);
                    // SAFETY: panels and strided B block are sized as required.
                    unsafe {
                        kern(kc, pa.as_ptr(), b_packed.as_ptr(), want.as_mut_ptr(), NR, mr, NR, acc, None);
                        let b_ptr = if kc == 0 { b_strided.as_ptr() } else { b_strided.as_ptr().add(NR) };
                        sbkern(kc, pa.as_ptr(), b_ptr, ldb, got.as_mut_ptr(), NR, mr, acc);
                    }
                    assert_eq!(bits(&got), bits(&want), "strided-B kernel kc={kc} mr={mr} acc={acc}");
                }
            }
        }
    }

    for &(m, n, k) in &[(1, 16, 0), (1, 16, 17), (5, 16, 300), (13, 32, 300), (18, 64, 64)] {
        let (a, b) = (data(m * k, 31), data(k * n, 32));
        let mut a_packed = vec![0f32; m.div_ceil(MR) * k * MR];
        for i in 0..m {
            for kk in 0..k {
                a_packed[((i / MR) * k + kk) * MR + (i % MR)] = a[i * k + kk];
            }
        }
        let (mut got, mut want) = (vec![f32::NAN; m * n], vec![f32::NAN; m * n]);
        gemm_packed_a_strided_b_serial(m, n, k, &a_packed, &b, n, &mut got, n);
        sgemm(m, n, k, &a, k, 1, &b, n, 1, &mut want, n);
        assert_eq!(bits(&got), bits(&want), "gemm_packed_a_strided_b_serial {m}x{n}x{k}");
    }
}
