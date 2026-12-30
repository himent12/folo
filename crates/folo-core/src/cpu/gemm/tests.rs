//! GEMM unit tests: results against a naive `f64` GEMM on odd sizes and transposed operands, stride overflow
//! checks, portable vs dispatched micro-kernels, register epilogue bit parity, and in-place A / strided-B parity.

use super::kernel::{Kernel, kernel, kernel_generic};
use super::*;
use crate::cpu::test_support::{
    assert_bits_eq, assert_close_rel, assert_same_slice, bits, hash_data, with_threads,
};

const FUSED_ACTS: [Option<UnaryOp>; 5] =
    [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu), Some(UnaryOp::LeakyRelu(0.1)), Some(UnaryOp::Hardswish)];

fn naive(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    (0..m)
        .flat_map(|i| {
            (0..n).map(move |j| (0..k).map(|p| a[i * k + p] as f64 * b[p * n + j] as f64).sum::<f64>() as f32)
        })
        .collect()
}

fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|idx| a[(idx % rows) * cols + idx / rows]).collect()
}

fn row_ptrs(b: &[f32], k: usize, off: usize, stride: usize) -> Vec<*const f32> {
    (0..k).map(|p| b[p * stride + off..].as_ptr()).collect()
}

/// Single-panel reference (`nr <= NR` so `pair::enabled` is always false).
#[allow(clippy::too_many_arguments)]
fn single_panel_gemm_ex(
    m: usize,
    n: usize,
    k: usize,
    lhs: &Strided<'_>,
    b: &[f32],
    b_off: usize,
    b_stride: usize,
    out: &mut [f32],
    ldc: usize,
    acc: bool,
    epi: Option<BiasAct<'_>>,
) {
    for col in (0..n).step_by(NR) {
        let nr = NR.min(n - col);
        let rhs_col = Strided::rhs(b, b_off + col, b_stride, 1);
        gemm_ex(m, nr, k, lhs, &rhs_col, &mut out[col..], ldc, acc, 1, epi);
    }
}

#[test]
fn large_work_estimates_still_plan_parallel_tiles() {
    let expected = usize::try_from(4_295_225_344u64).unwrap_or(usize::MAX);
    assert_eq!(gemm_flops(128, 132_112, 127), expected);
    let k = usize::MAX / (2 * 256 * 512) + 1;
    assert_eq!(gemm_flops(256, 512, k), usize::MAX);
    let (rows, cols) = blocked::plan_tiles(256, 512, k, 4).tiles();
    assert!(rows * cols > 1);
}

#[test]
fn matches_naive_on_odd_sizes() {
    for &(m, n, k) in &[(1, 1, 1), (7, 17, 5), (13, 33, 300), (64, 64, 64), (100, 37, 520), (5, 300, 3000)] {
        let (a, b) = (hash_data(m * k, 1), hash_data(k * n, 2));
        let (want, at, bt) = (naive(m, n, k, &a, &b), transpose(&a, m, k), transpose(&b, k, n));
        for (ab, rsa, csa, bb, rsb, csb) in [(&a, k, 1, &b, n, 1), (&at, 1, m, &bt, 1, k)] {
            let mut c = vec![0f32; m * n];
            sgemm(m, n, k, ab, rsa, csa, bb, rsb, csb, &mut c, n);
            assert_close_rel(&c, &want, 1e-3, &format!("{m}x{n}x{k}"));
        }
    }
}

#[test]
#[should_panic(expected = "C buffer too small")]
fn rejects_overflowing_ldc() {
    let (a, b, mut c) = ([1f32], [1f32], [0f32]);
    let (lhs, rhs) = (Strided::lhs(&a, 0, 0, 0), Strided::rhs(&b, 0, 0, 0));
    gemm(3, 1, 1, &lhs, &rhs, &mut c, 1usize << (usize::BITS - 1), false, false);
}

#[test]
#[should_panic(expected = "A buffer too small")]
fn rejects_overflowing_a_row_stride() {
    sgemm(2, 1, 2, &[1.0], usize::MAX, 1, &[1.0, 1.0], 1, 1, &mut [0f32; 2], 1);
}

#[test]
fn generic_kernel_matches() {
    let ((a, b), (mut c1, mut c2)) =
        ((hash_data(9 * MR, 3), hash_data(9 * NR, 4)), (vec![1f32; MR * NR], vec![1f32; MR * NR]));
    // SAFETY: buffers sized as the kernels require.
    unsafe {
        kernel_generic(9, a.as_ptr(), b.as_ptr(), c1.as_mut_ptr(), NR, MR, NR, true, None);
        kernel()(9, a.as_ptr(), b.as_ptr(), c2.as_mut_ptr(), NR, MR, NR, true, None);
    }
    assert!(c1.iter().zip(&c2).all(|(x, y)| (x - y).abs() < 1e-4));
}

#[test]
fn kernel_epilogue_is_bitwise_the_row_pass() {
    let (kc, bias) = (37, [0.0f32, -0.75, 1.5, 0.0, -2.0, 0.25]);
    let (a, b, mut prior) = (hash_data(kc * MR, 5), hash_data(kc * NR, 6), hash_data(MR * NR, 7));
    prior[..7].copy_from_slice(&[-0.0, 0.0, -3.0, 3.0, -10.0, 10.0, f32::NAN]);
    for kern in [kernel_generic as Kernel, kernel()] {
        for (mr, nr) in [(MR, NR), (5, NR), (4, NR), (3, 11), (2, NR), (1, 3)] {
            for acc in [false, true] {
                for act in FUSED_ACTS {
                    for with_bias in [false, true] {
                        let epi = BiasAct { bias: with_bias.then_some(&bias[..]), act };
                        let (mut fused, mut want, re) =
                            (prior.clone(), prior.clone(), epi.kernel_rows(0, mr));
                        // SAFETY: panels and blocks are sized as required.
                        unsafe {
                            kern(kc, a.as_ptr(), b.as_ptr(), fused.as_mut_ptr(), NR, mr, nr, acc, Some(&re));
                            kern(kc, a.as_ptr(), b.as_ptr(), want.as_mut_ptr(), NR, mr, nr, acc, None);
                        }
                        (0..mr).for_each(|i| epi.apply(i, &mut want[i * NR..i * NR + nr]));
                        assert_same_slice(
                            &fused,
                            &want,
                            &format!("mr {mr} nr {nr} acc {acc} act {act:?} bias {with_bias}"),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_in_place_is_bitwise_the_packed_path() {
    let (bias, split) = (hash_data(64, 9), [(16, 16, 4096), (8, 64, 4096)]);
    assert!(split.iter().all(|&(m, n, k)| super::blocked::k_split_parts(m, n, k) > 1));
    for &(m, n, k) in [(13, 37, 5), (6, 16, 256), (13, 37, 300), (64, 50, 600)].iter().chain(&split) {
        let (a, b) = (hash_data(m * k, 1), hash_data(k * n, 2));
        let at = transpose(&a, m, k);
        let (rowmaj, colmaj) = (Strided::lhs(&a, 0, k, 1), Strided::lhs(&at, 0, 1, m));
        assert!(rowmaj.rows_in_place().is_some() && colmaj.rows_in_place().is_none());
        let rows = row_ptrs(&b, k, 0, n);
        let (rhs, bp, map) =
            (Strided::rhs(&b, 0, n, 1), RowPtrs { rows: &rows, n, pack: false }, ColumnMap { wp: n, ow: n });
        for act in FUSED_ACTS {
            let epi = Some(BiasAct { bias: Some(&bias[..m]), act });
            for threads in [1, 8] {
                let [mut c1, mut c2, mut r1, mut r2] = std::array::from_fn(|_| vec![0f32; m * n]);
                gemm_ex(m, n, k, &rowmaj, &rhs, &mut c1, n, false, threads, epi);
                gemm_ex(m, n, k, &colmaj, &rhs, &mut c2, n, false, threads, epi);
                gemm_rows(m, k, &rowmaj, &bp, &mut r1, map, threads, epi);
                gemm_rows(m, k, &colmaj, &bp, &mut r2, map, threads, epi);
                assert_bits_eq(&c1, &c2, &format!("{m}x{n}x{k} {act:?} t={threads} c"));
                assert_bits_eq(&r1, &r2, &format!("{m}x{n}x{k} {act:?} t={threads} r"));
                if m == 64 {
                    r2.fill(f32::NAN);
                    gemm_rows(m, k, &colmaj, &RowPtrs { pack: true, ..bp }, &mut r2, map, threads, epi);
                    assert_bits_eq(&r1, &r2, &format!("gathered B with packed A, {act:?} t={threads}"));
                }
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
            let (arows, b) = (hash_data(MR * kc, 11), hash_data(kc * NR, 12));
            let brows = row_ptrs(&b, kc, 0, NR);
            for mr in 1..=MR {
                let pa = pack_a_panels(&arows, 0, mr, kc);
                let ap: [*const f32; MR] =
                    std::array::from_fn(|i| arows[if i < mr { i } else { 0 } * kc..].as_ptr());
                for act in FUSED_ACTS {
                    let (re, prior) = (RegEpi { bias, act }, hash_data(MR * NR, 13));
                    let (mut want, mut got_r, mut got_a) = (prior.clone(), prior.clone(), prior);
                    // SAFETY: panels, row pointers and blocks are sized as required.
                    unsafe {
                        kern(kc, pa.as_ptr(), b.as_ptr(), want.as_mut_ptr(), NR, mr, NR, true, Some(&re));
                        rakern(kc, &ap, brows.as_ptr(), 0, got_r.as_mut_ptr(), NR, mr, true, Some(&re));
                        akern(kc, &ap, b.as_ptr(), got_a.as_mut_ptr(), NR, mr, NR, true, Some(&re));
                    }
                    assert_bits_eq(&got_r, &want, &format!("rows kc={kc} mr={mr} {act:?}"));
                    assert_bits_eq(&got_a, &want, &format!("arows kc={kc} mr={mr} {act:?}"));
                }
            }
        }
    }
}

#[test]
fn packed_a_strided_b_matches_packed_kernel_bitwise() {
    use super::kernel::{StridedBKernel, strided_b_kernel, strided_b_kernel_generic};
    for (kern, sbkern) in [
        (kernel_generic as Kernel, strided_b_kernel_generic as StridedBKernel),
        (kernel(), strided_b_kernel()),
    ] {
        for kc in [0, 1, 2, 3, 4, 5, 41] {
            let (pa, b_packed, ldb) = (hash_data(kc * MR, 21), hash_data(kc * NR, 22), 3 * NR);
            let mut b_strided = vec![f32::NAN; kc * ldb];
            (0..kc).for_each(|p| {
                b_strided[p * ldb + NR..p * ldb + 2 * NR].copy_from_slice(&b_packed[p * NR..(p + 1) * NR])
            });
            for mr in 1..=MR {
                for acc in [false, true] {
                    let prior = hash_data(MR * NR, 23);
                    let (mut want, mut got) = (prior.clone(), prior);
                    // SAFETY: panels and strided B block are sized as required.
                    unsafe {
                        kern(kc, pa.as_ptr(), b_packed.as_ptr(), want.as_mut_ptr(), NR, mr, NR, acc, None);
                        let b_ptr = if kc == 0 { b_strided.as_ptr() } else { b_strided.as_ptr().add(NR) };
                        sbkern(kc, pa.as_ptr(), b_ptr, ldb, got.as_mut_ptr(), NR, mr, acc);
                    }
                    assert_bits_eq(&got, &want, &format!("strided-B kc={kc} mr={mr} acc={acc}"));
                }
            }
        }
    }
    for &(m, n, k) in &[(1, 16, 0), (1, 16, 17), (5, 16, 300), (13, 32, 300), (18, 64, 64)] {
        let (a, b) = (hash_data(m * k, 31), hash_data(k * n, 32));
        let a_packed = pack_a_panels(&a, 0, m, k);
        let (mut got, mut want) = (vec![f32::NAN; m * n], vec![f32::NAN; m * n]);
        gemm_packed_a_strided_b_serial(m, n, k, &a_packed, &b, n, &mut got, n);
        sgemm(m, n, k, &a, k, 1, &b, n, 1, &mut want, n);
        assert_bits_eq(&got, &want, &format!("gemm_packed_a_strided_b_serial {m}x{n}x{k}"));
    }
}

#[test]
fn paired_panels_keep_partial_sums_and_trim_shifted_rows() {
    for &(m, k) in &[(13, KC + 33), (35, KC + 66)] {
        let (n, stride, ldc) = (82, 83, 85);
        let (a, b, bias) =
            (hash_data(m * k + 3, 14 + k as u32), hash_data(stride * k, 27 + m as u32), hash_data(m, 21));
        let at = transpose(&a[3..], m, k);
        let (weight, packed, rhs) =
            (Strided::lhs(&a, 3, k, 1), Strided::lhs(&at, 0, 1, m), Strided::rhs(&b, 1, stride, 1));
        let ptrs = row_ptrs(&b, k, 1, stride);

        for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu), Some(UnaryOp::Gelu)] {
            let (epi, init) = (Some(BiasAct { bias: Some(&bias), act }), hash_data(m * ldc, 6));
            let (mut single, mut row_actual, mut pack_actual) = (init.clone(), init.clone(), init);
            single_panel_gemm_ex(m, n, k, &weight, &b, 1, stride, &mut single, ldc, true, epi);
            gemm_ex(m, n, k, &weight, &rhs, &mut row_actual, ldc, true, 1, epi);
            gemm_ex(m, n, k, &packed, &rhs, &mut pack_actual, ldc, true, 1, epi);
            assert_bits_eq(&row_actual, &single, &format!("gemm_ex row-major {m}x{n}x{k} {act:?}"));
            assert_bits_eq(&pack_actual, &single, &format!("gemm_ex packed {m}x{n}x{k} {act:?}"));
        }

        let (epi, map) =
            (Some(BiasAct { bias: Some(&bias), act: Some(UnaryOp::Silu) }), ColumnMap { wp: 41, ow: 37 });
        let mut want = vec![0f32; m * n];
        single_panel_gemm_ex(m, n, k, &weight, &b, 1, stride, &mut want, n, false, epi);
        for pack_b in [false, true] {
            let rows = RowPtrs { rows: &ptrs, n, pack: pack_b };
            let (mut trimmed_row, mut trimmed_pack) =
                (vec![f32::NAN; m * map.ow * 2], vec![f32::NAN; m * map.ow * 2]);
            gemm_rows(m, k, &weight, &rows, &mut trimmed_row, map, 1, epi);
            gemm_rows(m, k, &packed, &rows, &mut trimmed_pack, map, 1, epi);
            assert!(trimmed_row.iter().all(|v| v.is_finite()));
            assert_bits_eq(&trimmed_row, &trimmed_pack, &format!("gemm_rows {m}x{n}x{k} pack={pack_b}"));
            for i in 0..m {
                for y in 0..2 {
                    assert_bits_eq(
                        &trimmed_row[i * map.ow * 2 + y * map.ow..][..map.ow],
                        &want[i * n + y * map.wp..][..map.ow],
                        &format!("gemm_rows trim i={i} y={y} pack={pack_b}"),
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn paired_panels_threshold_and_direct_kernel_parity() {
    use super::arows::{ARowsKernel, arows_kernel, continuation_kernel};
    let expected = crate::cpu::has_avx2_fma()
        && std::is_x86_feature_detected!("avx512f")
        && std::env::var_os("FOLO_GEMM_NO_AVX512").is_none_or(|v| v.is_empty() || v == "0");
    assert_eq!(uses_avx512(), expected);
    assert_eq!(pair::enabled(MR, NR * 2, pair::MIN_KC), expected);
    assert_eq!(pair::enabled(MR, NR * 2, pair::MIN_KC + 1), expected);
    assert!(!pair::enabled(MR - 1, NR * 2, KC));
    assert!(!pair::enabled(MR, NR * 2 - 1, KC));
    assert!(!pair::enabled(MR, NR * 2, pair::MIN_KC - 1));
    if !expected {
        return;
    }

    let (akern, ckern) = (arows_kernel(), continuation_kernel());
    let bias = [0.5f32, -1.0, 0.0, 2.0, -0.25, 1.0, -0.5, 0.75, 0.0, -1.25, 0.25];
    let row_ap = |a_row: &[f32], kc: usize, i: usize, mr: usize| -> [*const f32; MR] {
        std::array::from_fn(|r| a_row[(i + if r < mr { r } else { 0 }) * kc..].as_ptr())
    };
    let run_ref = |kfn: ARowsKernel,
                   (kc, m, ldc, acc): (usize, usize, usize, bool),
                   epi: Option<BiasAct<'_>>,
                   a_row: &[f32],
                   (b0, b1): (&[f32], &[f32]),
                   dst: &mut [f32]| unsafe {
        for i in (0..m).step_by(MR) {
            let (mr, ap) = (MR.min(m - i), row_ap(a_row, kc, i, MR.min(m - i)));
            let re = epi.map(|e| e.kernel_rows(i, mr));
            for (b, col) in [(b0, 0), (b1, NR)] {
                kfn(kc, &ap, b.as_ptr(), dst.as_mut_ptr().add(i * ldc + col), ldc, mr, NR, acc, re.as_ref());
            }
        }
    };
    unsafe fn run_pair<const STEP: usize, const SEED: bool>(
        (kc, m, ldc, acc): (usize, usize, usize, bool),
        epi: Option<BiasAct<'_>>,
        (b0, b1): (&[f32], &[f32]),
        dst: &mut [f32],
        ap: impl Fn(usize, usize) -> [*const f32; MR],
    ) {
        unsafe {
            pair::run::<STEP, SEED>(
                kc,
                ap,
                0..m,
                |p| (b0.as_ptr().add(p * NR), b1.as_ptr().add(p * NR)),
                dst.as_mut_ptr(),
                ldc,
                acc,
                epi,
            );
        }
    }
    for kc in [0, 1, 2, 3, 4, 5, 32, 33, 37] {
        for m in [1, 2, 5, MR, MR + 1, MR + 5] {
            let ldc = 2 * NR + 3;
            let a_row = hash_data(m * kc, 41 + kc as u32);
            let a_pack = pack_a_panels(&a_row, 0, m, kc);
            let (b0, b1, prior) = (
                hash_data(kc * NR, 51 + m as u32),
                hash_data(kc * NR, 61 + m as u32),
                hash_data(m * ldc, 71),
            );
            for acc in [false, true] {
                for act in FUSED_ACTS {
                    for with_bias in [false, true] {
                        let epi = (with_bias || act.is_some())
                            .then_some(BiasAct { bias: with_bias.then_some(&bias[..m]), act });
                        let (mut want, mut got_r, mut got_p) = (prior.clone(), prior.clone(), prior.clone());
                        run_ref(akern, (kc, m, ldc, acc), epi, &a_row, (&b0, &b1), &mut want);
                        // SAFETY: buffers sized for `m x (2 * NR)` with stride `ldc` and depth `kc`; AVX-512F verified.
                        unsafe {
                            run_pair::<1, false>((kc, m, ldc, acc), epi, (&b0, &b1), &mut got_r, |i, mr| {
                                row_ap(&a_row, kc, i, mr)
                            });
                            run_pair::<MR, false>((kc, m, ldc, acc), epi, (&b0, &b1), &mut got_p, |i, _| {
                                let s = a_pack.as_ptr().add((i / MR) * kc * MR);
                                std::array::from_fn(|r| s.add(r))
                            });
                        }
                        assert_bits_eq(
                            &got_r,
                            &want,
                            &format!("pair STEP=1 kc={kc} m={m} acc={acc} {act:?}"),
                        );
                        assert_bits_eq(
                            &got_p,
                            &want,
                            &format!("pair STEP=MR kc={kc} m={m} acc={acc} {act:?}"),
                        );
                    }
                }
            }
            let epi = Some(BiasAct { bias: Some(&bias[..m]), act: Some(UnaryOp::Silu) });
            let (mut want_s, mut got_s) = (prior.clone(), prior);
            run_ref(ckern, (kc, m, ldc, false), epi, &a_row, (&b0, &b1), &mut want_s);
            // SAFETY: `prior` is initialized across `m x ldc`, and AVX-512F is confirmed above.
            unsafe {
                run_pair::<1, true>((kc, m, ldc, false), epi, (&b0, &b1), &mut got_s, |i, mr| {
                    row_ap(&a_row, kc, i, mr)
                })
            };
            assert_bits_eq(&got_s, &want_s, &format!("pair SEED=true kc={kc} m={m}"));
        }
    }
}

#[test]
fn serial_product_pairs_keep_padding_and_unpaired_panel() {
    for k in [KC + 33, KC + 34] {
        let ((m, n), (ldb, ldc)) = ((MR + 1, 5 * NR), (5 * NR + 11, 5 * NR + 7));
        let (a, b) = (hash_data(m.div_ceil(MR) * MR * k, 193 + k as u32), hash_data(3 + k * ldb, 83));
        let (mut got, mut expected) = (hash_data(2 + m * ldc, 11), hash_data(2 + m * ldc, 11));
        for col in (0..n).step_by(NR) {
            gemm_packed_a_strided_b_serial(m, NR, k, &a, &b[3 + col..], ldb, &mut expected[2 + col..], ldc);
        }
        gemm_packed_a_strided_b_serial(m, n, k, &a, &b[3..], ldb, &mut got[2..], ldc);
        assert_bits_eq(&got, &expected, &format!("k={k}"));
    }
}

#[test]
fn arows_pairs_match_single_panel_bitwise() {
    for k in [KC + 33, KC + 64] {
        let ((m, n), (a_off, a_stride, ldc)) = ((13, 5 * NR + 2), (3, k + 5, 5 * NR + 6));
        let a_buf = hash_data(m * a_stride + a_off, 101 + k as u32);
        let a_ptrs = row_ptrs(&a_buf, m, 0, a_stride);
        let (panels, b_stride) = (n.div_ceil(NR), k * NR + 16);
        let b = hash_data(panels * b_stride, 202);
        for acc in [false, true] {
            let (mut got, mut expected) = (hash_data(m * ldc, 303), hash_data(m * ldc, 303));
            for q in 0..panels {
                let (col, nr) = (q * NR, NR.min(n - q * NR));
                gemm_arows(
                    m,
                    nr,
                    k,
                    &a_ptrs,
                    a_off,
                    &b[q * b_stride..],
                    b_stride,
                    &mut expected[col..],
                    ldc,
                    acc,
                );
            }
            gemm_arows(m, n, k, &a_ptrs, a_off, &b, b_stride, &mut got, ldc, acc);
            assert_bits_eq(&got, &expected, &format!("gemm_arows k={k} acc={acc}"));
        }
    }
}

#[test]
fn continue_pairs_seed_before_first_fma_bitwise() {
    for k in [33usize, 64] {
        let (m, n) = (13, 4 * NR);
        let mut a = vec![0f32; m * k];
        for i in 0..m {
            (a[i * k], a[i * k + 1]) = (-1e8, 1.0 + i as f32 * 0.25);
            for p in 2..k {
                a[i * k + p] = ((i * 7 + p) % 5) as f32 * 0.125;
            }
        }
        let (b, bias) = (vec![1f32; k * n], hash_data(m, 99));
        let (epi, lhs, rhs) = (
            BiasAct { bias: Some(&bias), act: Some(UnaryOp::Silu) },
            Strided::lhs(&a, 0, k, 1),
            Strided::rhs(&b, 0, n, 1),
        );
        let (mut got, mut want) = (vec![1e8f32; m * n], vec![0f32; m * n]);
        gemm_continue(m, n, k, &lhs, &rhs, &mut got, 1, epi);
        for col in (0..n).step_by(NR) {
            let mut c_col = vec![1e8f32; m * NR];
            gemm_continue(m, NR, k, &lhs, &Strided::rhs(&b, col, n, 1), &mut c_col, 1, epi);
            for i in 0..m {
                want[i * n + col..i * n + col + NR].copy_from_slice(&c_col[i * NR..(i + 1) * NR]);
            }
        }
        assert_bits_eq(&got, &want, &format!("gemm_continue k={k}"));
    }
}

#[test]
#[should_panic(expected = "gemm_arows: B too small")]
fn gemm_arows_rejects_wrapping_b_length() {
    let dummy = [0.0f32; 6];
    let a_ptrs = [dummy.as_ptr(); 6];
    let mut c = vec![0.0f32; 6 * 32];
    gemm_arows(6, 32, 1usize << 60, &a_ptrs, 0, &[], 0, &mut c, 32, false);
}

#[test]
fn paired_panels_match_across_thread_budgets_and_special_ieee() {
    let (m, n, k) = (65usize, 32usize, 513usize);
    let (a, b, bias) = (hash_data(m * k, 701), hash_data(k * n, 702), hash_data(m, 703));
    let (lhs, rhs, epi) = (
        Strided::lhs(&a, 0, k, 1),
        Strided::rhs(&b, 0, n, 1),
        Some(BiasAct { bias: Some(&bias), act: Some(UnaryOp::Silu) }),
    );
    let (mut c1, mut c8) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
    gemm_ex(m, n, k, &lhs, &rhs, &mut c1, n, false, 1, epi);
    gemm_ex(m, n, k, &lhs, &rhs, &mut c8, n, false, 8, epi);
    assert_bits_eq(&c1, &c8, "65x32x513 1-thread vs 8-thread parity");

    let (ms, ns, ks) = (MR + 1, 2 * NR, 33usize);
    let (mut a_sp, mut b_sp, mut init_sp) =
        (hash_data(ms * ks, 801), hash_data(ks * ns, 802), vec![-0.0f32; ms * ns]);
    (a_sp[0], a_sp[1], a_sp[ks], a_sp[2 * ks]) = (-0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN);
    (b_sp[0], b_sp[NR], b_sp[ns + 1], b_sp[2 * ns + NR + 2]) = (0.0, -0.0, 2.0, f32::INFINITY);
    (init_sp[0], init_sp[NR], init_sp[ns], init_sp[2 * ns + 3]) = (-0.0, 0.0, f32::NEG_INFINITY, f32::NAN);
    let (lhs_sp, rhs_sp) = (Strided::lhs(&a_sp, 0, ks, 1), Strided::rhs(&b_sp, 0, ns, 1));
    for acc in [false, true] {
        let (mut got, mut want) = (init_sp.clone(), init_sp.clone());
        gemm_ex(ms, ns, ks, &lhs_sp, &rhs_sp, &mut got, ns, acc, 1, None);
        single_panel_gemm_ex(ms, ns, ks, &lhs_sp, &b_sp, 0, ns, &mut want, ns, acc, None);
        assert_same_slice(&got, &want, &format!("special acc={acc}"));
    }
}

#[test]
fn b_panel_stride_avoids_4k_aliasing_and_packs_groups_bitwise() {
    assert_eq!(b_panel_stride(0), 0);
    for kc in 1..=KC + 4 {
        let ps = b_panel_stride(kc);
        assert!(
            ps >= kc * NR && ps.is_multiple_of(NR) && (ps / NR) % 2 == 1 && !(ps * 4).is_multiple_of(4096),
            "kc={kc} ps={ps}"
        );
    }
    for &(w, kc) in &[(1, 1), (16, 64), (17, 63), (128, 128), (135, 256), (512, 256), (529, 37)] {
        let (src, ps, panels) = (hash_data(kc * w, 901 + w as u32), b_panel_stride(kc), w.div_ceil(NR));
        let mut got = vec![f32::NAN; panels * ps];
        pack_rows_into_panels(w, kc, ps, &mut got, |kk| &src[kk * w..(kk + 1) * w]);
        for q in 0..panels {
            let (j0, nr) = (q * NR, NR.min(w - q * NR));
            for kk in 0..kc {
                for jj in 0..NR {
                    let want = if jj < nr { src[kk * w + j0 + jj] } else { 0.0 };
                    assert_eq!(
                        got[q * ps + kk * NR + jj].to_bits(),
                        want.to_bits(),
                        "w={w} kc={kc} q={q} kk={kk} jj={jj}"
                    );
                }
            }
        }
    }
}

#[test]
fn shared_b_pack_packed_a_direct_rows_and_mr1_are_bitwise_deterministic() {
    for &(m, n, k) in &[(1usize, 37usize, 65usize), (7, 513, 300), (256, 512, 260), (130, 1600, 260)] {
        let (a, b, bias) =
            (hash_data(m * k, 1101 + m as u32), hash_data(k * n, 1201 + n as u32), hash_data(m, 1301));
        let (lhs, rhs, a_packed, rows) = (
            Strided::lhs(&a, 0, k, 1),
            Strided::rhs(&b, 0, n, 1),
            pack_a_panels(&a, 0, m, k),
            row_ptrs(&b, k, 0, n),
        );
        let (bp, map) = (RowPtrs { rows: &rows, n, pack: false }, ColumnMap { wp: n, ow: n });
        for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)] {
            let (epi, mut ref_out) = (Some(BiasAct { bias: Some(&bias), act }), vec![f32::NAN; m * n]);
            gemm_ex(m, n, k, &lhs, &rhs, &mut ref_out, n, false, 1, epi);
            let want = bits(&ref_out);
            for threads in [1usize, 4, 8, 28] {
                let (got_ex, got_pa, got_rows) = with_threads(threads, || {
                    let [mut c1, mut c2, mut c3] = std::array::from_fn(|_| vec![f32::NAN; m * n]);
                    gemm_ex(m, n, k, &lhs, &rhs, &mut c1, n, false, threads, epi);
                    gemm_ex_packed_a(m, n, k, &a_packed, &rhs, &mut c2, n, false, threads, epi);
                    gemm_rows(m, k, &lhs, &bp, &mut c3, map, threads, epi);
                    (bits(&c1), bits(&c2), bits(&c3))
                });
                assert_eq!(
                    (got_ex, got_pa, got_rows),
                    (want.clone(), want.clone(), want.clone()),
                    "{m}x{n}x{k} {act:?} t={threads}"
                );
            }
        }
    }
    let (m, n, k) = (16_386usize, 19usize, 260usize);
    assert!(m.div_ceil(MR) * MR * KC > PACK_BUDGET && k > KC);
    let (a_t, b, bias) = (hash_data(k * m, 1401), hash_data(k * n, 1402), hash_data(m, 1403));
    let (lhs_t, rhs, rows) = (Strided::lhs(&a_t, 0, 1, m), Strided::rhs(&b, 0, n, 1), row_ptrs(&b, k, 0, n));
    let (bp, map) = (RowPtrs { rows: &rows, n, pack: false }, ColumnMap { wp: n, ow: n });
    for act in [Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)] {
        let epi = Some(BiasAct { bias: Some(&bias), act });
        let (mut want, mut got) = (vec![f32::NAN; m * n], vec![f32::NAN; m * n]);
        gemm_ex(m, n, k, &lhs_t, &rhs, &mut want, n, false, 4, epi);
        gemm_rows(m, k, &lhs_t, &bp, &mut got, map, 4, epi);
        assert_bits_eq(&got, &want, &format!("gemm_rows direct multi-superblock {act:?}"));
    }
}

#[test]
fn rows_of_a_tall_tile_do_not_depend_on_the_rows_beside_them() {
    // 6 rows alone are one block; together they are many, of A in place, packed here or packed before. The last depth
    // block of the first two is too shallow to cut, and so is all of the third. The last has one row more than eleven
    // full blocks, and two full panels of columns.
    for (m, n, k, ldc) in [(611, 37, 300, 40), (1030, 17, 257, 17), (97, 64, 40, 64), (529, 37, 256, 40)] {
        let (a, b, bias) = (hash_data(m * k, 51), hash_data(k * n, 52), hash_data(m, 53));
        let (at, init) = (transpose(&a, m, k), hash_data(m * ldc, 54));
        let rhs = Strided::rhs(&b, 0, n, 1);
        let mut packed = vec![0f32; m.div_ceil(MR) * MR * k];
        for (p, dst) in packed.chunks_exact_mut(MR * k).enumerate() {
            Strided::lhs(&a, 0, k, 1).pack(p * MR, MR.min(m - p * MR), 0, k, MR, dst);
        }
        for (acc, act) in [
            (false, None),
            (true, Some(UnaryOp::Silu)),
            (false, Some(UnaryOp::Relu)),
            (true, Some(UnaryOp::Tanh)),
        ] {
            let epi = BiasAct { bias: Some(&bias), act };
            let mut want = init.clone();
            for i in (0..m).step_by(MR) {
                let (rows, bias) = (MR.min(m - i), &bias[i..]);
                let lhs = Strided::lhs(&a, i * k, k, 1);
                let epi = Some(BiasAct { bias: Some(bias), act });
                gemm_ex(rows, n, k, &lhs, &rhs, &mut want[i * ldc..], ldc, acc, 1, epi);
            }
            for threads in [1, 4] {
                let what = format!("{m}x{n}x{k}, add {acc}, {act:?}, {threads} threads");
                for (lhs, how) in
                    [(Strided::lhs(&a, 0, k, 1), "in place"), (Strided::lhs(&at, 0, 1, m), "packed")]
                {
                    let mut got = init.clone();
                    with_threads(threads, || {
                        gemm_ex(m, n, k, &lhs, &rhs, &mut got, ldc, acc, threads, Some(epi))
                    });
                    assert_bits_eq(&got, &want, &format!("{what}, A {how}"));
                }
                let mut got = init.clone();
                with_threads(threads, || {
                    gemm_ex_packed_a(m, n, k, &packed, &rhs, &mut got, ldc, acc, threads, Some(epi))
                });
                assert_bits_eq(&got, &want, &format!("{what}, A packed before"));
            }
        }
    }
}

#[test]
fn blocks_of_a_tall_tile_are_balanced_panels() {
    for rows in 1..3000 {
        let blocks: Vec<_> = blocked::row_blocks(rows).collect();
        assert!(blocks[0].start == 0 && blocks[blocks.len() - 1].end == rows);
        assert!(blocks.windows(2).all(|b| b[0].end == b[1].start && b[1].start.is_multiple_of(MR)), "{rows}");
        // `run_tile_kb` cuts tiles of more than 512 rows.
        let least = if rows > 512 { 37 } else { 1 };
        assert!(blocks.iter().all(|b| (least..=48).contains(&b.len())), "{rows}: {blocks:?}");
    }
}

#[test]
fn a_continued_tall_product_does_not_depend_on_its_row_blocks() {
    let (m, n, k) = (529, 2 * NR, KC);
    let (a, b, bias) = (hash_data(m * k, 61), hash_data(k * n, 62), hash_data(m, 63));
    let (init, rhs) = (hash_data(m * n, 64), Strided::rhs(&b, 0, n, 1));
    let epi = |from: usize| BiasAct { bias: Some(&bias[from..]), act: Some(UnaryOp::Silu) };
    let mut want = init.clone();
    for i in (0..m).step_by(MR) {
        let rows = MR.min(m - i);
        let c = &mut want[i * n..(i + rows) * n];
        gemm_continue(rows, n, k, &Strided::lhs(&a, i * k, k, 1), &rhs, c, 1, epi(i));
    }
    for threads in [1, 4] {
        let mut got = init.clone();
        with_threads(threads, || {
            gemm_continue(m, n, k, &Strided::lhs(&a, 0, k, 1), &rhs, &mut got, threads, epi(0));
        });
        assert_bits_eq(&got, &want, &format!("{threads} threads"));
    }
}
