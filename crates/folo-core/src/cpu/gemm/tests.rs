//! GEMM unit tests: results against a naive `f64` GEMM on odd sizes and transposed operands, stride overflow
//! checks, portable vs dispatched micro-kernels, register epilogue bit parity, and in-place A / strided-B parity.

use super::kernel::{Kernel, kernel, kernel_generic};
use super::*;

const FUSED_ACTS: [Option<UnaryOp>; 5] =
    [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu), Some(UnaryOp::LeakyRelu(0.1)), Some(UnaryOp::Hardswish)];

#[test]
fn large_work_estimates_still_plan_parallel_tiles() {
    // A 127-channel suffix on a 128 × 132112 image projection exceeds
    // 32-bit arithmetic even though its output is only about 65 MiB.
    let expected = usize::try_from(4_295_225_344u64).unwrap_or(usize::MAX);
    assert_eq!(gemm_flops(128, 132_112, 127), expected);
    // Trigger the same overflow on the host without allocating the matrices.
    let k = usize::MAX / (2 * 256 * 512) + 1;
    assert_eq!(gemm_flops(256, 512, k), usize::MAX);
    let (rows, cols) = blocked::plan_tiles(256, 512, k, 4).tiles();
    assert!(rows * cols > 1);
}

fn naive(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    (0..m)
        .flat_map(|i| {
            (0..n).map(move |j| (0..k).map(|p| a[i * k + p] as f64 * b[p * n + j] as f64).sum::<f64>() as f32)
        })
        .collect()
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
        for (ab, rsa, csa, bb, rsb, csb) in [(&a, k, 1, &b, n, 1), (&at, 1, m, &bt, 1, k)] {
            let mut c = vec![0f32; m * n];
            sgemm(m, n, k, ab, rsa, csa, bb, rsb, csb, &mut c, n);
            assert!(c.iter().zip(&want).all(|(x, y)| (x - y).abs() <= 1e-3 * (1.0 + y.abs())), "{m}x{n}x{k}");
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
        ((data(9 * MR, 3), data(9 * NR, 4)), (vec![1f32; MR * NR], vec![1f32; MR * NR]));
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
    let (a, b, mut prior) = (data(kc * MR, 5), data(kc * NR, 6), data(MR * NR, 7));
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
                        let ok = fused
                            .iter()
                            .zip(&want)
                            .all(|(x, y)| (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits());
                        assert!(ok, "mr {mr} nr {nr} acc {acc} act {act:?} bias {with_bias}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_in_place_is_bitwise_the_packed_path() {
    let (bias, split) = (data(64, 9), [(16, 16, 4096), (8, 64, 4096)]);
    assert!(split.iter().all(|&(m, n, k)| super::blocked::k_split_parts(m, n, k) > 1));
    for &(m, n, k) in [(13, 37, 5), (6, 16, 256), (13, 37, 300), (64, 50, 600)].iter().chain(&split) {
        let (a, b) = (data(m * k, 1), data(k * n, 2));
        let at = transpose(&a, m, k);
        let (rowmaj, colmaj) = (Strided::lhs(&a, 0, k, 1), Strided::lhs(&at, 0, 1, m));
        assert!(rowmaj.rows_in_place().is_some() && colmaj.rows_in_place().is_none());
        let rows: Vec<_> = (0..k).map(|p| b[p * n..].as_ptr()).collect();
        let rhs = Strided::rhs(&b, 0, n, 1);
        let bp = RowPtrs { rows: &rows, n, pack: false };
        let map = ColumnMap { wp: n, ow: n };
        for act in FUSED_ACTS {
            let epi = Some(BiasAct { bias: Some(&bias[..m]), act });
            for threads in [1, 8] {
                let [mut c1, mut c2, mut r1, mut r2] = std::array::from_fn(|_| vec![0f32; m * n]);
                gemm_ex(m, n, k, &rowmaj, &rhs, &mut c1, n, false, threads, epi);
                gemm_ex(m, n, k, &colmaj, &rhs, &mut c2, n, false, threads, epi);
                gemm_rows(m, k, &rowmaj, &bp, &mut r1, map, threads, epi);
                gemm_rows(m, k, &colmaj, &bp, &mut r2, map, threads, epi);
                assert_eq!((bits(&c1), bits(&r1)), (bits(&c2), bits(&r2)), "{m}x{n}x{k} {act:?} t={threads}");
                if m == 64 {
                    let packed = RowPtrs { pack: true, ..bp };
                    r2.fill(f32::NAN);
                    gemm_rows(m, k, &colmaj, &packed, &mut r2, map, threads, epi);
                    assert_eq!(bits(&r1), bits(&r2), "gathered B with packed A, {act:?} t={threads}");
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
            let (arows, b) = (data(MR * kc, 11), data(kc * NR, 12));
            let brows: Vec<_> = (0..kc).map(|p| b[p * NR..].as_ptr()).collect();
            for mr in 1..=MR {
                let a_s = arows.as_slice();
                let pa: Vec<_> = (0..kc)
                    .flat_map(|p| (0..MR).map(move |i| if i < mr { a_s[i * kc + p] } else { 0.0 }))
                    .collect();
                let ap: [*const f32; MR] =
                    std::array::from_fn(|i| arows[if i < mr { i } else { 0 } * kc..].as_ptr());
                for act in FUSED_ACTS {
                    let (re, prior) = (RegEpi { bias, act }, data(MR * NR, 13));
                    let (mut want, mut got_r, mut got_a) = (prior.clone(), prior.clone(), prior);
                    // SAFETY: panels, row pointers and blocks are sized as required.
                    unsafe {
                        kern(kc, pa.as_ptr(), b.as_ptr(), want.as_mut_ptr(), NR, mr, NR, true, Some(&re));
                        rakern(kc, &ap, brows.as_ptr(), 0, got_r.as_mut_ptr(), NR, mr, true, Some(&re));
                        akern(kc, &ap, b.as_ptr(), got_a.as_mut_ptr(), NR, mr, NR, true, Some(&re));
                    }
                    let want_b = bits(&want);
                    assert_eq!(
                        (bits(&got_r), bits(&got_a)),
                        (want_b.clone(), want_b),
                        "kc={kc} mr={mr} {act:?}"
                    );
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
            let (pa, b_packed, ldb) = (data(kc * MR, 21), data(kc * NR, 22), 3 * NR);
            let mut b_strided = vec![f32::NAN; kc * ldb];
            (0..kc).for_each(|p| {
                b_strided[p * ldb + NR..p * ldb + 2 * NR].copy_from_slice(&b_packed[p * NR..(p + 1) * NR])
            });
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
                    assert_eq!(bits(&got), bits(&want), "strided-B kc={kc} mr={mr} acc={acc}");
                }
            }
        }
    }
    for &(m, n, k) in &[(1, 16, 0), (1, 16, 17), (5, 16, 300), (13, 32, 300), (18, 64, 64)] {
        let (a, b) = (data(m * k, 31), data(k * n, 32));
        let mut a_packed = vec![0f32; m.div_ceil(MR) * k * MR];
        for i in 0..m {
            (0..k).for_each(|kk| a_packed[((i / MR) * k + kk) * MR + (i % MR)] = a[i * k + kk]);
        }
        let (mut got, mut want) = (vec![f32::NAN; m * n], vec![f32::NAN; m * n]);
        gemm_packed_a_strided_b_serial(m, n, k, &a_packed, &b, n, &mut got, n);
        sgemm(m, n, k, &a, k, 1, &b, n, 1, &mut want, n);
        assert_eq!(bits(&got), bits(&want), "gemm_packed_a_strided_b_serial {m}x{n}x{k}");
    }
}

#[test]
fn paired_panels_keep_partial_sums_and_trim_shifted_rows() {
    // Two complete pairs, one full panel, and two trailing columns.
    // Exercise both row-major (`ARows`) and transposed (packed A) paths, odd and even K,
    // both in-place and gathered `gemm_rows`, and fused + unfused epilogues.
    for &(m, k) in &[(13, KC + 33), (35, KC + 66)] {
        let (n, stride, ldc) = (82, 83, 85);
        let a = data(m * k + 3, 14 + k as u32);
        let at = transpose(&a[3..], m, k);
        let weight = Strided::lhs(&a, 3, k, 1);
        let packed = Strided::lhs(&at, 0, 1, m);
        let b = data(stride * k, 27 + m as u32);
        let rhs = Strided::rhs(&b, 1, stride, 1);
        let ptrs: Vec<_> = (0..k).map(|p| b[p * stride + 1..].as_ptr()).collect();
        let bias = data(m, 21);

        for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Relu), Some(UnaryOp::Gelu)] {
            let epi = Some(BiasAct { bias: Some(&bias), act });
            let init = data(m * ldc, 6);
            // Single-panel reference: each call has width <= NR so `pair::enabled` is always false.
            let mut single = init.clone();
            for col in (0..n).step_by(NR) {
                let nr = NR.min(n - col);
                let rhs_col = Strided::rhs(&b, 1 + col, stride, 1);
                gemm_ex(m, nr, k, &weight, &rhs_col, &mut single[col..], ldc, true, 1, epi);
            }
            let (mut row_actual, mut pack_actual) = (init.clone(), init);
            gemm_ex(m, n, k, &weight, &rhs, &mut row_actual, ldc, true, 1, epi);
            gemm_ex(m, n, k, &packed, &rhs, &mut pack_actual, ldc, true, 1, epi);
            assert_eq!(bits(&row_actual), bits(&single), "gemm_ex row-major {m}x{n}x{k} {act:?}");
            assert_eq!(bits(&pack_actual), bits(&single), "gemm_ex packed {m}x{n}x{k} {act:?}");
        }

        let epi = Some(BiasAct { bias: Some(&bias), act: Some(UnaryOp::Silu) });
        let map = ColumnMap { wp: 41, ow: 37 };
        for pack_b in [false, true] {
            let rows = RowPtrs { rows: &ptrs, n, pack: pack_b };
            let mut trimmed_row = vec![f32::NAN; m * map.ow * 2];
            let mut trimmed_pack = trimmed_row.clone();
            gemm_rows(m, k, &weight, &rows, &mut trimmed_row, map, 1, epi);
            gemm_rows(m, k, &packed, &rows, &mut trimmed_pack, map, 1, epi);
            assert!(trimmed_row.iter().all(|v| v.is_finite()));
            assert_eq!(bits(&trimmed_row), bits(&trimmed_pack), "gemm_rows {m}x{n}x{k} pack={pack_b}");
            // Compare every kept column against a single-panel `gemm_ex` reference.
            let mut want = vec![0f32; m * n];
            for col in (0..n).step_by(NR) {
                let nr = NR.min(n - col);
                let rhs_col = Strided::rhs(&b, 1 + col, stride, 1);
                gemm_ex(m, nr, k, &weight, &rhs_col, &mut want[col..], n, false, 1, epi);
            }
            for i in 0..m {
                for y in 0..2 {
                    let got_slice = &trimmed_row[i * map.ow * 2 + y * map.ow..][..map.ow];
                    let want_slice = &want[i * n + y * map.wp..][..map.ow];
                    assert_eq!(bits(got_slice), bits(want_slice), "gemm_rows trim i={i} y={y} pack={pack_b}");
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn paired_panels_threshold_and_direct_kernel_parity() {
    use super::arows::{arows_kernel, continuation_kernel};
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
    for kc in [0, 1, 2, 3, 4, 5, 32, 33, 37] {
        for m in [1, 2, 5, MR, MR + 1, MR + 5] {
            let ldc = 2 * NR + 3;
            let a_row = data(m * kc, 41 + kc as u32);
            let mut a_pack = vec![0f32; m.div_ceil(MR) * kc * MR];
            for i in 0..m {
                for p in 0..kc {
                    a_pack[((i / MR) * kc + p) * MR + (i % MR)] = a_row[i * kc + p];
                }
            }
            let b0 = data(kc * NR, 51 + m as u32);
            let b1 = data(kc * NR, 61 + m as u32);
            let prior = data(m * ldc, 71);
            for acc in [false, true] {
                for act in FUSED_ACTS {
                    for with_bias in [false, true] {
                        let epi = (with_bias || act.is_some())
                            .then_some(BiasAct { bias: with_bias.then_some(&bias[..m]), act });
                        let (mut want, mut got_r, mut got_p) = (prior.clone(), prior.clone(), prior.clone());
                        // SAFETY: buffers sized for `m x (2 * NR)` with stride `ldc` and depth `kc`;
                        // `expected` confirmed AVX2 + FMA + AVX-512F support.
                        unsafe {
                            for i in (0..m).step_by(MR) {
                                let mr = MR.min(m - i);
                                let re = epi.map(|e| e.kernel_rows(i, mr));
                                let ap_r: [*const f32; MR] = std::array::from_fn(|r| {
                                    a_row[(i + if r < mr { r } else { 0 }) * kc..].as_ptr()
                                });
                                akern(
                                    kc,
                                    &ap_r,
                                    b0.as_ptr(),
                                    want.as_mut_ptr().add(i * ldc),
                                    ldc,
                                    mr,
                                    NR,
                                    acc,
                                    re.as_ref(),
                                );
                                akern(
                                    kc,
                                    &ap_r,
                                    b1.as_ptr(),
                                    want.as_mut_ptr().add(i * ldc + NR),
                                    ldc,
                                    mr,
                                    NR,
                                    acc,
                                    re.as_ref(),
                                );
                            }
                            pair::run::<1, false>(
                                kc,
                                |i, mr| {
                                    std::array::from_fn(|r| {
                                        a_row[(i + if r < mr { r } else { 0 }) * kc..].as_ptr()
                                    })
                                },
                                0..m,
                                |p| (b0.as_ptr().add(p * NR), b1.as_ptr().add(p * NR)),
                                got_r.as_mut_ptr(),
                                ldc,
                                acc,
                                epi,
                            );
                            pair::run::<MR, false>(
                                kc,
                                |i, _| {
                                    let s = a_pack.as_ptr().add((i / MR) * kc * MR);
                                    std::array::from_fn(|r| s.add(r))
                                },
                                0..m,
                                |p| (b0.as_ptr().add(p * NR), b1.as_ptr().add(p * NR)),
                                got_p.as_mut_ptr(),
                                ldc,
                                acc,
                                epi,
                            );
                        }
                        assert_eq!(bits(&got_r), bits(&want), "pair STEP=1 kc={kc} m={m} acc={acc} {act:?}");
                        assert_eq!(bits(&got_p), bits(&want), "pair STEP=MR kc={kc} m={m} acc={acc} {act:?}");
                    }
                }
            }
            // Verify SEED=true (`Destination::Continue`) parity against `continuation_kernel`.
            let epi = Some(BiasAct { bias: Some(&bias[..m]), act: Some(UnaryOp::Silu) });
            let (mut want_s, mut got_s) = (prior.clone(), prior);
            // SAFETY: `prior` is initialized across `m x ldc`, and AVX-512F is confirmed above.
            unsafe {
                for i in (0..m).step_by(MR) {
                    let mr = MR.min(m - i);
                    let re = epi.map(|e| e.kernel_rows(i, mr));
                    let ap_r: [*const f32; MR] =
                        std::array::from_fn(|r| a_row[(i + if r < mr { r } else { 0 }) * kc..].as_ptr());
                    ckern(
                        kc,
                        &ap_r,
                        b0.as_ptr(),
                        want_s.as_mut_ptr().add(i * ldc),
                        ldc,
                        mr,
                        NR,
                        false,
                        re.as_ref(),
                    );
                    ckern(
                        kc,
                        &ap_r,
                        b1.as_ptr(),
                        want_s.as_mut_ptr().add(i * ldc + NR),
                        ldc,
                        mr,
                        NR,
                        false,
                        re.as_ref(),
                    );
                }
                pair::run::<1, true>(
                    kc,
                    |i, mr| std::array::from_fn(|r| a_row[(i + if r < mr { r } else { 0 }) * kc..].as_ptr()),
                    0..m,
                    |p| (b0.as_ptr().add(p * NR), b1.as_ptr().add(p * NR)),
                    got_s.as_mut_ptr(),
                    ldc,
                    false,
                    epi,
                );
            }
            assert_eq!(bits(&got_s), bits(&want_s), "pair SEED=true kc={kc} m={m}");
        }
    }
}

#[test]
fn serial_product_pairs_keep_padding_and_unpaired_panel() {
    for k in [KC + 33, KC + 34] {
        let (m, n) = (MR + 1, 5 * NR);
        let (ldb, ldc) = (n + 11, n + 7);
        let a = data(m.div_ceil(MR) * MR * k, 193 + k as u32);
        let b = data(3 + k * ldb, 83);
        let mut got = data(2 + m * ldc, 11);
        let mut expected = got.clone();
        // One panel at a time exercises the ordinary kernel for every K block.
        for col in (0..n).step_by(NR) {
            gemm_packed_a_strided_b_serial(m, NR, k, &a, &b[3 + col..], ldb, &mut expected[2 + col..], ldc);
        }
        gemm_packed_a_strided_b_serial(m, n, k, &a, &b[3..], ldb, &mut got[2..], ldc);
        assert_eq!(bits(&got), bits(&expected), "k={k}");
    }
}

#[test]
fn arows_pairs_match_single_panel_bitwise() {
    for k in [KC + 33, KC + 64] {
        let (m, n) = (13, 5 * NR + 2);
        let (a_off, a_stride, ldc) = (3, k + 5, n + 4);
        let a_buf = data(m * a_stride + a_off, 101 + k as u32);
        let a_ptrs: Vec<_> = (0..m).map(|i| a_buf[i * a_stride..].as_ptr()).collect();
        let panels = n.div_ceil(NR);
        let b_stride = k * NR + 16;
        let b = data(panels * b_stride, 202);
        for acc in [false, true] {
            let mut got = data(m * ldc, 303);
            let mut expected = got.clone();
            for q in 0..panels {
                let col = q * NR;
                let nr = NR.min(n - col);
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
            assert_eq!(bits(&got), bits(&expected), "gemm_arows k={k} acc={acc}");
        }
    }
}

#[test]
fn continue_pairs_seed_before_first_fma_bitwise() {
    for k in [33usize, 64] {
        let (m, n) = (13, 4 * NR);
        let mut a = vec![0f32; m * k];
        for i in 0..m {
            a[i * k] = -1e8;
            a[i * k + 1] = 1.0 + i as f32 * 0.25;
            for p in 2..k {
                a[i * k + p] = ((i * 7 + p) % 5) as f32 * 0.125;
            }
        }
        let b = vec![1f32; k * n];
        let bias = data(m, 99);
        let epi = BiasAct { bias: Some(&bias), act: Some(UnaryOp::Silu) };
        let lhs = Strided::lhs(&a, 0, k, 1);
        let rhs = Strided::rhs(&b, 0, n, 1);
        let init = vec![1e8f32; m * n];
        let mut got = init.clone();
        gemm_continue(m, n, k, &lhs, &rhs, &mut got, 1, epi);
        // Single-panel reference (`n = NR` skips twin-column).
        let mut want = vec![0f32; m * n];
        for col in (0..n).step_by(NR) {
            let mut c_col = vec![1e8f32; m * NR];
            let rhs_col = Strided::rhs(&b, col, n, 1);
            gemm_continue(m, NR, k, &lhs, &rhs_col, &mut c_col, 1, epi);
            for i in 0..m {
                want[i * n + col..i * n + col + NR].copy_from_slice(&c_col[i * NR..(i + 1) * NR]);
            }
        }
        assert_eq!(bits(&got), bits(&want), "gemm_continue k={k}");
    }
}

#[test]
#[should_panic(expected = "gemm_arows: B too small")]
fn gemm_arows_rejects_wrapping_b_length() {
    let dummy = [0.0f32; 6];
    let a_ptrs: Vec<*const f32> = (0..6).map(|_| dummy.as_ptr()).collect();
    let mut c = vec![0.0f32; 6 * 32];
    gemm_arows(6, 32, 1usize << 60, &a_ptrs, 0, &[], 0, &mut c, 32, false);
}

#[test]
fn paired_panels_match_across_thread_budgets_and_special_ieee() {
    // 65 x 32 x 513 uses one paired column tile at 1 thread and two single-panel tiles at 8 threads.
    let (m, n, k) = (65usize, 32usize, 513usize);
    let a = data(m * k, 701);
    let b = data(k * n, 702);
    let bias = data(m, 703);
    let lhs = Strided::lhs(&a, 0, k, 1);
    let rhs = Strided::rhs(&b, 0, n, 1);
    let epi = Some(BiasAct { bias: Some(&bias), act: Some(UnaryOp::Silu) });
    let mut c1 = vec![0.0f32; m * n];
    let mut c8 = vec![0.0f32; m * n];
    gemm_ex(m, n, k, &lhs, &rhs, &mut c1, n, false, 1, epi);
    gemm_ex(m, n, k, &lhs, &rhs, &mut c8, n, false, 8, epi);
    assert_eq!(bits(&c1), bits(&c8), "65x32x513 1-thread vs 8-thread parity");

    // Special IEEE-754 values: exact bits for -0.0, +0.0, +/-Inf, and matching NaN classification.
    let (ms, ns, ks) = (MR + 1, 2 * NR, 33usize);
    let mut a_sp = data(ms * ks, 801);
    let mut b_sp = data(ks * ns, 802);
    let mut init_sp = vec![-0.0f32; ms * ns];
    a_sp[0] = -0.0;
    a_sp[1] = f32::INFINITY;
    a_sp[ks] = f32::NEG_INFINITY;
    a_sp[2 * ks] = f32::NAN;
    b_sp[0] = 0.0;
    b_sp[NR] = -0.0;
    b_sp[ns + 1] = 2.0;
    b_sp[2 * ns + NR + 2] = f32::INFINITY;
    init_sp[0] = -0.0;
    init_sp[NR] = 0.0;
    init_sp[ns] = f32::NEG_INFINITY;
    init_sp[2 * ns + 3] = f32::NAN;
    let lhs_sp = Strided::lhs(&a_sp, 0, ks, 1);
    let rhs_sp = Strided::rhs(&b_sp, 0, ns, 1);
    for acc in [false, true] {
        let mut got = init_sp.clone();
        let mut want = init_sp.clone();
        gemm_ex(ms, ns, ks, &lhs_sp, &rhs_sp, &mut got, ns, acc, 1, None);
        for col in (0..ns).step_by(NR) {
            let rhs_col = Strided::rhs(&b_sp, col, ns, 1);
            gemm_ex(ms, NR, ks, &lhs_sp, &rhs_col, &mut want[col..], ns, acc, 1, None);
        }
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "acc={acc}[{idx}]: expected NaN, got {g}");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "acc={acc}[{idx}]: {g} vs {w}");
            }
        }
    }
}

#[test]
fn b_panel_stride_avoids_4k_aliasing_and_packs_groups_bitwise() {
    assert_eq!(b_panel_stride(0), 0);
    for kc in 1..=KC + 4 {
        let ps = b_panel_stride(kc);
        assert!(ps >= kc * NR, "kc={kc} ps={ps}");
        assert!(ps.is_multiple_of(NR), "kc={kc} ps={ps} not cache-line aligned");
        assert_eq!((ps / NR) % 2, 1, "kc={kc} ps={ps} even cache-line multiple");
        assert_ne!((ps * 4) % 4096, 0, "kc={kc} ps={ps} 4K alias");
    }
    for &(w, kc) in &[(1, 1), (16, 64), (17, 63), (128, 128), (135, 256), (512, 256), (529, 37)] {
        let src = data(kc * w, 901 + w as u32);
        let ps = b_panel_stride(kc);
        let panels = w.div_ceil(NR);
        let mut got = vec![f32::NAN; panels * ps];
        pack_rows_into_panels(w, kc, ps, &mut got, |kk| &src[kk * w..(kk + 1) * w]);
        for q in 0..panels {
            let j0 = q * NR;
            let nr = NR.min(w - j0);
            for kk in 0..kc {
                for jj in 0..NR {
                    let v = got[q * ps + kk * NR + jj];
                    let want = if jj < nr { src[kk * w + j0 + jj] } else { 0.0 };
                    assert_eq!(v.to_bits(), want.to_bits(), "w={w} kc={kc} q={q} kk={kk} jj={jj}");
                }
            }
        }
    }
}

#[test]
fn shared_b_pack_packed_a_direct_rows_and_mr1_are_bitwise_deterministic() {
    // Shapes exercising:
    // - shared B-pack (tm >= 3, n = 512 -> 32 panels * 256 = 8192 at 28 threads)
    // - packed A vs ARows with partial MR (m = 1, 7, 130) and multi-KC (k = 300)
    // - direct `out` writes in `gemm_rows` (`map.ow == map.wp`)
    let cases = [(1usize, 37usize, 65usize), (7, 513, 300), (256, 512, 260), (130, 1600, 260)];
    for &(m, n, k) in &cases {
        let (a, b, bias) = (data(m * k, 1101 + m as u32), data(k * n, 1201 + n as u32), data(m, 1301));
        let lhs = Strided::lhs(&a, 0, k, 1);
        let rhs = Strided::rhs(&b, 0, n, 1);
        let a_packed = pack_a_panels(&a, 0, m, k);
        let rows: Vec<_> = (0..k).map(|p| b[p * n..].as_ptr()).collect();
        let bp = RowPtrs { rows: &rows, n, pack: false };
        let map = ColumnMap { wp: n, ow: n };
        for act in [None, Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)] {
            let epi = Some(BiasAct { bias: Some(&bias), act });
            let mut ref_out = vec![f32::NAN; m * n];
            gemm_ex(m, n, k, &lhs, &rhs, &mut ref_out, n, false, 1, epi);
            let want = bits(&ref_out);
            for threads in [1usize, 4, 8, 28] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let (got_ex, got_pa, got_rows) = pool.install(|| {
                    let mut c1 = vec![f32::NAN; m * n];
                    let mut c2 = vec![f32::NAN; m * n];
                    let mut c3 = vec![f32::NAN; m * n];
                    gemm_ex(m, n, k, &lhs, &rhs, &mut c1, n, false, threads, epi);
                    gemm_ex_packed_a(m, n, k, &a_packed, &rhs, &mut c2, n, false, threads, epi);
                    gemm_rows(m, k, &lhs, &bp, &mut c3, map, threads, epi);
                    (bits(&c1), bits(&c2), bits(&c3))
                });
                assert_eq!(got_ex, want, "gemm_ex {m}x{n}x{k} {act:?} t={threads}");
                assert_eq!(got_pa, want, "gemm_ex_packed_a {m}x{n}x{k} {act:?} t={threads}");
                assert_eq!(got_rows, want, "gemm_rows direct {m}x{n}x{k} {act:?} t={threads}");
            }
        }
    }
    // Multi-superblock (`sb.multi == true`) direct-out `gemm_rows` with transposed A (`ARows::of == None`
    // and `m.div_ceil(MR) * MR * KC > PACK_BUDGET`, forcing `ks = KC < k`).
    let (m, n, k) = (16_386usize, 19usize, 260usize);
    assert!(m.div_ceil(MR) * MR * KC > PACK_BUDGET && k > KC);
    let (a_t, b, bias) = (data(k * m, 1401), data(k * n, 1402), data(m, 1403));
    let lhs_t = Strided::lhs(&a_t, 0, 1, m);
    let rhs = Strided::rhs(&b, 0, n, 1);
    let rows: Vec<_> = (0..k).map(|p| b[p * n..].as_ptr()).collect();
    let bp = RowPtrs { rows: &rows, n, pack: false };
    let map = ColumnMap { wp: n, ow: n };
    for act in [Some(UnaryOp::Silu), Some(UnaryOp::Sigmoid)] {
        let epi = Some(BiasAct { bias: Some(&bias), act });
        let mut want = vec![f32::NAN; m * n];
        gemm_ex(m, n, k, &lhs_t, &rhs, &mut want, n, false, 4, epi);
        let mut got = vec![f32::NAN; m * n];
        gemm_rows(m, k, &lhs_t, &bp, &mut got, map, 4, epi);
        assert_eq!(bits(&got), bits(&want), "gemm_rows direct multi-superblock {act:?}");
    }
}
