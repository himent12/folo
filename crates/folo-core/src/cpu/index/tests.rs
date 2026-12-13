use super::*;

fn vals(n: usize, seed: u64) -> Vec<f32> {
    let mut r = crate::rng::Rng::seed(seed);
    (0..n).map(|_| r.uniform(-1.0, 1.0) * 1e3f32.powf(r.uniform(-1.0, 1.0))).collect()
}
fn eq_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn to_usize_gather_select_and_scatter_match_scalar_bitwise() {
    for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33, PAR_MIN + 19] {
        let (idx_i64, idx_u32): (Vec<i64>, Vec<u32>) =
            ((0..len).map(|i| (i % 100) as i64).collect(), (0..len).map(|i| (i % 100) as u32).collect());
        assert_eq!(to_usize_i64("t", &idx_i64, 100).unwrap(), to_usize_scalar("t", &idx_i64, 100).unwrap());
        assert_eq!(to_usize_u32("t", &idx_u32, 100).unwrap(), to_usize_scalar("t", &idx_u32, 100).unwrap());
        if len > 0 {
            for bad_pos in [0usize, len / 2, len - 1] {
                let (mut bi, mut bu) = (idx_i64.clone(), idx_u32.clone());
                (bi[bad_pos], bi[len - 1]) = (if bad_pos % 2 == 0 { -1 } else { 100 }, -99);
                (bu[bad_pos], bu[len - 1]) = (100, u32::MAX);
                assert_eq!(
                    to_usize_i64("t", &bi, 100).unwrap_err().to_string(),
                    to_usize_scalar("t", &bi, 100).unwrap_err().to_string()
                );
                assert_eq!(
                    to_usize_u32("t", &bu, 100).unwrap_err().to_string(),
                    to_usize_scalar("t", &bu, 100).unwrap_err().to_string()
                );
            }
        }
    }
    assert!(to_usize_i64("t", &[], 0).unwrap().is_empty() && to_usize_u32("t", &[], 0).unwrap().is_empty());
    assert!(to_usize_i64("t", &[0], 0).is_err() && to_usize_u32("t", &[0], 0).is_err());

    let mut r = crate::rng::Rng::seed(19);
    for &(outer, d, inner, n) in &[
        (1usize, 13, 1, 1),
        (1, 13, 1, 17),
        (3, 19, 1, 33),
        (2, 64, 1, PAR_MIN + 7),
        (40, 17, 1, 2000),
        (3, 19, 7, 11),
        (2, 32, 16, 15),
    ] {
        let (x, idx) = (
            vals(outer * d * inner, 11),
            (0..n).map(|_| (r.next_u64() % d as u64) as usize).collect::<Vec<_>>(),
        );
        assert!(eq_bits(
            &index_select_f32(&x, (outer, d, inner), &idx),
            &index_select(&x, (outer, d, inner), &idx)
        ));
    }
    for &(outer, d, inner, di) in &[
        (5usize, 11, 1, 1),
        (PAR_MIN + 5, 13, 1, 1),
        (3, 17, 1, 19),
        (2, 64, 1, PAR_MIN / 2 + 13),
        (64, 32, 1, 1024),
        (3, 11, 7, 5),
        (2, 17, 33, 9),
        (1, 256, 513, 128),
        (2, 16, 4097, 8),
    ] {
        let (x, idx) = (
            vals(outer * d * inner, 21),
            (0..outer * di * inner).map(|_| (r.next_u64() % d as u64) as usize).collect::<Vec<_>>(),
        );
        assert!(eq_bits(
            &gather_f32(&x, (outer, d, inner), &idx, di),
            &gather(&x, (outer, d, inner), &idx, di)
        ));
    }
    for &(outer, d, inner, n) in
        &[(1, 50, 4096, 300), (3, 1000, 64, 2000), (1, 100_000, 8, 16), (2, 64, 1, 70_000)]
    {
        let (idx, src, base) = (
            (0..n).map(|_| (r.next_u64() % d as u64) as usize).collect::<Vec<_>>(),
            vals(outer * n * inner, 1),
            vals(outer * d * inner, 2),
        );
        let mut want = base.clone();
        for o in 0..outer {
            for (i, &j) in idx.iter().enumerate() {
                for k in 0..inner {
                    want[(o * d + j) * inner + k] += src[(o * n + i) * inner + k];
                }
            }
        }
        assert!(eq_bits(&want, &index_add(&base, (outer, d, inner), &idx, &src)));
    }
    for &(outer, d, inner, di) in &[
        (1, 5, 7, 13),
        (2, 9, 8, 17),
        (2, 9, 9, 17),
        (3, 11, 17, 23),
        (64, 10, 64, 20),
        (2, 30, 4096, 40),
        (1, 13, 65, 600),
        (1, 500, 1, 100_000),
        (3, 7, 3, 9000),
    ] {
        let mut idx = vec![0usize; outer * di * inner];
        for o in 0..outer {
            for i in 0..di {
                let row = &mut idx[(o * di + i) * inner..(o * di + i + 1) * inner];
                if i % 3 == 0 {
                    row.fill((r.next_u64() % d as u64) as usize);
                } else {
                    row.iter_mut().for_each(|slot| *slot = (r.next_u64() % d as u64) as usize);
                }
            }
        }
        let (src, base) = (vals(idx.len(), 3), vals(outer * d * inner, 4));
        let mut want = base.clone();
        for o in 0..outer {
            for i in 0..di {
                for k in 0..inner {
                    let e = (o * di + i) * inner + k;
                    want[(o * d + idx[e]) * inner + k] += src[e];
                }
            }
        }
        assert!(eq_bits(&want, &scatter_add(&base, (outer, d, inner), &idx, &src, di)));
    }
    for &(outer, d, inner, di) in &[(1, 1, 1, 40_000), (1, 2, 128, 300), (40, 1, 1, 1000), (2, 4, 17, 9)] {
        assert!(
            scatter_add(
                &vec![-0.0; outer * d * inner],
                (outer, d, inner),
                &vec![0; outer * di * inner],
                &vec![-0.0; outer * di * inner],
                di
            )
            .iter()
            .all(|v| v.to_bits() == (-0.0f32).to_bits())
        );
    }
    assert!(
        index_add(&vec![-0.0; 256], (1, 4, 64), &vec![1; 1000], &vec![-0.0; 64_000])
            .iter()
            .all(|v| v.to_bits() == (-0.0f32).to_bits())
    );

    // Empty offset F32 views do not panic in index_select or gather.
    use crate::backend::{Backend, View};
    use crate::{CpuStorage, Layout, Shape, Storage};
    let (be, xe, le) = (
        crate::cpu::CpuBackend,
        Storage::Cpu(CpuStorage::F32(vec![])),
        Layout::new(Shape::new(&[0, 4]), vec![4, 1].into(), 10),
    );
    assert_eq!(
        be.index_select(
            View::new(&xe, &le),
            1,
            View::new(&Storage::Cpu(CpuStorage::I64(vec![0, 2])), &Layout::contiguous(Shape::new(&[2])))
        )
        .unwrap()
        .len(),
        0
    );
    assert_eq!(
        be.gather(
            View::new(&xe, &le),
            1,
            View::new(
                &Storage::Cpu(CpuStorage::I64(vec![])),
                &Layout::new(Shape::new(&[0, 2]), vec![2, 1].into(), 7)
            )
        )
        .unwrap()
        .len(),
        0
    );
}
