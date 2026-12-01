use super::*;

fn serial_index_add(out: &mut [f32], (outer, d, inner): (usize, usize, usize), idx: &[usize], src: &[f32]) {
    let n = idx.len();
    for o in 0..outer {
        for (i, &j) in idx.iter().enumerate() {
            for k in 0..inner {
                out[(o * d + j) * inner + k] += src[(o * n + i) * inner + k];
            }
        }
    }
}

fn serial_scatter_add(
    out: &mut [f32],
    (outer, d, inner): (usize, usize, usize),
    idx: &[usize],
    src: &[f32],
    di: usize,
) {
    for o in 0..outer {
        for i in 0..di {
            for k in 0..inner {
                let e = (o * di + i) * inner + k;
                out[(o * d + idx[e]) * inner + k] += src[e];
            }
        }
    }
}

fn vals(n: usize, seed: u64) -> Vec<f32> {
    let mut r = crate::rng::Rng::seed(seed);
    (0..n).map(|_| r.uniform(-1.0, 1.0) * 1e3f32.powf(r.uniform(-1.0, 1.0))).collect()
}

fn eq_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn to_usize_avx2_matches_scalar_and_reports_first_oob() {
    for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33, PAR_MIN + 19] {
        let size = 100usize;
        let idx_i64: Vec<i64> = (0..len).map(|i| (i % size) as i64).collect();
        let idx_u32: Vec<u32> = (0..len).map(|i| (i % size) as u32).collect();
        assert_eq!(to_usize_i64("t", &idx_i64, size).unwrap(), to_usize_scalar("t", &idx_i64, size).unwrap());
        assert_eq!(to_usize_u32("t", &idx_u32, size).unwrap(), to_usize_scalar("t", &idx_u32, size).unwrap());
        if len > 0 {
            for bad_pos in [0usize, len / 2, len - 1] {
                let mut bad_i = idx_i64.clone();
                (bad_i[bad_pos], bad_i[len - 1]) = (if bad_pos % 2 == 0 { -1 } else { size as i64 }, -99);
                assert_eq!(
                    to_usize_i64("t", &bad_i, size).unwrap_err().to_string(),
                    to_usize_scalar("t", &bad_i, size).unwrap_err().to_string()
                );
                let mut bad_u = idx_u32.clone();
                (bad_u[bad_pos], bad_u[len - 1]) = (size as u32, u32::MAX);
                assert_eq!(
                    to_usize_u32("t", &bad_u, size).unwrap_err().to_string(),
                    to_usize_scalar("t", &bad_u, size).unwrap_err().to_string()
                );
            }
        }
    }
    assert!(to_usize_i64("t", &[], 0).unwrap().is_empty() && to_usize_u32("t", &[], 0).unwrap().is_empty());
    assert!(to_usize_i64("t", &[0], 0).is_err() && to_usize_u32("t", &[0], 0).is_err());
}

#[test]
fn gather_and_index_select_f32_match_generic_bitwise() {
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
}

#[test]
fn parallel_accumulation_and_avx2_scatter_add_are_bitwise_serial() {
    let mut r = crate::rng::Rng::seed(7);
    for &(outer, d, inner, n) in
        &[(1, 50, 4096, 300), (3, 1000, 64, 2000), (1, 100_000, 8, 16), (2, 64, 1, 70_000)]
    {
        let idx: Vec<usize> = (0..n).map(|_| (r.next_u64() % d as u64) as usize).collect();
        let (src, base) = (vals(outer * n * inner, 1), vals(outer * d * inner, 2));
        let mut want = base.clone();
        serial_index_add(&mut want, (outer, d, inner), &idx, &src);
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
        serial_scatter_add(&mut want, (outer, d, inner), &idx, &src, di);
        assert!(eq_bits(&want, &scatter_add(&base, (outer, d, inner), &idx, &src, di)));
    }
    for &(outer, d, inner, di) in &[(1, 1, 1, 40_000), (1, 2, 128, 300), (40, 1, 1, 1000), (2, 4, 17, 9)] {
        let got = scatter_add(
            &vec![-0.0; outer * d * inner],
            (outer, d, inner),
            &vec![0; outer * di * inner],
            &vec![-0.0; outer * di * inner],
            di,
        );
        assert!(got.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
    }
    let got = index_add(&vec![-0.0; 4 * 64], (1, 4, 64), &vec![1; 1000], &vec![-0.0; 1000 * 64]);
    assert!(got.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
}

#[test]
fn empty_offset_f32_views_do_not_panic_in_index_select_or_gather() {
    use crate::backend::{Backend, View};
    use crate::{CpuStorage, Layout, Shape, Storage};

    let backend = crate::cpu::CpuBackend;
    let x_empty = Storage::Cpu(CpuStorage::F32(vec![]));
    let l_empty = Layout::new(Shape::new(&[0, 4]), vec![4, 1].into(), 10);
    let idx_s = Storage::Cpu(CpuStorage::I64(vec![0, 2]));
    let l_idx = Layout::contiguous(Shape::new(&[2]));
    assert_eq!(
        backend.index_select(View::new(&x_empty, &l_empty), 1, View::new(&idx_s, &l_idx)).unwrap().len(),
        0
    );
    let idx_empty = Storage::Cpu(CpuStorage::I64(vec![]));
    let l_gidx = Layout::new(Shape::new(&[0, 2]), vec![2, 1].into(), 7);
    assert_eq!(
        backend.gather(View::new(&x_empty, &l_empty), 1, View::new(&idx_empty, &l_gidx)).unwrap().len(),
        0
    );
}
