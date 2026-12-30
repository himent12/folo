//! `index_select`, `index_add`, `gather`, `scatter_add` and `topk`.

use folo_core::{DType, Tensor};

use super::fixtures::{FreshCtx, assert_same, check, check_one, dev, randn};
use crate::GpuContext;
use crate::kernels::strided::{self, Indices};
use crate::tests::{Rng, gpu, on_dev, read_pod, upload_pod};

#[test]
fn index_ops() {
    let (dev, x) = (dev!(), randn(&[4, 5, 3], 80));
    let (idx, idx32) = (
        Tensor::from_slice(&[4i64, 0, 2, 2, 1], [5]).unwrap(),
        Tensor::from_slice(&[3u32, 3, 0], [3]).unwrap(),
    );
    check(dev, &[x.clone(), idx.clone()], 0.0, 1e-6, "index_select dim 1", |v| v[0].index_select(1, &v[1]));
    check(dev, &[x.clone(), idx32], 0.0, 1e-6, "index_select u32 dim 0", |v| v[0].index_select(0, &v[1]));
    check(dev, &[x.clone(), idx, randn(&[4, 5, 3], 81)], 1e-6, 1e-5, "index_add dup", |v| {
        v[0].index_add(1, &v[1], &v[2])
    });
    let gi = Tensor::from_slice(&[0i64, 2, 1, 1, 0, 2, 2, 2, 1, 0, 0, 1], [4, 1, 3]).unwrap();
    check(dev, &[x.clone(), gi.clone()], 0.0, 1e-6, "gather dim 1", |v| v[0].gather(1, &v[1]));
    check(dev, &[x.clone(), gi, randn(&[4, 1, 3], 82)], 1e-6, 1e-5, "scatter_add", |v| {
        v[0].scatter_add(1, &v[1], &v[2])
    });
    let gi2 = Tensor::from_slice(&[4i64, 4, 0, 1, 1, 1], [1, 2, 3])
        .unwrap()
        .broadcast_to([4, 2, 3])
        .unwrap()
        .contiguous()
        .unwrap();
    check(dev, &[x, gi2, randn(&[4, 2, 3], 83)], 1e-6, 1e-5, "scatter_add coll", |v| {
        v[0].scatter_add(1, &v[1], &v[2])
    });

    let ints = Tensor::arange_i64(0, 20).reshape([4, 5]).unwrap();
    let ii = Tensor::from_slice(&[1i64, 1, 3], [3]).unwrap();
    assert_same(
        &on_dev(ints.clone(), dev).index_select(1, &on_dev(ii.clone(), dev)).unwrap(),
        &ints.index_select(1, &ii).unwrap(),
        "index_select i64",
    );
    let (bytes, g3) = (
        ints.to_dtype(DType::U8).unwrap(),
        Tensor::from_slice(&[4i64, 0, 3, 1, 2, 2, 0, 0], [4, 2]).unwrap(),
    );
    assert_same(
        &on_dev(bytes.clone(), dev).gather(1, &on_dev(g3.clone(), dev)).unwrap(),
        &bytes.gather(1, &g3).unwrap(),
        "gather u8",
    );
    let t = Tensor::from_slice(&[1.0f32, 5.0, 3.0, 5.0, 2.0, 0.0, -1.0, 4.0, 4.0, -0.0, 0.0, 9.0], [3, 4])
        .unwrap();
    for (k, largest) in [(2usize, true), (3, false), (4, true)] {
        let ((cv, ci), (gv, gi)) =
            (t.topk(k, largest).unwrap(), on_dev(t.clone(), dev).topk(k, largest).unwrap());
        assert_same(&gv, &cv, "topk vals");
        assert_same(&gi, &ci, "topk idx");
    }
    check_one(dev, &randn(&[6, 300], 84), 0.0, 0.0, "topk grad", |t| Ok(t.topk(10, true)?.0));
}

#[test]
fn gather_index_add_and_direct_backwards_match_cpu() {
    use crate::kernels::strided::Elem;
    use folo_core::backend::{Backend, View};
    use folo_core::{Layout, Shape};

    let dev = dev!();
    for &(outer, d, inner, label) in &[
        (3usize, 7usize, 4usize, "inner=4"),
        (2, 9, 16, "inner=16"),
        (2, 5, 3, "inner=3"),
        (4, 6, 1, "inner=1"),
    ] {
        let x = randn(&[outer, d, inner], 900 + inner as u64);
        let idx_i64 = Tensor::from_slice(&[0i64, (d - 1) as i64, 2, 2, 0], [5]).unwrap();
        let idx_u32 = Tensor::from_slice(&[1u32, 1, (d - 1) as u32, 0], [4]).unwrap();
        for (dt, idx, m, seed) in [("i64", idx_i64, 5, 910), ("u32", idx_u32, 4, 920)] {
            check(dev, &[x.clone(), idx.clone()], 0.0, 1e-5, &format!("isel {dt} {label}"), |v| {
                v[0].index_select(1, &v[1])
            });
            check(
                dev,
                &[x.clone(), idx, randn(&[outer, m, inner], seed + inner as u64)],
                1e-5,
                1e-5,
                &format!("iadd {dt} {label}"),
                |v| v[0].index_add(1, &v[1], &v[2]),
            );
        }
        let g_vals: Vec<i64> = (0..outer * 3 * inner).map(|k| ((k * 3 + 1) % d) as i64).collect();
        let gi64 = Tensor::from_vec(g_vals.clone(), [outer, 3, inner]).unwrap();
        let gu32 =
            Tensor::from_vec(g_vals.into_iter().map(|v| v as u32).collect(), [outer, 3, inner]).unwrap();
        check(dev, &[x.clone(), gi64], 0.0, 1e-5, &format!("gather i64 {label}"), |v| v[0].gather(1, &v[1]));
        check(dev, &[x, gu32], 0.0, 1e-5, &format!("gather u32 {label}"), |v| v[0].gather(1, &v[1]));
    }

    let f = FreshCtx::new(dev);
    let ((xs, lx, x_buf), (_, lg, g_buf), (_, l1, i_1d), (_, _, i_3d)) = (
        f.full(&[2, 8, 16], DType::F32, 1.0),
        f.full(&[2, 4, 16], DType::F32, 0.5),
        f.full(&[4], DType::U32, 2.0),
        f.full(&[2, 4, 16], DType::U32, 3.0),
    );
    f.assert_ops(&["gather_vec4"], || {
        f.backend.gather(View::new(&x_buf, &lx), 1, View::new(&i_3d, &lg)).unwrap()
    });
    f.assert_ops(&["clear", "index_order", "index_add"], || {
        f.backend.index_select_backward(View::new(&g_buf, &lg), 1, View::new(&i_1d, &l1), &xs).unwrap()
    });
    f.assert_ops(&["clear", "index_order", "index_add"], || {
        f.backend.gather_backward(View::new(&g_buf, &lg), 1, View::new(&i_3d, &lg), &xs).unwrap()
    });

    let x_raw = upload_pod(&f.ctx, &(1..=32).map(|v| v as f32).collect::<Vec<_>>());
    let bad_i64 = upload_pod(&f.ctx, &[0i64, -1, i64::MIN, 1i64 << 33, 4, 3, 2, -5]);
    let bad_u32 = upload_pod(&f.ctx, &[1u32, 4, u32::MAX, 2]);
    for (idx, di, want) in [
        (
            Indices { buf: bad_i64.raw(), i64: true, len: 8 },
            2,
            &[1.0f32, 0.0, 0.0, 0.0, 0.0, 14.0, 11.0, 0.0][..],
        ),
        (Indices { buf: bad_u32.raw(), i64: false, len: 4 }, 1, &[5.0, 0.0, 0.0, 12.0]),
    ] {
        let out = f.ctx.alloc((want.len() * 4) as u64).unwrap();
        strided::gather(&f.ctx, Elem::F32, x_raw.raw(), (1, 4, 4), idx, di, out.raw()).unwrap();
        assert_eq!(read_pod::<f32>(&f.ctx, out.raw(), want.len()), want);
    }

    let (ia_out, ia_src, ia_idx) = (
        upload_pod(&f.ctx, &[0.0f32; 16]),
        upload_pod(&f.ctx, &[1.0f32; 16]),
        upload_pod(&f.ctx, &[0i64, -1, 4, 1i64 << 33]),
    );
    strided::index_add(
        &f.ctx,
        ia_out.raw(),
        (1, 4, 4),
        Indices { buf: ia_idx.raw(), i64: true, len: 4 },
        ia_src.raw(),
    )
    .unwrap();
    assert_eq!(
        read_pod::<f32>(&f.ctx, ia_out.raw(), 16),
        [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );

    let (sa_src, sa_idx) = (
        upload_pod(&f.ctx, &[1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]),
        upload_pod(&f.ctx, &[0i64, -1, 2, 1i64 << 33, 0, 3, 2, 4]),
    );
    for (idx, di, want) in [
        (
            Indices { buf: sa_idx.raw(), i64: true, len: 8 },
            2,
            [11.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 33.0, 0.0, 0.0, 20.0, 0.0, 0.0],
        ),
        (
            Indices { buf: bad_u32.raw(), i64: false, len: 4 },
            1,
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        ),
    ] {
        let out = upload_pod(&f.ctx, &[0.0f32; 16]);
        strided::scatter_add(&f.ctx, out.raw(), (1, 4, 4), idx, di, sa_src.raw()).unwrap();
        assert_eq!(read_pod::<f32>(&f.ctx, out.raw(), 16), want);
    }

    let (u32_s, f32_s) = (
        f.backend.full(dev, DType::U32, 128, 1.0).unwrap(),
        f.backend.full(dev, DType::F32, 128, 1.0).unwrap(),
    );
    let (l_bad_grad, l_empty, empty_xs) = (
        Layout::contiguous(Shape::new(&[2, 3, 16])),
        Layout::contiguous(Shape::new(&[0, 4, 16])),
        Shape::new(&[0, 8, 16]),
    );
    assert!(
        [
            f.backend.index_select_backward(View::new(&u32_s, &lg), 1, View::new(&u32_s, &l1), &xs).is_err(),
            f.backend
                .index_select_backward(View::new(&f32_s, &l_bad_grad), 1, View::new(&u32_s, &l1), &xs)
                .is_err(),
            f.backend
                .index_select_backward(View::new(&f32_s, &l_empty), 1, View::new(&f32_s, &l1), &empty_xs)
                .is_err(),
            f.backend.gather_backward(View::new(&f32_s, &lg), 1, View::new(&u32_s, &l1), &xs).is_err(),
            f.backend.gather_backward(View::new(&u32_s, &lg), 1, View::new(&u32_s, &lg), &xs).is_err(),
            f.backend
                .gather_backward(View::new(&f32_s, &l_bad_grad), 1, View::new(&u32_s, &lg), &xs)
                .is_err(),
            f.backend
                .gather_backward(View::new(&f32_s, &l_empty), 1, View::new(&f32_s, &l_empty), &empty_xs)
                .is_err(),
        ]
        .into_iter()
        .all(|e| e)
    );
    f.assert_registered();
}

/// Checks `index_add` or `scatter_add` against a sequential sum bit for bit (any NaN equals any NaN).
fn check_source_order(
    ctx: &GpuContext,
    (outer, d, inner): (usize, usize, usize),
    l: usize,
    scatter: bool,
    src: &[f32],
    base: &[f32],
    idx: &[u32],
) {
    let mut want = base.to_vec();
    for (i, s) in src.iter().enumerate() {
        let (o, t, j) = (i / (l * inner), i / inner % l, i % inner);
        let v = idx[if scatter { i } else { t }] as usize;
        if v < d {
            want[(o * d + v) * inner + j] += s;
        }
    }
    let (src, wide) = (upload_pod(ctx, src), idx.iter().map(|&v| i64::from(v)).collect::<Vec<_>>());
    for (i64, buf) in [(false, upload_pod(ctx, idx)), (true, upload_pod(ctx, &wide))] {
        let (out, ix) = (upload_pod(ctx, base), Indices { buf: buf.raw(), i64, len: idx.len() });
        if scatter {
            strided::scatter_add(ctx, out.raw(), (outer, d, inner), ix, l, src.raw()).unwrap();
        } else {
            strided::index_add(ctx, out.raw(), (outer, d, inner), ix, src.raw()).unwrap();
        }
        let got = read_pod::<f32>(ctx, out.raw(), want.len());
        let same = |(g, w): &(&f32, &f32)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
        let changed = got.iter().zip(&want).filter(|p| !same(p)).count();
        let n = want.len();
        assert_eq!(changed, 0, "of {n}: {outer} {d} {inner} {l}, scatter {scatter}, i64 {i64}");
    }
}

/// Repeated indices must add up in source order: a sum in arrival order gives other last bits from run to run.
#[test]
fn repeated_indices_accumulate_in_source_order() {
    let (ctx, mut rng) = (gpu!(), Rng::new(47));
    // The sort takes one pass up to 32 sources, two up to 256 and three up to 2,048.
    let sizes = [1, 32, 33, 256, 257].map(|l| ((2, 5, 4), l));
    let shapes = [((1, 5, 64), 300), ((3, 7, 3), 129), ((2, 9, 1), 9000), ((1, 1, 4), 2000)];
    for (dims @ (outer, d, inner), l) in sizes.into_iter().chain(shapes) {
        let (src, base) = (rng.vec(outer * l * inner, -1.0, 1.0), rng.vec(outer * d * inner, -1.0, 1.0));
        for (scatter, n) in [(false, l), (true, src.len())] {
            // Index `d` is out of range and skipped.
            let idx: Vec<u32> = rng.vec(n, 0.0, d as f32 + 0.5).iter().map(|&v| v as u32).collect();
            check_source_order(&ctx, dims, l, scatter, &src, &base, &idx);
        }
    }
}

/// The kernel loads eight sources at a time, also past the end of a group: they must not reach that group's sum.
#[test]
fn nonfinite_sources_stay_in_their_own_row() {
    let (ctx, mut rng) = (gpu!(), Rng::new(48));
    let (d, l) = (6, 60);
    for (outer, inner) in [(1, 4), (2, 3), (3, 1)] {
        let (mut src, base) = (rng.vec(outer * l * inner, -1.0, 1.0), rng.vec(outer * d * inner, -1.0, 1.0));
        // Rows 0, 2 and 4 stay finite. Row 1 gets NaN, row 3 infinity, row 5 both infinities; index 6 is out of range.
        let row = |t: usize| t % (d + 1);
        for (i, s) in src.iter_mut().enumerate() {
            let t = i / inner % l;
            *s = match (row(t), t / (d + 1) % 2) {
                (1, 0) | (6, 0) => f32::NAN,
                (3, 0) | (5, 0) | (6, 1) => f32::INFINITY,
                (5, 1) => f32::NEG_INFINITY,
                _ => *s,
            };
        }
        for scatter in [false, true] {
            let (n, step) = if scatter { (src.len(), inner) } else { (l, 1) };
            let idx: Vec<u32> = (0..n).map(|i| row(i / step % l) as u32).collect();
            check_source_order(&ctx, (outer, d, inner), l, scatter, &src, &base, &idx);
        }
    }
}

#[test]
fn scatter_errors_name_the_operation() {
    let ctx = gpu!();
    let (four, idx, len) = (upload_pod(&ctx, &[0.0f32; 4]), upload_pod(&ctx, &[0u32; 4]), 1 << 20);
    let ix = || Indices { buf: idx.raw(), i64: false, len };
    let index_add = strided::index_add(&ctx, four.raw(), (1, 4, 1), ix(), four.raw()).unwrap_err();
    let scatter_add = strided::scatter_add(&ctx, four.raw(), (1, 4, 1), ix(), len, four.raw()).unwrap_err();
    assert!(index_add.to_string().contains("index_add source"), "{index_add}");
    assert!(scatter_add.to_string().contains("scatter_add source"), "{scatter_add}");
}
