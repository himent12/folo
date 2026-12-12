//! `index_select`, `index_add`, `gather`, `scatter_add` and `topk`.

use folo_core::{DType, Tensor};

use super::fixtures::{FreshCtx, assert_same, check, check_one, dev, randn};
use crate::tests::{on_dev, read_pod, upload_pod};

#[test]
fn index_ops() {
    let dev = dev!();
    let x = randn(&[4, 5, 3], 80);
    let idx = Tensor::from_slice(&[4i64, 0, 2, 2, 1], [5]).unwrap();
    let idx32 = Tensor::from_slice(&[3u32, 3, 0], [3]).unwrap();
    check(dev, &[x.clone(), idx.clone()], 0.0, 1e-6, "index_select dim 1", |v| v[0].index_select(1, &v[1]));
    check(dev, &[x.clone(), idx32], 0.0, 1e-6, "index_select u32 dim 0", |v| v[0].index_select(0, &v[1]));
    check(dev, &[x.clone(), idx, randn(&[4, 5, 3], 81)], 1e-6, 1e-5, "index_add duplicates", |v| {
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
    check(dev, &[x, gi2, randn(&[4, 2, 3], 83)], 1e-6, 1e-5, "scatter_add collisions", |v| {
        v[0].scatter_add(1, &v[1], &v[2])
    });

    // Integer data through index_select and gather.
    let ints = Tensor::arange_i64(0, 20).reshape([4, 5]).unwrap();
    let ii = Tensor::from_slice(&[1i64, 1, 3], [3]).unwrap();
    assert_same(
        &on_dev(ints.clone(), dev).index_select(1, &on_dev(ii.clone(), dev)).unwrap(),
        &ints.index_select(1, &ii).unwrap(),
        "index_select i64",
    );
    let bytes = ints.to_dtype(DType::U8).unwrap();
    let g3 = Tensor::from_slice(&[4i64, 0, 3, 1, 2, 2, 0, 0], [4, 2]).unwrap();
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
        assert_same(&gv, &cv, &format!("topk values k={k} {largest}"));
        assert_same(&gi, &ci, &format!("topk indices k={k} {largest}"));
    }
    check_one(dev, &randn(&[6, 300], 84), 0.0, 0.0, "topk grad", |t| Ok(t.topk(10, true)?.0));
}

#[test]
fn gather_index_add_vec4_and_direct_backwards_match_cpu() {
    use crate::kernels::strided::{self, Elem, Indices};
    use folo_core::backend::{Backend, View};
    use folo_core::{Layout, Shape};

    let dev = dev!();
    for &(outer, d, inner, label) in &[
        (3usize, 7usize, 4usize, "inner=4 vec4"),
        (2, 9, 16, "inner=16 vec4"),
        (2, 5, 3, "inner=3 scalar"),
        (4, 6, 1, "inner=1 scalar"),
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

    // Dispatch trace check on a fresh context.
    let f = FreshCtx::new(dev);
    let (xs, lx, x_buf) = f.full(&[2, 8, 16], DType::F32, 1.0);
    let (_, lg, g_buf) = f.full(&[2, 4, 16], DType::F32, 0.5);
    let (_, l1, i_1d) = f.full(&[4], DType::U32, 2.0);
    let (_, _, i_3d) = f.full(&[2, 4, 16], DType::U32, 3.0);
    assert_eq!(
        f.ops(|| f.backend.gather(View::new(&x_buf, &lx), 1, View::new(&i_3d, &lg)).unwrap()).1,
        ["gather_vec4"]
    );
    assert_eq!(
        f.ops(|| f
            .backend
            .index_select_backward(View::new(&g_buf, &lg), 1, View::new(&i_1d, &l1), &xs)
            .unwrap())
            .1,
        ["clear", "index_add_vec4"]
    );
    assert_eq!(
        f.ops(|| f.backend.gather_backward(View::new(&g_buf, &lg), 1, View::new(&i_3d, &lg), &xs).unwrap()).1,
        ["clear", "scatter_add_vec4"]
    );

    // Direct kernel tests for out-of-range / negative I64 and U32 indices on vec4 paths (`inner = 4`).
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

    let sa_src = upload_pod(&f.ctx, &[1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
    let sa_idx = upload_pod(&f.ctx, &[0i64, -1, 2, 1i64 << 33, 0, 3, 2, 4]);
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

    // Backend validation on direct backward hooks.
    let (u32_s, f32_s) = (
        f.backend.full(dev, DType::U32, 128, 1.0).unwrap(),
        f.backend.full(dev, DType::F32, 128, 1.0).unwrap(),
    );
    let (l_bad_grad, l_empty, empty_xs) = (
        Layout::contiguous(Shape::new(&[2, 3, 16])),
        Layout::contiguous(Shape::new(&[0, 4, 16])),
        Shape::new(&[0, 8, 16]),
    );
    for err in [
        f.backend.index_select_backward(View::new(&u32_s, &lg), 1, View::new(&u32_s, &l1), &xs).is_err(),
        f.backend
            .index_select_backward(View::new(&f32_s, &l_bad_grad), 1, View::new(&u32_s, &l1), &xs)
            .is_err(),
        f.backend
            .index_select_backward(View::new(&f32_s, &l_empty), 1, View::new(&f32_s, &l1), &empty_xs)
            .is_err(),
        f.backend.gather_backward(View::new(&f32_s, &lg), 1, View::new(&u32_s, &l1), &xs).is_err(),
        f.backend.gather_backward(View::new(&u32_s, &lg), 1, View::new(&u32_s, &lg), &xs).is_err(),
        f.backend.gather_backward(View::new(&f32_s, &l_bad_grad), 1, View::new(&u32_s, &lg), &xs).is_err(),
        f.backend
            .gather_backward(View::new(&f32_s, &l_empty), 1, View::new(&f32_s, &l_empty), &empty_xs)
            .is_err(),
    ] {
        assert!(err);
    }
    f.assert_registered();
}
