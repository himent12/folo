//! `index_select`, `index_add`, `gather`, `scatter_add` and `topk`.

use folo_core::{DType, Tensor};

use super::fixtures::{FreshCtx, assert_same, check, check_one, dev, randn};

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
        &ints.to_device(dev).unwrap().index_select(1, &ii.to_device(dev).unwrap()).unwrap(),
        &ints.index_select(1, &ii).unwrap(),
        "index_select i64",
    );
    let bytes = ints.to_dtype(DType::U8).unwrap();
    let g3 = Tensor::from_slice(&[4i64, 0, 3, 1, 2, 2, 0, 0], [4, 2]).unwrap();
    assert_same(
        &bytes.to_device(dev).unwrap().gather(1, &g3.to_device(dev).unwrap()).unwrap(),
        &bytes.gather(1, &g3).unwrap(),
        "gather u8",
    );
    let t = Tensor::from_slice(&[1.0f32, 5.0, 3.0, 5.0, 2.0, 0.0, -1.0, 4.0, 4.0, -0.0, 0.0, 9.0], [3, 4])
        .unwrap();
    for (k, largest) in [(2usize, true), (3, false), (4, true)] {
        let ((cv, ci), (gv, gi)) =
            (t.topk(k, largest).unwrap(), t.to_device(dev).unwrap().topk(k, largest).unwrap());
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
        check(dev, &[x.clone(), idx_i64.clone()], 0.0, 1e-5, &format!("isel i64 {label}"), |v| {
            v[0].index_select(1, &v[1])
        });
        check(dev, &[x.clone(), idx_u32.clone()], 0.0, 1e-5, &format!("isel u32 {label}"), |v| {
            v[0].index_select(1, &v[1])
        });
        check(
            dev,
            &[x.clone(), idx_i64, randn(&[outer, 5, inner], 910 + inner as u64)],
            1e-5,
            1e-5,
            &format!("iadd i64 {label}"),
            |v| v[0].index_add(1, &v[1], &v[2]),
        );
        check(
            dev,
            &[x.clone(), idx_u32, randn(&[outer, 4, inner], 920 + inner as u64)],
            1e-5,
            1e-5,
            &format!("iadd u32 {label}"),
            |v| v[0].index_add(1, &v[1], &v[2]),
        );
        let di = 3usize;
        let g_vals: Vec<i64> = (0..outer * di * inner).map(|k| ((k * 3 + 1) % d) as i64).collect();
        let gi64 = Tensor::from_vec(g_vals.clone(), [outer, di, inner]).unwrap();
        let gu32 =
            Tensor::from_vec(g_vals.into_iter().map(|v| v as u32).collect(), [outer, di, inner]).unwrap();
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
        vec!["gather_vec4"]
    );
    assert_eq!(
        f.ops(|| f
            .backend
            .index_select_backward(View::new(&g_buf, &lg), 1, View::new(&i_1d, &l1), &xs)
            .unwrap())
            .1,
        vec!["clear", "index_add_vec4"]
    );
    assert_eq!(
        f.ops(|| f.backend.gather_backward(View::new(&g_buf, &lg), 1, View::new(&i_3d, &lg), &xs).unwrap()).1,
        vec!["clear", "scatter_add_vec4"]
    );

    // Direct kernel tests for out-of-range / negative I64 and U32 indices on vec4 paths (`inner = 4`).
    let read_f32 = |buf: &crate::GpuBuffer, n: usize| -> Vec<f32> {
        bytemuck::pod_collect_to_vec(&f.ctx.read(buf.raw(), 0, (n * 4) as u64).unwrap())
    };
    let x_raw = f.ctx.upload(bytemuck::cast_slice(&(1..=32).map(|v| v as f32).collect::<Vec<_>>())).unwrap();
    let bad_i64 = f.ctx.upload(bytemuck::cast_slice(&[0i64, -1, i64::MIN, 1i64 << 33, 4, 3, 2, -5])).unwrap();
    let g_out = f.ctx.alloc(8 * 4).unwrap();
    strided::gather(
        &f.ctx,
        Elem::F32,
        x_raw.raw(),
        (1, 4, 4),
        Indices { buf: bad_i64.raw(), i64: true, len: 8 },
        2,
        g_out.raw(),
    )
    .unwrap();
    assert_eq!(read_f32(&g_out, 8), vec![1.0, 0.0, 0.0, 0.0, 0.0, 14.0, 11.0, 0.0]);

    let bad_u32 = f.ctx.upload(bytemuck::cast_slice(&[1u32, 4, u32::MAX, 2])).unwrap();
    let g_out_u = f.ctx.alloc(4 * 4).unwrap();
    strided::gather(
        &f.ctx,
        Elem::F32,
        x_raw.raw(),
        (1, 4, 4),
        Indices { buf: bad_u32.raw(), i64: false, len: 4 },
        1,
        g_out_u.raw(),
    )
    .unwrap();
    assert_eq!(read_f32(&g_out_u, 4), vec![5.0, 0.0, 0.0, 12.0]);

    let ia_out = f.ctx.upload(bytemuck::cast_slice(&[0.0f32; 16])).unwrap();
    let ia_src = f.ctx.upload(bytemuck::cast_slice(&[1.0f32; 16])).unwrap();
    let ia_idx = f.ctx.upload(bytemuck::cast_slice(&[0i64, -1, 4, 1i64 << 33])).unwrap();
    strided::index_add(
        &f.ctx,
        ia_out.raw(),
        (1, 4, 4),
        Indices { buf: ia_idx.raw(), i64: true, len: 4 },
        ia_src.raw(),
    )
    .unwrap();
    assert_eq!(
        read_f32(&ia_out, 16),
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );

    let sa_out = f.ctx.upload(bytemuck::cast_slice(&[0.0f32; 16])).unwrap();
    let sa_src =
        f.ctx.upload(bytemuck::cast_slice(&[1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])).unwrap();
    let sa_idx = f.ctx.upload(bytemuck::cast_slice(&[0i64, -1, 2, 1i64 << 33, 0, 3, 2, 4])).unwrap();
    strided::scatter_add(
        &f.ctx,
        sa_out.raw(),
        (1, 4, 4),
        Indices { buf: sa_idx.raw(), i64: true, len: 8 },
        2,
        sa_src.raw(),
    )
    .unwrap();
    assert_eq!(
        read_f32(&sa_out, 16),
        vec![11.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 33.0, 0.0, 0.0, 20.0, 0.0, 0.0]
    );

    let sa_out_u = f.ctx.upload(bytemuck::cast_slice(&[0.0f32; 16])).unwrap();
    strided::scatter_add(
        &f.ctx,
        sa_out_u.raw(),
        (1, 4, 4),
        Indices { buf: bad_u32.raw(), i64: false, len: 4 },
        1,
        sa_src.raw(),
    )
    .unwrap();
    assert_eq!(
        read_f32(&sa_out_u, 16),
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0]
    );

    // Backend validation on direct backward hooks.
    let (u32_s, f32_s) = (
        f.backend.full(dev, DType::U32, 128, 1.0).unwrap(),
        f.backend.full(dev, DType::F32, 128, 1.0).unwrap(),
    );
    let (l_bad_grad, l_empty) =
        (Layout::contiguous(Shape::new(&[2, 3, 16])), Layout::contiguous(Shape::new(&[0, 4, 16])));
    let empty_xs = Shape::new(&[0, 8, 16]);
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
