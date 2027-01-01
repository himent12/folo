//! Integration tests for fused `norm_res_{fwd,train_fwd}`, `norm_res_bwd_{dx,dwb}`, `gated_res_add`,
//! `gated_res_bwd[_dd]`, and `split_col_sum_finish`: `PoisonGuard`, zero-dim, `!shader_f16`, F32/F16/
//! mixed-AMP training parity across warp/256t-cached/streaming/odd/split-K shapes, partial-grad subsets,
//! GPU finite-difference checks, `GradScaler`, `ModifiedInPlace`, 16-replay determinism, dispatch
//! collapse, and tape VRAM reduction.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_gpu::{
    try_gated_residual_add, try_gated_residual_add_nchw, try_norm_residual_adaln, try_norm_residual_affine,
};

use crate::{
    PoisonGuard, SlotsCapGuard, TEST_LOCK, assert_all_finite, assert_all_zero, assert_close,
    assert_deterministic, assert_modified_in_place, assert_ops, assert_registered, assert_vram_less,
    check_grad, check_named_grads, check_unscaled_grads, f32_bits, gpu_finite_diff_sampled, leaf, maybe_leaf,
    maybe_leaf_cpu, op_names, private_dev, private_no_f16_dev, randn, randn_s, rounded, rounded_leaf,
    shared_gpu_locked, to_dev, to_f32_t, trace_ops, zeros_on,
};

fn nr_affine_full(
    [x, dl, db, gt, w, b]: [&Tensor; 6],
    eps: f32,
    write_x: bool,
    y_dt: DType,
) -> (Option<Tensor>, Tensor) {
    try_norm_residual_affine(x, dl, Some(db), Some(gt), Some(w), Some(b), eps, write_x, y_dt)
        .unwrap()
        .expect("fused norm_res_affine")
}

fn unfused_gated_res(
    x: &Tensor,
    delta: &Tensor,
    db: Option<&Tensor>,
    gate: Option<&Tensor>,
    out_dt: DType,
) -> Tensor {
    let d = *x.dims().last().unwrap();
    let mut t = to_f32_t(delta);
    if let Some(b) = db {
        t = t.add(&to_f32_t(b)).unwrap();
    }
    if let Some(g) = gate {
        let mut sh = vec![1usize; x.rank()];
        sh[x.rank() - 1] = d;
        t = t.mul(&to_f32_t(g).reshape(sh).unwrap()).unwrap();
    }
    let y = to_f32_t(x).add(&t).unwrap();
    if y.dtype() == out_dt { y } else { y.to_dtype(out_dt).unwrap() }
}

#[allow(clippy::too_many_arguments)]
fn unfused_norm_res_affine(
    x: &Tensor,
    delta: &Tensor,
    db: Option<&Tensor>,
    gate: Option<&Tensor>,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    eps: f32,
    y_dt: DType,
) -> (Tensor, Tensor) {
    let t1 = unfused_gated_res(x, delta, db, gate, x.dtype());
    let t1_f = to_f32_t(&t1);
    let wf = w.map(to_f32_t);
    let bf = b.map(to_f32_t);
    let y = t1_f.layer_norm(wf.as_ref(), bf.as_ref(), eps).unwrap();
    let y = if y.dtype() == y_dt { y } else { y.to_dtype(y_dt).unwrap() };
    (t1, y)
}

#[test]
fn norm_residual_and_gated_add_poison_guard_and_no_f16_fallback() {
    let _poison = PoisonGuard::enable();
    let Some((_lock, ctx, dev)) = shared_gpu_locked() else { return };
    let _ng = no_grad();
    let mut rng = Rng::seed(9901);

    let has_8 = ctx.caps().max_storage_buffers >= 8;
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };

    for &dt in dtypes {
        // Cover odd-row warp (`[1, 3, 19]`), vec4 warp (`[2, 5, 64]`), 256-thread cached (`[1, 2, 768]`),
        // and 256-thread streaming (`[1, 1, 4128]`). Every output byte must overwrite the NaN poison.
        for &(shape, label) in &[
            ([1usize, 3, 19], "odd scalar warp"),
            ([2, 5, 64], "vec4 warp"),
            ([1, 2, 768], "256t cached"),
            ([1, 1, 4128], "256t streaming"),
            ([1, 513, 768], "wide vec4 warp, odd rows"),
        ] {
            let [b, _, d] = shape;
            let x_c = Tensor::randn(shape, 0.0, 1.0, &mut rng);
            let dl_c = Tensor::randn(shape, 0.0, 1.0, &mut rng);
            let db_c = Tensor::randn([d], 0.0, 0.2, &mut rng);
            let g_c = Tensor::randn([b, d], 0.0, 0.3, &mut rng);
            let sc_c = Tensor::randn([b, d], 0.0, 0.3, &mut rng);
            let sh_c = Tensor::randn([b, d], 0.0, 0.3, &mut rng);
            let to_g = |t: &Tensor| t.to_device(dev).unwrap().to_dtype(dt).unwrap();
            let (xg, dg, dbg, gg, scg, shg) =
                (to_g(&x_c), to_g(&dl_c), to_g(&db_c), to_g(&g_c), to_g(&sc_c), to_g(&sh_c));

            let x_ref =
                x_c.add(&dl_c.add(&db_c).unwrap().mul(&g_c.reshape([b, 1, d]).unwrap()).unwrap()).unwrap();
            let y_ref = x_ref.layer_norm_adaln(None, None, Some(&sc_c), Some(&sh_c), 1e-5).unwrap();
            let tol = if dt == DType::F16 { 3e-2 } else { 2e-3 };

            if has_8 {
                for write_x in [true, false] {
                    let (xo, y) = try_norm_residual_adaln(
                        &xg,
                        &dg,
                        Some(&dbg),
                        Some(&gg),
                        Some(&scg),
                        Some(&shg),
                        1e-5,
                        write_x,
                        dt,
                    )
                    .unwrap()
                    .expect("norm_res_fwd poison");
                    let yf = to_f32_t(&y);
                    assert_all_finite(&yf, &format!("y {label} {dt}"));
                    assert_close(&yf, &y_ref, tol, tol, &format!("adaln y {label} {dt} wx={write_x}"));
                    if let Some(xo) = xo {
                        let xof = to_f32_t(&xo);
                        assert_all_finite(&xof, &format!("xo {label} {dt}"));
                        assert_close(&xof, &x_ref, tol, tol, &format!("adaln xo {label} {dt}"));
                    }
                }
            }

            let y_add = try_gated_residual_add(&xg, &dg, Some(&dbg), Some(&gg), dt)
                .unwrap()
                .expect("gated_res_add poison");
            let yaf = to_f32_t(&y_add);
            assert_all_finite(&yaf, &format!("add {label} {dt}"));
            assert_close(&yaf, &x_ref, tol, tol, &format!("add {label} {dt}"));
        }

        // Affine mixed & NCHW poisoned outputs.
        let nx =
            Tensor::randn([2, 12, 3, 5], 0.0, 1.0, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        let nd =
            Tensor::randn([2, 12, 3, 5], 0.0, 1.0, &mut rng).to_device(dev).unwrap().to_dtype(dt).unwrap();
        let ng = Tensor::randn([12], 0.0, 0.3, &mut rng).to_device(dev).unwrap();
        let yn = try_gated_residual_add_nchw(&nx, &nd, None, Some(&ng), dt).unwrap().expect("nchw poison");
        assert_all_finite(&yn.to_dtype(DType::F32).unwrap(), &format!("nchw {dt}"));
    }

    // `!shader_f16` adapter: F32 still fuses cleanly, while any F16 operand returns `Ok(None)` cleanly.
    if let Some((no16_dev, no16_ctx)) = private_no_f16_dev() {
        let x32 = Tensor::randn([1, 4, 16], 0.0, 1.0, &mut rng).to_device(no16_dev).unwrap();
        let d32 = Tensor::randn([1, 4, 16], 0.0, 1.0, &mut rng).to_device(no16_dev).unwrap();
        let w32 = Tensor::ones([16]).to_device(no16_dev).unwrap();
        if no16_ctx.caps().max_storage_buffers >= 8 {
            let (xo, y) =
                try_norm_residual_affine(&x32, &d32, None, None, Some(&w32), None, 1e-5, true, DType::F32)
                    .unwrap()
                    .expect("!shader_f16 F32 must still fuse");
            assert_all_finite(xo.as_ref().unwrap(), "no16 xo");
            assert_all_finite(&y, "no16 y");
        }
        assert!(
            try_norm_residual_affine(&x32, &d32, None, None, Some(&w32), None, 1e-5, true, DType::F16)
                .unwrap()
                .is_none(),
            "!shader_f16 must return Ok(None) when F16 output requested"
        );
        assert!(
            try_gated_residual_add(&x32, &d32, None, None, DType::F16).unwrap().is_none(),
            "!shader_f16 must return Ok(None) for F16 gated_res_add"
        );
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn gated_res_and_norm_res_affine_train_parity_fd_and_edges() {
    let _read = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 9 {
        return;
    }
    let Some((dev_nof16, ctx_nof16)) = private_no_f16_dev() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);

    // 1. Forward + backward parity across all kernel tiers:
    //    scalar odd warp (`d=19`), vec4 warp (`d=384`, `d=512`), 256t cached (`d=768`),
    //    256t streaming (`d=4128`), and realistic DINOv2-S 640p split-K (`outer=1604, d=384`).
    let shapes: &[(&str, [usize; 3])] = &[
        ("odd scalar warp", [2, 5, 19]),
        ("vec4 warp d=384", [2, 8, 384]),
        ("vec4 warp d=512", [1, 7, 512]),
        ("256t cached d=768", [2, 4, 768]),
        ("256t streaming d=4128", [1, 3, 4128]),
        ("split-K DINOv2-S 640p", [1, 1604, 384]),
        ("many wide rows, vec4 warp d=768", [2, 260, 768]),
    ];
    let mut modes = vec![("F32", DType::F32, DType::F32, DType::F32, DType::F32)];
    if has_f16 {
        modes.push(("AMP F16-out", DType::F32, DType::F16, DType::F32, DType::F16));
        modes.push(("AMP F32-out", DType::F32, DType::F16, DType::F32, DType::F32));
        modes.push(("pure F16", DType::F16, DType::F16, DType::F16, DType::F16));
    }

    for (si, &(label, [b, s, d])) in shapes.iter().enumerate() {
        let seed = 14000 + si as u64 * 23;
        let (x_c, dl_c) = (randn_s(&[b, s, d], seed, 0.5), randn_s(&[b, s, d], seed + 1, 0.5));
        let (db_c, gt_c) = (randn_s(&[d], seed + 2, 0.2), randn_s(&[d], seed + 3, 0.25));
        let (w_c, b_c) =
            (randn_s(&[d], seed + 4, 0.2).add_scalar(1.0).unwrap(), randn_s(&[d], seed + 5, 0.2));
        let (g1_c, g2_c) = (randn_s(&[b, s, d], seed + 6, 0.3), randn_s(&[b, s, d], seed + 7, 0.3));

        for &(mlbl, x_dt, d_dt, p_dt, y_dt) in &modes {
            if (d > 1000 || s > 100) && mlbl == "pure F16" {
                continue;
            }
            let is_half = [x_dt, d_dt, p_dt, y_dt].contains(&DType::F16);
            let (atol, rtol) = if is_half {
                (4e-2, 4e-2)
            } else if d > 1000 || s > 100 {
                (3e-3, 2e-3)
            } else {
                (1e-3, 1e-3)
            };

            let (xr, dlr, dbr, gtr, wr, br) = (
                rounded_leaf(&x_c, x_dt),
                rounded_leaf(&dl_c, d_dt),
                rounded_leaf(&db_c, p_dt),
                rounded_leaf(&gt_c, p_dt),
                rounded_leaf(&w_c, p_dt),
                rounded_leaf(&b_c, p_dt),
            );
            let (g1r, g2r) = (rounded(&g1_c, x_dt), rounded(&g2_c, y_dt));
            let (t1r, n2r) =
                unfused_norm_res_affine(&xr, &dlr, Some(&dbr), Some(&gtr), Some(&wr), Some(&br), 1e-6, y_dt);
            let dot = |a: &Tensor, b: &Tensor| to_f32_t(a).mul(&to_f32_t(b)).unwrap().sum_all().unwrap();
            let gr = dot(&t1r, &g1r).add(&dot(&n2r, &g2r)).unwrap().backward().unwrap();

            let (xg, dlg, dbg, gtg, wg, bg) = (
                leaf(&x_c, dev, x_dt),
                leaf(&dl_c, dev, d_dt),
                leaf(&db_c, dev, p_dt),
                leaf(&gt_c, dev, p_dt),
                leaf(&w_c, dev, p_dt),
                leaf(&b_c, dev, p_dt),
            );
            let (g1g, g2g) = (to_dev(&g1_c, dev, x_dt), to_dev(&g2_c, dev, y_dt));
            let (t1g_opt, n2g) = nr_affine_full([&xg, &dlg, &dbg, &gtg, &wg, &bg], 1e-6, true, y_dt);
            let t1g = t1g_opt.unwrap();
            assert_eq!((t1g.dtype(), n2g.dtype()), (x_dt, y_dt));
            assert_close(&t1g, &t1r, atol, rtol, &format!("nr t1 {label} {mlbl}"));
            assert_close(&n2g, &n2r, atol, rtol, &format!("nr n2 {label} {mlbl}"));
            let loss_g = t1g
                .mul(&g1g)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .sum_all()
                .unwrap()
                .add(&n2g.mul(&g2g).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap())
                .unwrap();
            let gg = loss_g.backward().unwrap();
            let nr_pairs = [
                ("dx", &xg, &xr),
                ("ddelta", &dlg, &dlr),
                ("ddb", &dbg, &dbr),
                ("dgate", &gtg, &gtr),
                ("dw", &wg, &wr),
                ("db", &bg, &br),
            ];
            for &(tag, g_leaf, _) in &nr_pairs {
                assert_eq!(gg.get(g_leaf).unwrap().dtype(), g_leaf.dtype(), "{tag} dtype");
            }
            check_named_grads(&gg, &gr, &nr_pairs, atol, rtol, &format!("nr {label} {mlbl}"));

            let (xg2, dlg2, dbg2, gtg2) = (
                leaf(&x_c, dev, x_dt),
                leaf(&dl_c, dev, d_dt),
                leaf(&db_c, dev, p_dt),
                leaf(&gt_c, dev, p_dt),
            );
            let y_add = try_gated_residual_add(&xg2, &dlg2, Some(&dbg2), Some(&gtg2), x_dt)
                .unwrap()
                .expect("fused gated_res_add");
            let y_add_r = unfused_gated_res(&xr, &dlr, Some(&dbr), Some(&gtr), x_dt);
            assert_close(&y_add, &y_add_r, atol, rtol, &format!("add fwd {label} {mlbl}"));
            let (ga_r, ga_g) = (y_add_r.backward_with(&g1r).unwrap(), y_add.backward_with(&g1g).unwrap());
            check_named_grads(
                &ga_g,
                &ga_r,
                &[("dx", &xg2, &xr), ("ddelta", &dlg2, &dlr), ("ddb", &dbg2, &dbr), ("dgate", &gtg2, &gtr)],
                atol,
                rtol,
                &format!("add {label} {mlbl}"),
            );
        }
    }

    // 2. Partial-grad subsets + `write_x = false` + optional `None` operands + zero-copy `d_x`/`d_delta`.
    {
        let (b, s, d) = (2usize, 6usize, 32usize);
        let (x_c, dl_c, g_c) = (
            randn_s(&[b, s, d], 14501, 0.5),
            randn_s(&[b, s, d], 14502, 0.5),
            randn_s(&[b, s, d], 14507, 0.3),
        );
        let (db_c, gt_c) = (randn_s(&[d], 14503, 0.2), randn_s(&[d], 14504, 0.25));
        let (w_c, b_c) = (randn_s(&[d], 14505, 0.2).add_scalar(1.0).unwrap(), randn_s(&[d], 14506, 0.2));
        let g_g = to_dev(&g_c, dev, DType::F32);
        let mk_g = |t: &Tensor, req: bool| maybe_leaf(t, dev, DType::F32, req);

        for (rx, rd, rdb, rgt, has_db, has_gt) in [
            (true, false, false, false, true, true),
            (false, true, false, false, true, true),
            (false, true, false, false, false, false),
            (false, false, true, false, true, true),
            (false, false, false, true, true, true),
            (false, false, false, true, false, true),
            (true, true, false, false, false, false),
            (false, true, true, false, true, false),
        ] {
            let (xg, dlg) = (mk_g(&x_c, rx), mk_g(&dl_c, rd));
            let (dbg, gtg) = (has_db.then(|| mk_g(&db_c, rdb)), has_gt.then(|| mk_g(&gt_c, rgt)));
            let (xr, dlr) = (maybe_leaf_cpu(&x_c, rx), maybe_leaf_cpu(&dl_c, rd));
            let (dbr, gtr) =
                (has_db.then(|| maybe_leaf_cpu(&db_c, rdb)), has_gt.then(|| maybe_leaf_cpu(&gt_c, rgt)));

            let gr = unfused_gated_res(&xr, &dlr, dbr.as_ref(), gtr.as_ref(), DType::F32)
                .backward_with(&g_c)
                .unwrap();
            let y_g =
                try_gated_residual_add(&xg, &dlg, dbg.as_ref(), gtg.as_ref(), DType::F32).unwrap().unwrap();
            let (gg, bwd_ops) = trace_ops(&ctx, || y_g.backward_with(&g_g).unwrap());
            let names = op_names(&bwd_ops);
            if rx && !rd && !rdb && !rgt {
                assert!(names.is_empty(), "x-only backward should be zero-copy alias, got {names:?}");
            }
            if !rx && rd && !rdb && !rgt && has_gt {
                assert_eq!(names, vec!["gated_res_bwd_dd"]);
            }
            if !rdb && !rgt && !has_gt {
                assert!(names.is_empty(), "no-gate F32 backward should be zero-copy alias, got {names:?}");
            }
            for (on, tag, gl, rl) in [
                (rx, "dx", Some(&xg), Some(&xr)),
                (rd, "dd", Some(&dlg), Some(&dlr)),
                (rdb, "ddb", dbg.as_ref(), dbr.as_ref()),
                (rgt, "dgt", gtg.as_ref(), gtr.as_ref()),
            ] {
                if on {
                    check_grad(&gg, &gr, gl.unwrap(), rl.unwrap(), 1e-4, 1e-4, &format!("sub add {tag}"));
                }
            }
        }

        for (write_x, use_t1, use_n2, r_res, r_w, r_b, has_wb) in [
            (false, false, true, true, true, true, true),
            (true, true, false, true, true, true, true),
            (true, false, true, false, false, true, true),
            (true, false, true, false, true, false, true),
            (true, true, true, true, false, false, false),
        ] {
            let [xg, dlg, dbg, gtg] = [&x_c, &dl_c, &db_c, &gt_c].map(|t| mk_g(t, r_res));
            let (wg, bg) = (has_wb.then(|| mk_g(&w_c, r_w)), has_wb.then(|| mk_g(&b_c, r_b)));
            let [xr, dlr, dbr, gtr] = [&x_c, &dl_c, &db_c, &gt_c].map(|t| maybe_leaf_cpu(t, r_res));
            let (wr, br) =
                (has_wb.then(|| maybe_leaf_cpu(&w_c, r_w)), has_wb.then(|| maybe_leaf_cpu(&b_c, r_b)));

            let (t1r, n2r) = unfused_norm_res_affine(
                &xr,
                &dlr,
                Some(&dbr),
                Some(&gtr),
                wr.as_ref(),
                br.as_ref(),
                1e-6,
                DType::F32,
            );
            let (t1g, n2g) = try_norm_residual_affine(
                &xg,
                &dlg,
                Some(&dbg),
                Some(&gtg),
                wg.as_ref(),
                bg.as_ref(),
                1e-6,
                write_x,
                DType::F32,
            )
            .unwrap()
            .unwrap();
            assert_eq!(t1g.is_some(), write_x);
            let build_loss = |t1: Option<&Tensor>, n2: &Tensor, g: &Tensor| match (use_t1, use_n2) {
                (true, true) => t1
                    .unwrap()
                    .mul(g)
                    .unwrap()
                    .sum_all()
                    .unwrap()
                    .add(&n2.mul(g).unwrap().sum_all().unwrap())
                    .unwrap(),
                (true, false) => t1.unwrap().mul(g).unwrap().sum_all().unwrap(),
                (false, true) => n2.mul(g).unwrap().sum_all().unwrap(),
                (false, false) => unreachable!(),
            };
            let gr = build_loss(Some(&t1r), &n2r, &g_c).backward().unwrap();
            let gg = build_loss(t1g.as_ref(), &n2g, &g_g).backward().unwrap();
            if r_res {
                check_named_grads(
                    &gg,
                    &gr,
                    &[("dx", &xg, &xr), ("dd", &dlg, &dlr), ("ddb", &dbg, &dbr), ("dgt", &gtg, &gtr)],
                    5e-4,
                    5e-4,
                    "sub nr",
                );
            }
            if r_w && use_n2 {
                check_grad(&gg, &gr, wg.as_ref().unwrap(), wr.as_ref().unwrap(), 5e-4, 5e-4, "sub nr dw");
            }
            if r_b && use_n2 {
                check_grad(&gg, &gr, bg.as_ref().unwrap(), br.as_ref().unwrap(), 5e-4, 5e-4, "sub nr db");
            }
        }
    }

    // 3. GPU finite-difference checks on `try_gated_residual_add` and `try_norm_residual_affine`.
    {
        let (b, s, d) = (2usize, 4usize, 12usize);
        let ins: Vec<Tensor> = (0..6)
            .map(|i| {
                let sh: &[usize] = if i < 2 { &[b, s, d] } else { &[d] };
                to_dev(&randn_s(sh, 14600 + i, 0.4), dev, DType::F32)
            })
            .collect();
        let (w1, w2) = (
            to_dev(&randn_s(&[b, s, d], 14610, 0.5), dev, DType::F32),
            to_dev(&randn_s(&[b, s, d], 14611, 0.5), dev, DType::F32),
        );
        gpu_finite_diff_sampled(
            &ins[..4],
            |xs| {
                try_gated_residual_add(&xs[0], &xs[1], Some(&xs[2]), Some(&xs[3]), DType::F32)
                    .unwrap()
                    .unwrap()
                    .mul(&w1)
                    .unwrap()
            },
            Some(40),
            3e-3,
            "fd gated_res_add",
        );
        gpu_finite_diff_sampled(
            &ins,
            |xs| {
                let (t1, n2) =
                    nr_affine_full([&xs[0], &xs[1], &xs[2], &xs[3], &xs[4], &xs[5]], 1e-5, true, DType::F32);
                t1.unwrap().mul(&w1).unwrap().add(&n2.mul(&w2).unwrap()).unwrap()
            },
            Some(40),
            5e-3,
            "fd norm_res_affine",
        );
    }

    // 4. GradScaler(65536.0) mixed AMP + `ModifiedInPlace` + `!shader_f16` + 16-replay determinism
    //    + dispatch collapse + tape VRAM reduction.
    if has_f16 {
        let loss_scale = 65536.0f32;
        let (b, s, d) = (2usize, 16usize, 64usize);
        let (x_c, dl_c, g2_c) = (
            randn_s(&[b, s, d], 14701, 0.3),
            randn_s(&[b, s, d], 14702, 0.3),
            randn_s(&[b, s, d], 14707, 0.2),
        );
        let (db_c, gt_c) = (randn_s(&[d], 14703, 0.2), randn_s(&[d], 14704, 0.2));
        let (w_c, b_c) = (randn_s(&[d], 14705, 0.1).add_scalar(1.0).unwrap(), randn_s(&[d], 14706, 0.1));

        let (xr, dlr, dbr, gtr, wr, br) = (
            rounded_leaf(&x_c, DType::F32),
            rounded_leaf(&dl_c, DType::F16),
            rounded_leaf(&db_c, DType::F32),
            rounded_leaf(&gt_c, DType::F32),
            rounded_leaf(&w_c, DType::F32),
            rounded_leaf(&b_c, DType::F32),
        );
        let (_, n2r) = unfused_norm_res_affine(
            &xr,
            &dlr,
            Some(&dbr),
            Some(&gtr),
            Some(&wr),
            Some(&br),
            1e-6,
            DType::F16,
        );
        let gr = n2r.backward_with(&rounded(&g2_c, DType::F16)).unwrap();

        let (xg, dlg, dbg, gtg, wg, bg) = (
            leaf(&x_c, dev, DType::F32),
            leaf(&dl_c, dev, DType::F16),
            leaf(&db_c, dev, DType::F32),
            leaf(&gt_c, dev, DType::F32),
            leaf(&w_c, dev, DType::F32),
            leaf(&b_c, dev, DType::F32),
        );
        let (_, n2g) = nr_affine_full([&xg, &dlg, &dbg, &gtg, &wg, &bg], 1e-6, true, DType::F16);
        let gg = n2g.backward_with(&to_dev(&g2_c.mul_scalar(loss_scale).unwrap(), dev, DType::F16)).unwrap();
        check_unscaled_grads(
            &gg,
            &gr,
            loss_scale,
            &[
                ("dx", &xg, &xr),
                ("ddelta", &dlg, &dlr),
                ("ddb", &dbg, &dbr),
                ("dgate", &gtg, &gtr),
                ("dw", &wg, &wr),
                ("db", &bg, &br),
            ],
            5e-2,
            "amp scaler norm_res",
        );
    }

    {
        let (x, dl, db, gt, w, b) = (
            leaf(&randn(&[1, 4, 16], 14801), dev, DType::F32),
            leaf(&randn(&[1, 4, 16], 14802), dev, DType::F32),
            leaf(&randn(&[16], 14803), dev, DType::F32),
            leaf(&randn(&[16], 14804), dev, DType::F32),
            leaf(&randn(&[16], 14805), dev, DType::F32),
            leaf(&randn(&[16], 14806), dev, DType::F32),
        );
        let y_a = try_gated_residual_add(&x, &dl, Some(&db), Some(&gt), DType::F32).unwrap().unwrap();
        assert_modified_in_place(&dl, &y_a.sum_all().unwrap());
        let (t1, n2) = nr_affine_full([&x, &dl, &db, &gt, &w, &b], 1e-6, true, DType::F32);
        assert_modified_in_place(&t1.unwrap(), &n2.sum_all().unwrap());

        let (x32, d32, g32) = (
            leaf(&randn(&[1, 4, 16], 14810), dev_nof16, DType::F32),
            leaf(&randn(&[1, 4, 16], 14811), dev_nof16, DType::F32),
            leaf(&randn(&[16], 14812), dev_nof16, DType::F32),
        );
        let y32 = try_gated_residual_add(&x32, &d32, None, Some(&g32), DType::F32).unwrap().unwrap();
        assert_all_finite(y32.sum_all().unwrap().backward().unwrap().get(&g32).unwrap(), "!f16 gated bwd");
        let d16 = leaf(&randn(&[1, 4, 16], 14811), dev_nof16, DType::F16);
        assert!(try_gated_residual_add(&x32, &d16, None, Some(&g32), DType::F32).unwrap().is_none());
        assert!(
            try_norm_residual_affine(&x32, &d16, None, Some(&g32), None, None, 1e-6, true, DType::F32)
                .unwrap()
                .is_none()
        );
    }

    // 16-replay determinism + dispatch collapse + tape VRAM savings on split-K `[1, 1604, 384]`.
    {
        let (b, s, d) = (1usize, 1604usize, 384usize);
        let y_dt = if has_f16 { DType::F16 } else { DType::F32 };
        let (x_b, dl_b) = (
            to_dev(&randn_s(&[b, s, d], 14901, 0.4), dev, DType::F32),
            to_dev(&randn_s(&[b, s, d], 14902, 0.4), dev, y_dt),
        );
        let (db_b, gt_b) = (
            to_dev(&randn_s(&[d], 14903, 0.2), dev, DType::F32),
            to_dev(&randn_s(&[d], 14904, 0.2), dev, DType::F32),
        );
        let (w_b, b_b) = (
            to_dev(&randn_s(&[d], 14905, 0.1).add_scalar(1.0).unwrap(), dev, DType::F32),
            to_dev(&randn_s(&[d], 14906, 0.1), dev, DType::F32),
        );
        let g2 = to_dev(&randn_s(&[b, s, d], 14907, 0.3), dev, y_dt);
        let make_leaves = || [&x_b, &dl_b, &db_b, &gt_b, &w_b, &b_b].map(|t| t.detach().requires_grad_());

        assert_deterministic(16, "norm_res split-K determinism", || {
            let [x, dl, db, gt, w, bi] = make_leaves();
            let (_, n2) = nr_affine_full([&x, &dl, &db, &gt, &w, &bi], 1e-6, true, y_dt);
            let gs = n2.backward_with(&g2).unwrap();
            [&x, &dl, &db, &gt, &w, &bi].map(|t| f32_bits(gs.get(t).unwrap()))
        });

        let [x, dl, db, gt, w, bi] = make_leaves();
        let (_, n2) = assert_ops(&ctx, &["norm_res_train_fwd"], "norm_res_train_fwd single dispatch", || {
            nr_affine_full([&x, &dl, &db, &gt, &w, &bi], 1e-6, true, y_dt)
        });
        let (_, bwd_ops) = trace_ops(&ctx, || n2.backward_with(&g2).unwrap());
        let caps = ctx.caps();
        let norm_ops: &[&str] = if caps.subgroups && caps.subgroup_size == (32, 32) {
            &["norm_bwd_one_pass"]
        } else {
            &["norm_res_bwd_dx", "norm_res_bwd_dwb"]
        };
        assert_eq!(
            op_names(&bwd_ops),
            [norm_ops, &["split_col_sum_finish", "gated_res_bwd", "split_col_sum_finish"]].concat()
        );

        assert_vram_less(
            &ctx,
            1,
            "fused norm_res_affine tape VRAM",
            || {
                let [x, dl, db, gt, w, bi] = make_leaves();
                nr_affine_full([&x, &dl, &db, &gt, &w, &bi], 1e-6, true, y_dt)
            },
            || {
                let [x, dl, db, gt, w, bi] = make_leaves();
                unfused_norm_res_affine(&x, &dl, Some(&db), Some(&gt), Some(&w), Some(&bi), 1e-6, y_dt)
            },
        );
    }

    assert_registered(&ctx, "norm_residual train");
    assert_registered(&ctx_nof16, "norm_residual train !f16");
}

#[test]
fn norm_residual_train_poison_guard_and_zero_dim() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    if ctx.caps().max_storage_buffers < 9 {
        return;
    }

    for shape in [[0usize, 4, 16], [2, 0, 16]] {
        let [x, dl] = [0, 1].map(|_| zeros_on(shape, DType::F32, dev).requires_grad_());
        let [db, gt, w, bi] = [15001, 15002, 15003, 15004].map(|s| leaf(&randn(&[16], s), dev, DType::F32));
        let (t1, n2) = nr_affine_full([&x, &dl, &db, &gt, &w, &bi], 1e-6, true, DType::F32);
        let g0 = zeros_on(shape, DType::F32, dev);
        let gs = n2.backward_with(&g0).unwrap();
        assert_eq!(t1.unwrap().dims(), &shape);
        for (name, p) in [("ddb", &db), ("dgate", &gt), ("dw", &w), ("db", &bi)] {
            assert_all_zero(gs.get(p).unwrap(), &format!("zero-dim {shape:?} {name}"));
        }

        let ya = try_gated_residual_add(&x, &dl, Some(&db), Some(&gt), DType::F32).unwrap().unwrap();
        let gsa = ya.backward_with(&g0).unwrap();
        assert_all_zero(gsa.get(&db).unwrap(), &format!("zero-dim add {shape:?} ddb"));
        assert_all_zero(gsa.get(&gt).unwrap(), &format!("zero-dim add {shape:?} dgate"));
    }

    let [x, dl] = [15103, 15104].map(|s| leaf(&randn(&[2, 9, 19], s), dev, DType::F32));
    let [db, gt, w, bi] = [15105, 15106, 15107, 15108].map(|s| leaf(&randn(&[19], s), dev, DType::F32));
    let (t1, n2) = nr_affine_full([&x, &dl, &db, &gt, &w, &bi], 1e-6, true, DType::F32);
    assert_all_finite(t1.as_ref().unwrap(), "poison norm_res_train t1");
    assert_all_finite(&n2, "poison norm_res_train n2");
    let gs = n2.backward_with(&to_dev(&randn(&[2, 9, 19], 15109), dev, DType::F32)).unwrap();
    for (tag, p) in [("dx", &x), ("dd", &dl), ("ddb", &db), ("dgt", &gt), ("dw", &w), ("db", &bi)] {
        assert_all_finite(gs.get(p).unwrap(), &format!("poison norm_res {tag}"));
    }
    assert_registered(&ctx, "norm_residual train poison");
}

/// Below the 8 storage slots of `norm_bwd_one_pass`, LayerNorm and RMSNorm keep the two-pass backward and its
/// gradients. (The cap is global to the process, so this needs `TEST_LOCK`, which the crate's unit tests do not have.)
#[test]
fn norm_backward_honours_the_storage_slot_cap() {
    let _poison = PoisonGuard::enable();
    let Some((dev, ctx)) = private_dev() else { return };
    let caps = ctx.caps();
    let one_pass = caps.subgroups && caps.subgroup_size == (32, 32) && caps.max_storage_buffers >= 8;
    let (n, d) = (300usize, 96usize);
    let (x, w) = (randn(&[n, d], 9981), randn(&[d], 9982));
    let (b, g) = (randn(&[d], 9983), to_dev(&randn(&[n, d], 9984), dev, DType::F32));
    let run = |rms: bool, cap: Option<u32>| {
        let _cap = SlotsCapGuard::set(cap);
        let [x, w, b] = [&x, &w, &b].map(|t| leaf(t, dev, DType::F32));
        let y =
            if rms { x.rms_norm(Some(&w), 1e-5) } else { x.layer_norm(Some(&w), Some(&b), 1e-5) }.unwrap();
        let (gs, ops) = trace_ops(&ctx, || y.backward_with(&g).unwrap());
        let grads: Vec<_> = [&x, &w, &b].into_iter().filter_map(|t| gs.get(t).cloned()).collect();
        (grads, op_names(&ops).contains(&"norm_bwd_one_pass"))
    };
    for rms in [false, true] {
        let (free, free_one) = run(rms, None);
        let (at_8, one_at_8) = run(rms, Some(8));
        let (at_7, one_at_7) = run(rms, Some(7));
        assert_eq!((free_one, one_at_8, one_at_7), (one_pass, one_pass, false), "rms={rms}");
        assert_eq!(free.len(), if rms { 2 } else { 3 });
        for (i, ((a, b), c)) in free.iter().zip(&at_8).zip(&at_7).enumerate() {
            assert_eq!(f32_bits(a), f32_bits(b), "rms={rms} gradient {i} at 8 slots");
            assert_close(c, a, 1e-3, 1e-3, &format!("rms={rms} gradient {i} at 7 slots"));
        }
    }
    assert_registered(&ctx, "norm_backward_honours_the_storage_slot_cap");
}
