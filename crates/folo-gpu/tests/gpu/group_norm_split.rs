//! Integration tests for spatial-split two-pass GroupNorm (+ optional FiLM + GELU/SiLU) fwd & bwd.

use folo_core::{DType, Device, NormAct, Tensor, with_no_grad};

use super::{
    TEST_LOCK, assert_all_finite, assert_close, assert_nan_pattern_matches, assert_registered, check_grad,
    check_replay, close, cpu_leaf, f32s, float_dtypes, full_on, leaf, leaf_vec, quant_f16, randn,
    shared_gpu_locked, to_dev, trace_groups,
};

#[test]
fn spatial_split_f32_f16_optional_and_nonsplit_match() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);

    for (idx, &(sh @ [n, c, _, _], g)) in
        [([1, 32, 128, 64], 8), ([2, 32, 64, 64], 8), ([1, 32, 12, 28], 1), ([1, 3, 45, 47], 3)]
            .iter()
            .enumerate()
    {
        let (ng, s0) = ((n * g) as u32, 100 + idx as u64 * 7);
        let (x, w, b, go) = (
            randn(&sh, s0),
            randn(&[c], s0 + 1).add_scalar(1.0).unwrap(),
            randn(&[c], s0 + 2),
            randn(&sh, s0 + 5),
        );
        let (fs, fb) = (
            randn(&[n, c], s0 + 3).mul_scalar(0.25).unwrap(),
            randn(&[n, c], s0 + 4).mul_scalar(0.25).unwrap(),
        );

        let check_f32 = |act: NormAct, proj: Option<&Tensor>| {
            let run = |d| {
                let [xd, wd, bd] = [&x, &w, &b].map(|t| leaf(t, d, DType::F32));
                let (pd, up) = (proj.map(|p| leaf(p, d, DType::F32)), to_dev(&go, d, DType::F32));
                let eval = || {
                    let y = if let Some(p) = &pd {
                        xd.group_norm_film_act(
                            g,
                            Some(&wd),
                            Some(&bd),
                            Some(&p.narrow(1, 0, c).unwrap()),
                            Some(&p.narrow(1, c, c).unwrap()),
                            1e-5,
                            act,
                        )
                    } else if act == NormAct::None {
                        xd.group_norm(g, Some(&wd), Some(&bd), 1e-5)
                    } else {
                        xd.group_norm_act(g, Some(&wd), Some(&bd), 1e-5, act)
                    }
                    .unwrap();
                    (y.clone(), y.backward_with(&up).unwrap())
                };
                let ((y, gr), ops) =
                    if d == Device::Cpu { (eval(), vec![]) } else { trace_groups(&ctx, eval) };
                (y, gr, [xd, wd, bd], pd, ops)
            };
            let ((yc, gc, [xc, wc, bc], pc, _), (yg, gg, [xg, wg, bg], pg, ops)) =
                (run(Device::Cpu), run(dev));
            let (ks, ptol): (&[&str], f32) = if proj.is_some() {
                (&["gn_film_apply_split", "gn_film_bwd_dx_part", "gn_film_bwd_dx_apply"], 8e-3)
            } else if act == NormAct::None {
                (&["gn_stats_part", "gn_apply_split", "gn_bwd_dx_part", "gn_bwd_dx_apply"], 5e-3)
            } else {
                (&["gn_stats_part", "gn_apply_split", "gn_act_bwd_dx_part", "gn_act_bwd_dx_apply"], 5e-3)
            };
            for &want in ks {
                assert!(
                    ops.iter().any(|&(nm, grp)| nm == want && grp[0] >= 2 && grp[1] == ng),
                    "missing {want}"
                );
            }
            close(&yg, &yc, 5e-4, "f32 fwd");
            check_grad(&gg, &gc, &xg, &xc, 5e-4, 5e-4, "f32 dx");
            check_grad(&gg, &gc, &wg, &wc, ptol, 1e-3, "f32 dw");
            check_grad(&gg, &gc, &bg, &bc, ptol, 1e-3, "f32 db");
            if let (Some(pg), Some(pc)) = (&pg, &pc) {
                check_grad(&gg, &gc, pg, pc, ptol, 1e-3, "f32 dproj");
            }
        };
        let proj = Tensor::cat(&[&fs, &fb], 1).unwrap();
        for act in [NormAct::None, NormAct::Silu, NormAct::Gelu] {
            if idx < 2 || act != NormAct::Gelu {
                check_f32(act, None);
            }
            check_f32(act, Some(&proj));
        }

        if has_f16 {
            let [xq, goq, fsq, fbq, wq, bq] = [&x, &go, &fs, &fb, &w, &b].map(quant_f16);
            for (pdt, act, film) in [
                (DType::F32, NormAct::None, false),
                (DType::F16, NormAct::Silu, false),
                (DType::F32, NormAct::Gelu, true),
                (DType::F16, NormAct::Silu, true),
            ] {
                let (wr, br) = if pdt == DType::F16 { (&wq, &bq) } else { (&w, &b) };
                let fwd = |[x, w, b, sc, sh]: &[Tensor; 5]| {
                    if film {
                        x.group_norm_film_act(g, Some(w), Some(b), Some(sc), Some(sh), 1e-5, act)
                    } else {
                        x.group_norm_act(g, Some(w), Some(b), 1e-5, act)
                    }
                    .unwrap()
                };
                let ins = [&xq, wr, br, &fsq, &fbq];
                let (cpu, gpu) = (
                    ins.map(cpu_leaf),
                    std::array::from_fn(|i| leaf(ins[i], dev, if i == 0 { DType::F16 } else { pdt })),
                );
                let (yc, yg) = (fwd(&cpu), fwd(&gpu));
                let (gc, gg) = (
                    yc.backward_with(&goq).unwrap(),
                    yg.backward_with(&to_dev(&goq, dev, DType::F16)).unwrap(),
                );
                assert_eq!((yg.dtype(), gg.get(&gpu[0]).unwrap().dtype()), (DType::F16, DType::F16));
                close(&yg, &yc, 2e-2, "f16 fwd");
                let sa = if sh[0] * sh[2] * sh[3] >= 8192 { 5e-1 } else { 1e-1 };
                for i in 0..if film { 5 } else { 3 } {
                    let (atol, rtol) = if i == 0 { (4e-2, 3e-2) } else { (sa, 2e-2) };
                    check_grad(&gg, &gc, &gpu[i], &cpu[i], atol, rtol, "f16 grad");
                }
            }
        }
    }

    // Optional weight/bias/FiLM subsets.
    let (x, w, b, fs, fb, go) = (
        randn(&[1, 16, 64, 64], 501),
        randn(&[16], 502).add_scalar(1.0).unwrap(),
        randn(&[16], 503),
        randn(&[1, 16], 504).mul_scalar(0.3).unwrap(),
        randn(&[1, 16], 505).mul_scalar(0.3).unwrap(),
        randn(&[1, 16, 64, 64], 506),
    );
    for (hw, hb, hfs, hfb, act) in [
        (false, false, false, false, NormAct::None),
        (true, false, false, false, NormAct::Silu),
        (false, true, false, false, NormAct::Gelu),
        (false, false, true, true, NormAct::Silu),
    ] {
        let run = |d| {
            let (xd, wd, bd, fsd, fbd) = (
                leaf(&x, d, DType::F32),
                hw.then(|| leaf(&w, d, DType::F32)),
                hb.then(|| leaf(&b, d, DType::F32)),
                hfs.then(|| leaf(&fs, d, DType::F32)),
                hfb.then(|| leaf(&fb, d, DType::F32)),
            );
            let y = xd
                .group_norm_film_act(4, wd.as_ref(), bd.as_ref(), fsd.as_ref(), fbd.as_ref(), 1e-5, act)
                .unwrap();
            (y.clone(), y.backward_with(&to_dev(&go, d, DType::F32)).unwrap().remove(&xd).unwrap())
        };
        let ((yc, dxc), (yg, dxg)) = (run(Device::Cpu), run(dev));
        close(&yg, &yc, 5e-4, "opt fwd");
        close(&dxg, &dxc, 5e-4, "opt dx");
    }

    // Spatial-split matches non-split GPU path.
    let (x1, go1, wt, bs, fs1, fb1) = (
        randn(&[1, 32, 32, 64], 701),
        randn(&[1, 32, 32, 64], 702),
        randn(&[32], 703).add_scalar(1.0).unwrap(),
        randn(&[32], 704),
        randn(&[1, 32], 705).mul_scalar(0.25).unwrap(),
        randn(&[1, 32], 706).mul_scalar(0.25).unwrap(),
    );
    let [x32, go32, fs32, fb32] = [&x1, &go1, &fs1, &fb1].map(|t| Tensor::cat(&vec![t; 32], 0).unwrap());
    for &dt in float_dtypes(has_f16) {
        let tol = if dt == DType::F16 { 5e-3 } else { 5e-5 };
        for (film, act) in [(false, NormAct::None), (false, NormAct::Silu), (true, NormAct::Gelu)] {
            let (wg, bg) = (leaf(&wt, dev, dt), leaf(&bs, dev, dt));
            let run = |x: &Tensor, go: &Tensor, fs: &Tensor, fb: &Tensor| {
                let (xg, fsg, fbg, gog) =
                    (leaf(x, dev, dt), leaf(fs, dev, dt), leaf(fb, dev, dt), to_dev(go, dev, dt));
                trace_groups(&ctx, || {
                    let y = if film {
                        xg.group_norm_film_act(8, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, act)
                    } else {
                        xg.group_norm_act(8, Some(&wg), Some(&bg), 1e-5, act)
                    }
                    .unwrap();
                    (y.clone(), y.backward_with(&gog).unwrap().remove(&xg).unwrap())
                })
            };
            let (((y1, dx1), ops1), ((y32, dx32), ops32)) =
                (run(&x1, &go1, &fs1, &fb1), run(&x32, &go32, &fs32, &fb32));
            assert!(
                ops1.iter().any(|&(n, _)| n == "gn_stats_part")
                    && ops32.iter().any(|&(n, _)| n == if film { "gn_film_fwd" } else { "gn_fwd" })
            );
            close(&y1, &y32.narrow(0, 0, 1).unwrap(), tol, "split vs nonsplit fwd");
            close(&dx1, &dx32.narrow(0, 0, 1).unwrap(), tol, "split vs nonsplit dx");
        }
    }
    assert_registered(&ctx, "gn_split");
}

#[test]
fn spatial_split_stability_extremes_and_forward_plans() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };

    // 1. Large offset stability.
    for (offset, scale, fwd_tol, sh, g) in [
        (10_000.0f32, 1.0f32, 4e-3f32, [1usize, 32, 64, 64], 8usize),
        (1_000.0, 1e-2, 2.5e-2, [1, 32, 64, 64], 8),
        (1_000_000.0, 1.0, 3e-1, [1, 8, 64, 64], 4),
    ] {
        let x = randn(&sh, 900 + offset as u64).mul_scalar(scale).unwrap().add_scalar(offset).unwrap();
        let (yc, xg) = (x.group_norm(g, None, None, 1e-5).unwrap(), leaf(&x, dev, DType::F32));
        let ((yg, dxg), ops) = trace_groups(&ctx, || {
            let y = xg.group_norm(g, None, None, 1e-5).unwrap();
            (y.clone(), y.sum_all().unwrap().backward().unwrap().remove(&xg).unwrap())
        });
        assert!(ops.iter().any(|&(n, _)| n == "gn_stats_part"));
        assert_close(&yg, &yc, fwd_tol, 2e-3, "large offset");
        let (yg_v, yc_v, dx_v) = (f32s(&yg), f32s(&yc), f32s(&dxg));
        assert!(dx_v.iter().all(|v| v.is_finite()));
        let glen = yg_v.len() / g;
        let std_of = |sl: &[f32]| {
            let mu = sl.iter().map(|&v| v as f64).sum::<f64>() / sl.len() as f64;
            (sl.iter().map(|&v| (v as f64 - mu).powi(2)).sum::<f64>() / sl.len() as f64).sqrt()
        };
        let sum_lim = 1e-4 * (glen as f32) / (scale * scale + 1e-5).sqrt();
        for gi in 0..g {
            let r = gi * glen..(gi + 1) * glen;
            assert!(
                (std_of(&yg_v[r.clone()]) - std_of(&yc_v[r.clone()])).abs()
                    < if offset / scale >= 1e5 { 1e-2 } else { 1e-3 }
            );
            assert!(dx_v[r].iter().sum::<f32>().abs() < sum_lim);
        }
    }

    // 2. Extreme values, MIN_POSITIVE, NaN/Inf, mixed scale, and constant-input eps stability.
    let m = 8192usize;
    let two = |v: f32| (0..m).map(|i| if i < m / 2 { v } else { -v }).collect::<Vec<_>>();
    for (lbl, vals) in [("1e37", two(1e37)), ("1e-23", two(1e-23))] {
        let xc = Tensor::from_vec(vals, [1, 1, 1, m]).unwrap();
        let xg = leaf(&xc, dev, DType::F32);
        let yg = xg.group_norm(1, None, None, 0.0).unwrap();
        close(&yg, &xc.group_norm(1, None, None, 0.0).unwrap(), 1e-4, lbl);
        assert_all_finite(
            yg.backward_with(&to_dev(&randn(&[1, 1, 1, m], 950), dev, DType::F32)).unwrap().get(&xg).unwrap(),
            lbl,
        );
    }
    let mut mp = vec![0.0f32; m];
    (mp[m - 2], mp[m - 1]) = (f32::MIN_POSITIVE, -f32::MIN_POSITIVE);
    let xg = leaf_vec(mp, [1, 1, 1, m], dev, DType::F32);
    let ((yg, dxg), ops) = trace_groups(&ctx, || {
        let y = xg.group_norm(1, None, None, 0.0).unwrap();
        (
            y.clone(),
            y.backward_with(&to_dev(&randn(&[1, 1, 1, m], 951).mul_scalar(1e-2).unwrap(), dev, DType::F32))
                .unwrap()
                .remove(&xg)
                .unwrap(),
        )
    });
    let (yv, ws) = (f32s(&yg), ((m / 2) as f32).sqrt());
    assert!(
        ops.iter().any(|&(n, _)| n == "gn_stats_part")
            && yv[..m - 2].iter().all(|&v| v == 0.0)
            && (yv[m - 2] - ws).abs() < 1e-3
            && (yv[m - 1] + ws).abs() < 1e-3
    );
    assert_all_finite(&dxg, "min_pos dx");

    for (idx, val) in [(m - 13, f32::NAN), (m / 3, f32::INFINITY)] {
        let mut v = vec![1.0f32; m];
        v[idx] = val;
        let xc = Tensor::from_vec(v, [1, 1, 1, m]).unwrap();
        assert_nan_pattern_matches(
            &xc.to_device(dev).unwrap().group_norm(1, None, None, 1e-5).unwrap(),
            &xc.group_norm(1, None, None, 1e-5).unwrap(),
            0.0,
            0.0,
            "nan/inf",
        );
    }

    let hmix = |lo: f32, hi: f32| {
        (0..m)
            .map(|i| {
                let a = if i < m / 2 { lo } else { hi };
                if i.is_multiple_of(2) { a } else { -a }
            })
            .collect::<Vec<_>>()
    };
    for (vals, eps, atol) in [
        (hmix(1e13, 1.01e13), 1e-5f32, 1e-17f32),
        (hmix(9.9e-12, 1.01e-11), 0.0, 1e7),
        (hmix(1e-28, 1e25), 0.0, 1e-29),
    ] {
        let (x, go) = (Tensor::from_vec(vals, [1, 1, 1, m]).unwrap(), randn(&[1, 1, 1, m], 1501));
        let (xc, xg, go_g) = (cpu_leaf(&x), leaf(&x, dev, DType::F32), to_dev(&go, dev, DType::F32));
        let yc = xc.group_norm(1, None, None, eps).unwrap();
        let dxc = yc.backward_with(&go).unwrap().remove(&xc).unwrap();
        let ((yg, dxg), ops) = trace_groups(&ctx, || {
            let y = xg.group_norm(1, None, None, eps).unwrap();
            (y.clone(), y.backward_with(&go_g).unwrap().remove(&xg).unwrap())
        });
        for want in ["gn_stats_part", "gn_apply_split", "gn_bwd_dx_part", "gn_bwd_dx_apply"] {
            assert!(ops.iter().any(|&(n, grp)| n == want && grp[0] >= 2));
        }
        close(&yg, &yc, 1e-4, "mixed fwd");
        assert_close(&dxg, &dxc, atol, 1e-4, "mixed dx");
    }

    let (w, b, go, eps) = (
        Tensor::from_slice(&[1.5f32], [1]).unwrap(),
        Tensor::from_slice(&[-0.25f32], [1]).unwrap(),
        randn(&[1, 1, 1, m], 1502),
        3e-7f32,
    );
    let go_g = to_dev(&go, dev, DType::F32);
    let run_c = |xv: f32| {
        let (xg, wg, bg) = (
            full_on([1, 1, 1, m], xv, DType::F32, dev).requires_grad_(),
            leaf(&w, dev, DType::F32),
            leaf(&b, dev, DType::F32),
        );
        let ((yg, gg), ops) = trace_groups(&ctx, || {
            let y = xg.group_norm(1, Some(&wg), Some(&bg), eps).unwrap();
            (y.clone(), y.backward_with(&go_g).unwrap())
        });
        assert!(ops.iter().any(|&(n, grp)| n == "gn_stats_part" && grp[0] >= 2));
        (yg, gg, xg, wg, bg)
    };
    let (xc, wc, bc) =
        (cpu_leaf(&Tensor::full([1, 1, 1, m], (1u64 << 47) as f32)), cpu_leaf(&w), cpu_leaf(&b));
    let yc = xc.group_norm(1, Some(&wc), Some(&bc), eps).unwrap();
    let gc = yc.backward_with(&go).unwrap();
    let (yg, gg, xg, wg, bg) = run_c((1u64 << 47) as f32);
    close(&yg, &yc, 1e-4, "const 2^47 fwd");
    check_grad(&gg, &gc, &xg, &xc, 1e-1, 1e-4, "2^47 dx");
    check_grad(&gg, &gc, &wg, &wc, 1e-4, 1e-4, "2^47 dw");
    check_grad(&gg, &gc, &bg, &bc, 1e-2, 1e-4, "2^47 db");

    let (yg, gg, xg, _, _) = run_c(1e14f32);
    let (go_v, inv_s) = (f32s(&go), 1.0f64 / (eps as f64).sqrt());
    let mgw = go_v.iter().map(|&v| 1.5 * v as f64).sum::<f64>() / m as f64;
    let want_dx = Tensor::from_vec(
        go_v.iter().map(|&v| ((1.5 * v as f64 - mgw) * inv_s) as f32).collect(),
        [1, 1, 1, m],
    )
    .unwrap();
    close(&yg, &Tensor::full([1, 1, 1, m], -0.25f32), 1e-4, "const 1e14 fwd");
    assert_close(gg.get(&xg).unwrap(), &want_dx, 1e-1, 1e-4, "const 1e14 dx");

    // 3. ForwardPlans bit-identical replay.
    for &dt in float_dtypes(folo_core::backend::computes_f16(dev)) {
        let (x, w, b, proj) = (
            to_dev(&randn(&[1, 32, 128, 64], 1201), dev, dt),
            to_dev(&randn(&[32], 1202).add_scalar(1.0).unwrap(), dev, dt),
            to_dev(&randn(&[32], 1203), dev, dt),
            to_dev(&randn(&[1, 64], 1204).mul_scalar(0.25).unwrap(), dev, dt),
        );
        let run_step = |ins: &[&Tensor]| -> folo_core::Result<Vec<Tensor>> {
            let y1 = ins[0].group_norm_film_act(
                8,
                Some(&w),
                Some(&b),
                Some(&ins[1].narrow(1, 0, 32)?),
                Some(&ins[1].narrow(1, 32, 32)?),
                1e-5,
                NormAct::Silu,
            )?;
            Ok(vec![y1.group_norm_act(8, Some(&w), Some(&b), 1e-5, NormAct::Gelu)?])
        };
        let eager = with_no_grad(|| run_step(&[&x, &proj]).unwrap());
        check_replay(&ctx, 6, &[&eager[0]], |plans| {
            plans.run_many(
                &[if dt == DType::F16 { 2 } else { 1 }],
                &[&x, &proj],
                &|v| [&w, &b].into_iter().for_each(v),
                run_step,
            )
        });
    }
    assert_registered(&ctx, "gn_split_plans");
}
