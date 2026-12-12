//! Integration tests for spatial-split two-pass GroupNorm (+ optional FiLM + GELU/SiLU)
//! forward and backward `dx` kernels.

use folo_core::{DType, Device, NormAct, Tensor};
use folo_gpu::ForwardPlans;

use super::{
    TEST_LOCK, assert_close, assert_nan_pattern_matches, assert_registered, leaf, quant_f16, randn,
    shared_gpu_locked, to_dev, trace_ops,
};

fn trace_names<R>(ctx: &folo_gpu::GpuContext, f: impl FnOnce() -> R) -> (R, Vec<(&'static str, [u32; 3])>) {
    let (r, ops) = trace_ops(ctx, f);
    (r, ops.into_iter().map(|o| (o.name, o.groups)).collect())
}

#[test]
fn spatial_split_f32_and_f16_shapes_acts_and_film_match_cpu() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let has_f16 = folo_core::backend::computes_f16(dev);

    let cases: &[([usize; 4], usize, &str)] = &[
        ([1, 32, 128, 64], 8, "S=32 hw_vec4 units=8192"),
        ([1, 32, 64, 64], 8, "S=16 hw_vec4 units=4096"),
        ([2, 32, 64, 64], 8, "B=2 S=16 hw_vec4 units=4096"),
        ([1, 32, 12, 28], 1, "S=10 hw_vec4 multi-iter step_s wrap"),
        ([1, 8, 45, 47], 2, "odd cross-ch vec4 hw=2115"),
        ([1, 3, 45, 47], 3, "odd scalar hw=2115"),
        ([1, 16, 47, 49], 4, "odd tail split hw=2303"),
    ];

    for (idx, &(shape, g, label)) in cases.iter().enumerate() {
        let (n, c, ng) = (shape[0], shape[1], (shape[0] * g) as u32);
        let s0 = 100 + idx as u64 * 7;
        let (x, w, b, fs, fb, go) = (
            randn(&shape, s0),
            randn(&[c], s0 + 1).add_scalar(1.0).unwrap(),
            randn(&[c], s0 + 2),
            randn(&[n, c], s0 + 3).mul_scalar(0.25).unwrap(),
            randn(&[n, c], s0 + 4).mul_scalar(0.25).unwrap(),
            randn(&shape, s0 + 5),
        );

        let acts: &[NormAct] = if idx < 3 {
            &[NormAct::None, NormAct::Silu, NormAct::Gelu]
        } else {
            &[NormAct::None, NormAct::Silu]
        };
        for &act in acts {
            let (xc, wc, bc) =
                (x.detach().requires_grad_(), w.detach().requires_grad_(), b.detach().requires_grad_());
            let yc = if act == NormAct::None {
                xc.group_norm(g, Some(&wc), Some(&bc), 1e-5).unwrap()
            } else {
                xc.group_norm_act(g, Some(&wc), Some(&bc), 1e-5, act).unwrap()
            };
            let gc = yc.backward_with(&go).unwrap();

            let (xg, wg, bg, go_g) = (
                leaf(&x, dev, DType::F32),
                leaf(&w, dev, DType::F32),
                leaf(&b, dev, DType::F32),
                to_dev(&go, dev, DType::F32),
            );
            let ((yg, gg), ops) = trace_names(&ctx, || {
                let y = if act == NormAct::None {
                    xg.group_norm(g, Some(&wg), Some(&bg), 1e-5).unwrap()
                } else {
                    xg.group_norm_act(g, Some(&wg), Some(&bg), 1e-5, act).unwrap()
                };
                let gr = y.backward_with(&go_g).unwrap();
                (y, gr)
            });
            let (wp, wa) = if act == NormAct::None {
                ("gn_bwd_dx_part", "gn_bwd_dx_apply")
            } else {
                ("gn_act_bwd_dx_part", "gn_act_bwd_dx_apply")
            };
            for want in ["gn_stats_part", "gn_apply_split", wp, wa] {
                assert!(
                    ops.iter().any(|&(name, grp)| name == want && grp[0] >= 2 && grp[1] == ng),
                    "{label} {act:?}: missing {want}"
                );
            }
            assert_close(&yg, &yc, 5e-4, 5e-4, &format!("f32 fwd {label} {act:?}"));
            assert_close(
                gg.get(&xg).unwrap(),
                gc.get(&xc).unwrap(),
                5e-4,
                5e-4,
                &format!("f32 dx {label} {act:?}"),
            );
            assert_close(
                gg.get(&wg).unwrap(),
                gc.get(&wc).unwrap(),
                5e-3,
                1e-3,
                &format!("f32 dw {label} {act:?}"),
            );
            assert_close(
                gg.get(&bg).unwrap(),
                gc.get(&bc).unwrap(),
                5e-3,
                1e-3,
                &format!("f32 db {label} {act:?}"),
            );
        }

        if matches!(idx, 0 | 2 | 3 | 4 | 5) {
            let proj = Tensor::cat(&[&fs, &fb], 1).unwrap();
            for act in [NormAct::None, NormAct::Silu, NormAct::Gelu] {
                let (xc, wc, bc, pc) = (
                    x.detach().requires_grad_(),
                    w.detach().requires_grad_(),
                    b.detach().requires_grad_(),
                    proj.detach().requires_grad_(),
                );
                let yc = xc
                    .group_norm_film_act(
                        g,
                        Some(&wc),
                        Some(&bc),
                        Some(&pc.narrow(1, 0, c).unwrap()),
                        Some(&pc.narrow(1, c, c).unwrap()),
                        1e-5,
                        act,
                    )
                    .unwrap();
                let gc = yc.backward_with(&go).unwrap();

                let (xg, wg, bg, pg, go_g) = (
                    leaf(&x, dev, DType::F32),
                    leaf(&w, dev, DType::F32),
                    leaf(&b, dev, DType::F32),
                    leaf(&proj, dev, DType::F32),
                    to_dev(&go, dev, DType::F32),
                );
                let ((yg, gg), ops) = trace_names(&ctx, || {
                    let y = xg
                        .group_norm_film_act(
                            g,
                            Some(&wg),
                            Some(&bg),
                            Some(&pg.narrow(1, 0, c).unwrap()),
                            Some(&pg.narrow(1, c, c).unwrap()),
                            1e-5,
                            act,
                        )
                        .unwrap();
                    let gr = y.backward_with(&go_g).unwrap();
                    (y, gr)
                });
                for want in ["gn_film_apply_split", "gn_film_bwd_dx_part", "gn_film_bwd_dx_apply"] {
                    assert!(
                        ops.iter().any(|&(name, grp)| name == want && grp[0] >= 2 && grp[1] == ng),
                        "{label} film {act:?}: missing {want}"
                    );
                }
                assert_close(&yg, &yc, 5e-4, 5e-4, &format!("f32 film fwd {label} {act:?}"));
                assert_close(
                    gg.get(&xg).unwrap(),
                    gc.get(&xc).unwrap(),
                    5e-4,
                    5e-4,
                    &format!("f32 film dx {label} {act:?}"),
                );
                assert_close(
                    gg.get(&wg).unwrap(),
                    gc.get(&wc).unwrap(),
                    8e-3,
                    1e-3,
                    &format!("f32 film dw {label} {act:?}"),
                );
                assert_close(
                    gg.get(&bg).unwrap(),
                    gc.get(&bc).unwrap(),
                    8e-3,
                    1e-3,
                    &format!("f32 film db {label} {act:?}"),
                );
                assert_close(
                    gg.get(&pg).unwrap(),
                    gc.get(&pc).unwrap(),
                    8e-3,
                    1e-3,
                    &format!("f32 film dproj {label} {act:?}"),
                );
            }
        }

        if has_f16 {
            let (xq, goq, fsq, fbq, wq, bq) =
                (quant_f16(&x), quant_f16(&go), quant_f16(&fs), quant_f16(&fb), quant_f16(&w), quant_f16(&b));
            for (pdt, act, with_film) in [
                (DType::F32, NormAct::None, false),
                (DType::F16, NormAct::Silu, false),
                (DType::F32, NormAct::Gelu, true),
                (DType::F16, NormAct::Silu, true),
            ] {
                if idx >= 4 && with_film && pdt == DType::F16 {
                    continue;
                }
                let (w_ref, b_ref) = if pdt == DType::F16 { (&wq, &bq) } else { (&w, &b) };
                let (xc, wc, bc, fsc, fbc) = (
                    xq.detach().requires_grad_(),
                    w_ref.detach().requires_grad_(),
                    b_ref.detach().requires_grad_(),
                    fsq.detach().requires_grad_(),
                    fbq.detach().requires_grad_(),
                );
                let yc = if with_film {
                    xc.group_norm_film_act(g, Some(&wc), Some(&bc), Some(&fsc), Some(&fbc), 1e-5, act)
                        .unwrap()
                } else {
                    xc.group_norm_act(g, Some(&wc), Some(&bc), 1e-5, act).unwrap()
                };
                let gc = yc.backward_with(&goq).unwrap();

                let (xg, wg, bg, fsg, fbg) = (
                    leaf(&xq, dev, DType::F16),
                    leaf(w_ref, dev, pdt),
                    leaf(b_ref, dev, pdt),
                    leaf(&fsq, dev, pdt),
                    leaf(&fbq, dev, pdt),
                );
                let yg = if with_film {
                    xg.group_norm_film_act(g, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, act)
                        .unwrap()
                } else {
                    xg.group_norm_act(g, Some(&wg), Some(&bg), 1e-5, act).unwrap()
                };
                assert_eq!(yg.dtype(), DType::F16);
                assert_close(&yg, &yc, 2e-2, 2e-2, &format!("f16 fwd {label} {act:?}"));
                let gg = yg.backward_with(&to_dev(&goq, dev, DType::F16)).unwrap();
                assert_eq!(gg.get(&xg).unwrap().dtype(), DType::F16);
                assert_close(
                    gg.get(&xg).unwrap(),
                    gc.get(&xc).unwrap(),
                    4e-2,
                    3e-2,
                    &format!("f16 dx {label}"),
                );
                let sa = if shape[0] * shape[2] * shape[3] >= 8192 { 5e-1 } else { 1e-1 };
                assert_close(
                    gg.get(&wg).unwrap(),
                    gc.get(&wc).unwrap(),
                    sa,
                    2e-2,
                    &format!("f16 dw {label}"),
                );
                assert_close(
                    gg.get(&bg).unwrap(),
                    gc.get(&bc).unwrap(),
                    sa,
                    2e-2,
                    &format!("f16 db {label}"),
                );
                if with_film {
                    assert_close(
                        gg.get(&fsg).unwrap(),
                        gc.get(&fsc).unwrap(),
                        sa,
                        2e-2,
                        &format!("f16 dscale {label}"),
                    );
                    assert_close(
                        gg.get(&fbg).unwrap(),
                        gc.get(&fbc).unwrap(),
                        sa,
                        2e-2,
                        &format!("f16 dshift {label}"),
                    );
                }
            }
        }
    }

    // Optional weight/bias/FiLM subsets on spatial-split shape.
    let (x, w, b, fs, fb, go) = (
        randn(&[1, 16, 64, 64], 501),
        randn(&[16], 502).add_scalar(1.0).unwrap(),
        randn(&[16], 503),
        randn(&[1, 16], 504).mul_scalar(0.3).unwrap(),
        randn(&[1, 16], 505).mul_scalar(0.3).unwrap(),
        randn(&[1, 16, 64, 64], 506),
    );
    for (hw_on, hb_on, hfs_on, hfb_on, act) in [
        (false, false, false, false, NormAct::None),
        (true, false, false, false, NormAct::Silu),
        (false, true, false, false, NormAct::Gelu),
        (false, false, true, false, NormAct::Silu),
        (false, false, false, true, NormAct::Gelu),
        (true, false, false, true, NormAct::None),
    ] {
        let run = |d: Device| {
            let (xd, wd, bd, fsd, fbd) = (
                leaf(&x, d, DType::F32),
                hw_on.then(|| leaf(&w, d, DType::F32)),
                hb_on.then(|| leaf(&b, d, DType::F32)),
                hfs_on.then(|| leaf(&fs, d, DType::F32)),
                hfb_on.then(|| leaf(&fb, d, DType::F32)),
            );
            let y = xd
                .group_norm_film_act(4, wd.as_ref(), bd.as_ref(), fsd.as_ref(), fbd.as_ref(), 1e-5, act)
                .unwrap();
            let gr = y.backward_with(&to_dev(&go, d, DType::F32)).unwrap();
            (y, gr.get(&xd).unwrap().clone())
        };
        let ((yc, dxc), (yg, dxg)) = (run(Device::Cpu), run(dev));
        assert_close(&yg, &yc, 5e-4, 5e-4, "opt fwd");
        assert_close(&dxg, &dxc, 5e-4, 5e-4, "opt dx");
    }
    assert_registered(&ctx, "gn_split");
}

#[test]
fn spatial_split_matches_nonsplit_gpu_path() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let (c, h, w_dim, g) = (32usize, 32usize, 64usize, 8usize);
    let (x1, go1, wt, bs, fs1, fb1) = (
        randn(&[1, c, h, w_dim], 701),
        randn(&[1, c, h, w_dim], 702),
        randn(&[c], 703).add_scalar(1.0).unwrap(),
        randn(&[c], 704),
        randn(&[1, c], 705).mul_scalar(0.25).unwrap(),
        randn(&[1, c], 706).mul_scalar(0.25).unwrap(),
    );
    let (x32, go32, fs32, fb32) = (
        Tensor::cat(&vec![&x1; 32], 0).unwrap(),
        Tensor::cat(&vec![&go1; 32], 0).unwrap(),
        Tensor::cat(&vec![&fs1; 32], 0).unwrap(),
        Tensor::cat(&vec![&fb1; 32], 0).unwrap(),
    );

    let dts: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dts {
        for (with_film, act) in [
            (false, NormAct::None),
            (false, NormAct::Silu),
            (false, NormAct::Gelu),
            (true, NormAct::Silu),
            (true, NormAct::Gelu),
        ] {
            let (wg, bg) = (leaf(&wt, dev, dt), leaf(&bs, dev, dt));
            let run = |x: &Tensor, go: &Tensor, fs: &Tensor, fb: &Tensor| {
                let (xg, fsg, fbg, gog) =
                    (leaf(x, dev, dt), leaf(fs, dev, dt), leaf(fb, dev, dt), to_dev(go, dev, dt));
                trace_names(&ctx, || {
                    let y = if with_film {
                        xg.group_norm_film_act(g, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, act)
                            .unwrap()
                    } else {
                        xg.group_norm_act(g, Some(&wg), Some(&bg), 1e-5, act).unwrap()
                    };
                    let gr = y.backward_with(&gog).unwrap();
                    (y, gr.get(&xg).unwrap().clone())
                })
            };
            let ((y1, dx1), ops1) = run(&x1, &go1, &fs1, &fb1);
            let ((y32, dx32), ops32) = run(&x32, &go32, &fs32, &fb32);
            assert!(ops1.iter().any(|&(n, _)| n == "gn_stats_part"));
            assert!(ops32.iter().any(|&(n, _)| n == if with_film { "gn_film_fwd" } else { "gn_fwd" }));
            let tol = if dt == DType::F16 { 5e-3 } else { 5e-5 };
            assert_close(&y1, &y32.narrow(0, 0, 1).unwrap(), tol, tol, "split vs nonsplit fwd");
            assert_close(&dx1, &dx32.narrow(0, 0, 1).unwrap(), tol, tol, "split vs nonsplit dx");
        }
    }
}

#[test]
fn spatial_split_large_offset_and_extreme_stability() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };

    for (offset, scale, fwd_tol, shape, g) in [
        (10_000.0f32, 1.0f32, 4e-3f32, [1usize, 32, 64, 64], 8usize),
        (1_000.0, 1e-2, 2.5e-2, [1, 32, 64, 64], 8),
        (10_000.0, 1e-2, 4e-1, [1, 16, 64, 64], 4),
        (1_000_000.0, 1.0, 3e-1, [1, 8, 64, 64], 4),
    ] {
        let x = randn(&shape, 900 + offset as u64).mul_scalar(scale).unwrap().add_scalar(offset).unwrap();
        let yc = x.group_norm(g, None, None, 1e-5).unwrap();
        let xg = leaf(&x, dev, DType::F32);
        let ((yg, dxg), ops) = trace_names(&ctx, || {
            let y = xg.group_norm(g, None, None, 1e-5).unwrap();
            let gr = y.sum_all().unwrap().backward().unwrap();
            (y, gr.get(&xg).unwrap().clone())
        });
        assert!(ops.iter().any(|&(n, _)| n == "gn_stats_part"));
        assert_close(&yg, &yc, fwd_tol, 2e-3, &format!("large offset {offset}/{scale}"));
        let (yg_v, yc_v, dx_v) =
            (yg.to_vec::<f32>().unwrap(), yc.to_vec::<f32>().unwrap(), dxg.to_vec::<f32>().unwrap());
        assert!(dx_v.iter().all(|v| v.is_finite()));
        let glen = yg_v.len() / g;
        let std_of = |sl: &[f32]| -> f64 {
            let n = sl.len() as f64;
            let mu = sl.iter().map(|&v| v as f64).sum::<f64>() / n;
            (sl.iter().map(|&v| (v as f64 - mu).powi(2)).sum::<f64>() / n).sqrt()
        };
        let sum_lim = 1e-4 * (glen as f32) / (scale * scale + 1e-5).sqrt();
        for gi in 0..g {
            let rng_g = gi * glen..(gi + 1) * glen;
            assert!(
                (std_of(&yg_v[rng_g.clone()]) - std_of(&yc_v[rng_g.clone()])).abs()
                    < if offset / scale >= 1e5 { 1e-2 } else { 1e-3 }
            );
            assert!(dx_v[rng_g].iter().sum::<f32>().abs() < sum_lim);
        }
    }

    let m = 8192usize;
    let two_val = |v: f32| -> Vec<f32> { (0..m).map(|i| if i < m / 2 { v } else { -v }).collect() };
    for (label, vals) in [("1e37", two_val(1e37)), ("2e18", two_val(2e18)), ("1e-23", two_val(1e-23))] {
        let xc = Tensor::from_vec(vals, [1, 1, 1, m]).unwrap();
        let xg = leaf(&xc, dev, DType::F32);
        let yg = xg.group_norm(1, None, None, 0.0).unwrap();
        assert_close(
            &yg,
            &xc.group_norm(1, None, None, 0.0).unwrap(),
            1e-4,
            1e-4,
            &format!("extreme {label}"),
        );
        let dxg = yg
            .backward_with(&to_dev(&randn(&[1, 1, 1, m], 950), dev, DType::F32))
            .unwrap()
            .get(&xg)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(dxg.iter().all(|v| v.is_finite()));
    }

    // Sub-rstd mixed-split case (`MIN_POSITIVE` only in last split).
    let mut min_pos = vec![0.0f32; m];
    (min_pos[m - 2], min_pos[m - 1]) = (f32::MIN_POSITIVE, -f32::MIN_POSITIVE);
    let xg = leaf(&Tensor::from_vec(min_pos, [1, 1, 1, m]).unwrap(), dev, DType::F32);
    let go = to_dev(&randn(&[1, 1, 1, m], 951).mul_scalar(1e-2).unwrap(), dev, DType::F32);
    let ((yg, dxg), ops) = trace_names(&ctx, || {
        let y = xg.group_norm(1, None, None, 0.0).unwrap();
        let gr = y.backward_with(&go).unwrap();
        (y, gr.get(&xg).unwrap().clone())
    });
    assert!(ops.iter().any(|&(n, _)| n == "gn_stats_part"));
    let yv = yg.to_vec::<f32>().unwrap();
    let want_s = ((m / 2) as f32).sqrt();
    assert!(
        yv[..m - 2].iter().all(|&v| v == 0.0)
            && (yv[m - 2] - want_s).abs() < 1e-3
            && (yv[m - 1] + want_s).abs() < 1e-3
    );
    assert!(dxg.to_vec::<f32>().unwrap().iter().all(|v| v.is_finite()));

    for (label, idx, val) in [("nan", m - 13, f32::NAN), ("inf", m / 3, f32::INFINITY)] {
        let mut v = vec![1.0f32; m];
        v[idx] = val;
        let xc = Tensor::from_vec(v, [1, 1, 1, m]).unwrap();
        assert_nan_pattern_matches(
            &xc.to_device(dev).unwrap().group_norm(1, None, None, 1e-5).unwrap(),
            &xc.group_norm(1, None, None, 1e-5).unwrap(),
            0.0,
            0.0,
            label,
        );
    }
}

#[test]
fn spatial_split_mixed_scale_and_constant_eps_stability() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let m = 8192usize;
    let half_mix = |lo: f32, hi: f32| -> Vec<f32> {
        (0..m)
            .map(|i| {
                let mag = if i < m / 2 { lo } else { hi };
                if i % 2 == 0 { mag } else { -mag }
            })
            .collect()
    };

    for (label, vals, eps, dx_atol) in [
        ("mixed 1e13/1.01e13", half_mix(1e13, 1.01e13), 1e-5f32, 1e-17f32),
        ("mixed 9.9e-12/1.01e-11", half_mix(9.9e-12, 1.01e-11), 0.0, 1e7),
        ("wide 1e-28/1e25", half_mix(1e-28, 1e25), 0.0, 1e-29),
    ] {
        let (x, go) = (Tensor::from_vec(vals, [1, 1, 1, m]).unwrap(), randn(&[1, 1, 1, m], 1501));
        let xc = x.detach().requires_grad_();
        let yc = xc.group_norm(1, None, None, eps).unwrap();
        let dxc = yc.backward_with(&go).unwrap().get(&xc).unwrap().clone();
        let (xg, go_g) = (leaf(&x, dev, DType::F32), to_dev(&go, dev, DType::F32));
        let ((yg, dxg), ops) = trace_names(&ctx, || {
            let y = xg.group_norm(1, None, None, eps).unwrap();
            let gr = y.backward_with(&go_g).unwrap();
            (y, gr.get(&xg).unwrap().clone())
        });
        for want in ["gn_stats_part", "gn_apply_split", "gn_bwd_dx_part", "gn_bwd_dx_apply"] {
            assert!(ops.iter().any(|&(n, grp)| n == want && grp[0] >= 2), "{label}: missing {want}");
        }
        assert_close(&yg, &yc, 1e-4, 1e-4, &format!("{label} fwd"));
        assert_close(&dxg, &dxc, dx_atol, 1e-4, &format!("{label} dx"));
    }

    // Constant large inputs (`2^47` and `1e14`) with `eps = 3e-7`.
    let (w, b, go, eps) = (
        Tensor::from_slice(&[1.5f32], [1]).unwrap(),
        Tensor::from_slice(&[-0.25f32], [1]).unwrap(),
        randn(&[1, 1, 1, m], 1502),
        3e-7f32,
    );
    let go_g = to_dev(&go, dev, DType::F32);
    let x_p2 = Tensor::from_vec(vec![(1u64 << 47) as f32; m], [1, 1, 1, m]).unwrap();
    let (xc, wc, bc) =
        (x_p2.detach().requires_grad_(), w.detach().requires_grad_(), b.detach().requires_grad_());
    let yc = xc.group_norm(1, Some(&wc), Some(&bc), eps).unwrap();
    let gc = yc.backward_with(&go).unwrap();
    let (xg, wg, bg) = (leaf(&x_p2, dev, DType::F32), leaf(&w, dev, DType::F32), leaf(&b, dev, DType::F32));
    let ((yg, gg), ops) = trace_names(&ctx, || {
        let y = xg.group_norm(1, Some(&wg), Some(&bg), eps).unwrap();
        let gr = y.backward_with(&go_g).unwrap();
        (y, gr)
    });
    assert!(ops.iter().any(|&(n, grp)| n == "gn_stats_part" && grp[0] >= 2));
    assert_close(&yg, &yc, 1e-4, 1e-4, "const 2^47 fwd");
    assert_close(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), 1e-1, 1e-4, "const 2^47 dx");
    assert_close(gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), 1e-4, 1e-4, "const 2^47 dw");
    assert_close(gg.get(&bg).unwrap(), gc.get(&bc).unwrap(), 1e-2, 1e-4, "const 2^47 db");

    let (xg, wg, bg) = (
        leaf(&Tensor::from_vec(vec![1e14f32; m], [1, 1, 1, m]).unwrap(), dev, DType::F32),
        leaf(&w, dev, DType::F32),
        leaf(&b, dev, DType::F32),
    );
    let ((yg, gg), ops) = trace_names(&ctx, || {
        let y = xg.group_norm(1, Some(&wg), Some(&bg), eps).unwrap();
        let gr = y.backward_with(&go_g).unwrap();
        (y, gr)
    });
    assert!(ops.iter().any(|&(n, grp)| n == "gn_stats_part" && grp[0] >= 2));
    let go_v = go.to_vec::<f32>().unwrap();
    let mean_gw = go_v.iter().map(|&v| 1.5f64 * v as f64).sum::<f64>() / m as f64;
    let inv_s = 1.0f64 / (eps as f64).sqrt();
    let want_dx = Tensor::from_vec(
        go_v.iter().map(|&v| ((1.5f64 * v as f64 - mean_gw) * inv_s) as f32).collect(),
        [1, 1, 1, m],
    )
    .unwrap();
    assert_close(
        &yg,
        &Tensor::from_vec(vec![-0.25f32; m], [1, 1, 1, m]).unwrap(),
        1e-4,
        1e-4,
        "const 1e14 fwd",
    );
    assert_close(gg.get(&xg).unwrap(), &want_dx, 1e-1, 1e-4, "const 1e14 dx");
}

#[test]
fn spatial_split_forward_plans_replay_bit_identical() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((_guard, ctx, dev)) = shared_gpu_locked() else { return };
    let _ng = folo_core::no_grad();
    let dts: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dts {
        let (x, w, b, proj) = (
            to_dev(&randn(&[1, 32, 128, 64], 1201), dev, dt),
            to_dev(&randn(&[32], 1202).add_scalar(1.0).unwrap(), dev, dt),
            to_dev(&randn(&[32], 1203), dev, dt),
            to_dev(&randn(&[1, 64], 1204).mul_scalar(0.25).unwrap(), dev, dt),
        );
        let plans = ForwardPlans::with_enabled(true);
        let mut outs = Vec::new();
        for _ in 0..4 {
            let res = plans
                .run_many(
                    &[if dt == DType::F16 { 2 } else { 1 }],
                    &[&x, &proj],
                    &|v| {
                        v(&w);
                        v(&b);
                    },
                    |ins| {
                        let y1 = ins[0].group_norm_film_act(
                            8,
                            Some(&w),
                            Some(&b),
                            Some(&ins[1].narrow(1, 0, 32)?),
                            Some(&ins[1].narrow(1, 32, 32)?),
                            1e-5,
                            NormAct::Silu,
                        )?;
                        Ok::<_, folo_core::Error>(vec![y1.group_norm_act(
                            8,
                            Some(&w),
                            Some(&b),
                            1e-5,
                            NormAct::Gelu,
                        )?])
                    },
                )
                .unwrap();
            outs.push(res[0].to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap());
        }
        assert!(plans.replays() >= 2 && plans.refusal().is_none());
        assert_eq!(outs[0], outs[3]);
    }
    assert_registered(&ctx, "gn_split_plans");
}
