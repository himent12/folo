//! Fused GPU `GroupNorm + optional FiLM + GELU/SiLU` parity, F16/AMP, zero-copy strided FiLM,
//! edge-case, dispatch-trace, and `ForwardPlans::run_many` tests against CPU.

use folo_core::{DType, NormAct, Tensor};

use super::fixtures::{
    assert_close_t, check, check_plans_replay_many, check_selective_grads, dev, f16_dtypes, f16_round,
    force_no_subgroups, lift, randn, to_dev,
};
use crate::tests::{alloc_private_dev, f32_v, trace_with};

#[test]
fn group_norm_film_act_matches_cpu_all_paths() {
    let dev = dev!();
    let cases: &[([usize; 4], usize, &str)] = &[
        ([2, 8, 4, 4], 4, "hw_vec4 cached"),
        ([2, 4, 1, 2], 2, "vec4 cross-ch hw=2"),
        ([2, 8, 1, 3], 2, "vec4 cross-ch hw=3"),
        ([2, 6, 3, 5], 3, "scalar cached"),
        ([1, 16, 64, 20], 4, "hw_vec4 uncached"),
        ([1, 8, 33, 33], 2, "vec4 cross-ch uncached"),
        ([1, 4, 64, 128], 2, "split-k nc hw_u=2048"),
    ];
    for (idx, &(shape, g, label)) in cases.iter().enumerate() {
        let (n, c) = (shape[0], shape[1]);
        let s = 4000 + idx as u64 * 5;
        let (x, w, b, fs, fb) = (
            randn(&shape, s),
            randn(&[c], s + 1).add_scalar(1.0).unwrap(),
            randn(&[c], s + 2),
            randn(&[n, c], s + 3).mul_scalar(0.3).unwrap(),
            randn(&[n, c], s + 4).mul_scalar(0.3).unwrap(),
        );
        let big = shape.iter().product::<usize>() >= 8192;
        let tol = if big { 3e-3 } else { 3e-4 };
        for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
            for portable in [false, true] {
                if big && portable && act == NormAct::Silu {
                    continue;
                }
                let _fg = force_no_subgroups(portable);
                if act != NormAct::None {
                    check(
                        dev,
                        &[x.clone(), w.clone(), b.clone()],
                        tol,
                        4e-4,
                        &format!("gn_act {label} {act:?} p={portable}"),
                        |v| v[0].group_norm_act(g, Some(&v[1]), Some(&v[2]), 1e-5, act),
                    );
                }
                check(
                    dev,
                    &[x.clone(), w.clone(), b.clone(), fs.clone(), fb.clone()],
                    tol,
                    4e-4,
                    &format!("gn_film_act {label} {act:?} p={portable}"),
                    |v| {
                        v[0].group_norm_film_act(
                            g,
                            Some(&v[1]),
                            Some(&v[2]),
                            Some(&v[3]),
                            Some(&v[4]),
                            1e-5,
                            act,
                        )
                    },
                );
            }
        }
    }

    let (x, w, b) =
        (randn(&[3, 8, 4, 4], 4201), randn(&[8], 4202).add_scalar(1.0).unwrap(), randn(&[8], 4203));
    let (proj, fs_t, fb_4d) = (
        randn(&[3, 16], 4204).mul_scalar(0.25).unwrap(),
        randn(&[8, 3], 4205).mul_scalar(0.25).unwrap(),
        randn(&[3, 8, 1, 1], 4206).mul_scalar(0.25).unwrap(),
    );
    check(dev, &[x.clone(), proj.clone()], 3e-4, 4e-4, "gn_film narrow no-wb gelu", |v| {
        v[0].group_norm_film_act(
            4,
            None,
            None,
            Some(&v[1].narrow(1, 0, 8)?),
            Some(&v[1].narrow(1, 8, 8)?),
            1e-5,
            NormAct::Gelu,
        )
    });
    check(dev, &[x.clone(), w.clone(), b.clone(), proj], 3e-4, 4e-4, "gn_film narrow silu", |v| {
        v[0].group_norm_film_act(
            4,
            Some(&v[1]),
            Some(&v[2]),
            Some(&v[3].narrow(1, 0, 8)?),
            Some(&v[3].narrow(1, 8, 8)?),
            1e-5,
            NormAct::Silu,
        )
    });
    check(dev, &[x.clone(), w, fs_t], 3e-4, 4e-4, "gn_film transposed fs-only", |v| {
        v[0].group_norm_film_act(
            4,
            Some(&v[1]),
            None,
            Some(&v[2].transpose(0, 1)?),
            None,
            1e-5,
            NormAct::Gelu,
        )
    });
    check(dev, &[x, b, fb_4d], 3e-4, 4e-4, "gn_film 4d fb-only", |v| {
        v[0].group_norm_film_act(4, None, Some(&v[1]), None, Some(&v[2]), 1e-5, NormAct::Silu)
    });
}

#[test]
fn group_norm_film_act_selective_grads_f16_edge_cases_and_plans() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    // 1. Selective requires_grad subsets.
    let ins = [
        randn(&[2, 8, 4, 4], 4301),
        randn(&[8], 4302).add_scalar(1.0).unwrap(),
        randn(&[8], 4303),
        randn(&[2, 8], 4304).mul_scalar(0.3).unwrap(),
        randn(&[2, 8], 4305).mul_scalar(0.3).unwrap(),
    ];
    let go = randn(&[2, 8, 4, 4], 4306);
    for need in [
        [false, true, false, true, false],
        [false, false, true, false, true],
        [true, false, false, true, true],
        [true, true, true, false, false],
        [true, false, false, false, false],
    ] {
        check_selective_grads(dev, &ins, &need, &go, 3e-4, 4e-4, &format!("gn_film sel {need:?}"), |v| {
            v[0].group_norm_film_act(
                4,
                Some(&v[1]),
                Some(&v[2]),
                Some(&v[3]),
                Some(&v[4]),
                1e-5,
                NormAct::Gelu,
            )
        });
    }

    // 2. Empty batch N=0 forward + backward (F32 & F16).
    for dt in f16_dtypes(dev) {
        let (xe, we, be, fse, fbe) = (
            lift(&Tensor::zeros([0, 8, 4, 4]), dev, dt),
            lift(&Tensor::ones([8]), dev, DType::F32),
            lift(&Tensor::zeros([8]), dev, DType::F32),
            lift(&Tensor::zeros([0, 8]), dev, dt),
            lift(&Tensor::zeros([0, 8, 1, 1]), dev, DType::F32),
        );
        let y = xe
            .group_norm_film_act(4, Some(&we), Some(&be), Some(&fse), Some(&fbe), 1e-5, NormAct::Silu)
            .unwrap();
        assert_eq!((y.dims(), y.dtype()), (&[0, 8, 4, 4][..], dt));
        let gr = y.backward_with(&to_dev(&Tensor::zeros([0, 8, 4, 4]), dev, dt)).unwrap();
        assert_eq!(
            (
                gr.get(&xe).unwrap().dims(),
                gr.get(&we).unwrap().to_vec::<f32>().unwrap(),
                gr.get(&be).unwrap().to_vec::<f32>().unwrap()
            ),
            (&[0, 8, 4, 4][..], vec![0.0; 8], vec![0.0; 8])
        );
        assert_eq!(
            (
                gr.get(&fse).unwrap().dims(),
                gr.get(&fse).unwrap().dtype(),
                gr.get(&fbe).unwrap().dims(),
                gr.get(&fbe).unwrap().dtype()
            ),
            (&[0, 8][..], dt, &[0, 8, 1, 1][..], DType::F32)
        );
    }

    // 3. F16 pure + mixed AMP parity, F32 seed, overflow/NaN guard, and dispatch traces.
    if folo_core::backend::computes_f16(dev) {
        let (xr, wr, br, fsr, fbr, gor) = (
            f16_round(&randn(&[2, 16, 8, 8], 4401)),
            randn(&[16], 4402).add_scalar(1.0).unwrap(),
            randn(&[16], 4403),
            f16_round(&randn(&[2, 16], 4404).mul_scalar(0.25).unwrap()),
            f16_round(&randn(&[2, 16], 4405).mul_scalar(0.25).unwrap()),
            f16_round(&randn(&[2, 16, 8, 8], 4406)),
        );
        for pdt in [DType::F32, DType::F16] {
            for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                let (xc, wc, bc, fsc, fbc) = (
                    xr.detach().requires_grad_(),
                    wr.detach().requires_grad_(),
                    br.detach().requires_grad_(),
                    fsr.detach().requires_grad_(),
                    fbr.detach().requires_grad_(),
                );
                let yc = xc
                    .group_norm_film_act(4, Some(&wc), Some(&bc), Some(&fsc), Some(&fbc), 1e-5, act)
                    .unwrap();
                let gc = yc.backward_with(&gor).unwrap();

                let (xg, wg, bg, fsg, fbg) = (
                    lift(&xr, dev, DType::F16),
                    lift(&wr, dev, pdt),
                    lift(&br, dev, pdt),
                    lift(&fsr, dev, pdt),
                    lift(&fbr, dev, pdt),
                );
                let yg = xg
                    .group_norm_film_act(4, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, act)
                    .unwrap();
                assert_eq!(yg.dtype(), DType::F16);
                assert_close_t(&yg.to_dtype(DType::F32).unwrap(), &yc, 3e-2, 2e-2, "f16 gn_film fwd");
                let gg = yg.backward_with(&to_dev(&gor, dev, DType::F16)).unwrap();
                assert_eq!(
                    (
                        gg.get(&xg).unwrap().dtype(),
                        gg.get(&wg).unwrap().dtype(),
                        gg.get(&fsg).unwrap().dtype()
                    ),
                    (DType::F16, pdt, pdt)
                );
                assert_close_t(
                    &gg.get(&xg).unwrap().to_dtype(DType::F32).unwrap(),
                    gc.get(&xc).unwrap(),
                    6e-2,
                    3e-2,
                    "f16 gn_film dx",
                );
                for (g_t, c_t, tag) in [
                    (gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), "dw"),
                    (gg.get(&fsg).unwrap(), gc.get(&fsc).unwrap(), "dfs"),
                    (gg.get(&fbg).unwrap(), gc.get(&fbc).unwrap(), "dfb"),
                ] {
                    assert_close_t(&g_t.to_dtype(DType::F32).unwrap(), c_t, 8e-2, 3e-2, tag);
                }
            }
        }

        let (x_s, w_s, b_s, fs_s, fb_s) = (
            lift(&f16_round(&randn(&[2, 4, 2, 2], 4410)), dev, DType::F16),
            lift(&randn(&[4], 4411).add_scalar(1.0).unwrap(), dev, DType::F32),
            lift(&randn(&[4], 4412), dev, DType::F32),
            lift(&Tensor::zeros([2, 4]), dev, DType::F32),
            lift(&Tensor::full([2, 4], 12.0f32), dev, DType::F32),
        );
        let gr_s = x_s
            .group_norm_film_act(2, Some(&w_s), Some(&b_s), Some(&fs_s), Some(&fb_s), 1e-5, NormAct::Gelu)
            .unwrap()
            .backward_with(&Tensor::full([2, 4, 2, 2], 70_000.0f32).to_device(dev).unwrap())
            .unwrap();
        assert!(
            gr_s.get(&fb_s).unwrap().to_vec::<f32>().unwrap().iter().all(|v| (v - 280_000.0).abs() < 1e2)
        );

        let x_ov = to_dev(&Tensor::ones([1, 2, 1, 4]), dev, DType::F16);
        let y_ov = f32_v(
            &x_ov
                .group_norm_film_act(
                    1,
                    None,
                    None,
                    None,
                    Some(
                        &Tensor::from_slice(&[65_520.0f32, 65_519.0], [1, 2])
                            .unwrap()
                            .to_device(dev)
                            .unwrap(),
                    ),
                    1.0,
                    NormAct::Gelu,
                )
                .unwrap(),
        );
        assert!(
            y_ov[..4].iter().all(|v| *v == f32::INFINITY)
                && y_ov[4..].iter().all(|v| (*v - 65_504.0).abs() < 1.0)
        );
        let y_nan = f32_v(
            &x_ov
                .group_norm_film_act(
                    1,
                    None,
                    None,
                    None,
                    Some(&Tensor::from_slice(&[f32::NAN, 2.0], [1, 2]).unwrap().to_device(dev).unwrap()),
                    1.0,
                    NormAct::Silu,
                )
                .unwrap(),
        );
        assert!(
            y_nan[..4].iter().all(|v| v.is_nan()) && y_nan[4..].iter().all(|v| v.is_finite() && *v > 1.0)
        );

        // Dispatch traces: zero casts, zero copy_strided/move for strided narrow FiLM slices.
        let (x_tr, w_tr, b_tr, proj_tr, proj_f32) = (
            lift(&xr, dev, DType::F16),
            lift(&wr, dev, DType::F32),
            lift(&br, dev, DType::F32),
            lift(&randn(&[2, 32], 4420), dev, DType::F16),
            lift(&randn(&[2, 32], 4421), dev, DType::F32),
        );
        let g_tr = x_tr.detach();
        assert_eq!(
            trace_with(&ctx, || x_tr
                .detach()
                .group_norm_act(4, Some(&w_tr), Some(&b_tr), 1e-5, NormAct::Gelu)
                .unwrap())
            .1,
            vec!["gn_fwd"]
        );
        assert_eq!(
            trace_with(&ctx, || x_tr
                .detach()
                .group_norm_film_act(
                    4,
                    Some(&w_tr),
                    Some(&b_tr),
                    Some(&proj_tr.narrow(1, 0, 16).unwrap()),
                    Some(&proj_tr.narrow(1, 16, 16).unwrap()),
                    1e-5,
                    NormAct::Gelu
                )
                .unwrap())
            .1,
            vec!["gn_film_fwd"]
        );
        let (_, film_bwd_ops) = trace_with(&ctx, || {
            x_tr.group_norm_film_act(
                4,
                Some(&w_tr),
                Some(&b_tr),
                Some(&proj_f32.narrow(1, 0, 16).unwrap()),
                Some(&proj_f32.narrow(1, 16, 16).unwrap()),
                1e-5,
                NormAct::Gelu,
            )
            .unwrap()
            .backward_with(&g_tr)
            .unwrap()
        });
        assert_eq!(
            film_bwd_ops[..5],
            [
                "gn_film_fwd",
                "gn_film_bwd_dx",
                "gn_film_bwd_nc",
                "gn_film_bwd_reduce_c",
                "gn_film_bwd_reduce_nc"
            ]
        );
        assert!(film_bwd_ops.iter().all(|op| !op.starts_with("cast") && !op.starts_with("move")));
    }

    // 4. ForwardPlans::run_many replay with strided narrow FiLM slices.
    let (w_p, b_p, x_p, proj_p) = (
        randn(&[16], 4501).add_scalar(1.0).unwrap().to_device(dev).unwrap(),
        randn(&[16], 4502).to_device(dev).unwrap(),
        randn(&[2, 16, 8, 8], 4503).to_device(dev).unwrap(),
        randn(&[2, 32], 4504).to_device(dev).unwrap(),
    );
    check_plans_replay_many(
        1,
        &[&x_p, &proj_p],
        &[&w_p, &b_p],
        |ins| {
            Ok(vec![ins[0].group_norm_film_act(
                4,
                Some(&w_p),
                Some(&b_p),
                Some(&ins[1].narrow(1, 0, 16)?),
                Some(&ins[1].narrow(1, 16, 16)?),
                1e-5,
                NormAct::Gelu,
            )?])
        },
        "gn_film_act ForwardPlans",
    );
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
