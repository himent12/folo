//! Fused GPU `GroupNorm + optional FiLM + GELU/SiLU` parity, F16/AMP, zero-copy strided FiLM,
//! edge-case, dispatch-trace, and `ForwardPlans::run_many` tests against CPU.

use folo_core::{DType, NormAct, Tensor};

use super::fixtures::{assert_close_t, check, dev, f16_round, force_no_subgroups, randn};
use crate::ForwardPlans;
use crate::tests::{alloc_private_dev, trace_with};

#[test]
fn group_norm_film_act_matches_cpu_all_paths() {
    let dev = dev!();
    // Covers HW_VEC4 cached, cross-channel VEC4 cached, scalar cached, uncached (units > 1024),
    // and split-K per-(n, c) reduction (hw_u >= 2048).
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
        let x = randn(&shape, 4000 + idx as u64 * 5);
        let w = randn(&[c], 4001 + idx as u64 * 5).add_scalar(1.0).unwrap();
        let b = randn(&[c], 4002 + idx as u64 * 5);
        let fs = randn(&[n, c], 4003 + idx as u64 * 5).mul_scalar(0.3).unwrap();
        let fb = randn(&[n, c], 4004 + idx as u64 * 5).mul_scalar(0.3).unwrap();
        let big = shape.iter().product::<usize>() >= 8192;
        let tol = if big { 3e-3 } else { 3e-4 };
        for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
            for portable in [false, true] {
                if big && portable && act == NormAct::Silu {
                    continue;
                }
                let _fg = force_no_subgroups(portable);
                if act != NormAct::None {
                    let tag = format!("gn_act {label} {act:?} p={portable}");
                    check(dev, &[x.clone(), w.clone(), b.clone()], tol, 4e-4, &tag, |v| {
                        v[0].group_norm_act(g, Some(&v[1]), Some(&v[2]), 1e-5, act)
                    });
                }
                let tag = format!("gn_film_act {label} {act:?} p={portable}");
                check(
                    dev,
                    &[x.clone(), w.clone(), b.clone(), fs.clone(), fb.clone()],
                    tol,
                    4e-4,
                    &tag,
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

    // Optional parameter subsets, [N, C, 1, 1] FiLM shapes, strided narrow([B, 2*C]) FiLM slices,
    // and transposed [C, N].t() FiLM fallback.
    let (x, w, b) =
        (randn(&[3, 8, 4, 4], 4201), randn(&[8], 4202).add_scalar(1.0).unwrap(), randn(&[8], 4203));
    let proj = randn(&[3, 16], 4204).mul_scalar(0.25).unwrap();
    let fs_t = randn(&[8, 3], 4205).mul_scalar(0.25).unwrap();
    let fb_4d = randn(&[3, 8, 1, 1], 4206).mul_scalar(0.25).unwrap();

    check(dev, &[x.clone(), proj.clone()], 3e-4, 4e-4, "gn_film narrow no-wb gelu", |v| {
        let fs = v[1].narrow(1, 0, 8)?;
        let fb = v[1].narrow(1, 8, 8)?;
        v[0].group_norm_film_act(4, None, None, Some(&fs), Some(&fb), 1e-5, NormAct::Gelu)
    });
    check(dev, &[x.clone(), w.clone(), b.clone(), proj.clone()], 3e-4, 4e-4, "gn_film narrow silu", |v| {
        let fs = v[3].narrow(1, 0, 8)?;
        let fb = v[3].narrow(1, 8, 8)?;
        v[0].group_norm_film_act(4, Some(&v[1]), Some(&v[2]), Some(&fs), Some(&fb), 1e-5, NormAct::Silu)
    });
    check(dev, &[x.clone(), w.clone(), fs_t.clone()], 3e-4, 4e-4, "gn_film transposed fs-only", |v| {
        let fs = v[2].transpose(0, 1)?;
        v[0].group_norm_film_act(4, Some(&v[1]), None, Some(&fs), None, 1e-5, NormAct::Gelu)
    });
    check(dev, &[x.clone(), b.clone(), fb_4d.clone()], 3e-4, 4e-4, "gn_film 4d fb-only", |v| {
        v[0].group_norm_film_act(4, None, Some(&v[1]), None, Some(&v[2]), 1e-5, NormAct::Silu)
    });
}

#[test]
fn group_norm_film_act_selective_grads_f16_edge_cases_and_plans() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    // 1. Selective requires_grad subsets (exercises MODE=1/2/3 on reduce_c & reduce_nc, frozen x, and gn_act_bwd_param).
    let (x, w, b, fs, fb, go) = (
        randn(&[2, 8, 4, 4], 4301),
        randn(&[8], 4302).add_scalar(1.0).unwrap(),
        randn(&[8], 4303),
        randn(&[2, 8], 4304).mul_scalar(0.3).unwrap(),
        randn(&[2, 8], 4305).mul_scalar(0.3).unwrap(),
        randn(&[2, 8, 4, 4], 4306),
    );
    for need in [
        [false, true, false, true, false],
        [false, false, true, false, true],
        [true, false, false, true, true],
        [true, true, true, false, false],
        [true, false, false, false, false],
    ] {
        let run = |d: folo_core::Device| {
            let mut ts = [
                x.to_device(d).unwrap().detach(),
                w.to_device(d).unwrap().detach(),
                b.to_device(d).unwrap().detach(),
                fs.to_device(d).unwrap().detach(),
                fb.to_device(d).unwrap().detach(),
            ];
            for (t, &req) in ts.iter_mut().zip(&need) {
                if req {
                    *t = t.clone().requires_grad_();
                }
            }
            let y = ts[0]
                .group_norm_film_act(
                    4,
                    Some(&ts[1]),
                    Some(&ts[2]),
                    Some(&ts[3]),
                    Some(&ts[4]),
                    1e-5,
                    NormAct::Gelu,
                )
                .unwrap();
            let gr = y.backward_with(&go.to_device(d).unwrap()).unwrap();
            ts.iter()
                .zip(&need)
                .map(|(t, &req)| {
                    if req {
                        Some(gr.get(t).unwrap().clone())
                    } else {
                        assert!(gr.get(t).is_none());
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        let (gc, gg) = (run(folo_core::Device::Cpu), run(dev));
        for (i, (g, c)) in gg.iter().zip(&gc).enumerate() {
            if let (Some(g), Some(c)) = (g, c) {
                assert_close_t(g, c, 3e-4, 4e-4, &format!("gn_film sel {need:?} idx={i}"));
            }
        }
    }

    // 2. Empty batch N=0 forward + backward (F32 & F16).
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        let lift =
            |t: &Tensor, d: DType| t.to_device(dev).unwrap().to_dtype(d).unwrap().detach().requires_grad_();
        let (xe, we, be, fse, fbe) = (
            lift(&Tensor::zeros([0, 8, 4, 4]), dt),
            lift(&Tensor::ones([8]), DType::F32),
            lift(&Tensor::zeros([8]), DType::F32),
            lift(&Tensor::zeros([0, 8]), dt),
            lift(&Tensor::zeros([0, 8, 1, 1]), DType::F32),
        );
        let y = xe
            .group_norm_film_act(4, Some(&we), Some(&be), Some(&fse), Some(&fbe), 1e-5, NormAct::Silu)
            .unwrap();
        assert_eq!((y.dims(), y.dtype()), (&[0, 8, 4, 4][..], dt));
        let gr = y
            .backward_with(&Tensor::zeros([0, 8, 4, 4]).to_device(dev).unwrap().to_dtype(dt).unwrap())
            .unwrap();
        assert_eq!(gr.get(&xe).unwrap().dims(), &[0, 8, 4, 4]);
        assert_eq!(gr.get(&we).unwrap().to_vec::<f32>().unwrap(), vec![0.0; 8]);
        assert_eq!(gr.get(&be).unwrap().to_vec::<f32>().unwrap(), vec![0.0; 8]);
        assert_eq!((gr.get(&fse).unwrap().dims(), gr.get(&fse).unwrap().dtype()), (&[0, 8][..], dt));
        assert_eq!(
            (gr.get(&fbe).unwrap().dims(), gr.get(&fbe).unwrap().dtype()),
            (&[0, 8, 1, 1][..], DType::F32)
        );
    }

    // 3. F16 pure + mixed AMP parity, F32 seed on F16 output, F16 overflow/NaN guard, and dispatch traces.
    if folo_core::backend::computes_f16(dev) {
        let lift =
            |t: &Tensor, dt: DType| t.to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let xr = f16_round(&randn(&[2, 16, 8, 8], 4401));
        let wr = randn(&[16], 4402).add_scalar(1.0).unwrap();
        let br = randn(&[16], 4403);
        let fsr = f16_round(&randn(&[2, 16], 4404).mul_scalar(0.25).unwrap());
        let fbr = f16_round(&randn(&[2, 16], 4405).mul_scalar(0.25).unwrap());
        let gor = f16_round(&randn(&[2, 16, 8, 8], 4406));

        for param_dt in [DType::F32, DType::F16] {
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
                    lift(&xr, DType::F16),
                    lift(&wr, param_dt),
                    lift(&br, param_dt),
                    lift(&fsr, param_dt),
                    lift(&fbr, param_dt),
                );
                let yg = xg
                    .group_norm_film_act(4, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, act)
                    .unwrap();
                assert_eq!(yg.dtype(), DType::F16);
                assert_close_t(&yg.to_dtype(DType::F32).unwrap(), &yc, 3e-2, 2e-2, "f16 gn_film fwd");

                let gg =
                    yg.backward_with(&gor.to_device(dev).unwrap().to_dtype(DType::F16).unwrap()).unwrap();
                assert_eq!(gg.get(&xg).unwrap().dtype(), DType::F16);
                assert_eq!(gg.get(&wg).unwrap().dtype(), param_dt);
                assert_eq!(gg.get(&fsg).unwrap().dtype(), param_dt);
                assert_close_t(
                    &gg.get(&xg).unwrap().to_dtype(DType::F32).unwrap(),
                    gc.get(&xc).unwrap(),
                    6e-2,
                    3e-2,
                    "f16 gn_film dx",
                );
                assert_close_t(
                    &gg.get(&wg).unwrap().to_dtype(DType::F32).unwrap(),
                    gc.get(&wc).unwrap(),
                    8e-2,
                    3e-2,
                    "f16 gn_film dw",
                );
                assert_close_t(
                    &gg.get(&fsg).unwrap().to_dtype(DType::F32).unwrap(),
                    gc.get(&fsc).unwrap(),
                    8e-2,
                    3e-2,
                    "f16 gn_film dfs",
                );
                assert_close_t(
                    &gg.get(&fbg).unwrap().to_dtype(DType::F32).unwrap(),
                    gc.get(&fbc).unwrap(),
                    8e-2,
                    3e-2,
                    "f16 gn_film dfb",
                );
            }
        }

        // F32 upstream grad seed (> F16 max) on F16 output falls back cleanly without overflow.
        let (x_s, w_s, b_s, fs_s, fb_s) = (
            lift(&f16_round(&randn(&[2, 4, 2, 2], 4410)), DType::F16),
            lift(&randn(&[4], 4411).add_scalar(1.0).unwrap(), DType::F32),
            lift(&randn(&[4], 4412), DType::F32),
            lift(&Tensor::zeros([2, 4]), DType::F32),
            lift(&Tensor::full([2, 4], 12.0f32), DType::F32),
        );
        let seed = Tensor::full([2, 4, 2, 2], 70_000.0f32).to_device(dev).unwrap();
        let gr_s = x_s
            .group_norm_film_act(2, Some(&w_s), Some(&b_s), Some(&fs_s), Some(&fb_s), 1e-5, NormAct::Gelu)
            .unwrap()
            .backward_with(&seed)
            .unwrap();
        // Since z ~ 12 >= 10, GELU'(z) == 1 -> dfb[n, c] = 4 * 70_000 = 280_000 (finite, > F16 max).
        assert!(
            gr_s.get(&fb_s).unwrap().to_vec::<f32>().unwrap().iter().all(|v| (v - 280_000.0).abs() < 1e2)
        );

        // F16 overflow (65520 -> +Inf, 65519 -> 65504) and NaN preservation through FiLM + GELU.
        let x_ov = Tensor::ones([1, 2, 1, 4]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
        let fb_ov = Tensor::from_slice(&[65_520.0f32, 65_519.0], [1, 2]).unwrap().to_device(dev).unwrap();
        let y_ov = x_ov
            .group_norm_film_act(1, None, None, None, Some(&fb_ov), 1.0, NormAct::Gelu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(y_ov[..4].iter().all(|v| *v == f32::INFINITY), "{y_ov:?}");
        assert!(y_ov[4..].iter().all(|v| (*v - 65_504.0).abs() < 1.0), "{y_ov:?}");

        let fb_nan = Tensor::from_slice(&[f32::NAN, 2.0], [1, 2]).unwrap().to_device(dev).unwrap();
        let y_nan = x_ov
            .group_norm_film_act(1, None, None, None, Some(&fb_nan), 1.0, NormAct::Silu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(y_nan[..4].iter().all(|v| v.is_nan()), "{y_nan:?}");
        assert!(y_nan[4..].iter().all(|v| v.is_finite() && *v > 1.0), "{y_nan:?}");

        // Dispatch trace: zero casts, zero copy_strided/move for strided narrow FiLM slices!
        let x_tr = lift(&xr, DType::F16);
        let w_tr = lift(&wr, DType::F32);
        let b_tr = lift(&br, DType::F32);
        let proj_tr = lift(&randn(&[2, 32], 4420), DType::F16);
        let proj_f32 = lift(&randn(&[2, 32], 4421), DType::F32);
        let g_tr = x_tr.detach();

        let (_, act_fwd_ops) = trace_with(&ctx, || {
            x_tr.detach().group_norm_act(4, Some(&w_tr), Some(&b_tr), 1e-5, NormAct::Gelu).unwrap()
        });
        assert_eq!(act_fwd_ops, vec!["gn_fwd"]);

        let (_, film_fwd_ops) = trace_with(&ctx, || {
            let fs = proj_tr.narrow(1, 0, 16).unwrap();
            let fb = proj_tr.narrow(1, 16, 16).unwrap();
            x_tr.detach()
                .group_norm_film_act(4, Some(&w_tr), Some(&b_tr), Some(&fs), Some(&fb), 1e-5, NormAct::Gelu)
                .unwrap()
        });
        assert_eq!(film_fwd_ops, vec!["gn_film_fwd"]);

        // Mixed-AMP backward with F32 FiLM params and F16 activations emits zero casts and zero `move` copies!
        let (_, film_bwd_ops) = trace_with(&ctx, || {
            let fs = proj_f32.narrow(1, 0, 16).unwrap();
            let fb = proj_f32.narrow(1, 16, 16).unwrap();
            x_tr.group_norm_film_act(4, Some(&w_tr), Some(&b_tr), Some(&fs), Some(&fb), 1e-5, NormAct::Gelu)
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
        assert!(
            !film_bwd_ops.iter().any(|op| op.starts_with("cast") || op.starts_with("move")),
            "unexpected cast/move in mixed-AMP FiLM backward trace: {film_bwd_ops:?}"
        );
    }

    // 4. ForwardPlans::run_many replay with strided narrow FiLM slices (zero refusals, bit-identical replay).
    let _ng = folo_core::no_grad();
    let w_p = randn(&[16], 4501).add_scalar(1.0).unwrap().to_device(dev).unwrap();
    let b_p = randn(&[16], 4502).to_device(dev).unwrap();
    let x_p = randn(&[2, 16, 8, 8], 4503).to_device(dev).unwrap();
    let proj_p = randn(&[2, 32], 4504).to_device(dev).unwrap();
    let plans = ForwardPlans::new();
    plans.set_enabled(true);
    let mut outputs = Vec::new();
    for _ in 0..4 {
        let out: Vec<Tensor> = plans
            .run_many(
                &[1],
                &[&x_p, &proj_p],
                &|visit: &mut dyn FnMut(&Tensor)| {
                    visit(&w_p);
                    visit(&b_p);
                },
                |ins| -> folo_core::Result<Vec<Tensor>> {
                    let fs = ins[1].narrow(1, 0, 16)?;
                    let fb = ins[1].narrow(1, 16, 16)?;
                    let y = ins[0].group_norm_film_act(
                        4,
                        Some(&w_p),
                        Some(&b_p),
                        Some(&fs),
                        Some(&fb),
                        1e-5,
                        NormAct::Gelu,
                    )?;
                    Ok(vec![y])
                },
            )
            .unwrap();
        outputs.push(out[0].to_vec::<f32>().unwrap());
    }
    assert!(plans.replays() >= 2, "expected ForwardPlans replays, refusal={:?}", plans.refusal());
    assert_eq!(outputs[0], outputs[3], "ForwardPlans replay must be bit-identical");

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
