//! Fused GPU `GroupNorm + optional FiLM + GELU/SiLU` parity, F16/AMP, zero-copy strided FiLM,
//! edge-case, dispatch-trace, and `ForwardPlans::run_many` tests against CPU.

use folo_core::{DType, NormAct, Tensor, with_no_grad};

use super::fixtures::{
    assert_registered, assert_traced_ops, check, check_modulated_norm, check_plans_replay_many,
    check_selective_grads, close_t, dev, f16_dtypes, f16_round, f32_t, f32_v, force_no_subgroups, g_full,
    g_slice, g_vec, gn_film, lift, randn, to_dev,
};
use crate::tests::{alloc_private_dev, trace_with};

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
        let ([n, c, ..], s) = (shape, 4000 + idx as u64 * 5);
        let (x, w, b) = (randn(&shape, s), randn(&[c], s + 1).add_scalar(1.0).unwrap(), randn(&[c], s + 2));
        let fs = randn(&[n, c], s + 3).mul_scalar(0.3).unwrap();
        let fb = randn(&[n, c], s + 4).mul_scalar(0.3).unwrap();
        let big = shape.iter().product::<usize>() >= 8192;
        let tol = if big { 3e-3 } else { 3e-4 };
        for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
            for portable in [false, true] {
                if big && portable && act == NormAct::Silu {
                    continue;
                }
                let _fg = force_no_subgroups(portable);
                if act != NormAct::None {
                    let ins = [x.clone(), w.clone(), b.clone()];
                    check(dev, &ins, tol, 4e-4, &format!("gn_act {label} {act:?} p={portable}"), |v| {
                        v[0].group_norm_act(g, Some(&v[1]), Some(&v[2]), 1e-5, act)
                    });
                }
                let ins = [x.clone(), w.clone(), b.clone(), fs.clone(), fb.clone()];
                check(dev, &ins, tol, 4e-4, &format!("gn_film_act {label} {act:?} p={portable}"), |v| {
                    gn_film(&v[0], g, [Some(&v[1]), Some(&v[2])], [Some(&v[3]), Some(&v[4])], 1e-5, act)
                });
            }
        }
    }

    let (x, w, b) =
        (randn(&[3, 8, 4, 4], 4201), randn(&[8], 4202).add_scalar(1.0).unwrap(), randn(&[8], 4203));
    let proj = randn(&[3, 16], 4204).mul_scalar(0.25).unwrap();
    let fs_t = randn(&[8, 3], 4205).mul_scalar(0.25).unwrap();
    let fb_4d = randn(&[3, 8, 1, 1], 4206).mul_scalar(0.25).unwrap();
    check(dev, &[x.clone(), proj.clone()], 3e-4, 4e-4, "gn_film narrow no-wb gelu", |v| {
        let (a, b) = (v[1].narrow(1, 0, 8)?, v[1].narrow(1, 8, 8)?);
        gn_film(&v[0], 4, [None, None], [Some(&a), Some(&b)], 1e-5, NormAct::Gelu)
    });
    check(dev, &[x.clone(), w.clone(), b.clone(), proj], 3e-4, 4e-4, "gn_film narrow silu", |v| {
        let (a, b) = (v[3].narrow(1, 0, 8)?, v[3].narrow(1, 8, 8)?);
        gn_film(&v[0], 4, [Some(&v[1]), Some(&v[2])], [Some(&a), Some(&b)], 1e-5, NormAct::Silu)
    });
    check(dev, &[x.clone(), w, fs_t], 3e-4, 4e-4, "gn_film transposed fs-only", |v| {
        gn_film(&v[0], 4, [Some(&v[1]), None], [Some(&v[2].transpose(0, 1)?), None], 1e-5, NormAct::Gelu)
    });
    check(dev, &[x, b, fb_4d], 3e-4, 4e-4, "gn_film 4d fb-only", |v| {
        gn_film(&v[0], 4, [None, Some(&v[1])], [None, Some(&v[2])], 1e-5, NormAct::Silu)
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
    let masks = [
        [false, true, false, true, false],
        [false, false, true, false, true],
        [true, false, false, true, true],
        [true, true, true, false, false],
        [true, false, false, false, false],
    ];
    for need in masks {
        check_selective_grads(dev, &ins, &need, &go, 3e-4, 4e-4, &format!("gn_film sel {need:?}"), |v| {
            gn_film(&v[0], 4, [Some(&v[1]), Some(&v[2])], [Some(&v[3]), Some(&v[4])], 1e-5, NormAct::Gelu)
        });
    }

    // 2. Empty batch N=0 forward + backward (F32 & F16).
    for &dt in f16_dtypes(dev) {
        let xe = Tensor::zeros_with([0, 8, 4, 4], dt, dev).unwrap().requires_grad_();
        let (we, be) = (g_full([8], 1.0, dev).requires_grad_(), g_full([8], 0.0, dev).requires_grad_());
        let fse = Tensor::zeros_with([0, 8], dt, dev).unwrap().requires_grad_();
        let fbe = g_full([0, 8, 1, 1], 0.0, dev).requires_grad_();
        let y =
            gn_film(&xe, 4, [Some(&we), Some(&be)], [Some(&fse), Some(&fbe)], 1e-5, NormAct::Silu).unwrap();
        assert_eq!((y.dims(), y.dtype()), (&[0, 8, 4, 4][..], dt));
        let gr = y.backward_with(&Tensor::zeros_with([0, 8, 4, 4], dt, dev).unwrap()).unwrap();
        assert_eq!(
            (gr.get(&xe).unwrap().dims(), f32_v(gr.get(&we).unwrap()), f32_v(gr.get(&be).unwrap())),
            (&[0, 8, 4, 4][..], vec![0.0; 8], vec![0.0; 8])
        );
        let (dfs, dfb) = (gr.get(&fse).unwrap(), gr.get(&fbe).unwrap());
        assert_eq!(
            (dfs.dims(), dfs.dtype(), dfb.dims(), dfb.dtype()),
            (&[0, 8][..], dt, &[0, 8, 1, 1][..], DType::F32)
        );
    }

    // 3. F16 pure + mixed AMP parity, F32 seed, overflow/NaN guard, and dispatch traces.
    if folo_core::backend::computes_f16(dev) {
        let xr = f16_round(&randn(&[2, 16, 8, 8], 4401));
        let (wr, br) = (randn(&[16], 4402).add_scalar(1.0).unwrap(), randn(&[16], 4403));
        let fsr = f16_round(&randn(&[2, 16], 4404).mul_scalar(0.25).unwrap());
        let fbr = f16_round(&randn(&[2, 16], 4405).mul_scalar(0.25).unwrap());
        let gor = f16_round(&randn(&[2, 16, 8, 8], 4406));
        for pdt in [DType::F32, DType::F16] {
            for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                let lbl = format!("f16 gn_film {act:?}");
                check_modulated_norm(
                    dev,
                    [&xr, &wr, &br, &fsr, &fbr],
                    &gor,
                    pdt,
                    &lbl,
                    ["dfs", "dfb"],
                    |[x, w, b, sc, sh]| gn_film(x, 4, [Some(w), Some(b)], [Some(sc), Some(sh)], 1e-5, act),
                );
            }
        }

        let x_s = lift(&f16_round(&randn(&[2, 4, 2, 2], 4410)), dev, DType::F16);
        let (w_s, b_s) = (
            lift(&randn(&[4], 4411).add_scalar(1.0).unwrap(), dev, DType::F32),
            lift(&randn(&[4], 4412), dev, DType::F32),
        );
        let (fs_s, fb_s) =
            (g_full([2, 4], 0.0, dev).requires_grad_(), g_full([2, 4], 12.0, dev).requires_grad_());
        let y_s = gn_film(&x_s, 2, [Some(&w_s), Some(&b_s)], [Some(&fs_s), Some(&fb_s)], 1e-5, NormAct::Gelu)
            .unwrap();
        let gr_s = y_s.backward_with(&g_full([2, 4, 2, 2], 70_000.0, dev)).unwrap();
        assert!(f32_v(gr_s.get(&fb_s).unwrap()).iter().all(|v| (v - 280_000.0).abs() < 1e2));

        let x_ov = Tensor::full_with([1, 2, 1, 4], 1.0, DType::F16, dev).unwrap();
        let with_shift = |vals: [f32; 2], act| {
            let sh = g_slice(&vals, [1, 2], dev);
            f32_v(&gn_film(&x_ov, 1, [None, None], [None, Some(&sh)], 1.0, act).unwrap())
        };
        let y_ov = with_shift([65_520.0, 65_519.0], NormAct::Gelu);
        assert!(
            y_ov[..4].iter().all(|v| *v == f32::INFINITY)
                && y_ov[4..].iter().all(|v| (*v - 65_504.0).abs() < 1.0)
        );
        let y_nan = with_shift([f32::NAN, 2.0], NormAct::Silu);
        assert!(
            y_nan[..4].iter().all(|v| v.is_nan()) && y_nan[4..].iter().all(|v| v.is_finite() && *v > 1.0)
        );

        // Dispatch traces: zero casts, zero copy_strided/move for strided narrow FiLM slices.
        let x_tr = lift(&xr, dev, DType::F16);
        let (w_tr, b_tr) = (lift(&wr, dev, DType::F32), lift(&br, dev, DType::F32));
        let (proj_tr, proj_f32) =
            (lift(&randn(&[2, 32], 4420), dev, DType::F16), lift(&randn(&[2, 32], 4421), dev, DType::F32));
        let g_tr = x_tr.detach();
        assert_traced_ops(&ctx, &["gn_fwd"], || {
            x_tr.detach().group_norm_act(4, Some(&w_tr), Some(&b_tr), 1e-5, NormAct::Gelu).unwrap()
        });
        assert_traced_ops(&ctx, &["gn_film_fwd"], || {
            let (a, b) = (proj_tr.narrow(1, 0, 16).unwrap(), proj_tr.narrow(1, 16, 16).unwrap());
            gn_film(&x_tr.detach(), 4, [Some(&w_tr), Some(&b_tr)], [Some(&a), Some(&b)], 1e-5, NormAct::Gelu)
                .unwrap()
        });
        let (_, ops) = trace_with(&ctx, || {
            let (a, b) = (proj_f32.narrow(1, 0, 16).unwrap(), proj_f32.narrow(1, 16, 16).unwrap());
            gn_film(&x_tr, 4, [Some(&w_tr), Some(&b_tr)], [Some(&a), Some(&b)], 1e-5, NormAct::Gelu)
                .unwrap()
                .backward_with(&g_tr)
                .unwrap()
        });
        let want_ops = [
            "gn_film_fwd",
            "gn_film_bwd_dx",
            "gn_film_bwd_nc",
            "gn_film_bwd_reduce_c",
            "gn_film_bwd_reduce_nc",
        ];
        assert_eq!(ops[..5], want_ops);
        assert!(ops.iter().all(|op| !op.starts_with("cast") && !op.starts_with("move")));
    }

    // 4. ForwardPlans::run_many replay with strided narrow FiLM slices.
    let w_p = to_dev(&randn(&[16], 4501).add_scalar(1.0).unwrap(), dev, DType::F32);
    let b_p = to_dev(&randn(&[16], 4502), dev, DType::F32);
    let x_p = to_dev(&randn(&[2, 16, 8, 8], 4503), dev, DType::F32);
    let proj_p = to_dev(&randn(&[2, 32], 4504), dev, DType::F32);
    check_plans_replay_many(
        1,
        &[&x_p, &proj_p],
        &[&w_p, &b_p],
        |ins| {
            let (a, b) = (ins[1].narrow(1, 0, 16)?, ins[1].narrow(1, 16, 16)?);
            Ok(vec![gn_film(ins[0], 4, [Some(&w_p), Some(&b_p)], [Some(&a), Some(&b)], 1e-5, NormAct::Gelu)?])
        },
        "gn_film_act ForwardPlans",
    );
    assert_registered(&ctx);
}

#[test]
fn adagn_act_portable_subgroup_parity_and_streaming_cancellation() {
    let dev = dev!();
    let dtypes = f16_dtypes(dev);

    // 1. Register-cached (`CACHE = true`) shapes match `gn_fwd` / `gn_film_fwd` bit-for-bit on portable & subgroup.
    for &portable in &[true, false] {
        let _fg = force_no_subgroups(portable);
        for (si, &([b, c, h, w], groups)) in
            [([2, 32, 8, 8], 8), ([1, 16, 1, 3], 4), ([2, 12, 5, 7], 4)].iter().enumerate()
        {
            let s = 5100 + si as u64 * 10;
            let srcs = [
                randn(&[b, c, h, w], s).clamp(-2.0, 2.0).unwrap(),
                randn(&[c], s + 1).mul_scalar(0.15).unwrap().add_scalar(1.0).unwrap(),
                randn(&[c], s + 2).mul_scalar(0.15).unwrap(),
                randn(&[b, c], s + 3).mul_scalar(0.15).unwrap(),
                randn(&[b, c], s + 4).mul_scalar(0.15).unwrap(),
            ];
            for &dt in dtypes {
                let [x, wt, bt, fs, fb] = srcs.each_ref().map(|t| to_dev(t, dev, dt));
                for has_film in [false, true] {
                    for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                        let (fo, bo) = (has_film.then_some(&fs), has_film.then_some(&fb));
                        let (ya, yg) = with_no_grad(|| {
                            (
                                crate::group_norm_film_act(
                                    &x,
                                    groups,
                                    Some(&wt),
                                    Some(&bt),
                                    fo,
                                    bo,
                                    1e-5,
                                    act,
                                )
                                .unwrap(),
                                gn_film(&x, groups, [Some(&wt), Some(&bt)], [fo, bo], 1e-5, act).unwrap(),
                            )
                        });
                        let bits = |t: &Tensor| f32_v(t).into_iter().map(f32::to_bits).collect::<Vec<_>>();
                        assert_eq!(
                            bits(&ya),
                            bits(&yg),
                            "adagn_act p={portable} [{b},{c},{h},{w}] {act:?} {dt:?}"
                        );
                    }
                }
            }
        }
    }

    // 2. Streaming (`CACHE = false`) balanced 256-thread binary Chan tree preserves opposing half-workgroup cancellation.
    let mut opposing = Vec::with_capacity(5120);
    for _ in 0..5 {
        opposing.extend(std::iter::repeat_n(1_000_000.0f32 + 0.0625, 512));
        opposing.extend(std::iter::repeat_n(1_000_000.0f32 - 0.0625, 512));
    }
    let want_mag = (0.0625f64 / (0.0625f64 * 0.0625f64 + 1e-5f64).sqrt()) as f32;
    let x_opp = g_vec(opposing, [1, 1, 1, 5120], dev);
    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        let got = f32_v(&with_no_grad(|| {
            crate::group_norm_film_act(&x_opp, 1, None, None, None, None, 1e-5, NormAct::None).unwrap()
        }));
        for (i, &v) in got.iter().enumerate() {
            let want = if (i % 1024) < 512 { want_mag } else { -want_mag };
            assert!((v - want).abs() < 1e-4, "streaming opposing p={portable} [{i}]: {v} vs {want}");
        }
    }

    // 3. Streaming (`CACHE = false`) shape with FiLM + SiLU under `force_no_subgroups(true)` matches CPU.
    let _fg = force_no_subgroups(true);
    let xs = randn(&[1, 16, 40, 40], 5201);
    let ws = randn(&[16], 5202).mul_scalar(0.2).unwrap().add_scalar(1.0).unwrap();
    let bs = randn(&[16], 5203).mul_scalar(0.2).unwrap();
    let fss = randn(&[1, 16], 5204).mul_scalar(0.2).unwrap();
    let fbs = randn(&[1, 16], 5205).mul_scalar(0.2).unwrap();
    let want = with_no_grad(|| {
        gn_film(&xs, 4, [Some(&ws), Some(&bs)], [Some(&fss), Some(&fbs)], 1e-5, NormAct::Silu).unwrap()
    });
    let [xg, wg, bg, fsg, fbg] = [&xs, &ws, &bs, &fss, &fbs].map(|t| to_dev(t, dev, DType::F32));
    let got = with_no_grad(|| {
        crate::group_norm_film_act(&xg, 4, Some(&wg), Some(&bg), Some(&fsg), Some(&fbg), 1e-5, NormAct::Silu)
            .unwrap()
    });
    close_t(&got, &want, 1e-4, "adagn_act streaming portable FiLM+SiLU");
}

#[test]
fn group_norm_fwd_extreme_rescaling_cached_and_uncached_all_variants() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    let ref_f64 = |vals: &[f32], w: f64, b: f64, fs: Option<f64>, fb: Option<f64>, eps: f64, act: NormAct| {
        let m = vals.len() as f64;
        let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / m;
        let rstd = 1.0 / (vals.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / m + eps).sqrt();
        vals.iter()
            .map(|&v| {
                let mut y = ((v as f64 - mean) * rstd) * w + b;
                if let Some(s) = fs {
                    y *= 1.0 + s;
                }
                if let Some(t) = fb {
                    y += t;
                }
                match act {
                    NormAct::None => y as f32,
                    NormAct::Silu => (y / (1.0 + (-y).exp())) as f32,
                    NormAct::Gelu => {
                        (0.5 * y * (1.0 + (0.7978845608028654 * (y + 0.044715 * y * y * y)).tanh())) as f32
                    }
                }
            })
            .collect::<Vec<_>>()
    };

    let uncached_hi: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
    let uncached_lo: Vec<f32> = (0..4100).map(|i| if i % 2 == 0 { 1e-23 } else { -1e-23 }).collect();
    let mut min_pos = vec![0.0f32; 64];
    (min_pos[0], min_pos[1]) = (f32::MIN_POSITIVE, -f32::MIN_POSITIVE);

    type GnCase<'a> = (&'a [f32], [usize; 4], usize, f32, &'static str);
    let f32_cases: &[GnCase<'_>] = &[
        (&[3e38, 3e38, -3e38, 3e38], [1, 1, 1, 4], 1, 0.0, "cached hw_vec4 huge asym"),
        (&[1e35, -1e35, 1e35], [1, 1, 1, 3], 1, 0.0, "cached scalar huge"),
        (&[1e-23, -1e-23, 1e-23, -1e-23], [1, 1, 2, 2], 1, 0.0, "cached hw_vec4 subnormal"),
        (&min_pos, [1, 1, 1, 64], 1, 0.0, "cached min_positive"),
        (&uncached_hi, [1, 1, 1, 4100], 1, 0.0, "uncached huge 4100"),
        (&uncached_lo, [1, 1, 1, 4100], 1, 0.0, "uncached subnormal 4100"),
    ];

    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        for &(vals, shape, groups, eps, label) in f32_cases {
            let [n, c, ..] = shape;
            let (x_g, w_g, b_g) =
                (g_slice(vals, shape, dev), g_full([c], 1.25, dev), g_full([c], -0.25, dev));
            let (fs_g, fb_g) = (g_full([n, c], 0.2, dev), g_full([n, c], 0.1, dev));
            for act in [NormAct::None, NormAct::Silu] {
                for film in [false, true] {
                    let want = Tensor::from_vec(
                        ref_f64(vals, 1.25, -0.25, film.then_some(0.2), film.then_some(0.1), eps as f64, act),
                        shape,
                    )
                    .unwrap();
                    let kernel = if film { "gn_film_fwd" } else { "gn_fwd" };
                    let got = assert_traced_ops(&ctx, &[kernel], || {
                        with_no_grad(|| {
                            if film {
                                gn_film(
                                    &x_g,
                                    groups,
                                    [Some(&w_g), Some(&b_g)],
                                    [Some(&fs_g), Some(&fb_g)],
                                    eps,
                                    act,
                                )
                            } else {
                                x_g.group_norm_act(groups, Some(&w_g), Some(&b_g), eps, act)
                            }
                            .unwrap()
                        })
                    });
                    close_t(&got, &want, 1e-4, &format!("{kernel} {label} {act:?} p={portable}"));
                }
            }
        }
    }

    // NaN / +Inf propagation on both `gn_fwd` and `gn_film_fwd` (cached + uncached, native + portable).
    let mut uncached_sp = vec![1.0f32; 2 * 4100];
    (uncached_sp[1], uncached_sp[4100]) = (f32::NAN, f32::INFINITY);
    let special_cases: &[(&[f32], [usize; 4], &'static str)] = &[
        (&[1.0f32, f32::NAN, 2.0, 3.0, f32::INFINITY, 1.0, 2.0, 3.0], [1, 2, 2, 2], "cached"),
        (&uncached_sp, [1, 2, 1, 4100], "uncached 4100"),
    ];
    let (fs_sp, fb_sp) = (Tensor::zeros([1, 2]), Tensor::zeros([1, 2]));
    let (fs_sp_g, fb_sp_g) = (g_full([1, 2], 0.0, dev), g_full([1, 2], 0.0, dev));
    for portable in [false, true] {
        let _fg = force_no_subgroups(portable);
        for &(vals, shape, label) in special_cases {
            let sp = Tensor::from_slice(vals, shape).unwrap();
            let sp_g = to_dev(&sp, dev, DType::F32);
            let got_gn = assert_traced_ops(&ctx, &["gn_fwd"], || {
                with_no_grad(|| sp_g.group_norm_act(2, None, None, 1e-5, NormAct::Gelu)).unwrap()
            });
            close_t(&got_gn, &sp.group_norm_act(2, None, None, 1e-5, NormAct::Gelu).unwrap(), 0.0, label);
            let got_film = assert_traced_ops(&ctx, &["gn_film_fwd"], || {
                with_no_grad(|| {
                    gn_film(&sp_g, 2, [None, None], [Some(&fs_sp_g), Some(&fb_sp_g)], 1e-5, NormAct::Silu)
                })
                .unwrap()
            });
            let want_film =
                gn_film(&sp, 2, [None, None], [Some(&fs_sp), Some(&fb_sp)], 1e-5, NormAct::Silu).unwrap();
            close_t(&got_film, &want_film, 0.0, label);
        }
    }

    // F16 cached + uncached non-split parity when supported by the adapter.
    if folo_core::backend::computes_f16(dev) {
        for &(shape, groups, label) in
            &[([1usize, 4, 2, 2], 2usize, "f16 cached"), ([1, 1, 1, 4100], 1, "f16 uncached")]
        {
            let x_q = f16_round(&randn(&shape, 6100 + shape[3] as u64));
            let w_q = f16_round(&randn(&[shape[1]], 6101).add_scalar(1.0).unwrap());
            let b_q = f16_round(&randn(&[shape[1]], 6102));
            let want =
                with_no_grad(|| x_q.group_norm_act(groups, Some(&w_q), Some(&b_q), 1e-5, NormAct::Silu))
                    .unwrap();
            let [x_g, w_g, b_g] = [&x_q, &w_q, &b_q].map(|t| to_dev(t, dev, DType::F16));
            let got = assert_traced_ops(&ctx, &["gn_fwd"], || {
                with_no_grad(|| {
                    x_g.group_norm_act(groups, Some(&w_g), Some(&b_g), 1e-5, NormAct::Silu).unwrap()
                })
            });
            assert_eq!(got.dtype(), DType::F16);
            close_t(&f32_t(&got), &want, 2e-2, label);
        }
    }
    assert_registered(&ctx);
}

#[test]
fn adagn_act_streaming_zero_input_large_gamma_stays_finite() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };
    let run = |x: &Tensor, gamma: &Tensor, scale: Option<&Tensor>, shift: Option<&Tensor>, eps| {
        let out = assert_traced_ops(&ctx, &["adagn_act"], || {
            with_no_grad(|| {
                crate::group_norm_film_act(x, 1, Some(gamma), None, scale, shift, eps, NormAct::None).unwrap()
            })
        });
        out.to_vec::<f32>().unwrap()
    };

    // 1. Zero-filled F32 `[1, 1, 1, 8192]` with `gamma = 3e38`, plain and with huge FiLM scale.
    let (x_zero, gamma_huge) = (g_full([1, 1, 1, 8192], 0.0, dev), g_full([1], 3e38, dev));
    let (fs_huge, fb_quarter) = (g_full([1, 1], 3e38, dev), g_full([1, 1], 0.25, dev));
    for (scale, shift, want) in [(None, None, 0.0), (Some(&fs_huge), Some(&fb_quarter), 0.25)] {
        let vals = run(&x_zero, &gamma_huge, scale, shift, 1e-5);
        assert!(vals.len() == 8192 && vals.iter().all(|&v| v == want));
    }

    // 2. Small-normal underflow guard on single-channel (`HW_VEC4`) and cross-channel (`VEC`).
    let tiny = f32::from_bits((127u32 - 120) << 23);
    let (g_pow67, fs_pow53) = (f32::from_bits((127u32 + 67) << 23), f32::from_bits((127u32 + 53) << 23));
    let (pat, want_pat) = ([tiny, -tiny, 0.0f32, 0.0], [1.0f32, -1.0, 0.0, 0.0]);
    for &(shape, c, label) in &[([1usize, 1, 1, 8192], 1usize, "hw_vec4"), ([1, 4, 1, 2049], 4, "cross_chan")]
    {
        let n: usize = shape.iter().product();
        let x_g = g_vec((0..n).map(|i| pat[i & 3]).collect(), shape, dev);
        let (g_g, fs_g) = (g_full([c], g_pow67 as f64, dev), g_full([1, c], fs_pow53 as f64, dev));
        let got = run(&x_g, &g_g, Some(&fs_g), None, 1.0);
        assert!(
            got.len() == n
                && got.iter().enumerate().all(|(i, &v)| v.is_finite() && (v - want_pat[i & 3]).abs() <= 1e-5),
            "{label}"
        );
    }

    // 3. Tiny-tail underflow guard (`[1, -1, 1e-36, -1e-36, 0, ...]`, `eps = 0`, `gamma = 1.1e20`).
    let mut tail = vec![0.0f32; 8192];
    tail[..4].copy_from_slice(&[1.0, -1.0, 1e-36, -1e-36]);
    let got_tail = run(&g_vec(tail, [1, 1, 1, 8192], dev), &g_full([1], 1.1e20, dev), None, None, 0.0);
    let want_tiny = 64.0f32 * 1e-36 * 1.1e20;
    assert!(
        (got_tail[2] - want_tiny).abs() <= 1e-4 * want_tiny
            && (got_tail[3] + want_tiny).abs() <= 1e-4 * want_tiny
            && got_tail[4..].iter().all(|&v| v == 0.0)
    );

    // 4. SPIR-V `Ldexp` overflow guard (`v = ±2.0, s = 3e38` -> exact `±Inf`, sibling `0.0` -> `0.0`).
    let mut ovf = vec![0.0f32; 8192];
    ovf.as_chunks_mut::<8>().0.iter_mut().for_each(|c| (c[0], c[1]) = (4.0, -4.0));
    let got_ovf = run(&g_vec(ovf, [1, 1, 1, 8192], dev), &gamma_huge, None, None, 0.0);
    for (ci, c) in got_ovf.as_chunks::<8>().0.iter().enumerate() {
        assert!(
            c[0] == f32::INFINITY && c[1] == f32::NEG_INFINITY && c[2..].iter().all(|&v| v == 0.0),
            "ovf {ci}"
        );
    }

    // 5. Cross-channel mixed lanes (normal, `3e38`, `+Inf`, `NaN`) spanning every `vec4` boundary.
    let (c_cc, hw_cc) = (8usize, 1025usize);
    let mut x_cc = vec![0.0f32; c_cc * hw_cc];
    for (u, sgn) in [
        (256, 1.0),
        (512, -1.0),
        (768, 1.0),
        (1024, -1.0),
        (1025, 1.0),
        (1281, -1.0),
        (1537, 1.0),
        (1793, -1.0),
    ] {
        (x_cc[u * 4], x_cc[u * 4 + 1]) = (4.0 * sgn, -4.0 * sgn);
    }
    let rstd_cc =
        (1.0 / (x_cc.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x_cc.len() as f64).sqrt()) as f32;
    let gammas = [3e38f32, 1.5, 3e38, f32::INFINITY, 3e38, f32::NAN, 1.5, 3e38];
    let fs_cc = [0.0f32, 0.5, 3e38, 0.0, 0.0, 0.0, 0.0, 0.0];
    let got_cc = run(
        &g_vec(x_cc.clone(), [1, c_cc, 1, hw_cc], dev),
        &g_slice(&gammas, [c_cc], dev),
        Some(&g_slice(&fs_cc, [1, c_cc], dev)),
        None,
        0.0,
    );
    assert_eq!(got_cc.len(), x_cc.len());
    for (idx, (&xv, &gv)) in x_cc.iter().zip(&got_cc).enumerate() {
        let ch = idx / hw_cc;
        let want = (xv * rstd_cc * gammas[ch]) * (1.0 + fs_cc[ch]);
        if want.is_nan() {
            assert!(gv.is_nan(), "cc[{idx}]: {gv}");
        } else if want.is_infinite() || want == 0.0 {
            assert_eq!(gv, want, "cc[{idx}]");
        } else {
            assert!(
                gv.is_finite() && (gv - want).abs() <= 1e-4 * want.abs().max(1.0),
                "cc[{idx}]: {gv} vs {want}"
            );
        }
    }
    assert_registered(&ctx);
}
