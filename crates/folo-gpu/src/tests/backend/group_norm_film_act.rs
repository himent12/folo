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

#[test]
fn adagn_act_portable_subgroup_parity_and_streaming_cancellation() {
    let dev = dev!();
    let dtypes = f16_dtypes(dev);

    // 1. Register-cached (`CACHE = true`) shapes match `gn_fwd` / `gn_film_fwd` bit-for-bit on BOTH
    //    the portable (`force_no_subgroups(true)`) and native subgroup (`force_no_subgroups(false)`) paths.
    let cached_cases: &[([usize; 4], usize)] = &[([2, 32, 8, 8], 8), ([1, 16, 1, 3], 4), ([2, 12, 5, 7], 4)];
    for &portable in &[true, false] {
        let _fg = force_no_subgroups(portable);
        for (si, &([b, c, h, w], groups)) in cached_cases.iter().enumerate() {
            let s = 5100 + si as u64 * 10;
            let (x_src, w_src, b_src, fs_src, fb_src) = (
                randn(&[b, c, h, w], s).clamp(-2.0, 2.0).unwrap(),
                randn(&[c], s + 1).mul_scalar(0.15).unwrap().add_scalar(1.0).unwrap(),
                randn(&[c], s + 2).mul_scalar(0.15).unwrap(),
                randn(&[b, c], s + 3).mul_scalar(0.15).unwrap(),
                randn(&[b, c], s + 4).mul_scalar(0.15).unwrap(),
            );
            for &dt in &dtypes {
                let (x, wt, bt, fs, fb) = (
                    to_dev(&x_src, dev, dt),
                    to_dev(&w_src, dev, dt),
                    to_dev(&b_src, dev, dt),
                    to_dev(&fs_src, dev, dt),
                    to_dev(&fb_src, dev, dt),
                );
                for &has_film in &[false, true] {
                    for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                        let (fo, bo) = (has_film.then_some(&fs), has_film.then_some(&fb));
                        let (ya, yg) = folo_core::with_no_grad(|| {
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
                                x.group_norm_film_act(groups, Some(&wt), Some(&bt), fo, bo, 1e-5, act)
                                    .unwrap(),
                            )
                        });
                        let ab: Vec<u32> = f32_v(&ya).into_iter().map(f32::to_bits).collect();
                        let gb: Vec<u32> = f32_v(&yg).into_iter().map(f32::to_bits).collect();
                        assert_eq!(
                            ab, gb,
                            "adagn_act vs gn_fwd portable={portable} [{b},{c},{h},{w}] film={has_film} {act:?} {dt:?}"
                        );
                    }
                }
            }
        }
    }

    // 2. Streaming (`CACHE = false`) balanced 256-thread binary Chan tree preserves opposing half-workgroup
    //    cancellation (`1_000_000.0625` vs `999_999.9375`, 5x 256-vec4 blocks = 5120 elems, eps = 1e-5),
    //    where sequential 8-subgroup Chan merging collapses to ~0 / -1.541 instead of +/-0.9987224.
    let mut opposing = Vec::with_capacity(5120);
    for _ in 0..5 {
        opposing.extend(std::iter::repeat_n(1_000_000.0f32 + 0.0625f32, 128 * 4));
        opposing.extend(std::iter::repeat_n(1_000_000.0f32 - 0.0625f32, 128 * 4));
    }
    let want_mag = 0.0625f64 / (0.0625f64 * 0.0625f64 + 1e-5f64).sqrt();
    let x_opp = Tensor::from_vec(opposing, [1, 1, 1, 5120]).unwrap().to_device(dev).unwrap();
    for &portable in &[false, true] {
        let _fg = force_no_subgroups(portable);
        let y = folo_core::with_no_grad(|| {
            crate::group_norm_film_act(&x_opp, 1, None, None, None, None, 1e-5, NormAct::None).unwrap()
        });
        let got = f32_v(&y);
        for (i, &v) in got.iter().enumerate() {
            let want = if (i % 1024) < 512 { want_mag as f32 } else { -(want_mag as f32) };
            assert!(
                (v - want).abs() < 1e-4,
                "streaming opposing half-wg portable={portable} [{i}]: got {v}, want {want}"
            );
        }
    }

    // 3. Streaming (`CACHE = false`) shape with FiLM + SiLU under `force_no_subgroups(true)` matches CPU.
    let _fg = force_no_subgroups(true);
    let (xs, ws, bs, fss, fbs) = (
        randn(&[1, 16, 40, 40], 5201),
        randn(&[16], 5202).mul_scalar(0.2).unwrap().add_scalar(1.0).unwrap(),
        randn(&[16], 5203).mul_scalar(0.2).unwrap(),
        randn(&[1, 16], 5204).mul_scalar(0.2).unwrap(),
        randn(&[1, 16], 5205).mul_scalar(0.2).unwrap(),
    );
    let want = folo_core::with_no_grad(|| {
        xs.group_norm_film_act(4, Some(&ws), Some(&bs), Some(&fss), Some(&fbs), 1e-5, NormAct::Silu).unwrap()
    });
    let got = folo_core::with_no_grad(|| {
        crate::group_norm_film_act(
            &to_dev(&xs, dev, DType::F32),
            4,
            Some(&to_dev(&ws, dev, DType::F32)),
            Some(&to_dev(&bs, dev, DType::F32)),
            Some(&to_dev(&fss, dev, DType::F32)),
            Some(&to_dev(&fbs, dev, DType::F32)),
            1e-5,
            NormAct::Silu,
        )
        .unwrap()
    });
    assert_close_t(&got, &want, 1e-4, 1e-4, "adagn_act streaming portable FiLM+SiLU");
}

#[test]
fn group_norm_fwd_extreme_rescaling_cached_and_uncached_all_variants() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    let ref_f64 = |vals: &[f32], w: f64, b: f64, fs: Option<f64>, fb: Option<f64>, eps: f64, act: NormAct| {
        let m = vals.len() as f64;
        let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / m;
        let var = vals.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / m;
        let rstd = 1.0 / (var + eps).sqrt();
        let out: Vec<f32> = vals
            .iter()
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
                        let u = 0.7978845608028654_f64 * (y + 0.044715_f64 * y * y * y);
                        (0.5 * y * (1.0 + u.tanh())) as f32
                    }
                }
            })
            .collect();
        out
    };

    let uncached_hi: Vec<f32> = (0..4100).map(|i| if i < 2050 { 1e37 } else { -1e37 }).collect();
    let uncached_lo: Vec<f32> = (0..4100).map(|i| if i % 2 == 0 { 1e-23 } else { -1e-23 }).collect();
    let mut min_pos = vec![0.0f32; 64];
    (min_pos[0], min_pos[1]) = (f32::MIN_POSITIVE, -f32::MIN_POSITIVE);

    // Covers both `CACHE_ROW = true` (cached HW_VEC4 + scalar) and `CACHE_ROW = false` (uncached non-split
    // `units = 1025`, between `GN_CACHE_MAX = 1024` and `GN_SPLIT_MIN_UNITS = 2048`) across `gn_fwd` and
    // `gn_film_fwd` so DX12 FXC compilation and `need_scale` rescaling paths are both exercised.
    type GnCase<'a> = (&'a [f32], [usize; 4], usize, f32, &'static str);
    let f32_cases: &[GnCase<'_>] = &[
        (&[3e38, 3e38, -3e38, 3e38], [1, 1, 1, 4], 1, 0.0, "cached hw_vec4 huge asym"),
        (&[1e35, -1e35, 1e35], [1, 1, 1, 3], 1, 0.0, "cached scalar huge"),
        (&[1e-23, -1e-23, 1e-23, -1e-23], [1, 1, 2, 2], 1, 0.0, "cached hw_vec4 subnormal"),
        (&min_pos, [1, 1, 1, 64], 1, 0.0, "cached min_positive"),
        (&uncached_hi, [1, 1, 1, 4100], 1, 0.0, "uncached huge 4100"),
        (&uncached_lo, [1, 1, 1, 4100], 1, 0.0, "uncached subnormal 4100"),
    ];

    for &portable in &[false, true] {
        let _fg = force_no_subgroups(portable);
        for &(vals, shape, groups, eps, label) in f32_cases {
            let (n, c) = (shape[0], shape[1]);
            let x_cpu = Tensor::from_slice(vals, shape).unwrap();
            let (w_v, b_v, fs_v, fb_v) = (1.25f32, -0.25f32, 0.2f32, 0.1f32);
            let (x_g, w_g, b_g, fs_g, fb_g) = (
                to_dev(&x_cpu, dev, DType::F32),
                to_dev(&Tensor::full([c], w_v), dev, DType::F32),
                to_dev(&Tensor::full([c], b_v), dev, DType::F32),
                to_dev(&Tensor::full([n, c], fs_v), dev, DType::F32),
                to_dev(&Tensor::full([n, c], fb_v), dev, DType::F32),
            );

            for act in [NormAct::None, NormAct::Silu] {
                let want_gn = Tensor::from_vec(
                    ref_f64(vals, w_v as f64, b_v as f64, None, None, eps as f64, act),
                    shape,
                )
                .unwrap();
                let (got_gn, ops_gn) = trace_with(&ctx, || {
                    folo_core::with_no_grad(|| x_g.group_norm_act(groups, Some(&w_g), Some(&b_g), eps, act))
                        .unwrap()
                });
                assert_eq!(ops_gn, vec!["gn_fwd"], "{label} {act:?} p={portable}");
                assert_close_t(
                    &got_gn,
                    &want_gn,
                    1e-4,
                    1e-4,
                    &format!("gn_fwd {label} {act:?} p={portable}"),
                );

                let want_film = Tensor::from_vec(
                    ref_f64(
                        vals,
                        w_v as f64,
                        b_v as f64,
                        Some(fs_v as f64),
                        Some(fb_v as f64),
                        eps as f64,
                        act,
                    ),
                    shape,
                )
                .unwrap();
                let (got_film, ops_film) = trace_with(&ctx, || {
                    folo_core::with_no_grad(|| {
                        x_g.group_norm_film_act(
                            groups,
                            Some(&w_g),
                            Some(&b_g),
                            Some(&fs_g),
                            Some(&fb_g),
                            eps,
                            act,
                        )
                    })
                    .unwrap()
                });
                assert_eq!(ops_film, vec!["gn_film_fwd"], "{label} film {act:?} p={portable}");
                assert_close_t(
                    &got_film,
                    &want_film,
                    1e-4,
                    1e-4,
                    &format!("gn_film_fwd {label} {act:?} p={portable}"),
                );
            }
        }
    }

    // NaN / +Inf propagation on both `gn_fwd` and `gn_film_fwd`, covering cached (`CACHE_ROW = true`)
    // and uncached non-split (`units = 1025`, `CACHE_ROW = false` `select(...)` tail) under both
    // native and portable (`force_no_subgroups = true`) reductions.
    let mut uncached_special = vec![1.0f32; 2 * 4100];
    uncached_special[1] = f32::NAN;
    uncached_special[4100] = f32::INFINITY;
    let special_cases: &[(&[f32], [usize; 4], &'static str)] = &[
        (&[1.0f32, f32::NAN, 2.0, 3.0, f32::INFINITY, 1.0, 2.0, 3.0], [1, 2, 2, 2], "cached"),
        (&uncached_special, [1, 2, 1, 4100], "uncached 4100"),
    ];
    let fs_sp = Tensor::zeros([1, 2]);
    let fb_sp = Tensor::zeros([1, 2]);
    let (fs_sp_g, fb_sp_g) = (to_dev(&fs_sp, dev, DType::F32), to_dev(&fb_sp, dev, DType::F32));
    for &portable in &[false, true] {
        let _fg = force_no_subgroups(portable);
        for &(vals, shape, label) in special_cases {
            let special = Tensor::from_slice(vals, shape).unwrap();
            let sp_g = to_dev(&special, dev, DType::F32);
            let (got_gn, ops_gn) = trace_with(&ctx, || {
                folo_core::with_no_grad(|| sp_g.group_norm_act(2, None, None, 1e-5, NormAct::Gelu)).unwrap()
            });
            assert_eq!(ops_gn, vec!["gn_fwd"], "gn_fwd NaN/Inf {label} p={portable}");
            assert_close_t(
                &got_gn,
                &special.group_norm_act(2, None, None, 1e-5, NormAct::Gelu).unwrap(),
                0.0,
                0.0,
                &format!("gn_fwd NaN/Inf gelu {label} p={portable}"),
            );
            let (got_film, ops_film) = trace_with(&ctx, || {
                folo_core::with_no_grad(|| {
                    sp_g.group_norm_film_act(
                        2,
                        None,
                        None,
                        Some(&fs_sp_g),
                        Some(&fb_sp_g),
                        1e-5,
                        NormAct::Silu,
                    )
                })
                .unwrap()
            });
            assert_eq!(ops_film, vec!["gn_film_fwd"], "gn_film_fwd NaN/Inf {label} p={portable}");
            assert_close_t(
                &got_film,
                &special
                    .group_norm_film_act(2, None, None, Some(&fs_sp), Some(&fb_sp), 1e-5, NormAct::Silu)
                    .unwrap(),
                0.0,
                0.0,
                &format!("gn_film_fwd NaN/Inf silu {label} p={portable}"),
            );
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
            let want = folo_core::with_no_grad(|| {
                x_q.group_norm_act(groups, Some(&w_q), Some(&b_q), 1e-5, NormAct::Silu)
            })
            .unwrap();
            let (x_g, w_g, b_g) =
                (to_dev(&x_q, dev, DType::F16), to_dev(&w_q, dev, DType::F16), to_dev(&b_q, dev, DType::F16));
            let (got, ops) = trace_with(&ctx, || {
                folo_core::with_no_grad(|| {
                    x_g.group_norm_act(groups, Some(&w_g), Some(&b_g), 1e-5, NormAct::Silu).unwrap()
                })
            });
            assert_eq!(ops, vec!["gn_fwd"], "{label}");
            assert_eq!(got.dtype(), DType::F16);
            assert_close_t(&got.to_dtype(DType::F32).unwrap(), &want, 2e-2, 2e-2, label);
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}

#[test]
fn adagn_act_streaming_zero_input_large_gamma_stays_finite() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    // 1. Single-channel streaming (`HW_VEC4 = true`, `units = 2048 > ADAGN_CACHE_MAX`):
    //    zero-filled F32 `[1, 1, 1, 8192]` with `gamma = 3e38`, `eps = 1e-5` (`rstd ≈ 316.2`) must
    //    preserve normalization-before-affine `((x - mean) * rstd) * gamma = 0.0` (not `0 * Inf = NaN`),
    //    both plain and with huge FiLM scale.
    let x_zero = to_dev(&Tensor::zeros([1, 1, 1, 8192]), dev, DType::F32);
    let gamma_huge = to_dev(&Tensor::full([1], 3e38), dev, DType::F32);
    let fs_huge = to_dev(&Tensor::full([1, 1], 3e38), dev, DType::F32);
    let fb_quarter = to_dev(&Tensor::full([1, 1], 0.25), dev, DType::F32);

    let (got, ops) = trace_with(&ctx, || {
        folo_core::with_no_grad(|| {
            crate::group_norm_film_act(&x_zero, 1, Some(&gamma_huge), None, None, None, 1e-5, NormAct::None)
        })
        .unwrap()
    });
    assert_eq!(ops, vec!["adagn_act"], "streaming plain zero+huge gamma");
    let vals = got.to_vec::<f32>().unwrap();
    assert_eq!(vals.len(), 8192);
    assert!(
        vals.iter().all(|&v| v == 0.0),
        "streaming adagn_act plain produced non-zero or NaN: first={:?}",
        vals.iter().copied().find(|&v| v != 0.0)
    );

    let (got_film, ops_film) = trace_with(&ctx, || {
        folo_core::with_no_grad(|| {
            crate::group_norm_film_act(
                &x_zero,
                1,
                Some(&gamma_huge),
                None,
                Some(&fs_huge),
                Some(&fb_quarter),
                1e-5,
                NormAct::None,
            )
        })
        .unwrap()
    });
    assert_eq!(ops_film, vec!["adagn_act"], "streaming film zero+huge gamma");
    let vals_film = got_film.to_vec::<f32>().unwrap();
    assert_eq!(vals_film.len(), 8192);
    assert!(
        vals_film.iter().all(|&v| v == 0.25),
        "streaming adagn_act film produced unexpected value: first={:?}",
        vals_film.iter().copied().find(|&v| v != 0.25)
    );

    // 2. Small-normal underflow guard on BOTH single-channel (`[1, 1, 1, 8192]`, `HW_VEC4 = true`)
    //    and cross-channel (`[1, 4, 1, 2049]`, `VEC = true, HW_VEC4 = false`):
    //    repeated `[2^-120, -2^-120, 0, 0]`, `eps = 1.0`, `gamma = 2^67`, FiLM scale `2^53` -> `[1, -1, 0, 0]`.
    let tiny = f32::from_bits((127u32 - 120u32) << 23);
    let g_pow67 = f32::from_bits((127u32 + 67u32) << 23);
    let fs_pow53 = f32::from_bits((127u32 + 53u32) << 23);
    let pat = [tiny, -tiny, 0.0f32, 0.0f32];
    let want_pat = [1.0f32, -1.0f32, 0.0f32, 0.0f32];
    for &(shape, c, label) in &[([1usize, 1, 1, 8192], 1usize, "hw_vec4"), ([1, 4, 1, 2049], 4, "cross_chan")]
    {
        let n = shape.iter().product::<usize>();
        let data: Vec<f32> = (0..n).map(|i| pat[i & 3]).collect();
        let x_g = to_dev(&Tensor::from_vec(data, shape).unwrap(), dev, DType::F32);
        let g_g = to_dev(&Tensor::full([c], g_pow67), dev, DType::F32);
        let fs_g = to_dev(&Tensor::full([1, c], fs_pow53), dev, DType::F32);
        let (out, ops_u) = trace_with(&ctx, || {
            folo_core::with_no_grad(|| {
                crate::group_norm_film_act(&x_g, 1, Some(&g_g), None, Some(&fs_g), None, 1.0, NormAct::None)
            })
            .unwrap()
        });
        assert_eq!(ops_u, vec!["adagn_act"], "underflow {label}");
        let got_u = out.to_vec::<f32>().unwrap();
        assert_eq!(got_u.len(), n);
        for (i, &v) in got_u.iter().enumerate() {
            let w = want_pat[i & 3];
            assert!(v.is_finite() && (v - w).abs() <= 1e-5, "underflow {label}[{i}]: got={v}, want={w}");
        }
    }

    // 3. Tiny-tail underflow guard (`[1, -1, 1e-36, -1e-36, 0, ...]`, `eps = 0`, `gamma = 1.1e20`).
    let mut tail_data = vec![0.0f32; 8192];
    tail_data[0] = 1.0;
    tail_data[1] = -1.0;
    tail_data[2] = 1e-36;
    tail_data[3] = -1e-36;
    let x_tail = to_dev(&Tensor::from_vec(tail_data, [1, 1, 1, 8192]).unwrap(), dev, DType::F32);
    let g_tail = to_dev(&Tensor::full([1], 1.1e20), dev, DType::F32);
    let (out_tail, ops_tail) = trace_with(&ctx, || {
        folo_core::with_no_grad(|| {
            crate::group_norm_film_act(&x_tail, 1, Some(&g_tail), None, None, None, 0.0, NormAct::None)
        })
        .unwrap()
    });
    assert_eq!(ops_tail, vec!["adagn_act"], "tiny tail underflow");
    let got_tail = out_tail.to_vec::<f32>().unwrap();
    let want_tiny = 64.0f32 * 1e-36 * 1.1e20;
    assert!(
        (got_tail[2] - want_tiny).abs() <= 1e-4 * want_tiny,
        "got_tail[2]={} want={want_tiny}",
        got_tail[2]
    );
    assert!(
        (got_tail[3] + want_tiny).abs() <= 1e-4 * want_tiny,
        "got_tail[3]={} want={}",
        got_tail[3],
        -want_tiny
    );
    assert!(got_tail[4..].iter().all(|&v| v == 0.0));

    // 4. SPIR-V `Ldexp` overflow guard (`v = ±2.0, s = 3e38` -> exact `±Inf`, sibling `0.0` -> `0.0`).
    let mut ovf_data = vec![0.0f32; 8192];
    for chunk in ovf_data.as_chunks_mut::<8>().0 {
        chunk[0] = 4.0;
        chunk[1] = -4.0;
    }
    let x_ovf = to_dev(&Tensor::from_vec(ovf_data, [1, 1, 1, 8192]).unwrap(), dev, DType::F32);
    let (out_ovf, ops_ovf) = trace_with(&ctx, || {
        folo_core::with_no_grad(|| {
            crate::group_norm_film_act(&x_ovf, 1, Some(&gamma_huge), None, None, None, 0.0, NormAct::None)
        })
        .unwrap()
    });
    assert_eq!(ops_ovf, vec!["adagn_act"], "overflow ldexp guard");
    let got_ovf = out_ovf.to_vec::<f32>().unwrap();
    for (ci, chunk) in got_ovf.as_chunks::<8>().0.iter().enumerate() {
        assert_eq!(chunk[0], f32::INFINITY, "ovf chunk {ci}[0]={}", chunk[0]);
        assert_eq!(chunk[1], f32::NEG_INFINITY, "ovf chunk {ci}[1]={}", chunk[1]);
        assert!(chunk[2..].iter().all(|&v| v == 0.0), "ovf chunk {ci}[2..]={:?}", &chunk[2..]);
    }

    // 5. Cross-channel `adagn_apply_unit_stream` / `adagn_mul_scale4` (`[1, 8, 1, 1025]`, `units = 2050`,
    //    `VEC = true, HW_VEC4 = false`) with mixed normal, `3e38`, `+Inf`, and `NaN` channels spanning
    //    every `vec4` channel boundary, exercising finite zero, normal, overflow, `+Inf`, and `NaN` lanes.
    //    Each populated unit is paired with its negated twin on the same thread (`lid = 0` or `1`) so
    //    `mean == 0.0` is bit-exact in F32 (avoiding 1-ULP mean drift amplified by `3e38`).
    let (c_cc, hw_cc) = (8usize, 1025usize);
    let mut x_cc_vec = vec![0.0f32; c_cc * hw_cc];
    for &(unit, sgn) in &[
        (256usize, 1.0f32),
        (512, -1.0),
        (768, 1.0),
        (1024, -1.0),
        (1025, 1.0),
        (1281, -1.0),
        (1537, 1.0),
        (1793, -1.0),
    ] {
        x_cc_vec[unit * 4] = 4.0 * sgn;
        x_cc_vec[unit * 4 + 1] = -4.0 * sgn;
    }
    let var_cc = x_cc_vec.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x_cc_vec.len() as f64);
    let rstd_cc = (1.0 / var_cc.sqrt()) as f32;
    let gammas_cc = [3e38f32, 1.5, 3e38, f32::INFINITY, 3e38, f32::NAN, 1.5, 3e38];
    let fs_cc = [0.0f32, 0.5, 3e38, 0.0, 0.0, 0.0, 0.0, 0.0];
    let x_cc_g = to_dev(&Tensor::from_vec(x_cc_vec.clone(), [1, c_cc, 1, hw_cc]).unwrap(), dev, DType::F32);
    let g_cc_g = to_dev(&Tensor::from_slice(&gammas_cc, [c_cc]).unwrap(), dev, DType::F32);
    let fs_cc_g = to_dev(&Tensor::from_slice(&fs_cc, [1, c_cc]).unwrap(), dev, DType::F32);
    let (out_cc, ops_cc) = trace_with(&ctx, || {
        folo_core::with_no_grad(|| {
            crate::group_norm_film_act(
                &x_cc_g,
                1,
                Some(&g_cc_g),
                None,
                Some(&fs_cc_g),
                None,
                0.0,
                NormAct::None,
            )
        })
        .unwrap()
    });
    assert_eq!(ops_cc, vec!["adagn_act"], "cross-channel mixed lanes");
    let got_cc = out_cc.to_vec::<f32>().unwrap();
    assert_eq!(got_cc.len(), x_cc_vec.len());
    for ch in 0..c_cc {
        let g = gammas_cc[ch];
        let s = 1.0f32 + fs_cc[ch];
        for j in 0..hw_cc {
            let idx = ch * hw_cc + j;
            let xh = x_cc_vec[idx] * rstd_cc;
            let want = (xh * g) * s;
            let got_v = got_cc[idx];
            if want.is_nan() {
                assert!(got_v.is_nan(), "cc[{ch},{j}] idx={idx}: got={got_v}, want=NaN");
            } else if want.is_infinite() {
                assert_eq!(got_v, want, "cc[{ch},{j}] idx={idx}: got={got_v}, want={want}");
            } else if want == 0.0 {
                assert_eq!(got_v, 0.0, "cc[{ch},{j}] idx={idx}: got={got_v}, want=0.0");
            } else {
                let tol = 1e-4 * want.abs().max(1.0);
                assert!(
                    got_v.is_finite() && (got_v - want).abs() <= tol,
                    "cc[{ch},{j}] idx={idx}: got={got_v}, want={want}"
                );
            }
        }
    }
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
