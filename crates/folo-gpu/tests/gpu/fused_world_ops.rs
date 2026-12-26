//! Parity, edge-case, single-dispatch, and `ForwardPlans` tests for the WebGPU-portable fused
//! `GroupNorm + AdaGN/FiLM + GELU/SiLU` (`adagn_act`) and `QK-RMSNorm + 2D-RoPE` (`qk_rmsnorm_rope2d`)
//! kernels.

use folo_core::rng::Rng;
use folo_core::{DType, Error, NormAct, Tensor, with_no_grad};
use folo_gpu::{AdagnAct, GpuContext, GpuTensor, group_norm_film_act, qk_rmsnorm_rope2d};
use folo_nn::{Forward, Module, RmsNorm, RoPE2d};

use crate::{
    TEST_LOCK, assert_all_zero, assert_nan_pattern_matches, assert_ops, assert_plan_replays,
    assert_registered, assert_slice_close, f32_bits, f32s, float_dtypes, full_on, gpu_vec,
    private_dev_with_buffers, quant_f16, randn, rounded, to_dev, zeros_on,
};

fn act_f64(x: f64, act: NormAct) -> f64 {
    match act {
        NormAct::None => x,
        NormAct::Gelu if x.is_nan() => x,
        NormAct::Gelu if x.abs() >= 10.0 => {
            if x >= 0.0 {
                x
            } else {
                0.0
            }
        }
        NormAct::Gelu => 0.5 * x * (1.0 + (0.7978845608028654_f64 * (x + 0.044715_f64 * x * x * x)).tanh()),
        NormAct::Silu if x.is_nan() => x,
        NormAct::Silu => {
            let e = (-x.abs()).exp();
            x * if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) }
        }
    }
}

type AdagnParams<'a> = (Option<&'a [f32]>, Option<&'a [f32]>, Option<&'a [f32]>, Option<&'a [f32]>);

fn cpu_ref_adagn(
    x: &[f32],
    [b, c, h, w]: [usize; 4],
    groups: usize,
    (gamma, beta, scale, shift): AdagnParams<'_>,
    (eps, act): (f32, NormAct),
) -> Vec<f32> {
    let (hw, cpg) = (h * w, c / groups);
    let (m, mut out) = ((cpg * hw) as f64, vec![0.0f32; x.len()]);
    for n in 0..b {
        for g in 0..groups {
            let range = |cg| {
                let s = (n * c + g * cpg + cg) * hw;
                &x[s..s + hw]
            };
            let mean = (0..cpg).flat_map(|cg| range(cg).iter().map(|&v| v as f64)).sum::<f64>() / m;
            let sq =
                (0..cpg).flat_map(|cg| range(cg).iter().map(|&v| (v as f64 - mean).powi(2))).sum::<f64>();
            let rstd = 1.0 / (sq / m + eps as f64).sqrt();
            for cg in 0..cpg {
                let ch = g * cpg + cg;
                let (gc, bc) = (gamma.map_or(1.0, |v| v[ch] as f64), beta.map_or(0.0, |v| v[ch] as f64));
                let (sc, fc) = (
                    scale.map_or(1.0, |v| 1.0 + v[n * c + ch] as f64),
                    shift.map_or(0.0, |v| v[n * c + ch] as f64),
                );
                let base = (n * c + ch) * hw;
                for i in 0..hw {
                    out[base + i] =
                        act_f64((((x[base + i] as f64 - mean) * rstd) * gc + bc) * sc + fc, act) as f32;
                }
            }
        }
    }
    out
}

fn bounded_f32(shape: &[usize], seed: u64) -> Tensor {
    let mut rng = Rng::seed(seed);
    Tensor::from_vec((0..shape.iter().product()).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), shape)
        .unwrap()
}

fn to_gpu_tensor(ctx: &GpuContext, t: &Tensor, dt: DType) -> GpuTensor {
    if dt == DType::F16 {
        GpuTensor::from_f16(ctx, &f32s(t).into_iter().map(half::f16::from_f32).collect::<Vec<_>>(), t.dims())
            .unwrap()
    } else {
        GpuTensor::from_slice(ctx, &f32s(t), t.dims()).unwrap()
    }
}

fn gn_fa(
    x: &Tensor,
    groups: usize,
    wb: Option<(&Tensor, &Tensor)>,
    film: Option<(&Tensor, &Tensor)>,
    eps: f32,
    act: NormAct,
) -> folo_core::Result<Tensor> {
    let ((g, b), (fs, fb)) = (wb.unzip(), film.unzip());
    group_norm_film_act(x, groups, g, b, fs, fb, eps, act)
}

fn quant_rope(rope: &RoPE2d, hd: usize, max_h: usize, max_w: usize) -> RoPE2d {
    let mut q = RoPE2d::new(hd, max_h, max_w).unwrap();
    (q.cos_h, q.sin_h, q.cos_w, q.sin_w) =
        (quant_f16(&rope.cos_h), quant_f16(&rope.sin_h), quant_f16(&rope.cos_w), quant_f16(&rope.sin_w));
    q
}

fn apply_qk_rope(
    x: &Tensor,
    w: Option<&Tensor>,
    rope: &RoPE2d,
    (h, gw, eps): (usize, usize, f32),
) -> folo_core::Result<Tensor> {
    qk_rmsnorm_rope2d(x, w, &rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w, h, gw, eps)
}

fn cpu_qkr(x: &Tensor, w: Option<Tensor>, rope: &RoPE2d, (hd, gh, gw): (usize, usize, usize)) -> Tensor {
    with_no_grad(|| {
        rope.apply(&RmsNorm::from_tensors(hd, w, 1e-6).unwrap().forward(x).unwrap(), gh, gw).unwrap()
    })
}

#[test]
fn adagn_act_parity_shapes_modes_and_dtypes() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };
    let dtypes: &[(DType, f32)] =
        if ctx.caps().shader_f16 { &[(DType::F32, 1e-5), (DType::F16, 2e-3)] } else { &[(DType::F32, 1e-5)] };
    let shapes: &[([usize; 4], usize)] = &[
        ([1, 16, 8, 8], 4),
        ([2, 32, 16, 16], 8),
        ([3, 12, 5, 7], 4),
        ([2, 16, 1, 3], 4),
        ([4, 9, 13, 17], 3),
        ([2, 8, 1, 1], 4),
        ([1, 64, 64, 64], 8),
        ([2, 6, 37, 31], 2),
        ([1, 8, 33, 33], 2),
        ([1, 192, 12, 40], 8),
    ];

    for (si, &([b, c, h, w], groups)) in shapes.iter().enumerate() {
        let (x_f32, x_f16) =
            (randn(&[b, c, h, w], 100 + si as u64), bounded_f32(&[b, c, h, w], 150 + si as u64));
        let g_cpu = Tensor::randn([c], 1.0, 0.15, &mut Rng::seed(200 + si as u64));
        let b_cpu = Tensor::randn([c], 0.0, 0.15, &mut Rng::seed(300 + si as u64));
        let pair_cpu = Tensor::randn([b, 2 * c], 0.0, 0.15, &mut Rng::seed(400 + si as u64));
        let (fs_cpu, fb_cpu) = (pair_cpu.narrow(1, 0, c).unwrap(), pair_cpu.narrow(1, c, c).unwrap());

        for &(dt, tol) in dtypes {
            let x_cpu = if dt == DType::F16 { &x_f16 } else { &x_f32 };
            let [xr, gr, br, fsr, fbr] =
                [x_cpu, &g_cpu, &b_cpu, &fs_cpu, &fb_cpu].map(|t| f32s(&rounded(t, dt)));
            let [x_g, g_g, b_g, pair_g] = [x_cpu, &g_cpu, &b_cpu, &pair_cpu].map(|t| to_dev(t, dev, dt));
            let (fs_g, fb_g) = (pair_g.narrow(1, 0, c).unwrap(), pair_g.narrow(1, c, c).unwrap());

            for &has_film in &[false, true] {
                for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                    if si >= 6 && !has_film && act == NormAct::Gelu {
                        continue;
                    }
                    let want = cpu_ref_adagn(
                        &xr,
                        [b, c, h, w],
                        groups,
                        (Some(&gr), Some(&br), has_film.then_some(&fsr[..]), has_film.then_some(&fbr[..])),
                        (1e-5, act),
                    );
                    let got_t = assert_ops(&ctx, &["adagn_act"], "adagn", || {
                        with_no_grad(|| {
                            gn_fa(
                                &x_g,
                                groups,
                                Some((&g_g, &b_g)),
                                has_film.then_some((&fs_g, &fb_g)),
                                1e-5,
                                act,
                            )
                            .unwrap()
                        })
                    });
                    assert_slice_close(
                        &f32s(&got_t),
                        &want,
                        tol,
                        0.0,
                        &format!("adagn [{b},{c},{h},{w}] {act:?} {dt:?}"),
                    );
                }
            }
        }
    }

    let (x_full, fs4, fb_cb) = (randn(&[3, 16, 7, 5], 501), randn(&[2, 16, 1, 1], 502), randn(&[16, 2], 508));
    let want = cpu_ref_adagn(
        &f32s(&x_full.narrow(0, 1, 2).unwrap()),
        [2, 16, 7, 5],
        4,
        (None, None, Some(&f32s(&fs4)), Some(&f32s(&fb_cb.transpose(0, 1).unwrap()))),
        (1e-5, NormAct::Silu),
    );
    let got = with_no_grad(|| {
        let xn = to_dev(&x_full, dev, DType::F32).narrow(0, 1, 2).unwrap();
        let (fg, bg) =
            (to_dev(&fs4, dev, DType::F32), to_dev(&fb_cb, dev, DType::F32).transpose(0, 1).unwrap());
        gn_fa(&xn, 4, None, Some((&fg, &bg)), 1e-5, NormAct::Silu).unwrap()
    });
    assert_slice_close(&f32s(&got), &want, 1e-5, 0.0, "adagn partial+narrow+transposed_film");

    let mk5 = |s0: u64| {
        [
            bounded_f32(&[2, 16, 8, 8], s0),
            Tensor::randn([16], 1.0, 0.1, &mut Rng::seed(s0 + 1)),
            Tensor::randn([16], 0.0, 0.1, &mut Rng::seed(s0 + 2)),
            Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(s0 + 3)),
            Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(s0 + 4)),
        ]
    };
    if ctx.caps().shader_f16 {
        let m = mk5(509);
        let [gm, bm, fsm, fbm] = [&m[1], &m[2], &m[3], &m[4]].map(f32s);
        let want_mix = cpu_ref_adagn(
            &f32s(&quant_f16(&m[0])),
            [2, 16, 8, 8],
            4,
            (Some(&gm), Some(&bm), Some(&fsm), Some(&fbm)),
            (1e-5, NormAct::Gelu),
        );
        let [gd, bd, fsd, fbd] = [&m[1], &m[2], &m[3], &m[4]].map(|t| to_dev(t, dev, DType::F32));
        let got_mix = with_no_grad(|| {
            gn_fa(
                &to_dev(&m[0], dev, DType::F16),
                4,
                Some((&gd, &bd)),
                Some((&fsd, &fbd)),
                1e-5,
                NormAct::Gelu,
            )
            .unwrap()
        });
        assert_eq!(got_mix.dtype(), DType::F16);
        assert_slice_close(&f32s(&got_mix), &want_mix, 2e-3, 0.0, "adagn mixed F16x/F32params");
    }

    let raw = mk5(503);
    let gt_modes: &[(DType, NormAct, AdagnAct, f32)] = if ctx.caps().shader_f16 {
        &[
            (DType::F32, NormAct::Gelu, AdagnAct::Gelu, 1e-5),
            (DType::F16, NormAct::Silu, AdagnAct::Silu, 2e-3),
        ]
    } else {
        &[(DType::F32, NormAct::Gelu, AdagnAct::Gelu, 1e-5)]
    };
    for &(dt, act, gact, tol) in gt_modes {
        let [gx, gg, gb, gfs, gfb] = raw.each_ref().map(|t| to_gpu_tensor(&ctx, t, dt));
        let [rx, rg, rb, rfs, rfb] = raw.each_ref().map(|t| f32s(&rounded(t, dt)));
        let gt_y =
            gx.group_norm_film_act(4, Some(&gg), Some(&gb), Some(&gfs), Some(&gfb), 1e-5, gact).unwrap();
        let want_gt =
            cpu_ref_adagn(&rx, [2, 16, 8, 8], 4, (Some(&rg), Some(&rb), Some(&rfs), Some(&rfb)), (1e-5, act));
        assert_slice_close(&gt_y.to_vec().unwrap(), &want_gt, tol, 0.0, &format!("GpuTensor adagn {dt:?}"));
    }
    assert_registered(&ctx, "adagn_act");
}

#[test]
fn adagn_act_edges_plan_and_guards() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev_with_buffers(6) else { return };

    for &([b, c, h, w], groups) in &[([2, 8, 8, 8], 4), ([1, 32, 64, 64], 4)] {
        let (g, bt) = (full_on([c], 1.5, DType::F32, dev), full_on([c], -0.25, DType::F32, dev));
        let (fs, fb) = (full_on([b, c], 0.5, DType::F32, dev), full_on([b, c], 0.75, DType::F32, dev));
        let expected = act_f64(-0.25 * 1.5 + 0.75, NormAct::Silu) as f32;
        for &val in &[0.0f32, 42.0, 1e6] {
            let y = with_no_grad(|| {
                gn_fa(
                    &full_on([b, c, h, w], val, DType::F32, dev),
                    groups,
                    Some((&g, &bt)),
                    Some((&fs, &fb)),
                    1e-5,
                    NormAct::Silu,
                )
                .unwrap()
            });
            assert!(f32s(&y).iter().all(|&v| (v - expected).abs() <= 1e-5));
        }
    }

    for &(shape, groups) in &[([1, 8, 4, 4], 2), ([1, 16, 40, 40], 2)] {
        let base = f32s(&randn(&shape, 601));
        for &scale in &[1e20f32, 1e-20f32] {
            let x_vals: Vec<f32> = base.iter().map(|&v| v * scale).collect();
            let want = cpu_ref_adagn(&x_vals, shape, groups, (None, None, None, None), (0.0, NormAct::None));
            let y = with_no_grad(|| {
                gn_fa(&gpu_vec(x_vals, shape, dev, DType::F32), groups, None, None, 0.0, NormAct::None)
                    .unwrap()
            });
            assert_slice_close(&f32s(&y), &want, 1e-4, 0.0, &format!("adagn scale={scale:e}"));
        }
    }

    for &(shape, groups, label) in
        &[([1, 8, 4, 4], 2usize, "adagn nan cached"), ([1, 16, 40, 40], 2usize, "adagn nan streaming")]
    {
        let mut nan_v = f32s(&randn(&shape, 602));
        nan_v[3] = f32::NAN;
        let want_nan = Tensor::from_vec(
            cpu_ref_adagn(&nan_v, shape, groups, (None, None, None, None), (1e-5, NormAct::Gelu)),
            shape,
        )
        .unwrap();
        let y_nan = with_no_grad(|| {
            gn_fa(&gpu_vec(nan_v, shape, dev, DType::F32), groups, None, None, 1e-5, NormAct::Gelu).unwrap()
        });
        assert_nan_pattern_matches(&y_nan, &want_nan, 1e-5, 1e-5, label);
    }

    assert_eq!(
        with_no_grad(
            || gn_fa(&zeros_on([0, 8, 4, 4], DType::F32, dev), 2, None, None, 1e-5, NormAct::Silu).unwrap()
        )
        .dims(),
        &[0, 8, 4, 4]
    );
    let req_x = randn(&[1, 8, 4, 4], 603).to_device(dev).unwrap().requires_grad_();
    assert!(matches!(gn_fa(&req_x, 2, None, None, 1e-5, NormAct::Silu), Err(Error::InvalidArgument { .. })));

    let [g, bt, fs, fb] = [(&[16][..], 610), (&[16], 611), (&[1, 16], 612), (&[1, 16], 613)]
        .map(|(s, seed)| to_dev(&randn(s, seed), dev, DType::F32));
    let mut step = 0u64;
    assert_plan_replays(
        0xAD46_0001,
        &[g.clone(), bt.clone(), fs.clone(), fb.clone()],
        || {
            step += 1;
            to_dev(&randn(&[1, 16, 16, 16], 700 + step), dev, DType::F32)
        },
        |inp| gn_fa(inp, 4, Some((&g, &bt)), Some((&fs, &fb)), 1e-5, NormAct::Silu),
        "adagn_act ForwardPlans",
    );
    assert_registered(&ctx, "adagn_act edges");
}

#[test]
fn qk_rmsnorm_rope2d_matches_folo_nn_across_all_grp_buckets() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };
    let dtypes: &[(DType, f32)] =
        if ctx.caps().shader_f16 { &[(DType::F32, 1e-5), (DType::F16, 2e-3)] } else { &[(DType::F32, 1e-5)] };
    let cases = [
        (2, 2, 3, 5, 4, 8, 8),
        (1, 3, 1, 1, 16, 4, 4),
        (2, 4, 5, 7, 32, 8, 8),
        (1, 4, 8, 8, 48, 24, 80),
        (2, 4, 12, 40, 48, 24, 80),
        (1, 4, 24, 24, 64, 24, 80),
        (2, 6, 3, 10, 96, 16, 16),
        (1, 4, 6, 20, 128, 16, 32),
        (1, 2, 5, 7, 160, 8, 8),
        (2, 2, 4, 6, 256, 8, 8),
        (1, 2, 5, 6, 320, 8, 8),
    ];

    for (ci, &(b, heads, gh, gw, hd, max_h, max_w)) in cases.iter().enumerate() {
        let (x_f32, x_f16) = (
            randn(&[b, heads, gh * gw, hd], 1000 + ci as u64),
            bounded_f32(&[b, heads, gh * gw, hd], 1500 + ci as u64),
        );
        let (w_cpu, rope_cpu) = (
            Tensor::randn([hd], 1.0, 0.15, &mut Rng::seed(2000 + ci as u64)),
            RoPE2d::new(hd, max_h, max_w).unwrap(),
        );

        for &(dt, tol) in dtypes {
            let x_cpu = if dt == DType::F16 { &x_f16 } else { &x_f32 };
            let (x_ref, w_ref) = (rounded(x_cpu, dt), rounded(&w_cpu, dt));

            for &has_w in &[true, false] {
                if ci >= 5 && !has_w {
                    continue;
                }
                let (x_g, w_g) = (to_dev(x_cpu, dev, dt), has_w.then(|| to_dev(&w_cpu, dev, dt)));
                let table_dt = if dt == DType::F16 && ci % 2 == 1 { DType::F16 } else { DType::F32 };
                let tab = |t: &Tensor, sz| {
                    to_dev(&if ci % 2 == 0 { t.clone() } else { t.narrow(0, 0, sz).unwrap() }, dev, table_dt)
                };
                let ([ch, sh], [cw, sw]) = (
                    [&rope_cpu.cos_h, &rope_cpu.sin_h].map(|t| tab(t, gh)),
                    [&rope_cpu.cos_w, &rope_cpu.sin_w].map(|t| tab(t, gw)),
                );

                let got_t = assert_ops(&ctx, &["qk_rmsnorm_rope2d"], "qkr", || {
                    with_no_grad(|| {
                        qk_rmsnorm_rope2d(&x_g, w_g.as_ref(), &ch, &sh, &cw, &sw, gh, gw, 1e-6).unwrap()
                    })
                });
                let rope_ref = if table_dt == DType::F16 {
                    quant_rope(&rope_cpu, hd, max_h, max_w)
                } else {
                    RoPE2d::new(hd, max_h, max_w).unwrap()
                };
                let want = cpu_qkr(&x_ref, has_w.then(|| w_ref.clone()), &rope_ref, (hd, gh, gw));
                assert_slice_close(
                    &f32s(&got_t),
                    &f32s(&want),
                    tol,
                    0.0,
                    &format!("qkr [{b},{heads},{gh}x{gw},{hd}]"),
                );
            }
        }
    }

    let (x_bthd, w_cpu, rope) =
        (randn(&[2, 15, 4, 48], 3001), randn(&[48], 3002), RoPE2d::new(48, 3, 5).unwrap());
    let x_bhtd = x_bthd.transpose(1, 2).unwrap();
    let want = cpu_qkr(&x_bhtd, Some(w_cpu.clone()), &rope, (48, 3, 5));

    let mut rope_g = RoPE2d::new(48, 3, 5).unwrap();
    rope_g.to_device(dev).unwrap();
    let got_nc = with_no_grad(|| {
        let (xt, wg) =
            (to_dev(&x_bthd, dev, DType::F32).transpose(1, 2).unwrap(), to_dev(&w_cpu, dev, DType::F32));
        apply_qk_rope(&xt, Some(&wg), &rope_g, (3, 5, 1e-6)).unwrap()
    });
    assert_slice_close(&f32s(&got_nc), &f32s(&want), 1e-5, 0.0, "qkr non-contiguous transpose");

    if ctx.caps().shader_f16 {
        let want_mix = cpu_qkr(&x_bhtd, Some(quant_f16(&w_cpu)), &quant_rope(&rope, 48, 3, 5), (48, 3, 5));
        let [wg, ch, sh, cw, sw] =
            [&w_cpu, &rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w].map(|t| to_dev(t, dev, DType::F16));
        let got_mix = with_no_grad(|| {
            qk_rmsnorm_rope2d(
                &to_dev(&x_bhtd.contiguous().unwrap(), dev, DType::F32),
                Some(&wg),
                &ch,
                &sh,
                &cw,
                &sw,
                3,
                5,
                1e-6,
            )
            .unwrap()
        });
        assert_eq!(got_mix.dtype(), DType::F32);
        assert_slice_close(&f32s(&got_mix), &f32s(&want_mix), 1e-5, 0.0, "qkr mixed F32x/F16w+tables");
    }

    let [gt_x, gt_w, gt_ch, gt_sh, gt_cw, gt_sw] =
        [&x_bhtd.contiguous().unwrap(), &w_cpu, &rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w]
            .map(|t| to_gpu_tensor(&ctx, t, DType::F32));
    let gt_y = gt_x.qk_rmsnorm_rope2d(Some(&gt_w), &gt_ch, &gt_sh, &gt_cw, &gt_sw, 3, 5, 1e-6).unwrap();
    assert_slice_close(&gt_y.to_vec().unwrap(), &f32s(&want), 1e-5, 0.0, "GpuTensor qkr F32");
    assert_registered(&ctx, "qk_rmsnorm_rope2d");
}

#[test]
fn qk_rmsnorm_rope2d_edges_plan_and_guards() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };

    for &(hd, gh, gw) in &[(48usize, 2usize, 4usize), (320, 2, 2)] {
        let (t, rope, mut rope_g) =
            (gh * gw, RoPE2d::new(hd, gh, gw).unwrap(), RoPE2d::new(hd, gh, gw).unwrap());
        rope_g.to_device(dev).unwrap();
        let (mut rng, scales) = (Rng::seed(4000 + hd as u64), [0.0f32, 1.0, 1e20, 1e-20]);
        let mut x_vals = vec![0.0f32; t * hd];
        for row in 0..t {
            let sc = scales[row % scales.len()];
            if sc != 0.0 {
                (0..hd).for_each(|d| x_vals[row * hd + d] = (rng.next_f32() * 2.0 - 1.0) * sc);
            }
        }
        let (mut x_nz, mut ref_nz, q) = (x_vals.clone(), vec![0.0f32; t * hd], hd / 4);
        let [ch, sh, cw, sw] = [&rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w].map(f32s);
        for (row, (input, output)) in x_nz.chunks_exact_mut(hd).zip(ref_nz.chunks_exact_mut(hd)).enumerate() {
            if scales[row % scales.len()] == 0.0 {
                input.copy_from_slice(&x_vals[hd..2 * hd]);
            }
            let rms = (input.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hd as f64).sqrt();
            for (off, coord, cos, sin) in [(0, row / gw, &ch, &sh), (2 * q, row % gw, &cw, &sw)] {
                for j in 0..q {
                    let (i, a, b) = (off + j, input[off + j] as f64 / rms, input[off + j + q] as f64 / rms);
                    let (c, s) = (cos[coord * q + j] as f64, sin[coord * q + j] as f64);
                    (output[i], output[i + q]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
                }
            }
        }
        let y_g = with_no_grad(|| {
            apply_qk_rope(&gpu_vec(x_nz, [1, 1, t, hd], dev, DType::F32), None, &rope_g, (gh, gw, 0.0))
                .unwrap()
        });
        assert_slice_close(&f32s(&y_g), &ref_nz, 1e-5, 0.0, &format!("qkr mixed-scale D={hd}"));
        assert_all_zero(
            &with_no_grad(|| {
                apply_qk_rope(&zeros_on([1, 2, t, hd], DType::F32, dev), None, &rope_g, (gh, gw, 1e-6))
                    .unwrap()
            }),
            "qkr zero",
        );
    }

    let (rope, mut rope_g) = (RoPE2d::new(32, 2, 2).unwrap(), RoPE2d::new(32, 2, 2).unwrap());
    rope_g.to_device(dev).unwrap();
    let mut nan_v = f32s(&randn(&[1, 1, 4, 32], 4100));
    nan_v[5] = f32::NAN;
    let x_nan = Tensor::from_vec(nan_v, [1, 1, 4, 32]).unwrap();
    let want_nan = cpu_qkr(&x_nan, None, &rope, (32, 2, 2));
    let y_nan =
        with_no_grad(|| apply_qk_rope(&x_nan.to_device(dev).unwrap(), None, &rope_g, (2, 2, 1e-6)).unwrap());
    assert_nan_pattern_matches(&y_nan, &want_nan, 1e-5, 1e-5, "qkr nan propagation");

    let z_y = with_no_grad(|| {
        apply_qk_rope(&zeros_on([0, 4, 4, 32], DType::F32, dev), None, &rope_g, (2, 2, 1e-6)).unwrap()
    });
    assert_eq!(z_y.dims(), &[0, 4, 4, 32]);
    let req_x = randn(&[1, 2, 4, 32], 4101).to_device(dev).unwrap().requires_grad_();
    assert!(matches!(apply_qk_rope(&req_x, None, &rope_g, (2, 2, 1e-6)), Err(Error::InvalidArgument { .. })));

    let mut rope_p = RoPE2d::new(64, 8, 8).unwrap();
    rope_p.to_device(dev).unwrap();
    let (w_p, mut step) = (to_dev(&randn(&[64], 4200), dev, DType::F32), 0u64);
    assert_plan_replays(
        0x524F_5045,
        &[
            w_p.clone(),
            rope_p.cos_h.clone(),
            rope_p.sin_h.clone(),
            rope_p.cos_w.clone(),
            rope_p.sin_w.clone(),
        ],
        || {
            step += 1;
            to_dev(&randn(&[1, 4, 64, 64], 4300 + step), dev, DType::F32)
        },
        |inp| apply_qk_rope(inp, Some(&w_p), &rope_p, (8, 8, 1e-6)),
        "qk_rmsnorm_rope2d ForwardPlans",
    );
    assert_registered(&ctx, "qk_rmsnorm_rope2d edges");
}

#[test]
fn adagn_act_matches_group_norm_bit_exact_and_silu_is_replay_invariant() {
    let _lock = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };

    for (si, &([b, c, h, w], groups)) in
        [([2, 32, 8, 8], 8), ([1, 16, 1, 3], 4), ([2, 12, 5, 7], 4)].iter().enumerate()
    {
        let srcs = [
            bounded_f32(&[b, c, h, w], 700 + si as u64),
            Tensor::randn([c], 1.0, 0.15, &mut Rng::seed(720 + si as u64)),
            Tensor::randn([c], 0.0, 0.15, &mut Rng::seed(740 + si as u64)),
            Tensor::randn([b, c], 0.0, 0.15, &mut Rng::seed(760 + si as u64)),
            Tensor::randn([b, c], 0.0, 0.15, &mut Rng::seed(780 + si as u64)),
        ];
        for &dt in float_dtypes(ctx.caps().shader_f16) {
            let [x, g, bt, fs, fb] = srcs.each_ref().map(|t| to_dev(t, dev, dt));
            for &has_film in &[false, true] {
                for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                    let (fo, bo) = (has_film.then_some(&fs), has_film.then_some(&fb));
                    let (ya, yg) = with_no_grad(|| {
                        (
                            gn_fa(&x, groups, Some((&g, &bt)), has_film.then_some((&fs, &fb)), 1e-5, act)
                                .unwrap(),
                            x.group_norm_film_act(groups, Some(&g), Some(&bt), fo, bo, 1e-5, act).unwrap(),
                        )
                    });
                    assert_eq!(f32_bits(&ya), f32_bits(&yg), "adagn vs gn [{b},{c},{h},{w}] {act:?} {dt:?}");
                }
            }
        }
    }

    let x_rep = to_dev(&randn(&[1, 32, 16, 16], 801), dev, DType::F32);
    let g_rep = to_dev(&Tensor::randn([32], 1.0, 0.15, &mut Rng::seed(802)), dev, DType::F32);
    let b_rep = to_dev(&Tensor::randn([32], 0.0, 0.15, &mut Rng::seed(803)), dev, DType::F32);
    let run_silu =
        || with_no_grad(|| gn_fa(&x_rep, 8, Some((&g_rep, &b_rep)), None, 1e-5, NormAct::Silu).unwrap());
    let ref_bits = f32_bits(&run_silu());
    for iter in 1..=800usize {
        let y = run_silu();
        if matches!(iter, 1 | 100 | 300 | 550 | 800) {
            assert_eq!(f32_bits(&y), ref_bits, "adagn_act SiLU drifted at iter {iter}");
        }
    }
}
