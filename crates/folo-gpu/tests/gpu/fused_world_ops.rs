//! Parity, edge-case, single-dispatch, and `ForwardPlans` tests for WebGPU-portable fused
//! `GroupNorm + AdaGN/FiLM + GELU/SiLU` (`adagn_act`) and `QK-RMSNorm + 2D-RoPE` (`qk_rmsnorm_rope2d`).

use folo_core::rng::Rng;
use folo_core::{DType, Error, NormAct, Tensor, with_no_grad};
use folo_gpu::{AdagnAct, GpuContext, GpuTensor, group_norm_film_act, qk_rmsnorm_rope2d};
use folo_nn::{Forward, Module, RmsNorm, RoPE2d};

use crate::{
    TEST_LOCK, assert_all_zero, assert_deterministic, assert_nan_pattern_matches, assert_ops,
    assert_plan_replays, assert_registered, assert_slice_close, f32_bits, f32s, full_on, gpu_vec,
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
        NormAct::Gelu => 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh()),
        NormAct::Silu if x.is_nan() => x,
        NormAct::Silu => {
            let e = (-x.abs()).exp();
            x * if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) }
        }
    }
}

type OptSlices<'a> = (Option<&'a [f32]>, Option<&'a [f32]>, Option<&'a [f32]>, Option<&'a [f32]>);

fn cpu_adagn(
    x: &[f32],
    [b, c, h, w]: [usize; 4],
    groups: usize,
    (gm, bt, sc, sh): OptSlices<'_>,
    (eps, act): (f32, NormAct),
) -> Vec<f32> {
    let ((hw, cpg), mut out) = ((h * w, c / groups), vec![0.0f32; x.len()]);
    let m = (cpg * hw) as f64;
    for (n, g) in (0..b).flat_map(|n| (0..groups).map(move |g| (n, g))) {
        let base = (n * c + g * cpg) * hw;
        let sl = &x[base..base + cpg * hw];
        let mean = sl.iter().map(|&v| v as f64).sum::<f64>() / m;
        let rstd = 1.0 / (sl.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / m + eps as f64).sqrt();
        for cg in 0..cpg {
            let ch = g * cpg + cg;
            let (gc, bc) = (gm.map_or(1.0, |v| v[ch] as f64), bt.map_or(0.0, |v| v[ch] as f64));
            let (s, f) =
                (sc.map_or(1.0, |v| 1.0 + v[n * c + ch] as f64), sh.map_or(0.0, |v| v[n * c + ch] as f64));
            let off = (n * c + ch) * hw;
            for i in 0..hw {
                out[off + i] = act_f64((((x[off + i] as f64 - mean) * rstd) * gc + bc) * s + f, act) as f32;
            }
        }
    }
    out
}

fn bounded(sh: &[usize], seed: u64) -> Tensor {
    let mut rng = Rng::seed(seed);
    Tensor::from_vec((0..sh.iter().product()).map(|_| rng.next_f32() * 2.0 - 1.0).collect(), sh).unwrap()
}

fn to_gt(ctx: &GpuContext, t: &Tensor, dt: DType) -> GpuTensor {
    if dt == DType::F16 {
        GpuTensor::from_f16(ctx, &f32s(t).into_iter().map(half::f16::from_f32).collect::<Vec<_>>(), t.dims())
            .unwrap()
    } else {
        GpuTensor::from_slice(ctx, &f32s(t), t.dims()).unwrap()
    }
}

fn gn_fa(
    x: &Tensor,
    g: usize,
    wb: Option<(&Tensor, &Tensor)>,
    fm: Option<(&Tensor, &Tensor)>,
    eps: f32,
    act: NormAct,
) -> folo_core::Result<Tensor> {
    let ((ga, be), (fs, fb)) = (wb.unzip(), fm.unzip());
    group_norm_film_act(x, g, ga, be, fs, fb, eps, act)
}

fn quant_rope(r: &RoPE2d, hd: usize, mh: usize, mw: usize) -> RoPE2d {
    let mut q = RoPE2d::new(hd, mh, mw).unwrap();
    (q.cos_h, q.sin_h, q.cos_w, q.sin_w) =
        (quant_f16(&r.cos_h), quant_f16(&r.sin_h), quant_f16(&r.cos_w), quant_f16(&r.sin_w));
    q
}

fn apply_qkr(
    x: &Tensor,
    w: Option<&Tensor>,
    r: &RoPE2d,
    (h, gw, eps): (usize, usize, f32),
) -> folo_core::Result<Tensor> {
    qk_rmsnorm_rope2d(x, w, &r.cos_h, &r.sin_h, &r.cos_w, &r.sin_w, h, gw, eps)
}

fn cpu_qkr(x: &Tensor, w: Option<Tensor>, r: &RoPE2d, (hd, gh, gw): (usize, usize, usize)) -> Tensor {
    with_no_grad(|| {
        r.apply(&RmsNorm::from_tensors(hd, w, 1e-6).unwrap().forward(x).unwrap(), gh, gw).unwrap()
    })
}

#[test]
fn adagn_act_parity_edges_plan_and_bit_exact_replay() {
    let _lk = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };
    let dts: &[(DType, f32)] =
        if ctx.caps().shader_f16 { &[(DType::F32, 1e-5), (DType::F16, 2e-3)] } else { &[(DType::F32, 1e-5)] };
    let shapes = [
        ([2, 32, 16, 16], 8),
        ([3, 12, 5, 7], 4),
        ([2, 8, 1, 1], 4),
        ([1, 64, 64, 64], 8),
        ([1, 192, 12, 40], 8),
    ];

    for (si, &([b, c, h, w], groups)) in shapes.iter().enumerate() {
        let (x32, x16) = (randn(&[b, c, h, w], 100 + si as u64), bounded(&[b, c, h, w], 150 + si as u64));
        let gc = Tensor::randn([c], 1.0, 0.15, &mut Rng::seed(200 + si as u64));
        let bc = Tensor::randn([c], 0.0, 0.15, &mut Rng::seed(300 + si as u64));
        let pc = Tensor::randn([b, 2 * c], 0.0, 0.15, &mut Rng::seed(400 + si as u64));
        let (fsc, fbc) = (pc.narrow(1, 0, c).unwrap(), pc.narrow(1, c, c).unwrap());
        for &(dt, tol) in dts {
            let xc = if dt == DType::F16 { &x16 } else { &x32 };
            let [xr, gr, br, fsr, fbr] = [xc, &gc, &bc, &fsc, &fbc].map(|t| f32s(&rounded(t, dt)));
            let [xg, gg, bg, pg] = [xc, &gc, &bc, &pc].map(|t| to_dev(t, dev, dt));
            let (fsg, fbg) = (pg.narrow(1, 0, c).unwrap(), pg.narrow(1, c, c).unwrap());
            for has_film in [false, true] {
                for act in [NormAct::None, NormAct::Gelu, NormAct::Silu] {
                    if si >= 3 && !has_film && act == NormAct::Gelu {
                        continue;
                    }
                    let want = cpu_adagn(
                        &xr,
                        [b, c, h, w],
                        groups,
                        (Some(&gr), Some(&br), has_film.then_some(&fsr[..]), has_film.then_some(&fbr[..])),
                        (1e-5, act),
                    );
                    let got = assert_ops(&ctx, &["adagn_act"], "adagn", || {
                        with_no_grad(|| {
                            gn_fa(&xg, groups, Some((&gg, &bg)), has_film.then_some((&fsg, &fbg)), 1e-5, act)
                                .unwrap()
                        })
                    });
                    assert_slice_close(&f32s(&got), &want, tol, 0.0, "adagn");
                    if si == 0 {
                        let yg = with_no_grad(|| {
                            xg.group_norm_film_act(
                                groups,
                                Some(&gg),
                                Some(&bg),
                                has_film.then_some(&fsg),
                                has_film.then_some(&fbg),
                                1e-5,
                                act,
                            )
                            .unwrap()
                        });
                        assert_eq!(f32_bits(&got), f32_bits(&yg));
                    }
                }
            }
        }
    }

    // Narrow + transposed film, mixed F16/F32, and GpuTensor API.
    let (xf, fs4, fbcb) = (randn(&[3, 16, 7, 5], 501), randn(&[2, 16, 1, 1], 502), randn(&[16, 2], 508));
    let want = cpu_adagn(
        &f32s(&xf.narrow(0, 1, 2).unwrap()),
        [2, 16, 7, 5],
        4,
        (None, None, Some(&f32s(&fs4)), Some(&f32s(&fbcb.transpose(0, 1).unwrap()))),
        (1e-5, NormAct::Silu),
    );
    let got = with_no_grad(|| {
        gn_fa(
            &to_dev(&xf, dev, DType::F32).narrow(0, 1, 2).unwrap(),
            4,
            None,
            Some((&to_dev(&fs4, dev, DType::F32), &to_dev(&fbcb, dev, DType::F32).transpose(0, 1).unwrap())),
            1e-5,
            NormAct::Silu,
        )
        .unwrap()
    });
    assert_slice_close(&f32s(&got), &want, 1e-5, 0.0, "adagn nc");

    let raw = [
        bounded(&[2, 16, 8, 8], 503),
        Tensor::randn([16], 1.0, 0.1, &mut Rng::seed(504)),
        Tensor::randn([16], 0.0, 0.1, &mut Rng::seed(505)),
        Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(506)),
        Tensor::randn([2, 16], 0.0, 0.1, &mut Rng::seed(507)),
    ];
    if ctx.caps().shader_f16 {
        let [gm, bm, fsm, fbm] = [&raw[1], &raw[2], &raw[3], &raw[4]].map(f32s);
        let [gd, bd, fsd, fbd] = [&raw[1], &raw[2], &raw[3], &raw[4]].map(|t| to_dev(t, dev, DType::F32));
        let mix = with_no_grad(|| {
            gn_fa(
                &to_dev(&raw[0], dev, DType::F16),
                4,
                Some((&gd, &bd)),
                Some((&fsd, &fbd)),
                1e-5,
                NormAct::Gelu,
            )
            .unwrap()
        });
        assert_eq!(mix.dtype(), DType::F16);
        let w = cpu_adagn(
            &f32s(&quant_f16(&raw[0])),
            [2, 16, 8, 8],
            4,
            (Some(&gm), Some(&bm), Some(&fsm), Some(&fbm)),
            (1e-5, NormAct::Gelu),
        );
        assert_slice_close(&f32s(&mix), &w, 2e-3, 0.0, "adagn mix");
    }
    let [gx, gg, gb, gfs, gfb] = raw.each_ref().map(|t| to_gt(&ctx, t, DType::F32));
    let [rx, rg, rb, rfs, rfb] = raw.each_ref().map(f32s);
    let gy = gx
        .group_norm_film_act(4, Some(&gg), Some(&gb), Some(&gfs), Some(&gfb), 1e-5, AdagnAct::Gelu)
        .unwrap();
    assert_slice_close(
        &gy.to_vec().unwrap(),
        &cpu_adagn(
            &rx,
            [2, 16, 8, 8],
            4,
            (Some(&rg), Some(&rb), Some(&rfs), Some(&rfb)),
            (1e-5, NormAct::Gelu),
        ),
        1e-5,
        0.0,
        "gt adagn",
    );

    // Constant, extreme scale, NaN, zero-dim, grad-guard, ForwardPlans, replay determinism.
    for &(sh @ [b, c, h, w], gr) in &[([1, 8, 4, 4], 2), ([1, 16, 40, 40], 2)] {
        let (g, bt, fs, fb) = (
            full_on([c], 1.5, DType::F32, dev),
            full_on([c], -0.25, DType::F32, dev),
            full_on([b, c], 0.5, DType::F32, dev),
            full_on([b, c], 0.75, DType::F32, dev),
        );
        let exp = act_f64(-0.25 * 1.5 + 0.75, NormAct::Silu) as f32;
        for &val in &[0.0f32, 1e6] {
            let y = with_no_grad(|| {
                gn_fa(
                    &full_on([b, c, h, w], val, DType::F32, dev),
                    gr,
                    Some((&g, &bt)),
                    Some((&fs, &fb)),
                    1e-5,
                    NormAct::Silu,
                )
                .unwrap()
            });
            assert!(f32s(&y).iter().all(|&v| (v - exp).abs() <= 1e-5));
        }
        let base = f32s(&randn(&sh, 601));
        for &sc in &[1e20f32, 1e-20f32] {
            let xv: Vec<f32> = base.iter().map(|&v| v * sc).collect();
            let w = cpu_adagn(&xv, sh, gr, (None, None, None, None), (0.0, NormAct::None));
            let y = with_no_grad(|| {
                gn_fa(&gpu_vec(xv, sh, dev, DType::F32), gr, None, None, 0.0, NormAct::None).unwrap()
            });
            assert_slice_close(&f32s(&y), &w, 1e-4, 0.0, "adagn scale");
        }
        let mut nv = f32s(&randn(&sh, 602));
        nv[3] = f32::NAN;
        let wn =
            Tensor::from_vec(cpu_adagn(&nv, sh, gr, (None, None, None, None), (1e-5, NormAct::Gelu)), sh)
                .unwrap();
        let yn = with_no_grad(|| {
            gn_fa(&gpu_vec(nv, sh, dev, DType::F32), gr, None, None, 1e-5, NormAct::Gelu).unwrap()
        });
        assert_nan_pattern_matches(&yn, &wn, 1e-5, 1e-5, "adagn nan");
    }
    assert_eq!(
        with_no_grad(
            || gn_fa(&zeros_on([0, 8, 4, 4], DType::F32, dev), 2, None, None, 1e-5, NormAct::Silu).unwrap()
        )
        .dims(),
        &[0, 8, 4, 4]
    );
    assert!(matches!(
        gn_fa(
            &randn(&[1, 8, 4, 4], 603).to_device(dev).unwrap().requires_grad_(),
            2,
            None,
            None,
            1e-5,
            NormAct::Silu
        ),
        Err(Error::InvalidArgument { .. })
    ));

    let [g, bt, fs, fb] = [(&[16][..], 610), (&[16], 611), (&[1, 16], 612), (&[1, 16], 613)]
        .map(|(s, sd)| to_dev(&randn(s, sd), dev, DType::F32));
    let mut step = 0u64;
    assert_plan_replays(
        0xAD46_0001,
        &[g.clone(), bt.clone(), fs.clone(), fb.clone()],
        || {
            step += 1;
            to_dev(&randn(&[1, 16, 16, 16], 700 + step), dev, DType::F32)
        },
        |i| gn_fa(i, 4, Some((&g, &bt)), Some((&fs, &fb)), 1e-5, NormAct::Silu),
        "adagn plan",
    );
    let xr = to_dev(&randn(&[1, 16, 16, 16], 801), dev, DType::F32);
    assert_deterministic(16, "adagn det", || {
        f32_bits(&with_no_grad(|| gn_fa(&xr, 4, Some((&g, &bt)), None, 1e-5, NormAct::Silu).unwrap()))
    });
    assert_registered(&ctx, "adagn_act");
}

#[test]
fn qk_rmsnorm_rope2d_parity_edges_plan_and_guards() {
    let _lk = TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let Some((dev, ctx)) = private_dev_with_buffers(7) else { return };
    let dts: &[(DType, f32)] =
        if ctx.caps().shader_f16 { &[(DType::F32, 1e-5), (DType::F16, 2e-3)] } else { &[(DType::F32, 1e-5)] };
    let cases = [
        (2, 2, 3, 5, 4, 8, 8),
        (1, 3, 1, 1, 16, 4, 4),
        (2, 4, 12, 40, 48, 24, 80),
        (1, 4, 24, 24, 64, 24, 80),
        (1, 4, 6, 20, 128, 16, 32),
        (1, 2, 5, 6, 320, 8, 8),
    ];

    for (ci, &(b, h, gh, gw, hd, mh, mw)) in cases.iter().enumerate() {
        let (x32, x16) =
            (randn(&[b, h, gh * gw, hd], 1000 + ci as u64), bounded(&[b, h, gh * gw, hd], 1500 + ci as u64));
        let (wc, rope) = (
            Tensor::randn([hd], 1.0, 0.15, &mut Rng::seed(2000 + ci as u64)),
            RoPE2d::new(hd, mh, mw).unwrap(),
        );
        for &(dt, tol) in dts {
            let xc = if dt == DType::F16 { &x16 } else { &x32 };
            let (xr, wr) = (rounded(xc, dt), rounded(&wc, dt));
            for has_w in [true, false] {
                if ci >= 3 && !has_w {
                    continue;
                }
                let (xg, wg, tdt) = (
                    to_dev(xc, dev, dt),
                    has_w.then(|| to_dev(&wc, dev, dt)),
                    if dt == DType::F16 && ci % 2 == 1 { DType::F16 } else { DType::F32 },
                );
                let tab = |t: &Tensor, sz| {
                    to_dev(&if ci % 2 == 0 { t.clone() } else { t.narrow(0, 0, sz).unwrap() }, dev, tdt)
                };
                let ([ch, sh], [cw, sw]) = (
                    [&rope.cos_h, &rope.sin_h].map(|t| tab(t, gh)),
                    [&rope.cos_w, &rope.sin_w].map(|t| tab(t, gw)),
                );
                let got = assert_ops(&ctx, &["qk_rmsnorm_rope2d"], "qkr", || {
                    with_no_grad(|| {
                        qk_rmsnorm_rope2d(&xg, wg.as_ref(), &ch, &sh, &cw, &sw, gh, gw, 1e-6).unwrap()
                    })
                });
                let rref = if tdt == DType::F16 {
                    quant_rope(&rope, hd, mh, mw)
                } else {
                    RoPE2d::new(hd, mh, mw).unwrap()
                };
                assert_slice_close(
                    &f32s(&got),
                    &f32s(&cpu_qkr(&xr, has_w.then(|| wr.clone()), &rref, (hd, gh, gw))),
                    tol,
                    0.0,
                    "qkr",
                );
            }
        }
    }

    // Non-contiguous transpose, mixed F32x/F16w+tables, GpuTensor API.
    let (xb, wc, rope, mut rg) = (
        randn(&[2, 15, 4, 48], 3001),
        randn(&[48], 3002),
        RoPE2d::new(48, 3, 5).unwrap(),
        RoPE2d::new(48, 3, 5).unwrap(),
    );
    rg.to_device(dev).unwrap();
    let xbh = xb.transpose(1, 2).unwrap();
    let want = cpu_qkr(&xbh, Some(wc.clone()), &rope, (48, 3, 5));
    let gnc = with_no_grad(|| {
        apply_qkr(
            &to_dev(&xb, dev, DType::F32).transpose(1, 2).unwrap(),
            Some(&to_dev(&wc, dev, DType::F32)),
            &rg,
            (3, 5, 1e-6),
        )
        .unwrap()
    });
    assert_slice_close(&f32s(&gnc), &f32s(&want), 1e-5, 0.0, "qkr nc");
    if ctx.caps().shader_f16 {
        let [wg, ch, sh, cw, sw] =
            [&wc, &rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w].map(|t| to_dev(t, dev, DType::F16));
        let gm = with_no_grad(|| {
            qk_rmsnorm_rope2d(
                &to_dev(&xbh.contiguous().unwrap(), dev, DType::F32),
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
        assert_eq!(gm.dtype(), DType::F32);
        assert_slice_close(
            &f32s(&gm),
            &f32s(&cpu_qkr(&xbh, Some(quant_f16(&wc)), &quant_rope(&rope, 48, 3, 5), (48, 3, 5))),
            1e-5,
            0.0,
            "qkr mix",
        );
    }
    let [gx, gw, gch, gsh, gcw, gsw] =
        [&xbh.contiguous().unwrap(), &wc, &rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w]
            .map(|t| to_gt(&ctx, t, DType::F32));
    assert_slice_close(
        &gx.qk_rmsnorm_rope2d(Some(&gw), &gch, &gsh, &gcw, &gsw, 3, 5, 1e-6).unwrap().to_vec().unwrap(),
        &f32s(&want),
        1e-5,
        0.0,
        "gt qkr",
    );

    // Extreme scales, zeros, NaN, zero-dim, grad-guard, ForwardPlans.
    for &(hd, gh, gw) in &[(48usize, 2usize, 4usize), (320, 2, 2)] {
        let (t, rp, mut rpg) = (gh * gw, RoPE2d::new(hd, gh, gw).unwrap(), RoPE2d::new(hd, gh, gw).unwrap());
        rpg.to_device(dev).unwrap();
        let (mut rng, scs) = (Rng::seed(4000 + hd as u64), [1.0f32, 1e20, 1e-20, 1.0]);
        let mut xv = vec![0.0f32; t * hd];
        for r in 0..t {
            (0..hd).for_each(|d| xv[r * hd + d] = (rng.next_f32() * 2.0 - 1.0) * scs[r % 4]);
        }
        let (mut refv, q) = (vec![0.0f32; t * hd], hd / 4);
        let [ch, sh, cw, sw] = [&rp.cos_h, &rp.sin_h, &rp.cos_w, &rp.sin_w].map(f32s);
        for (row, (inp, out)) in xv.chunks_exact(hd).zip(refv.chunks_exact_mut(hd)).enumerate() {
            let rms = (inp.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hd as f64).sqrt();
            for (off, co, cs, sn) in [(0, row / gw, &ch, &sh), (2 * q, row % gw, &cw, &sw)] {
                for j in 0..q {
                    let ((a, b), (c, s)) = (
                        (inp[off + j] as f64 / rms, inp[off + j + q] as f64 / rms),
                        (cs[co * q + j] as f64, sn[co * q + j] as f64),
                    );
                    (out[off + j], out[off + j + q]) = ((a * c - b * s) as f32, (a * s + b * c) as f32);
                }
            }
        }
        assert_slice_close(
            &f32s(&with_no_grad(|| {
                apply_qkr(&gpu_vec(xv, [1, 1, t, hd], dev, DType::F32), None, &rpg, (gh, gw, 0.0)).unwrap()
            })),
            &refv,
            1e-5,
            0.0,
            "qkr scale",
        );
        assert_all_zero(
            &with_no_grad(|| {
                apply_qkr(&zeros_on([1, 2, t, hd], DType::F32, dev), None, &rpg, (gh, gw, 1e-6)).unwrap()
            }),
            "qkr zero",
        );
    }

    let (r32, mut rg32) = (RoPE2d::new(32, 2, 2).unwrap(), RoPE2d::new(32, 2, 2).unwrap());
    rg32.to_device(dev).unwrap();
    let mut nv = f32s(&randn(&[1, 1, 4, 32], 4100));
    nv[5] = f32::NAN;
    let xn = Tensor::from_vec(nv, [1, 1, 4, 32]).unwrap();
    assert_nan_pattern_matches(
        &with_no_grad(|| apply_qkr(&xn.to_device(dev).unwrap(), None, &rg32, (2, 2, 1e-6)).unwrap()),
        &cpu_qkr(&xn, None, &r32, (32, 2, 2)),
        1e-5,
        1e-5,
        "qkr nan",
    );
    assert_eq!(
        with_no_grad(
            || apply_qkr(&zeros_on([0, 4, 4, 32], DType::F32, dev), None, &rg32, (2, 2, 1e-6)).unwrap()
        )
        .dims(),
        &[0, 4, 4, 32]
    );
    assert!(matches!(
        apply_qkr(
            &randn(&[1, 2, 4, 32], 4101).to_device(dev).unwrap().requires_grad_(),
            None,
            &rg32,
            (2, 2, 1e-6)
        ),
        Err(Error::InvalidArgument { .. })
    ));

    let mut rp = RoPE2d::new(64, 8, 8).unwrap();
    rp.to_device(dev).unwrap();
    let (wp, mut step) = (to_dev(&randn(&[64], 4200), dev, DType::F32), 0u64);
    assert_plan_replays(
        0x524F_5045,
        &[wp.clone(), rp.cos_h.clone(), rp.sin_h.clone(), rp.cos_w.clone(), rp.sin_w.clone()],
        || {
            step += 1;
            to_dev(&randn(&[1, 4, 64, 64], 4300 + step), dev, DType::F32)
        },
        |i| apply_qkr(i, Some(&wp), &rp, (8, 8, 1e-6)),
        "qkr plan",
    );
    assert_registered(&ctx, "qk_rmsnorm_rope2d");
}
