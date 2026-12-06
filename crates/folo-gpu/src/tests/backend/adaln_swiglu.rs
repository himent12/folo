//! Fused GPU `LayerNorm + AdaLN` and `SwiGLU` / `SwiGLU-split` parity, F16/AMP, zero-copy strided
//! views, selective grads, edge cases, dispatch traces, and `ForwardPlans::run_many` tests against CPU.

use folo_core::{DType, Tensor};

use super::fixtures::{assert_close_t, check, dev, f16_round, force_no_subgroups, randn};
use crate::ForwardPlans;
use crate::tests::{alloc_private_dev, trace_with};

#[test]
fn layer_norm_adaln_matches_cpu_all_paths() {
    let dev = dev!();
    // Covers VEC4 cached, scalar cached, uncached (D > 4096 with VEC4 and D > 1024 scalar),
    // split-K over sequence S (S >= 256), rank-2 [B, D], and rank-4 [B, H, W, D].
    let cases: &[(&[usize], &str)] = &[
        (&[2, 16, 32], "vec4 cached"),
        (&[2, 12, 19], "scalar cached"),
        (&[1, 2, 4128], "vec4 uncached"),
        (&[1, 2, 1029], "scalar uncached"),
        (&[2, 320, 64], "split-k vec4 s=320"),
        (&[2, 270, 17], "split-k scalar s=270"),
        (&[4, 32], "rank2 vec4"),
        (&[2, 4, 4, 24], "rank4 vec4"),
    ];
    for (idx, &(shape, label)) in cases.iter().enumerate() {
        let (b, d) = (shape[0], *shape.last().unwrap());
        let x = randn(shape, 5000 + idx as u64 * 5);
        let w = randn(&[d], 5001 + idx as u64 * 5).add_scalar(1.0).unwrap();
        let bi = randn(&[d], 5002 + idx as u64 * 5);
        let sc = randn(&[b, d], 5003 + idx as u64 * 5).mul_scalar(0.3).unwrap();
        let sh = randn(&[b, d], 5004 + idx as u64 * 5).mul_scalar(0.3).unwrap();
        let big = shape.iter().product::<usize>() >= 8192;
        let tol = if big { 3e-3 } else { 3e-4 };
        for portable in [false, true] {
            if big && portable {
                continue;
            }
            let _fg = force_no_subgroups(portable);
            let tag_na = format!("ln_adaln non-affine {label} p={portable}");
            check(dev, &[x.clone(), sc.clone(), sh.clone()], tol, 4e-4, &tag_na, |v| {
                v[0].layer_norm_adaln(None, None, Some(&v[1]), Some(&v[2]), 1e-5)
            });
            let tag_af = format!("ln_adaln affine {label} p={portable}");
            check(
                dev,
                &[x.clone(), w.clone(), bi.clone(), sc.clone(), sh.clone()],
                tol,
                4e-4,
                &tag_af,
                |v| v[0].layer_norm_adaln(Some(&v[1]), Some(&v[2]), Some(&v[3]), Some(&v[4]), 1e-5),
            );
        }
    }

    // Strided narrow AdaLNZero [B, 6*D] -> [B, 1, D], unaligned narrow fallback, transposed [D, B].t(),
    // and optional scale-only / shift-only subsets.
    let (x, w, b) =
        (randn(&[3, 8, 16], 5201), randn(&[16], 5202).add_scalar(1.0).unwrap(), randn(&[16], 5203));
    let proj6 = randn(&[3, 96], 5204).mul_scalar(0.25).unwrap();
    let unaligned = randn(&[3, 24], 5205).mul_scalar(0.25).unwrap();
    let sc_t = randn(&[16, 3], 5206).mul_scalar(0.25).unwrap();

    check(dev, &[x.clone(), proj6.clone()], 3e-4, 4e-4, "ln_adaln narrow [B,6D]->[B,1,D]", |v| {
        let sh = v[1].narrow(1, 0, 16)?.reshape([3, 1, 16])?;
        let sc = v[1].narrow(1, 16, 16)?.reshape([3, 1, 16])?;
        v[0].layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5)
    });
    check(
        dev,
        &[x.clone(), w.clone(), b.clone(), unaligned.clone()],
        3e-4,
        4e-4,
        "ln_adaln unaligned narrow",
        |v| {
            let sc = v[3].narrow(1, 1, 16)?;
            let sh = v[3].narrow(1, 3, 16)?;
            v[0].layer_norm_adaln(Some(&v[1]), Some(&v[2]), Some(&sc), Some(&sh), 1e-5)
        },
    );
    check(dev, &[x.clone(), sc_t.clone()], 3e-4, 4e-4, "ln_adaln transposed sc-only", |v| {
        let sc = v[1].transpose(0, 1)?;
        v[0].layer_norm_adaln(None, None, Some(&sc), None, 1e-5)
    });
    check(dev, &[x.clone(), w.clone(), proj6.clone()], 3e-4, 4e-4, "ln_adaln sh-only", |v| {
        let sh = v[2].narrow(1, 32, 16)?;
        v[0].layer_norm_adaln(Some(&v[1]), None, None, Some(&sh), 1e-5)
    });
}

#[test]
fn swiglu_matches_cpu_all_paths() {
    let dev = dev!();
    let cases: &[(&[usize], &str)] =
        &[(&[2, 16, 32], "vec4"), (&[2, 7, 19], "scalar"), (&[3, 12], "2d vec4"), (&[5, 7], "2d scalar")];
    for (idx, &(shape, label)) in cases.iter().enumerate() {
        let g = randn(shape, 5300 + idx as u64 * 3);
        let u = randn(shape, 5301 + idx as u64 * 3);
        check(dev, &[g.clone(), u.clone()], 2e-4, 3e-4, &format!("swiglu flat {label}"), |v| {
            v[0].swiglu(&v[1])
        });
        let mut p_shape = shape.to_vec();
        *p_shape.last_mut().unwrap() *= 2;
        let proj = randn(&p_shape, 5302 + idx as u64 * 3);
        let h = *shape.last().unwrap();
        let last = shape.len() - 1;
        check(dev, std::slice::from_ref(&proj), 2e-4, 3e-4, &format!("swiglu_split {label}"), |v| {
            v[0].swiglu_split()
        });
        check(dev, std::slice::from_ref(&proj), 2e-4, 3e-4, &format!("swiglu narrow {label}"), |v| {
            let gv = v[0].narrow(last, 0, h)?;
            let uv = v[0].narrow(last, h, h)?;
            gv.swiglu(&uv)
        });
    }
    // Unaligned narrow slice + transposed non-contiguous fallback.
    let wide = randn(&[2, 6, 21], 5350);
    check(dev, &[wide], 2e-4, 3e-4, "swiglu unaligned narrow", |v| {
        let gv = v[0].narrow(2, 1, 8)?;
        let uv = v[0].narrow(2, 10, 8)?;
        gv.swiglu(&uv)
    });
    let (gt, ut) = (randn(&[4, 3, 8], 5351), randn(&[4, 3, 8], 5352));
    check(dev, &[gt, ut], 2e-4, 3e-4, "swiglu transposed", |v| {
        v[0].transpose(0, 1)?.swiglu(&v[1].transpose(0, 1)?)
    });
}

#[test]
fn adaln_and_swiglu_selective_grads_f16_traces_and_plans() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    // 1. Selective requires_grad subsets for layer_norm_adaln (covers ac1 MODE=0/1, mod/wb MODE=1/2/3).
    let (x, w, b, sc, sh, go) = (
        randn(&[2, 12, 16], 5401),
        randn(&[16], 5402).add_scalar(1.0).unwrap(),
        randn(&[16], 5403),
        randn(&[2, 16], 5404).mul_scalar(0.3).unwrap(),
        randn(&[2, 16], 5405).mul_scalar(0.3).unwrap(),
        randn(&[2, 12, 16], 5406),
    );
    for need in [
        [false, true, false, true, false],
        [false, false, true, false, true],
        [true, false, false, true, false],
        [true, false, false, false, true],
        [true, true, true, false, false],
        [true, false, false, false, false],
    ] {
        let run = |d: folo_core::Device| {
            let mut ts = [
                x.to_device(d).unwrap().detach(),
                w.to_device(d).unwrap().detach(),
                b.to_device(d).unwrap().detach(),
                sc.to_device(d).unwrap().detach(),
                sh.to_device(d).unwrap().detach(),
            ];
            for (t, &req) in ts.iter_mut().zip(&need) {
                if req {
                    *t = t.clone().requires_grad_();
                }
            }
            let y =
                ts[0].layer_norm_adaln(Some(&ts[1]), Some(&ts[2]), Some(&ts[3]), Some(&ts[4]), 1e-5).unwrap();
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
                assert_close_t(g, c, 3e-4, 4e-4, &format!("ln_adaln sel {need:?} idx={i}"));
            }
        }
    }

    // Selective requires_grad for swiglu (MODE=1, MODE=2, MODE=3).
    let (sg, su, sgo) = (randn(&[2, 8, 16], 5410), randn(&[2, 8, 16], 5411), randn(&[2, 8, 16], 5412));
    for (req_g, req_u) in [(true, false), (false, true), (true, true)] {
        let run = |d: folo_core::Device| {
            let mut g = sg.to_device(d).unwrap().detach();
            let mut u = su.to_device(d).unwrap().detach();
            if req_g {
                g = g.requires_grad_();
            }
            if req_u {
                u = u.requires_grad_();
            }
            let y = g.swiglu(&u).unwrap();
            let gr = y.backward_with(&sgo.to_device(d).unwrap()).unwrap();
            (gr.get(&g).cloned(), gr.get(&u).cloned())
        };
        let ((cg, cu), (gg, gu)) = (run(folo_core::Device::Cpu), run(dev));
        if let (Some(a), Some(b)) = (gg, cg) {
            assert_close_t(&a, &b, 2e-4, 3e-4, "swiglu sel dgate");
        }
        if let (Some(a), Some(b)) = (gu, cu) {
            assert_close_t(&a, &b, 2e-4, 3e-4, "swiglu sel dup");
        }
    }

    // 2. Empty batch B=0 and empty seq S=0 / H=0 (F32 & F16).
    let dtypes: &[DType] =
        if folo_core::backend::computes_f16(dev) { &[DType::F32, DType::F16] } else { &[DType::F32] };
    for &dt in dtypes {
        let lift =
            |t: &Tensor, d: DType| t.to_device(dev).unwrap().to_dtype(d).unwrap().detach().requires_grad_();
        for (xs, ms) in [([0, 4, 8], [0, 8]), ([2, 0, 8], [2, 8])] {
            let (xe, we, be, sce, she) = (
                lift(&Tensor::zeros(xs), dt),
                lift(&Tensor::ones([8]), DType::F32),
                lift(&Tensor::zeros([8]), DType::F32),
                lift(&Tensor::zeros(ms), dt),
                lift(&Tensor::zeros(ms), DType::F32),
            );
            let y = xe.layer_norm_adaln(Some(&we), Some(&be), Some(&sce), Some(&she), 1e-5).unwrap();
            assert_eq!((y.dims(), y.dtype()), (&xs[..], dt));
            let gr =
                y.backward_with(&Tensor::zeros(xs).to_device(dev).unwrap().to_dtype(dt).unwrap()).unwrap();
            assert_eq!(gr.get(&xe).unwrap().dims(), &xs[..]);
            assert_eq!(gr.get(&we).unwrap().to_vec::<f32>().unwrap(), vec![0.0; 8]);
            assert_eq!(gr.get(&be).unwrap().to_vec::<f32>().unwrap(), vec![0.0; 8]);
            assert_eq!(
                gr.get(&sce).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap(),
                vec![0.0; ms[0] * 8]
            );
            assert_eq!(gr.get(&she).unwrap().to_vec::<f32>().unwrap(), vec![0.0; ms[0] * 8]);
        }
        for (ps, os) in [([0, 4, 16], [0, 4, 8]), ([2, 4, 0], [2, 4, 0])] {
            let pe = lift(&Tensor::zeros(ps), dt);
            let ye = pe.swiglu_split().unwrap();
            assert_eq!((ye.dims(), ye.dtype()), (&os[..], dt));
            let gr =
                ye.backward_with(&Tensor::zeros(os).to_device(dev).unwrap().to_dtype(dt).unwrap()).unwrap();
            assert_eq!((gr.get(&pe).unwrap().dims(), gr.get(&pe).unwrap().dtype()), (&ps[..], dt));
        }
    }

    // 3. F16 pure + mixed AMP parity, F32 upstream grad seed on F16 output, F16 overflow/NaN guard, and traces.
    if folo_core::backend::computes_f16(dev) {
        let lift =
            |t: &Tensor, dt: DType| t.to_device(dev).unwrap().to_dtype(dt).unwrap().detach().requires_grad_();
        let xr = f16_round(&randn(&[2, 16, 32], 5501));
        let wr = randn(&[32], 5502).add_scalar(1.0).unwrap();
        let br = randn(&[32], 5503);
        let scr = f16_round(&randn(&[2, 32], 5504).mul_scalar(0.25).unwrap());
        let shr = f16_round(&randn(&[2, 32], 5505).mul_scalar(0.25).unwrap());
        let gor = f16_round(&randn(&[2, 16, 32], 5506));

        for param_dt in [DType::F32, DType::F16] {
            let (xc, wc, bc, scc, shc) = (
                xr.detach().requires_grad_(),
                wr.detach().requires_grad_(),
                br.detach().requires_grad_(),
                scr.detach().requires_grad_(),
                shr.detach().requires_grad_(),
            );
            let yc = xc.layer_norm_adaln(Some(&wc), Some(&bc), Some(&scc), Some(&shc), 1e-5).unwrap();
            let gc = yc.backward_with(&gor).unwrap();

            let (xg, wg, bg, scg, shg) = (
                lift(&xr, DType::F16),
                lift(&wr, param_dt),
                lift(&br, param_dt),
                lift(&scr, param_dt),
                lift(&shr, param_dt),
            );
            let yg = xg.layer_norm_adaln(Some(&wg), Some(&bg), Some(&scg), Some(&shg), 1e-5).unwrap();
            assert_eq!(yg.dtype(), DType::F16);
            assert_close_t(&yg.to_dtype(DType::F32).unwrap(), &yc, 3e-2, 2e-2, "f16 ln_adaln fwd");
            let gg = yg.backward_with(&gor.to_device(dev).unwrap().to_dtype(DType::F16).unwrap()).unwrap();
            assert_eq!((gg.get(&xg).unwrap().dtype(), gg.get(&scg).unwrap().dtype()), (DType::F16, param_dt));
            assert_close_t(
                &gg.get(&xg).unwrap().to_dtype(DType::F32).unwrap(),
                gc.get(&xc).unwrap(),
                6e-2,
                3e-2,
                "f16 ln_adaln dx",
            );
            assert_close_t(
                &gg.get(&wg).unwrap().to_dtype(DType::F32).unwrap(),
                gc.get(&wc).unwrap(),
                8e-2,
                3e-2,
                "f16 ln_adaln dw",
            );
            assert_close_t(
                &gg.get(&scg).unwrap().to_dtype(DType::F32).unwrap(),
                gc.get(&scc).unwrap(),
                8e-2,
                3e-2,
                "f16 ln_adaln dsc",
            );
            assert_close_t(
                &gg.get(&shg).unwrap().to_dtype(DType::F32).unwrap(),
                gc.get(&shc).unwrap(),
                8e-2,
                3e-2,
                "f16 ln_adaln dsh",
            );
        }

        // F16 swiglu_split & swiglu parity.
        let pr = f16_round(&randn(&[2, 16, 64], 5510));
        let pc = pr.detach().requires_grad_();
        let yc_sw = pc.swiglu_split().unwrap();
        let gc_sw = yc_sw.backward_with(&gor).unwrap();
        let pg = lift(&pr, DType::F16);
        let yg_sw = pg.swiglu_split().unwrap();
        assert_eq!(yg_sw.dtype(), DType::F16);
        assert_close_t(&yg_sw.to_dtype(DType::F32).unwrap(), &yc_sw, 2e-2, 2e-2, "f16 swiglu_split fwd");
        let gg_sw = yg_sw.backward_with(&gor.to_device(dev).unwrap().to_dtype(DType::F16).unwrap()).unwrap();
        assert_close_t(
            &gg_sw.get(&pg).unwrap().to_dtype(DType::F32).unwrap(),
            gc_sw.get(&pc).unwrap(),
            4e-2,
            3e-2,
            "f16 swiglu_split bwd",
        );

        // F32 upstream grad seed (> F16 max) on F16 output falls back cleanly without overflow.
        let (x_s, sh_s) = (
            lift(&f16_round(&randn(&[2, 4, 8], 5520)), DType::F16),
            lift(&Tensor::zeros([2, 8]), DType::F32),
        );
        let seed = Tensor::full([2, 4, 8], 70_000.0f32).to_device(dev).unwrap();
        let gr_s =
            x_s.layer_norm_adaln(None, None, None, Some(&sh_s), 1e-5).unwrap().backward_with(&seed).unwrap();
        assert!(
            gr_s.get(&sh_s).unwrap().to_vec::<f32>().unwrap().iter().all(|v| (v - 280_000.0).abs() < 1e2)
        );

        // F16 overflow (65520 -> +Inf, 65519 -> 65504) and NaN preservation on AdaLN + SwiGLU.
        let x_ov = Tensor::ones([1, 2, 4]).to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
        let sh_ov = Tensor::from_slice(&[65_520.0f32, 65_519.0, f32::NAN, 1.0], [1, 4])
            .unwrap()
            .to_device(dev)
            .unwrap();
        let y_ov = x_ov
            .layer_norm_adaln(None, None, None, Some(&sh_ov), 1.0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            y_ov[0] == f32::INFINITY
                && (y_ov[1] - 65_504.0).abs() < 1.0
                && y_ov[2].is_nan()
                && (y_ov[3] - 1.0).abs() < 1e-2,
            "{y_ov:?}"
        );

        // 20 * 3276 = 65520 -> +Inf; silu(10) * 6552 ~= 65517 in [65504, 65520) -> clamped to 65504.
        let g_ov = Tensor::from_slice(&[20.0f32, 10.0, f32::NAN, 2.0], [4])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let u_ov = Tensor::from_slice(&[3_276.0f32, 6_552.0, 1.0, 2.0], [4])
            .unwrap()
            .to_device(dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let ys_ov = g_ov.swiglu(&u_ov).unwrap().to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        assert!(
            ys_ov[0] == f32::INFINITY
                && (ys_ov[1] - 65_504.0).abs() < 1.0
                && ys_ov[2].is_nan()
                && ys_ov[3].is_finite(),
            "{ys_ov:?}"
        );

        // Dispatch traces: zero casts, zero copy_strided/move for strided AdaLNZero & SwiGLU!
        let x_tr = lift(&xr, DType::F16);
        let proj6_f16 = lift(&randn(&[2, 192], 5530), DType::F16);
        let proj6_f32 = lift(&randn(&[2, 192], 5531), DType::F32);
        let sw_proj = lift(&pr, DType::F16);
        let g_tr = x_tr.detach();

        let (_, adaln_fwd_ops) = trace_with(&ctx, || {
            let sh = proj6_f16.narrow(1, 0, 32).unwrap().reshape([2, 1, 32]).unwrap();
            let sc = proj6_f16.narrow(1, 32, 32).unwrap().reshape([2, 1, 32]).unwrap();
            x_tr.detach().layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5).unwrap()
        });
        assert_eq!(adaln_fwd_ops, vec!["norm_adaln_fwd"]);

        // Non-affine DiT AdaLN backward with F32 modulation params emits ONLY 3 dispatches (0 casts, 0 moves)!
        let (_, adaln_bwd_ops) = trace_with(&ctx, || {
            let sh = proj6_f32.narrow(1, 0, 32).unwrap().reshape([2, 1, 32]).unwrap();
            let sc = proj6_f32.narrow(1, 32, 32).unwrap().reshape([2, 1, 32]).unwrap();
            x_tr.layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5)
                .unwrap()
                .backward_with(&g_tr)
                .unwrap()
        });
        assert_eq!(adaln_bwd_ops[..3], ["norm_adaln_fwd", "norm_adaln_bwd_dx", "norm_adaln_bwd_ac"]);
        assert!(
            !adaln_bwd_ops.iter().any(|op| op.starts_with("cast")),
            "unexpected cast in mixed-AMP AdaLN backward trace: {adaln_bwd_ops:?}"
        );

        let (_, sw_split_ops) =
            trace_with(&ctx, || sw_proj.swiglu_split().unwrap().backward_with(&g_tr).unwrap());
        assert_eq!(sw_split_ops, vec!["swiglu_split_fwd", "swiglu_split_bwd"]);

        let (_, sw_narrow_fwd_ops) = trace_with(&ctx, || {
            let g = sw_proj.detach().narrow(2, 0, 32).unwrap();
            let u = sw_proj.detach().narrow(2, 32, 32).unwrap();
            g.swiglu(&u).unwrap()
        });
        assert_eq!(sw_narrow_fwd_ops, vec!["swiglu_fwd"]);
    }

    // 4. ForwardPlans::run_many replay with strided AdaLNZero slices + SwiGLU-split (zero refusals, bit-identical).
    let _ng = folo_core::no_grad();
    let x_p = randn(&[2, 16, 32], 5601).to_device(dev).unwrap();
    let proj6_p = randn(&[2, 192], 5602).to_device(dev).unwrap();
    let gate_up_p = randn(&[2, 16, 64], 5603).to_device(dev).unwrap();
    let plans = ForwardPlans::new();
    plans.set_enabled(true);
    let mut outputs = Vec::new();
    for _ in 0..4 {
        let out: Vec<Tensor> = plans
            .run_many(&[1], &[&x_p, &proj6_p, &gate_up_p], &|_| {}, |ins| -> folo_core::Result<Vec<Tensor>> {
                let sh = ins[1].narrow(1, 0, 32)?.reshape([2, 1, 32])?;
                let sc = ins[1].narrow(1, 32, 32)?.reshape([2, 1, 32])?;
                let y0 = ins[0].layer_norm_adaln(None, None, Some(&sc), Some(&sh), 1e-5)?;
                let y1 = ins[2].swiglu_split()?;
                Ok(vec![y0, y1])
            })
            .unwrap();
        outputs.push((out[0].to_vec::<f32>().unwrap(), out[1].to_vec::<f32>().unwrap()));
    }
    assert!(plans.replays() >= 2, "expected ForwardPlans replays, refusal={:?}", plans.refusal());
    assert_eq!(outputs[0], outputs[3], "ForwardPlans replay must be bit-identical");

    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
