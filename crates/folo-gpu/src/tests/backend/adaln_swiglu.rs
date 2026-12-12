//! Fused GPU `LayerNorm + AdaLN` and `SwiGLU` / `SwiGLU-split` parity, F16/AMP, zero-copy strided
//! views, selective grads, edge cases, dispatch traces, and `ForwardPlans::run_many` tests against CPU.

use folo_core::{DType, Tensor};

use super::fixtures::{
    assert_close_t, check, check_plans_replay_many, check_selective_grads, dev, f16_dtypes, f16_round,
    force_no_subgroups, lift, randn, to_dev,
};
use crate::tests::{alloc_private_dev, f32_v, trace_with};

#[test]
fn layer_norm_adaln_matches_cpu_all_paths() {
    let dev = dev!();
    let cases: &[(&[usize], &str)] = &[
        (&[2, 16, 32], "vec4 cached"),
        (&[2, 12, 19], "scalar cached"),
        (&[1, 2, 4128], "vec4 uncached"),
        (&[1, 2, 1029], "scalar uncached"),
        (&[2, 320, 64], "split-k vec4"),
        (&[2, 270, 17], "split-k scalar"),
        (&[4, 32], "rank2 vec4"),
        (&[2, 4, 4, 24], "rank4 vec4"),
    ];
    for (idx, &(shape, label)) in cases.iter().enumerate() {
        let (b, d, s) = (shape[0], *shape.last().unwrap(), 5000 + idx as u64 * 5);
        let (x, w, bi, sc, sh) = (
            randn(shape, s),
            randn(&[d], s + 1).add_scalar(1.0).unwrap(),
            randn(&[d], s + 2),
            randn(&[b, d], s + 3).mul_scalar(0.3).unwrap(),
            randn(&[b, d], s + 4).mul_scalar(0.3).unwrap(),
        );
        let big = shape.iter().product::<usize>() >= 8192;
        let tol = if big { 3e-3 } else { 3e-4 };
        for portable in [false, true] {
            if big && portable {
                continue;
            }
            let _fg = force_no_subgroups(portable);
            check(
                dev,
                &[x.clone(), sc.clone(), sh.clone()],
                tol,
                4e-4,
                &format!("adaln na {label} p={portable}"),
                |v| v[0].layer_norm_adaln(None, None, Some(&v[1]), Some(&v[2]), 1e-5),
            );
            check(
                dev,
                &[x.clone(), w.clone(), bi.clone(), sc.clone(), sh.clone()],
                tol,
                4e-4,
                &format!("adaln af {label} p={portable}"),
                |v| v[0].layer_norm_adaln(Some(&v[1]), Some(&v[2]), Some(&v[3]), Some(&v[4]), 1e-5),
            );
        }
    }

    let (x, w, b) =
        (randn(&[3, 8, 16], 5201), randn(&[16], 5202).add_scalar(1.0).unwrap(), randn(&[16], 5203));
    let (proj6, unaligned, sc_t) = (
        randn(&[3, 96], 5204).mul_scalar(0.25).unwrap(),
        randn(&[3, 24], 5205).mul_scalar(0.25).unwrap(),
        randn(&[16, 3], 5206).mul_scalar(0.25).unwrap(),
    );
    check(dev, &[x.clone(), proj6.clone()], 3e-4, 4e-4, "adaln narrow [B,6D]", |v| {
        v[0].layer_norm_adaln(
            None,
            None,
            Some(&v[1].narrow(1, 16, 16)?.reshape([3, 1, 16])?),
            Some(&v[1].narrow(1, 0, 16)?.reshape([3, 1, 16])?),
            1e-5,
        )
    });
    check(dev, &[x.clone(), w.clone(), b, unaligned], 3e-4, 4e-4, "adaln unaligned narrow", |v| {
        v[0].layer_norm_adaln(
            Some(&v[1]),
            Some(&v[2]),
            Some(&v[3].narrow(1, 1, 16)?),
            Some(&v[3].narrow(1, 3, 16)?),
            1e-5,
        )
    });
    check(dev, &[x.clone(), sc_t], 3e-4, 4e-4, "adaln transposed sc-only", |v| {
        v[0].layer_norm_adaln(None, None, Some(&v[1].transpose(0, 1)?), None, 1e-5)
    });
    check(dev, &[x, w, proj6], 3e-4, 4e-4, "adaln sh-only", |v| {
        v[0].layer_norm_adaln(Some(&v[1]), None, None, Some(&v[2].narrow(1, 32, 16)?), 1e-5)
    });
}

#[test]
fn swiglu_matches_cpu_all_paths() {
    let dev = dev!();
    for (idx, &(shape, label)) in [
        (&[2usize, 16, 32][..], "vec4"),
        (&[2, 7, 19], "scalar"),
        (&[3, 12], "2d vec4"),
        (&[5, 7], "2d scalar"),
    ]
    .iter()
    .enumerate()
    {
        let (g, u) = (randn(shape, 5300 + idx as u64 * 3), randn(shape, 5301 + idx as u64 * 3));
        check(dev, &[g, u], 2e-4, 3e-4, &format!("swiglu flat {label}"), |v| v[0].swiglu(&v[1]));
        let mut p_shape = shape.to_vec();
        *p_shape.last_mut().unwrap() *= 2;
        let proj = randn(&p_shape, 5302 + idx as u64 * 3);
        let (h, last) = (*shape.last().unwrap(), shape.len() - 1);
        check(dev, std::slice::from_ref(&proj), 2e-4, 3e-4, &format!("swiglu_split {label}"), |v| {
            v[0].swiglu_split()
        });
        check(dev, &[proj], 2e-4, 3e-4, &format!("swiglu narrow {label}"), |v| {
            v[0].narrow(last, 0, h)?.swiglu(&v[0].narrow(last, h, h)?)
        });
    }
    check(dev, &[randn(&[2, 6, 21], 5350)], 2e-4, 3e-4, "swiglu unaligned", |v| {
        v[0].narrow(2, 1, 8)?.swiglu(&v[0].narrow(2, 10, 8)?)
    });
    check(dev, &[randn(&[4, 3, 8], 5351), randn(&[4, 3, 8], 5352)], 2e-4, 3e-4, "swiglu transposed", |v| {
        v[0].transpose(0, 1)?.swiglu(&v[1].transpose(0, 1)?)
    });
}

#[test]
fn adaln_and_swiglu_selective_grads_f16_traces_and_plans() {
    let Some((ctx, dev)) = alloc_private_dev() else { return };

    // 1. Selective requires_grad subsets for AdaLN and SwiGLU.
    let ins = [
        randn(&[2, 12, 16], 5401),
        randn(&[16], 5402).add_scalar(1.0).unwrap(),
        randn(&[16], 5403),
        randn(&[2, 16], 5404).mul_scalar(0.3).unwrap(),
        randn(&[2, 16], 5405).mul_scalar(0.3).unwrap(),
    ];
    let go = randn(&[2, 12, 16], 5406);
    for need in [
        [false, true, false, true, false],
        [false, false, true, false, true],
        [true, false, false, true, false],
        [true, false, false, false, true],
        [true, true, true, false, false],
        [true, false, false, false, false],
    ] {
        check_selective_grads(dev, &ins, &need, &go, 3e-4, 4e-4, &format!("adaln sel {need:?}"), |v| {
            v[0].layer_norm_adaln(Some(&v[1]), Some(&v[2]), Some(&v[3]), Some(&v[4]), 1e-5)
        });
    }
    let sw_ins = [randn(&[2, 8, 16], 5410), randn(&[2, 8, 16], 5411)];
    let sw_go = randn(&[2, 8, 16], 5412);
    for need in [[true, false], [false, true], [true, true]] {
        check_selective_grads(
            dev,
            &sw_ins,
            &need,
            &sw_go,
            2e-4,
            3e-4,
            &format!("swiglu sel {need:?}"),
            |v| v[0].swiglu(&v[1]),
        );
    }

    // 2. Empty batch B=0 and empty seq S=0 / H=0 (F32 & F16).
    for dt in f16_dtypes(dev) {
        for (xs, ms) in [([0, 4, 8], [0, 8]), ([2, 0, 8], [2, 8])] {
            let (xe, we, be, sce, she) = (
                lift(&Tensor::zeros(xs), dev, dt),
                lift(&Tensor::ones([8]), dev, DType::F32),
                lift(&Tensor::zeros([8]), dev, DType::F32),
                lift(&Tensor::zeros(ms), dev, dt),
                lift(&Tensor::zeros(ms), dev, DType::F32),
            );
            let y = xe.layer_norm_adaln(Some(&we), Some(&be), Some(&sce), Some(&she), 1e-5).unwrap();
            assert_eq!((y.dims(), y.dtype()), (&xs[..], dt));
            let gr = y.backward_with(&to_dev(&Tensor::zeros(xs), dev, dt)).unwrap();
            assert_eq!(
                (
                    gr.get(&xe).unwrap().dims(),
                    gr.get(&we).unwrap().to_vec::<f32>().unwrap(),
                    gr.get(&be).unwrap().to_vec::<f32>().unwrap()
                ),
                (&xs[..], vec![0.0; 8], vec![0.0; 8])
            );
            assert_eq!(
                (f32_v(gr.get(&sce).unwrap()), gr.get(&she).unwrap().to_vec::<f32>().unwrap()),
                (vec![0.0; ms[0] * 8], vec![0.0; ms[0] * 8])
            );
        }
        for (ps, os) in [([0, 4, 16], [0, 4, 8]), ([2, 4, 0], [2, 4, 0])] {
            let pe = lift(&Tensor::zeros(ps), dev, dt);
            let ye = pe.swiglu_split().unwrap();
            assert_eq!((ye.dims(), ye.dtype()), (&os[..], dt));
            let gr = ye.backward_with(&to_dev(&Tensor::zeros(os), dev, dt)).unwrap();
            assert_eq!((gr.get(&pe).unwrap().dims(), gr.get(&pe).unwrap().dtype()), (&ps[..], dt));
        }
    }

    // 3. F16 pure + mixed AMP parity, F32 seed, F16 overflow/NaN guard, and dispatch traces.
    if folo_core::backend::computes_f16(dev) {
        let (xr, wr, br, scr, shr, gor) = (
            f16_round(&randn(&[2, 16, 32], 5501)),
            randn(&[32], 5502).add_scalar(1.0).unwrap(),
            randn(&[32], 5503),
            f16_round(&randn(&[2, 32], 5504).mul_scalar(0.25).unwrap()),
            f16_round(&randn(&[2, 32], 5505).mul_scalar(0.25).unwrap()),
            f16_round(&randn(&[2, 16, 32], 5506)),
        );
        for pdt in [DType::F32, DType::F16] {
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
                lift(&xr, dev, DType::F16),
                lift(&wr, dev, pdt),
                lift(&br, dev, pdt),
                lift(&scr, dev, pdt),
                lift(&shr, dev, pdt),
            );
            let yg = xg.layer_norm_adaln(Some(&wg), Some(&bg), Some(&scg), Some(&shg), 1e-5).unwrap();
            assert_eq!(yg.dtype(), DType::F16);
            assert_close_t(&yg.to_dtype(DType::F32).unwrap(), &yc, 3e-2, 2e-2, "f16 adaln fwd");
            let gg = yg.backward_with(&to_dev(&gor, dev, DType::F16)).unwrap();
            assert_eq!((gg.get(&xg).unwrap().dtype(), gg.get(&scg).unwrap().dtype()), (DType::F16, pdt));
            assert_close_t(
                &gg.get(&xg).unwrap().to_dtype(DType::F32).unwrap(),
                gc.get(&xc).unwrap(),
                6e-2,
                3e-2,
                "f16 adaln dx",
            );
            for (g_t, c_t, tag) in [
                (gg.get(&wg).unwrap(), gc.get(&wc).unwrap(), "dw"),
                (gg.get(&scg).unwrap(), gc.get(&scc).unwrap(), "dsc"),
                (gg.get(&shg).unwrap(), gc.get(&shc).unwrap(), "dsh"),
            ] {
                assert_close_t(&g_t.to_dtype(DType::F32).unwrap(), c_t, 8e-2, 3e-2, tag);
            }
        }

        let pr = f16_round(&randn(&[2, 16, 64], 5510));
        let (pc, pg) = (pr.detach().requires_grad_(), lift(&pr, dev, DType::F16));
        let (yc_sw, yg_sw) = (pc.swiglu_split().unwrap(), pg.swiglu_split().unwrap());
        assert_eq!(yg_sw.dtype(), DType::F16);
        assert_close_t(&yg_sw.to_dtype(DType::F32).unwrap(), &yc_sw, 2e-2, 2e-2, "f16 swiglu_split fwd");
        assert_close_t(
            &yg_sw
                .backward_with(&to_dev(&gor, dev, DType::F16))
                .unwrap()
                .get(&pg)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap(),
            yc_sw.backward_with(&gor).unwrap().get(&pc).unwrap(),
            4e-2,
            3e-2,
            "f16 swiglu_split bwd",
        );

        let (x_s, sh_s) = (
            lift(&f16_round(&randn(&[2, 4, 8], 5520)), dev, DType::F16),
            lift(&Tensor::zeros([2, 8]), dev, DType::F32),
        );
        assert!(
            x_s.layer_norm_adaln(None, None, None, Some(&sh_s), 1e-5)
                .unwrap()
                .backward_with(&Tensor::full([2, 4, 8], 70_000.0f32).to_device(dev).unwrap())
                .unwrap()
                .get(&sh_s)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|v| (v - 280_000.0).abs() < 1e2)
        );

        let y_ov = f32_v(
            &to_dev(&Tensor::ones([1, 2, 4]), dev, DType::F16)
                .layer_norm_adaln(
                    None,
                    None,
                    None,
                    Some(
                        &Tensor::from_slice(&[65_520.0f32, 65_519.0, f32::NAN, 1.0], [1, 4])
                            .unwrap()
                            .to_device(dev)
                            .unwrap(),
                    ),
                    1.0,
                )
                .unwrap(),
        );
        assert!(
            y_ov[0] == f32::INFINITY
                && (y_ov[1] - 65_504.0).abs() < 1.0
                && y_ov[2].is_nan()
                && (y_ov[3] - 1.0).abs() < 1e-2
        );
        let ys_ov = f32_v(
            &to_dev(&Tensor::from_slice(&[20.0f32, 10.0, f32::NAN, 2.0], [4]).unwrap(), dev, DType::F16)
                .swiglu(&to_dev(
                    &Tensor::from_slice(&[3_276.0f32, 6_552.0, 1.0, 2.0], [4]).unwrap(),
                    dev,
                    DType::F16,
                ))
                .unwrap(),
        );
        assert!(
            ys_ov[0] == f32::INFINITY
                && (ys_ov[1] - 65_504.0).abs() < 1.0
                && ys_ov[2].is_nan()
                && ys_ov[3].is_finite()
        );

        // Dispatch traces: zero casts, zero moves.
        let (x_tr, proj6_f16, proj6_f32, sw_proj) = (
            lift(&xr, dev, DType::F16),
            lift(&randn(&[2, 192], 5530), dev, DType::F16),
            lift(&randn(&[2, 192], 5531), dev, DType::F32),
            lift(&pr, dev, DType::F16),
        );
        let g_tr = x_tr.detach();
        assert_eq!(
            trace_with(&ctx, || x_tr
                .detach()
                .layer_norm_adaln(
                    None,
                    None,
                    Some(&proj6_f16.narrow(1, 32, 32).unwrap().reshape([2, 1, 32]).unwrap()),
                    Some(&proj6_f16.narrow(1, 0, 32).unwrap().reshape([2, 1, 32]).unwrap()),
                    1e-5
                )
                .unwrap())
            .1,
            vec!["norm_adaln_fwd"]
        );
        let (_, adaln_bwd_ops) = trace_with(&ctx, || {
            x_tr.layer_norm_adaln(
                None,
                None,
                Some(&proj6_f32.narrow(1, 32, 32).unwrap().reshape([2, 1, 32]).unwrap()),
                Some(&proj6_f32.narrow(1, 0, 32).unwrap().reshape([2, 1, 32]).unwrap()),
                1e-5,
            )
            .unwrap()
            .backward_with(&g_tr)
            .unwrap()
        });
        assert!(
            adaln_bwd_ops[..3] == ["norm_adaln_fwd", "norm_adaln_bwd_dx", "norm_adaln_bwd_ac"]
                && adaln_bwd_ops.iter().all(|op| !op.starts_with("cast"))
        );
        assert_eq!(
            trace_with(&ctx, || sw_proj.swiglu_split().unwrap().backward_with(&g_tr).unwrap()).1,
            vec!["swiglu_split_fwd", "swiglu_split_bwd"]
        );
        assert_eq!(
            trace_with(&ctx, || sw_proj
                .detach()
                .narrow(2, 0, 32)
                .unwrap()
                .swiglu(&sw_proj.detach().narrow(2, 32, 32).unwrap())
                .unwrap())
            .1,
            vec!["swiglu_fwd"]
        );
    }

    // 4. ForwardPlans::run_many replay with strided AdaLNZero slices + SwiGLU-split.
    let (x_p, proj6_p, gate_up_p) = (
        randn(&[2, 16, 32], 5601).to_device(dev).unwrap(),
        randn(&[2, 192], 5602).to_device(dev).unwrap(),
        randn(&[2, 16, 64], 5603).to_device(dev).unwrap(),
    );
    check_plans_replay_many(
        1,
        &[&x_p, &proj6_p, &gate_up_p],
        &[],
        |ins| {
            Ok(vec![
                ins[0].layer_norm_adaln(
                    None,
                    None,
                    Some(&ins[1].narrow(1, 32, 32)?.reshape([2, 1, 32])?),
                    Some(&ins[1].narrow(1, 0, 32)?.reshape([2, 1, 32])?),
                    1e-5,
                )?,
                ins[2].swiglu_split()?,
            ])
        },
        "adaln+swiglu ForwardPlans",
    );
    assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
}
