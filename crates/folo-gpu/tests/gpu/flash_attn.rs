//! FlashAttention GPU parity (F32, F16 non-TC, F16 TC), `GradScaler(65536)` safety, finite-difference
//! grad check, `ForwardPlans` replay, VRAM materialisation check, and peaked / large-equal-logit backward parity.

use folo_core::rng::Rng;
use folo_core::{DType, Tensor};
use folo_gpu::GpuOptions;
use folo_nn::{Module, RoPE2d};

use super::{
    TEST_LOCK, TcDevs, assert_bwd_coop_ops, assert_close, assert_plan_replays, assert_registered,
    call_flash_bwd, check_grad, check_grads, check_unscaled_grads, close, dev_randn, flash_params,
    from_storage_t, full_on, gpu_finite_diff_check, gpu_vec, leaf, maybe_leaf, peaked_qkv_vecs,
    private_dev_opts, to_dev, trace_ops,
};

fn unfused_attn_ref(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    (scale, causal, past, bnhd): (f32, bool, usize, bool),
) -> Tensor {
    let ((_, _, nq, _), (_, _, nkv, _)) = (q.dims4().unwrap(), k.dims4().unwrap());
    let mut scores = q.mul_scalar(scale).unwrap().matmul(&k.transpose(-2, -1).unwrap()).unwrap();
    if causal {
        let mut m = vec![0.0f32; nq * nkv];
        (0..nq).for_each(|qi| m[qi * nkv + (past + qi + 1).min(nkv)..(qi + 1) * nkv].fill(f32::NEG_INFINITY));
        scores = scores.add(&Tensor::from_vec(m, [1, 1, nq, nkv]).unwrap()).unwrap();
    }
    let out = scores.softmax(-1).unwrap().matmul(v).unwrap();
    if bnhd { out.transpose(1, 2).unwrap().contiguous().unwrap() } else { out }
}

fn rand_qkv_ref(
    (b, h, nq, nkv, hd): (usize, usize, usize, usize, usize),
    (causal, past, bnhd): (bool, usize, bool),
    (qkv_std, go_std): (f32, f32),
    rng: &mut Rng,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor, folo_core::Grads) {
    let [q_c, k_c, v_c] = [[b, h, nq, hd], [b, h, nkv, hd], [b, h, nkv, hd]]
        .map(|s| Tensor::randn(s, 0.0, qkv_std, rng).requires_grad_());
    let o_ref = unfused_attn_ref(&q_c, &k_c, &v_c, ((hd as f32).powf(-0.5), causal, past, bnhd));
    let go_c = Tensor::randn(o_ref.dims(), 0.0, go_std, rng);
    let gr = o_ref.mul(&go_c).unwrap().sum_all().unwrap().backward().unwrap();
    (q_c, k_c, v_c, o_ref, go_c, gr)
}

fn call_qkv_flash(
    x: &Tensor,
    h: usize,
    (wq, wk): (&Tensor, &Tensor),
    rope: &RoPE2d,
    (gh, gw, scale): (usize, usize, f32),
) -> folo_core::Result<Tensor> {
    let rp = Some((&rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w, gh, gw));
    x.fused_qkv_flash_attn(h, true, Some(wq), Some(wk), 1e-6, 1e-6, rp, scale, false, true)
}

fn bwd_weighted(o: &Tensor, go: &Tensor) -> folo_core::Grads {
    o.mul(go).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap()
}

#[test]
fn flash_attn_gpu_parity_f32_f16_tc_nontc_and_grad_check() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    let mut rng = Rng::seed(3030);

    for &(b, h, nq, nkv, hd, causal, past, bnhd) in &[
        (1, 2, 1, 1, 16, false, 0, false),
        (1, 2, 13, 13, 32, false, 0, true),
        (1, 4, 49, 49, 64, true, 0, false),
        (1, 2, 576, 576, 48, false, 0, true),
        (1, 2, 16, 24, 64, true, 8, true),
        (1, 2, 1, 40, 32, false, 0, true),
        (1, 2, 40, 1, 32, false, 0, true),
        (1, 2, 36, 36, 128, false, 0, false),
        (1, 2, 13, 13, 10, true, 0, true),
        (1, 2, 9, 9, 160, false, 0, false),
    ] {
        let scale = (hd as f32).powf(-0.5);
        let (q_c, k_c, v_c, o_ref, go_c, gr) =
            rand_qkv_ref((b, h, nq, nkv, hd), (causal, past, bnhd), (0.7, 0.5), &mut rng);
        for (mname, dev, ctx, dt, is_tc) in tc.all_runs(None, hd <= 128 && hd.is_multiple_of(16)) {
            let tag = format!("flash {mname} {nq}x{nkv} hd={hd} c={causal} p={past} bnhd={bnhd}");
            let (qg, kg, vg, gog) =
                (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
            let (og, fops) =
                trace_ops(ctx, || Tensor::flash_attn_with(&qg, &kg, &vg, scale, causal, past, bnhd).unwrap());
            if ctx.caps().max_storage_buffers >= 5 {
                assert_eq!(fops.len(), 1, "{tag}");
                if dt == DType::F16 {
                    if is_tc {
                        assert_eq!(fops[0].name, "flash_attn_fwd_coop_lse");
                    } else {
                        assert!(
                            fops[0].name.starts_with("flash_attn_fwd_scalar")
                                || fops[0].name.starts_with("flash_attn_fwd_gen")
                        );
                    }
                }
            }
            let (ft, bt) = if dt == DType::F16 { (1e-2, 2e-2) } else { (2e-4, 5e-4) };
            close(&og, &o_ref, ft, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &gog));
            if is_tc {
                assert_bwd_coop_ops(&bops, &tag);
            }
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], bt, &tag);
        }
    }

    // High-occupancy F16 TC backward parity + partial-grad dispatch + GradScaler(65536).
    if tc.has_tc() {
        let (dev, ctx) = (tc.dev_tc, &*tc.ctx_tc);
        for &(b, h, nq, nkv, hd, causal, past, bnhd) in &[
            (16usize, 4usize, 80usize, 80usize, 32usize, false, 0usize, true),
            (16, 4, 80, 80, 64, true, 0, true),
            (16, 4, 70, 96, 64, true, 26, true),
            (16, 4, 80, 80, 128, false, 0, false),
        ] {
            let scale = (hd as f32).powf(-0.5);
            let (q_c, k_c, v_c, o_ref, go_c, gr) =
                rand_qkv_ref((b, h, nq, nkv, hd), (causal, past, bnhd), (0.7, 0.5), &mut rng);
            let [qg, kg, vg] = [&q_c, &k_c, &v_c].map(|t| leaf(t, dev, DType::F16));
            let gog = to_dev(&go_c, dev, DType::F16);
            let og = Tensor::flash_attn_with(&qg, &kg, &vg, scale, causal, past, bnhd).unwrap();
            let tag = format!("flash hi-occ TC {nq}x{nkv} hd={hd}");
            close(&og, &o_ref, 1e-2, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &gog));
            assert_bwd_coop_ops(&bops, &tag);
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], 2e-2, &tag);

            if hd == 64 && causal && past == 0 {
                let [qd, kd, vd] = [&q_c, &k_c, &v_c].map(Tensor::detach);
                for mode in 0..3u8 {
                    let [q0, k0, v0] = [(&qd, mode == 0), (&kd, mode == 1), (&vd, mode == 2)]
                        .map(|(t, on)| maybe_leaf(t, dev, DType::F16, on));
                    let o0 = Tensor::flash_attn_with(&q0, &k0, &v0, scale, causal, 0, bnhd).unwrap();
                    let (g0, pops) = trace_ops(ctx, || bwd_weighted(&o0, &gog));
                    assert_eq!(
                        (
                            pops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop"),
                            pops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop")
                        ),
                        (mode == 0, mode != 0)
                    );
                    let (x, r) = [(&q0, &q_c), (&k0, &k_c), (&v0, &v_c)][mode as usize];
                    check_grad(&g0, &gr, x, r, 2e-2, 2e-2, &format!("{tag} mode={mode}"));
                }
            }
        }

        for &(b, h, n, hd, use_tc) in
            &[(2usize, 4usize, 64usize, 48usize, false), (2, 4, 64, 48, true), (1, 1, 520, 64, true)]
        {
            let (dev, ctx) = if use_tc { (tc.dev_tc, &*tc.ctx_tc) } else { (tc.dev_notc, &*tc.ctx_notc) };
            let (q_c, k_c, v_c, _, go_c, gr) =
                rand_qkv_ref((b, h, n, n, hd), (false, 0, false), (0.8, 0.05), &mut rng);
            let [q16, k16, v16] = [&q_c, &k_c, &v_c].map(|t| leaf(t, dev, DType::F16));
            let o16 = Tensor::flash_attn(&q16, &k16, &v16, (hd as f32).powf(-0.5), false).unwrap();
            let (gs, bops) = trace_ops(ctx, || {
                o16.backward_with(&to_dev(&go_c.mul_scalar(65536.0).unwrap(), dev, DType::F16)).unwrap()
            });
            if use_tc {
                assert_bwd_coop_ops(&bops, "GradScaler");
            } else {
                assert!(
                    bops.iter().any(|o| o.name == "flash_attn_bwd_dq_scalar")
                        && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_scalar")
                );
            }
            check_unscaled_grads(
                &gs,
                &gr,
                65536.0,
                &[("dQ", &q16, &q_c), ("dK", &k16, &k_c), ("dV", &v16, &v_c)],
                3e-2,
                &format!("GradScaler tc={use_tc} n={n}"),
            );
        }
    }

    // Finite-difference gradient check on GPU (F32 < 1e-3).
    for (causal, bnhd) in [(false, false), (true, true)] {
        let qkv = [(); 3].map(|_| dev_randn([1, 2, 6, 16], 0.7, tc.dev_tc, DType::F32, &mut rng));
        let w =
            dev_randn(if bnhd { [1, 6, 2, 16] } else { [1, 2, 6, 16] }, 0.5, tc.dev_tc, DType::F32, &mut rng);
        gpu_finite_diff_check(
            &qkv,
            |xs| {
                Tensor::flash_attn_with(&xs[0], &xs[1], &xs[2], 0.25, causal, 0, bnhd)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
            },
            1e-3,
            &format!("flash fd c={causal} bnhd={bnhd}"),
        );
    }
    assert_registered(&tc.ctx_tc, "flash TC");
    assert_registered(&tc.ctx_notc, "flash non-TC");
}

#[test]
fn forward_plans_replay_qkv_flash_attn_and_vram_cap() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) =
        private_dev_opts(GpuOptions { tensor_cores: Some(true), ..GpuOptions::from_env() })
    else {
        return;
    };
    let (dt, mut rng) = (if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 }, Rng::seed(4040));

    let (h, gh, gw, hd) = (4usize, 8usize, 8usize, 48usize);
    let (n, d, scale) = (gh * gw, h * hd, (hd as f32).powf(-0.5));
    let [wq, wk] = [(); 2].map(|_| to_dev(&Tensor::randn([hd], 1.0, 0.2, &mut rng), dev, dt));
    let mut rope = RoPE2d::new(hd, gh, gw).unwrap();
    rope.to_dtype(dt).unwrap();
    rope.to_device(dev).unwrap();
    let exts = [
        wq.clone(),
        wk.clone(),
        rope.cos_h.clone(),
        rope.sin_h.clone(),
        rope.cos_w.clone(),
        rope.sin_w.clone(),
    ];
    assert_plan_replays(
        1,
        &exts,
        || dev_randn([1, n, 3 * d], 0.8, dev, dt, &mut rng),
        |x| call_qkv_flash(x, h, (&wq, &wk), &rope, (gh, gw, scale)),
        "fused_qkv_flash_attn plan",
    );

    // VRAM non-materialization audit (no N×N score matrix allocated).
    drop((exts, wq, wk, rope));
    let (b, h, gh, gw, hd) = (8usize, 4usize, 32usize, 32usize, 64usize);
    let (n, d, scale) = (gh * gw, h * hd, (hd as f32).powf(-0.5));
    let qkv = dev_randn([b, n, 3 * d], 0.5, dev, dt, &mut rng).requires_grad_();
    let [wq, wk] = [(); 2].map(|_| full_on([hd], 1.0, DType::F32, dev).requires_grad_());
    let mut rope = RoPE2d::new(hd, gh, gw).unwrap();
    rope.to_device(dev).unwrap();
    ctx.sync().unwrap();
    ctx.reset_peak_memory();
    let before = ctx.peak_memory().live_bytes;
    let out = call_qkv_flash(&qkv, h, (&wq, &wk), &rope, (gh, gw, scale)).unwrap();
    ctx.sync().unwrap();
    let cap_mib = if dt == DType::F16 { 48u64 } else { 80 };
    assert!(ctx.peak_memory().peak_live_bytes.saturating_sub(before) < cap_mib * 1024 * 1024);
    let gs = out.backward_with(&full_on(out.dims(), 1.0, dt, dev)).unwrap();
    assert!(gs.get(&qkv).is_some() && gs.get(&wq).is_some() && gs.get(&wk).is_some());
    ctx.sync().unwrap();
    assert!(ctx.peak_memory().peak_live_bytes.saturating_sub(before) < (cap_mib * 2) * 1024 * 1024);
}

#[test]
fn flash_attn_bwd_coop_peaked_and_large_equal_logit_parity() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    if !tc.has_tc() {
        return;
    }
    let (dev, ctx, be) = (tc.dev_tc, &*tc.ctx_tc, folo_core::backend::backend(tc.dev_tc).unwrap());

    for (label, nq, nkv, hd, go_val, loss_scale) in [
        ("peaked_direct", 16usize, 2usize, 16usize, 2048.0f32, 1.0f32),
        ("peaked_gradscaler_2sg", 16, 32, 32, 2048.0 / 65536.0, 65536.0),
    ] {
        let [q_v, k_v, v_v, go_v] = peaked_qkv_vecs(nq, nkv, hd, go_val);
        let q_c = Tensor::from_vec(q_v, [1, 1, nq, hd]).unwrap().requires_grad_();
        let k_c = Tensor::from_vec(k_v, [1, 1, nkv, hd]).unwrap().requires_grad_();
        let v_c = Tensor::from_vec(v_v, [1, 1, nkv, hd]).unwrap().requires_grad_();
        let go_c = Tensor::from_vec(go_v, [1, 1, nq, hd]).unwrap();
        let o_ref = unfused_attn_ref(&q_c, &k_c, &v_c, (1.0, false, 0, false));
        let gr_ref = o_ref.mul(&go_c).unwrap().sum_all().unwrap().backward().unwrap();

        let go_scaled_g = to_dev(&go_c.mul_scalar(loss_scale).unwrap(), dev, DType::F16);
        let [qd, kd, vd] = [&q_c, &k_c, &v_c].map(Tensor::detach);
        let unscale = |t: &Tensor| t.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap();
        let (rtol, atol) = (3e-2, 1e-6 / loss_scale);

        // 1. Direct bwd_coop with exact CPU O_ref and LSE.
        let lse_g = gpu_vec(
            vec![(1.0f32 + ((nkv - 1) as f32) * (-20.0f32).exp()).ln(); nq],
            [1, 1, nq],
            dev,
            DType::F32,
        );
        let [o_ref_g, qg_d, kg_d, vg_d] =
            [&o_ref.detach(), &qd, &kd, &vd].map(|t| to_dev(t, dev, DType::F16));
        let fp = flash_params(1.0, false, 0, false, true);
        let run_bwd = |need| {
            let [dqs, dks, dvs] =
                call_flash_bwd(be.as_ref(), [&qg_d, &kg_d, &vg_d, &o_ref_g, &go_scaled_g, &lse_g], &fp, need)
                    .unwrap();
            (
                dqs.map(|st| unscale(&from_storage_t(st, &[1, 1, nq, hd]))),
                dks.map(|st| unscale(&from_storage_t(st, &[1, 1, nkv, hd]))),
                dvs.map(|st| unscale(&from_storage_t(st, &[1, 1, nkv, hd]))),
            )
        };
        let (dq_dir, dk_dir, dv_dir) = {
            let (a, b, c) = run_bwd([true; 3]);
            (a.unwrap(), b.unwrap(), c.unwrap())
        };
        let (dk_only, dv_only) =
            (run_bwd([false, true, false]).1.unwrap(), run_bwd([false, false, true]).2.unwrap());
        for (nm, g, w, tol) in [
            ("dir dQ", &dq_dir, gr_ref.get(&q_c).unwrap(), rtol),
            ("dir dK", &dk_dir, gr_ref.get(&k_c).unwrap(), rtol),
            ("dir dV", &dv_dir, gr_ref.get(&v_c).unwrap(), rtol),
            ("dir dK-only", &dk_dir, &dk_only, 2e-2),
            ("dir dV-only", &dv_dir, &dv_only, 2e-2),
        ] {
            assert_close(g, w, atol, tol, &format!("{label} {nm}"));
        }

        // 2. End-to-end autograd backward.
        let [qg, kg, vg] = [&qd, &kd, &vd].map(|t| leaf(t, dev, DType::F16));
        let og = Tensor::flash_attn(&qg, &kg, &vg, 1.0, false).unwrap();
        let (gg_all, ops_all) = trace_ops(ctx, || og.backward_with(&go_scaled_g).unwrap());
        assert_bwd_coop_ops(&ops_all, label);
        let (k_only, v_only) = (leaf(&kd, dev, DType::F16), leaf(&vd, dev, DType::F16));
        let gg_k = Tensor::flash_attn(&qg_d, &k_only, &vg_d, 1.0, false)
            .unwrap()
            .backward_with(&go_scaled_g)
            .unwrap();
        let gg_v = Tensor::flash_attn(&qg_d, &kg_d, &v_only, 1.0, false)
            .unwrap()
            .backward_with(&go_scaled_g)
            .unwrap();
        let (dq_all, dk_all, dv_all) = (
            unscale(gg_all.get(&qg).unwrap()),
            unscale(gg_all.get(&kg).unwrap()),
            unscale(gg_all.get(&vg).unwrap()),
        );
        let (dk_nar, dk_ref_nar) =
            (dk_all.narrow(2, 1, nkv - 1).unwrap(), gr_ref.get(&k_c).unwrap().narrow(2, 1, nkv - 1).unwrap());
        let (dk_o_t, dv_o_t) = (unscale(gg_k.get(&k_only).unwrap()), unscale(gg_v.get(&v_only).unwrap()));
        for (nm, g, w, tol) in [
            ("e2e dQ", &dq_all, gr_ref.get(&q_c).unwrap(), rtol),
            ("e2e dK", &dk_nar, &dk_ref_nar, rtol),
            ("e2e dV", &dv_all, gr_ref.get(&v_c).unwrap(), rtol),
            ("e2e dK-only", &dk_all, &dk_o_t, 2e-2),
            ("e2e dV-only", &dv_all, &dv_o_t, 2e-2),
        ] {
            assert_close(g, w, atol, tol, &format!("{label} {nm}"));
        }
        let (dk_v, dv_v) = (dk_all.to_vec::<f32>().unwrap(), dv_all.to_vec::<f32>().unwrap());
        let (dk_r, dv_r) = (
            gr_ref.get(&k_c).unwrap().to_vec::<f32>().unwrap(),
            gr_ref.get(&v_c).unwrap().to_vec::<f32>().unwrap(),
        );
        for row in [1usize, nkv - 1] {
            assert!(
                dk_v[row * hd] > 0.5 * dk_r[row * hd] && dv_v[row * hd] > 0.5 * dv_r[row * hd],
                "{label}"
            );
        }
    }

    // Large equal-logit backward parity.
    for &(hd, val) in &[(16usize, 1000.0f32), (48, 4000.0)] {
        let (scale, ones, zeros) =
            ((hd as f32).powf(-0.5), Tensor::ones([1, 1, 1, hd]), Tensor::zeros([1, 1, 1, hd]));
        let [qg, kg] = [(); 2].map(|_| full_on([1, 1, 1, hd], val, DType::F16, dev).requires_grad_());
        let (vg, gog) = (
            full_on([1, 1, 1, hd], 1.0, DType::F16, dev).requires_grad_(),
            full_on([1, 1, 1, hd], 1.0, DType::F16, dev),
        );
        let (gg, bops) = trace_ops(ctx, || {
            Tensor::flash_attn(&qg, &kg, &vg, scale, false).unwrap().backward_with(&gog).unwrap()
        });
        assert_bwd_coop_ops(&bops, "eq_1x1");
        close(gg.get(&qg).unwrap(), &zeros, 1e-3, "eq dQ");
        close(gg.get(&kg).unwrap(), &zeros, 1e-3, "eq dK");
        close(gg.get(&vg).unwrap(), &ones, 1e-3, "eq dV");

        let mut v_v = vec![0.0f32; hd];
        v_v[0] = 1.0;
        let (vg_d, og_z) =
            (gpu_vec(v_v, [1, 1, 1, hd], dev, DType::F16), full_on([1, 1, 1, hd], 0.0, DType::F16, dev));
        let lse_g = gpu_vec(vec![((hd as f32) * val * val) * scale], [1, 1, 1], dev, DType::F32);
        let fp = flash_params(scale, false, 0, false, true);
        let ([dqs, dks, dvs], bops) = trace_ops(ctx, || {
            call_flash_bwd(
                be.as_ref(),
                [&qg.detach(), &kg.detach(), &vg_d, &og_z, &gog, &lse_g],
                &fp,
                [true; 3],
            )
            .unwrap()
        });
        assert_bwd_coop_ops(&bops, "eq_direct");
        let want_qk = Tensor::full([1, 1, 1, hd], val * scale);
        assert_close(&from_storage_t(dqs.unwrap(), &[1, 1, 1, hd]), &want_qk, 1e-2, 2e-3, "eq_dir dQ");
        assert_close(&from_storage_t(dks.unwrap(), &[1, 1, 1, hd]), &want_qk, 1e-2, 2e-3, "eq_dir dK");
        close(&from_storage_t(dvs.unwrap(), &[1, 1, 1, hd]), &ones, 1e-3, "eq_dir dV");
    }
}
