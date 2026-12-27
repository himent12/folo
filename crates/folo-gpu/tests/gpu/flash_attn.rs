//! FlashAttention GPU parity (F32, F16 non-TC, F16 TC), `GradScaler(65536)` safety, finite-difference
//! grad check, `ForwardPlans` replay, `MultiHeadAttention` dispatch audit, and VRAM materialisation check.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, autocast, with_no_grad};
use folo_gpu::GpuOptions;
use folo_nn::{Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d};

use super::{
    TEST_LOCK, TcDevs, assert_bwd_coop_ops, assert_close, assert_plan_replays, assert_registered,
    call_flash_bwd, check_grad, check_grads, check_unscaled_grads, close, copy_module_tensors, dev_randn,
    flash_params, from_storage_t, full_on, gpu_finite_diff_check, gpu_vec, leaf, op_names, peaked_qkv_vecs,
    private_dev, private_dev_opts, to_dev, trace_ops,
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
    let scale = (hd as f32).powf(-0.5);
    let q_c = Tensor::randn([b, h, nq, hd], 0.0, qkv_std, rng).requires_grad_();
    let k_c = Tensor::randn([b, h, nkv, hd], 0.0, qkv_std, rng).requires_grad_();
    let v_c = Tensor::randn([b, h, nkv, hd], 0.0, qkv_std, rng).requires_grad_();
    let o_ref = unfused_attn_ref(&q_c, &k_c, &v_c, (scale, causal, past, bnhd));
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

    let shapes = [
        (1, 2, 1, 1, 16, false, 0, false),
        (1, 2, 13, 13, 32, false, 0, true),
        (2, 4, 36, 36, 48, false, 0, true),
        (1, 4, 49, 49, 64, true, 0, false),
        (1, 4, 64, 64, 48, false, 0, true),
        (1, 2, 144, 144, 32, true, 0, false),
        (1, 2, 256, 256, 64, false, 0, true),
        (1, 2, 400, 400, 32, false, 0, true),
        (1, 2, 576, 576, 48, false, 0, true),
        (1, 2, 16, 24, 64, true, 8, true),
        (1, 2, 1, 40, 32, false, 0, true),
        (1, 2, 40, 1, 32, false, 0, true),
        (1, 2, 36, 36, 128, false, 0, false),
        (1, 2, 13, 13, 12, false, 0, false),
        (1, 2, 13, 13, 10, true, 0, true),
        (1, 2, 9, 9, 160, false, 0, false),
    ];

    for &(b, h, nq, nkv, hd, causal, past, bnhd) in &shapes {
        let scale = (hd as f32).powf(-0.5);
        let (q_c, k_c, v_c, o_ref, go_c, gr) =
            rand_qkv_ref((b, h, nq, nkv, hd), (causal, past, bnhd), (0.7, 0.5), &mut rng);
        let mut runs = vec![("F32", tc.dev_tc, &tc.ctx_tc, DType::F32, false)];
        if tc.has_f16() {
            runs.push(("F16 non-TC", tc.dev_notc, &tc.ctx_notc, DType::F16, false));
        }
        if tc.has_tc() && hd <= 128 && hd.is_multiple_of(16) {
            runs.push(("F16 TC", tc.dev_tc, &tc.ctx_tc, DType::F16, true));
        }

        for (mname, dev, ctx, dt, is_tc) in runs {
            let tag = format!("flash {mname} b={b} h={h} {nq}x{nkv} hd={hd} c={causal} p={past} bnhd={bnhd}");
            let (qg, kg, vg, gog) =
                (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
            let (og, fops) =
                trace_ops(ctx, || Tensor::flash_attn_with(&qg, &kg, &vg, scale, causal, past, bnhd).unwrap());
            if ctx.caps().max_storage_buffers >= 5 {
                assert_eq!(fops.len(), 1, "{tag}: expected 1 dispatch");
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

    // High-occupancy F16 Tensor-Core backward parity + partial-gradient dispatches.
    if tc.has_tc() {
        let (dev, ctx) = (tc.dev_tc, &tc.ctx_tc);
        for &(b, h, nq, nkv, hd, causal, past, bnhd) in &[
            (8usize, 4usize, 50usize, 50usize, 64usize, false, 0usize, false),
            (16, 4, 80, 80, 32, false, 0, true),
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
            let tag = format!("flash hi-occ TC b={b} h={h} {nq}x{nkv} hd={hd}");
            close(&og, &o_ref, 1e-2, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || bwd_weighted(&og, &gog));
            assert_bwd_coop_ops(&bops, &tag);
            check_grads(&gg, &gr, &[(&qg, &q_c), (&kg, &k_c), (&vg, &v_c)], 2e-2, &tag);

            if hd == 64 && causal && past == 0 {
                let (qd, kd, vd) = (q_c.detach(), k_c.detach(), v_c.detach());
                for mode in 0..3u8 {
                    let mk = |t: &Tensor, on: bool| {
                        if on { leaf(t, dev, DType::F16) } else { to_dev(t, dev, DType::F16) }
                    };
                    let (q0, k0, v0) = (mk(&qd, mode == 0), mk(&kd, mode == 1), mk(&vd, mode == 2));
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

        // 4. GradScaler(65536.0) AMP overflow safety.
        for &(b, h, n, hd, use_tc) in &[
            (2usize, 4usize, 64usize, 48usize, false),
            (2, 4, 64, 48, true),
            (1, 2, 400, 32, true),
            (1, 1, 520, 64, true),
        ] {
            let (dev, ctx) = if use_tc { (tc.dev_tc, &tc.ctx_tc) } else { (tc.dev_notc, &tc.ctx_notc) };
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

    // 5. Finite-difference gradient check on GPU (F32 < 1e-3, non-causal and causal).
    for (causal, bnhd) in [(false, false), (true, true)] {
        let qkv = std::array::from_fn::<_, 3, _>(|_| {
            dev_randn([1, 2, 6, 16], 0.7, tc.dev_tc, DType::F32, &mut rng)
        });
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
fn forward_plans_replay_qkv_flash_attn_and_mha() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev_opts(GpuOptions { tensor_cores: true, ..GpuOptions::from_env() })
    else {
        return;
    };
    let (has_f16, mut rng) = (ctx.caps().shader_f16, Rng::seed(4040));
    let dt = if has_f16 { DType::F16 } else { DType::F32 };

    let (b, h, gh, gw, hd) = (1usize, 4usize, 8usize, 8usize, 48usize);
    let (n, d, scale) = (gh * gw, h * hd, (hd as f32).powf(-0.5));
    let [wq, wk] = std::array::from_fn(|_| to_dev(&Tensor::randn([hd], 1.0, 0.2, &mut rng), dev, dt));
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
        || dev_randn([b, n, 3 * d], 0.8, dev, dt, &mut rng),
        |x| call_qkv_flash(x, h, (&wq, &wk), &rope, (gh, gw, scale)),
        "fused_qkv_flash_attn plan",
    );

    let cfg = MultiHeadAttentionConfig::new(d, h).qk_norm(true);
    let (mha_cpu, mut mha_gpu) = (
        MultiHeadAttention::new(cfg, &mut Rng::seed(777)),
        MultiHeadAttention::new(cfg, &mut Rng::seed(888)),
    );
    let (rope_cpu, mut rope_gpu) = (RoPE2d::new(hd, gh, gw).unwrap(), RoPE2d::new(hd, gh, gw).unwrap());
    copy_module_tensors(&mha_gpu, &mha_cpu);
    if has_f16 {
        mha_gpu.to_dtype(DType::F16).unwrap();
        rope_gpu.to_dtype(DType::F16).unwrap();
    }
    mha_gpu.to_device(dev).unwrap();
    rope_gpu.to_device(dev).unwrap();

    let x_cpu = Tensor::randn([b, d, gh, gw], 0.0, 0.8, &mut rng);
    let y_ref = with_no_grad(|| mha_cpu.forward_2d(&x_cpu, Some(&rope_cpu)).unwrap());
    let x_gpu = to_dev(&x_cpu, dev, dt);
    let (y_gpu, ops) =
        trace_ops(&ctx, || with_no_grad(|| mha_gpu.forward_2d(&x_gpu, Some(&rope_gpu)).unwrap()));
    close(&y_gpu, &y_ref, if has_f16 { 2e-2 } else { 2e-4 }, "MHA forward_2d");
    let names = op_names(&ops);
    if ctx.caps().max_storage_buffers >= 4 {
        assert_eq!(names.iter().filter(|&&n| n.starts_with("flash_attn_fwd_")).count(), 1);
    }
    if ctx.caps().max_storage_buffers >= 10 {
        assert_eq!(names.iter().filter(|&&n| n == "qkv_norm_rope2d_fwd").count(), 1);
        assert_eq!(names.iter().filter(|&&n| n.starts_with("cast") || n == "rope2d").count(), 0);
        assert!(ops.len() <= 8, "expected <= 8 dispatches, got {names:?}");
    }

    let mut mha_exts: Vec<_> = mha_gpu.named_tensors().into_iter().map(|nt| nt.tensor).collect();
    mha_exts.extend(rope_gpu.named_tensors().into_iter().map(|nt| nt.tensor));
    assert_plan_replays(
        2,
        &mha_exts,
        || dev_randn([b, d, gh, gw], 0.8, dev, dt, &mut rng),
        |t| mha_gpu.forward_2d(t, Some(&rope_gpu)).map_err(|e| CoreError::Autograd(e.to_string())),
        "MHA forward_2d plan",
    );

    if has_f16 {
        let mut mha_amp = MultiHeadAttention::new(cfg, &mut Rng::seed(999));
        copy_module_tensors(&mha_amp, &mha_cpu);
        mha_amp.to_device(dev).unwrap();
        let mut rope_amp = RoPE2d::new(hd, gh, gw).unwrap();
        rope_amp.to_device(dev).unwrap();
        let (x_leaf, w_loss) =
            (x_cpu.detach().requires_grad_(), Tensor::randn([b, d, gh, gw], 0.0, 0.5, &mut rng));
        let y_r = mha_cpu.forward_2d(&x_leaf, Some(&rope_cpu)).unwrap();
        let g_r = y_r.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();
        let x_a = leaf(&x_cpu, dev, DType::F16);
        let y_a = {
            let _a = autocast();
            mha_amp.forward_2d(&x_a, Some(&rope_amp)).unwrap()
        };
        close(&y_a, &y_r, 2e-2, "MHA AMP fwd");
        let g_a = y_a
            .to_dtype(DType::F32)
            .unwrap()
            .mul(&to_dev(&w_loss, dev, DType::F32))
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        check_grad(&g_a, &g_r, &x_a, &x_leaf, 4e-2, 5e-2, "MHA AMP dx");
    }
}

#[test]
fn flash_attn_vram_avoids_n_by_n_materialization() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let (dt, mut rng) = (if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 }, Rng::seed(5050));

    let (b, h, gh, gw, hd) = (8usize, 4usize, 32usize, 32usize, 64usize);
    let (n, d, scale) = (gh * gw, h * hd, (hd as f32).powf(-0.5));
    let qkv = dev_randn([b, n, 3 * d], 0.5, dev, dt, &mut rng).requires_grad_();
    let (wq, wk) = (
        full_on([hd], 1.0, DType::F32, dev).requires_grad_(),
        full_on([hd], 1.0, DType::F32, dev).requires_grad_(),
    );
    let mut rope = RoPE2d::new(hd, gh, gw).unwrap();
    rope.to_device(dev).unwrap();

    ctx.sync().unwrap();
    ctx.reset_peak_memory();
    let before = ctx.peak_memory().live_bytes;
    let out = call_qkv_flash(&qkv, h, (&wq, &wk), &rope, (gh, gw, scale)).unwrap();
    ctx.sync().unwrap();
    let peak = ctx.peak_memory().peak_live_bytes.saturating_sub(before);
    let cap_mib = if dt == DType::F16 { 48u64 } else { 80 };
    assert!(peak < cap_mib * 1024 * 1024, "peak {peak} exceeded {cap_mib} MiB cap");

    let gs = out.backward_with(&full_on(out.dims(), 1.0, dt, dev)).unwrap();
    assert!(gs.get(&qkv).is_some() && gs.get(&wq).is_some() && gs.get(&wk).is_some());
    ctx.sync().unwrap();
    assert!(ctx.peak_memory().peak_live_bytes.saturating_sub(before) < (cap_mib * 2) * 1024 * 1024);
}

#[test]
fn flash_attn_bwd_coop_peaked_softmax_and_gradscaler_parity() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    if !tc.has_tc() {
        return;
    }
    let (dev, ctx, be) = (tc.dev_tc, &tc.ctx_tc, folo_core::backend::backend(tc.dev_tc).unwrap());

    for (label, nq, nkv, hd, scale, go_val, loss_scale) in [
        ("peaked_direct", 16usize, 2usize, 16usize, 1.0f32, 2048.0f32, 1.0f32),
        ("peaked_gradscaler_2sg", 16, 32, 32, 1.0, 2048.0 / 65536.0, 65536.0),
    ] {
        let (q_v, k_v, v_v, go_v) = peaked_qkv_vecs(nq, nkv, hd, go_val);
        let q_c = Tensor::from_vec(q_v, [1, 1, nq, hd]).unwrap().requires_grad_();
        let k_c = Tensor::from_vec(k_v, [1, 1, nkv, hd]).unwrap().requires_grad_();
        let v_c = Tensor::from_vec(v_v, [1, 1, nkv, hd]).unwrap().requires_grad_();
        let go_c = Tensor::from_vec(go_v, [1, 1, nq, hd]).unwrap();
        let o_ref = unfused_attn_ref(&q_c, &k_c, &v_c, (scale, false, 0, false));
        let gr_ref = o_ref.mul(&go_c).unwrap().sum_all().unwrap().backward().unwrap();

        let go_scaled_g = to_dev(&go_c.mul_scalar(loss_scale).unwrap(), dev, DType::F16);
        let (qd, kd, vd) = (q_c.detach(), k_c.detach(), v_c.detach());
        let unscale = |t: &Tensor| t.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap();
        let (rtol, atol) = (3e-2, 1e-6 / loss_scale);

        // 1. Direct bwd_coop check using exact CPU O_ref and LSE.
        let lse_g = gpu_vec(
            vec![(1.0f32 + ((nkv - 1) as f32) * (-20.0f32).exp()).ln(); nq],
            [1, 1, nq],
            dev,
            DType::F32,
        );
        let [o_ref_g, qg_d, kg_d, vg_d] =
            [&o_ref.detach(), &qd, &kd, &vd].map(|t| to_dev(t, dev, DType::F16));
        let fp = flash_params(scale, false, 0, false, true);
        let run_bwd = |need: [bool; 3]| {
            let [dqs, dks, dvs] =
                call_flash_bwd(be.as_ref(), [&qg_d, &kg_d, &vg_d, &o_ref_g, &go_scaled_g, &lse_g], &fp, need)
                    .unwrap();
            (
                dqs.map(|st| unscale(&from_storage_t(st, &[1, 1, nq, hd]))),
                dks.map(|st| unscale(&from_storage_t(st, &[1, 1, nkv, hd]))),
                dvs.map(|st| unscale(&from_storage_t(st, &[1, 1, nkv, hd]))),
            )
        };
        let (dq_dir, dk_dir, dv_dir) = run_bwd([true; 3]);
        let (dq_dir, dk_dir, dv_dir) = (dq_dir.unwrap(), dk_dir.unwrap(), dv_dir.unwrap());
        let (dk_only, dv_only) =
            (run_bwd([false, true, false]).1.unwrap(), run_bwd([false, false, true]).2.unwrap());
        assert_close(&dq_dir, gr_ref.get(&q_c).unwrap(), atol, rtol, &format!("{label} dir dQ"));
        assert_close(&dk_dir, gr_ref.get(&k_c).unwrap(), atol, rtol, &format!("{label} dir dK"));
        assert_close(&dv_dir, gr_ref.get(&v_c).unwrap(), atol, rtol, &format!("{label} dir dV"));
        assert_close(&dk_dir, &dk_only, atol, 2e-2, &format!("{label} dir dK-only"));
        assert_close(&dv_dir, &dv_only, atol, 2e-2, &format!("{label} dir dV-only"));

        // 2. End-to-end Tensor::flash_attn + autograd backward.
        let [qg, kg, vg] = [&qd, &kd, &vd].map(|t| leaf(t, dev, DType::F16));
        let og = Tensor::flash_attn(&qg, &kg, &vg, scale, false).unwrap();
        let (gg_all, ops_all) = trace_ops(ctx, || og.backward_with(&go_scaled_g).unwrap());
        assert_bwd_coop_ops(&ops_all, label);

        let (k_only, v_only) = (leaf(&kd, dev, DType::F16), leaf(&vd, dev, DType::F16));
        let gg_k = Tensor::flash_attn(&qg_d, &k_only, &vg_d, scale, false)
            .unwrap()
            .backward_with(&go_scaled_g)
            .unwrap();
        let gg_v = Tensor::flash_attn(&qg_d, &kg_d, &v_only, scale, false)
            .unwrap()
            .backward_with(&go_scaled_g)
            .unwrap();

        let (dq_all, dk_all, dv_all) = (
            unscale(gg_all.get(&qg).unwrap()),
            unscale(gg_all.get(&kg).unwrap()),
            unscale(gg_all.get(&vg).unwrap()),
        );
        assert_close(&dq_all, gr_ref.get(&q_c).unwrap(), atol, rtol, &format!("{label} e2e dQ"));
        assert_close(
            &dk_all.narrow(2, 1, nkv - 1).unwrap(),
            &gr_ref.get(&k_c).unwrap().narrow(2, 1, nkv - 1).unwrap(),
            atol,
            rtol,
            &format!("{label} e2e dK"),
        );
        assert_close(&dv_all, gr_ref.get(&v_c).unwrap(), atol, rtol, &format!("{label} e2e dV"));
        assert_close(
            &dk_all,
            &unscale(gg_k.get(&k_only).unwrap()),
            atol,
            2e-2,
            &format!("{label} e2e dK-only"),
        );
        assert_close(
            &dv_all,
            &unscale(gg_v.get(&v_only).unwrap()),
            atol,
            2e-2,
            &format!("{label} e2e dV-only"),
        );

        let (dk_v, dv_v) = (dk_all.to_vec::<f32>().unwrap(), dv_all.to_vec::<f32>().unwrap());
        let (dk_r, dv_r) = (
            gr_ref.get(&k_c).unwrap().to_vec::<f32>().unwrap(),
            gr_ref.get(&v_c).unwrap().to_vec::<f32>().unwrap(),
        );
        for row in [1usize, nkv - 1] {
            let idx = row * hd;
            assert!(dk_v[idx] > 0.5 * dk_r[idx] && dv_v[idx] > 0.5 * dv_r[idx], "{label} row={row}");
        }
    }
}

#[test]
fn flash_attn_bwd_coop_large_equal_logit_parity() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some(tc) = TcDevs::new() else { return };
    if !tc.has_tc() {
        return;
    }
    let (dev, ctx, be) = (tc.dev_tc, &tc.ctx_tc, folo_core::backend::backend(tc.dev_tc).unwrap());

    for &(hd, val) in &[(16usize, 1000.0f32), (16, 4000.0), (48, 1000.0), (48, 4000.0)] {
        let (scale, ones, zeros) =
            ((hd as f32).powf(-0.5), Tensor::ones([1, 1, 1, hd]), Tensor::zeros([1, 1, 1, hd]));
        let (qg, kg, vg, gog) = (
            full_on([1, 1, 1, hd], val, DType::F16, dev).requires_grad_(),
            full_on([1, 1, 1, hd], val, DType::F16, dev).requires_grad_(),
            full_on([1, 1, 1, hd], 1.0, DType::F16, dev).requires_grad_(),
            full_on([1, 1, 1, hd], 1.0, DType::F16, dev),
        );
        let og = Tensor::flash_attn(&qg, &kg, &vg, scale, false).unwrap();
        let (gg, bops) = trace_ops(ctx, || og.backward_with(&gog).unwrap());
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
