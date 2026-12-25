//! FlashAttention GPU parity (F32, F16 non-TC, F16 TC), `GradScaler(65536)` safety, finite-difference
//! grad check, `ForwardPlans` replay, `MultiHeadAttention` dispatch audit, and VRAM materialisation check.

use folo_core::backend::FlashAttnParams;
use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Shape, Tensor, autocast, with_no_grad};
use folo_gpu::GpuOptions;
use folo_nn::{Module, MultiHeadAttention, MultiHeadAttentionConfig, RoPE2d};

use super::{
    TEST_LOCK, TcDevs, assert_close, assert_plan_replays, assert_registered, copy_module_tensors,
    gpu_finite_diff_check, leaf, private_dev, private_dev_opts, to_dev, trace_ops,
};

fn unfused_attn_ref(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
    past_len: usize,
    out_bnhd: bool,
) -> Tensor {
    let ((_, _, nq, _), (_, _, nkv, _)) = (q.dims4().unwrap(), k.dims4().unwrap());
    let mut scores = q.mul_scalar(scale).unwrap().matmul(&k.transpose(-2, -1).unwrap()).unwrap();
    if causal {
        let mut m = vec![0.0f32; nq * nkv];
        for qi in 0..nq {
            m[qi * nkv + (past_len + qi + 1).min(nkv)..(qi + 1) * nkv].fill(f32::NEG_INFINITY);
        }
        scores = scores.add(&Tensor::from_vec(m, [1, 1, nq, nkv]).unwrap()).unwrap();
    }
    let out = scores.softmax(-1).unwrap().matmul(v).unwrap();
    if out_bnhd { out.transpose(1, 2).unwrap().contiguous().unwrap() } else { out }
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

    for &(b, h, nq, nkv, hd, causal, past_len, out_bnhd) in &shapes {
        let scale = (hd as f32).powf(-0.5);
        let (q_c, k_c, v_c) = (
            Tensor::randn([b, h, nq, hd], 0.0, 0.7, &mut rng).requires_grad_(),
            Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_(),
            Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_(),
        );
        let o_ref = unfused_attn_ref(&q_c, &k_c, &v_c, scale, causal, past_len, out_bnhd);
        let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
        let gr = o_ref.mul(&go_c).unwrap().sum_all().unwrap().backward().unwrap();

        let mut runs: Vec<(&str, _, _, DType, bool)> =
            vec![("F32", tc.dev_tc, &tc.ctx_tc, DType::F32, false)];
        if tc.has_f16() {
            runs.push(("F16 non-TC", tc.dev_notc, &tc.ctx_notc, DType::F16, false));
        }
        if tc.has_tc() && hd <= 128 && hd.is_multiple_of(16) {
            runs.push(("F16 TC", tc.dev_tc, &tc.ctx_tc, DType::F16, true));
        }

        for (mname, dev, ctx, dt, is_tc) in runs {
            let tag = format!(
                "flash {mname} b={b} h={h} {nq}x{nkv} hd={hd} causal={causal} past={past_len} bnhd={out_bnhd}"
            );
            let (qg, kg, vg, gog) =
                (leaf(&q_c, dev, dt), leaf(&k_c, dev, dt), leaf(&v_c, dev, dt), to_dev(&go_c, dev, dt));
            let (og, fops) = trace_ops(ctx, || {
                Tensor::flash_attn_with(&qg, &kg, &vg, scale, causal, past_len, out_bnhd).unwrap()
            });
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
            assert_close(&og, &o_ref, ft, ft, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || {
                og.mul(&gog).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap()
            });
            if is_tc {
                assert!(
                    bops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                        && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
                    "{tag}: expected bwd_coop dispatches"
                );
            }
            assert_close(gg.get(&qg).unwrap(), gr.get(&q_c).unwrap(), bt, bt, &format!("{tag} dQ"));
            assert_close(gg.get(&kg).unwrap(), gr.get(&k_c).unwrap(), bt, bt, &format!("{tag} dK"));
            assert_close(gg.get(&vg).unwrap(), gr.get(&v_c).unwrap(), bt, bt, &format!("{tag} dV"));
        }
    }

    // High-occupancy F16 Tensor-Core backward parity across OUTER=32/64, DOUBLE_BUF=true/false,
    // ragged sequences, causal masking, and partial-gradient (dQ-only, dK-only, dV-only) dispatches.
    if tc.has_tc() {
        let hi_occ_shapes = [
            (8usize, 4usize, 50usize, 50usize, 64usize, false, 0usize, false), // OUTER=32, DOUBLE_BUF=true
            (16, 4, 80, 80, 32, false, 0, true),                               // OUTER=64, DOUBLE_BUF=true
            (16, 4, 80, 80, 64, true, 0, true), // OUTER=64, DOUBLE_BUF=true, causal
            (16, 4, 70, 96, 64, true, 26, true), // OUTER=64, DOUBLE_BUF=true, causal + past_len > 0
            (16, 4, 80, 80, 128, false, 0, false), // OUTER=64, DOUBLE_BUF=false
        ];
        for &(b, h, nq, nkv, hd, causal, past_len, out_bnhd) in &hi_occ_shapes {
            let scale = (hd as f32).powf(-0.5);
            let (q_c, k_c, v_c) = (
                Tensor::randn([b, h, nq, hd], 0.0, 0.7, &mut rng).requires_grad_(),
                Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_(),
                Tensor::randn([b, h, nkv, hd], 0.0, 0.7, &mut rng).requires_grad_(),
            );
            let o_ref = unfused_attn_ref(&q_c, &k_c, &v_c, scale, causal, past_len, out_bnhd);
            let go_c = Tensor::randn(o_ref.dims(), 0.0, 0.5, &mut rng);
            let gr = o_ref.mul(&go_c).unwrap().sum_all().unwrap().backward().unwrap();

            let (dev, ctx) = (tc.dev_tc, &tc.ctx_tc);
            let (qg, kg, vg, gog) = (
                leaf(&q_c, dev, DType::F16),
                leaf(&k_c, dev, DType::F16),
                leaf(&v_c, dev, DType::F16),
                to_dev(&go_c, dev, DType::F16),
            );
            let og = Tensor::flash_attn_with(&qg, &kg, &vg, scale, causal, past_len, out_bnhd).unwrap();
            let tag = format!(
                "flash hi-occ TC b={b} h={h} {nq}x{nkv} hd={hd} causal={causal} past={past_len} bnhd={out_bnhd}"
            );
            assert_close(&og, &o_ref, 1e-2, 1e-2, &format!("{tag} fwd"));
            let (gg, bops) = trace_ops(ctx, || {
                og.mul(&gog).unwrap().to_dtype(DType::F32).unwrap().sum_all().unwrap().backward().unwrap()
            });
            assert!(
                bops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                    && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
                "{tag}: expected bwd_coop dispatches"
            );
            assert_close(gg.get(&qg).unwrap(), gr.get(&q_c).unwrap(), 2e-2, 2e-2, &format!("{tag} dQ"));
            assert_close(gg.get(&kg).unwrap(), gr.get(&k_c).unwrap(), 2e-2, 2e-2, &format!("{tag} dK"));
            assert_close(gg.get(&vg).unwrap(), gr.get(&v_c).unwrap(), 2e-2, 2e-2, &format!("{tag} dV"));

            // Exercise single-output backward flags (dQ-only, dK-only, dV-only) on OUTER=64 causal shape.
            if hd == 64 && causal && past_len == 0 {
                let (qd, kd, vd) = (q_c.detach(), k_c.detach(), v_c.detach());
                for mode in 0..3u8 {
                    let q0 =
                        if mode == 0 { leaf(&qd, dev, DType::F16) } else { to_dev(&qd, dev, DType::F16) };
                    let k0 =
                        if mode == 1 { leaf(&kd, dev, DType::F16) } else { to_dev(&kd, dev, DType::F16) };
                    let v0 =
                        if mode == 2 { leaf(&vd, dev, DType::F16) } else { to_dev(&vd, dev, DType::F16) };
                    let o0 = Tensor::flash_attn_with(&q0, &k0, &v0, scale, causal, 0, out_bnhd).unwrap();
                    let (g0, pops) = trace_ops(ctx, || {
                        o0.mul(&gog)
                            .unwrap()
                            .to_dtype(DType::F32)
                            .unwrap()
                            .sum_all()
                            .unwrap()
                            .backward()
                            .unwrap()
                    });
                    let has_dq = pops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop");
                    let has_dkv = pops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop");
                    assert_eq!(
                        (has_dq, has_dkv),
                        (mode == 0, mode != 0),
                        "{tag} partial mode={mode}: unexpected dispatches"
                    );
                    match mode {
                        0 => assert_close(
                            g0.get(&q0).unwrap(),
                            gr.get(&q_c).unwrap(),
                            2e-2,
                            2e-2,
                            &format!("{tag} dQ-only"),
                        ),
                        1 => assert_close(
                            g0.get(&k0).unwrap(),
                            gr.get(&k_c).unwrap(),
                            2e-2,
                            2e-2,
                            &format!("{tag} dK-only"),
                        ),
                        _ => assert_close(
                            g0.get(&v0).unwrap(),
                            gr.get(&v_c).unwrap(),
                            2e-2,
                            2e-2,
                            &format!("{tag} dV-only"),
                        ),
                    }
                }
            }
        }
    }

    // 4. GradScaler(65536.0) AMP overflow safety on both F16 bwd_coop (small & AreaAttn/AIFI shapes) and F16 bwd_scalar.
    if tc.has_tc() {
        for &(b, h, n, hd, use_tc) in &[
            (2usize, 4usize, 64usize, 48usize, false),
            (2, 4, 64, 48, true),
            (1, 2, 400, 32, true),
            (1, 1, 520, 64, true),
        ] {
            let (dev, ctx) = if use_tc { (tc.dev_tc, &tc.ctx_tc) } else { (tc.dev_notc, &tc.ctx_notc) };
            let scale = (hd as f32).powf(-0.5);
            let (q_c, k_c, v_c) = (
                Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng).requires_grad_(),
                Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng).requires_grad_(),
                Tensor::randn([b, h, n, hd], 0.0, 0.8, &mut rng).requires_grad_(),
            );
            let go_c = Tensor::randn([b, h, n, hd], 0.0, 0.05, &mut rng);
            let gr = unfused_attn_ref(&q_c, &k_c, &v_c, scale, false, 0, false)
                .mul(&go_c)
                .unwrap()
                .sum_all()
                .unwrap()
                .backward()
                .unwrap();

            let (q16, k16, v16) =
                (leaf(&q_c, dev, DType::F16), leaf(&k_c, dev, DType::F16), leaf(&v_c, dev, DType::F16));
            let loss_scale = 65536.0f32;
            let o16 = Tensor::flash_attn(&q16, &k16, &v16, scale, false).unwrap();
            let (gs, bops) = trace_ops(ctx, || {
                o16.backward_with(&to_dev(&go_c.mul_scalar(loss_scale).unwrap(), dev, DType::F16)).unwrap()
            });
            if use_tc {
                assert!(
                    bops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                        && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop")
                );
            } else {
                assert!(
                    bops.iter().any(|o| o.name == "flash_attn_bwd_dq_scalar")
                        && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_scalar")
                );
            }
            for (name, got, want) in [
                ("dQ", gs.get(&q16).unwrap(), gr.get(&q_c).unwrap()),
                ("dK", gs.get(&k16).unwrap(), gr.get(&k_c).unwrap()),
                ("dV", gs.get(&v16).unwrap(), gr.get(&v_c).unwrap()),
            ] {
                assert_close(
                    &got.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap(),
                    want,
                    3e-2,
                    3e-2,
                    &format!("GradScaler F16 tc={use_tc} n={n} hd={hd} {name}"),
                );
            }
        }
    }

    // 5. Finite-difference gradient check on GPU (F32 < 1e-3, non-causal and causal).
    for (causal, out_bnhd) in [(false, false), (true, true)] {
        let (b, h, n, hd, scale) = (1usize, 2usize, 6usize, 16usize, 0.25f32);
        let (q, k, v) = (
            Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_device(tc.dev_tc).unwrap(),
            Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_device(tc.dev_tc).unwrap(),
            Tensor::randn([b, h, n, hd], 0.0, 0.7, &mut rng).to_device(tc.dev_tc).unwrap(),
        );
        let w = Tensor::randn(if out_bnhd { [b, n, h, hd] } else { [b, h, n, hd] }, 0.0, 0.5, &mut rng)
            .to_device(tc.dev_tc)
            .unwrap();
        gpu_finite_diff_check(
            &[q, k, v],
            |xs| {
                Tensor::flash_attn_with(&xs[0], &xs[1], &xs[2], scale, causal, 0, out_bnhd)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
            },
            1e-3,
            &format!("flash grad_check causal={causal} bnhd={out_bnhd}"),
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
    let has_f16 = ctx.caps().shader_f16;
    let dt = if has_f16 { DType::F16 } else { DType::F32 };
    let mut rng = Rng::seed(4040);

    // 1. Standalone fused_qkv_flash_attn ForwardPlans replay.
    let (b, h, gh, gw, hd) = (1usize, 4usize, 8usize, 8usize, 48usize);
    let (n, d, scale) = (gh * gw, h * hd, (hd as f32).powf(-0.5));
    let (wq, wk) = (
        to_dev(&Tensor::randn([hd], 1.0, 0.2, &mut rng), dev, dt),
        to_dev(&Tensor::randn([hd], 1.0, 0.2, &mut rng), dev, dt),
    );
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
        || to_dev(&Tensor::randn([b, n, 3 * d], 0.0, 0.8, &mut rng), dev, dt),
        |x| {
            x.fused_qkv_flash_attn(
                h,
                true,
                Some(&wq),
                Some(&wk),
                1e-6,
                1e-6,
                Some((&rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w, gh, gw)),
                scale,
                false,
                true,
            )
        },
        "fused_qkv_flash_attn plan",
    );

    // 2. End-to-end MultiHeadAttention::forward_2d dispatch audit + ForwardPlans replay.
    let cfg = MultiHeadAttentionConfig::new(d, h).qk_norm(true);
    let mha_cpu = MultiHeadAttention::new(cfg, &mut Rng::seed(777));
    let mut mha_gpu = MultiHeadAttention::new(cfg, &mut Rng::seed(888));
    let rope_cpu = RoPE2d::new(hd, gh, gw).unwrap();
    let mut rope_gpu = RoPE2d::new(hd, gh, gw).unwrap();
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
    let tol = if has_f16 { 2e-2 } else { 2e-4 };
    assert_close(&y_gpu, &y_ref, tol, tol, "MHA forward_2d");
    let names: Vec<&str> = ops.iter().map(|o| o.name).collect();
    if ctx.caps().max_storage_buffers >= 4 {
        assert_eq!(names.iter().filter(|&&n| n.starts_with("flash_attn_fwd_")).count(), 1);
    }
    if ctx.caps().max_storage_buffers >= 10 {
        assert_eq!(names.iter().filter(|&&n| n == "qkv_norm_rope2d_fwd").count(), 1);
        assert_eq!(names.iter().filter(|&&n| n.starts_with("cast") || n == "rope2d").count(), 0);
        assert!(ops.len() <= 8, "expected <= 8 dispatches, got {names:?}");
    }

    let mut mha_exts: Vec<Tensor> = mha_gpu.named_tensors().into_iter().map(|nt| nt.tensor).collect();
    mha_exts.extend(rope_gpu.named_tensors().into_iter().map(|nt| nt.tensor));
    assert_plan_replays(
        2,
        &mha_exts,
        || to_dev(&Tensor::randn([b, d, gh, gw], 0.0, 0.8, &mut rng), dev, dt),
        |t| mha_gpu.forward_2d(t, Some(&rope_gpu)).map_err(|e| CoreError::Autograd(e.to_string())),
        "MHA forward_2d plan",
    );

    // 3. Training-mode AMP autocast MHA parity.
    if has_f16 {
        let mut mha_amp = MultiHeadAttention::new(cfg, &mut Rng::seed(999));
        copy_module_tensors(&mha_amp, &mha_cpu);
        mha_amp.to_device(dev).unwrap();
        let mut rope_amp = RoPE2d::new(hd, gh, gw).unwrap();
        rope_amp.to_device(dev).unwrap();
        let x_leaf = x_cpu.detach().requires_grad_();
        let w_loss = Tensor::randn([b, d, gh, gw], 0.0, 0.5, &mut rng);
        let y_r = mha_cpu.forward_2d(&x_leaf, Some(&rope_cpu)).unwrap();
        let g_r = y_r.mul(&w_loss).unwrap().sum_all().unwrap().backward().unwrap();

        let x_a = leaf(&x_cpu, dev, DType::F16);
        let y_a = {
            let _a = autocast();
            mha_amp.forward_2d(&x_a, Some(&rope_amp)).unwrap()
        };
        assert_close(&y_a, &y_r, 2e-2, 2e-2, "MHA AMP fwd");
        let g_a = y_a
            .to_dtype(DType::F32)
            .unwrap()
            .mul(&to_dev(&w_loss, dev, DType::F32))
            .unwrap()
            .sum_all()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(g_a.get(&x_a).unwrap(), g_r.get(&x_leaf).unwrap(), 4e-2, 5e-2, "MHA AMP dx");
    }
}

#[test]
fn flash_attn_vram_avoids_n_by_n_materialization() {
    let _lk = TEST_LOCK.read().unwrap();
    let Some((dev, ctx)) = private_dev() else { return };
    let dt = if ctx.caps().shader_f16 { DType::F16 } else { DType::F32 };
    let mut rng = Rng::seed(5050);

    let (b, h, gh, gw, hd) = (8usize, 4usize, 32usize, 32usize, 64usize);
    let (n, d, scale) = (gh * gw, h * hd, (hd as f32).powf(-0.5));
    let qkv = leaf(&Tensor::randn([b, n, 3 * d], 0.0, 0.5, &mut rng), dev, dt);
    let (wq, wk) = (
        Tensor::ones([hd]).to_device(dev).unwrap().requires_grad_(),
        Tensor::ones([hd]).to_device(dev).unwrap().requires_grad_(),
    );
    let mut rope = RoPE2d::new(hd, gh, gw).unwrap();
    rope.to_device(dev).unwrap();

    ctx.sync().unwrap();
    ctx.reset_peak_memory();
    let before = ctx.peak_memory().live_bytes;
    let out = qkv
        .fused_qkv_flash_attn(
            h,
            true,
            Some(&wq),
            Some(&wk),
            1e-6,
            1e-6,
            Some((&rope.cos_h, &rope.sin_h, &rope.cos_w, &rope.sin_w, gh, gw)),
            scale,
            false,
            true,
        )
        .unwrap();
    ctx.sync().unwrap();
    let peak = ctx.peak_memory().peak_live_bytes.saturating_sub(before);
    let cap_mib = if dt == DType::F16 { 48u64 } else { 80 };
    assert!(peak < cap_mib * 1024 * 1024, "peak {peak} exceeded {cap_mib} MiB cap");

    let gs = out.backward_with(&Tensor::full_with(out.dims(), 1.0, dt, dev).unwrap()).unwrap();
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
    let (dev, ctx) = (tc.dev_tc, &tc.ctx_tc);

    // Case 1: Greptile peaked-softmax reproducer (logit gap 20 -> P[1] = exp(-20) ≈ 2.06e-9 < 2^-25).
    // Case 2: AMP GradScaler(65536.0) peaked softmax across mixed subgroup 0 (k=0..15) and
    //         all-small subgroup 1 (k=16..31) with P = exp(-20).
    let cases = [
        ("peaked_direct", 16usize, 2usize, 16usize, 1.0f32, 2048.0f32, 1.0f32),
        ("peaked_gradscaler_2sg", 16, 32, 32, 1.0, 2048.0 / 65536.0, 65536.0),
    ];

    for (label, nq, nkv, hd, scale, go_val, loss_scale) in cases {
        let mut q_v = vec![0.0f32; nq * hd];
        let mut go_v = vec![0.0f32; nq * hd];
        for i in 0..nq {
            q_v[i * hd] = 1.0;
            go_v[i * hd] = go_val;
        }
        let mut k_v = vec![0.0f32; nkv * hd];
        let mut v_v = vec![0.0f32; nkv * hd];
        for j in 1..nkv {
            k_v[j * hd] = -20.0;
            v_v[j * hd] = 1000.0;
        }

        let q_c = Tensor::from_vec(q_v, [1, 1, nq, hd]).unwrap().requires_grad_();
        let k_c = Tensor::from_vec(k_v, [1, 1, nkv, hd]).unwrap().requires_grad_();
        let v_c = Tensor::from_vec(v_v, [1, 1, nkv, hd]).unwrap().requires_grad_();
        let go_c = Tensor::from_vec(go_v, [1, 1, nq, hd]).unwrap();
        let o_ref = unfused_attn_ref(&q_c, &k_c, &v_c, scale, false, 0, false);
        let gr_ref = o_ref.mul(&go_c).unwrap().sum_all().unwrap().backward().unwrap();

        let go_scaled_g = to_dev(&go_c.mul_scalar(loss_scale).unwrap(), dev, DType::F16);
        let (qd, kd, vd) = (q_c.detach(), k_c.detach(), v_c.detach());
        let unscale = |t: &Tensor| t.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / loss_scale).unwrap();
        let (rtol, atol) = (3e-2, 1e-6 / loss_scale);

        // 1. Direct `bwd_coop` check using exact CPU `O_ref` and `LSE` (isolates backward from `fwd_coop`'s
        //    unscaled `f16(P)` underflow on `O`): every row of `dQ`, `dK`, `dV` (including `k=0` and `k=1..nkv`)
        //    must match CPU F32 and combined `(dK, dV)` must match single-output `dK`-only / `dV`-only.
        let lse_val = (1.0f32 + ((nkv - 1) as f32) * (-20.0f32).exp()).ln();
        let lse_g = to_dev(&Tensor::from_vec(vec![lse_val; nq], [1, 1, nq]).unwrap(), dev, DType::F32);
        let o_ref_g = to_dev(&o_ref.detach(), dev, DType::F16);
        let (qg_d, kg_d, vg_d) =
            (to_dev(&qd, dev, DType::F16), to_dev(&kd, dev, DType::F16), to_dev(&vd, dev, DType::F16));
        let be = folo_core::backend::backend(dev).unwrap();
        let fp = FlashAttnParams { scale, causal: false, past_len: 0, out_bnhd: false, save_lse: true };
        let run_bwd = |need: [bool; 3]| {
            let [dqs, dks, dvs] = qg_d
                .with_view(|qv| {
                    kg_d.with_view(|kv| {
                        vg_d.with_view(|vv| {
                            o_ref_g.with_view(|ov| {
                                go_scaled_g.with_view(|gv| {
                                    lse_g.with_view(|lv| {
                                        be.flash_attn_backward(qv, kv, vv, ov, gv, lv, &fp, need)
                                    })
                                })
                            })
                        })
                    })
                })
                .unwrap();
            let wrap = |s: Option<_>, dims: [usize; 4]| {
                s.map(|st| unscale(&Tensor::from_storage(st, Shape::new(&dims)).unwrap()))
            };
            (wrap(dqs, [1, 1, nq, hd]), wrap(dks, [1, 1, nkv, hd]), wrap(dvs, [1, 1, nkv, hd]))
        };
        let (dq_dir, dk_dir, dv_dir) = run_bwd([true, true, true]);
        let (_, dk_dir_only, _) = run_bwd([false, true, false]);
        let (_, _, dv_dir_only) = run_bwd([false, false, true]);
        let (dq_dir, dk_dir, dv_dir) = (dq_dir.unwrap(), dk_dir.unwrap(), dv_dir.unwrap());
        let (dk_dir_only, dv_dir_only) = (dk_dir_only.unwrap(), dv_dir_only.unwrap());
        assert_close(&dq_dir, gr_ref.get(&q_c).unwrap(), atol, rtol, &format!("{label} direct dQ vs cpu"));
        assert_close(&dk_dir, gr_ref.get(&k_c).unwrap(), atol, rtol, &format!("{label} direct dK vs cpu"));
        assert_close(&dv_dir, gr_ref.get(&v_c).unwrap(), atol, rtol, &format!("{label} direct dV vs cpu"));
        assert_close(&dk_dir, &dk_dir_only, atol, 2e-2, &format!("{label} direct dK combined vs dK-only"));
        assert_close(&dv_dir, &dv_dir_only, atol, 2e-2, &format!("{label} direct dV combined vs dV-only"));

        // 2. End-to-end `Tensor::flash_attn` + autograd backward: combined `(dK, dV)` must match single-output
        //    `dK`-only / `dV`-only on every row and preserve small-P `dK`/`dV` gradients on rows `1..nkv`.
        let (qg, kg, vg) =
            (leaf(&qd, dev, DType::F16), leaf(&kd, dev, DType::F16), leaf(&vd, dev, DType::F16));
        let og = Tensor::flash_attn(&qg, &kg, &vg, scale, false).unwrap();
        let (gg_all, ops_all) = trace_ops(ctx, || og.backward_with(&go_scaled_g).unwrap());
        assert!(
            ops_all.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                && ops_all.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
            "{label}: expected bwd_coop dispatches"
        );

        let (q_k, k_only, v_k) =
            (to_dev(&qd, dev, DType::F16), leaf(&kd, dev, DType::F16), to_dev(&vd, dev, DType::F16));
        let o_k = Tensor::flash_attn(&q_k, &k_only, &v_k, scale, false).unwrap();
        let gg_k = o_k.backward_with(&go_scaled_g).unwrap();

        let (q_v0, k_v0, v_only) =
            (to_dev(&qd, dev, DType::F16), to_dev(&kd, dev, DType::F16), leaf(&vd, dev, DType::F16));
        let o_v = Tensor::flash_attn(&q_v0, &k_v0, &v_only, scale, false).unwrap();
        let gg_v = o_v.backward_with(&go_scaled_g).unwrap();

        let dq_all = unscale(gg_all.get(&qg).unwrap());
        let dk_all = unscale(gg_all.get(&kg).unwrap());
        let dv_all = unscale(gg_all.get(&vg).unwrap());
        let dk_one = unscale(gg_k.get(&k_only).unwrap());
        let dv_one = unscale(gg_v.get(&v_only).unwrap());

        assert_close(&dq_all, gr_ref.get(&q_c).unwrap(), atol, rtol, &format!("{label} e2e dQ vs cpu"));
        assert_close(
            &dk_all.narrow(2, 1, nkv - 1).unwrap(),
            &gr_ref.get(&k_c).unwrap().narrow(2, 1, nkv - 1).unwrap(),
            atol,
            rtol,
            &format!("{label} e2e dK[1..] vs cpu"),
        );
        assert_close(&dv_all, gr_ref.get(&v_c).unwrap(), atol, rtol, &format!("{label} e2e dV vs cpu"));
        assert_close(&dk_all, &dk_one, atol, 2e-2, &format!("{label} e2e dK combined vs dK-only"));
        assert_close(&dv_all, &dv_one, atol, 2e-2, &format!("{label} e2e dV combined vs dV-only"));

        // Explicitly confirm the small-probability rows did not underflow to zero.
        let dk_vals = dk_all.to_vec::<f32>().unwrap();
        let dv_vals = dv_all.to_vec::<f32>().unwrap();
        let dk_ref_vals = gr_ref.get(&k_c).unwrap().to_vec::<f32>().unwrap();
        let dv_ref_vals = gr_ref.get(&v_c).unwrap().to_vec::<f32>().unwrap();
        for row in [1usize, nkv - 1] {
            let idx = row * hd;
            assert!(
                dk_vals[idx] > 0.5 * dk_ref_vals[idx] && dv_vals[idx] > 0.5 * dv_ref_vals[idx],
                "{label} row={row}: small-P gradient flushed (dK={} ref={}, dV={} ref={})",
                dk_vals[idx],
                dk_ref_vals[idx],
                dv_vals[idx],
                dv_ref_vals[idx]
            );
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
    let (dev, ctx) = (tc.dev_tc, &tc.ctx_tc);

    // 1. Greptile exact 1x1 reproducer + larger Q=K=4000 + non-power-of-2 scale (hd=48, 48^-0.5).
    //    If `Ss * scale - LSE` suffers ULP cancellation (from LOG2E pre-scaling or FMA contraction),
    //    `P` deviates sharply from 1.0 (e.g. 1.062 at hd=16, 1.112 at hd=48/1000, 5.445 at hd=48/4000).
    for &(label, hd, val) in &[
        ("eq_1x1_hd16_1000", 16usize, 1000.0f32),
        ("eq_1x1_hd16_4000", 16, 4000.0),
        ("eq_1x1_hd48_1000", 48, 1000.0),
        ("eq_1x1_hd48_4000", 48, 4000.0),
    ] {
        let scale = (hd as f32).powf(-0.5);
        let q_c = Tensor::from_vec(vec![val; hd], [1, 1, 1, hd]).unwrap().requires_grad_();
        let k_c = Tensor::from_vec(vec![val; hd], [1, 1, 1, hd]).unwrap().requires_grad_();
        let v_c = Tensor::from_vec(vec![1.0; hd], [1, 1, 1, hd]).unwrap().requires_grad_();
        let go_c = Tensor::from_vec(vec![1.0; hd], [1, 1, 1, hd]).unwrap();
        let (qg, kg, vg, gog) = (
            leaf(&q_c, dev, DType::F16),
            leaf(&k_c, dev, DType::F16),
            leaf(&v_c, dev, DType::F16),
            to_dev(&go_c, dev, DType::F16),
        );
        let og = Tensor::flash_attn(&qg, &kg, &vg, scale, false).unwrap();
        let (gg, bops) = trace_ops(ctx, || og.backward_with(&gog).unwrap());
        assert!(
            bops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
            "{label}: expected bwd_coop dispatches"
        );
        let ones = Tensor::from_vec(vec![1.0; hd], [1, 1, 1, hd]).unwrap();
        let zeros = Tensor::from_vec(vec![0.0; hd], [1, 1, 1, hd]).unwrap();
        assert_close(gg.get(&qg).unwrap(), &zeros, 1e-3, 1e-3, &format!("{label} dQ"));
        assert_close(gg.get(&kg).unwrap(), &zeros, 1e-3, 1e-3, &format!("{label} dK"));
        assert_close(gg.get(&vg).unwrap(), &ones, 1e-3, 1e-3, &format!("{label} dV"));
    }

    // 2. Direct `bwd_dq_coop` + `bwd_dkv_coop` check on `1x1` with `O = 0` (so `D = 0`, `dP = 1`, `dS = P = 1.0`,
    //    `dQ = dK = P * val * scale`, `dV = P = 1.0`), directly verifying that `bwd_dq_coop` AND `bwd_dkv_coop`
    //    both produce exact `P == 1.0` without FMA contraction even at `hd = 48, Q = K = 4000` (where FMA contraction
    //    produces `P = 5.445`, a 445% error) and with zero F32 LSE quantization ambiguity (`ln(1) = 0`).
    let be = folo_core::backend::backend(dev).unwrap();
    for &(label, hd, val) in &[
        ("eq_direct_hd16_1000", 16usize, 1000.0f32),
        ("eq_direct_hd16_4000", 16, 4000.0),
        ("eq_direct_hd48_1000", 48, 1000.0),
        ("eq_direct_hd48_4000", 48, 4000.0),
    ] {
        let scale = (hd as f32).powf(-0.5);
        let qg = to_dev(&Tensor::from_vec(vec![val; hd], [1, 1, 1, hd]).unwrap(), dev, DType::F16);
        let kg = to_dev(&Tensor::from_vec(vec![val; hd], [1, 1, 1, hd]).unwrap(), dev, DType::F16);
        let mut v_v = vec![0.0f32; hd];
        v_v[0] = 1.0;
        let vg = to_dev(&Tensor::from_vec(v_v, [1, 1, 1, hd]).unwrap(), dev, DType::F16);
        let og_zero = to_dev(&Tensor::from_vec(vec![0.0f32; hd], [1, 1, 1, hd]).unwrap(), dev, DType::F16);
        let gog = to_dev(&Tensor::from_vec(vec![1.0f32; hd], [1, 1, 1, hd]).unwrap(), dev, DType::F16);
        let lse_exact = ((hd as f32) * val * val) * scale;
        let lse_g = to_dev(&Tensor::from_vec(vec![lse_exact], [1, 1, 1]).unwrap(), dev, DType::F32);
        let fp = FlashAttnParams { scale, causal: false, past_len: 0, out_bnhd: false, save_lse: true };
        let ([dqs, dks, dvs], bops) = trace_ops(ctx, || {
            qg.with_view(|qv| {
                kg.with_view(|kv| {
                    vg.with_view(|vv| {
                        og_zero.with_view(|ov| {
                            gog.with_view(|gv| {
                                lse_g.with_view(|lv| {
                                    be.flash_attn_backward(qv, kv, vv, ov, gv, lv, &fp, [true; 3])
                                })
                            })
                        })
                    })
                })
            })
            .unwrap()
        });
        assert!(
            bops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop"),
            "{label}: expected bwd_coop dispatches"
        );
        let dq = Tensor::from_storage(dqs.unwrap(), Shape::new(&[1, 1, 1, hd])).unwrap();
        let dk = Tensor::from_storage(dks.unwrap(), Shape::new(&[1, 1, 1, hd])).unwrap();
        let dv = Tensor::from_storage(dvs.unwrap(), Shape::new(&[1, 1, 1, hd])).unwrap();
        let want_qk = Tensor::from_vec(vec![val * scale; hd], [1, 1, 1, hd]).unwrap();
        let want_v = Tensor::from_vec(vec![1.0; hd], [1, 1, 1, hd]).unwrap();
        assert_close(&dq, &want_qk, 1e-2, 2e-3, &format!("{label} dQ"));
        assert_close(&dk, &want_qk, 1e-2, 2e-3, &format!("{label} dK"));
        assert_close(&dv, &want_v, 1e-3, 1e-3, &format!("{label} dV"));
    }
}
