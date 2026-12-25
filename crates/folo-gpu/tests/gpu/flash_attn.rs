//! FlashAttention GPU parity (F32, F16 non-TC, F16 TC), `GradScaler(65536)` safety, finite-difference
//! grad check, `ForwardPlans` replay, `MultiHeadAttention` dispatch audit, and VRAM materialisation check.

use folo_core::rng::Rng;
use folo_core::{DType, Error as CoreError, Tensor, autocast, with_no_grad};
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
        (1, 2, 576, 576, 48, false, 0, true),
        (1, 2, 16, 24, 64, true, 8, true),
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
                if nq.max(nkv) > 512 {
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
            }
            assert_close(gg.get(&qg).unwrap(), gr.get(&q_c).unwrap(), bt, bt, &format!("{tag} dQ"));
            assert_close(gg.get(&kg).unwrap(), gr.get(&k_c).unwrap(), bt, bt, &format!("{tag} dK"));
            assert_close(gg.get(&vg).unwrap(), gr.get(&v_c).unwrap(), bt, bt, &format!("{tag} dV"));
        }
    }

    // 4. GradScaler(65536.0) AMP overflow safety on both F16 bwd_scalar (N <= 512) and F16 bwd_coop (N > 512).
    if tc.has_tc() {
        for &(b, h, n, hd) in &[(2usize, 4usize, 64usize, 48usize), (1, 1, 520, 48)] {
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

            let (q16, k16, v16) = (
                leaf(&q_c, tc.dev_tc, DType::F16),
                leaf(&k_c, tc.dev_tc, DType::F16),
                leaf(&v_c, tc.dev_tc, DType::F16),
            );
            let loss_scale = 65536.0f32;
            let o16 = Tensor::flash_attn(&q16, &k16, &v16, scale, false).unwrap();
            let (gs, bops) = trace_ops(&tc.ctx_tc, || {
                o16.backward_with(&to_dev(&go_c.mul_scalar(loss_scale).unwrap(), tc.dev_tc, DType::F16))
                    .unwrap()
            });
            if n > 512 {
                assert!(
                    bops.iter().any(|o| o.name == "flash_attn_bwd_dq_coop")
                        && bops.iter().any(|o| o.name == "flash_attn_bwd_dkv_coop")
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
                    &format!("GradScaler F16 TC n={n} {name}"),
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
