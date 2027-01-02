//! Padded multi-scale `VitBlock`/`VitStaBackbone` key-masked FlashAttention-2 and `qkv` bias precision/rounding tests.

use super::*;

const LAYOUTS: &[(usize, usize, usize, usize)] = &[(0, 8, 8, 0), (4, 8, 8, 4), (10, 14, 12, 4)];

fn set(t: &Tensor, v: Vec<f32>) {
    t.copy_from(&Tensor::from_vec(v, t.dims()).unwrap()).unwrap();
}
fn fill(t: &Tensor, v: f32) {
    set(t, vec![v; t.numel()]);
}
fn constant_qkv(blk: &VitBlock, proj: f32, bias: f32) {
    folo_core::with_no_grad(|| {
        fill(blk.norm1.weight.as_ref().unwrap(), 0.0);
        fill(blk.norm1.bias.as_ref().unwrap(), 1.0);
        let d = blk.dim;
        set(&blk.qkv.weight, (0..3 * d * d).map(|i| if i % d == 0 { proj } else { 0.0 }).collect());
        fill(blk.qkv.bias.as_ref().unwrap(), bias);
    });
}
fn attention_only(blk: &VitBlock) {
    folo_core::with_no_grad(|| {
        let d = blk.dim;
        set(&blk.proj.weight, (0..d * d).map(|i| f32::from(i % (d + 1) == 0)).collect());
        fill(blk.proj.bias.as_ref().unwrap(), 0.0);
        fill(&blk.ls1, 1.0);
        fill(&blk.fc2.weight, 0.0);
        fill(blk.fc2.bias.as_ref().unwrap(), 0.0);
    });
}
fn bits(t: &Tensor) -> Vec<u32> {
    t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect()
}

#[test]
fn v2_vit_padded_window_key_mask_flash_attn_parity_amp_ckpt_and_plans() {
    with_locked_gpu(|dev, ctx| {
        let (has_f16, has_tc) = (folo_core::backend::computes_f16(dev), ctx.tensor_cores());
        let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };

        for &(b, gh, gw, tag) in &[(1usize, 38usize, 38usize, "38x38"), (2, 14, 12, "14x12")] {
            let mut rng = Rng::seed(9501 + gh as u64);
            let blk_cpu = VitBlock::new(192, 3, 2, 10, &mut Init::new(&mut rng)).unwrap();
            fill_non_zero_bias(&blk_cpu, 9502 + gh as u64);
            let (x_c, go_c) = (
                Tensor::randn([b, 4 + gh * gw, 192], 0., 0.35, &mut rng),
                Tensor::randn([b, 4 + gh * gw, 192], 0., 0.35, &mut rng),
            );
            let xc = x_c.detach().requires_grad_();
            let yc = blk_cpu.forward_tokens(&xc, gh, gw, 4, DType::F32).unwrap();
            let gc = yc.backward_with(&go_c).unwrap();

            for &attn_dt in dtypes {
                let mut blk_gpu =
                    VitBlock::new(192, 3, 2, 10, &mut Init::new(&mut Rng::seed(9501 + gh as u64))).unwrap();
                copy_module_state(&blk_gpu, &blk_cpu);
                blk_gpu.to_device(dev).unwrap();
                let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
                let (yg, fops) = trace_ops(&ctx, || blk_gpu.forward_tokens(&xg, gh, gw, 4, attn_dt).unwrap());
                let (gg, bops) = trace_ops(&ctx, || yg.backward_with(&go_c.to_device(dev).unwrap()).unwrap());

                let (tol, ptol) = if attn_dt == DType::F16 { (2.5e-2, 6e-2) } else { (2e-3, 4e-3) };
                let lbl = format!("padded {tag} {attn_dt}");
                close_tensor(&yg, &yc, tol, tol, &lbl);
                close_tensor(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), tol, tol, &lbl);
                check_param_grads(&blk_cpu, &blk_gpu, &gc, &gg, 1.0, ptol, true, &lbl);

                let fused_bias = attn_dt == DType::F32;
                assert_has_ops(
                    &fops,
                    &[if fused_bias { "vit_qkv_split_bias" } else { "vit_qkv_split" }],
                    &lbl,
                );
                if attn_dt == DType::F16 && has_tc {
                    assert_has_ops(&fops, &["flash_attn_fwd_coop_mask_lse"], &lbl);
                    assert_has_ops(&bops, &["flash_attn_bwd_dq_coop", "flash_attn_bwd_dkv_coop"], &lbl);
                } else {
                    assert!(
                        fops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.contains("_mask_lse")),
                        "{lbl}"
                    );
                }
                assert!(bops.iter().any(|o| o.starts_with("flash_attn_bwd_d_ld")));
                assert_has_ops(
                    &bops,
                    &[if fused_bias { "vit_qkv_pack_bias_bwd" } else { "vit_qkv_pack_bwd" }],
                    &lbl,
                );
                assert!(!fops.contains(&"softmax") && !bops.contains(&"softmax_bwd"));
            }
        }

        let spec = test_vit_spec("test_pad_reg4", 128, 2, 2, 8, 10, [1, 1, 1, 1], 1, [0, 1, 1]);
        let x_img =
            Tensor::rand_uniform([2, 3, 192, 224], 0., 1., &mut Rng::seed(9512)).to_device(dev).unwrap();
        let modes: &[(bool, Option<u32>, &str)] = if has_f16 {
            &[(false, None, "F32"), (true, None, "AMP"), (true, Some(8), "AMP 8-buf")]
        } else {
            &[(false, None, "F32"), (false, Some(8), "F32 8-buf")]
        };
        for &(use_amp, cap, mlbl) in modes {
            let _cap_guard = cap.map(|n| StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(n))));
            let (scale, tol) = if use_amp { (1024.0, 2e-2) } else { (1.0, 5e-4) };
            let (fops, bops) =
                check_vit_sta_ckpt(&ctx, dev, spec, (9510, 9511), &x_img, use_amp, scale, (tol, tol), mlbl);
            assert!(fops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask")));
            assert!(
                bops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask_lse"))
                    && bops.iter().any(|o| o.starts_with("flash_attn_bwd_d_ld"))
            );
            assert_has_ops(&fops, &["vit_qkv_split_bias"], mlbl);
            assert_has_ops(&bops, &["vit_qkv_pack_bias_bwd"], mlbl);
            assert!(
                !fops.contains(&"softmax") && !bops.contains(&"softmax") && !bops.contains(&"softmax_bwd")
            );
        }

        let ops = check_v2_vit_plan_replays(&ctx, dev, 9520, 192, 224, "FoloV2Model padded vit_t");
        assert!(
            ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask"))
                && !ops.contains(&"softmax")
        );
    });
}

#[test]
fn v2_vit_qkv_bias_checkpoint_rounding_f32_grad_and_pre_narrow_addition() {
    with_locked_gpu(|dev, ctx| {
        let has_f16 = folo_core::backend::computes_f16(dev);
        let amp_list: &[bool] = if has_f16 { &[false, true] } else { &[false] };
        let mut wrong = Vec::new();
        for (window_size, (h, w)) in [(4usize, (128usize, 128usize)), (10, (192, 224))] {
            let spec = test_vit_spec("test_qkv_bias", 64, 3, 4, 4, window_size, [1, 1, 1, 1], 1, [0, 1, 2]);
            let x = Tensor::rand_uniform([2, 3, h, w], 0., 1., &mut Rng::seed(9601)).to_device(dev).unwrap();
            for (cancel, &amp) in [false, true].into_iter().flat_map(|c| amp_list.iter().map(move |a| (c, a)))
            {
                let run = |ckpt: bool| {
                    let mut bb =
                        VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut Init::new(&mut Rng::seed(9602)))
                            .unwrap();
                    fill_non_zero_bias(&bb, 9603);
                    if cancel {
                        bb.blocks.items().iter().for_each(|b| constant_qkv(b, -1024.0, 1024.25));
                    }
                    bb.set_grad_checkpoint(ckpt);
                    bb.to_device(dev).unwrap();
                    bb.train();
                    let (outs, ops) =
                        trace_ops(&ctx, || with_autocast(amp, || bb.forward_pyramid(&x).unwrap()));
                    let arr = [outs.0, outs.1, outs.2, outs.3, outs.4];
                    let g = pyr_mean_sq_f32((
                        arr[0].clone(),
                        arr[1].clone(),
                        arr[2].clone(),
                        arr[3].clone(),
                        arr[4].clone(),
                    ))
                    .backward()
                    .unwrap();
                    let grads: Vec<_> = bb
                        .named_parameters()
                        .into_iter()
                        .filter(|(n, _)| n.starts_with("block"))
                        .map(|(n, p)| (n, bits(g.get(&p).unwrap())))
                        .collect();
                    (arr.map(|t| bits(&t)), grads, ops)
                };
                let what = format!("ws={window_size} cancel={cancel} amp={amp}");
                let ((out, grads, ops), (out_ck, grads_ck, ops_ck)) = (run(false), run(true));
                for (i, (a, b)) in out.iter().zip(&out_ck).enumerate() {
                    if a != b {
                        wrong.push(format!("{what}: out {i} differs"));
                    }
                }
                assert!(grads.len() > 30);
                wrong.extend(
                    grads
                        .iter()
                        .zip(&grads_ck)
                        .filter(|(a, b)| a != b)
                        .map(|(a, _)| format!("{what}: grad {}", a.0)),
                );
                for o in [&ops, &ops_ck] {
                    if !o.contains(&"vit_qkv_split_bias") || o.contains(&"vit_qkv_split") {
                        wrong.push(format!("{what}: bias not fused"));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        assert!(ctx.kernels_without_registry().is_empty());

        if !has_f16 {
            return;
        }
        // Unfused 7-slot qkv bias gradient must accumulate in F32 (not overflow F16)
        if ctx.caps().max_storage_buffers >= 8 {
            for &(ws, gh, gw, num_reg) in LAYOUTS {
                let mut blk = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9611))).unwrap();
                fill_non_zero_bias(&blk, 9612);
                attention_only(&blk);
                blk.to_device(dev).unwrap();
                let n = num_reg + gh * gw;
                let (x, go) = (
                    Tensor::randn([2, n, 64], 0., 0.5, &mut Rng::seed(9613)).to_device(dev).unwrap(),
                    Tensor::full([2, n, 64], 2048.0).to_device(dev).unwrap(),
                );
                let run = |cap: Option<u32>| {
                    let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(cap));
                    let x = x.detach().requires_grad_();
                    let (y, ops) = trace_ops(&ctx, || {
                        with_autocast(true, || blk.forward_tokens(&x, gh, gw, num_reg, DType::F16)).unwrap()
                    });
                    let g = y.backward_with(&go).unwrap();
                    (
                        y,
                        ops.contains(&"vit_qkv_split_bias"),
                        g.get(&x).unwrap().clone(),
                        g.get(&blk.qkv.weight).unwrap().clone(),
                        g.get(blk.qkv.bias.as_ref().unwrap()).unwrap().clone(),
                    )
                };
                let ((y, f, dx, dw, db), (y7, f7, dx7, dw7, db7)) = (run(None), run(Some(7)));
                assert!(f && !f7 && f32s(&db7).iter().any(|v| v.abs() > 65504.0));
                close_tensor(&y7, &y, 2e-2, 2e-2, "7-slot y");
                for (got, want) in [(&dx7, &dx), (&dw7, &dw), (&db7, &db)] {
                    close_scale(&f32s(got), &f32s(want), 0.0, 1e-2, true, "7-slot grad");
                }
            }
        }

        // F32 weights + F16 attention adds qkv bias before narrowing (65536 - 65535.5 = 0.5)
        for &(ws, gh, gw, num_reg) in LAYOUTS {
            let cpu = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9621))).unwrap();
            constant_qkv(&cpu, 65536.0, -65535.5);
            attention_only(&cpu);
            let mut blk = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9621))).unwrap();
            copy_module_state(&blk, &cpu);
            blk.to_device(dev).unwrap();
            let mut rng = Rng::seed(9622);
            let n = num_reg + gh * gw;
            let (x_c, go) =
                (Tensor::randn([2, n, 64], 0., 0.5, &mut rng), Tensor::randn([2, n, 64], 0., 0.5, &mut rng));
            let y_c = cpu.forward_tokens(&x_c, gh, gw, num_reg, DType::F32).unwrap();
            let g_c = y_c.backward_with(&go).unwrap();
            let x = x_c.to_device(dev).unwrap();
            let y = blk.forward_tokens(&x, gh, gw, num_reg, DType::F16).unwrap();
            let y_ng =
                folo_core::with_no_grad(|| blk.forward_tokens(&x, gh, gw, num_reg, DType::F16)).unwrap();
            close_tensor(&y, &y_c, 2e-3, 2e-3, "pre-narrow train");
            close_tensor(&y_ng, &y_c, 2e-3, 2e-3, "pre-narrow eval");
            let g = y.backward_with(&go.to_device(dev).unwrap()).unwrap();
            close_scale(
                &f32s(g.get(blk.qkv.bias.as_ref().unwrap()).unwrap()),
                &f32s(g_c.get(cpu.qkv.bias.as_ref().unwrap()).unwrap()),
                1e-2,
                2e-2,
                true,
                "pre-narrow d_bias",
            );
        }
    });
}
