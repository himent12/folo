//! Padded multi-scale `VitBlock`/`VitStaBackbone` key-masked FlashAttention-2 tests.

use super::*;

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
