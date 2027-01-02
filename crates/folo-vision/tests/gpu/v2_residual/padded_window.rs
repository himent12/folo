//! Padded multi-scale `VitBlock` / `VitStaBackbone` windows on key-masked FlashAttention-2: CPU parity, AMP,
//! `grad_checkpoint`, 8-buffer cap, dispatch traces, and `ForwardPlans` replay.

use super::*;

#[test]
fn v2_vit_padded_window_key_mask_flash_attn_parity_amp_ckpt_and_plans() {
    with_locked_gpu(|dev, ctx| {
        let has_f16 = folo_core::backend::computes_f16(dev);
        let has_tc = ctx.tensor_cores();

        // 1. Standalone VitBlock (`dim=192, heads=3 -> hd=64, ws=10, num_reg=4`) on non-divisible
        //    multi-scale grids `(38×38)` and `(14×12)`: F32 & F16 fwd+bwd parity vs CPU + masked FlashAttention-2.
        for &(b, gh, gw, tag) in &[(1usize, 38usize, 38usize, "38x38"), (2, 14, 12, "14x12")] {
            let mut rng = Rng::seed(9501 + gh as u64);
            let blk_cpu = VitBlock::new(192, 3, 2, 10, &mut Init::new(&mut rng)).unwrap();
            fill_non_zero_bias(&blk_cpu, 9502 + gh as u64);
            let x_c = Tensor::randn([b, 4 + gh * gw, 192], 0.0, 0.35, &mut rng);
            let go_c = Tensor::randn([b, 4 + gh * gw, 192], 0.0, 0.35, &mut rng);
            let xc = x_c.detach().requires_grad_();
            let yc = blk_cpu.forward_tokens(&xc, gh, gw, 4, DType::F32).unwrap();
            let gc = yc.backward_with(&go_c).unwrap();

            let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
            for &attn_dt in dtypes {
                let mut blk_gpu =
                    VitBlock::new(192, 3, 2, 10, &mut Init::new(&mut Rng::seed(9501 + gh as u64))).unwrap();
                copy_module_state(&blk_gpu, &blk_cpu);
                blk_gpu.to_device(dev).unwrap();
                let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
                let go_g = go_c.to_device(dev).unwrap();

                let (yg, fwd_ops) =
                    trace_ops(&ctx, || blk_gpu.forward_tokens(&xg, gh, gw, 4, attn_dt).unwrap());
                let (gg, bwd_ops) = trace_ops(&ctx, || yg.backward_with(&go_g).unwrap());

                let (tol, ptol) = if attn_dt == DType::F16 { (2.5e-2, 6e-2) } else { (2e-3, 4e-3) };
                let lbl = format!("padded vit {tag} {attn_dt}");
                close_tensor(&yg, &yc, tol, tol, &format!("{lbl} fwd"));
                close_tensor(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), tol, tol, &format!("{lbl} dx"));
                check_param_grads(&blk_cpu, &blk_gpu, &gc, &gg, 1.0, ptol, true, &lbl);

                // The `F32` projection takes its bias before the cast to `F16`, so only `F32` attention fuses it here.
                let fused_bias = attn_dt == DType::F32;
                assert_has_ops(
                    &fwd_ops,
                    &[if fused_bias { "vit_qkv_split_bias" } else { "vit_qkv_split" }],
                    &lbl,
                );
                if attn_dt == DType::F16 && has_tc {
                    assert_has_ops(&fwd_ops, &["flash_attn_fwd_coop_mask_lse"], &lbl);
                    assert_has_ops(&bwd_ops, &["flash_attn_bwd_dq_coop", "flash_attn_bwd_dkv_coop"], &lbl);
                } else {
                    assert!(
                        fwd_ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.contains("_mask_lse")),
                        "{lbl}: missing masked flash_attn fwd in {fwd_ops:?}"
                    );
                }
                assert!(bwd_ops.iter().any(|o| o.starts_with("flash_attn_bwd_d_ld")), "{lbl}: {bwd_ops:?}");
                assert_has_ops(
                    &bwd_ops,
                    &[if fused_bias { "vit_qkv_pack_bias_bwd" } else { "vit_qkv_pack_bwd" }],
                    &lbl,
                );
                assert!(
                    !fwd_ops.contains(&"softmax") && !bwd_ops.contains(&"softmax_bwd"),
                    "{lbl}: unfused softmax"
                );
            }
        }

        // 2. VitStaBackbone (`dim=128, heads=2 -> hd=64, ws=10, num_reg=4`) on non-divisible `192×224`.
        let spec = VitBackboneSpec {
            name: "test_pad_reg4",
            dim: 128,
            depth: 2,
            heads: 2,
            mlp_ratio: 2,
            patch_size: 16,
            base_grid: 8,
            window_size: 10,
            global_layers: [1, 1, 1, 1],
            num_global_layers: 1,
            tap_layers: [0, 1, 1],
            sta_channels: [16, 32, 32],
            num_register_tokens: 4,
        };
        let x_img =
            Tensor::rand_uniform([2, 3, 192, 224], 0.0, 1.0, &mut Rng::seed(9512)).to_device(dev).unwrap();

        let modes: &[(bool, Option<u32>, &str)] = if has_f16 {
            &[(false, None, "F32"), (true, None, "AMP"), (true, Some(8), "AMP 8-buf")]
        } else {
            &[(false, None, "F32"), (false, Some(8), "F32 8-buf")]
        };
        for &(use_amp, cap, mlbl) in modes {
            let _cap_guard = cap.map(|n| StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(n))));
            let (scale, tol) = if use_amp { (1024.0, 2e-2) } else { (1.0, 5e-4) };
            let (fwd_ops, bwd_ops) = check_vit_sta_ckpt(
                &ctx,
                dev,
                spec,
                (9510, 9511),
                &x_img,
                use_amp,
                scale,
                (tol, tol),
                &format!("padded vit_sta {mlbl}"),
            );
            assert!(
                fwd_ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask")),
                "{mlbl} ckpt fwd: missing masked flash_attn without lse in {fwd_ops:?}"
            );
            assert!(
                bwd_ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask_lse"))
                    && bwd_ops.iter().any(|o| o.starts_with("flash_attn_bwd_d_ld")),
                "{mlbl} ckpt bwd: missing recompute/bwd masked flash_attn in {bwd_ops:?}"
            );
            assert_has_ops(&fwd_ops, &["vit_qkv_split_bias"], mlbl);
            assert_has_ops(&bwd_ops, &["vit_qkv_pack_bias_bwd"], mlbl);
            assert!(
                !fwd_ops.contains(&"softmax")
                    && !bwd_ops.contains(&"softmax")
                    && !bwd_ops.contains(&"softmax_bwd")
            );
        }

        // 3. Full `FoloV2Model` (`vit_t`, ws=10) on non-divisible `192×224` (`12×14` padded grid):
        //    `ForwardPlans` bit-identical replay exercising cached mask reuse + masked FlashAttention-2.
        let ops = check_v2_vit_plan_replays(&ctx, dev, 9520, 192, 224, "FoloV2Model padded vit_t");
        assert!(
            ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask"))
                && !ops.contains(&"softmax"),
            "FoloV2Model padded vit_t ops: {ops:?}"
        );
    });
}
