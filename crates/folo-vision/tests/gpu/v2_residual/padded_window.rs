//! Padded multi-scale `VitBlock` / `VitStaBackbone` windows on key-masked FlashAttention-2: CPU parity, AMP,
//! `grad_checkpoint`, 8-buffer cap, dispatch traces, and `ForwardPlans` replay.

use super::*;

#[test]
fn v2_vit_padded_window_key_mask_flash_attn_parity_amp_ckpt_and_plans() {
    use folo_core::with_autocast;
    use folo_vision::model::v2::{VitBackboneSpec, VitStaBackbone};

    with_locked_gpu(|dev, ctx| {
        let has_f16 = folo_core::backend::computes_f16(dev);
        let has_tc = ctx.tensor_cores();

        // 1. Standalone VitBlock (`dim=192, heads=3 -> hd=64, ws=10, num_reg=4`) on non-divisible
        //    multi-scale grids `(38×38)` (608×608 -> 4×4=16 windows, seq=104) and `(14×12)` (2×2=4
        //    rectangular windows, seq=104): F32 & F16 fwd+bwd parity vs CPU + masked FlashAttention-2
        //    dispatch trace with zero materialized `softmax` dispatches.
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
                folo_core::with_no_grad(|| {
                    for ((_, dst), (_, src)) in
                        blk_gpu.named_parameters().into_iter().zip(blk_cpu.named_parameters())
                    {
                        dst.copy_from(&src).unwrap();
                    }
                });
                blk_gpu.to_device(dev).unwrap();
                let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
                let go_g = go_c.to_device(dev).unwrap();

                ctx.trace_begin();
                let yg = blk_gpu.forward_tokens(&xg, gh, gw, 4, attn_dt).unwrap();
                let fwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

                ctx.trace_begin();
                let gg = yg.backward_with(&go_g).unwrap();
                let bwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

                let tol = if attn_dt == DType::F16 { 2.5e-2 } else { 2e-3 };
                close_tensor(&yg, &yc, tol, tol, &format!("padded vit {tag} {attn_dt} fwd"));
                close_tensor(
                    gg.get(&xg).unwrap(),
                    gc.get(&xc).unwrap(),
                    tol,
                    tol,
                    &format!("padded vit {tag} {attn_dt} dx"),
                );
                for ((name, pc), (_, pg)) in
                    blk_cpu.named_parameters().into_iter().zip(blk_gpu.named_parameters())
                {
                    close_tensor(
                        gg.get(&pg).unwrap(),
                        gc.get(&pc).unwrap(),
                        if attn_dt == DType::F16 { 6e-2 } else { 4e-3 },
                        if attn_dt == DType::F16 { 6e-2 } else { 4e-3 },
                        &format!("padded vit {tag} {attn_dt} {name}"),
                    );
                }

                // The `F32` projection takes its bias before the cast to `F16`, so only `F32` attention fuses it here.
                let fused_bias = attn_dt == DType::F32;
                let split = if fused_bias { "vit_qkv_split_bias" } else { "vit_qkv_split" };
                assert!(fwd_ops.contains(&split), "{tag} {attn_dt}: {fwd_ops:?}");
                if attn_dt == DType::F16 && has_tc {
                    assert!(
                        fwd_ops.contains(&"flash_attn_fwd_coop_mask_lse"),
                        "{tag} F16 TC: expected flash_attn_fwd_coop_mask_lse in {fwd_ops:?}"
                    );
                    assert!(
                        bwd_ops.contains(&"flash_attn_bwd_dq_coop")
                            && bwd_ops.contains(&"flash_attn_bwd_dkv_coop"),
                        "{tag} F16 TC: expected bwd_coop in {bwd_ops:?}"
                    );
                } else {
                    assert!(
                        fwd_ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.contains("_mask_lse")),
                        "{tag} {attn_dt}: missing masked flash_attn fwd in {fwd_ops:?}"
                    );
                }
                assert!(
                    bwd_ops.iter().any(|o| o.starts_with("flash_attn_bwd_d_ld")),
                    "{tag} {attn_dt}: {bwd_ops:?}"
                );
                let pack = if fused_bias { "vit_qkv_pack_bias_bwd" } else { "vit_qkv_pack_bwd" };
                assert!(bwd_ops.contains(&pack), "{tag} {attn_dt}: {bwd_ops:?}");
                assert!(!fwd_ops.contains(&"softmax"), "{tag} {attn_dt}: unfused softmax in {fwd_ops:?}");
                assert!(
                    !bwd_ops.contains(&"softmax_bwd"),
                    "{tag} {attn_dt}: unfused softmax_bwd in {bwd_ops:?}"
                );
            }
        }

        // 2. VitStaBackbone (`dim=128, heads=2 -> hd=64, ws=10, num_reg=4`) on non-divisible `192×224`
        //    (`12×14` patch grid -> 2×2=4 padded windows, seq=104): F32 & F16 AMP + GradScaler(1024) +
        //    `grad_checkpoint` parity + 8-buffer cap consistency + dispatch traces.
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
        let build_bb = |ckpt: bool| {
            let mut bb =
                VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut Init::new(&mut Rng::seed(9510))).unwrap();
            fill_non_zero_bias(&bb, 9511);
            bb.set_grad_checkpoint(ckpt);
            bb.to_device(dev).unwrap();
            bb.train();
            bb
        };
        let x_img =
            Tensor::rand_uniform([2, 3, 192, 224], 0.0, 1.0, &mut Rng::seed(9512)).to_device(dev).unwrap();
        let run_pyr = |bb: &VitStaBackbone, inp: &Tensor| {
            let (p2, p3, p4, p5, gs) = bb.forward_pyramid(inp).unwrap();
            let term = |t: &Tensor| {
                let f = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
                f.mul(&f).unwrap().mean_all().unwrap()
            };
            term(&p2)
                .add(&term(&p3))
                .unwrap()
                .add(&term(&p4))
                .unwrap()
                .add(&term(&p5))
                .unwrap()
                .add(&term(&gs))
                .unwrap()
        };

        let modes: &[(bool, Option<u32>, &str)] = if has_f16 {
            &[(false, None, "F32"), (true, None, "AMP"), (true, Some(8), "AMP 8-buf")]
        } else {
            &[(false, None, "F32"), (false, Some(8), "F32 8-buf")]
        };
        for &(use_amp, cap, mlbl) in modes {
            let _cap_guard = cap.map(|n| StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(n))));
            let bb_ref = build_bb(false);
            let bb_ck = build_bb(true);
            let (xr, xc) = (x_img.detach().requires_grad_(), x_img.detach().requires_grad_());
            let loss_r = with_autocast(use_amp, || run_pyr(&bb_ref, &xr));
            ctx.trace_begin();
            let loss_c = with_autocast(use_amp, || run_pyr(&bb_ck, &xc));
            let fwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

            let scale = if use_amp { 1024.0f32 } else { 1.0f32 };
            let g_ref = loss_r.mul_scalar(scale).unwrap().backward().unwrap();
            ctx.trace_begin();
            let g_ck = loss_c.mul_scalar(scale).unwrap().backward().unwrap();
            let bwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

            assert!(
                fwd_ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask")),
                "{mlbl} ckpt fwd: missing masked flash_attn without lse in {fwd_ops:?}"
            );
            assert!(
                bwd_ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask_lse"))
                    && bwd_ops.iter().any(|o| o.starts_with("flash_attn_bwd_d_ld")),
                "{mlbl} ckpt bwd: missing recompute/bwd masked flash_attn in {bwd_ops:?}"
            );
            assert!(fwd_ops.contains(&"vit_qkv_split_bias"), "{mlbl} ckpt fwd: {fwd_ops:?}");
            assert!(bwd_ops.contains(&"vit_qkv_pack_bias_bwd"), "{mlbl} ckpt bwd: {bwd_ops:?}");
            assert!(!fwd_ops.contains(&"softmax") && !bwd_ops.contains(&"softmax"));
            assert!(!bwd_ops.contains(&"softmax_bwd"));

            let tol = if use_amp { 2e-2 } else { 5e-4 };
            let unscale = |t: &Tensor| t.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / scale).unwrap();
            close_tensor(&loss_c, &loss_r, tol, tol, &format!("padded vit_sta {mlbl} loss"));
            close_tensor(
                &unscale(g_ck.get(&xc).unwrap()),
                &unscale(g_ref.get(&xr).unwrap()),
                tol,
                tol,
                &format!("padded vit_sta {mlbl} dx"),
            );
            for ((name, pr), (_, pc)) in bb_ref.named_parameters().into_iter().zip(bb_ck.named_parameters()) {
                if let (Some(gr), Some(gc)) = (g_ref.get(&pr), g_ck.get(&pc)) {
                    close_tensor(
                        &unscale(gc),
                        &unscale(gr),
                        tol,
                        tol,
                        &format!("padded vit_sta {mlbl} {name}"),
                    );
                }
            }
        }

        // 3. Full `FoloV2Model` (`vit_t`, ws=10) on non-divisible `192×224` (`12×14` padded grid):
        //    `ForwardPlans` bit-identical replay exercising cached mask reuse + masked FlashAttention-2.
        let _ng = no_grad();
        let vit_cfg = FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into()));
        let mut vit_m = FoloV2Model::with_rng(vit_cfg, &mut Rng::seed(9520)).unwrap();
        vit_m.eval();
        vit_m.fuse().unwrap();
        vit_m.to_device(dev).unwrap();
        let x_plan =
            Tensor::rand_uniform([1, 3, 192, 224], 0.0, 1.0, &mut Rng::seed(9521)).to_device(dev).unwrap();
        ctx.trace_begin();
        let ref_out = vit_m.forward(&x_plan).unwrap();
        let ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
        assert!(
            ops.iter().any(|o| o.starts_with("flash_attn_fwd_") && o.ends_with("_mask")),
            "FoloV2Model padded vit_t missing masked flash_attn: {ops:?}"
        );
        assert!(!ops.contains(&"softmax"), "FoloV2Model padded vit_t materialized softmax: {ops:?}");

        let ref_bits: Vec<u32> =
            ref_out.cls_raw.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        vit_m.set_forward_plans(true);
        for _ in 0..4 {
            let out = vit_m.forward(&x_plan).unwrap();
            let bits: Vec<u32> = out.cls_raw.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(bits, ref_bits, "FoloV2Model padded vit_t ForwardPlans replay must be bit-identical");
        }
        assert!(
            vit_m.plan_replays() >= 2 && vit_m.plan_refusal().is_none(),
            "FoloV2Model padded vit_t replays={} refusal={:?}",
            vit_m.plan_replays(),
            vit_m.plan_refusal()
        );
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    });
}
