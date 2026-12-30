//! Real-GPU parity, dispatch-trace, and `ForwardPlans` tests for fused `norm_res_fwd` and `gated_res_add`
//! in FOLO v2 attention blocks (`AreaAttentionBlock`, `AifiBlock`, `VitBlock`, and `FoloModelV2`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::{Forward, Module};
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::vit_backbone::VitBlock;
use folo_vision::model::v2::{
    AifiBlock, AreaAttentionBlock, CDN_ATTN_MASK_VALUE, FoloV2Config, FoloV2Model, SparseRefineLayer,
};

use crate::common::gpu::{close_scale, close_tensor, f32s, with_locked_gpu};

mod padded_window;
mod qkv_bias;

fn fill_non_zero_bias(m: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
    folo_core::with_no_grad(|| {
        for (name, p) in m.named_parameters() {
            if name.ends_with(".bias")
                || name.ends_with("gamma1")
                || name.ends_with("gamma2")
                || name.ends_with("ls1")
                || name.ends_with("ls2")
            {
                let v: Vec<f32> = (0..p.numel()).map(|_| (rng.next_f32() - 0.5) * 0.4).collect();
                p.copy_from(&Tensor::from_vec(v, p.dims()).unwrap()).unwrap();
            }
        }
    });
}

#[test]
fn v2_area_attn_aifi_and_vit_fused_residuals_match_cpu_and_trace() {
    with_locked_gpu(|dev, ctx| {
        let _ng = no_grad();
        let has_8 = ctx.caps().max_storage_buffers >= 8;
        let has_f16 = folo_core::backend::computes_f16(dev);
        let dtypes: &[DType] = if has_f16 { &[DType::F32, DType::F16] } else { &[DType::F32] };
        let mut rng = Rng::seed(9201);

        // 1. AreaAttentionBlock: GPU F32 & F16 parity vs CPU + `gated_res_add` trace.
        let area_cpu = AreaAttentionBlock::new(32, 2, 4, &mut Init::new(&mut rng)).unwrap();
        fill_non_zero_bias(&area_cpu, 9202);
        area_cpu.eval();
        let x_area = Tensor::randn([2, 32, 8, 8], 0.0, 0.5, &mut rng);
        let want_area = area_cpu.forward(&x_area).unwrap();

        for &dt in dtypes {
            let mut blk = AreaAttentionBlock::new(32, 2, 4, &mut Init::new(&mut Rng::seed(9201))).unwrap();
            for ((_, dst), (_, src)) in blk.named_parameters().into_iter().zip(area_cpu.named_parameters()) {
                dst.copy_from(&src).unwrap();
            }
            for ((_, dst), (_, src)) in blk.named_buffers().into_iter().zip(area_cpu.named_buffers()) {
                dst.copy_from(&src).unwrap();
            }
            blk.eval();
            blk.to_device(dev).unwrap();
            if dt == DType::F16 {
                blk.to_dtype(DType::F16).unwrap();
            }
            let xg = x_area.to_device(dev).unwrap().to_dtype(dt).unwrap();
            ctx.trace_begin();
            let got = blk.forward(&xg).unwrap();
            let ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
            assert_eq!(got.dtype(), dt);
            assert!(
                ops.contains(&"gated_res_add"),
                "AreaAttentionBlock {dt}: missing gated_res_add in {ops:?}"
            );
            let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
            close_tensor(
                &got.to_dtype(DType::F32).unwrap(),
                &want_area,
                tol,
                tol,
                &format!("area_attn {dt}"),
            );
        }

        // 2. AifiBlock: GPU F32 & F16 parity vs CPU + `norm_res_fwd` & `gated_res_add` traces.
        let aifi_cpu = AifiBlock::new(32, 2, &mut Init::new(&mut rng)).unwrap();
        fill_non_zero_bias(&aifi_cpu, 9203);
        aifi_cpu.eval();
        let x_aifi = Tensor::randn([2, 32, 4, 4], 0.0, 0.5, &mut rng);
        let want_aifi = aifi_cpu.forward(&x_aifi).unwrap();

        for &dt in dtypes {
            let mut blk = AifiBlock::new(32, 2, &mut Init::new(&mut Rng::seed(9201))).unwrap();
            for ((_, dst), (_, src)) in blk.named_parameters().into_iter().zip(aifi_cpu.named_parameters()) {
                dst.copy_from(&src).unwrap();
            }
            blk.eval();
            blk.to_device(dev).unwrap();
            if dt == DType::F16 {
                blk.to_dtype(DType::F16).unwrap();
            }
            let xg = x_aifi.to_device(dev).unwrap().to_dtype(dt).unwrap();
            ctx.trace_begin();
            let got = blk.forward(&xg).unwrap();
            let ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
            assert_eq!(got.dtype(), dt);
            if has_8 {
                assert!(ops.contains(&"norm_res_fwd"), "AifiBlock {dt}: missing norm_res_fwd in {ops:?}");
            }
            assert!(ops.contains(&"gated_res_add"), "AifiBlock {dt}: missing gated_res_add in {ops:?}");
            let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
            close_tensor(&got.to_dtype(DType::F32).unwrap(), &want_aifi, tol, tol, &format!("aifi {dt}"));
        }

        // 3. VitBlock: GPU F32 & F16 attention parity vs CPU + `norm_res_fwd` & `gated_res_add` traces.
        let vit_cpu = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut rng)).unwrap();
        fill_non_zero_bias(&vit_cpu, 9204);
        vit_cpu.eval();
        let x_vit = Tensor::randn([2, 16, 64], 0.0, 0.5, &mut rng);
        let want_vit = vit_cpu.forward_tokens(&x_vit, 4, 4, 0, DType::F32).unwrap();

        for &dt in dtypes {
            let mut blk = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut Rng::seed(9201))).unwrap();
            for ((_, dst), (_, src)) in blk.named_parameters().into_iter().zip(vit_cpu.named_parameters()) {
                dst.copy_from(&src).unwrap();
            }
            blk.eval();
            blk.to_device(dev).unwrap();
            if dt == DType::F16 {
                blk.to_dtype(DType::F16).unwrap();
            }
            let xg = x_vit.to_device(dev).unwrap();
            ctx.trace_begin();
            let got = blk.forward_tokens(&xg, 4, 4, 0, dt).unwrap();
            let ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
            assert_eq!(got.dtype(), DType::F32);
            if has_8 {
                assert!(ops.contains(&"norm_res_fwd"), "VitBlock {dt}: missing norm_res_fwd in {ops:?}");
            }
            assert!(ops.contains(&"bias_act_fwd"), "VitBlock {dt}: missing bias_act_fwd in {ops:?}");
            assert!(ops.contains(&"gated_res_add"), "VitBlock {dt}: missing gated_res_add in {ops:?}");
            let tol = if dt == DType::F16 { 2e-2 } else { 1e-3 };
            close_tensor(&got, &want_vit, tol, tol, &format!("vit_block {dt}"));
        }

        // 4. Full fused `FoloModelV2` (AreaAttn + AIFI): `ForwardPlans` bit-identical replay + traces.
        let cfg = FoloV2Config::new("n", 4).unwrap().with_area_attn(true).with_aifi_layers(1);
        let mut model = FoloV2Model::with_rng(cfg, &mut Rng::seed(9205)).unwrap();
        model.eval();
        model.fuse().unwrap();
        model.to_device(dev).unwrap();
        let x_img = Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut rng).to_device(dev).unwrap();
        ctx.trace_begin();
        let ref_out = model.forward(&x_img).unwrap();
        let ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
        assert!(
            ops.contains(&"gated_res_add") && (!has_8 || ops.contains(&"norm_res_fwd")),
            "FoloModelV2 ops={ops:?}"
        );

        model.set_forward_plans(true);
        let ref_bits: Vec<u32> =
            ref_out.cls_raw.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        for _ in 0..4 {
            let out = model.forward(&x_img).unwrap();
            let bits: Vec<u32> = out.cls_raw.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(bits, ref_bits, "FoloModelV2 ForwardPlans replay must be bit-identical");
        }
        assert!(
            model.plan_replays() >= 2 && model.plan_refusal().is_none(),
            "FoloModelV2 replays={} refusal={:?}",
            model.plan_replays(),
            model.plan_refusal()
        );

        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());

        // 5. VitStaBackbone GPU `grad_checkpoint` parity (pure F32 without autocast): checkpointed
        //    forward (`with_no_grad`) and backward recomputation (`with_grad`) agree on outputs & grads.
        let vit_cfg = FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into()));
        let mut m_ref = FoloV2Model::with_rng(vit_cfg.clone(), &mut Rng::seed(9206)).unwrap();
        fill_non_zero_bias(&m_ref, 9207);
        let mut m_ck = FoloV2Model::with_rng(vit_cfg, &mut Rng::seed(9206)).unwrap();
        fill_non_zero_bias(&m_ck, 9207);
        m_ref.set_grad_checkpoint(false);
        m_ck.set_grad_checkpoint(true);
        m_ref.to_device(dev).unwrap();
        m_ck.to_device(dev).unwrap();
        drop(_ng);
        m_ref.train();
        m_ck.train();
        let x_in =
            Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(9208)).to_device(dev).unwrap();
        let x_ref = x_in.detach().requires_grad_();
        let x_ck = x_in.detach().requires_grad_();
        let o_ref = m_ref.forward(&x_ref).unwrap();
        let o_ck = m_ck.forward(&x_ck).unwrap();
        close_tensor(&o_ck.box_raw, &o_ref.box_raw, 1e-4, 1e-4, "vit grad_ckpt box");
        close_tensor(&o_ck.cls_raw, &o_ref.cls_raw, 1e-4, 1e-4, "vit grad_ckpt cls");
        let loss_of = |o: &folo_vision::model::v2::HeadOutputV2| {
            o.box_raw
                .mul(&o.box_raw)
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&o.cls_raw.mul(&o.cls_raw).unwrap().mean_all().unwrap())
                .unwrap()
        };
        let g_ref = loss_of(&o_ref).backward().unwrap();
        let g_ck = loss_of(&o_ck).backward().unwrap();
        close_tensor(g_ck.get(&x_ck).unwrap(), g_ref.get(&x_ref).unwrap(), 1e-4, 1e-4, "vit grad_ckpt dx");
        for ((name, pr), (_, pc)) in m_ref.named_parameters().into_iter().zip(m_ck.named_parameters()) {
            if let (Some(gr), Some(gc)) = (g_ref.get(&pr), g_ck.get(&pc)) {
                close_tensor(gc, gr, 1e-4, 1e-4, &format!("vit grad_ckpt {name}"));
            }
        }
    });
}

#[test]
fn v2_vit_train_fusion_parity_amp_ckpt_and_traces() {
    use folo_core::with_autocast;
    use folo_vision::model::v2::{VitBackboneSpec, VitStaBackbone};

    with_locked_gpu(|dev, ctx| {
        let has_9 = ctx.caps().max_storage_buffers >= 9;
        let has_f16 = folo_core::backend::computes_f16(dev);

        // 1. Standalone VitBlock (global & divisible windowed, num_reg = 0 & 4) F32 GPU training vs CPU F32.
        for &(ws, num_reg, tag) in &[(0usize, 0usize, "global r=0"), (4, 4, "win4 r=4")] {
            let mut rng = Rng::seed(9301 + ws as u64);
            let blk_cpu = VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut rng)).unwrap();
            fill_non_zero_bias(&blk_cpu, 9302 + ws as u64);
            let mut blk_gpu =
                VitBlock::new(64, 4, 2, ws, &mut Init::new(&mut Rng::seed(9301 + ws as u64))).unwrap();
            folo_core::with_no_grad(|| {
                for ((_, dst), (_, src)) in
                    blk_gpu.named_parameters().into_iter().zip(blk_cpu.named_parameters())
                {
                    dst.copy_from(&src).unwrap();
                }
            });
            blk_gpu.to_device(dev).unwrap();

            let x_c = Tensor::randn([2, num_reg + 64, 64], 0.0, 0.4, &mut rng);
            let go_c = Tensor::randn([2, num_reg + 64, 64], 0.0, 0.4, &mut rng);
            let xc = x_c.detach().requires_grad_();
            let yc = blk_cpu.forward_tokens(&xc, 8, 8, num_reg, DType::F32).unwrap();
            let gc = yc.backward_with(&go_c).unwrap();

            let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
            let go_g = go_c.to_device(dev).unwrap();
            ctx.trace_begin();
            let yg = blk_gpu.forward_tokens(&xg, 8, 8, num_reg, DType::F32).unwrap();
            let fwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
            close_tensor(&yg, &yc, 2e-3, 2e-3, &format!("vit_block train fwd {tag}"));

            ctx.trace_begin();
            let gg = yg.backward_with(&go_g).unwrap();
            let bwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
            close_tensor(
                gg.get(&xg).unwrap(),
                gc.get(&xc).unwrap(),
                3e-3,
                3e-3,
                &format!("vit_block dx {tag}"),
            );
            for ((name, pc), (_, pg)) in
                blk_cpu.named_parameters().into_iter().zip(blk_gpu.named_parameters())
            {
                close_tensor(
                    gg.get(&pg).unwrap(),
                    gc.get(&pc).unwrap(),
                    4e-3,
                    4e-3,
                    &format!("vit_block {tag} {name}"),
                );
            }

            assert!(
                fwd_ops.contains(&"vit_qkv_split_bias"),
                "{tag}: missing vit_qkv_split_bias in {fwd_ops:?}"
            );
            assert!(
                bwd_ops.contains(&"vit_qkv_pack_bias_bwd"),
                "{tag}: missing vit_qkv_pack_bias_bwd in {bwd_ops:?}"
            );
            if ws > 0 {
                assert!(fwd_ops.contains(&"vit_win_unpart_fwd"), "{tag}: missing vit_win_unpart_fwd");
                assert!(bwd_ops.contains(&"vit_win_unpart_bwd"), "{tag}: missing vit_win_unpart_bwd");
            }
            if has_9 {
                assert!(
                    fwd_ops.contains(&"norm_res_train_fwd"),
                    "{tag}: missing norm_res_train_fwd in {fwd_ops:?}"
                );
                assert!(
                    bwd_ops.contains(&"norm_res_bwd_dx"),
                    "{tag}: missing norm_res_bwd_dx in {bwd_ops:?}"
                );
                assert!(
                    bwd_ops.contains(&"norm_res_bwd_dwb"),
                    "{tag}: missing norm_res_bwd_dwb in {bwd_ops:?}"
                );
            }
            assert!(fwd_ops.contains(&"bias_act_fwd"), "{tag}: missing bias_act_fwd in {fwd_ops:?}");
            assert!(bwd_ops.contains(&"bias_act_bwd"), "{tag}: missing bias_act_bwd in {bwd_ops:?}");
            assert!(fwd_ops.contains(&"gated_res_add"), "{tag}: missing gated_res_add in {fwd_ops:?}");
            assert!(bwd_ops.contains(&"gated_res_bwd"), "{tag}: missing gated_res_bwd in {bwd_ops:?}");
        }

        // 2. VitStaBackbone with `num_register_tokens = 4` + windowed & global layers under F16 AMP
        //    + GradScaler + `grad_checkpoint = true` vs `grad_checkpoint = false`: parity AND fused traces
        //    on BOTH forward (`with_no_grad`) and backward recomputation (`with_grad`)!
        let spec = VitBackboneSpec {
            name: "test_reg4",
            dim: 64,
            depth: 4,
            heads: 4,
            mlp_ratio: 2,
            patch_size: 16,
            base_grid: 4,
            window_size: 4,
            global_layers: [1, 3, 3, 3],
            num_global_layers: 2,
            tap_layers: [1, 2, 3],
            sta_channels: [16, 32, 32],
            num_register_tokens: 4,
        };
        let build_bb = |ckpt: bool| {
            let mut bb =
                VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut Init::new(&mut Rng::seed(9310))).unwrap();
            fill_non_zero_bias(&bb, 9311);
            bb.set_grad_checkpoint(ckpt);
            bb.to_device(dev).unwrap();
            bb.train();
            bb
        };
        let x_img =
            Tensor::rand_uniform([2, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(9312)).to_device(dev).unwrap();
        let modes: &[(bool, &str)] =
            if has_f16 { &[(false, "F32"), (true, "AMP")] } else { &[(false, "F32")] };
        for &(use_amp, mlbl) in modes {
            let bb_ref = build_bb(false);
            let bb_ck = build_bb(true);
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
            let xr = x_img.detach().requires_grad_();
            let xc = x_img.detach().requires_grad_();
            let loss_r = with_autocast(use_amp, || run_pyr(&bb_ref, &xr));
            ctx.trace_begin();
            let loss_c = with_autocast(use_amp, || run_pyr(&bb_ck, &xc));
            let ck_fwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
            let tol = if use_amp { 2e-2 } else { 2e-4 };
            close_tensor(&loss_c, &loss_r, tol, tol, &format!("vit_sta ckpt loss {mlbl}"));

            let scale = if use_amp { 1024.0f32 } else { 1.0f32 };
            let g_ref = loss_r.mul_scalar(scale).unwrap().backward().unwrap();
            ctx.trace_begin();
            let g_ck = loss_c.mul_scalar(scale).unwrap().backward().unwrap();
            let ck_bwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

            // Checkpointed forward runs under `no_grad` -> `vit_qkv_split_bias`, `vit_win_unpart_fwd`, `norm_res_fwd`, `gated_res_add`.
            assert!(
                ck_fwd_ops.contains(&"vit_qkv_split_bias"),
                "{mlbl}: ckpt fwd missing vit_qkv_split_bias"
            );
            assert!(
                ck_fwd_ops.contains(&"vit_win_unpart_fwd"),
                "{mlbl}: ckpt fwd missing vit_win_unpart_fwd"
            );
            if has_9 {
                assert!(ck_fwd_ops.contains(&"norm_res_fwd"), "{mlbl}: ckpt fwd missing norm_res_fwd");
            }
            assert!(ck_fwd_ops.contains(&"bias_act_fwd"), "{mlbl}: ckpt fwd missing bias_act_fwd");
            assert!(ck_fwd_ops.contains(&"gated_res_add"), "{mlbl}: ckpt fwd missing gated_res_add");
            // Checkpointed backward recomputes under `with_grad` -> `vit_qkv_split_bias` + `vit_qkv_pack_bias_bwd` + `norm_res_train_fwd` + `bias_act_bwd` + `gated_res_bwd`!
            assert!(
                ck_bwd_ops.contains(&"vit_qkv_split_bias"),
                "{mlbl}: ckpt bwd missing recompute vit_qkv_split_bias"
            );
            assert!(
                ck_bwd_ops.contains(&"vit_qkv_pack_bias_bwd"),
                "{mlbl}: ckpt bwd missing vit_qkv_pack_bias_bwd"
            );
            assert!(
                ck_bwd_ops.contains(&"vit_win_unpart_bwd"),
                "{mlbl}: ckpt bwd missing vit_win_unpart_bwd"
            );
            if has_9 {
                assert!(
                    ck_bwd_ops.contains(&"norm_res_train_fwd"),
                    "{mlbl}: ckpt bwd missing norm_res_train_fwd"
                );
                assert!(ck_bwd_ops.contains(&"norm_res_bwd_dx"), "{mlbl}: ckpt bwd missing norm_res_bwd_dx");
            }
            assert!(ck_bwd_ops.contains(&"bias_act_bwd"), "{mlbl}: ckpt bwd missing bias_act_bwd");
            assert!(ck_bwd_ops.contains(&"gated_res_bwd"), "{mlbl}: ckpt bwd missing gated_res_bwd");

            let gtol = if use_amp { 5e-2 } else { 5e-4 };
            let unscale = |t: &Tensor| t.to_dtype(DType::F32).unwrap().mul_scalar(1.0 / scale).unwrap();
            close_tensor(
                &unscale(g_ck.get(&xc).unwrap()),
                &unscale(g_ref.get(&xr).unwrap()),
                gtol,
                gtol,
                &format!("vit_sta ckpt dx {mlbl}"),
            );
            for ((name, pr), (_, pc)) in bb_ref.named_parameters().into_iter().zip(bb_ck.named_parameters()) {
                if let (Some(gr), Some(gc)) = (g_ref.get(&pr), g_ck.get(&pc)) {
                    close_tensor(
                        &unscale(gc),
                        &unscale(gr),
                        gtol,
                        gtol,
                        &format!("vit_sta ckpt {mlbl} {name}"),
                    );
                }
            }
        }

        // 3. FoloV2Model (`vit_t`) eval `ForwardPlans` bit-identical replay exercising `vit_qkv_split` + `vit_win_unpart_fwd`.
        let _ng = no_grad();
        let vit_cfg = FoloV2Config::new("n", 4).unwrap().with_vit_backbone(Some("vit_t".into()));
        let mut vit_m = FoloV2Model::with_rng(vit_cfg, &mut Rng::seed(9320)).unwrap();
        vit_m.eval();
        vit_m.fuse().unwrap();
        vit_m.to_device(dev).unwrap();
        let x_plan =
            Tensor::rand_uniform([1, 3, 256, 256], 0.0, 1.0, &mut Rng::seed(9321)).to_device(dev).unwrap();
        let ref_out = vit_m.forward(&x_plan).unwrap();
        let ref_bits: Vec<u32> =
            ref_out.cls_raw.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        vit_m.set_forward_plans(true);
        for _ in 0..4 {
            let out = vit_m.forward(&x_plan).unwrap();
            let bits: Vec<u32> = out.cls_raw.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(bits, ref_bits, "FoloV2Model vit_t ForwardPlans replay must be bit-identical");
        }
        assert!(
            vit_m.plan_replays() >= 2 && vit_m.plan_refusal().is_none(),
            "FoloV2Model vit_t replays={} refusal={:?}",
            vit_m.plan_replays(),
            vit_m.plan_refusal()
        );
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    });
}

struct StorageCapGuard(Option<u32>);
impl Drop for StorageCapGuard {
    fn drop(&mut self) {
        folo_gpu::set_storage_slots_cap(self.0);
    }
}

#[test]
fn v2_vit_amp_scaled_grad_and_8buf_checkpoint_regressions() {
    use folo_core::with_autocast;
    use folo_vision::model::v2::{VitBackboneSpec, VitStaBackbone};

    with_locked_gpu(|dev, ctx| {
        let has_f16 = folo_core::backend::computes_f16(dev);

        // 1. Scaled-gradient AMP overflow regression (`32768 * 2 = 65536 > F16::MAX` in `d_n2`):
        //    `VitBlock` must keep `n2` in `F32` under active AMP so `fc1` backward produces `F32`
        //    `d_n2` and never overflows `F16` while upstream `d_fc1_out` stays finite in `F16`.
        if has_f16 {
            let mut rng = Rng::seed(9401);
            let mut blk = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut rng)).unwrap();
            folo_core::with_no_grad(|| {
                // Force `fc1.weight[0..2, 0] = 1.0` and `fc2.weight[0, 0..2] = 1.0`, `ls2 = 1.0`,
                // `fc1.bias[0..2] = 4.0` so `gelu'(z) ≈ 1.0` and `go[0,0,0] = 32768` yields
                // `d_fc1_out[0,0,0..2] ≈ 32768` (finite F16) and `d_n2[0,0,0] ≈ 65536` (> F16 max).
                let mut w1 = vec![0.0f32; 128 * 64];
                w1[0] = 1.0;
                w1[64] = 1.0;
                blk.fc1.weight.copy_from(&Tensor::from_vec(w1, [128, 64]).unwrap()).unwrap();
                let mut b1 = vec![0.0f32; 128];
                b1[0] = 4.0;
                b1[1] = 4.0;
                blk.fc1.bias.as_ref().unwrap().copy_from(&Tensor::from_vec(b1, [128]).unwrap()).unwrap();
                let mut w2 = vec![0.0f32; 64 * 128];
                w2[0] = 1.0;
                w2[1] = 1.0;
                blk.fc2.weight.copy_from(&Tensor::from_vec(w2, [64, 128]).unwrap()).unwrap();
                blk.ls2.copy_from(&Tensor::full([64], 1.0)).unwrap();
                blk.ls1.copy_from(&Tensor::full([64], 0.05)).unwrap();
            });
            blk.to_device(dev).unwrap();

            let x_base = Tensor::randn([1, 16, 64], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
            let mut go_v = vec![0.0f32; 16 * 64];
            go_v[0] = 32768.0;
            let go = Tensor::from_vec(go_v, [1, 16, 64]).unwrap().to_device(dev).unwrap();

            let x = x_base.detach().requires_grad_();
            let y = with_autocast(true, || blk.forward_tokens(&x, 4, 4, 0, DType::F16).unwrap());
            let g = y.backward_with(&go).unwrap();

            // Check every input & parameter gradient is 100% finite (no F16 overflow NaN/Inf).
            let assert_finite = |t: &Tensor, lbl: &str| {
                let vals = t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()), "{lbl}: non-finite gradient detected");
            };
            assert_finite(g.get(&x).unwrap(), "amp scaled dx");
            for (name, p) in blk.named_parameters() {
                assert_finite(g.get(&p).unwrap(), &format!("amp scaled {name}"));
            }
            // Compare against an explicit unfused AMP forward+backward on the exact same weights & input.
            let x_ref = x_base.detach().requires_grad_();
            let y_ref = with_autocast(true, || {
                let ln = |n: &folo_nn::LayerNorm, inp: &Tensor| {
                    with_autocast(false, || {
                        inp.layer_norm(n.weight.as_ref(), n.bias.as_ref(), n.epsilon() as f32).unwrap()
                    })
                };
                let n1 = ln(&blk.norm1, &x_ref);
                let qkv = blk.qkv.forward(&n1).unwrap().to_dtype(DType::F16).unwrap();
                let attn = with_autocast(false, || {
                    folo_gpu::try_vit_qkv_flash_attn(&qkv, 4, 16.0f32.powf(-0.5), None).unwrap().unwrap()
                });
                let p = blk.proj.forward(&attn).unwrap().to_dtype(DType::F32).unwrap();
                let t1 = with_autocast(false, || {
                    x_ref.add(&p.mul(&blk.ls1.reshape([1, 1, 64]).unwrap()).unwrap()).unwrap()
                });
                let n2 = ln(&blk.norm2, &t1);
                let h = blk.fc1.forward(&n2).unwrap().to_dtype(DType::F16).unwrap().gelu().unwrap();
                let f2 = blk.fc2.forward(&h).unwrap().to_dtype(DType::F32).unwrap();
                with_autocast(false, || {
                    t1.add(&f2.mul(&blk.ls2.reshape([1, 1, 64]).unwrap()).unwrap()).unwrap()
                })
            });
            let g_ref = y_ref.backward_with(&go).unwrap();
            close_tensor(
                g.get(&x).unwrap(),
                g_ref.get(&x_ref).unwrap(),
                1.0,
                2e-2,
                "amp scaled dx vs unfused",
            );
            close_tensor(
                g.get(blk.norm2.weight.as_ref().unwrap()).unwrap(),
                g_ref.get(blk.norm2.weight.as_ref().unwrap()).unwrap(),
                2.0,
                2e-2,
                "amp scaled norm2.weight vs unfused",
            );

            // 1b. Mixed-weight non-AMP (`proj` F32, `fc1` F16, autocast off) matches `align_input_dtype`.
            let mut blk_mix = VitBlock::new(64, 4, 2, 0, &mut Init::new(&mut Rng::seed(9402))).unwrap();
            fill_non_zero_bias(&blk_mix, 9403);
            blk_mix.to_device(dev).unwrap();
            folo_core::with_no_grad(|| {
                blk_mix.fc1.weight = blk_mix.fc1.weight.to_dtype(DType::F16).unwrap().requires_grad_();
                blk_mix.fc1.bias =
                    Some(blk_mix.fc1.bias.as_ref().unwrap().to_dtype(DType::F16).unwrap().requires_grad_());
                blk_mix.fc2.weight = blk_mix.fc2.weight.to_dtype(DType::F16).unwrap().requires_grad_();
                blk_mix.fc2.bias =
                    Some(blk_mix.fc2.bias.as_ref().unwrap().to_dtype(DType::F16).unwrap().requires_grad_());
            });
            let xm = x_base.detach().requires_grad_();
            let ym = with_autocast(false, || blk_mix.forward_tokens(&xm, 4, 4, 0, DType::F32).unwrap());
            assert_eq!(ym.dtype(), DType::F32);
            let gm = ym
                .backward_with(&Tensor::randn([1, 16, 64], 0.0, 0.2, &mut rng).to_device(dev).unwrap())
                .unwrap();
            assert_finite(gm.get(&xm).unwrap(), "mixed-weight non-AMP dx");
        }

        // 2. 8-buffer WebGPU adapter consistency under `grad_checkpoint`:
        //    Cap effective storage slots to 8 and verify BOTH checkpoint passes (`with_no_grad`
        //    forward and `with_grad` recomputation) skip `norm_res_{fwd,train_fwd}` identically,
        //    still fuse `vit_qkv_split_bias`/`vit_win_unpart`/`gated_res_add`, and match uncheckpointed.
        let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(8)));
        assert_eq!(folo_gpu::effective_storage_slots(dev), Some(8));

        let spec = VitBackboneSpec {
            name: "test_8buf",
            dim: 64,
            depth: 2,
            heads: 4,
            mlp_ratio: 2,
            patch_size: 16,
            base_grid: 4,
            window_size: 4,
            global_layers: [1, 1, 1, 1],
            num_global_layers: 1,
            tap_layers: [0, 1, 1],
            sta_channels: [16, 32, 32],
            num_register_tokens: 4,
        };
        let build_bb = |ckpt: bool| {
            let mut bb =
                VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut Init::new(&mut Rng::seed(9410))).unwrap();
            fill_non_zero_bias(&bb, 9411);
            bb.set_grad_checkpoint(ckpt);
            bb.to_device(dev).unwrap();
            bb.train();
            bb
        };
        let x_img =
            Tensor::rand_uniform([1, 3, 128, 128], 0.0, 1.0, &mut Rng::seed(9412)).to_device(dev).unwrap();
        let modes: &[(bool, &str)] =
            if has_f16 { &[(false, "F32"), (true, "AMP")] } else { &[(false, "F32")] };
        for &(use_amp, mlbl) in modes {
            let bb_ref = build_bb(false);
            let bb_ck = build_bb(true);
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
            let xr = x_img.detach().requires_grad_();
            let xc = x_img.detach().requires_grad_();
            let loss_r = with_autocast(use_amp, || run_pyr(&bb_ref, &xr));
            ctx.trace_begin();
            let loss_c = with_autocast(use_amp, || run_pyr(&bb_ck, &xc));
            let fwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

            let g_ref = loss_r.backward().unwrap();
            ctx.trace_begin();
            let g_ck = loss_c.backward().unwrap();
            let bwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

            // Neither checkpoint pass may dispatch 9-buffer `norm_res_train_fwd` or divergent 8-buffer `norm_res_fwd`.
            assert!(
                !fwd_ops.contains(&"norm_res_fwd") && !fwd_ops.contains(&"norm_res_train_fwd"),
                "8-buf {mlbl} ckpt fwd must decompose norm_res: {fwd_ops:?}"
            );
            assert!(
                !bwd_ops.contains(&"norm_res_fwd") && !bwd_ops.contains(&"norm_res_train_fwd"),
                "8-buf {mlbl} ckpt bwd must decompose norm_res: {bwd_ops:?}"
            );
            // Both passes still fuse QKV/windowed FlashAttention, `bias_act`, and `gated_res_add`.
            assert!(fwd_ops.contains(&"vit_qkv_split_bias") && fwd_ops.contains(&"vit_win_unpart_fwd"));
            assert!(fwd_ops.contains(&"bias_act_fwd") && fwd_ops.contains(&"gated_res_add"));
            assert!(bwd_ops.contains(&"vit_qkv_pack_bias_bwd") && bwd_ops.contains(&"vit_win_unpart_bwd"));
            assert!(bwd_ops.contains(&"bias_act_bwd") && bwd_ops.contains(&"gated_res_bwd"));

            let tol = if use_amp { 2e-2 } else { 5e-4 };
            close_tensor(&loss_c, &loss_r, tol, tol, &format!("8-buf ckpt loss {mlbl}"));
            close_tensor(
                g_ck.get(&xc).unwrap(),
                g_ref.get(&xr).unwrap(),
                tol,
                tol,
                &format!("8-buf dx {mlbl}"),
            );
            for ((name, pr), (_, pc)) in bb_ref.named_parameters().into_iter().zip(bb_ck.named_parameters()) {
                if let (Some(gr), Some(gc)) = (g_ref.get(&pr), g_ck.get(&pc)) {
                    close_tensor(gc, gr, tol, tol, &format!("8-buf ckpt {mlbl} {name}"));
                }
            }
        }
        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    });
}

#[test]
fn v2_sparse_refine_layer_fused_ops_amp_and_8buf_fallback() {
    use folo_core::with_autocast;

    with_locked_gpu(|dev, ctx| {
        let has_9 = ctx.caps().max_storage_buffers >= 9;
        let has_f16 = folo_core::backend::computes_f16(dev);
        let mut rng = Rng::seed(9501);
        let (b, n, d_q, heads) = (2usize, 24usize, 192usize, 6usize);

        let blk_cpu = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(9502))).unwrap();
        fill_non_zero_bias(&blk_cpu, 9503);
        let clone_to_gpu = || {
            let mut g = SparseRefineLayer::new(d_q, heads, &mut Init::new(&mut Rng::seed(9502))).unwrap();
            folo_core::with_no_grad(|| {
                for ((_, dst), (_, src)) in g.named_parameters().into_iter().zip(blk_cpu.named_parameters()) {
                    dst.copy_from(&src).unwrap();
                }
            });
            g.to_device(dev).unwrap();
            g
        };

        let x_c = Tensor::randn([b, n, d_q], 0.0, 0.4, &mut rng);
        let geo_c = Tensor::randn([b, n, n, 5], 0.0, 0.4, &mut rng);
        let mut mk_v = vec![CDN_ATTN_MASK_VALUE; b * n * n];
        for bi in 0..b {
            for i in 0..n {
                for j in 0..n {
                    if (i / 6) == (j / 6) {
                        mk_v[(bi * n + i) * n + j] = 0.0;
                    }
                }
            }
        }
        let mask_c = Tensor::from_vec(mk_v, [b, 1, n, n]).unwrap();
        let go_c = Tensor::randn([b, n, d_q], 0.0, 0.3, &mut rng);

        // 1. CPU reference (with and without mask).
        let run_cpu = |with_mask: bool| {
            let xc = x_c.detach().requires_grad_();
            let gc_in = geo_c.detach().requires_grad_();
            let yc = blk_cpu.forward_with_geo_and_mask(&xc, &gc_in, with_mask.then_some(&mask_c)).unwrap();
            let g = yc.backward_with(&go_c).unwrap();
            (xc, gc_in, yc, g)
        };

        let modes: &[(bool, &str)] =
            if has_f16 { &[(false, "F32"), (true, "AMP")] } else { &[(false, "F32")] };
        for &with_mask in &[false, true] {
            let (xc, gc_in, yc, gc) = run_cpu(with_mask);
            let mask_g = with_mask.then(|| mask_c.to_device(dev).unwrap());
            let go_g = go_c.to_device(dev).unwrap();

            for &(use_amp, mlbl) in modes {
                let blk_gpu = clone_to_gpu();
                let xg = x_c.to_device(dev).unwrap().detach().requires_grad_();
                let gg_in = geo_c.to_device(dev).unwrap().detach().requires_grad_();

                ctx.trace_begin();
                let yg = with_autocast(use_amp, || {
                    blk_gpu.forward_with_geo_and_mask(&xg, &gg_in, mask_g.as_ref()).unwrap()
                });
                let fwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
                assert_eq!(yg.dtype(), DType::F32);

                ctx.trace_begin();
                let gg = yg.backward_with(&go_g).unwrap();
                let bwd_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();

                let tag = format!("sparse_layer {mlbl} mask={with_mask}");
                assert!(fwd_ops.contains(&"vit_qkv_split"), "{tag}: missing vit_qkv_split in {fwd_ops:?}");
                assert!(
                    fwd_ops.contains(&"softmax_bias_mask_fwd"),
                    "{tag}: missing softmax_bias_mask_fwd in {fwd_ops:?}"
                );
                if has_9 {
                    assert!(
                        fwd_ops.contains(&"norm_res_train_fwd"),
                        "{tag}: missing norm_res_train_fwd in {fwd_ops:?}"
                    );
                    assert!(
                        bwd_ops.contains(&"norm_res_bwd_dx"),
                        "{tag}: missing norm_res_bwd_dx in {bwd_ops:?}"
                    );
                }
                assert!(fwd_ops.contains(&"bias_act_fwd"), "{tag}: missing bias_act_fwd in {fwd_ops:?}");
                assert!(fwd_ops.contains(&"gated_res_add"), "{tag}: missing gated_res_add in {fwd_ops:?}");
                assert!(bwd_ops.contains(&"bias_act_bwd"), "{tag}: missing bias_act_bwd in {bwd_ops:?}");
                assert!(bwd_ops.contains(&"gated_res_bwd"), "{tag}: missing gated_res_bwd in {bwd_ops:?}");
                assert!(
                    bwd_ops.contains(&"vit_qkv_pack_bwd"),
                    "{tag}: missing vit_qkv_pack_bwd in {bwd_ops:?}"
                );

                let (ftol, gtol) = if use_amp { (2e-2, 4e-2) } else { (1e-3, 3e-3) };
                close_tensor(&yg, &yc, ftol, ftol, &format!("{tag} fwd"));
                close_tensor(gg.get(&xg).unwrap(), gc.get(&xc).unwrap(), gtol, gtol, &format!("{tag} dx"));
                close_tensor(
                    gg.get(&gg_in).unwrap(),
                    gc.get(&gc_in).unwrap(),
                    gtol,
                    gtol,
                    &format!("{tag} dgeo"),
                );
                for ((name, pc), (_, pg)) in
                    blk_cpu.named_parameters().into_iter().zip(blk_gpu.named_parameters())
                {
                    close_tensor(
                        gg.get(&pg).unwrap(),
                        gc.get(&pc).unwrap(),
                        gtol,
                        gtol,
                        &format!("{tag} {name}"),
                    );
                }
            }
        }

        // 2. 8-buffer WebGPU adapter fallback during training: `norm_res_train_fwd` degrades cleanly to
        //    `gated_res_add` + `layer_norm_f32` while QKV split, bias_mask_softmax, bias_act, and
        //    gated_res_add stay fused and match CPU.
        let _cap = StorageCapGuard(folo_gpu::set_storage_slots_cap(Some(8)));
        let (xc, _, yc, gc) = run_cpu(false);
        let blk_8 = clone_to_gpu();
        let x8 = x_c.to_device(dev).unwrap().detach().requires_grad_();
        let geo8 = geo_c.to_device(dev).unwrap().detach().requires_grad_();
        ctx.trace_begin();
        let y8 = blk_8.forward_with_geo_and_mask(&x8, &geo8, None).unwrap();
        let fwd8: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
        ctx.trace_begin();
        let g8 = y8.backward_with(&go_c.to_device(dev).unwrap()).unwrap();
        let bwd8: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
        assert!(!fwd8.contains(&"norm_res_train_fwd"), "8-buf must not dispatch norm_res_train_fwd");
        assert!(
            fwd8.contains(&"vit_qkv_split")
                && fwd8.contains(&"softmax_bias_mask_fwd")
                && fwd8.contains(&"bias_act_fwd")
                && fwd8.contains(&"gated_res_add"),
            "8-buf fwd ops: {fwd8:?}"
        );
        assert!(bwd8.contains(&"bias_act_bwd") && bwd8.contains(&"gated_res_bwd"), "8-buf bwd ops: {bwd8:?}");
        close_tensor(&y8, &yc, 1e-3, 1e-3, "8-buf sparse fwd");
        close_tensor(g8.get(&x8).unwrap(), gc.get(&xc).unwrap(), 3e-3, 3e-3, "8-buf sparse dx");

        // 3. `no_grad` inference on 8-buffer adapter: `norm_res_fwd` (8 bufs) + `bias_act_fwd` + `softmax_bias_mask_fwd` all fuse!
        let _ng = no_grad();
        let y_inf_c = blk_cpu.forward_with_geo(&x_c, &geo_c).unwrap();
        ctx.trace_begin();
        let y_inf_g =
            blk_8.forward_with_geo(&x_c.to_device(dev).unwrap(), &geo_c.to_device(dev).unwrap()).unwrap();
        let inf_ops: Vec<&str> = ctx.trace_end().iter().map(|o| o.name).collect();
        assert!(
            inf_ops.contains(&"norm_res_fwd")
                && inf_ops.contains(&"bias_act_fwd")
                && inf_ops.contains(&"softmax_bias_mask_fwd"),
            "8-buf eval ops: {inf_ops:?}"
        );
        close_tensor(&y_inf_g, &y_inf_c, 1e-3, 1e-3, "8-buf sparse eval");

        assert!(ctx.kernels_without_registry().is_empty(), "{:?}", ctx.kernels_without_registry());
    });
}
