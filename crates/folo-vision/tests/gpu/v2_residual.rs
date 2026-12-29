//! Real-GPU parity, dispatch-trace, and `ForwardPlans` tests for fused `norm_res_fwd` and `gated_res_add`
//! in FOLO v2 attention blocks (`AreaAttentionBlock`, `AifiBlock`, `VitBlock`, and `FoloModelV2`).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_nn::{Forward, Module};
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::vit_backbone::VitBlock;
use folo_vision::model::v2::{AifiBlock, AreaAttentionBlock, FoloV2Config, FoloV2Model};

use crate::common::gpu::{close_tensor, with_locked_gpu};

fn fill_non_zero_bias(m: &dyn Module, seed: u64) {
    let mut rng = Rng::seed(seed);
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
