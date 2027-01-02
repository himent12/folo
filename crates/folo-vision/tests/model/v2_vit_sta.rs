//! Integration tests for FOLO v2 `VitStaBackbone`: configs, param budgets, groups, multiscale/padded
//! window shapes, fuse/IO/partial transfer, FDR edge + sparse refine, and CPU vs GPU F32/AMP/plans parity.

use folo_nn::GradScaler;
use folo_nn::io::{ModelFile, safetensors};
use folo_nn::optim::{MuSgd, MuSgdWeights, MuonGeoMode, MuonOrtho, StandardGroups};
use folo_test_support::TestDir;
use folo_vision::model::v2::VitStaBackbone;
use folo_vision::train::estimate_training_footprint;
use folo_vision::{Detector, TrainConfig};

use crate::*;

#[test]
fn vit_sta_configs_groups_shapes_io_transfer_and_fdr_sparse_composition() {
    for bad in [
        v2_cfg("l", 80).with_vit_backbone(Some("dinov2_giant".into())),
        vit_cfg("l", 80, "dinov2_s").with_spec(2),
        vit_cfg("l", 80, "dinov2_s").with_aifi_layers(1),
        vit_cfg("l", 80, "dinov2_s").with_area_attn(true),
        vit_cfg("l", 80, "dinov2_s").with_wide_p5(true),
    ] {
        assert!(bad.validate().is_err());
    }
    for (scale, vit, max_fused) in [("l", "dinov2_s_reg4", 30_500_000usize), ("s", "vit_t", 9_600_000)] {
        let cfg = vit_cfg(scale, 80, vit);
        let mc = cfg.to_model_config().unwrap();
        let mut m = v2_model(cfg, Some(7));
        let tcfg = TrainConfig {
            imgsz: 640,
            v2_vit_backbone: Some(vit.into()),
            ..TrainConfig::for_arch(format!("folo2-{scale}"))
        };
        assert_eq!(
            estimate_training_footprint(&auto_batch_req(&tcfg, 80, 16).with_model_config(mc))
                .unwrap()
                .model_params,
            m.num_parameters()
        );
        m.fuse().unwrap();
        assert!(m.num_parameters() <= max_fused);
    }

    let m_reg = v2_model(vit_cfg("n", 4, "dinov2_s_reg4"), Some(11));
    let sg = StandardGroups::from_module(&m_reg);
    assert_std_group(
        &sg,
        "bn",
        &[
            "backbone.pos_embed",
            "backbone.register_tokens",
            "backbone.block0.ls1",
            "backbone.block11.ls2",
            "backbone.norm.weight",
        ],
    );
    assert_std_group(
        &sg,
        "bias",
        &["backbone.patch_embed.bias", "backbone.block0.qkv.bias", "backbone.norm.bias"],
    );
    assert!(sg.depthwise.contains("backbone.sta_p5_down.conv.weight"));
    assert_std_group(&sg, "decay", &["backbone.patch_embed.weight", "backbone.block0.qkv.weight"]);
    let _opt = MuSgd::with_ortho_and_geo(
        sg.into_groups(1e-3, 0.9, 1e-4),
        MuSgdWeights::default(),
        MuonOrtho::Polar4,
        MuonGeoMode::Geo,
    )
    .unwrap();
    let bb_n = m_reg.backbone.parameters().len();
    assert!(Detector::from(m_reg).backbone_parameters().len() == bb_n && bb_n > 150);

    // Padded windowed grids + fuse/IO/strict load + pure-ViT backbone-only transfer
    let mut rng = CoreRng::seed(23);
    let bb = VitStaBackbone::new(
        custom_vit_spec(16, 3, 4, 4),
        3,
        [8, 16, 16, 16],
        &mut folo_vision::model::blocks::Init::new(&mut rng),
    )
    .unwrap();
    bb.eval();
    {
        let _g = no_grad();
        for (h, w) in [(64usize, 64usize), (96, 128), (160, 160)] {
            let (p2, p3, p4, p5, gs) =
                bb.forward_pyramid(&Tensor::rand_uniform([1, 3, h, w], 0.0, 1.0, &mut rng)).unwrap();
            assert_eq!(
                (p2.dims(), p3.dims(), p4.dims(), p5.dims(), gs.dims()),
                (
                    &[1, 8, h / 4, w / 4][..],
                    &[1, 16, h / 8, w / 8][..],
                    &[1, 16, h / 16, w / 16][..],
                    &[1, 16, h / 32, w / 32][..],
                    &[1, 8][..]
                )
            );
        }
    }

    let dir = TestDir::new("vit-sta-io");
    let full_cfg = vit_cfg("n", 3, "vit_t")
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_mhc_neck(true);
    check_strict_inference_load(full_cfg.to_model_config().unwrap());
    let m = v2_model(full_cfg, Some(31));
    randomize_bn_params(&m, 32, (0.8, 1.2), (-0.1, 0.1));
    m.eval();
    let (_, _, mut fused, _) = check_v2_io_and_fuse(&dir, "vit", &m, &rand_img_tensor(1, 32, 64, 33));
    assert!(fused.set_int8(None).is_ok());

    let src_vit = v2_model(vit_cfg("s", 80, "vit_t"), Some(41));
    let vit_only: Vec<_> = src_vit
        .state()
        .into_iter()
        .filter(|(n, _)| n.starts_with("backbone.") && !n.starts_with("backbone.sta_"))
        .collect();
    assert_eq!(vit_only.len(), 5 + 12 * 14);
    let path = dir.path().join("vit_t_pretrained.folo");
    safetensors::write_file(&path, Some(&src_vit.metadata().unwrap().to_map()), &vit_only).unwrap();
    let dst = v2_model(vit_cfg("s", 5, "vit_t"), Some(42));
    let pre_sta = f32s(&dst.backbone.as_vit().unwrap().sta_stem.conv.weight);
    let rep = dst.transfer_from(&ModelFile::open(&path).unwrap()).unwrap();
    assert!(rep.loaded.len() == vit_only.len() && rep.skipped.is_empty());
    assert_bits_eq(
        &dst.backbone.as_vit().unwrap().pos_embed,
        &src_vit.backbone.as_vit().unwrap().pos_embed,
        "pos_embed",
    );
    assert_eq!(f32s(&dst.backbone.as_vit().unwrap().sta_stem.conv.weight), pre_sta);

    // FDR edge sample + ViT backbone + sparse refine composition
    let ecfg = vit_cfg("n", 2, "vit_t")
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true)
        .with_sparse_refine_k(16)
        .with_sparse_refine_layers(1);
    let mut me = v2_model(ecfg.clone(), Some(611));
    activate_mhc_fdr(&me, &mut CoreRng::seed(612), 1.2, 0.12);
    let x = rand_img_tensor(1, 64, 64, 613);
    me.train();
    let out = me.forward(&x).unwrap();
    let grads =
        pyr_mean_sq(&[&out.box_raw, &out.cls_raw, out.iou_raw.as_ref().unwrap()], false).backward().unwrap();
    for name in [
        "head.fdr.edge_in.weight",
        "head.fdr.edge_proj.weight",
        "head.sparse.delta_box.weight",
        "backbone.block0.qkv.weight",
    ] {
        let p = me.named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
        let gv = f32s(grads.get(&p).unwrap());
        assert!(gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-7), "grad {name}");
    }
    me.eval();
    assert!(!me.candidates_first_applies(folo_core::Device::Cpu, &NmsConfig::default()));
    let unfused = {
        let _g = no_grad();
        me.forward(&x).unwrap()
    };
    me.fuse().unwrap();
    let fused = {
        let _g = no_grad();
        me.forward(&x).unwrap()
    };
    assert_rel_close(&f32s(&unfused.box_raw), &f32s(&fused.box_raw), 1e-4, "vit+sparse+edge box");
}

#[test]
fn vit_sta_cpu_vs_gpu_padded_windows_amp_ckpt_and_forward_plans() {
    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else { return };
    let mut rng = CoreRng::seed(501);
    let (cpu_bb, gpu_bb) = vit_bb_pair(custom_vit_spec(32, 2, 4, 2), [16, 32, 32, 32], dev, &mut rng);
    let x_cpu = Tensor::rand_uniform([2, 3, 64, 96], 0.0, 1.0, &mut rng);
    let x_gpu = x_cpu.to_device(dev).unwrap();

    // Eval B=2 register isolation
    cpu_bb.eval();
    {
        let _g = no_grad();
        let (p2_b, p3_b, p4_b, p5_b, gs_b) = cpu_bb.forward_pyramid(&x_cpu).unwrap();
        for bi in 0..2 {
            let (p2_i, p3_i, p4_i, p5_i, gs_i) =
                cpu_bb.forward_pyramid(&x_cpu.narrow(0, bi, 1).unwrap().contiguous().unwrap()).unwrap();
            let sl = |t: &Tensor| t.narrow(0, bi, 1).unwrap().contiguous().unwrap();
            assert_pyr_close(
                &[&sl(&p2_b), &sl(&p3_b), &sl(&p4_b), &sl(&p5_b), &sl(&gs_b)],
                &[&p2_i, &p3_i, &p4_i, &p5_i, &gs_i],
                1e-5,
                "B=2 reg",
            );
        }
    }

    // Standard + padded window CPU vs GPU F32, ckpt, AMP, odd-grid tokens, and F16 forward plans
    cpu_bb.train();
    gpu_bb.train();
    let (pc, gc) = bb_pyr_grads(&cpu_bb, &x_cpu.clone().requires_grad_(), false, 1.0);
    let (pg, gg) = bb_pyr_grads(&gpu_bb, &x_gpu.clone().requires_grad_(), false, 1.0);
    assert_pyr_close(&pc.each_ref(), &pg.each_ref(), 1e-3, "GPU F32");
    assert_grad_parity(&cpu_bb, &gpu_bb, &gc, &gg, 1.0, 2e-3, true, "GPU F32");

    for num_reg in [0usize, 4] {
        let mut prng = CoreRng::seed(900 + num_reg as u64);
        let (c_bb, mut g_bb) =
            vit_bb_pair(custom_vit_spec(32, 4, num_reg, 4), [16, 32, 32, 32], dev, &mut prng);
        let x_c = Tensor::rand_uniform([2, 3, 96, 128], 0.0, 1.0, &mut prng);
        let x_g = x_c.to_device(dev).unwrap();
        c_bb.train();
        g_bb.train();
        let (xc_in, xg_in) = (x_c.detach().requires_grad_(), x_g.detach().requires_grad_());
        let (pc, gc) = bb_pyr_grads(&c_bb, &xc_in, false, 1.0);
        let (pg, gg) = bb_pyr_grads(&g_bb, &xg_in, false, 1.0);
        assert_pyr_close(&pc.each_ref(), &pg.each_ref(), 2e-3, "padded F32");
        assert!(max_abs_diff(&f32s(gc.get(&xc_in).unwrap()), &f32_host(gg.get(&xg_in).unwrap())) < 2e-3);
        assert_grad_parity(&c_bb, &g_bb, &gc, &gg, 1.0, 3e-3, true, "padded F32");

        g_bb.set_grad_checkpoint(true);
        let xg_ck = x_g.detach().requires_grad_();
        let (_, gk) = bb_pyr_grads(&g_bb, &xg_ck, false, 1.0);
        assert!(max_abs_diff(&f32_host(gg.get(&xg_in).unwrap()), &f32_host(gk.get(&xg_ck).unwrap())) < 2e-4);
        assert_grad_parity(&g_bb, &g_bb, &gg, &gk, 1.0, 2e-4, true, "padded ckpt");
        g_bb.set_grad_checkpoint(false);

        if ctx.caps().shader_f16 {
            let scale = GradScaler::new().scale() as f32;
            let (pa, ga) = bb_pyr_grads(&g_bb, &x_g.detach().requires_grad_(), true, scale);
            g_bb.set_grad_checkpoint(true);
            let (pb, gb) = bb_pyr_grads(&g_bb, &x_g.detach().requires_grad_(), true, scale);
            g_bb.set_grad_checkpoint(false);
            assert!(max_abs_diff(&f32_host(&pa[3]), &f32_host(&pb[3])) < 1e-3);
            assert_grad_parity(&g_bb, &g_bb, &ga, &gb, scale, 2e-4, true, "padded AMP ckpt");
        }
        let xt_c = Tensor::rand_uniform([2, num_reg + 7 * 11, 32], 0.0, 1.0, &mut prng);
        let xt_g = xt_c.to_device(dev).unwrap();
        let (xti, xgi) = (xt_c.detach().requires_grad_(), xt_g.detach().requires_grad_());
        let yc = c_bb.blocks.items()[0].forward_tokens(&xti, 7, 11, num_reg, DType::F32).unwrap();
        let yg = g_bb.blocks.items()[0].forward_tokens(&xgi, 7, 11, num_reg, DType::F32).unwrap();
        assert!(max_abs_diff(&f32s(&yc), &f32_host(&yg)) < 2e-3);
        assert!(
            max_abs_diff(
                &f32s(mean_sq(&yc).backward().unwrap().get(&xti).unwrap()),
                &f32_host(mean_sq(&yg).backward().unwrap().get(&xgi).unwrap())
            ) < 2e-3
        );
    }

    if ctx.caps().shader_f16 {
        let cfg = vit_cfg("n", 4, "vit_t");
        let (m_cpu, mut m_gpu, mut m_ckpt) =
            (v2_model(cfg.clone(), Some(941)), v2_model(cfg.clone(), Some(941)), v2_model(cfg, Some(941)));
        m_ckpt.set_grad_checkpoint(true);
        m_gpu.to_device(dev).unwrap();
        m_ckpt.to_device(dev).unwrap();
        m_cpu.eval();
        m_gpu.train();
        m_ckpt.train();
        let x_g = rand_img_tensor(1, 192, 224, 942).to_device(dev).unwrap();
        check_v2_ckpt_parity(&m_gpu, &m_ckpt, &x_g, true, 1e-3, None, 2e-4, true, "padded AMP ckpt");
        check_f16_plans(&m_cpu, &[(192, 192), (192, 224), (160, 160)], dev, 960, true, "padded");
        let m_reg = v2_model(vit_cfg("n", 4, "dinov2_s_reg4"), Some(523));
        m_reg.eval();
        check_f16_plans(&m_reg, &[(64, 64), (64, 96)], dev, 600, false, "dinov2_s_reg4");
    }
}
