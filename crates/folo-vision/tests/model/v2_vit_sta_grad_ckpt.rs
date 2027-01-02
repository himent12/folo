//! Integration tests for flagship ViT backbones (`dinov2_b`, `dinov2_b_reg4`, `dinov2_l_reg4`)
//! and per-block gradient checkpointing (`grad_checkpoint`) on `VitStaBackbone`.

use folo_api::RunStatus;
use folo_nn::io::{FileKind, LoadOptions, Metadata, ModelFile, Purpose, save_weights};
use folo_nn::optim::StandardGroups;
use folo_test_support::TestDir;
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::v2::{ScalingV2, VitBackboneSpec, VitStaBackbone};
use folo_vision::train::{AutoBatchRequest, ResumeOverrides, auto_batch_plan, estimate_training_footprint};
use folo_vision::{Detector, TrainConfig, Trainer};

use crate::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn expected_vit_sta_params(spec: VitBackboneSpec, in_ch: usize, [p2, p3, p4, p5]: [usize; 4]) -> usize {
    let cba = |ci, co, k, g| co * (ci / g) * k * k + 2 * co;
    let (d, h) = (spec.dim, spec.dim * spec.mlp_ratio);
    let per_blk = 6 * d + (3 * d * d + 3 * d) + (d * d + d) + (h * d + h) + (d * h + d);
    let [c4, c8, c16] = spec.sta_channels;
    let sta = cba(in_ch, c4, 3, 1)
        + cba(c4, c4, 3, 1)
        + cba(c4, c8, 3, 1)
        + cba(c8, c16, 3, 1)
        + cba(c4, p2, 1, 1)
        + cba(d + c8, p3, 1, 1)
        + cba(d + c16, p4, 1, 1)
        + cba(d, d, 3, d)
        + cba(d, p5, 1, 1);
    d * in_ch * spec.patch_size * spec.patch_size
        + d
        + (spec.base_grid * spec.base_grid + spec.num_register_tokens + 2) * d
        + spec.depth * per_blk
        + sta
}

fn compact_spec(depth: usize, regs: usize) -> VitBackboneSpec {
    let (global_layers, tap_layers) =
        if depth == 24 { ([5, 11, 17, 23], [11, 17, 23]) } else { ([2, 5, 8, 11], [5, 8, 11]) };
    VitBackboneSpec {
        name: "custom",
        dim: 32,
        depth,
        heads: 4,
        mlp_ratio: 2,
        patch_size: 16,
        window_size: 2,
        global_layers,
        num_global_layers: 4,
        num_register_tokens: regs,
        base_grid: 2,
        tap_layers,
        sta_channels: [8, 16, 16],
    }
}

#[test]
fn dinov2_flagship_specs_params_footprint_and_24_block_parity() {
    let (spec_s, spec_b, spec_b4, spec_l4) = (
        VitBackboneSpec::from_name("dinov2_s").unwrap(),
        VitBackboneSpec::from_name("dinov2_b").unwrap(),
        VitBackboneSpec::from_name("dinov2_b_reg4").unwrap(),
        VitBackboneSpec::from_name("dinov2_l_reg4").unwrap(),
    );
    for (s, want) in [
        (spec_b, (768, 12, 12, 0, [2, 5, 8, 11], [5, 8, 11])),
        (spec_b4, (768, 12, 12, 4, [2, 5, 8, 11], [5, 8, 11])),
        (spec_l4, (1024, 24, 16, 4, [5, 11, 17, 23], [11, 17, 23])),
    ] {
        s.validate().unwrap();
        assert_eq!((s.dim, s.depth, s.heads, s.num_register_tokens, s.global_layers, s.tap_layers), want);
    }
    assert!((0..24).all(|i| spec_l4.is_global_layer(i) == matches!(i, 5 | 11 | 17 | 23)));

    let out_ch = [8, 16, 16, 16];
    let spec24 = compact_spec(24, 4);
    let mut bb = VitStaBackbone::new(spec24, 3, out_ch, &mut Init::new(&mut CoreRng::seed(29))).unwrap();
    assert_eq!(bb.num_parameters(), expected_vit_sta_params(spec24, 3, out_ch));
    let sg = StandardGroups::from_module(&bb);
    assert_std_group(
        &sg,
        "bn",
        &["pos_embed", "register_tokens", "norm.weight", "block0.ls1", "block23.norm2.weight"],
    );

    // Flagship footprint reduction + L4 auto-batch growth
    let s_l = ScalingV2::of(&vit_cfg("l", 80, "dinov2_b"));
    let l_ch = [s_l.ch(128), s_l.ch(512), s_l.ch(512), s_l.ch(1024)];
    let req_ls = auto_batch_req(
        &TrainConfig {
            imgsz: 640,
            v2_vit_backbone: Some("dinov2_s".into()),
            ..TrainConfig::for_arch("folo2-l")
        },
        80,
        1000,
    );
    let l_neck_head =
        estimate_training_footprint(&req_ls).unwrap().model_params - expected_vit_sta_params(spec_s, 3, l_ch);
    let gpu_24g = mem_budget(Some(24 * GIB), 4 * GIB, 2 * GIB);
    for (scale, vit, spec, exact_total, min_ratio) in [
        ("l", "dinov2_b", spec_b, 96_536_176usize, 2.5f64),
        ("l", "dinov2_b_reg4", spec_b4, 96_539_248, 2.5),
        ("x", "dinov2_l_reg4", spec_l4, 319_208_576, 4.5),
    ] {
        let cfg = vit_cfg(scale, 80, vit);
        let mc = cfg.to_model_config().unwrap();
        assert_eq!(FoloV2Config::from_model_config(&mc).unwrap(), cfg);
        assert!(
            TrainConfig { v2_vit_backbone: Some(vit.into()), ..TrainConfig::for_arch("folo-l") }
                .validate()
                .is_err()
        );
        if scale == "l" {
            assert_eq!(expected_vit_sta_params(spec, 3, l_ch) + l_neck_head, exact_total);
        }
        let tcfg = TrainConfig {
            imgsz: 640,
            amp: true,
            v2_vit_backbone: Some(vit.into()),
            ..TrainConfig::for_arch(format!("folo2-{scale}"))
        };
        let fp_off = estimate_training_footprint(&auto_batch_req(&tcfg, 80, 1000)).unwrap();
        let fp_on = estimate_training_footprint(&auto_batch_req(
            &TrainConfig { grad_checkpoint: true, ..tcfg },
            80,
            1000,
        ))
        .unwrap();
        assert!(
            (fp_off.model_params, fp_on.model_params) == (exact_total, exact_total)
                && fp_off.per_sample_bytes as f64 / fp_on.per_sample_bytes as f64 >= min_ratio
        );
        let req_plan = AutoBatchRequest {
            imgsz: 640,
            amp: true,
            requested_batch: 16,
            nominal_batch: 64,
            model_config: Some(mc),
            ..base_auto_batch_req(&format!("folo2-{scale}"))
        };
        let (p_off, p_on) = (
            auto_batch_plan(&req_plan, &gpu_24g).unwrap(),
            auto_batch_plan(&req_plan.with_grad_checkpoint(true), &gpu_24g).unwrap(),
        );
        assert!(p_on.fits && (!p_off.fits || p_on.chosen_batch > p_off.chosen_batch));
    }

    // 24-block ViT-STA forward, roundtrip, fuse, and grad-checkpoint parity
    let dir = TestDir::new("vit-sta-24blk");
    bb.eval();
    let x_rect = rand_img_tensor(1, 32, 64, 31);
    fn as_arr(p: &(Tensor, Tensor, Tensor, Tensor, Tensor)) -> [&Tensor; 5] {
        [&p.0, &p.1, &p.2, &p.3, &p.4]
    }
    let unfused = {
        let _g = no_grad();
        bb.forward_pyramid(&x_rect).unwrap()
    };
    let path = dir.path().join("vit24_backbone.folo");
    let meta = Metadata::new(
        FileKind::Weights,
        vit_cfg("x", 4, "dinov2_l_reg4").to_model_config().unwrap(),
        (0..4).map(|i| format!("c{i}")).collect(),
        64,
    )
    .unwrap();
    save_weights(&path, &meta, &bb).unwrap();
    let loaded = VitStaBackbone::new(spec24, 3, out_ch, &mut Init::new(&mut CoreRng::seed(99))).unwrap();
    let rep = ModelFile::open(&path).unwrap().load(&loaded, &LoadOptions::strict(Purpose::Training)).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty());
    loaded.eval();
    let rt = {
        let _g = no_grad();
        loaded.forward_pyramid(&x_rect).unwrap()
    };
    for (a, b) in as_arr(&unfused).into_iter().zip(as_arr(&rt)) {
        assert_eq!(f32s(a), f32s(b));
    }
    bb.fuse_().unwrap();
    let fused = {
        let _g = no_grad();
        bb.forward_pyramid(&x_rect).unwrap()
    };
    for (a, b) in as_arr(&unfused).into_iter().zip(as_arr(&fused)) {
        assert_rel_close(&f32s(a), &f32s(b), 1e-4, "24-block fuse");
    }

    let spec_ck = VitBackboneSpec { dim: 16, heads: 2, sta_channels: [4, 8, 8], ..spec24 };
    let bb_ref = VitStaBackbone::new(spec_ck, 3, out_ch, &mut Init::new(&mut CoreRng::seed(41))).unwrap();
    let mut bb_ck = VitStaBackbone::new(spec_ck, 3, out_ch, &mut Init::new(&mut CoreRng::seed(41))).unwrap();
    bb_ck.set_grad_checkpoint(true);
    let x_base = rand_img_tensor(1, 64, 64, 42);
    let (xr, xc) = (x_base.detach().requires_grad_(), x_base.detach().requires_grad_());
    let ((pr, gr), (pc, gc)) =
        (bb_pyr_grads(&bb_ref, &xr, false, 1.0), bb_pyr_grads(&bb_ck, &xc, false, 1.0));
    assert_pyr_close(&pr.each_ref(), &pc.each_ref(), 1e-5, "24-block ckpt");
    assert!(max_abs_diff(&f32s(gr.get(&xr).unwrap()), &f32s(gc.get(&xc).unwrap())) < 2e-4);
    assert_grad_parity(&bb_ref, &bb_ck, &gr, &gc, 1.0, 2e-4, true, "24-block ckpt");
}

#[test]
fn vit_sta_grad_checkpoint_cpu_frozen_trainer_and_gpu_parity() {
    for (mut det, expect) in [
        (Detector::from(v2_model(v2_cfg("n", 4), Some(1))), false),
        (Detector::from(v2_model(vit_cfg("n", 4, "vit_t"), Some(2))), true),
    ] {
        det.set_grad_checkpoint(true);
        assert_eq!(det.grad_checkpoint(), expect);
        det.set_grad_checkpoint(false);
        assert!(!det.grad_checkpoint());
    }

    // CPU full parity for vit_t and dinov2_s_reg4 + frozen-backbone (full, STA-only, partial) safety
    for (vit, seed) in [("vit_t", 701u64), ("dinov2_s_reg4", 702u64)] {
        let cfg = vit_cfg("n", 3, vit);
        let (m_ref, mut m_ck) = (v2_model(cfg.clone(), Some(seed)), v2_model(cfg, Some(seed)));
        m_ck.set_grad_checkpoint(true);
        m_ref.train();
        m_ck.train();
        check_v2_ckpt_parity(
            &m_ref,
            &m_ck,
            &rand_img_tensor(1, 32, 64, seed + 10),
            false,
            1e-5,
            Some(2e-4),
            2e-4,
            false,
            &format!("{vit} CPU"),
        );
    }

    let freeze_spec = VitBackboneSpec {
        name: "custom",
        dim: 16,
        depth: 4,
        heads: 2,
        mlp_ratio: 2,
        patch_size: 16,
        window_size: 2,
        global_layers: [1, 3, 0, 0],
        num_global_layers: 2,
        num_register_tokens: 4,
        base_grid: 2,
        tap_layers: [1, 2, 3],
        sta_channels: [4, 8, 8],
    };
    let mk = |s| {
        VitStaBackbone::new(freeze_spec, 3, [8, 16, 16, 16], &mut Init::new(&mut CoreRng::seed(s))).unwrap()
    };
    let (bb_r, mut bb_c) = (mk(715), mk(715));
    bb_c.set_grad_checkpoint(true);
    for bb in [&bb_r, &bb_c] {
        bb.train();
        bb.parameters().into_iter().for_each(|p| p.set_requires_grad(false));
        bb.sta_p5_proj.parameters().into_iter().for_each(|p| p.set_requires_grad(true));
    }
    let x = rand_img_tensor(1, 32, 64, 716);
    let loss_bb = |bb: &VitStaBackbone, inp: &Tensor| {
        let (p2, p3, p4, p5, gs) = bb.forward_pyramid(inp).unwrap();
        pyr_mean_sq(&[&p2, &p3, &p4, &p5, &gs], false)
    };
    let (xr, xc) = (x.detach().requires_grad_(), x.detach().requires_grad_());
    let (gr, gc) = (loss_bb(&bb_r, &xr).backward().unwrap(), loss_bb(&bb_c, &xc).backward().unwrap());
    assert!(max_abs_diff(&f32s(gr.get(&xr).unwrap()), &f32s(gc.get(&xc).unwrap())) < 2e-4);
    assert_grad_parity(&bb_r, &bb_c, &gr, &gc, 1.0, 2e-4, false, "sta-only-freeze");
    for bb in [&bb_r, &bb_c] {
        bb.pos_embed.set_requires_grad(true);
        for blk in &bb.blocks.items()[2..] {
            blk.parameters().into_iter().for_each(|p| p.set_requires_grad(true));
        }
    }
    assert_grad_parity(
        &bb_r,
        &bb_c,
        &loss_bb(&bb_r, &x).backward().unwrap(),
        &loss_bb(&bb_c, &x).backward().unwrap(),
        1.0,
        2e-4,
        false,
        "partial-freeze",
    );

    // Footprint reduction at 800, CNN invariance, transfer partial-override deferral
    let l4 = mem_budget(Some(22 * GIB + 512 * MIB), 4 * GIB, 2 * GIB);
    let req_l4 = AutoBatchRequest {
        imgsz: 800,
        amp: true,
        requested_batch: 32,
        nominal_batch: 64,
        model_config: Some(vit_cfg("l", 80, "dinov2_s_reg4").to_model_config().unwrap()),
        ..base_auto_batch_req("folo2-l")
    };
    assert!(
        auto_batch_plan(&req_l4.clone().with_grad_checkpoint(true), &l4).unwrap().chosen_batch
            > auto_batch_plan(&req_l4, &l4).unwrap().chosen_batch
    );
    let cnn = base_auto_batch_req("folo2-l");
    assert_eq!(
        estimate_training_footprint(&cnn).unwrap(),
        estimate_training_footprint(&cnn.with_grad_checkpoint(true)).unwrap()
    );
    let partial =
        TrainConfig { transfer: true, v2_sparse_refine_layers: Some(1), ..TrainConfig::for_arch("folo2-l") };
    assert!(
        auto_batch_req(&partial, 80, 1000).model_config.is_none()
            && AutoBatchRequest::from_train_config(
                &TrainConfig { transfer: false, ..partial },
                80,
                1000,
                None,
                None,
                None
            )
            .is_err()
    );

    // Trainer resume & inherit
    let dir = TestDir::new("vit-sta-grad-ckpt-train");
    let ds = shapes_cfg(2, 1, 64, 15, &["circle", "square"]);
    let cfg = TrainConfig {
        epochs: 2,
        v2_vit_backbone: Some("vit_t".into()),
        backbone_lr_scale: 0.1,
        aux_head_gain: 0.25,
        grad_checkpoint: true,
        freeze_backbone_epochs: 1,
        ..tiny_v2(2, 2)
    };
    let (mut opts1, _) = train_opts(Some(&dir));
    opts1.after_epoch = Some(Box::new(StopAfter(1)));
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds), opts1).unwrap();
    assert!(trainer.detector().grad_checkpoint() && trainer.run().unwrap().status == RunStatus::Stopped);
    let last = dir.path().join("weights/last.folo");
    let mut resumed =
        Trainer::resume(&last, synth_train_data(&ds), train_opts(Some(&dir)).0, ResumeOverrides::default())
            .unwrap();
    assert!(
        resumed.config().grad_checkpoint
            && resumed.detector().grad_checkpoint()
            && resumed.run().unwrap().epochs_completed == 2
    );
    let loaded = FoloV2Model::open(&last).unwrap();
    assert!(!loaded.grad_checkpoint() && loaded.config().vit_backbone.as_deref() == Some("vit_t"));

    // GPU F32, AMP, and forward-plans parity
    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else { return };
    for (vit, seed) in [("vit_t", 801u64), ("dinov2_s_reg4", 802u64)] {
        let cfg = vit_cfg("n", 3, vit);
        let (mut m_ref, mut m_ck) = (v2_model(cfg.clone(), Some(seed)), v2_model(cfg, Some(seed)));
        m_ck.set_grad_checkpoint(true);
        m_ref.to_device(dev).unwrap();
        m_ck.to_device(dev).unwrap();
        m_ref.train();
        m_ck.train();
        let x_base = rand_img_tensor(1, 64, 96, seed + 20).to_device(dev).unwrap();
        check_v2_ckpt_parity(
            &m_ref,
            &m_ck,
            &x_base,
            false,
            1e-4,
            Some(1e-4),
            2e-4,
            false,
            &format!("{vit} F32"),
        );
        if ctx.caps().shader_f16 {
            check_v2_ckpt_parity(
                &m_ref,
                &m_ck,
                &x_base,
                true,
                1e-3,
                Some(1e-4),
                1e-4,
                false,
                &format!("{vit} AMP"),
            );
            let (m_ev_r, mut m_ev_c) = (m_ref.fused_eval_clone().unwrap(), m_ref.fused_eval_clone().unwrap());
            m_ev_c.set_grad_checkpoint(true);
            m_ev_r.set_forward_plans(true);
            m_ev_c.set_forward_plans(true);
            let _g = no_grad();
            let r_ref = m_ev_r.forward(&x_base).unwrap();
            let _ = m_ev_c.forward(&x_base).unwrap();
            let (r1, r2) = (m_ev_c.forward(&x_base).unwrap(), m_ev_c.forward(&x_base).unwrap());
            assert!(m_ev_c.plan_replays() > 0, "{vit} plans refused: {:?}", m_ev_c.plan_refusal());
            assert_bits_eq(&r_ref.box_raw, &r1.box_raw, &format!("{vit} eval box"));
            assert_bits_eq(&r1.box_raw, &r2.box_raw, &format!("{vit} replay box"));
        }
    }
}
