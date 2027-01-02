//! Per-block gradient checkpointing (`grad_checkpoint`) parity on `VitStaBackbone`.

use folo_api::RunStatus;
use folo_test_support::TestDir;
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::{VitBackboneSpec, VitStaBackbone};
use folo_vision::train::{AutoBatchRequest, ResumeOverrides, auto_batch_plan, estimate_training_footprint};
use folo_vision::{Detector, TrainConfig, Trainer};

use crate::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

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
