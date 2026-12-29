//! Integration tests for opt-in per-block gradient checkpointing (`grad_checkpoint`) on FOLO v2
//! `VitStaBackbone`:
//! - Default-disabled JSON omission on `TrainConfig` / `AutoBatchRequest` and non-persistence in `ModelConfig`,
//! - `Detector::set_grad_checkpoint` no-op on CNN/v1 and toggle on ViT v2,
//! - CPU F32 forward + ALL-parameter + input gradient parity (`vit_t` & `dinov2_s_reg4`),
//! - Full & partial frozen-backbone safety,
//! - Standalone `AutoBatchRequest::from_train_config` ViT resolution & VRAM reduction at `640` and `800`,
//! - `Trainer` + `Trainer::resume` with `grad_checkpoint = true` and `freeze_backbone_epochs = 1`,
//! - GPU F32, GPU F16 AMP gradient parity, and bit-exact `ForwardPlans` eval replay.

use folo_api::RunStatus;
use folo_nn::GradScaler;
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::model::v2::{VitBackboneSpec, VitStaBackbone};
use folo_vision::train::{AutoBatchRequest, ResumeOverrides, auto_batch_plan, estimate_training_footprint};
use folo_vision::{Detector, TrainConfig, Trainer};

use crate::*;

fn vit_cfg(scale: &str, nc: usize, vit: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_vit_backbone(Some(vit.into()))
}

#[test]
fn vit_sta_grad_checkpoint_cpu_parity_frozen_and_footprint() {
    // 1. Default-disabled JSON omission on TrainConfig & AutoBatchRequest, and never persisted in ModelConfig.
    let base_tcfg = TrainConfig::for_arch("folo2-l");
    assert!(!base_tcfg.grad_checkpoint);
    assert!(!serde_json::to_string(&base_tcfg).unwrap().contains("grad_checkpoint"));
    let ckpt_tcfg = TrainConfig { grad_checkpoint: true, ..base_tcfg.clone() };
    let ckpt_json = serde_json::to_string(&ckpt_tcfg).unwrap();
    assert!(ckpt_json.contains("\"grad_checkpoint\":true"));
    assert_eq!(serde_json::from_str::<TrainConfig>(&ckpt_json).unwrap(), ckpt_tcfg);

    let req_off = AutoBatchRequest::from_train_config(&base_tcfg, 80, 1000, None, None, None).unwrap();
    assert!(!req_off.grad_checkpoint);
    assert!(!serde_json::to_string(&req_off).unwrap().contains("grad_checkpoint"));
    let req_on = AutoBatchRequest::from_train_config(&ckpt_tcfg, 80, 1000, None, None, None).unwrap();
    assert!(req_on.grad_checkpoint);

    // 2. Detector::set_grad_checkpoint is a no-op on v1 and CNN v2, and toggles on ViT v2.
    let mut det_v1: Detector = FoloModel::new(ModelConfig::new("n", 4).unwrap()).unwrap().into();
    det_v1.set_grad_checkpoint(true);
    assert!(!det_v1.grad_checkpoint());
    let mut det_cnn: Detector = v2_model(v2_cfg("n", 4), Some(1)).into();
    det_cnn.set_grad_checkpoint(true);
    assert!(!det_cnn.grad_checkpoint());
    let mut det_vit: Detector = v2_model(vit_cfg("n", 4, "vit_t"), Some(2)).into();
    assert!(!det_vit.grad_checkpoint());
    det_vit.set_grad_checkpoint(true);
    assert!(det_vit.grad_checkpoint());
    det_vit.set_grad_checkpoint(false);
    assert!(!det_vit.grad_checkpoint());

    // 3. CPU F32 forward + ALL-parameter + input gradient parity for both vit_t (0 reg) and dinov2_s_reg4 (4 reg).
    for (vit, seed) in [("vit_t", 701u64), ("dinov2_s_reg4", 702u64)] {
        let cfg = vit_cfg("n", 3, vit);
        let m_ref = v2_model(cfg.clone(), Some(seed));
        let mut m_ckpt = v2_model(cfg, Some(seed));
        m_ckpt.set_grad_checkpoint(true);
        assert!(m_ckpt.grad_checkpoint());
        m_ref.train();
        m_ckpt.train();

        let mut rng = CoreRng::seed(seed + 10);
        let x_base = Tensor::rand_uniform([1, 3, 32, 64], 0.0, 1.0, &mut rng);
        let x_ref = x_base.detach().requires_grad_();
        let x_ckpt = x_base.detach().requires_grad_();

        let o_ref = m_ref.forward(&x_ref).unwrap();
        let o_ckpt = m_ckpt.forward(&x_ckpt).unwrap();
        assert!(
            max_abs_diff(&f32s(&o_ref.box_raw), &f32s(&o_ckpt.box_raw)) < 1e-5,
            "{vit} CPU box_raw mismatch"
        );
        assert!(
            max_abs_diff(&f32s(&o_ref.cls_raw), &f32s(&o_ckpt.cls_raw)) < 1e-5,
            "{vit} CPU cls_raw mismatch"
        );

        let g_ref = mean_sq(&o_ref.box_raw).add(&mean_sq(&o_ref.cls_raw)).unwrap().backward().unwrap();
        let g_ckpt = mean_sq(&o_ckpt.box_raw).add(&mean_sq(&o_ckpt.cls_raw)).unwrap().backward().unwrap();

        let dx_diff = max_abs_diff(&f32s(g_ref.get(&x_ref).unwrap()), &f32s(g_ckpt.get(&x_ckpt).unwrap()));
        assert!(dx_diff < 2e-4, "{vit} CPU dx grad diff={dx_diff}");

        let mut vit_block_params = 0usize;
        for ((name, p_ref), (_, p_ckpt)) in
            m_ref.named_parameters().into_iter().zip(m_ckpt.named_parameters())
        {
            if name.starts_with("backbone.block") {
                vit_block_params += 1;
            }
            let gr = f32s(g_ref.get(&p_ref).unwrap_or_else(|| panic!("{vit} ref grad missing for `{name}`")));
            let gc =
                f32s(g_ckpt.get(&p_ckpt).unwrap_or_else(|| panic!("{vit} ckpt grad missing for `{name}`")));
            assert!(gc.iter().all(|v| v.is_finite()), "{vit} non-finite ckpt grad for `{name}`");
            let d = max_abs_diff(&gr, &gc);
            assert!(d < 2e-4, "{vit} CPU grad diff for `{name}`: {d}");
        }
        assert_eq!(vit_block_params, 12 * 14, "{vit}: expected all 12*14 VitBlock params");
    }

    // 4. Frozen-backbone safety (both full freeze like `freeze_backbone_epochs` and partial block freeze)
    //    exercised on a fast 4-block custom ViT-STA fixture with 4 register tokens (windowed + global).
    {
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
        let make_bb = |seed: u64| {
            VitStaBackbone::new(
                freeze_spec,
                3,
                [8, 16, 16, 16],
                &mut folo_vision::model::blocks::Init::new(&mut CoreRng::seed(seed)),
            )
            .unwrap()
        };
        let bb_ref = make_bb(715);
        let mut bb_ckpt = make_bb(715);
        bb_ckpt.set_grad_checkpoint(true);
        for bb in [&bb_ref, &bb_ckpt] {
            bb.train();
            for p in bb.parameters() {
                p.set_requires_grad(false);
            }
        }
        let x = rand_img_tensor(1, 32, 64, 716);
        let loss_bb = |bb: &VitStaBackbone, inp: &Tensor| {
            let (p2, p3, p4, p5, gs) = bb.forward_pyramid(inp).unwrap();
            let loss = mean_sq(&p2)
                .add(&mean_sq(&p3))
                .unwrap()
                .add(&mean_sq(&p4))
                .unwrap()
                .add(&mean_sq(&p5))
                .unwrap()
                .add(&mean_sq(&gs))
                .unwrap();
            (p5, loss)
        };
        // All backbone params frozen + non-grad input: forward succeeds with zero panic & matching output.
        let (p5_r, _) = loss_bb(&bb_ref, &x);
        let (p5_c, _) = loss_bb(&bb_ckpt, &x);
        assert!(max_abs_diff(&f32s(&p5_r), &f32s(&p5_c)) < 1e-5);

        // Frozen ViT blocks with trainable STA + neck-like downstream (and trainable `x`): no panic, exact grads.
        for bb in [&bb_ref, &bb_ckpt] {
            for p in bb.sta_p5_proj.parameters() {
                p.set_requires_grad(true);
            }
        }
        let (xr, xc) = (x.detach().requires_grad_(), x.detach().requires_grad_());
        let (_, lr) = loss_bb(&bb_ref, &xr);
        let (_, lc) = loss_bb(&bb_ckpt, &xc);
        let (gr, gc) = (lr.backward().unwrap(), lc.backward().unwrap());
        assert!(max_abs_diff(&f32s(gr.get(&xr).unwrap()), &f32s(gc.get(&xc).unwrap())) < 2e-4);
        for ((name, pr), (_, pc)) in bb_ref.named_parameters().into_iter().zip(bb_ckpt.named_parameters()) {
            if name.starts_with("sta_p5_proj.") {
                assert!(max_abs_diff(&f32s(gr.get(&pr).unwrap()), &f32s(gc.get(&pc).unwrap())) < 2e-4);
            } else {
                assert!(gc.get(&pc).is_none(), "frozen `{name}` should have no grad");
            }
        }

        // Unfreeze only `pos_embed` + blocks 2..4 (mixed requires_grad across checkpointed blocks).
        for bb in [&bb_ref, &bb_ckpt] {
            bb.pos_embed.set_requires_grad(true);
            for blk in &bb.blocks.items()[2..] {
                for p in blk.parameters() {
                    p.set_requires_grad(true);
                }
            }
        }
        let (_, lr2) = loss_bb(&bb_ref, &x);
        let (_, lc2) = loss_bb(&bb_ckpt, &x);
        let (gr2, gc2) = (lr2.backward().unwrap(), lc2.backward().unwrap());
        for ((name, pr), (_, pc)) in bb_ref.named_parameters().into_iter().zip(bb_ckpt.named_parameters()) {
            match (gr2.get(&pr), gc2.get(&pc)) {
                (Some(a), Some(b)) => {
                    let d = max_abs_diff(&f32s(a), &f32s(b));
                    assert!(d < 2e-4, "partial-freeze grad diff `{name}`: {d}");
                }
                (None, None) => {}
                (a, b) => panic!(
                    "partial-freeze grad presence mismatch for `{name}`: ref={} ckpt={}",
                    a.is_some(),
                    b.is_some()
                ),
            }
        }
    }

    // 5. auto_batch/footprint.rs VRAM reduction for folo2-l + dinov2_s_reg4 at 640 and 800 (F32 & AMP),
    //    including standalone `AutoBatchRequest::from_train_config` without explicit `.with_model_config(...)`.
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let mc_vit = vit_cfg("l", 80, "dinov2_s_reg4").to_model_config().unwrap();
    for (imgsz, off_amp_mib, on_amp_mib) in
        [(640u32, 1000..=1400, 350..=550), (800u32, 1600..=2200, 550..=800)]
    {
        for amp in [false, true] {
            let tcfg_off = TrainConfig {
                imgsz,
                amp,
                v2_vit_backbone: Some("dinov2_s_reg4".into()),
                ..TrainConfig::for_arch("folo2-l")
            };
            let tcfg_on = TrainConfig { grad_checkpoint: true, ..tcfg_off.clone() };
            let req_off = AutoBatchRequest::from_train_config(&tcfg_off, 80, 1000, None, None, None).unwrap();
            let req_on = AutoBatchRequest::from_train_config(&tcfg_on, 80, 1000, None, None, None).unwrap();
            assert_eq!(
                req_off.model_config.as_ref().and_then(|m| m.vit_backbone.as_deref()),
                Some("dinov2_s_reg4"),
                "from_train_config must resolve v2_vit_backbone without .with_model_config()"
            );
            let fp_off = estimate_training_footprint(&req_off).unwrap();
            let fp_on = estimate_training_footprint(&req_on).unwrap();
            // Standalone from_train_config matches explicit with_model_config bit-for-bit.
            assert_eq!(
                fp_on,
                estimate_training_footprint(&req_on.clone().with_model_config(mc_vit.clone())).unwrap()
            );
            assert_eq!(fp_off.model_params, fp_on.model_params, "imgsz={imgsz} amp={amp}");
            assert_eq!(fp_off.fixed_bytes, fp_on.fixed_bytes, "imgsz={imgsz} amp={amp}");
            let ratio = fp_off.per_sample_bytes as f64 / fp_on.per_sample_bytes as f64;
            let min_ratio = if amp { 2.5 } else { 2.2 };
            assert!(
                ratio >= min_ratio,
                "expected >={min_ratio}x per-sample VRAM reduction for folo2-l+dinov2_s_reg4 imgsz={imgsz} amp={amp}, got {ratio:.2}x (off={} on={})",
                fp_off.per_sample_bytes,
                fp_on.per_sample_bytes
            );
            if amp {
                let (off_m, on_m) = (fp_off.per_sample_bytes / MIB, fp_on.per_sample_bytes / MIB);
                assert!(
                    off_amp_mib.contains(&off_m) && on_amp_mib.contains(&on_m),
                    "unexpected AMP per-sample MiB at {imgsz}: off={off_m} MiB, on={on_m} MiB"
                );
            }
        }
    }
    // Verify L4 (22.5 GiB) auto_batch unlocks a significantly larger micro-batch at 800px AMP.
    let l4 = mem_budget(Some(22 * GIB + 512 * MIB), 4 * GIB, 2 * GIB);
    let req_l4_off = AutoBatchRequest {
        imgsz: 800,
        amp: true,
        requested_batch: 32,
        nominal_batch: 64,
        model_config: Some(mc_vit),
        ..base_auto_batch_req("folo2-l")
    };
    let plan_off = auto_batch_plan(&req_l4_off, &l4).unwrap();
    let plan_on = auto_batch_plan(&req_l4_off.with_grad_checkpoint(true), &l4).unwrap();
    assert!(
        plan_on.fits && plan_on.chosen_batch > plan_off.chosen_batch,
        "L4 800px auto_batch should grow with grad_checkpoint: off={} on={}",
        plan_off.chosen_batch,
        plan_on.chosen_batch
    );

    // CNN folo2-l footprint is unaffected by grad_checkpoint.
    let cnn_off = base_auto_batch_req("folo2-l");
    assert_eq!(
        estimate_training_footprint(&cnn_off).unwrap(),
        estimate_training_footprint(&cnn_off.with_grad_checkpoint(true)).unwrap()
    );

    // Transfer runs may carry partial v2 overrides whose prerequisites come from the checkpoint
    // (e.g. `v2_sparse_refine_layers=1` inheriting `sparse_refine_k` from `--weights`):
    // `from_train_config` must defer to `.with_model_config(...)` instead of failing early,
    // while non-transfer runs still reject the incomplete override.
    let partial_transfer =
        TrainConfig { transfer: true, v2_sparse_refine_layers: Some(1), ..TrainConfig::for_arch("folo2-l") };
    let req_partial = AutoBatchRequest::from_train_config(&partial_transfer, 80, 1000, None, None, None)
        .expect("transfer run with partial v2 override must defer model_config to caller");
    assert!(req_partial.model_config.is_none());
    let partial_scratch = TrainConfig { transfer: false, ..partial_transfer };
    assert!(
        AutoBatchRequest::from_train_config(&partial_scratch, 80, 1000, None, None, None).is_err(),
        "non-transfer run with incomplete v2 override must still be rejected"
    );
}

#[test]
fn vit_sta_grad_checkpoint_trainer_and_resume_smoke() {
    let dir = TestDir::new("vit-sta-grad-ckpt-train");
    let ds_cfg = shapes_cfg(2, 1, 64, 15, &["circle", "square"]);
    let cfg = TrainConfig {
        epochs: 2,
        v2_vit_backbone: Some("vit_t".into()),
        grad_checkpoint: true,
        freeze_backbone_epochs: 1,
        ..tiny_v2(2, 2)
    };
    let (mut opts1, _) = train_opts(Some(&dir));
    opts1.after_epoch = Some(Box::new(StopAfter(1)));
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds_cfg), opts1).unwrap();
    assert!(trainer.detector().grad_checkpoint(), "Trainer::new must enable grad_checkpoint");
    // Run 1 epoch (frozen backbone), stop cleanly, save checkpoint, then resume for epoch 2 (unfrozen).
    let stop1 = trainer.run().unwrap();
    assert_eq!((stop1.status, stop1.epochs_completed), (RunStatus::Stopped, 1));
    let last_path = dir.path().join("weights/last.folo");
    let ckpt = ModelFile::open(&last_path).unwrap();
    assert_eq!(ckpt.checkpoint().unwrap().train.get("grad_checkpoint").and_then(|v| v.as_bool()), Some(true));
    assert!(
        !serde_json::to_string(&ckpt.metadata().config).unwrap().contains("grad_checkpoint"),
        "grad_checkpoint must never be persisted into inference ModelConfig"
    );

    let mut resumed = Trainer::resume(
        &last_path,
        synth_train_data(&ds_cfg),
        train_opts(Some(&dir)).0,
        ResumeOverrides::default(),
    )
    .unwrap();
    assert!(resumed.config().grad_checkpoint);
    assert!(resumed.detector().grad_checkpoint(), "Trainer::resume must restore grad_checkpoint");
    let summary = resumed.run().unwrap();
    assert_eq!(summary.status, RunStatus::Completed);
    assert_eq!(resumed.epochs_completed(), 2);

    // Inference reload never enables grad_checkpoint.
    let loaded = FoloV2Model::open(&last_path).unwrap();
    assert!(!loaded.grad_checkpoint());
}

#[test]
fn vit_sta_grad_checkpoint_gpu_f32_amp_and_forward_plans() {
    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else {
        eprintln!("skipping vit_sta grad_checkpoint GPU test (no hardware GPU)");
        return;
    };
    for (vit, seed) in [("vit_t", 801u64), ("dinov2_s_reg4", 802u64)] {
        let cfg = vit_cfg("n", 3, vit);
        let mut m_ref = v2_model(cfg.clone(), Some(seed));
        let mut m_ckpt = v2_model(cfg, Some(seed));
        m_ckpt.set_grad_checkpoint(true);
        m_ref.to_device(dev).unwrap();
        m_ckpt.to_device(dev).unwrap();
        m_ref.train();
        m_ckpt.train();

        let mut rng = CoreRng::seed(seed + 20);
        let x_base = Tensor::rand_uniform([1, 3, 64, 96], 0.0, 1.0, &mut rng).to_device(dev).unwrap();

        // GPU F32 forward + ALL-parameter + input gradient parity.
        let (x_ref, x_ckpt) = (x_base.detach().requires_grad_(), x_base.detach().requires_grad_());
        let o_ref = m_ref.forward(&x_ref).unwrap();
        let o_ckpt = m_ckpt.forward(&x_ckpt).unwrap();
        assert!(
            max_abs_diff(&f32_host(&o_ref.box_raw), &f32_host(&o_ckpt.box_raw)) < 1e-4,
            "{vit} GPU F32 box_raw diff"
        );
        assert!(
            max_abs_diff(&f32_host(&o_ref.cls_raw), &f32_host(&o_ckpt.cls_raw)) < 1e-4,
            "{vit} GPU F32 cls_raw diff"
        );
        let g_ref = mean_sq(&o_ref.box_raw).add(&mean_sq(&o_ref.cls_raw)).unwrap().backward().unwrap();
        let g_ckpt = mean_sq(&o_ckpt.box_raw).add(&mean_sq(&o_ckpt.cls_raw)).unwrap().backward().unwrap();
        assert!(
            max_abs_diff(&f32_host(g_ref.get(&x_ref).unwrap()), &f32_host(g_ckpt.get(&x_ckpt).unwrap()))
                < 1e-4,
            "{vit} GPU F32 dx grad diff"
        );
        for ((name, pr), (_, pc)) in m_ref.named_parameters().into_iter().zip(m_ckpt.named_parameters()) {
            let dr =
                f32_host(g_ref.get(&pr).unwrap_or_else(|| panic!("{vit} GPU F32 ref grad missing `{name}`")));
            let dc = f32_host(
                g_ckpt.get(&pc).unwrap_or_else(|| panic!("{vit} GPU F32 ckpt grad missing `{name}`")),
            );
            let d = max_abs_diff(&dr, &dc);
            assert!(d < 2e-4, "{vit} GPU F32 grad diff `{name}`: {d}");
        }

        // GPU F16 AMP forward + ALL-parameter + input gradient parity.
        if ctx.caps().shader_f16 {
            let scaler = GradScaler::new();
            let (xa_ref, xa_ckpt) = (x_base.detach().requires_grad_(), x_base.detach().requires_grad_());
            let oa_ref = folo_core::with_autocast(true, || m_ref.forward(&xa_ref)).unwrap();
            let oa_ckpt = folo_core::with_autocast(true, || m_ckpt.forward(&xa_ckpt)).unwrap();
            assert!(
                max_abs_diff(&f32_host(&oa_ref.box_raw), &f32_host(&oa_ckpt.box_raw)) < 1e-3,
                "{vit} GPU AMP box_raw diff"
            );
            assert!(
                max_abs_diff(&f32_host(&oa_ref.cls_raw), &f32_host(&oa_ckpt.cls_raw)) < 1e-3,
                "{vit} GPU AMP cls_raw diff"
            );
            let scale = scaler.scale() as f32;
            let ga_ref = mean_sq_f32(&oa_ref.box_raw)
                .add(&mean_sq_f32(&oa_ref.cls_raw))
                .unwrap()
                .mul_scalar(scale)
                .unwrap()
                .backward()
                .unwrap();
            let ga_ckpt = mean_sq_f32(&oa_ckpt.box_raw)
                .add(&mean_sq_f32(&oa_ckpt.cls_raw))
                .unwrap()
                .mul_scalar(scale)
                .unwrap()
                .backward()
                .unwrap();
            let dx_r: Vec<f32> =
                f32_host(ga_ref.get(&xa_ref).unwrap()).into_iter().map(|v| v / scale).collect();
            let dx_c: Vec<f32> =
                f32_host(ga_ckpt.get(&xa_ckpt).unwrap()).into_iter().map(|v| v / scale).collect();
            let dx_d = max_abs_diff(&dx_r, &dx_c);
            assert!(dx_d < 1e-4, "{vit} GPU AMP unscaled dx grad diff={dx_d}");
            for ((name, pr), (_, pc)) in m_ref.named_parameters().into_iter().zip(m_ckpt.named_parameters()) {
                let dr: Vec<f32> = f32_host(
                    ga_ref.get(&pr).unwrap_or_else(|| panic!("{vit} AMP ref grad missing `{name}`")),
                )
                .into_iter()
                .map(|v| v / scale)
                .collect();
                let dc: Vec<f32> = f32_host(
                    ga_ckpt.get(&pc).unwrap_or_else(|| panic!("{vit} AMP ckpt grad missing `{name}`")),
                )
                .into_iter()
                .map(|v| v / scale)
                .collect();
                assert!(dc.iter().all(|v| v.is_finite()), "{vit} AMP non-finite grad `{name}`");
                let d = max_abs_diff(&dr, &dc);
                assert!(d < 1e-4, "{vit} GPU AMP unscaled grad diff `{name}`: {d}");
            }

            // Eval mode + ForwardPlans must be 100% unaffected when grad_checkpoint is enabled.
            let m_eval_ref = m_ref.fused_eval_clone().unwrap();
            let mut m_eval_ckpt = m_ref.fused_eval_clone().unwrap();
            m_eval_ckpt.set_grad_checkpoint(true);
            m_eval_ref.set_forward_plans(true);
            m_eval_ckpt.set_forward_plans(true);
            let _g = no_grad();
            let r_ref = m_eval_ref.forward(&x_base).unwrap();
            let _ = m_eval_ckpt.forward(&x_base).unwrap();
            let r_ck1 = m_eval_ckpt.forward(&x_base).unwrap();
            let r_ck2 = m_eval_ckpt.forward(&x_base).unwrap();
            assert!(
                m_eval_ckpt.plan_replays() > 0,
                "{vit} ForwardPlans refused with grad_checkpoint=true: {:?}",
                m_eval_ckpt.plan_refusal()
            );
            assert_eq!(
                r_ref.box_raw.to_cpu_storage().unwrap().as_bytes(),
                r_ck1.box_raw.to_cpu_storage().unwrap().as_bytes(),
                "{vit} eval box_raw must be bit-identical with grad_checkpoint=true"
            );
            assert_eq!(
                r_ck1.box_raw.to_cpu_storage().unwrap().as_bytes(),
                r_ck2.box_raw.to_cpu_storage().unwrap().as_bytes(),
                "{vit} ForwardPlans replay mismatch"
            );
        }
    }
}
