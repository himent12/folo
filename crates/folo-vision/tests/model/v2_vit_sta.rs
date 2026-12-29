//! Integration tests for FOLO v2 Windowed+Global ViT + Spatial Tuning Adapter (`VitStaBackbone`):
//! - Default JSON omission, `ModelConfig`/`FoloV2Config`/`TrainConfig` round-trip & validation,
//! - Exact fused parameter counts (`folo2-l + dinov2_s <= 30.5M`, `folo2-s + vit_t <= 9.6M`) and
//!   `auto_batch` exact `model_params` accounting,
//! - `StandardGroups` / `MuSgd(Geo)` exclusion of `pos_embed`, `register_tokens`, `ls1`, `ls2`, and `norm*`,
//!   plus `Detector::backbone_parameters()` coverage,
//! - Multi-scale & rectangular forward shapes (`64×64`, `96×96`, `64×96`, `96×128`), window-divisible &
//!   non-divisible global-fallback paths,
//! - `fuse()` parity, `.folo` save/load, strict inference load, and partial backbone-only transfer
//!   (matching `bench/distill/convert_dinov2_backbone.py`),
//! - 1-step `Trainer` smoke test (with `v2_vit_backbone`, `backbone_lr_scale`, and `aux_head_gain`),
//! - CPU vs GPU parity (`F32`, `F16` AMP forward+backward, fused `F16` + `ForwardPlans` replay).

use folo_api::RunStatus;
use folo_nn::io::{FloatDType, ModelFile, safetensors};
use folo_nn::optim::{MuSgd, MuonGeoMode, StandardGroups};
use folo_nn::{GradScaler, init};
use folo_test_support::TestDir;
use folo_vision::model::v2::{VitBackboneSpec, VitStaBackbone};
use folo_vision::train::{AutoBatchRequest, estimate_training_footprint};
use folo_vision::{Detector, TrainConfig, TrainOptions, Trainer};

use crate::*;

const FOLO2L_DINOV2S_MAX_FUSED_PARAMS: usize = 30_500_000;
const FOLO2S_VITT_MAX_FUSED_PARAMS: usize = 9_600_000;

fn vit_cfg(scale: &str, nc: usize, vit: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_vit_backbone(Some(vit.into()))
}

#[test]
fn vit_sta_params_serde_groups_and_auto_batch_footprint() {
    // Default config JSON omits `vit_backbone` cleanly (bit-identical to CNN v2).
    let base_cfg = v2_cfg("l", 80);
    assert!(!serde_json::to_string(&base_cfg).unwrap().contains("vit_backbone"));
    assert!(!serde_json::to_string(&base_cfg.to_model_config().unwrap()).unwrap().contains("vit_backbone"));

    // Invalid vit_backbone configs fail closed.
    for bad in [
        v2_cfg("l", 80).with_vit_backbone(Some("dinov2_giant".into())),
        vit_cfg("l", 80, "dinov2_s").with_spec(2),
        vit_cfg("l", 80, "dinov2_s").with_aifi_layers(1),
        vit_cfg("l", 80, "dinov2_s").with_area_attn(true),
        vit_cfg("l", 80, "dinov2_s").with_spatial_pe(true),
        vit_cfg("l", 80, "dinov2_s").with_wide_p5(true),
    ] {
        assert!(bad.validate().is_err(), "expected validation error for {bad:?}");
    }

    // Parameter budgets and exact auto_batch footprint accounting across all three built-in specs.
    for (scale, vit, max_fused) in [
        ("l", "dinov2_s", FOLO2L_DINOV2S_MAX_FUSED_PARAMS),
        ("l", "dinov2_s_reg4", FOLO2L_DINOV2S_MAX_FUSED_PARAMS),
        ("s", "vit_t", FOLO2S_VITT_MAX_FUSED_PARAMS),
    ] {
        let cfg = vit_cfg(scale, 80, vit);
        let mc = cfg.to_model_config().unwrap();
        assert_eq!(FoloV2Config::from_model_config(&mc).unwrap(), cfg);

        let mut m = v2_model(cfg.clone(), Some(7));
        let unfused_params = m.num_parameters();
        let tcfg = TrainConfig {
            imgsz: 640,
            v2_vit_backbone: Some(vit.into()),
            ..TrainConfig::for_arch(format!("folo2-{scale}"))
        };
        let req = AutoBatchRequest::from_train_config(&tcfg, 80, 16, None, None, None)
            .unwrap()
            .with_model_config(mc);
        assert_eq!(
            estimate_training_footprint(&req).unwrap().model_params,
            unfused_params,
            "auto_batch footprint params mismatch for folo2-{scale}+{vit}"
        );

        m.fuse().unwrap();
        let fused_params = m.num_parameters();
        println!("folo2-{scale} + {vit:<14} unfused={unfused_params:>10}  fused={fused_params:>10}");
        assert!(
            fused_params <= max_fused,
            "folo2-{scale} + {vit}: fused params {fused_params} exceed limit {max_fused}"
        );
    }

    // StandardGroups & MuSGD(Geo) exclusion of pos_embed, register_tokens, ls1, ls2, and norm*,
    // plus Detector::backbone_parameters() completeness.
    let m_reg = v2_model(vit_cfg("n", 4, "dinov2_s_reg4"), Some(11));
    let sg = StandardGroups::from_module(&m_reg);
    let in_bn = |want: &str| {
        sg.bn.iter().any(|(n, _)| n == want)
            && sg.decay.iter().all(|(n, _)| n != want)
            && sg.bias.iter().all(|(n, _)| n != want)
    };
    let in_bias = |want: &str| {
        sg.bias.iter().any(|(n, _)| n == want)
            && sg.decay.iter().all(|(n, _)| n != want)
            && sg.bn.iter().all(|(n, _)| n != want)
    };
    for want in [
        "backbone.pos_embed",
        "backbone.register_tokens",
        "backbone.block0.ls1",
        "backbone.block0.ls2",
        "backbone.block11.ls1",
        "backbone.block11.ls2",
        "backbone.block0.norm1.weight",
        "backbone.block0.norm2.weight",
        "backbone.norm.weight",
    ] {
        assert!(in_bn(want), "expected `{want}` in StandardGroups::bn (no WD / no Muon)");
    }
    for want in [
        "backbone.patch_embed.bias",
        "backbone.block0.norm1.bias",
        "backbone.block0.norm2.bias",
        "backbone.block0.qkv.bias",
        "backbone.block0.proj.bias",
        "backbone.block0.fc1.bias",
        "backbone.block0.fc2.bias",
        "backbone.norm.bias",
    ] {
        assert!(in_bias(want), "expected `{want}` in StandardGroups::bias (no WD / no Muon)");
    }
    assert!(sg.depthwise.contains("backbone.sta_p5_down.conv.weight"));
    assert!(sg.decay.iter().any(|(n, _)| n == "backbone.patch_embed.weight"));
    assert!(sg.decay.iter().any(|(n, _)| n == "backbone.block0.qkv.weight"));

    // MuSGD with Conv-GeoMuon constructs cleanly over ViT+STA groups.
    let groups = sg.into_groups(1e-3, 0.9, 1e-4);
    let _opt = MuSgd::with_ortho_and_geo(
        groups,
        folo_nn::optim::MuSgdWeights::default(),
        folo_nn::optim::MuonOrtho::Polar4,
        MuonGeoMode::Geo,
    )
    .unwrap();

    // Detector::backbone_parameters() returns every ViT + STA parameter.
    let expected_bb_count = m_reg.backbone.parameters().len();
    let expected_bb_named = m_reg.backbone.named_parameters().len();
    assert_eq!(expected_bb_count, expected_bb_named);
    let det: Detector = m_reg.into();
    assert_eq!(det.backbone_parameters().len(), expected_bb_count);
    assert!(expected_bb_count > 150, "expected ViT+STA backbone params, got {expected_bb_count}");
}

#[test]
fn vit_sta_multiscale_shapes_fuse_io_and_partial_transfer() {
    let dir = TestDir::new("vit-sta-io");

    // Fast CPU multi-scale & rectangular forward shapes on full `folo2-s + vit_t`, `folo2-l + dinov2_s`,
    // and `folo2-l + dinov2_s_reg4` (small valid multiples of 32 keep CPU CI runtime ~1-2s).
    for (scale, vit, shapes) in [
        ("s", "vit_t", &[(64usize, 64usize), (64, 96)][..]),
        ("l", "dinov2_s", &[(32, 64)][..]),
        ("l", "dinov2_s_reg4", &[(32, 64)][..]),
    ] {
        let mut m = v2_model(vit_cfg(scale, 4, vit), Some(19));
        m.fuse().unwrap();
        let _g = no_grad();
        let mut rng = CoreRng::seed(29);
        for &(h, w) in shapes {
            let x = Tensor::rand_uniform([1, 3, h, w], 0.0, 1.0, &mut rng);
            let out = m.forward(&x).unwrap();
            let anchors = (h / 8) * (w / 8) + (h / 16) * (w / 16) + (h / 32) * (w / 32);
            assert_eq!(out.box_raw.dims(), [1, 64, anchors], "{scale}+{vit} {h}x{w}");
            assert_eq!(out.cls_raw.dims(), [1, 4, anchors], "{scale}+{vit} {h}x{w}");
            assert!(f32_host(&out.box_raw).iter().all(|v| v.is_finite()));
            assert!(f32_host(&out.cls_raw).iter().all(|v| v.is_finite()));
        }
    }

    // Exercise exact base-grid, square/rectangular window-divisible (`96×96`, `64×96`, `96×128`), and
    // non-divisible global-fallback (`160×160` -> `10×10` with `ws=3`) quickly on CPU.
    {
        let mut rng = CoreRng::seed(23);
        let tiny_ws3 = VitBackboneSpec {
            name: "custom",
            dim: 16,
            depth: 2,
            heads: 2,
            mlp_ratio: 2,
            patch_size: 16,
            window_size: 3,
            global_layers: [1, 0, 0, 0],
            num_global_layers: 1,
            num_register_tokens: 4,
            base_grid: 4,
            tap_layers: [0, 0, 1],
            sta_channels: [4, 8, 8],
        };
        let bb = VitStaBackbone::new(
            tiny_ws3,
            3,
            [8, 16, 16, 16],
            &mut folo_vision::model::blocks::Init::new(&mut rng),
        )
        .unwrap();
        bb.eval();
        let _g = no_grad();
        for (h, w) in [(64usize, 64usize), (96, 96), (64, 96), (96, 128), (160, 160)] {
            let x = Tensor::rand_uniform([1, 3, h, w], 0.0, 1.0, &mut rng);
            let (p2, p3, p4, p5, gs) = bb.forward_pyramid(&x).unwrap();
            assert_eq!(p2.dims(), [1, 8, h / 4, w / 4]);
            assert_eq!(p3.dims(), [1, 16, h / 8, w / 8]);
            assert_eq!(p4.dims(), [1, 16, h / 16, w / 16]);
            assert_eq!(p5.dims(), [1, 16, h / 32, w / 32]);
            assert_eq!(gs.dims(), [1, 8]);
        }
    }

    // Fuse parity, `.folo` save/load round-trip, and strict inference load (`vit_t` with `o2o + iou + fdr1 + mhc`).
    let full_cfg = vit_cfg("n", 3, "vit_t")
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_mhc_neck(true);
    check_strict_inference_load(full_cfg.to_model_config().unwrap());

    let m = v2_model(full_cfg.clone(), Some(31));
    randomize_bn_params(&m, 32, (0.8, 1.2), (-0.1, 0.1));
    m.eval();
    let x = rand_img_tensor(1, 32, 64, 33);
    let y_unfused = run_v2_both_heads(&m, &x);
    let unfused_path = dir.path().join("vit_unfused.folo");
    m.save(&unfused_path).unwrap();
    let reopened = FoloV2Model::open(&unfused_path).unwrap();
    assert_v2_heads_close(&y_unfused, &run_v2_both_heads(&reopened, &x), 1e-6, "vit unfused reload");

    let mut fused = m.fused_eval_clone().unwrap();
    let y_fused = run_v2_both_heads(&fused, &x);
    assert_v2_heads_close(&y_unfused, &y_fused, 1e-4, "vit fuse parity");
    let fused_path = dir.path().join("vit_fused.folo");
    fused.export(&fused_path, FloatDType::F32).unwrap();
    let reopened_fused = FoloV2Model::open(&fused_path).unwrap();
    assert!(reopened_fused.is_fused());
    assert_v2_heads_close(&y_fused, &run_v2_both_heads(&reopened_fused, &x), 1e-6, "vit fused reload");
    assert!(fused.set_int8(None).is_ok());

    // Partial backbone-only transfer matching `bench/distill/convert_dinov2_backbone.py`:
    // save ONLY ViT tensors (`backbone.patch_embed.*`, `backbone.pos_embed`, `backbone.block*.*`,
    // `backbone.norm.*`) as a `.folo` weights file, then transfer into a fresh model with different nc.
    let src_vit = v2_model(vit_cfg("s", 80, "vit_t"), Some(41));
    let vit_only: Vec<(String, Tensor)> = src_vit
        .state()
        .into_iter()
        .filter(|(n, _)| n.starts_with("backbone.") && !n.starts_with("backbone.sta_"))
        .collect();
    assert_eq!(vit_only.len(), 5 + 12 * 14, "expected 173 pure ViT tensors");
    let pretrain_path = dir.path().join("vit_t_pretrained.folo");
    safetensors::write_file(&pretrain_path, Some(&src_vit.metadata().unwrap().to_map()), &vit_only).unwrap();

    let dst = v2_model(vit_cfg("s", 5, "vit_t"), Some(42));
    let pre_sta = f32s(&dst.backbone.as_vit().unwrap().sta_stem.conv.weight);
    let report = dst.transfer_from(&ModelFile::open(&pretrain_path).unwrap()).unwrap();
    assert_eq!(report.loaded.len(), vit_only.len());
    assert!(report.skipped.is_empty());
    assert_bits_eq(
        &dst.backbone.as_vit().unwrap().pos_embed,
        &src_vit.backbone.as_vit().unwrap().pos_embed,
        "transferred pos_embed",
    );
    assert_bits_eq(
        &dst.backbone.as_vit().unwrap().patch_embed.weight,
        &src_vit.backbone.as_vit().unwrap().patch_embed.weight,
        "transferred patch_embed",
    );
    assert_eq!(
        f32s(&dst.backbone.as_vit().unwrap().sta_stem.conv.weight),
        pre_sta,
        "STA weights keep fresh initialization on ViT-only transfer"
    );
}

#[test]
fn vit_sta_trainer_smoke_and_checkpoint_roundtrip() {
    let dir = TestDir::new("vit-sta-train");
    let ds_cfg = shapes_cfg(2, 1, 64, 12, &["circle", "square"]);
    let cfg = TrainConfig {
        v2_vit_backbone: Some("vit_t".into()),
        backbone_lr_scale: 0.1,
        aux_head_gain: 0.25,
        ..tiny_v2(1, 2)
    };
    let mut trainer = Trainer::new(cfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    let summary = trainer.run().unwrap();
    assert_eq!(summary.status, RunStatus::Completed);
    assert_eq!(trainer.epochs_completed(), 1);

    let last_path = dir.path().join("weights/last.folo");
    let ckpt = ModelFile::open(&last_path).unwrap();
    assert_eq!(ckpt.metadata().config.vit_backbone.as_deref(), Some("vit_t"));
    let loaded = FoloV2Model::open(&last_path).unwrap();
    assert_eq!(loaded.config().vit_backbone.as_deref(), Some("vit_t"));

    // Verify transfer inheritance through Trainer::new (`--weights` preserves `vit_backbone`).
    let t_inh = Trainer::new(
        tiny_v2(1, 2),
        synth_train_data(&ds_cfg),
        TrainOptions { weights: Some(last_path), ..Default::default() },
    )
    .unwrap();
    let Detector::V2(im) = t_inh.detector() else { panic!("expected V2") };
    assert_eq!(im.config().vit_backbone.as_deref(), Some("vit_t"));
}

#[test]
fn vit_sta_cpu_vs_gpu_f32_amp_and_forward_plans_parity() {
    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else {
        eprintln!("skipping vit_sta GPU parity test (no hardware GPU)");
        return;
    };
    let mut rng = CoreRng::seed(501);

    // 1. Standalone tiny VitStaBackbone CPU F32 vs GPU F32 forward + backward parity at batch B=2
    //    (exercising windowed + global attention, pos_embed interp, 4 register tokens, and batch isolation).
    let spec = VitBackboneSpec {
        name: "custom",
        dim: 32,
        depth: 2,
        heads: 2,
        mlp_ratio: 2,
        patch_size: 16,
        window_size: 2,
        global_layers: [1, 0, 0, 0],
        num_global_layers: 1,
        num_register_tokens: 4,
        base_grid: 2,
        tap_layers: [0, 0, 1],
        sta_channels: [8, 16, 16],
    };
    let cpu_bb =
        VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut folo_vision::model::blocks::Init::new(&mut rng))
            .unwrap();
    let mut gpu_bb =
        VitStaBackbone::new(spec, 3, [16, 32, 32, 32], &mut folo_vision::model::blocks::Init::new(&mut rng))
            .unwrap();
    for (s, d) in cpu_bb.named_tensors().into_iter().zip(gpu_bb.named_tensors()) {
        assert_eq!(s.name, d.name);
        init::copy_(&d.tensor, &s.tensor).unwrap();
    }
    gpu_bb.to_device(dev).unwrap();
    let x_cpu = Tensor::rand_uniform([2, 3, 64, 96], 0.0, 1.0, &mut rng);
    let x_gpu = x_cpu.to_device(dev).unwrap();

    // Eval-mode batch isolation with B=2 and num_register_tokens=4 (windowed + global):
    // each batch slice must match independent B=1 execution with zero cross-batch leakage.
    cpu_bb.eval();
    {
        let _g = no_grad();
        let (p2_b, p3_b, p4_b, p5_b, gs_b) = cpu_bb.forward_pyramid(&x_cpu).unwrap();
        for bi in 0..2 {
            let xi = x_cpu.narrow(0, bi, 1).unwrap().contiguous().unwrap();
            let (p2_i, p3_i, p4_i, p5_i, gs_i) = cpu_bb.forward_pyramid(&xi).unwrap();
            for (tag, full, single) in [
                ("p2", &p2_b, &p2_i),
                ("p3", &p3_b, &p3_i),
                ("p4", &p4_b, &p4_i),
                ("p5", &p5_b, &p5_i),
                ("gs", &gs_b, &gs_i),
            ] {
                let slice = full.narrow(0, bi, 1).unwrap().contiguous().unwrap();
                let d = max_abs_diff(&f32s(&slice), &f32s(single));
                assert!(d < 1e-5, "B=2 register isolation {tag}[{bi}] diff={d}");
            }
        }
    }

    cpu_bb.train();
    gpu_bb.train();
    let (p2_c, p3_c, p4_c, p5_c, gs_c) = cpu_bb.forward_pyramid(&x_cpu.clone().requires_grad_()).unwrap();
    let loss_c = mean_sq(&p2_c)
        .add(&mean_sq(&p3_c))
        .unwrap()
        .add(&mean_sq(&p4_c))
        .unwrap()
        .add(&mean_sq(&p5_c))
        .unwrap()
        .add(&mean_sq(&gs_c))
        .unwrap();
    let g_cpu = loss_c.backward().unwrap();

    let (p2_g, p3_g, p4_g, p5_g, gs_g) = gpu_bb.forward_pyramid(&x_gpu.clone().requires_grad_()).unwrap();
    for (tag, a, b) in [
        ("p2", &p2_c, &p2_g),
        ("p3", &p3_c, &p3_g),
        ("p4", &p4_c, &p4_g),
        ("p5", &p5_c, &p5_g),
        ("gs", &gs_c, &gs_g),
    ] {
        let d = max_abs_diff(&f32s(a), &f32_host(b));
        assert!(d < 1e-3, "GPU F32 {tag} diff={d}");
    }
    let loss_g = mean_sq(&p2_g)
        .add(&mean_sq(&p3_g))
        .unwrap()
        .add(&mean_sq(&p4_g))
        .unwrap()
        .add(&mean_sq(&p5_g))
        .unwrap()
        .add(&mean_sq(&gs_g))
        .unwrap();
    let g_gpu = loss_g.backward().unwrap();
    for ((nc, pc), (_, pg)) in cpu_bb.named_parameters().into_iter().zip(gpu_bb.named_parameters()) {
        let dc = f32s(g_cpu.get(&pc).unwrap_or_else(|| panic!("cpu grad missing for {nc}")));
        let dg = f32_host(g_gpu.get(&pg).unwrap_or_else(|| panic!("gpu grad missing for {nc}")));
        let d = max_abs_diff(&dc, &dg);
        assert!(d < 2e-3, "GPU F32 grad diff for `{nc}`: {d}");
    }

    // 2. Full FoloV2Model (`folo2-n + vit_t`) GPU F32, GPU F16 AMP, and fused F16 ForwardPlans replay.
    let cfg = vit_cfg("n", 4, "vit_t").with_iou_head(true);
    let m_cpu = v2_model(cfg.clone(), Some(511));
    let mut m_gpu = v2_model(cfg, Some(511));
    m_gpu.to_device(dev).unwrap();
    m_cpu.eval();
    m_gpu.eval();
    let x_det_c = Tensor::rand_uniform([1, 3, 64, 96], 0.0, 1.0, &mut rng);
    let x_det_g = x_det_c.to_device(dev).unwrap();
    let out_c = {
        let _g = no_grad();
        m_cpu.forward(&x_det_c).unwrap()
    };
    let out_g = {
        let _g = no_grad();
        m_gpu.forward(&x_det_g).unwrap()
    };
    assert!(max_abs_diff(&f32s(&out_c.box_raw), &f32_host(&out_g.box_raw)) < 2e-3);
    assert!(max_abs_diff(&f32s(&out_c.cls_raw), &f32_host(&out_g.cls_raw)) < 2e-3);

    if ctx.caps().shader_f16 {
        // AMP training step forward + backward with GradScaler.
        m_gpu.train();
        let scaler = GradScaler::new();
        let out_amp = folo_core::with_autocast(true, || m_gpu.forward(&x_det_g)).unwrap();
        let loss_amp = mean_sq_f32(&out_amp.box_raw)
            .add(&mean_sq_f32(&out_amp.cls_raw))
            .unwrap()
            .mul_scalar(scaler.scale() as f32)
            .unwrap();
        let g_amp = loss_amp.backward().unwrap();
        for (name, p) in m_gpu.backbone.named_parameters() {
            let g = g_amp.get(&p).unwrap_or_else(|| panic!("AMP grad missing for `{name}`"));
            let vals = f32_host(g);
            assert!(vals.iter().all(|v| v.is_finite()), "AMP non-finite grad for `{name}`");
        }

        // Fused F16 inference + ForwardPlans bit-exact replay:
        // exercises both rectangular (`64×96`, `gh != gw != base`) and square non-base (`64×64`, `gh == gw != base`)
        // on both `vit_t` and `dinov2_s_reg4` (with 4 register tokens).
        let check_f16_plans = |m_ref: &FoloV2Model, shapes: &[(usize, usize)], tag: &str| {
            let mut m_f16 = m_ref.fused_eval_clone().unwrap();
            m_f16.to_dtype(DType::F16).unwrap();
            m_f16.to_device(dev).unwrap();
            m_f16.set_forward_plans(true);
            let _g = no_grad();
            for &(h, w) in shapes {
                let x_c = Tensor::rand_uniform(
                    [1, 3, h, w],
                    0.0,
                    1.0,
                    &mut CoreRng::seed(600 + h as u64 + w as u64),
                );
                let ref_out = m_ref.forward(&x_c).unwrap();
                let x_f16 = x_c.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
                let replays_before = m_f16.plan_replays();
                let r0 = m_f16.forward(&x_f16).unwrap();
                let r1 = m_f16.forward(&x_f16).unwrap();
                let r2 = m_f16.forward(&x_f16).unwrap();
                assert!(
                    m_f16.plan_replays() > replays_before,
                    "{tag} {h}x{w} ForwardPlans refused: {:?}",
                    m_f16.plan_refusal()
                );
                assert_eq!(
                    r1.box_raw.to_cpu_storage().unwrap().as_bytes(),
                    r2.box_raw.to_cpu_storage().unwrap().as_bytes(),
                    "{tag} {h}x{w} f16 plan box"
                );
                assert_eq!(
                    r1.cls_raw.to_cpu_storage().unwrap().as_bytes(),
                    r2.cls_raw.to_cpu_storage().unwrap().as_bytes(),
                    "{tag} {h}x{w} f16 plan cls"
                );
                assert!(
                    max_abs_diff(&f32s(&ref_out.box_raw), &f32_host(&r0.box_raw)) < 5e-2,
                    "{tag} {h}x{w} f16 vs cpu box diff"
                );
            }
        };
        check_f16_plans(&m_cpu, &[(64, 96), (64, 64)], "vit_t");

        let m_reg_cpu = v2_model(vit_cfg("n", 4, "dinov2_s_reg4"), Some(523));
        m_reg_cpu.eval();
        check_f16_plans(&m_reg_cpu, &[(64, 64), (64, 96)], "dinov2_s_reg4");
    }
}

#[test]
fn fdr_edge_sample_composes_with_vit_backbone_and_sparse_refine() {
    let dir = TestDir::new("v2-edge-vit-sparse");
    let cfg = vit_cfg("n", 2, "vit_t")
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true)
        .with_sparse_refine_k(16)
        .with_sparse_refine_layers(1);
    let mc = cfg.to_model_config().unwrap();
    assert_eq!(FoloV2Config::from_model_config(&mc).unwrap(), cfg);

    let mut tc = TrainConfig::for_arch("folo2-n");
    tc.v2_iou_head = Some(true);
    tc.v2_fdr_loops = Some(1);
    tc.v2_fdr_cls_ctx = Some(true);
    tc.v2_fdr_edge_sample = Some(true);
    tc.v2_vit_backbone = Some("vit_t".into());
    tc.v2_sparse_refine_k = Some(16);
    tc.v2_sparse_refine_layers = Some(1);
    tc.validate().unwrap();

    let mut m = v2_model(cfg.clone(), Some(611));
    activate_mhc_fdr(&m, &mut CoreRng::seed(612), 1.2, 0.12);
    let req =
        AutoBatchRequest::from_train_config(&tc, 2, 16, None, None, None).unwrap().with_model_config(mc);
    assert_eq!(estimate_training_footprint(&req).unwrap().model_params, m.num_parameters());

    let x = rand_img_tensor(1, 64, 64, 613);
    m.train();
    let out = m.forward(&x).unwrap();
    let grads = mean_sq(&out.box_raw)
        .add(&mean_sq(&out.cls_raw))
        .unwrap()
        .add(&mean_sq(out.iou_raw.as_ref().unwrap()))
        .unwrap()
        .backward()
        .unwrap();
    for name in [
        "head.fdr.edge_in.weight",
        "head.fdr.edge_proj.weight",
        "head.sparse.delta_box.weight",
        "backbone.block0.qkv.weight",
    ] {
        let p = m.named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
        let gv = f32s(grads.get(&p).unwrap());
        assert!(gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-7), "grad on {name}");
    }

    m.eval();
    assert!(
        !m.candidates_first_applies(folo_core::Device::Cpu, &NmsConfig::default()),
        "sparse_refine_k > 0 disables lazy candidate-first"
    );
    let unfused = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };
    let path = dir.path().join("vit_sparse_edge.folo");
    m.save(&path).unwrap();
    let (rt, rep) =
        FoloV2Model::from_file(&ModelFile::open(&path).unwrap(), folo_nn::io::Purpose::Training).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty() && rt.config() == &cfg);

    m.fuse().unwrap();
    let fused = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };
    assert_rel_close(&f32s(&unfused.box_raw), &f32s(&fused.box_raw), 1e-4, "vit+sparse+edge fuse box");
    assert_rel_close(&f32s(&unfused.cls_raw), &f32s(&fused.cls_raw), 1e-4, "vit+sparse+edge fuse cls");
}
