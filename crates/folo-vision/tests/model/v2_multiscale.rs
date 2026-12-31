//! Integration tests for the opt-in multi-scale features of FOLO v2: the ConvNeXt backbone (`convnext_backbone`) and
//! the refined ViT detail stream (`sta_rich`):
//! - config round-trips and validation, golden parameter names, `auto_batch` parameter accounting and optimizer groups,
//! - `fuse()` parity, `.folo` round-trips, strict inference loads and `--weights` transfers,
//! - a 1-step trainer run with a resumable checkpoint, and CPU / GPU parity (F32, AMP, fused F16 plans).

use folo_api::RunStatus;
use folo_nn::io::{FloatDType, ModelFile, safetensors};
use folo_nn::optim::StandardGroups;
use folo_nn::{GradScaler, init};
use folo_test_support::TestDir;
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::{ConvNeXtBackbone, ConvNeXtSpec, V2Backbone, VitBackboneSpec, VitStaBackbone};
use folo_vision::train::{AutoBatchRequest, estimate_training_footprint};
use folo_vision::{Detector, TrainConfig, TrainOptions, Trainer};

use crate::*;

fn convnext_cfg(scale: &str, nc: usize, name: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_convnext_backbone(Some(name.into()))
}

fn rich_cfg(scale: &str, nc: usize, vit: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_vit_backbone(Some(vit.into())).with_sta_rich(true)
}

/// Move every zero or near-zero LayerScale of the new modules, so that a test sees what they compute.
fn activate(m: &dyn Module, seed: u64) {
    let mut rng = CoreRng::seed(seed);
    for (name, p) in m.named_parameters() {
        if name.ends_with(".gamma") && p.dims().len() == 1 {
            init::copy_(&p, &Tensor::rand_uniform(p.shape().clone(), 0.2, 0.6, &mut rng)).unwrap();
        }
    }
}

#[test]
fn configs_round_trip_omit_defaults_and_fail_closed() {
    let base = v2_cfg("l", 80);
    for json in [
        serde_json::to_string(&base).unwrap(),
        serde_json::to_string(&base.to_model_config().unwrap()).unwrap(),
        serde_json::to_string(&TrainConfig::for_arch("folo2-l")).unwrap(),
    ] {
        assert!(!json.contains("convnext") && !json.contains("sta_rich"), "{json}");
    }
    for cfg in [convnext_cfg("s", 4, "convnext_t"), rich_cfg("l", 4, "dinov2_s_reg4")] {
        assert_eq!(FoloV2Config::from_model_config(&cfg.to_model_config().unwrap()).unwrap(), cfg);
    }
    for bad in [
        convnext_cfg("l", 80, "convnext_l"),
        convnext_cfg("l", 80, "convnext_s").with_spec(2),
        convnext_cfg("l", 80, "convnext_s").with_aifi_layers(1),
        convnext_cfg("l", 80, "convnext_s").with_vit_backbone(Some("vit_t".into())),
        base.with_sta_rich(true),
        convnext_cfg("l", 80, "convnext_s").with_sta_rich(true),
    ] {
        assert!(bad.validate().is_err(), "expected a validation error for {bad:?}");
    }
}

#[test]
fn parameters_match_the_golden_names_and_the_auto_batch_footprint() {
    for cfg in [
        convnext_cfg("s", 80, "convnext_t"),
        convnext_cfg("l", 80, "convnext_s"),
        rich_cfg("l", 80, "dinov2_s_reg4"),
        rich_cfg("s", 80, "vit_t"),
    ] {
        let mut tc = TrainConfig::for_arch(format!("folo2-{}", cfg.scale));
        tc.v2_convnext_backbone = cfg.convnext_backbone.clone();
        tc.v2_vit_backbone = cfg.vit_backbone.clone();
        tc.v2_sta_rich = cfg.sta_rich.then_some(true);
        tc.validate().unwrap();
        let tag = format!("folo2-{} {:?} {:?}", cfg.scale, cfg.convnext_backbone, cfg.vit_backbone);
        let m = v2_model(cfg, Some(3));
        let req = AutoBatchRequest::from_train_config(&tc, 80, 1000, None, None, None).unwrap();
        let on = AutoBatchRequest::from_train_config(
            &TrainConfig { grad_checkpoint: true, ..tc },
            80,
            1000,
            None,
            None,
            None,
        )
        .unwrap();
        let (off, on) =
            (estimate_training_footprint(&req).unwrap(), estimate_training_footprint(&on).unwrap());
        assert_eq!((off.model_params, on.model_params), (m.num_parameters(), m.num_parameters()), "{tag}");
        assert!(on.per_sample_bytes < off.per_sample_bytes, "{tag}: checkpointing must save memory");

        // Every scale and norm tensor is free of weight decay.
        let groups = StandardGroups::from_module(&m);
        let bn: Vec<&str> = groups.bn.iter().map(|(n, _)| n.as_str()).collect();
        for (name, p) in m.named_parameters() {
            if name.ends_with(".gamma") && p.dims().len() == 1 || name.ends_with("norm.weight") {
                assert!(bn.contains(&name.as_str()), "{tag}: `{name}` has weight decay");
            }
        }

        if m.config().convnext_backbone.as_deref() == Some("convnext_t") {
            let got: String = m
                .named_tensors()
                .iter()
                .filter(|t| t.name.starts_with("backbone."))
                .map(|t| format!("{} {:?}\n", t.name, t.tensor.dims()))
                .collect();
            let path =
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/convnext_t-names.txt");
            if std::env::var_os("FOLO_BLESS").is_some() {
                std::fs::write(&path, &got).unwrap();
            }
            assert!(got == std::fs::read_to_string(&path).expect("golden").replace("\r\n", "\n"));
        }
    }
}

#[test]
fn fuse_file_round_trips_and_strict_loads_agree() {
    let dir = TestDir::new("multiscale-io");
    for (tag, cfg) in [("cnx", convnext_cfg("n", 3, "convnext_t")), ("rich", rich_cfg("n", 3, "vit_t"))] {
        let cfg = cfg.with_head(HeadMode::O2o).with_iou_head(true);
        check_strict_inference_load(cfg.to_model_config().unwrap());

        let m = v2_model(cfg.clone(), Some(31));
        randomize_bn_params(&m, 32, (0.8, 1.2), (-0.1, 0.1));
        activate(&m, 33);
        m.eval();
        let x = rand_img_tensor(1, 32, 64, 34);
        let want = run_v2_both_heads(&m, &x);
        let path = dir.path().join(format!("{tag}.folo"));
        m.save(&path).unwrap();
        let reopened = FoloV2Model::open(&path).unwrap();
        assert_eq!(reopened.config(), &cfg);
        assert_v2_heads_close(&want, &run_v2_both_heads(&reopened, &x), 1e-6, tag);

        let mut fused = m.fused_eval_clone().unwrap();
        let fused_out = run_v2_both_heads(&fused, &x);
        assert_v2_heads_close(&want, &fused_out, 1e-4, &format!("{tag} fuse"));
        let path = dir.path().join(format!("{tag}-fused.folo"));
        fused.export(&path, FloatDType::F32).unwrap();
        let reopened = FoloV2Model::open(&path).unwrap();
        assert!(reopened.is_fused());
        assert_v2_heads_close(&fused_out, &run_v2_both_heads(&reopened, &x), 1e-6, &format!("{tag} fused"));
        assert!(fused.set_int8(None).is_ok());
    }
}

#[test]
fn pretrained_and_plain_weights_transfer_by_name() {
    let dir = TestDir::new("multiscale-transfer");
    // The tensors that `scripts/convert_backbone.py` writes: the whole network except the laterals.
    let src = v2_model(convnext_cfg("s", 80, "convnext_t"), Some(41));
    let pretrained: Vec<(String, Tensor)> = src
        .state()
        .into_iter()
        .filter(|(n, _)| n.starts_with("backbone.") && !n.starts_with("backbone.cnx_p"))
        .collect();
    assert_eq!(pretrained.len(), 180);
    let path = dir.path().join("convnext_t.folo");
    safetensors::write_file(&path, Some(&src.metadata().unwrap().to_map()), &pretrained).unwrap();
    let dst = v2_model(convnext_cfg("n", 5, "convnext_t"), Some(42));
    let lateral = f32s(&dst.backbone.as_convnext().unwrap().laterals[0].conv.weight);
    let report = dst.transfer_from(&ModelFile::open(&path).unwrap()).unwrap();
    assert_eq!((report.loaded.len(), report.skipped.len()), (180, 0));
    let bb = |m: &FoloV2Model| f32s(&m.backbone.as_convnext().unwrap().stages[2].items()[8].pwconv2.weight);
    assert_eq!(bb(&dst), bb(&src));
    assert_eq!(f32s(&dst.backbone.as_convnext().unwrap().laterals[0].conv.weight), lateral);

    // Rich-STA keeps the seeded base weights and starts as an identity, also on transferred plain weights.
    let plain_cfg = v2_cfg("n", 4).with_vit_backbone(Some("vit_t".into()));
    let plain = v2_model(plain_cfg, Some(43));
    let rich = v2_model(rich_cfg("n", 4, "vit_t"), Some(43));
    let rich_state: std::collections::HashMap<_, _> = rich.state().into_iter().collect();
    for (name, t) in plain.state() {
        assert_bits_eq(&rich_state[&name], &t, &name);
    }
    assert!(rich_state.keys().any(|n| n.starts_with("backbone.sta_rich.")));
    let path = dir.path().join("plain.folo");
    plain.save(&path).unwrap();
    let moved = v2_model(rich_cfg("n", 4, "vit_t"), Some(44));
    assert!(moved.transfer_from(&ModelFile::open(&path).unwrap()).unwrap().skipped.is_empty());
    let x = rand_img_tensor(1, 32, 64, 45);
    let _g = no_grad();
    let run = |m: &FoloV2Model| {
        m.eval();
        m.forward(&x).unwrap()
    };
    let want = run(&plain);
    for (what, m) in [("seeded", &rich), ("transferred", &moved)] {
        let got = run(m);
        assert_bits_eq(&got.box_raw, &want.box_raw, &format!("{what} Rich-STA box"));
        assert_bits_eq(&got.cls_raw, &want.cls_raw, &format!("{what} Rich-STA class"));
    }
}

#[test]
fn trainer_runs_checkpoints_and_inherits_the_backbone() {
    let ds = shapes_cfg(2, 1, 64, 12, &["circle", "square"]);
    for (tag, cfg) in [
        ("cnx", TrainConfig { v2_convnext_backbone: Some("convnext_t".into()), ..tiny_v2(1, 2) }),
        (
            "rich",
            TrainConfig { v2_vit_backbone: Some("vit_t".into()), v2_sta_rich: Some(true), ..tiny_v2(1, 2) },
        ),
    ] {
        let run = TestDir::new(&format!("multiscale-train-{tag}"));
        let cfg =
            TrainConfig { backbone_lr_scale: 0.1, backbone_layer_decay: 0.8, grad_checkpoint: true, ..cfg };
        let mut trainer = Trainer::new(cfg, synth_train_data(&ds), train_opts(Some(&run)).0).unwrap();
        assert_eq!(trainer.run().unwrap().status, RunStatus::Completed);
        let last = run.path().join("weights/last.folo");
        let want = FoloV2Model::open(&last).unwrap().config().clone();
        assert_eq!((want.convnext_backbone.is_some(), want.sta_rich), (tag == "cnx", tag == "rich"));

        // `--weights` without a backbone flag keeps the backbone of the file.
        let opts = TrainOptions { weights: Some(last), ..Default::default() };
        let inherited = Trainer::new(tiny_v2(1, 2), synth_train_data(&ds), opts).unwrap();
        let Detector::V2(m) = inherited.detector() else { panic!("expected V2") };
        assert_eq!(
            (&m.config().convnext_backbone, &m.config().vit_backbone, m.config().sta_rich),
            (&want.convnext_backbone, &want.vit_backbone, want.sta_rich)
        );
    }
}

fn pyramid(bb: &V2Backbone, x: &Tensor) -> [Tensor; 5] {
    let (p2, p3, p4, p5, gs) = match bb {
        V2Backbone::ConvNeXt(b) => b.forward_pyramid(x),
        V2Backbone::Vit(b) => b.forward_pyramid(x),
        V2Backbone::Cnn(_) => unreachable!("only the new backbones"),
    }
    .unwrap();
    [p2, p3, p4, p5, gs]
}

fn pyramid_loss(out: &[Tensor; 5]) -> Tensor {
    out[1..].iter().fold(mean_sq_f32(&out[0]), |sum, t| sum.add(&mean_sq_f32(t)).unwrap())
}

/// A small ConvNeXt or Rich-STA backbone with active LayerScales.
fn small_backbone(convnext: bool, seed: u64) -> V2Backbone {
    const OUT: [usize; 4] = [16, 32, 32, 32];
    let mut rng = CoreRng::seed(seed);
    let init = &mut Init::new(&mut rng);
    let bb = if convnext {
        let spec = ConvNeXtSpec { name: "custom", dims: [8, 16, 16, 32], depths: [1, 1, 2, 1] };
        V2Backbone::ConvNeXt(Box::new(ConvNeXtBackbone::new(spec, 3, OUT, init).unwrap()))
    } else {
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
        V2Backbone::Vit(Box::new(VitStaBackbone::new(spec, 3, OUT, init).unwrap().with_rich_sta(init)))
    };
    activate(&bb, seed + 1);
    bb
}

#[test]
fn cpu_and_gpu_agree_in_f32_amp_and_fused_f16_plans() {
    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else {
        eprintln!("skipping multi-scale backbone GPU parity (no hardware GPU)");
        return;
    };
    for convnext in [true, false] {
        let tag = if convnext { "convnext" } else { "rich" };
        let (cpu, mut gpu) = (small_backbone(convnext, 71), small_backbone(convnext, 71));
        gpu.to_device(dev).unwrap();
        let x = rand_img_tensor(2, 64, 96, 72);
        let xg = x.to_device(dev).unwrap();
        let (a, b) = (pyramid(&cpu, &x), pyramid(&gpu, &xg));
        for (k, (a, b)) in a.iter().zip(&b).enumerate() {
            let d = max_abs_diff(&f32s(a), &f32_host(b));
            assert!(d < 1e-3, "{tag} F32 output {k}: {d}");
        }
        let want = pyramid_loss(&a).backward().unwrap();
        let params: Vec<_> = cpu.named_parameters().into_iter().zip(gpu.named_parameters()).collect();
        let compare = |loss: Tensor, scale: f32, tol: f32, what: &str| {
            let got = loss.mul_scalar(scale).unwrap().backward().unwrap();
            for ((name, pc), (_, pg)) in &params {
                let g = f32_host(got.get(pg).unwrap_or_else(|| panic!("{tag} {what}: no gradient `{name}`")));
                let g: Vec<f32> = g.iter().map(|v| v / scale).collect();
                let w = f32s(want.get(pc).unwrap());
                let size = w.iter().fold(1.0f32, |m, v| m.max(v.abs()));
                let d = max_abs_diff(&w, &g);
                assert!(d < tol * size, "{tag} {what} gradient `{name}`: {d} (scale {size})");
            }
        };
        compare(pyramid_loss(&b), 1.0, 2e-3, "F32");
        if !ctx.caps().shader_f16 {
            continue;
        }
        let scale = GradScaler::new().scale() as f32;
        for ckpt in [false, true] {
            gpu.set_grad_checkpoint(ckpt);
            let out = folo_core::with_autocast(true, || pyramid(&gpu, &xg));
            compare(pyramid_loss(&out), scale, 5e-2, &format!("AMP ckpt={ckpt}"));
        }

        let name = if convnext { "convnext_t" } else { "vit_t" };
        let cfg = if convnext { convnext_cfg("n", 4, name) } else { rich_cfg("n", 4, name) };
        let m = v2_model(cfg, Some(73));
        activate(&m, 74);
        m.eval();
        let mut half = m.fused_eval_clone().unwrap();
        half.to_dtype(DType::F16).unwrap();
        half.to_device(dev).unwrap();
        half.set_forward_plans(true);
        let _g = no_grad();
        for (h, w) in [(64, 96), (64, 64)] {
            let x = rand_img_tensor(1, h, w, 75);
            let want = m.forward(&x).unwrap();
            let xg = x.to_device(dev).unwrap().to_dtype(DType::F16).unwrap();
            let before = half.plan_replays();
            let runs: Vec<_> = (0..3).map(|_| half.forward(&xg).unwrap()).collect();
            assert!(half.plan_replays() > before, "{tag} {h}x{w}: {:?}", half.plan_refusal());
            for r in &runs {
                let d = max_abs_diff(&f32s(&want.box_raw), &f32_host(&r.box_raw));
                assert!(d < 5e-2, "{tag} {h}x{w}: F16 plan differs from the CPU by {d}");
                assert_eq!(f32_host(&r.cls_raw), f32_host(&runs[0].cls_raw), "{tag} {h}x{w}: replay");
            }
        }
    }
}
