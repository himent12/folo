//! Integration tests for FOLO v2 ConvNeXt (`convnext_backbone`) and Rich-STA (`sta_rich`).

use folo_nn::io::{ModelFile, safetensors};
use folo_nn::optim::StandardGroups;
use folo_nn::{GradScaler, init};
use folo_test_support::TestDir;
use folo_vision::TrainConfig;
use folo_vision::model::blocks::Init;
use folo_vision::model::v2::{ConvNeXtBackbone, ConvNeXtSpec, V2Backbone, VitStaBackbone};
use folo_vision::train::estimate_training_footprint;

use crate::*;

fn convnext_cfg(scale: &str, nc: usize, name: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_convnext_backbone(Some(name.into()))
}

fn rich_cfg(scale: &str, nc: usize, vit: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_vit_backbone(Some(vit.into())).with_sta_rich(true)
}

fn activate(m: &dyn Module, seed: u64) {
    let mut rng = CoreRng::seed(seed);
    for (name, p) in m.named_parameters() {
        if name.ends_with(".gamma") && p.dims().len() == 1 {
            init::copy_(&p, &Tensor::rand_uniform(p.shape().clone(), 0.2, 0.6, &mut rng)).unwrap();
        }
    }
}

#[test]
fn configs_golden_names_fuse_transfer_and_trainer() {
    for bad in [
        convnext_cfg("l", 80, "convnext_l"),
        convnext_cfg("l", 80, "convnext_s").with_spec(2),
        convnext_cfg("l", 80, "convnext_s").with_aifi_layers(1),
        convnext_cfg("l", 80, "convnext_s").with_vit_backbone(Some("vit_t".into())),
        v2_cfg("l", 80).with_sta_rich(true),
        convnext_cfg("l", 80, "convnext_s").with_sta_rich(true),
    ] {
        assert!(bad.validate().is_err());
    }

    for cfg in [convnext_cfg("s", 80, "convnext_t"), rich_cfg("l", 80, "dinov2_s_reg4")] {
        let mut tc = TrainConfig::for_arch(format!("folo2-{}", cfg.scale));
        (tc.v2_convnext_backbone, tc.v2_vit_backbone, tc.v2_sta_rich) =
            (cfg.convnext_backbone.clone(), cfg.vit_backbone.clone(), cfg.sta_rich.then_some(true));
        let m = v2_model(cfg, Some(3));
        let off = estimate_training_footprint(&auto_batch_req(&tc, 80, 1000)).unwrap();
        let on = estimate_training_footprint(&auto_batch_req(
            &TrainConfig { grad_checkpoint: true, ..tc },
            80,
            1000,
        ))
        .unwrap();
        assert!(off.model_params == m.num_parameters() && on.per_sample_bytes < off.per_sample_bytes);
        let sg = StandardGroups::from_module(&m);
        let bn: Vec<&str> = sg.bn.iter().map(|(n, _)| n.as_str()).collect();
        for (name, p) in m.named_parameters() {
            if name.ends_with(".gamma") && p.dims().len() == 1 || name.ends_with("norm.weight") {
                assert!(bn.contains(&name.as_str()), "`{name}` has weight decay");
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

    // Fuse/IO/strict loads + pretrained ConvNeXt backbone transfer + Rich-STA step-0 identity + Trainer inherit
    let dir = TestDir::new("multiscale-io");
    for (tag, cfg) in [("cnx", convnext_cfg("n", 3, "convnext_t")), ("rich", rich_cfg("n", 3, "vit_t"))] {
        let cfg = cfg.with_head(HeadMode::O2o).with_iou_head(true);
        check_strict_inference_load(cfg.to_model_config().unwrap());
        let m = v2_model(cfg, Some(31));
        randomize_bn_params(&m, 32, (0.8, 1.2), (-0.1, 0.1));
        activate(&m, 33);
        m.eval();
        let (_, _, mut fused, _) = check_v2_io_and_fuse(&dir, tag, &m, &rand_img_tensor(1, 32, 64, 34));
        assert!(fused.set_int8(None).is_ok());
    }

    let src = v2_model(convnext_cfg("s", 80, "convnext_t"), Some(41));
    let pretrained: Vec<_> = src
        .state()
        .into_iter()
        .filter(|(n, _)| n.starts_with("backbone.") && !n.starts_with("backbone.cnx_p"))
        .collect();
    assert_eq!(pretrained.len(), 180);
    let path = dir.path().join("convnext_t.folo");
    safetensors::write_file(&path, Some(&src.metadata().unwrap().to_map()), &pretrained).unwrap();
    let dst = v2_model(convnext_cfg("n", 5, "convnext_t"), Some(42));
    let lateral = f32s(&dst.backbone.as_convnext().unwrap().laterals[0].conv.weight);
    let rep = dst.transfer_from(&ModelFile::open(&path).unwrap()).unwrap();
    assert_eq!(
        (
            rep.loaded.len(),
            rep.skipped.len(),
            f32s(&dst.backbone.as_convnext().unwrap().laterals[0].conv.weight)
        ),
        (180, 0, lateral)
    );

    let (plain, rich) =
        (v2_model(vit_cfg("n", 4, "vit_t"), Some(43)), v2_model(rich_cfg("n", 4, "vit_t"), Some(43)));
    let p_plain = dir.path().join("plain.folo");
    plain.save(&p_plain).unwrap();
    let moved = v2_model(rich_cfg("n", 4, "vit_t"), Some(44));
    assert!(moved.transfer_from(&ModelFile::open(&p_plain).unwrap()).unwrap().skipped.is_empty());
    {
        let (x, _g) = (rand_img_tensor(1, 32, 64, 45), no_grad());
        let run = |m: &FoloV2Model| {
            m.eval();
            m.forward(&x).unwrap()
        };
        let want = run(&plain);
        for m in [&rich, &moved] {
            let got = run(m);
            assert_bits_eq(&got.box_raw, &want.box_raw, "Rich-STA box");
            assert_bits_eq(&got.cls_raw, &want.cls_raw, "Rich-STA cls");
        }
    }

    let ds = shapes_cfg(2, 1, 64, 12, &["circle", "square"]);
    for (tag, cfg) in [
        ("cnx", TrainConfig { v2_convnext_backbone: Some("convnext_t".into()), ..tiny_v2(1, 2) }),
        (
            "rich",
            TrainConfig { v2_vit_backbone: Some("vit_t".into()), v2_sta_rich: Some(true), ..tiny_v2(1, 2) },
        ),
    ] {
        let run_d = TestDir::new(&format!("multiscale-train-{tag}"));
        let (mc, t_inh) = run_v2_train_and_inherit(
            &run_d,
            TrainConfig { backbone_lr_scale: 0.1, backbone_layer_decay: 0.8, grad_checkpoint: true, ..cfg },
            None,
            &ds,
        );
        let inh = t_inh.model_v2().unwrap().config();
        assert_eq!(
            (&inh.convnext_backbone, &inh.vit_backbone, inh.sta_rich),
            (&mc.convnext_backbone, &mc.vit_backbone, mc.sta_rich == Some(true))
        );
    }
}

fn pyramid(bb: &V2Backbone, x: &Tensor) -> [Tensor; 5] {
    let (p2, p3, p4, p5, gs) = match bb {
        V2Backbone::ConvNeXt(b) => b.forward_pyramid(x),
        V2Backbone::Vit(b) => b.forward_pyramid(x),
        V2Backbone::Cnn(_) => unreachable!(),
    }
    .unwrap();
    [p2, p3, p4, p5, gs]
}

fn small_backbone(convnext: bool, seed: u64) -> V2Backbone {
    const OUT: [usize; 4] = [16, 32, 32, 32];
    let mut rng = CoreRng::seed(seed);
    let init = &mut Init::new(&mut rng);
    let bb = if convnext {
        V2Backbone::ConvNeXt(Box::new(
            ConvNeXtBackbone::new(
                ConvNeXtSpec { name: "custom", dims: [8, 16, 16, 32], depths: [1, 1, 2, 1] },
                3,
                OUT,
                init,
            )
            .unwrap(),
        ))
    } else {
        V2Backbone::Vit(Box::new(
            VitStaBackbone::new(custom_vit_spec(32, 2, 4, 2), 3, OUT, init).unwrap().with_rich_sta(init),
        ))
    };
    activate(&bb, seed + 1);
    bb
}

#[test]
fn cpu_and_gpu_agree_in_f32_amp_and_fused_f16_plans() {
    let Some((dev, ctx, _guard)) = common::gpu::gpu_with_tc(false) else { return };
    for convnext in [true, false] {
        let tag = if convnext { "convnext" } else { "rich" };
        let (cpu, mut gpu) = (small_backbone(convnext, 71), small_backbone(convnext, 71));
        gpu.to_device(dev).unwrap();
        let x = rand_img_tensor(2, 64, 96, 72);
        let xg = x.to_device(dev).unwrap();
        let (a, b) = (pyramid(&cpu, &x), pyramid(&gpu, &xg));
        assert_pyr_close(&a.each_ref(), &b.each_ref(), 1e-3, &format!("{tag} F32"));
        let want = pyr_mean_sq(&a.each_ref(), true).backward().unwrap();
        let params: Vec<_> = cpu.named_parameters().into_iter().zip(gpu.named_parameters()).collect();
        let compare = |loss: Tensor, scale: f32, tol: f32, what: &str| {
            let got = loss.mul_scalar(scale).unwrap().backward().unwrap();
            for ((name, pc), (_, pg)) in &params {
                let g: Vec<f32> = f32_host(got.get(pg).unwrap()).into_iter().map(|v| v / scale).collect();
                let w = f32s(want.get(pc).unwrap());
                assert!(
                    max_abs_diff(&w, &g) < tol * w.iter().fold(1.0f32, |m, v| m.max(v.abs())),
                    "{tag} {what} grad `{name}`"
                );
            }
        };
        compare(pyr_mean_sq(&b.each_ref(), true), 1.0, 2e-3, "F32");
        if !ctx.caps().shader_f16 {
            continue;
        }
        let scale = GradScaler::new().scale() as f32;
        for ckpt in [false, true] {
            gpu.set_grad_checkpoint(ckpt);
            let out = folo_core::with_autocast(true, || pyramid(&gpu, &xg));
            compare(pyr_mean_sq(&out.each_ref(), true), scale, 5e-2, &format!("AMP ckpt={ckpt}"));
        }
        let m = v2_model(
            if convnext { convnext_cfg("n", 4, "convnext_t") } else { rich_cfg("n", 4, "vit_t") },
            Some(73),
        );
        activate(&m, 74);
        m.eval();
        check_f16_plans(&m, &[(64, 96), (64, 64)], dev, 75, false, tag);
    }
}
