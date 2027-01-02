//! Integration tests for flagship ViT backbones (`dinov2_b`, `dinov2_b_reg4`, `dinov2_l_reg4`):
//! specs, exact parameter counts, footprint/auto-batch growth, and 24-block parity.

use folo_nn::io::{FileKind, LoadOptions, Metadata, ModelFile, Purpose, save_weights};
use folo_nn::optim::StandardGroups;
use folo_test_support::TestDir;
use folo_vision::TrainConfig;
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::v2::{ScalingV2, VitBackboneSpec, VitStaBackbone};
use folo_vision::train::{AutoBatchRequest, auto_batch_plan, estimate_training_footprint};

use crate::*;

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
