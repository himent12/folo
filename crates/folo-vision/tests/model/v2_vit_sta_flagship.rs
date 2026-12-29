//! Fast (<1s) integration tests for flagship Apache-2.0 ViT backbones (`dinov2_b`, `dinov2_b_reg4`,
//! `dinov2_l_reg4`) without allocating 96M–319M parameter tensors in CPU RAM during default `cargo test`:
//! - `VitBackboneSpec` invariants (`dim=768/1024`, `depth=12/24`, `heads=12/16`, `global_layers`,
//!   `tap_layers`, `sta_channels=[64, 128, 256]`) and `FoloV2Config` / `ModelConfig` / `TrainConfig` round-trips,
//! - Exact closed-form `VitStaBackbone` parameter-count formula verified both against real compact
//!   12-block & 24-block `VitStaBackbone` instances and against `auto_batch` `model_params` +
//!   `grad_checkpoint` VRAM reduction & 24 GiB `auto_batch_plan` for `dinov2_b` / `dinov2_b_reg4` /
//!   `dinov2_l_reg4`,
//! - `StandardGroups` exclusion across all 24 blocks (`block0..block23` `ls1`/`ls2`/`norm*`, `pos_embed`,
//!   `register_tokens`),
//! - Compact 24-block `VitStaBackbone` (`global_layers=[5, 11, 17, 23]`, `tap_layers=[11, 17, 23]`,
//!   `num_register_tokens=4`) rectangular/square forward shapes, `.folo` safetensors round-trip,
//!   `fuse_()` parity, and full CPU `grad_checkpoint` forward + all-parameter + input gradient parity.

use folo_nn::io::{FileKind, LoadOptions, Metadata, ModelFile, Purpose, save_weights};
use folo_nn::optim::StandardGroups;
use folo_test_support::TestDir;
use folo_vision::TrainConfig;
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::v2::{ScalingV2, VitBackboneSpec, VitStaBackbone};
use folo_vision::train::{AutoBatchRequest, auto_batch_plan, estimate_training_footprint};

use crate::*;

fn vit_cfg(scale: &str, nc: usize, vit: &str) -> FoloV2Config {
    v2_cfg(scale, nc).with_vit_backbone(Some(vit.into()))
}

fn cba_params(cin: usize, cout: usize, k: usize, groups: usize) -> usize {
    cout * (cin / groups) * k * k + 2 * cout
}

/// Exact unfused parameter count of [`VitStaBackbone`] for `spec`, input channels `in_ch`, and
/// pyramid output channels `[c_p2, c_p3, c_p4, c_p5]`.
fn expected_vit_sta_params(
    spec: VitBackboneSpec,
    in_ch: usize,
    [c_p2, c_p3, c_p4, c_p5]: [usize; 4],
) -> usize {
    let dim = spec.dim;
    let hidden = dim * spec.mlp_ratio;
    let patch_embed = dim * in_ch * spec.patch_size * spec.patch_size + dim;
    let pos_embed = spec.base_grid * spec.base_grid * dim;
    let registers = spec.num_register_tokens * dim;
    let final_norm = 2 * dim;
    let per_block = 6 * dim
        + (3 * dim * dim + 3 * dim)
        + (dim * dim + dim)
        + (hidden * dim + hidden)
        + (dim * hidden + dim);
    let [cs4, cs8, cs16] = spec.sta_channels;
    let sta = cba_params(in_ch, cs4, 3, 1)
        + cba_params(cs4, cs4, 3, 1)
        + cba_params(cs4, cs8, 3, 1)
        + cba_params(cs8, cs16, 3, 1)
        + cba_params(cs4, c_p2, 1, 1)
        + cba_params(dim + cs8, c_p3, 1, 1)
        + cba_params(dim + cs16, c_p4, 1, 1)
        + cba_params(dim, dim, 3, dim)
        + cba_params(dim, c_p5, 1, 1);
    patch_embed + pos_embed + registers + final_norm + spec.depth * per_block + sta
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
fn dinov2_base_and_large_specs_params_groups_and_footprint() {
    // 1. Built-in VitBackboneSpec invariants for dinov2_b, dinov2_b_reg4, and dinov2_l_reg4.
    let spec_s = VitBackboneSpec::from_name("dinov2_s").expect("dinov2_s");
    let spec_b = VitBackboneSpec::from_name("dinov2_b").expect("dinov2_b");
    let spec_b4 = VitBackboneSpec::from_name("dinov2_b_reg4").expect("dinov2_b_reg4");
    let spec_l4 = VitBackboneSpec::from_name("dinov2_l_reg4").expect("dinov2_l_reg4");
    for s in [spec_b, spec_b4, spec_l4] {
        s.validate().unwrap();
        assert_eq!((s.patch_size, s.window_size, s.base_grid, s.mlp_ratio), (16, 10, 40, 4));
        assert_eq!(s.sta_channels, [64, 128, 256]);
        assert_eq!(s.num_global_layers, 4);
    }
    assert_eq!(
        (
            spec_b.dim,
            spec_b.depth,
            spec_b.heads,
            spec_b.num_register_tokens,
            spec_b.global_layers,
            spec_b.tap_layers
        ),
        (768, 12, 12, 0, [2, 5, 8, 11], [5, 8, 11])
    );
    assert_eq!(
        (
            spec_b4.dim,
            spec_b4.depth,
            spec_b4.heads,
            spec_b4.num_register_tokens,
            spec_b4.global_layers,
            spec_b4.tap_layers
        ),
        (768, 12, 12, 4, [2, 5, 8, 11], [5, 8, 11])
    );
    assert_eq!(
        (
            spec_l4.dim,
            spec_l4.depth,
            spec_l4.heads,
            spec_l4.num_register_tokens,
            spec_l4.global_layers,
            spec_l4.tap_layers
        ),
        (1024, 24, 16, 4, [5, 11, 17, 23], [11, 17, 23])
    );
    for i in 0..24 {
        assert_eq!(spec_l4.is_global_layer(i), matches!(i, 5 | 11 | 17 | 23));
    }

    // 2. Verify closed-form expected_vit_sta_params against real compact 12-block & 24-block backbones
    //    and check StandardGroups exclusion on embeddings, registers, LayerNorms, and every block's ls1/ls2.
    let out_ch = [8, 16, 16, 16];
    for (depth, regs) in [(12usize, 0usize), (12, 4), (24, 4)] {
        let spec = compact_spec(depth, regs);
        spec.validate().unwrap();
        let bb = VitStaBackbone::new(spec, 3, out_ch, &mut Init::new(&mut CoreRng::seed(11))).unwrap();
        assert_eq!(
            bb.num_parameters(),
            expected_vit_sta_params(spec, 3, out_ch),
            "compact depth={depth} regs={regs} exact param formula mismatch"
        );
        let sg = StandardGroups::from_module(&bb);
        let in_bn = |want: &str| {
            sg.bn.iter().any(|(n, _)| n == want)
                && sg.decay.iter().all(|(n, _)| n != want)
                && sg.bias.iter().all(|(n, _)| n != want)
        };
        assert!(in_bn("pos_embed"));
        assert!(in_bn("norm.weight"));
        if regs > 0 {
            assert!(in_bn("register_tokens"));
        }
        for bi in 0..depth {
            assert!(in_bn(&format!("block{bi}.ls1")), "depth={depth} block{bi}.ls1");
            assert!(in_bn(&format!("block{bi}.ls2")), "depth={depth} block{bi}.ls2");
            assert!(in_bn(&format!("block{bi}.norm1.weight")), "depth={depth} block{bi}.norm1.weight");
            assert!(in_bn(&format!("block{bi}.norm2.weight")), "depth={depth} block{bi}.norm2.weight");
        }
    }

    // 3. Flagship FoloV2Config / ModelConfig / TrainConfig validation & serde round-trips, exact
    //    analytic backbone + auto_batch model_params accounting, grad_checkpoint VRAM reductions,
    //    and 24 GiB GPU auto_batch_plan checks (all O(1) analytic — zero 300M-param CPU allocs!).
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let out_ch_of = |scale: &str, vit: &str| {
        let s = ScalingV2::of(&vit_cfg(scale, 80, vit));
        [s.ch(128), s.ch(512), s.ch(512), s.ch(1024)]
    };
    let l_out_ch = out_ch_of("l", "dinov2_b");
    let x_out_ch = out_ch_of("x", "dinov2_l_reg4");

    // Anchor neck+head param count on folo2-l using dinov2_s so any drift in flagship backbone math fails.
    let req_ls = AutoBatchRequest::from_train_config(
        &TrainConfig {
            imgsz: 640,
            v2_vit_backbone: Some("dinov2_s".into()),
            ..TrainConfig::for_arch("folo2-l")
        },
        80,
        1000,
        None,
        None,
        None,
    )
    .unwrap();
    let l_neck_head_params = estimate_training_footprint(&req_ls).unwrap().model_params
        - expected_vit_sta_params(spec_s, 3, l_out_ch);

    for (scale, vit, spec, out_ch, exact_total, min_ckpt_ratio) in [
        ("l", "dinov2_b", spec_b, l_out_ch, 96_536_176usize, 2.5f64),
        ("l", "dinov2_b_reg4", spec_b4, l_out_ch, 96_539_248usize, 2.5f64),
        ("x", "dinov2_l_reg4", spec_l4, x_out_ch, 319_208_576usize, 4.5f64),
    ] {
        let cfg = vit_cfg(scale, 80, vit);
        cfg.validate().unwrap();
        let json = serde_json::to_string(&cfg).unwrap();
        assert_eq!(serde_json::from_str::<FoloV2Config>(&json).unwrap(), cfg);
        let mc = cfg.to_model_config().unwrap();
        assert_eq!(mc.vit_backbone.as_deref(), Some(vit));
        assert_eq!(FoloV2Config::from_model_config(&mc).unwrap(), cfg);

        let mut bad_v1 = TrainConfig::for_arch("folo-l");
        bad_v1.v2_vit_backbone = Some(vit.into());
        assert!(bad_v1.validate().is_err(), "v1 arch must reject v2_vit_backbone={vit}");

        let bb_params = expected_vit_sta_params(spec, 3, out_ch);
        if scale == "l" {
            assert_eq!(
                bb_params + l_neck_head_params,
                exact_total,
                "folo2-{scale} + {vit}: closed-form backbone + neck/head mismatch"
            );
        }

        for amp in [false, true] {
            let tcfg_off = TrainConfig {
                imgsz: 640,
                amp,
                v2_vit_backbone: Some(vit.into()),
                ..TrainConfig::for_arch(format!("folo2-{scale}"))
            };
            tcfg_off.validate().unwrap();
            let tcfg_on = TrainConfig { grad_checkpoint: true, ..tcfg_off.clone() };
            let req_off = AutoBatchRequest::from_train_config(&tcfg_off, 80, 1000, None, None, None).unwrap();
            let req_on = AutoBatchRequest::from_train_config(&tcfg_on, 80, 1000, None, None, None).unwrap();
            let fp_off = estimate_training_footprint(&req_off).unwrap();
            let fp_on = estimate_training_footprint(&req_on).unwrap();
            assert_eq!(fp_off.model_params, exact_total, "folo2-{scale} + {vit} amp={amp}");
            assert_eq!(fp_on.model_params, exact_total);
            assert!(fp_off.model_params > bb_params);
            assert_eq!(fp_off.fixed_bytes, fp_on.fixed_bytes);
            let ratio = fp_off.per_sample_bytes as f64 / fp_on.per_sample_bytes as f64;
            assert!(
                ratio >= min_ckpt_ratio,
                "folo2-{scale} + {vit} amp={amp}: expected >={min_ckpt_ratio}x grad_checkpoint reduction, got {ratio:.2}x (off={} MiB, on={} MiB)",
                fp_off.per_sample_bytes / MIB,
                fp_on.per_sample_bytes / MIB
            );
        }

        // 24 GiB GPU auto_batch fits a larger micro-batch with grad_checkpoint enabled.
        let gpu_24g = mem_budget(Some(24 * GIB), 4 * GIB, 2 * GIB);
        let req_plan = AutoBatchRequest {
            imgsz: 640,
            amp: true,
            requested_batch: 16,
            nominal_batch: 64,
            model_config: Some(mc),
            ..base_auto_batch_req(&format!("folo2-{scale}"))
        };
        let p_off = auto_batch_plan(&req_plan, &gpu_24g).unwrap();
        let p_on = auto_batch_plan(&req_plan.with_grad_checkpoint(true), &gpu_24g).unwrap();
        assert!(
            p_on.fits && (!p_off.fits || p_on.chosen_batch > p_off.chosen_batch),
            "folo2-{scale} + {vit}: grad_checkpoint should improve 24 GiB auto_batch (off={p_off:?}, on={p_on:?})"
        );
    }

    assert_eq!(
        expected_vit_sta_params(spec_b4, 3, l_out_ch) - expected_vit_sta_params(spec_b, 3, l_out_ch),
        4 * 768,
        "dinov2_b_reg4 must add strictly 4 * 768 register-token params over dinov2_b"
    );
}

#[test]
fn compact_24_block_vit_sta_forward_fuse_roundtrip_and_grad_checkpoint_parity() {
    // Exercise dinov2_l_reg4's exact depth=24, global_layers=[5, 11, 17, 23], tap_layers=[11, 17, 23],
    // num_register_tokens=4 schedule on a compact dim=32 backbone so CPU execution stays < 0.5s.
    let dir = TestDir::new("vit-sta-24blk");
    let spec24 = compact_spec(24, 4);
    spec24.validate().unwrap();
    let out_ch = [8, 16, 16, 16];
    let mut bb = VitStaBackbone::new(spec24, 3, out_ch, &mut Init::new(&mut CoreRng::seed(29))).unwrap();
    assert_eq!(bb.blocks.len(), 24);

    // 1. Rectangular (32x64) forward shapes & finiteness + .folo safetensors round-trip + fuse_() parity.
    bb.eval();
    let x_rect = rand_img_tensor(1, 32, 64, 31);
    let unfused = {
        let _g = no_grad();
        bb.forward_pyramid(&x_rect).unwrap()
    };
    assert_eq!(unfused.0.dims(), [1, out_ch[0], 8, 16]);
    assert_eq!(unfused.1.dims(), [1, out_ch[1], 4, 8]);
    assert_eq!(unfused.2.dims(), [1, out_ch[2], 2, 4]);
    assert_eq!(unfused.3.dims(), [1, out_ch[3], 1, 2]);
    assert_eq!(unfused.4.dims(), [1, out_ch[3] / 2]);
    for t in [&unfused.0, &unfused.1, &unfused.2, &unfused.3, &unfused.4] {
        assert!(f32s(t).iter().all(|v| v.is_finite()));
    }

    let path = dir.path().join("vit24_backbone.folo");
    let mc = vit_cfg("x", 4, "dinov2_l_reg4").to_model_config().unwrap();
    let meta = Metadata::new(FileKind::Weights, mc, (0..4).map(|i| format!("c{i}")).collect(), 64).unwrap();
    save_weights(&path, &meta, &bb).unwrap();
    let mf = ModelFile::open(&path).unwrap();
    assert_eq!(mf.metadata().config.vit_backbone.as_deref(), Some("dinov2_l_reg4"));
    let loaded = VitStaBackbone::new(spec24, 3, out_ch, &mut Init::new(&mut CoreRng::seed(99))).unwrap();
    let rep = mf.load(&loaded, &LoadOptions::strict(Purpose::Training)).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty());
    loaded.eval();
    let rt = {
        let _g = no_grad();
        loaded.forward_pyramid(&x_rect).unwrap()
    };
    for (tag, a, b) in [
        ("p2", &unfused.0, &rt.0),
        ("p3", &unfused.1, &rt.1),
        ("p4", &unfused.2, &rt.2),
        ("p5", &unfused.3, &rt.3),
        ("g", &unfused.4, &rt.4),
    ] {
        assert_eq!(f32s(a), f32s(b), "24-block .folo round-trip {tag}");
    }

    let before_fuse = bb.num_parameters();
    bb.fuse_().unwrap();
    assert!(bb.num_parameters() < before_fuse, "fuse_() must fold STA Conv+BN params");
    let fused = {
        let _g = no_grad();
        bb.forward_pyramid(&x_rect).unwrap()
    };
    for (tag, a, b) in [
        ("p2", &unfused.0, &fused.0),
        ("p3", &unfused.1, &fused.1),
        ("p4", &unfused.2, &fused.2),
        ("p5", &unfused.3, &fused.3),
        ("g", &unfused.4, &fused.4),
    ] {
        assert_rel_close(&f32s(a), &f32s(b), 1e-4, &format!("24-block fuse {tag}"));
    }

    // 2. 24-block ViT grad_checkpoint CPU forward + ALL-parameter + input gradient parity.
    let spec24_ckpt = VitBackboneSpec { dim: 16, heads: 2, sta_channels: [4, 8, 8], ..spec24 };
    let bb_ref = VitStaBackbone::new(spec24_ckpt, 3, out_ch, &mut Init::new(&mut CoreRng::seed(41))).unwrap();
    let mut bb_ckpt =
        VitStaBackbone::new(spec24_ckpt, 3, out_ch, &mut Init::new(&mut CoreRng::seed(41))).unwrap();
    bb_ckpt.set_grad_checkpoint(true);

    let x_base = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut CoreRng::seed(42));
    let xr = x_base.detach().requires_grad_();
    let xc = x_base.detach().requires_grad_();
    let (p2r, p3r, p4r, p5r, gr_s) = bb_ref.forward_pyramid(&xr).unwrap();
    let (p2c, p3c, p4c, p5c, gc_s) = bb_ckpt.forward_pyramid(&xc).unwrap();
    for (tag, a, b) in
        [("p2", &p2r, &p2c), ("p3", &p3r, &p3c), ("p4", &p4r, &p4c), ("p5", &p5r, &p5c), ("g", &gr_s, &gc_s)]
    {
        assert!(max_abs_diff(&f32s(a), &f32s(b)) < 1e-5, "24-block ckpt {tag} forward mismatch");
    }
    let lr = mean_sq(&p2r)
        .add(&mean_sq(&p3r))
        .unwrap()
        .add(&mean_sq(&p4r))
        .unwrap()
        .add(&mean_sq(&p5r))
        .unwrap()
        .add(&mean_sq(&gr_s))
        .unwrap();
    let lc = mean_sq(&p2c)
        .add(&mean_sq(&p3c))
        .unwrap()
        .add(&mean_sq(&p4c))
        .unwrap()
        .add(&mean_sq(&p5c))
        .unwrap()
        .add(&mean_sq(&gc_s))
        .unwrap();
    let (grad_r, grad_c) = (lr.backward().unwrap(), lc.backward().unwrap());
    assert!(
        max_abs_diff(&f32s(grad_r.get(&xr).unwrap()), &f32s(grad_c.get(&xc).unwrap())) < 2e-4,
        "24-block ckpt input grad mismatch"
    );
    for ((name, pr), (_, pc)) in bb_ref.named_parameters().into_iter().zip(bb_ckpt.named_parameters()) {
        let dr = f32s(grad_r.get(&pr).unwrap_or_else(|| panic!("ref grad missing `{name}`")));
        let dc = f32s(grad_c.get(&pc).unwrap_or_else(|| panic!("ckpt grad missing `{name}`")));
        assert!(max_abs_diff(&dr, &dc) < 2e-4, "24-block ckpt grad mismatch `{name}`");
    }
}
