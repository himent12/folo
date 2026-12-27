//! Integration tests for FOLO v2 frontier architecture extensions (`wide_p5`, `spatial_pe`,
//! `area_attn`, `aifi_layers`, `fdr_cls_ctx`):
//! - Exact fused parameter counts & GFLOPs@640 across `n`, `s`, `l`,
//! - `StandardGroups` exclusion of `gamma1`/`gamma2` and `auto_batch` exact param accounting,
//! - `HyperContext` `spatial_pe` spatial-sensitivity & finite-difference gradient check,
//! - `fuse()` parity (`< 1e-4`), `.folo` save/load round-trip, legacy checkpoint transfer step-0 identity,
//! - `Trainer::new` config override & transfer inheritance,
//! - CPU int8 calibration + `FakeQuant` vs `Int8Plan` parity,
//! - ONNX opset-17 export (static + `DynamicAxes::ALL`, `O2m`/`O2o`, F16, plus `onnxruntime` parity),
//! - CPU vs GPU forward/backward parity, `ForwardPlans` replay, and lazy candidate-first parity.

use std::process::Command;

use folo_api::RunStatus;
use folo_core::Device;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_nn::io::{FloatDType, ModelFile, Purpose};
use folo_nn::{Forward, init};
use folo_test_support::TestDir;
use folo_vision::export::onnx::{DynamicAxes, OnnxOptions};
use folo_vision::model::blocks::{Fuse, Init};
use folo_vision::model::quant;
use folo_vision::model::v2::{
    DEFAULT_AREA_ATTN_AREAS, DEFAULT_IOU_FUSION_ALPHA, FoloBlock, HyperContext, ScalingV2,
};
use folo_vision::train::{AutoBatchRequest, estimate_training_footprint};
use folo_vision::{Detector, TrainConfig, TrainOptions, Trainer};
use serde_json::json;

use crate::*;

const YOLO26N_FUSED_PARAMS: usize = 2_408_932;
const YOLO26S_FUSED_PARAMS: usize = 9_500_000;
const FOLO2L_FRONTIER_MAX_PARAMS: usize = 29_000_000;

fn add_conv_flops(flops: &mut f64, cin: usize, cout: usize, k: usize, g: usize, h: usize) {
    *flops += 2.0 * (cout as f64) * ((cin / g) as f64) * ((k * k) as f64) * ((h * h) as f64);
}
fn add_c2d(flops: &mut f64, c: &folo_nn::Conv2d, h: usize) {
    let cfg = c.config();
    add_conv_flops(flops, cfg.in_channels, cfg.out_channels, cfg.kernel, cfg.groups, h);
}
fn add_cba(flops: &mut f64, c: &folo_nn::ConvBnAct, h: usize) {
    add_c2d(flops, &c.conv, h);
}
fn add_rep(flops: &mut f64, r: &folo_vision::model::v2::WsQARepConv3x3, h: usize) {
    add_conv_flops(flops, r.in_channels, r.out_channels, 3, 1, h);
}
fn add_fba(flops: &mut f64, b: &FoloBlock, h: usize) {
    add_cba(flops, &b.cv1, h);
    for r in b.reps.items() {
        add_rep(flops, r, h);
    }
    add_cba(flops, &b.cv2, h);
}

/// Compute exact fused GFLOPs (2 × MACs / 1e9) at `imgsz × imgsz` for a fused [`FoloV2Model`].
fn v2_fused_gflops(m: &FoloV2Model, imgsz: usize) -> f64 {
    let mut flops = 0.0f64;
    let (h2, h4, h8, h16, h32) = (imgsz / 2, imgsz / 4, imgsz / 8, imgsz / 16, imgsz / 32);
    let (bb, nk) = (&m.backbone, &m.neck);
    for (c, h) in [
        (&bb.stem.conv, h2),
        (&bb.down2, h4),
        (&bb.down3, h8),
        (&bb.down4, h16),
        (&bb.down5, h32),
        (&bb.sppf.cv1, h32),
        (&bb.sppf.cv2, h32),
        (&bb.hyper.av_proj, h32),
        (&bb.hyper.out_proj, h32),
        (&nk.p2_proj, h8),
        (&nk.down3, h16),
        (&nk.down4, h32),
    ] {
        add_cba(&mut flops, c, h);
    }
    if let Some(pe) = &bb.hyper.pe {
        add_cba(&mut flops, pe, h32);
    }
    match &bb.stage2 {
        folo_vision::model::v2::Stage2V2::Folo(fb) => add_fba(&mut flops, fb, h4),
        folo_vision::model::v2::Stage2V2::RepList(list) => {
            list.items().iter().for_each(|r| add_rep(&mut flops, r, h4))
        }
    }
    for (blk, h) in [
        (&bb.stage3, h8),
        (&bb.stage4, h16),
        (&bb.stage5, h32),
        (&nk.td4, h16),
        (&nk.out3, h8),
        (&nk.out4, h16),
        (&nk.out5, h32),
    ] {
        add_fba(&mut flops, blk, h);
    }
    if let Some(aa) = &bb.area_attn {
        let c = aa.channels;
        for (cin, cout, k, g) in
            [(c, 3 * c, 1, 1), (c, c, 7, c), (c, c, 1, 1), (c, 2 * c, 1, 1), (2 * c, c, 1, 1)]
        {
            add_conv_flops(&mut flops, cin, cout, k, g, h16);
        }
        let l = (h16 * h16) / DEFAULT_AREA_ATTN_AREAS;
        flops += 4.0 * (DEFAULT_AREA_ATTN_AREAS as f64) * ((l * l) as f64) * (c as f64);
    }
    let n32 = (h32 * h32) as f64;
    flops += 4.0
        * (bb.hyper.m_edges as f64)
        * ((bb.hyper.c_g as f64) * n32 + (bb.hyper.c_g * bb.hyper.c_g) as f64);
    for blk in bb.aifi.items() {
        let c = blk.channels as f64;
        flops += 2.0 * n32 * 8.0 * c * c + 4.0 * n32 * n32 * c;
    }
    for (lv, &h) in m.head.levels.iter().zip(&[h8, h16, h32]) {
        let (bb_lv, cb) = (&lv.box_branch, &lv.cls_branch);
        for r in [&bb_lv.conv0, &bb_lv.conv1, &cb.conv0] {
            add_rep(&mut flops, r, h);
        }
        if let Some(al) = &cb.align {
            add_cba(&mut flops, al, h);
        }
        for c in [&bb_lv.out, &cb.out].into_iter().chain(bb_lv.iou_out.as_ref()) {
            add_c2d(&mut flops, c, h);
        }
        if let Some(fdr) = &m.head.fdr {
            if let Some(cp) = &fdr.cls_proj {
                add_c2d(&mut flops, cp, h);
            }
            for _ in 0..fdr.loops {
                for conv in [&fdr.in_proj, &fdr.dw_conv, &fdr.box_delta, &fdr.cls_delta]
                    .into_iter()
                    .chain(fdr.iou_delta.as_ref())
                {
                    add_c2d(&mut flops, conv, h);
                }
            }
        }
    }
    flops / 1e9
}

fn activate_all_zero_inits(m: &FoloV2Model, seed: u64) {
    activate_frontier(m, seed, false);
}

#[test]
fn folo2_frontier_params_gflops_serde_groups_and_footprint() {
    // 1. Default configs omit all 5 new fields on serde (100% legacy checkpoint compatibility).
    let base_cfg = v2_cfg("n", 80);
    let base_json = serde_json::to_string(&base_cfg).unwrap();
    let base_mc_json = serde_json::to_string(&base_cfg.to_model_config().unwrap()).unwrap();
    for k in ["wide_p5", "spatial_pe", "area_attn", "aifi_layers", "fdr_cls_ctx"] {
        assert!(!base_json.contains(k), "default FoloV2Config JSON must omit `{k}`");
        assert!(!base_mc_json.contains(k), "default ModelConfig JSON must omit `{k}`");
    }

    // 2. Exact fused params & GFLOPs@640 across flagship Nano, Small, and Large configs.
    let measure = |label: &str, cfg: FoloV2Config| -> (usize, f64) {
        let mut m = v2_model(cfg, Some(7));
        m.fuse().unwrap();
        let params = m.num_parameters();
        let gflops = v2_fused_gflops(&m, 640);
        println!("{label:<58} params={params:>10}  GFLOPs@640={gflops:.2}");
        (params, gflops)
    };

    let (n_base_p, _) = measure("folo2-n base", v2_cfg("n", 80));
    let (n_wide_p, n_wide_g) = measure("folo2-n wide_p5 (P5=256)", v2_cfg("n", 80).with_wide_p5(true));
    let (n_front_p, n_front_g) =
        measure("folo2-n wide_p5+spe+fdr1+cls_ctx+mhc", frontier_cfg("n", 80, 0).with_area_attn(false));
    let _ = measure("folo2-n wide_p5+spe+area_attn+fdr1+cls_ctx+mhc", frontier_cfg("n", 80, 0));

    assert_eq!(ScalingV2::of(&v2_cfg("n", 80).with_wide_p5(true)).ch(1024), 256);
    assert!(n_wide_p > n_base_p && n_wide_p < YOLO26N_FUSED_PARAMS, "n_wide_p={n_wide_p}");
    assert!(n_front_p < YOLO26N_FUSED_PARAMS, "n_front_p={n_front_p} must be < {YOLO26N_FUSED_PARAMS}");
    assert!(n_wide_g < 6.0 && n_front_g < 6.2, "n GFLOPs too high: {n_wide_g:.2} / {n_front_g:.2}");

    let _ = measure("folo2-s base", v2_cfg("s", 80));
    let (s_wide_p, _) = measure("folo2-s wide_p5 (P5=512)", v2_cfg("s", 80).with_wide_p5(true));
    let (s_front_p, s_front_g) =
        measure("folo2-s wide_p5+spe+area_attn+fdr1+cls_ctx+mhc", frontier_cfg("s", 80, 0));
    assert_eq!(ScalingV2::of(&v2_cfg("s", 80).with_wide_p5(true)).ch(1024), 512);
    assert!(s_wide_p < YOLO26S_FUSED_PARAMS, "s_wide_p={s_wide_p}");
    assert!(s_front_p < YOLO26S_FUSED_PARAMS, "s_front_p={s_front_p} must be < {YOLO26S_FUSED_PARAMS}");
    assert!(s_front_g < 24.0, "s_front GFLOPs too high: {s_front_g:.2}");

    let _ = measure("folo2-l base", v2_cfg("l", 80));
    let (l_front1_p, _) =
        measure("folo2-l wide_p5+spe+area_attn+aifi1+fdr1+cls_ctx+mhc", frontier_cfg("l", 80, 1));
    let _ = measure("folo2-l wide_p5+spe+area_attn+aifi2+fdr1+cls_ctx+mhc", frontier_cfg("l", 80, 2));
    assert!(
        l_front1_p <= FOLO2L_FRONTIER_MAX_PARAMS,
        "l_front1_p={l_front1_p} must be <= {FOLO2L_FRONTIER_MAX_PARAMS}"
    );

    // 3. Exact `fdr_cls_ctx` param delta: c_cls * c_box (2,048 on n/s; 8,192 on l).
    for (scale, want_delta) in [("n", 2_048usize), ("s", 2_048), ("l", 8_192)] {
        let mut without = v2_model(v2_cfg(scale, 80).with_fdr_loops(1), Some(3));
        let mut with = v2_model(v2_cfg(scale, 80).with_fdr_loops(1).with_fdr_cls_ctx(true), Some(3));
        without.fuse().unwrap();
        with.fuse().unwrap();
        assert_eq!(with.num_parameters() - without.num_parameters(), want_delta, "scale={scale}");
    }

    // 4. `StandardGroups` (gamma1/gamma2 & LayerNorm in bn, depthwise PE tracked) + `auto_batch` exact param count.
    let full_cfg = frontier_cfg("n", 80, 2).with_iou_head(true);
    let m_full = v2_model(full_cfg.clone(), Some(9));
    let sg = folo_nn::optim::StandardGroups::from_module(&m_full);
    for want in [
        "backbone.area_attn.gamma1",
        "backbone.area_attn.gamma2",
        "backbone.aifi0.gamma1",
        "backbone.aifi0.gamma2",
        "backbone.aifi0.norm1.weight",
        "backbone.aifi1.norm2.weight",
    ] {
        assert!(sg.bn.iter().any(|(n, _)| n == want), "expected `{want}` in StandardGroups::bn");
        assert!(
            sg.decay.iter().all(|(n, _)| n != want) && sg.bias.iter().all(|(n, _)| n != want),
            "`{want}` must not be in decay or bias"
        );
    }
    assert!(sg.depthwise.contains("backbone.hyper.pe.conv.weight"));
    assert!(sg.depthwise.contains("backbone.area_attn.pe.conv.weight"));

    let mc_full = full_cfg.to_model_config().unwrap();
    assert_eq!(FoloV2Config::from_model_config(&mc_full).unwrap(), full_cfg);
    let mut tcfg = TrainConfig::for_arch("folo2-n");
    (
        tcfg.imgsz,
        tcfg.v2_wide_p5,
        tcfg.v2_spatial_pe,
        tcfg.v2_area_attn,
        tcfg.v2_aifi_layers,
        tcfg.v2_fdr_loops,
        tcfg.v2_fdr_cls_ctx,
        tcfg.v2_mhc_neck,
        tcfg.v2_iou_head,
    ) = (640, Some(true), Some(true), Some(true), Some(2), Some(1), Some(true), Some(true), Some(true));
    let req = AutoBatchRequest::from_train_config(&tcfg, 80, 16, None, None, None)
        .unwrap()
        .with_model_config(mc_full);
    assert_eq!(estimate_training_footprint(&req).unwrap().model_params, m_full.num_parameters());
}

#[test]
fn hyper_context_spatial_pe_sensitivity_fuse_and_grad_check() {
    let mut rng = CoreRng::seed(61);
    let mut hc = HyperContext::new_with_pe(16, 4, true, &mut Init::new(&mut rng));
    hc.eval();
    let x = unif(&mut rng, [1, 16, 4, 4], 0.5);
    let rev_rows = |t: &Tensor| {
        let mut v = f32s(t);
        for chunk in v.as_chunks_mut::<4>().0 {
            chunk.reverse();
        }
        v
    };
    let x_rev_t = Tensor::from_vec(rev_rows(&x), [1, 16, 4, 4]).unwrap();
    let (y0, y1) = {
        let _g = no_grad();
        (hc.forward(&x).unwrap(), hc.forward(&x_rev_t).unwrap())
    };
    let max_asym = max_abs_diff(&rev_rows(&y0), &f32s(&y1));
    assert!(max_asym > 1e-4, "spatial_pe should break horizontal-flip symmetry in HyperContext ({max_asym})");

    // Finite-difference gradient check + parameter gradients (including `pe`) before fusing.
    let w = unif(&mut rng, [1, 16, 4, 4], 0.4);
    grad_check_with(
        |v| nn_err(hc.forward(&v[0]))?.mul(&w)?.mean_all(),
        std::slice::from_ref(&x),
        &GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: 67 },
    )
    .unwrap();
    let grads = hc
        .forward(&x.clone().requires_grad_())
        .unwrap()
        .mul(&w)
        .unwrap()
        .mean_all()
        .unwrap()
        .backward()
        .unwrap();
    let pe_g = grads.get(&hc.pe.as_ref().unwrap().conv.weight).expect("grad for hyper.pe");
    assert!(f32s(pe_g).iter().any(|v| v.abs() > 1e-7));

    // Fuse parity < 1e-4
    let y_unfused = f32s(&y0);
    hc.fuse_().unwrap();
    let y_fused = {
        let _g = no_grad();
        f32s(&hc.forward(&x).unwrap())
    };
    let fuse_diff = max_abs_diff(&y_unfused, &y_fused);
    assert!(fuse_diff < 1e-4, "HyperContext(spatial_pe) fuse diff {fuse_diff}");
}

#[test]
fn frontier_fuse_parity_io_roundtrip_legacy_transfer_and_trainer_wiring() {
    let dir = TestDir::new("v2-frontier-io");

    // 1. Legacy checkpoint -> transfer into zero-init frontier model preserves step-0 output identically!
    let legacy = v2_model(v2_cfg("n", 4), Some(101));
    randomize_bn_params(&legacy, 102, (0.8, 1.25), (-0.1, 0.1));
    legacy.eval();
    let legacy_path = dir.path().join("legacy_v2.folo");
    legacy.save(&legacy_path).unwrap();

    let zero_init_frontier_cfg = v2_cfg("n", 4)
        .with_area_attn(true)
        .with_aifi_layers(2)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_mhc_neck(true);
    let transferred = v2_model(zero_init_frontier_cfg, Some(202));
    let file = ModelFile::open(&legacy_path).unwrap();
    let report = transferred.transfer_from(&file).unwrap();
    assert!(!report.loaded.is_empty());
    transferred.eval();

    let x = rand_img_tensor(1, 64, 64, 105);
    let (o_leg, o_tr) = {
        let _g = no_grad();
        (legacy.forward(&x).unwrap(), transferred.forward(&x).unwrap())
    };
    assert_rel_close(&f32s(&o_leg.box_raw), &f32s(&o_tr.box_raw), 1e-5, "legacy transfer step-0 box");
    assert_rel_close(&f32s(&o_leg.cls_raw), &f32s(&o_tr.cls_raw), 1e-5, "legacy transfer step-0 cls");

    // 2. Full frontier model: fuse() parity < 1e-4 and save/load round-trip.
    let cfg = frontier_cfg("n", 2, 2).with_fdr_loops(2).with_head(HeadMode::O2o).with_iou_head(true);
    let mut m = v2_model(cfg.clone(), Some(303));
    randomize_bn_params(&m, 304, (0.75, 1.35), (-0.15, 0.15));
    activate_all_zero_inits(&m, 305);
    m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    m.set_imgsz(64);
    m.eval();

    let h0 = run_v2_both_heads(&m, &x);
    let unfused_path = dir.path().join("frontier_unfused.folo");
    m.save(&unfused_path).unwrap();
    let (reloaded, rrep) =
        FoloV2Model::from_file(&ModelFile::open(&unfused_path).unwrap(), Purpose::Training).unwrap();
    assert!(rrep.skipped.is_empty() && rrep.missing.is_empty() && reloaded.config() == &cfg);

    m.fuse().unwrap();
    let h1 = run_v2_both_heads(&m, &x);
    assert_v2_heads_close(&h0, &h1, 1e-4, "frontier fuse");

    let fused_path = dir.path().join("frontier_fused.folo");
    m.export(&fused_path, FloatDType::F32).unwrap();
    let loaded =
        FoloV2Model::from_file_for_inference(&ModelFile::open(&fused_path).unwrap(), Device::Cpu, DType::F32)
            .unwrap();
    assert_eq!(*loaded.config(), cfg);
    let h2 = run_v2_both_heads(&loaded, &x);
    for (a, b) in [
        (&h1.0.box_raw, &h2.0.box_raw),
        (&h1.0.cls_raw, &h2.0.cls_raw),
        (&h1.1.box_raw, &h2.1.box_raw),
        (&h1.1.cls_raw, &h2.1.cls_raw),
    ] {
        assert_eq!(f32s(a), f32s(b));
    }

    let f16_path = dir.path().join("frontier_f16.folo");
    m.export(&f16_path, FloatDType::F16).unwrap();
    assert!(
        Detector::from_file_for_inference(&ModelFile::open(&f16_path).unwrap(), Device::Cpu, DType::F32)
            .unwrap()
            .is_v2()
    );

    // 3. Trainer::new wiring: fresh frontier TrainConfig (1 epoch run) + transfer inheritance.
    let ds_cfg = shapes_cfg(4, 2, 64, 12, &["circle", "square"]);
    let mut tcfg = tiny_v2(1, 2);
    (
        tcfg.v2_wide_p5,
        tcfg.v2_spatial_pe,
        tcfg.v2_area_attn,
        tcfg.v2_aifi_layers,
        tcfg.v2_fdr_loops,
        tcfg.v2_fdr_cls_ctx,
        tcfg.v2_mhc_neck,
    ) = (Some(true), Some(true), Some(true), Some(1), Some(1), Some(true), Some(true));
    let mut trainer = Trainer::new(tcfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!((trainer.run().unwrap().status, trainer.epochs_completed()), (RunStatus::Completed, 1));
    let ckpt_mc = ModelFile::open(dir.join("weights/last.folo")).unwrap().metadata().config.clone();
    assert_eq!(
        (ckpt_mc.wide_p5, ckpt_mc.spatial_pe, ckpt_mc.area_attn, ckpt_mc.aifi_layers, ckpt_mc.fdr_cls_ctx),
        (Some(true), Some(true), Some(true), Some(1), Some(true))
    );

    let t_inh = Trainer::new(
        tiny_v2(1, 2),
        synth_train_data(&ds_cfg),
        TrainOptions { weights: Some(unfused_path), ..Default::default() },
    )
    .unwrap();
    let Detector::V2(im) = t_inh.detector() else { panic!("expected V2") };
    let ic = im.config();
    assert_eq!(
        (ic.wide_p5, ic.spatial_pe, ic.area_attn, ic.aifi_layers, ic.fdr_loops, ic.fdr_cls_ctx, ic.mhc_neck),
        (true, true, true, 2, 2, true, true)
    );
}

#[test]
fn frontier_int8_walk_calibration_and_fake_quant_parity() {
    let cfg = frontier_cfg("n", 4, 1);
    let mut m = v2_model(cfg, Some(404));
    randomize_bn_params(&m, 405, (0.8, 1.2), (-0.1, 0.1));
    activate_all_zero_inits(&m, 406);
    m.fuse().unwrap();
    m.eval();

    let imgs = [rand_img_tensor(1, 64, 64, 407), rand_img_tensor(1, 64, 64, 408)];
    let x = rand_img_tensor(1, 64, 64, 409);
    let cal = check_v2_int8_fake_quant_parity(&mut m, &imgs, &x, 5e-2, "frontier int8 vs FakeQuant");
    assert!(cal.ranges.contains_key("backbone.area_attn") && cal.ranges.contains_key("backbone.aifi"));
    let sens = quant::analyze_sensitivity_v2(&m, &cal).unwrap();
    assert!(!sens.is_empty() && sens.iter().all(|s| s.macs > 0 && s.mac_fraction.is_finite()));
    let out = {
        let _g = no_grad();
        m.forward(&x).unwrap()
    };
    assert!(
        f32s(&out.box_raw).iter().all(|v| v.is_finite()) && f32s(&out.cls_raw).iter().all(|v| v.is_finite())
    );
}

#[test]
fn frontier_onnx_export_static_dynamic_o2o_half_and_ort_parity() {
    let dir = TestDir::new("v2-frontier-onnx");
    let cfg = frontier_cfg("n", 4, 2).with_head(HeadMode::O2o).with_iou_head(true);
    let mut m = v2_model(cfg, Some(501));
    randomize_bn_params(&m, 502, (0.8, 1.25), (-0.1, 0.1));
    activate_all_zero_inits(&m, 503);
    m.fuse().unwrap();
    m.eval();

    m.set_head_mode(HeadMode::O2m).unwrap();
    let e_raw = m.to_onnx(&OnnxOptions::new(64)).unwrap();
    for (k, v) in [
        ("folo.v2.wide_p5", "true"),
        ("folo.v2.spatial_pe", "true"),
        ("folo.v2.area_attn", "true"),
        ("folo.v2.aifi_layers", "2"),
        ("folo.v2.fdr_cls_ctx", "true"),
    ] {
        assert_eq!(e_raw.metadata.get(k).map(String::as_str), Some(v), "missing metadata `{k}`");
    }
    assert!(e_raw.ops.iter().any(|o| o == "Sin") && e_raw.ops.iter().any(|o| o == "Cos"));

    let e_dyn =
        m.to_onnx_with_axes(&OnnxOptions { decode: true, ..OnnxOptions::new(64) }, DynamicAxes::ALL).unwrap();
    let e_f16 = m.to_onnx(&OnnxOptions { half: true, ..OnnxOptions::new(64) }).unwrap();
    m.set_head_mode(HeadMode::O2o).unwrap();
    let e_o2o = m.to_onnx(&OnnxOptions::new(64)).unwrap();
    assert!(!e_dyn.bytes.is_empty() && !e_f16.bytes.is_empty() && !e_o2o.bytes.is_empty());

    // Metadata omits `folo.v2.fdr_cls_ctx` when `fdr_loops == 0`.
    let mut m_nofdr = v2_model(v2_cfg("n", 4).with_fdr_cls_ctx(true), Some(504));
    m_nofdr.fuse().unwrap();
    let e_nofdr = m_nofdr.to_onnx(&OnnxOptions::new(64)).unwrap();
    assert!(!e_nofdr.metadata.contains_key("folo.v2.fdr_cls_ctx"));

    let Some(py) = onnx_python() else { return };
    let cases = [
        ("o2m_raw", HeadMode::O2m, &e_raw, 1usize, 64usize, 64usize, false, false),
        ("o2m_f16", HeadMode::O2m, &e_f16, 1, 64, 64, false, true),
        ("o2m_dyn", HeadMode::O2m, &e_dyn, 2, 64, 96, true, false),
        ("o2o_raw", HeadMode::O2o, &e_o2o, 1, 64, 64, false, false),
    ];
    let mut manifest = Vec::new();
    for (name, mode, exp, b, h, w, decoded, half) in cases {
        let model_path = dir.path().join(format!("{name}.onnx"));
        std::fs::write(&model_path, &exp.bytes).unwrap();
        let x = rand_img_tensor(b, h, w, 510 + b as u64);
        let in_path = dir.path().join(format!("{name}_in.bin"));
        let x_bytes: Vec<u8> = f32s(&x).into_iter().flat_map(f32::to_le_bytes).collect();
        std::fs::write(&in_path, x_bytes).unwrap();
        let _g = no_grad();
        let out = m.forward_head(&x, mode).unwrap();
        let wants: Vec<(String, Vec<f32>, Vec<usize>)> = if decoded {
            let dec = out.decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let a = out.num_anchors();
            let nc = out.num_classes;
            let mut flat = Vec::with_capacity(b * a * (4 + nc));
            for (boxes, scores) in dec {
                for i in 0..a {
                    flat.extend_from_slice(&boxes[i].to_array());
                    flat.extend_from_slice(&scores[i * nc..(i + 1) * nc]);
                }
            }
            vec![("output".into(), flat, vec![b, a, 4 + nc])]
        } else {
            vec![
                ("box_raw".into(), f32s(&out.box_raw), out.box_raw.dims().to_vec()),
                ("cls_raw".into(), f32s(&out.cls_raw), out.cls_raw.dims().to_vec()),
                (
                    "iou_raw".into(),
                    f32s(out.iou_raw.as_ref().unwrap()),
                    out.iou_raw.as_ref().unwrap().dims().to_vec(),
                ),
            ]
        };
        let mut outs_meta = Vec::new();
        for (oname, vals, shape) in wants {
            let p = dir.path().join(format!("{name}_{oname}.bin"));
            std::fs::write(&p, vals.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
            outs_meta.push(json!({"name": oname, "path": p, "shape": shape}));
        }
        manifest.push(json!({
            "name": name,
            "model": model_path,
            "input": in_path,
            "input_shape": [b, 3, h, w],
            "half": half,
            "outputs": outs_meta,
            "tol": if half { 2e-2 } else if decoded { 2e-3 } else { 5e-4 },
        }));
    }
    let mpath = dir.path().join("manifest.json");
    std::fs::write(&mpath, serde_json::to_string(&manifest).unwrap()).unwrap();
    let script = r#"
import json, sys, numpy as np, onnx, onnxruntime as ort
for c in json.load(open(sys.argv[1])):
    onnx.checker.check_model(c["model"])
    sess = ort.InferenceSession(c["model"], providers=["CPUExecutionProvider"])
    x = np.fromfile(c["input"], dtype=np.float32).reshape(c["input_shape"])
    if c["half"]:
        x = x.astype(np.float16)
    got = sess.run(None, {"images": x})
    for g, w in zip(got, c["outputs"]):
        assert np.all(np.isfinite(g)), f"{c['name']}.{w['name']}: non-finite output"
        want = np.fromfile(w["path"], dtype=np.float32).reshape(w["shape"])
        diff = float(np.max(np.abs(g.astype(np.float32) - want)))
        assert diff <= c["tol"], f"{c['name']}.{w['name']}: max diff {diff} > {c['tol']}"
print("OK")
"#;
    let out = Command::new(&py).args(["-c", script, mpath.to_str().unwrap()]).output().unwrap();
    assert!(
        out.status.success(),
        "ONNX runtime parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn frontier_cpu_vs_gpu_forward_backward_plans_and_lazy_parity() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let Ok(dev) = folo_gpu::init() else { return };

    let cfg = frontier_cfg("n", 4, 1).with_head(HeadMode::O2o).with_iou_head(true);

    // 1. CPU vs GPU forward + backward parity (training mode, F32).
    let m_cpu = v2_model(cfg.clone(), Some(601));
    let mut m_gpu = v2_model(cfg.clone(), Some(601));
    activate_all_zero_inits(&m_cpu, 602);
    activate_all_zero_inits(&m_gpu, 602);
    m_gpu.to_device(dev).unwrap();
    m_cpu.train();
    m_gpu.train();

    let x_cpu = rand_img_tensor(1, 64, 64, 603);
    let x_gpu = x_cpu.to_device(dev).unwrap();
    let o_cpu = m_cpu.forward(&x_cpu).unwrap();
    let o_gpu = m_gpu.forward(&x_gpu).unwrap();

    let fwd_b = max_abs_diff(&f32s(&o_cpu.box_raw), &f32_host(&o_gpu.box_raw));
    let fwd_c = max_abs_diff(&f32s(&o_cpu.cls_raw), &f32_host(&o_gpu.cls_raw));
    assert!(fwd_b < 2e-3 && fwd_c < 2e-3, "CPU vs GPU forward mismatch: box={fwd_b}, cls={fwd_c}");

    let loss_of =
        |o: &folo_vision::model::v2::HeadOutputV2| mean_sq(&o.box_raw).add(&mean_sq(&o.cls_raw)).unwrap();
    let g_cpu = loss_of(&o_cpu).backward().unwrap();
    let g_gpu = loss_of(&o_gpu).backward().unwrap();
    for ((nc, pc), (_, pg)) in m_cpu.named_parameters().into_iter().zip(m_gpu.named_parameters()) {
        if let (Some(gc), Some(gg)) = (g_cpu.get(&pc), g_gpu.get(&pg)) {
            let d = max_abs_diff(&f32s(gc), &f32_host(gg));
            assert!(d < 5e-3, "CPU vs GPU grad mismatch on `{nc}`: max_diff={d}");
        }
    }

    // 2. Fused GPU ForwardPlans replay (including alternating shapes) + non-empty lazy parity + AMP.
    let mut mf_cpu = v2_model(cfg.clone(), Some(601));
    activate_all_zero_inits(&mf_cpu, 602);
    randomize_bn_params(&mf_cpu, 604, (0.8, 1.2), (-0.1, 0.1));
    // Bump cls biases so lazy candidate-first paths compare non-empty detections.
    let zero_bias = |b: &Option<Tensor>| {
        if let Some(b) = b {
            init::copy_(b, &Tensor::zeros(b.dims())).unwrap();
        }
    };
    mf_cpu.head.levels.iter().for_each(|l| zero_bias(&l.cls_branch.out.bias));
    mf_cpu.head.o2o_cls.iter().flatten().for_each(|l| zero_bias(&l.cls_branch.out.bias));
    mf_cpu.fuse().unwrap();
    mf_cpu.eval();
    let mut mf_gpu = mf_cpu.fused_eval_clone().unwrap();
    mf_gpu.to_device(dev).unwrap();
    mf_gpu.set_forward_plans(true);

    let x_gpu_rect = rand_img_tensor(1, 64, 96, 605).to_device(dev).unwrap();
    let nms = NmsConfig { conf: 0.25, iou: 0.7, max_det: 50, ..NmsConfig::default() };
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        mf_cpu.set_head_mode(mode).unwrap();
        mf_gpu.set_head_mode(mode).unwrap();
        let _g = no_grad();
        let c_dense = mf_cpu.forward(&x_cpu).unwrap();
        // Alternating 64×64 and 64×96 checks that AifiBlock LRU pe_cache preserves ForwardPlans without thrashing.
        let g_p1 = mf_gpu.forward(&x_gpu).unwrap();
        let _r1 = mf_gpu.forward(&x_gpu_rect).unwrap();
        let g_p2 = mf_gpu.forward(&x_gpu).unwrap();
        let r2 = mf_gpu.forward(&x_gpu_rect).unwrap();
        let g_p3 = mf_gpu.forward(&x_gpu).unwrap();
        let r3 = mf_gpu.forward(&x_gpu_rect).unwrap();
        assert_eq!(
            f32_host(&g_p2.box_raw),
            f32_host(&g_p3.box_raw),
            "ForwardPlans 64x64 replay mismatch for {mode:?}"
        );
        assert_eq!(
            f32_host(&r2.box_raw),
            f32_host(&r3.box_raw),
            "ForwardPlans 64x96 replay mismatch for {mode:?}"
        );
        let d_b = max_abs_diff(&f32s(&c_dense.box_raw), &f32_host(&g_p1.box_raw));
        assert!(d_b < 2e-3, "fused CPU vs GPU {mode:?} box diff={d_b}");

        let det_dense_cpu = c_dense.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let det_lazy_cpu = lazy_dets_v2(&mf_cpu, &x_cpu, &nms);
        let det_lazy_gpu = lazy_dets_v2(&mf_gpu, &x_gpu, &nms);
        assert!(!det_dense_cpu[0].is_empty(), "expected non-empty detections for {mode:?}");
        for (label, got) in [("CPU lazy", &det_lazy_cpu[0]), ("GPU lazy", &det_lazy_gpu[0])] {
            assert_dets_close(got, &det_dense_cpu[0], 2e-3, 2e-2, &format!("{label} {mode:?}"));
        }
    }

    if ctx.caps().shader_f16 {
        let mut mf_amp = v2_model(cfg, Some(601));
        activate_all_zero_inits(&mf_amp, 602);
        mf_amp.to_device(dev).unwrap();
        mf_amp.train();
        let o_amp = folo_core::with_autocast(true, || mf_amp.forward(&x_gpu)).unwrap();
        assert!(
            f32_host(&o_amp.box_raw).iter().all(|v| v.is_finite())
                && f32_host(&o_amp.cls_raw).iter().all(|v| v.is_finite())
        );
        let g_amp =
            mean_sq_f32(&o_amp.box_raw).add(&mean_sq_f32(&o_amp.cls_raw)).unwrap().backward().unwrap();
        for (name, p) in mf_amp.named_parameters() {
            if let Some(g) = g_amp.get(&p) {
                assert!(f32_host(g).iter().all(|v| v.is_finite()), "AMP grad non-finite on `{name}`");
            }
        }
        // Fused F16 GPU inference stays finite and close to F32 CPU reference.
        let mut mf_f16 = mf_cpu.fused_eval_clone().unwrap();
        mf_f16.set_head_mode(HeadMode::O2m).unwrap();
        mf_f16.to_device(dev).unwrap();
        mf_f16.to_dtype(DType::F16).unwrap();
        let _g = no_grad();
        let o_f16 = mf_f16.forward(&x_gpu.to_dtype(DType::F16).unwrap()).unwrap();
        assert!(f32_host(&o_f16.box_raw).iter().all(|v| v.is_finite()));
    }
}

#[test]
fn fdr_cls_ctx_o2o_undetached_grad_routing_eval_parity_and_single_bn_update() {
    let cfg =
        v2_cfg("n", 4).with_head(HeadMode::O2o).with_iou_head(true).with_fdr_loops(1).with_fdr_cls_ctx(true);
    let make = || {
        let mut m = v2_model(cfg.clone(), Some(701));
        activate_all_zero_inits(&m, 702);
        randomize_bn_params(&m, 703, (0.8, 1.2), (-0.1, 0.1));
        m.head.o2o_detach = false;
        m
    };
    let x = rand_img_tensor(2, 64, 64, 704);

    // 1. Training mode with o2o_detach = false: gradient routes into head.o2o.*.cls.* (not head.cls.*)
    //    and box_branch BN running stats update only once per batch.
    let m = make();
    let m_ref = make();
    m.train();
    m_ref.train();
    let out = m.forward(&x).unwrap();
    let (o2o_box, _) = out.o2o.as_ref().expect("o2o outputs in train mode");
    let ref_feats = m_ref.forward_features(&x).unwrap();
    let _ = m_ref.head.forward_with_aux([&ref_feats[0], &ref_feats[1], &ref_feats[2]], true).unwrap();
    for (a, b) in m.named_tensors().into_iter().zip(m_ref.named_tensors()) {
        assert_eq!(a.name, b.name);
        if a.name.starts_with("head.box.")
            && (a.name.ends_with(".running_mean") || a.name.ends_with(".running_var"))
        {
            assert_eq!(f32s(&a.tensor), f32s(&b.tensor), "double BN running-stat update on `{}`", a.name);
        }
    }

    let grads = mean_sq(o2o_box).backward().unwrap();
    let mut hits = [false; 3];
    for (name, p) in m.named_parameters() {
        if name.starts_with("head.cls.") {
            assert!(grads.get(&p).is_none(), "o2o box grad leaked into o2m `{name}`");
        }
        if let Some(g) = grads.get(&p)
            && f32s(g).into_iter().map(f32::abs).fold(0.0f32, f32::max) > 1e-7
        {
            hits[0] |= name.starts_with("head.o2o.");
            hits[1] |= name == "head.fdr.cls_proj.weight";
            hits[2] |= name.starts_with("backbone.");
        }
    }
    assert_eq!(hits, [true, true, true], "missing grad on o2o/fdr.cls_proj/backbone");

    // 2. Parity between training o2o box (both forward and forward_with_cross_features) and eval HeadMode::O2o.
    let mut mf = make();
    mf.fuse().unwrap();
    mf.train();
    let tr = mf.forward(&x).unwrap();
    let (tr_cross, _) = mf.forward_with_cross_features(&x).unwrap();
    let tr_o2o_box = &tr.o2o.as_ref().unwrap().0;
    let tr_cross_o2o_box = &tr_cross.o2o.as_ref().unwrap().0;
    mf.eval();
    mf.set_head_mode(HeadMode::O2o).unwrap();
    let ev_cross_grad = mf.forward_with_cross_features(&x).unwrap().0;
    let (ev, ev_cross) = {
        let _g = no_grad();
        (mf.forward_head(&x, HeadMode::O2o).unwrap(), mf.forward_with_cross_features(&x).unwrap().0)
    };
    let max_diff = |a: &Tensor, b: &Tensor| max_abs_diff(&f32s(a), &f32s(b));
    assert!(max_diff(tr_o2o_box, &ev.box_raw) < 1e-5, "train o2o box != eval O2o box");
    assert!(max_diff(tr_cross_o2o_box, &ev.box_raw) < 1e-5, "train cross o2o box != eval O2o box");
    for (tag, cand) in [("no_grad", &ev_cross), ("grad", &ev_cross_grad)] {
        assert!(max_diff(&cand.box_raw, &ev.box_raw) < 1e-5, "eval cross ({tag}) O2o box != eval O2o box");
        assert!(
            max_diff(cand.iou_raw.as_ref().unwrap(), ev.iou_raw.as_ref().unwrap()) < 1e-5,
            "eval cross ({tag}) O2o iou != eval O2o iou"
        );
    }
    assert!(max_diff(tr_o2o_box, &tr.box_raw) > 1e-4, "o2o box must differ from o2m box with fdr_cls_ctx");
}
