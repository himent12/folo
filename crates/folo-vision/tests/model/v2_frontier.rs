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
    DEFAULT_AREA_ATTN_AREAS, DEFAULT_IOU_FUSION_ALPHA, FoloBlock, HyperContext, LoopedFdrHead, ScalingV2,
};
use folo_vision::train::{AutoBatchRequest, estimate_training_footprint, forward_gflops};
use folo_vision::{Detector, TrainConfig, TrainOptions, Trainer};

use crate::*;

const YOLO26N_FUSED_PARAMS: usize = 2_408_932;
const YOLO26S_FUSED_PARAMS: usize = 9_500_000;
const FOLO2L_FRONTIER_MAX_PARAMS: usize = 29_000_000;

/// Compute exact fused GFLOPs (2 × MACs / 1e9) at `imgsz × imgsz` for a fused [`FoloV2Model`].
fn v2_fused_gflops(m: &FoloV2Model, imgsz: usize) -> f64 {
    let mut flops = 0.0f64;
    let conv = |f: &mut f64, cin, cout, k, g, h| {
        *f += 2.0 * (cout as f64) * ((cin / g) as f64) * ((k * k) as f64) * ((h * h) as f64);
    };
    let c2d = |f: &mut f64, c: &folo_nn::Conv2d, h| {
        let g = c.config();
        conv(f, g.in_channels, g.out_channels, g.kernel, g.groups, h);
    };
    let rep = |f: &mut f64, r: &folo_vision::model::v2::WsQARepConv3x3, h| {
        conv(f, r.in_channels, r.out_channels, 3, 1, h)
    };
    let fba = |f: &mut f64, b: &FoloBlock, h| {
        c2d(f, &b.cv1.conv, h);
        b.reps.items().iter().for_each(|r| rep(f, r, h));
        c2d(f, &b.cv2.conv, h);
    };
    let (h2, h4, h8, h16, h32) = (imgsz / 2, imgsz / 4, imgsz / 8, imgsz / 16, imgsz / 32);
    let (bb, nk) = (m.backbone.cnn(), &m.neck);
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
        c2d(&mut flops, &c.conv, h);
    }
    if let Some(pe) = &bb.hyper.pe {
        c2d(&mut flops, &pe.conv, h32);
    }
    match &bb.stage2 {
        folo_vision::model::v2::Stage2V2::Folo(fb) => fba(&mut flops, fb, h4),
        folo_vision::model::v2::Stage2V2::RepList(list) => {
            list.items().iter().for_each(|r| rep(&mut flops, r, h4))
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
        fba(&mut flops, blk, h);
    }
    if let Some(aa) = &bb.area_attn {
        let c = aa.channels;
        for (cin, cout, k, g) in
            [(c, 3 * c, 1, 1), (c, c, 7, c), (c, c, 1, 1), (c, 2 * c, 1, 1), (2 * c, c, 1, 1)]
        {
            conv(&mut flops, cin, cout, k, g, h16);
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
        [&bb_lv.conv0, &bb_lv.conv1, &cb.conv0].into_iter().for_each(|r| rep(&mut flops, r, h));
        if let Some(al) = &cb.align {
            c2d(&mut flops, &al.conv, h);
        }
        [&bb_lv.out, &cb.out].into_iter().chain(&bb_lv.iou_out).for_each(|c| c2d(&mut flops, c, h));
        if let Some(fdr) = &m.head.fdr {
            if let Some(cp) = &fdr.cls_proj {
                c2d(&mut flops, cp, h);
            }
            if let Some(ei) = &fdr.edge_in {
                c2d(&mut flops, ei, h);
            }
            for _ in 0..fdr.loops {
                [&fdr.in_proj, &fdr.dw_conv, &fdr.box_delta, &fdr.cls_delta]
                    .into_iter()
                    .chain(&fdr.edge_proj)
                    .chain(&fdr.iou_delta)
                    .for_each(|c| c2d(&mut flops, c, h));
            }
        }
    }
    // The linear layers of the neck see one vector of the whole image.
    for (name, t) in m.named_parameters() {
        if name.starts_with("neck.") && t.dims().len() == 2 {
            flops += 2.0 * t.numel() as f64;
        }
    }
    flops / 1e9
}

#[test]
fn folo2_frontier_params_gflops_serde_groups_and_footprint() {
    let base_cfg = v2_cfg("n", 80);
    let base_json = serde_json::to_string(&base_cfg).unwrap();
    let base_mc_json = serde_json::to_string(&base_cfg.to_model_config().unwrap()).unwrap();
    for k in ["wide_p5", "spatial_pe", "area_attn", "aifi_layers", "fdr_cls_ctx", "fdr_edge_sample"] {
        assert!(!base_json.contains(k) && !base_mc_json.contains(k), "default JSON must omit `{k}`");
    }

    let measure = |label: &str, cfg: FoloV2Config| -> (usize, f64) {
        let counted = forward_gflops(&cfg.to_model_config().unwrap(), 640).unwrap();
        let mut m = v2_model(cfg, Some(7));
        m.fuse().unwrap();
        let (params, gflops) = (m.num_parameters(), v2_fused_gflops(&m, 640));
        println!("{label:<58} params={params:>10}  GFLOPs@640={gflops:.2}");
        assert!((counted - gflops).abs() < 1e-9, "{label}: {counted} counted from the config");
        (params, gflops)
    };

    let (n_base_p, _) = measure("folo2-n base", v2_cfg("n", 80));
    let (n_wide_p, n_wide_g) = measure("folo2-n wide_p5 (P5=256)", v2_cfg("n", 80).with_wide_p5(true));
    let (n_front_p, n_front_g) =
        measure("folo2-n wide_p5+spe+fdr1+cls_ctx+mhc", frontier_cfg("n", 80, 0).with_area_attn(false));
    let _ = measure("folo2-n wide_p5+spe+area_attn+fdr1+cls_ctx+mhc", frontier_cfg("n", 80, 0));
    let _ = measure(
        "folo2-n fdr2+edge_sample+iou",
        v2_cfg("n", 80).with_fdr_loops(2).with_fdr_edge_sample(true).with_iou_head(true),
    );
    assert_eq!(ScalingV2::of(&v2_cfg("n", 80).with_wide_p5(true)).ch(1024), 256);
    assert!(n_wide_p > n_base_p && n_wide_p < YOLO26N_FUSED_PARAMS && n_front_p < YOLO26N_FUSED_PARAMS);
    assert!(n_wide_g < 6.0 && n_front_g < 6.2, "n GFLOPs too high: {n_wide_g:.2} / {n_front_g:.2}");

    let _ = measure("folo2-s base", v2_cfg("s", 80));
    let (s_wide_p, _) = measure("folo2-s wide_p5 (P5=512)", v2_cfg("s", 80).with_wide_p5(true));
    let (s_front_p, s_front_g) =
        measure("folo2-s wide_p5+spe+area_attn+fdr1+cls_ctx+mhc", frontier_cfg("s", 80, 0));
    assert_eq!(ScalingV2::of(&v2_cfg("s", 80).with_wide_p5(true)).ch(1024), 512);
    assert!(s_wide_p < YOLO26S_FUSED_PARAMS && s_front_p < YOLO26S_FUSED_PARAMS && s_front_g < 24.0);

    let _ = measure("folo2-l base", v2_cfg("l", 80));
    let (l_front1_p, _) =
        measure("folo2-l wide_p5+spe+area_attn+aifi1+fdr1+cls_ctx+mhc", frontier_cfg("l", 80, 1));
    let _ = measure("folo2-l wide_p5+spe+area_attn+aifi2+fdr1+cls_ctx+mhc", frontier_cfg("l", 80, 2));
    assert!(l_front1_p <= FOLO2L_FRONTIER_MAX_PARAMS, "l_front1_p={l_front1_p}");

    for (scale, want_delta) in [("n", 2_048usize), ("s", 2_048), ("l", 8_192)] {
        let mut without = v2_model(v2_cfg(scale, 80).with_fdr_loops(1), Some(3));
        let mut with = v2_model(v2_cfg(scale, 80).with_fdr_loops(1).with_fdr_cls_ctx(true), Some(3));
        without.fuse().unwrap();
        with.fuse().unwrap();
        assert_eq!(with.num_parameters() - without.num_parameters(), want_delta, "scale={scale}");
    }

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
        assert!(
            sg.bn.iter().any(|(n, _)| n == want)
                && sg.decay.iter().all(|(n, _)| n != want)
                && sg.bias.iter().all(|(n, _)| n != want),
            "{want}"
        );
    }
    assert!(
        sg.depthwise.contains("backbone.hyper.pe.conv.weight")
            && sg.depthwise.contains("backbone.area_attn.pe.conv.weight")
    );

    let mc_full = full_cfg.to_model_config().unwrap();
    assert_eq!(FoloV2Config::from_model_config(&mc_full).unwrap(), full_cfg);
    let tcfg = TrainConfig {
        imgsz: 640,
        v2_wide_p5: Some(true),
        v2_spatial_pe: Some(true),
        v2_area_attn: Some(true),
        v2_aifi_layers: Some(2),
        v2_fdr_loops: Some(1),
        v2_fdr_cls_ctx: Some(true),
        v2_mhc_neck: Some(true),
        v2_iou_head: Some(true),
        ..TrainConfig::for_arch("folo2-n")
    };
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
    assert!(
        f32s(grads.get(&hc.pe.as_ref().unwrap().conv.weight).expect("grad for hyper.pe"))
            .iter()
            .any(|v| v.abs() > 1e-7)
    );

    let y_unfused = f32s(&y0);
    hc.fuse_().unwrap();
    let y_fused = {
        let _g = no_grad();
        f32s(&hc.forward(&x).unwrap())
    };
    assert!(max_abs_diff(&y_unfused, &y_fused) < 1e-4);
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
    assert!(!transferred.transfer_from(&ModelFile::open(&legacy_path).unwrap()).unwrap().loaded.is_empty());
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
    activate_frontier(&m, 305, false);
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

    let (fused_path, f16_path) =
        (dir.path().join("frontier_fused.folo"), dir.path().join("frontier_f16.folo"));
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
    m.export(&f16_path, FloatDType::F16).unwrap();
    assert!(
        Detector::from_file_for_inference(&ModelFile::open(&f16_path).unwrap(), Device::Cpu, DType::F32)
            .unwrap()
            .is_v2()
    );

    // 3. Trainer::new wiring: fresh frontier TrainConfig (1 epoch run) + transfer inheritance.
    let ds_cfg = shapes_cfg(4, 2, 64, 12, &["circle", "square"]);
    let tcfg = TrainConfig {
        v2_wide_p5: Some(true),
        v2_spatial_pe: Some(true),
        v2_area_attn: Some(true),
        v2_aifi_layers: Some(1),
        v2_fdr_loops: Some(1),
        v2_fdr_cls_ctx: Some(true),
        v2_mhc_neck: Some(true),
        ..tiny_v2(1, 2)
    };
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
    let mut m = v2_model(frontier_cfg("n", 4, 1), Some(404));
    randomize_bn_params(&m, 405, (0.8, 1.2), (-0.1, 0.1));
    activate_frontier(&m, 406, false);
    m.fuse().unwrap();
    m.eval();

    let (imgs, x) =
        ([rand_img_tensor(1, 64, 64, 407), rand_img_tensor(1, 64, 64, 408)], rand_img_tensor(1, 64, 64, 409));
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
    activate_frontier(&m, 503, false);
    m.fuse().unwrap();
    m.eval();

    m.set_head_mode(HeadMode::O2m).unwrap();
    let (raw64, f16_64, dec64) = (
        OnnxOptions::new(64),
        OnnxOptions { half: true, ..OnnxOptions::new(64) },
        OnnxOptions { decode: true, ..OnnxOptions::new(64) },
    );
    let e_raw = m.to_onnx(&raw64).unwrap();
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

    let (e_dyn, e_f16) =
        (m.to_onnx_with_axes(&dec64, DynamicAxes::ALL).unwrap(), m.to_onnx(&f16_64).unwrap());
    m.set_head_mode(HeadMode::O2o).unwrap();
    let e_o2o = m.to_onnx(&raw64).unwrap();
    assert!(!e_dyn.bytes.is_empty() && !e_f16.bytes.is_empty() && !e_o2o.bytes.is_empty());

    let mut m_nofdr = v2_model(v2_cfg("n", 4).with_fdr_cls_ctx(true), Some(504));
    m_nofdr.fuse().unwrap();
    assert!(!m_nofdr.to_onnx(&raw64).unwrap().metadata.contains_key("folo.v2.fdr_cls_ctx"));

    let Some(py) = onnx_python() else { return };
    let mut cases = Vec::new();
    for (name, mode, exp, opts, xs) in [
        ("o2m_raw", HeadMode::O2m, &e_raw, &raw64, vec![rand_img_tensor(1, 64, 64, 511)]),
        ("o2m_f16", HeadMode::O2m, &e_f16, &f16_64, vec![rand_img_tensor(1, 64, 64, 511)]),
        ("o2m_dyn", HeadMode::O2m, &e_dyn, &dec64, vec![rand_img_tensor(2, 64, 96, 512)]),
        ("o2o_raw", HeadMode::O2o, &e_o2o, &raw64, vec![rand_img_tensor(1, 64, 64, 511)]),
    ] {
        crate::onnx::push_case(&mut cases, &dir, name, exp, opts, &xs, |i, x| {
            let _g = no_grad();
            crate::onnx::ref_v2(
                &m.forward_head(x, mode).unwrap(),
                opts.decode,
                opts.max_det,
                &dir,
                &format!("{name}-{i}"),
            )
        });
        if opts.half && !opts.decode {
            cases.last_mut().unwrap()["tolerance"] = serde_json::json!(2e-2);
        }
    }
    crate::onnx::run_onnx_check(&py, &dir, cases);
}

#[test]
fn frontier_cpu_vs_gpu_forward_backward_plans_and_lazy_parity() {
    let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
    if ctx.summary().device_type == "Cpu" {
        return;
    }
    let Ok(dev) = folo_gpu::init() else { return };

    let cfg = frontier_cfg("n", 4, 1).with_head(HeadMode::O2o).with_iou_head(true);
    let (m_cpu, mut m_gpu) = (v2_model(cfg.clone(), Some(601)), v2_model(cfg.clone(), Some(601)));
    activate_frontier(&m_cpu, 602, false);
    activate_frontier(&m_gpu, 602, false);
    m_gpu.to_device(dev).unwrap();
    m_cpu.train();
    m_gpu.train();

    let x_cpu = rand_img_tensor(1, 64, 64, 603);
    let x_gpu = x_cpu.to_device(dev).unwrap();
    let (o_cpu, o_gpu) = (m_cpu.forward(&x_cpu).unwrap(), m_gpu.forward(&x_gpu).unwrap());
    let (fwd_b, fwd_c) = (
        max_abs_diff(&f32s(&o_cpu.box_raw), &f32_host(&o_gpu.box_raw)),
        max_abs_diff(&f32s(&o_cpu.cls_raw), &f32_host(&o_gpu.cls_raw)),
    );
    assert!(fwd_b < 2e-3 && fwd_c < 2e-3, "CPU vs GPU forward mismatch: box={fwd_b}, cls={fwd_c}");

    let loss_of =
        |o: &folo_vision::model::v2::HeadOutputV2| mean_sq(&o.box_raw).add(&mean_sq(&o.cls_raw)).unwrap();
    let (g_cpu, g_gpu) = (loss_of(&o_cpu).backward().unwrap(), loss_of(&o_gpu).backward().unwrap());
    for ((nc, pc), (_, pg)) in m_cpu.named_parameters().into_iter().zip(m_gpu.named_parameters()) {
        if let (Some(gc), Some(gg)) = (g_cpu.get(&pc), g_gpu.get(&pg)) {
            let d = max_abs_diff(&f32s(gc), &f32_host(gg));
            assert!(d < 5e-3, "CPU vs GPU grad mismatch on `{nc}`: max_diff={d}");
        }
    }

    // 2. Fused GPU ForwardPlans replay (including alternating shapes) + non-empty lazy parity + AMP.
    let mut mf_cpu = v2_model(cfg.clone(), Some(601));
    activate_frontier(&mf_cpu, 602, false);
    randomize_bn_params(&mf_cpu, 604, (0.8, 1.2), (-0.1, 0.1));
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
        let (g_p1, _r1) = (mf_gpu.forward(&x_gpu).unwrap(), mf_gpu.forward(&x_gpu_rect).unwrap());
        let (g_p2, r2) = (mf_gpu.forward(&x_gpu).unwrap(), mf_gpu.forward(&x_gpu_rect).unwrap());
        let (g_p3, r3) = (mf_gpu.forward(&x_gpu).unwrap(), mf_gpu.forward(&x_gpu_rect).unwrap());
        assert_eq!(f32_host(&g_p2.box_raw), f32_host(&g_p3.box_raw), "ForwardPlans 64x64 {mode:?}");
        assert_eq!(f32_host(&r2.box_raw), f32_host(&r3.box_raw), "ForwardPlans 64x96 {mode:?}");
        assert!(max_abs_diff(&f32s(&c_dense.box_raw), &f32_host(&g_p1.box_raw)) < 2e-3);
        assert!(max_abs_diff(&f32s(&c_dense.cls_raw), &f32_host(&g_p1.cls_raw)) < 2e-3);

        let det_dense_cpu = c_dense.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let det_dense_gpu = g_p1.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!det_dense_cpu[0].is_empty(), "expected non-empty detections for {mode:?}");
        assert_dets_close(
            &lazy_dets_v2(&mf_cpu, &x_cpu, &nms)[0],
            &det_dense_cpu[0],
            2e-3,
            2e-2,
            &format!("CPU lazy {mode:?}"),
        );
        let det_lazy_gpu = lazy_dets_v2(&mf_gpu, &x_gpu, &nms);
        assert_dets_close(&det_lazy_gpu[0], &det_dense_gpu[0], 2e-3, 2e-2, &format!("GPU lazy {mode:?}"));
        // Compare GPU vs CPU detections as a tie-bounded 1-to-1 match: verify both lists are descending by
        // score, and permit cross-device index swaps only among detections separated by < 2e-3 in score
        // (random-init anchors can sit within 1 ULP ~2e-8 and legitimately swap under F32 GPU vs CPU order).
        assert!(det_lazy_gpu[0].windows(2).all(|w| w[0].score >= w[1].score), "GPU dets unsorted {mode:?}");
        assert!(det_dense_cpu[0].windows(2).all(|w| w[0].score >= w[1].score), "CPU dets unsorted {mode:?}");
        assert_eq!(det_lazy_gpu[0].len(), det_dense_cpu[0].len(), "GPU vs CPU det count {mode:?}");
        let mut used = vec![false; det_dense_cpu[0].len()];
        for (i, g) in det_lazy_gpu[0].iter().enumerate() {
            let found = det_dense_cpu[0].iter().enumerate().position(|(j, c)| {
                !used[j]
                    && g.class == c.class
                    && (g.score - c.score).abs() < 2e-3
                    && (i == j
                        || ((g.score - det_lazy_gpu[0][j].score).abs() < 2e-3
                            && (det_dense_cpu[0][i].score - c.score).abs() < 2e-3))
                    && g.bbox.to_array().into_iter().zip(c.bbox.to_array()).all(|(u, v)| (u - v).abs() < 2e-2)
            });
            let j = found.unwrap_or_else(|| panic!("GPU vs CPU {mode:?}[{i}]: unmatched {g:?}"));
            used[j] = true;
        }
    }

    if ctx.caps().shader_f16 {
        let mut mf_amp = v2_model(cfg, Some(601));
        activate_frontier(&mf_amp, 602, false);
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
        let mut mf_f16 = mf_cpu.fused_eval_clone().unwrap();
        mf_f16.set_head_mode(HeadMode::O2m).unwrap();
        mf_f16.to_device(dev).unwrap();
        mf_f16.to_dtype(DType::F16).unwrap();
        let _g = no_grad();
        assert!(
            f32_host(&mf_f16.forward(&x_gpu.to_dtype(DType::F16).unwrap()).unwrap().box_raw)
                .iter()
                .all(|v| v.is_finite())
        );
    }
}

#[test]
fn fdr_cls_ctx_o2o_undetached_grad_routing_eval_parity_and_single_bn_update() {
    let cfg =
        v2_cfg("n", 4).with_head(HeadMode::O2o).with_iou_head(true).with_fdr_loops(1).with_fdr_cls_ctx(true);
    let make = || {
        let mut m = v2_model(cfg.clone(), Some(701));
        activate_frontier(&m, 702, false);
        randomize_bn_params(&m, 703, (0.8, 1.2), (-0.1, 0.1));
        m.head.o2o_detach = false;
        m
    };
    let (x, m, m_ref) = (rand_img_tensor(2, 64, 64, 704), make(), make());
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

    let (grads, mut hits) = (mean_sq(o2o_box).backward().unwrap(), [false; 3]);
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

    let mut mf = make();
    mf.fuse().unwrap();
    mf.train();
    let (tr, (tr_cross, _)) = (mf.forward(&x).unwrap(), mf.forward_with_cross_features(&x).unwrap());
    let (tr_o2o_box, tr_cross_o2o_box) = (&tr.o2o.as_ref().unwrap().0, &tr_cross.o2o.as_ref().unwrap().0);
    mf.eval();
    mf.set_head_mode(HeadMode::O2o).unwrap();
    let ev_cross_grad = mf.forward_with_cross_features(&x).unwrap().0;
    let (ev, ev_cross) = {
        let _g = no_grad();
        (mf.forward_head(&x, HeadMode::O2o).unwrap(), mf.forward_with_cross_features(&x).unwrap().0)
    };
    let max_diff = |a: &Tensor, b: &Tensor| max_abs_diff(&f32s(a), &f32s(b));
    assert!(max_diff(tr_o2o_box, &ev.box_raw) < 1e-5 && max_diff(tr_cross_o2o_box, &ev.box_raw) < 1e-5);
    for (tag, cand) in [("no_grad", &ev_cross), ("grad", &ev_cross_grad)] {
        assert!(max_diff(&cand.box_raw, &ev.box_raw) < 1e-5, "{tag} box");
        assert!(max_diff(cand.iou_raw.as_ref().unwrap(), ev.iou_raw.as_ref().unwrap()) < 1e-5, "{tag} iou");
    }
    assert!(max_diff(tr_o2o_box, &tr.box_raw) > 1e-4, "o2o box must differ from o2m box with fdr_cls_ctx");
}

#[test]
fn fdr_edge_sample_end_to_end_io_train_lazy_gpu_and_onnx() {
    let dir = TestDir::new("v2-fdr-edge");

    // 1. Config validation, param budget (< 5.2K), GFLOPs overhead (< 0.1), and auto_batch accounting.
    assert!(v2_cfg("n", 80).with_fdr_edge_sample(true).validate().is_err());
    assert!(
        TrainConfig { v2_fdr_edge_sample: Some(true), ..TrainConfig::for_arch("folo-n") }.validate().is_err()
    );
    assert!(
        TrainConfig {
            v2_fdr_loops: Some(0),
            v2_fdr_edge_sample: Some(true),
            ..TrainConfig::for_arch("folo2-n")
        }
        .validate()
        .is_err()
    );
    for (scale, want_delta) in [("n", 1_280usize), ("s", 1_280)] {
        let mut without = v2_model(v2_cfg(scale, 80).with_fdr_loops(1), Some(81));
        let mut with = v2_model(v2_cfg(scale, 80).with_fdr_loops(1).with_fdr_edge_sample(true), Some(81));
        without.fuse().unwrap();
        with.fuse().unwrap();
        assert_eq!(with.num_parameters() - without.num_parameters(), want_delta, "scale={scale}");
        let gflop_delta = v2_fused_gflops(&with, 640) - v2_fused_gflops(&without, 640);
        assert!(gflop_delta < 0.1, "scale={scale} edge_sample GFLOPs delta {gflop_delta:.4} >= 0.1");
    }
    // Check medium & large param budgets via LoopedFdrHead + estimate_training_footprint (fast on CPU CI).
    for (scale, want_delta) in [("m", 2_880usize), ("l", 5_120)] {
        let sc = ScalingV2::of(&v2_cfg(scale, 80));
        let h_off = LoopedFdrHead::new_with_options(
            sc.c_box,
            sc.c_cls,
            16,
            80,
            1,
            false,
            false,
            false,
            &mut Init::new(&mut CoreRng::seed(81)),
        )
        .unwrap();
        let h_on = LoopedFdrHead::new_with_options(
            sc.c_box,
            sc.c_cls,
            16,
            80,
            1,
            false,
            false,
            true,
            &mut Init::new(&mut CoreRng::seed(81)),
        )
        .unwrap();
        assert_eq!(h_on.num_parameters() - h_off.num_parameters(), want_delta, "head scale={scale}");
        let fp = |edge: bool| {
            let mc =
                v2_cfg(scale, 80).with_fdr_loops(1).with_fdr_edge_sample(edge).to_model_config().unwrap();
            let tc = TrainConfig {
                v2_fdr_loops: Some(1),
                v2_fdr_edge_sample: Some(edge),
                ..TrainConfig::for_arch(format!("folo2-{scale}"))
            };
            let req = AutoBatchRequest::from_train_config(&tc, 80, 16, None, None, None)
                .unwrap()
                .with_model_config(mc);
            estimate_training_footprint(&req).unwrap()
        };
        assert_eq!(fp(true).model_params - fp(false).model_params, want_delta, "footprint scale={scale}");
    }
    let edge_cfg = frontier_cfg("n", 80, 1).with_iou_head(true).with_fdr_edge_sample(true);
    let edge_mc = edge_cfg.to_model_config().unwrap();
    assert_eq!(FoloV2Config::from_model_config(&edge_mc).unwrap(), edge_cfg);
    let tcfg_rt = TrainConfig {
        v2_fdr_loops: Some(1),
        v2_fdr_edge_sample: Some(true),
        ..TrainConfig::for_arch("folo2-n")
    };
    let tcfg_json = serde_json::to_string(&tcfg_rt).unwrap();
    assert_eq!(serde_json::from_str::<TrainConfig>(&tcfg_json).unwrap(), tcfg_rt);
    let req = AutoBatchRequest::from_train_config(&tcfg_rt, 80, 16, None, None, None)
        .unwrap()
        .with_model_config(edge_mc);
    let edge_model = v2_model(edge_cfg, Some(82));
    assert_eq!(estimate_training_footprint(&req).unwrap().model_params, edge_model.num_parameters());
    let sg = folo_nn::optim::StandardGroups::from_module(&edge_model);
    for want in ["head.fdr.edge_in.weight", "head.fdr.edge_proj.weight"] {
        assert!(
            sg.decay.iter().any(|(n, _)| n == want)
                && sg.bn.iter().all(|(n, _)| n != want)
                && sg.bias.iter().all(|(n, _)| n != want)
                && !sg.depthwise.contains(want),
            "StandardGroups mismatch for {want}"
        );
    }

    // 2. Legacy checkpoint -> transfer into fdr_edge_sample=true preserves step-0 output identically.
    let legacy = v2_model(v2_cfg("n", 4).with_fdr_loops(1).with_fdr_cls_ctx(true), Some(83));
    randomize_bn_params(&legacy, 84, (0.8, 1.2), (-0.1, 0.1));
    activate_frontier(&legacy, 85, false);
    legacy.eval();
    let legacy_path = dir.path().join("legacy_fdr1.folo");
    legacy.save(&legacy_path).unwrap();

    let tr_cfg = v2_cfg("n", 4).with_fdr_loops(1).with_fdr_cls_ctx(true).with_fdr_edge_sample(true);
    let transferred = v2_model(tr_cfg, Some(86));
    transferred.transfer_from(&ModelFile::open(&legacy_path).unwrap()).unwrap();
    transferred.eval();
    let x = rand_img_tensor(1, 64, 64, 87);
    let (o_leg, o_tr) = {
        let _g = no_grad();
        (legacy.forward(&x).unwrap(), transferred.forward(&x).unwrap())
    };
    assert_rel_close(&f32s(&o_leg.box_raw), &f32s(&o_tr.box_raw), 1e-5, "edge transfer step-0 box");
    assert_rel_close(&f32s(&o_leg.cls_raw), &f32s(&o_tr.cls_raw), 1e-5, "edge transfer step-0 cls");

    // 3. Active edge_sample model: fuse parity, .folo save/load roundtrip, Trainer wiring + inheritance.
    let cfg = v2_cfg("n", 2)
        .with_head(HeadMode::O2o)
        .with_iou_head(true)
        .with_fdr_loops(1)
        .with_fdr_cls_ctx(true)
        .with_fdr_edge_sample(true);
    let mut m = v2_model(cfg.clone(), Some(90));
    randomize_bn_params(&m, 91, (0.8, 1.25), (-0.1, 0.1));
    activate_frontier(&m, 92, false);
    let zero_bias = |b: &Option<Tensor>| {
        if let Some(b) = b {
            init::copy_(b, &Tensor::zeros(b.dims())).unwrap();
        }
    };
    m.head.levels.iter().for_each(|l| zero_bias(&l.cls_branch.out.bias));
    m.head.o2o_cls.iter().flatten().for_each(|l| zero_bias(&l.cls_branch.out.bias));
    m.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    m.set_imgsz(64);
    m.eval();

    let h_unfused = run_v2_both_heads(&m, &x);
    let unfused_path = dir.path().join("edge_unfused.folo");
    m.save(&unfused_path).unwrap();
    let (reloaded, rep) =
        FoloV2Model::from_file(&ModelFile::open(&unfused_path).unwrap(), Purpose::Training).unwrap();
    assert!(rep.skipped.is_empty() && rep.missing.is_empty() && reloaded.config() == &cfg);

    m.fuse().unwrap();
    let h_fused = run_v2_both_heads(&m, &x);
    assert_v2_heads_close(&h_unfused, &h_fused, 1e-4, "edge fuse");

    let fused_path = dir.path().join("edge_fused.folo");
    m.export(&fused_path, FloatDType::F32).unwrap();
    let loaded =
        FoloV2Model::from_file_for_inference(&ModelFile::open(&fused_path).unwrap(), Device::Cpu, DType::F32)
            .unwrap();
    assert_eq!(*loaded.config(), cfg);
    assert_eq!(f32s(&h_fused.0.box_raw), f32s(&run_v2_both_heads(&loaded, &x).0.box_raw));

    // Trainer run + transfer inheritance.
    let ds_cfg = shapes_cfg(4, 2, 64, 12, &["circle", "square"]);
    let tcfg = TrainConfig {
        v2_fdr_loops: Some(1),
        v2_fdr_cls_ctx: Some(true),
        v2_fdr_edge_sample: Some(true),
        ..tiny_v2(1, 2)
    };
    let mut trainer = Trainer::new(tcfg, synth_train_data(&ds_cfg), train_opts(Some(&dir)).0).unwrap();
    assert_eq!((trainer.run().unwrap().status, trainer.epochs_completed()), (RunStatus::Completed, 1));
    assert_eq!(
        ModelFile::open(dir.join("weights/last.folo")).unwrap().metadata().config.fdr_edge_sample,
        Some(true)
    );
    let t_inh = Trainer::new(
        tiny_v2(1, 2),
        synth_train_data(&ds_cfg),
        TrainOptions { weights: Some(unfused_path), ..Default::default() },
    )
    .unwrap();
    let Detector::V2(im) = t_inh.detector() else { panic!("expected V2") };
    assert!(im.config().fdr_edge_sample && im.head.fdr.as_ref().unwrap().edge_proj.is_some());

    // 4. CPU lazy candidate-first parity (O2m & O2o).
    let nms = NmsConfig { conf: 0.25, iou: 0.7, max_det: 50, ..NmsConfig::default() };
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        m.set_head_mode(mode).unwrap();
        let _g = no_grad();
        let dense = m.forward(&x).unwrap().detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!dense[0].is_empty(), "expected non-empty detections for {mode:?}");
        assert_dets_close(
            &lazy_dets_v2(&m, &x, &nms)[0],
            &dense[0],
            1e-4,
            2e-3,
            &format!("cpu lazy {mode:?}"),
        );
    }

    // 5. ONNX opset-17 export (static, DynamicAxes::ALL, F16, O2o, + onnxruntime parity when available).
    assert!(
        f32s(&m.head.fdr.as_ref().unwrap().edge_proj.as_ref().unwrap().weight).iter().any(|v| v.abs() > 0.1),
        "expected active nonzero edge_proj weights"
    );
    let f16_path = dir.path().join("edge_fused_f16.folo");
    m.export(&f16_path, FloatDType::F16).unwrap();
    let m_f16_cpu =
        FoloV2Model::from_file_for_inference(&ModelFile::open(&f16_path).unwrap(), Device::Cpu, DType::F32)
            .unwrap();
    m.set_head_mode(HeadMode::O2m).unwrap();
    let (raw64, f16_64, dec64) = (
        OnnxOptions::new(64),
        OnnxOptions { half: true, ..OnnxOptions::new(64) },
        OnnxOptions { decode: true, ..OnnxOptions::new(64) },
    );
    let e_raw = m.to_onnx(&raw64).unwrap();
    assert_eq!(e_raw.metadata.get("folo.v2.fdr_edge_sample").map(String::as_str), Some("true"));
    assert!(e_raw.ops.iter().any(|o| o == "GatherElements"));
    let (e_dyn, e_f16) =
        (m.to_onnx_with_axes(&dec64, DynamicAxes::ALL).unwrap(), m.to_onnx(&f16_64).unwrap());
    m.set_head_mode(HeadMode::O2o).unwrap();
    let e_o2o = m.to_onnx(&raw64).unwrap();

    // 6. GPU forward/backward parity, native F16 parity, ForwardPlans replay, lazy parity, and AMP.
    let _glk = gpu_lock();
    let gpu_ready = folo_gpu::GpuContext::shared()
        .ok()
        .filter(|ctx| ctx.summary().device_type != "Cpu")
        .and_then(|ctx| folo_gpu::init().ok().map(|dev| (ctx, dev)));

    if let Some(py) = onnx_python() {
        let x95 = rand_img_tensor(1, 64, 64, 95);
        let mut cases = Vec::new();
        for (name, mode, exp, opts, xs) in [
            ("edge_o2m_raw", HeadMode::O2m, &e_raw, &raw64, vec![x95.clone()]),
            ("edge_o2m_f16", HeadMode::O2m, &e_f16, &f16_64, vec![x95.clone()]),
            ("edge_o2m_dyn", HeadMode::O2m, &e_dyn, &dec64, vec![rand_img_tensor(2, 64, 96, 96)]),
            ("edge_o2o_raw", HeadMode::O2o, &e_o2o, &raw64, vec![x95.clone()]),
        ] {
            crate::onnx::push_case(&mut cases, &dir, name, exp, opts, &xs, |i, inp| {
                let _g = no_grad();
                crate::onnx::ref_v2(
                    &m.forward_head(inp, mode).unwrap(),
                    opts.decode,
                    opts.max_det,
                    &dir,
                    &format!("{name}-{i}"),
                )
            });
            if opts.half && !opts.decode {
                cases.last_mut().unwrap()["tolerance"] = serde_json::json!(2e-2);
            }
        }
        // Native F16 (GPU when shader_f16, else F16-quantized CPU weights) vs ONNX F16 with active edge_proj.
        let m_f16_gpu = gpu_ready.as_ref().filter(|(ctx, _)| ctx.caps().shader_f16).map(|&(_, dev)| {
            (
                dev,
                FoloV2Model::from_file_for_inference(&ModelFile::open(&f16_path).unwrap(), dev, DType::F16)
                    .unwrap(),
            )
        });
        crate::onnx::push_case(&mut cases, &dir, "edge_o2m_f16_native", &e_f16, &f16_64, &[x95], |i, inp| {
            let _g = no_grad();
            let out = if let Some((dev, ref mg16)) = m_f16_gpu {
                let o = mg16
                    .forward_head(&inp.to_device(dev).unwrap().to_dtype(DType::F16).unwrap(), HeadMode::O2m)
                    .unwrap();
                assert_eq!(o.box_raw.dtype(), DType::F16);
                let host = |t: Tensor| t.to_device(Device::Cpu).unwrap().to_dtype(DType::F32).unwrap();
                folo_vision::model::v2::HeadOutputV2 {
                    box_raw: host(o.box_raw),
                    cls_raw: host(o.cls_raw),
                    iou_raw: o.iou_raw.map(host),
                    ..o
                }
            } else {
                let r = inp.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();
                m_f16_cpu.forward_head(&r, HeadMode::O2m).unwrap()
            };
            crate::onnx::ref_v2(&out, false, f16_64.max_det, &dir, &format!("edge_o2m_f16_native-{i}"))
        });
        cases.last_mut().unwrap()["tolerance"] = serde_json::json!(1e-2);
        cases.last_mut().unwrap()["mean_tolerance"] = serde_json::json!(2e-3);
        crate::onnx::run_onnx_check(&py, &dir, cases);
    }

    let Some((ctx, dev)) = gpu_ready else { return };
    let x_gpu = x.to_device(dev).unwrap();
    let mut mg = m.fused_eval_clone().unwrap();
    mg.to_device(dev).unwrap();
    mg.set_forward_plans(true);
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        m.set_head_mode(mode).unwrap();
        mg.set_head_mode(mode).unwrap();
        let _g = no_grad();
        let c_dense = m.forward(&x).unwrap();
        let g1 = mg.forward(&x_gpu).unwrap();
        let g2 = mg.forward(&x_gpu).unwrap();
        let g3 = mg.forward(&x_gpu).unwrap();
        assert_eq!(f32_host(&g2.box_raw), f32_host(&g3.box_raw), "gpu edge ForwardPlans {mode:?}");
        assert!(max_abs_diff(&f32s(&c_dense.box_raw), &f32_host(&g1.box_raw)) < 2e-3);
        let det_c = c_dense.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert_dets_close(
            &lazy_dets_v2(&mg, &x_gpu, &nms)[0],
            &det_c[0],
            2e-3,
            2e-2,
            &format!("gpu lazy {mode:?}"),
        );
    }
    if ctx.caps().shader_f16 {
        let mut mf_amp = v2_model(cfg, Some(90));
        activate_frontier(&mf_amp, 92, false);
        mf_amp.to_device(dev).unwrap();
        mf_amp.train();
        let o_amp = folo_core::with_autocast(true, || mf_amp.forward(&x_gpu)).unwrap();
        let g_amp =
            mean_sq_f32(&o_amp.box_raw).add(&mean_sq_f32(&o_amp.cls_raw)).unwrap().backward().unwrap();
        for name in ["head.fdr.edge_in.weight", "head.fdr.edge_proj.weight"] {
            let p = mf_amp.named_parameters().into_iter().find(|(n, _)| n == name).unwrap().1;
            let gv = f32_host(g_amp.get(&p).unwrap());
            assert!(
                gv.iter().all(|v| v.is_finite()) && gv.iter().any(|v| v.abs() > 1e-7),
                "AMP grad on {name}"
            );
        }
    }
}
