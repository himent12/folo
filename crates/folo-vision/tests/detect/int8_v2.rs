//! End-to-end tests for FOLO v2 (`folo2-*`) int8 PTQ, selective-`f32` calibration, `.folo` round-trip IO,
//! CPU candidate-first parity, `Predictor`, and `Validator`.

use std::sync::Arc;

use crate::common::{
    assert_dense_eq_lazy_v2, assert_slice_bits_eq, calibrate_v1, calibrate_v2, check_v2_fq_exec, f32s,
    fused_v2, lazy_dets_v2, pool, rand_image, rand_img_tensor, run_cpu_pool, shapes_cfg,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::synthetic::SyntheticDataset;
use folo_data::{Dataset, Split};
use folo_nn::io::{LoadOptions, ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::model::quant::{
    self, Calibration, FakeQuant, Int8Plan, Method, SensitivityPolicy, VERSION_V2,
};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model};
use folo_vision::model::{Detector, FoloModel, HeadMode, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor};
use folo_vision::val::{ValConfig, validate_detector, validate_v2};

#[test]
fn folo2_int8_features_match_fake_quant_across_variants() {
    let (x_cal, x_test) = (rand_img_tensor(1, 64, 64, 11), rand_img_tensor(2, 64, 64, 12));
    for (label, cfg) in [
        ("v2-iso-spd", FoloV2Config::new("n", 4).unwrap()),
        ("v2-conv-stem", FoloV2Config::new("n", 4).unwrap().with_spd_stem(false)),
        ("v2-plus-midtap", FoloV2Config::new("n", 4).unwrap().with_plus(true)),
        ("v2-no-fullpad", FoloV2Config::new("n", 4).unwrap().with_fullpad(false)),
    ] {
        let m = fused_v2(cfg, 101, Some(&x_cal));
        let cal = calibrate_v2(&m, &x_cal, Method::MinMax);
        assert!(cal.version == VERSION_V2 && cal.u8_stem, "{label}");
        check_v2_fq_exec(&m, &x_test, &cal, 1e-2, label);
    }
}

#[test]
fn folo2_int8_rgb0_u8_matches_f32_tensor_bit_for_bit() {
    let img = rand_image(64, 64, 21);
    let (mut rgb0, mut planar) = (vec![0u32; 64 * 64 + 64], vec![0.0f32; 3 * 64 * 64]);
    for p in 0..64 * 64 {
        let [r, g, b] = [img.data[3 * p], img.data[3 * p + 1], img.data[3 * p + 2]];
        rgb0[p] = u32::from_le_bytes([r, g, b, 0]);
        (planar[p], planar[4096 + p], planar[8192 + p]) =
            (f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0);
    }
    let x = Tensor::from_vec(planar, [1, 3, 64, 64]).unwrap();
    for spd_stem in [true, false] {
        let mut m = fused_v2(FoloV2Config::new("n", 4).unwrap().with_spd_stem(spd_stem), 22, Some(&x));
        let cal = calibrate_v2(&m, &x, Method::MinMax);
        let plan = Int8Plan::new(cal.clone());
        m.set_int8(Some(cal)).unwrap();
        let _g = no_grad();
        let (ft, fr) = (
            quant::exec::features_v2(&m, &plan, &x).unwrap(),
            quant::exec::features_v2_rgb0_u8(&m, &plan, &rgb0, 1, 64, 64).unwrap(),
        );
        for l in 0..3 {
            assert_eq!(f32s(&ft[l]), f32s(&fr[l]), "spd_stem={spd_stem} l={l}");
        }
    }
}

#[test]
fn folo2_selective_f32_calibration_and_sensitivity_end_to_end() {
    let (x_cal, x_test) = (rand_img_tensor(1, 64, 64, 31), rand_img_tensor(1, 64, 64, 32));
    let m = fused_v2(FoloV2Config::new("n", 4).unwrap(), 33, Some(&x_cal));
    let cal_raw = calibrate_v2(&m, &x_cal, Method::MinMax);
    assert!(
        quant::analyze_sensitivity_v2(&m, &cal_raw)
            .unwrap()
            .iter()
            .any(|s| s.name == "backbone.hyper.out_proj")
    );

    let policy = SensitivityPolicy {
        max_f32_mac_fraction: 0.15,
        sqnr_threshold_db: 40.0,
        include_p5_head_out: true,
        pair_residual_bottlenecks: true,
    };
    let picked = quant::select_f32_convs_v2(&m, &cal_raw, policy).unwrap();
    assert!(!picked.is_empty());
    let cal_sens = cal_raw.clone().with_sensitivity_f32_v2(&m, policy).unwrap();
    let cal_p5 = cal_raw.with_p5_tail_f32_v2(&m);
    assert!(
        cal_sens.f32_convs == picked
            && cal_p5.f32_convs.iter().any(|n| n == "neck.out5.cv1")
            && cal_p5.f32_convs.iter().any(|n| n == "neck.out5.cv2")
    );
    check_v2_fq_exec(&m, &x_test, &cal_sens, 1e-2, "sensitivity");
    check_v2_fq_exec(&m, &x_test, &cal_p5, 1e-2, "p5_tail");

    let det = Detector::V2(Box::new(m.fused_eval_clone().unwrap()));
    let cal_det = quant::calibrate_detector(&det, || std::iter::once(Ok(x_cal.clone())), Method::MinMax)
        .unwrap()
        .with_sensitivity_f32_detector(&det, policy)
        .unwrap();
    assert_eq!(cal_det.f32_convs, picked);
}

#[test]
fn folo2_int8_fp32_parity_determinism_and_scratch_reuse() {
    let (x_cal, x_test) = (rand_img_tensor(1, 64, 64, 41), rand_img_tensor(1, 64, 64, 42));
    let m_f32 = fused_v2(FoloV2Config::new("n", 4).unwrap(), 43, None);
    let cal = calibrate_v2(&m_f32, &x_cal, Method::MinMax);
    let mut m_q8 = m_f32.fused_eval_clone().unwrap();
    m_q8.set_int8(Some(cal.clone())).unwrap();

    let _g = no_grad();
    let (feats_f32, feats_q8) =
        (m_f32.forward_features(&x_test).unwrap(), m_q8.forward_features(&x_test).unwrap());
    for l in 0..3 {
        let (fv, qv) = (f32s(&feats_f32[l]), f32s(&feats_q8[l]));
        assert_eq!(fv.len(), qv.len());
        let dot: f64 = fv.iter().zip(&qv).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
        let norm = |v: &[f32]| v.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
        assert!(dot / (norm(&fv) * norm(&qv)).max(1e-12) > 0.98, "level {l}");
    }
    let (out_f32, out_q8, out_q8_2) =
        (m_f32.forward(&x_test).unwrap(), m_q8.forward(&x_test).unwrap(), m_q8.forward(&x_test).unwrap());
    assert_eq!(f32s(&out_q8.cls_raw), f32s(&out_q8_2.cls_raw));

    let plan = Int8Plan::new(cal);
    let _ = quant::exec::features_v2(&m_f32, &plan, &x_test).unwrap();
    let _ = quant::exec::features_v2(&m_f32, &plan, &x_test).unwrap();
    assert!(plan.scratch_stats().reuses > 0);

    let (boxes_f32, scores_f32) = out_f32.decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
    let (boxes_q8, scores_q8) = out_q8.decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
    assert!(
        boxes_f32.len() == boxes_q8.len()
            && scores_f32.len() == scores_q8.len()
            && scores_q8.iter().all(|v| v.is_finite())
    );
    let max_score = scores_f32.iter().zip(&scores_q8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let max_box = boxes_f32
        .iter()
        .zip(&boxes_q8)
        .flat_map(|(a, b)| a.to_array().into_iter().zip(b.to_array()))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_score < 0.05 && max_box < 2.0, "score={max_score} box={max_box}");

    let run = |t| {
        run_cpu_pool(t, || {
            quant::exec::features_v2(&m_f32, &plan, &x_test)
                .unwrap()
                .into_iter()
                .map(|t| f32s(&t))
                .collect::<Vec<_>>()
        })
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn folo2_int8_dot_folo_save_load_round_trip() {
    let dir = TestDir::new("folo2-int8-io");
    let x_cal = rand_img_tensor(1, 64, 64, 51);
    let mut m = fused_v2(FoloV2Config::new("n", 4).unwrap(), 52, Some(&x_cal));
    let cal = calibrate_v2(&m, &x_cal, Method::MinMax).with_p5_tail_f32_v2(&m);
    let expected_f32 = cal.f32_convs.clone();
    m.set_int8(Some(cal)).unwrap();

    let path_q8 = dir.join("folo2-int8.folo");
    m.save(&path_q8).unwrap();
    assert!(FoloV2Model::open(&path_q8).unwrap().int8().is_none());

    let loaded = FoloV2Model::open_int8(&path_q8).unwrap();
    let loaded_cal = loaded.int8().expect("int8 attached");
    assert_eq!(loaded_cal.f32_convs, expected_f32);
    let det_loaded = Detector::open_int8(&path_q8).unwrap();
    assert!(det_loaded.is_v2() && det_loaded.int8().is_some());
    assert!(Predictor::open_int8(&path_q8, PredictConfig::default()).unwrap().detector().int8().is_some());
    {
        let _g = no_grad();
        assert_eq!(f32s(&m.forward(&x_cal).unwrap().cls_raw), f32s(&loaded.forward(&x_cal).unwrap().cls_raw));
    }

    let (path_f32, path_f16) = (dir.join("folo2-f32-export.folo"), dir.join("folo2-f16.folo"));
    m.export(&path_f32, folo_nn::io::FloatDType::F32).unwrap();
    assert_eq!(FoloV2Model::open_int8(&path_f32).unwrap().int8().unwrap().f32_convs, expected_f32);
    m.export(&path_f16, folo_nn::io::FloatDType::F16).unwrap();
    assert!(
        Calibration::from_metadata(ModelFile::open(&path_f16).unwrap().metadata()).unwrap().is_none()
            && FoloV2Model::open_int8(&path_f16).is_err()
    );

    let (path_other, path_after) = (dir.join("folo2-other.folo"), dir.join("folo2-after-load.folo"));
    fused_v2(FoloV2Config::new("n", 4).unwrap(), 59, Some(&x_cal)).save(&path_other).unwrap();
    let other_file = ModelFile::open(&path_other).unwrap();
    let strict_inf = LoadOptions::strict(Purpose::Inference);
    let reloaded = FoloV2Model::open_int8(&path_q8).unwrap();
    reloaded.load(&other_file, strict_inf.clone()).unwrap();
    assert!(reloaded.int8().is_none());
    reloaded.save(&path_after).unwrap();
    assert!(Calibration::from_metadata(ModelFile::open(&path_after).unwrap().metadata()).unwrap().is_none());

    let mut cast_v2 = FoloV2Model::open_int8(&path_q8).unwrap();
    assert!(cast_v2.to_dtype(DType::U8).is_err() && cast_v2.int8().is_some());
    cast_v2.to_dtype(DType::F16).unwrap();
    assert!(cast_v2.int8().is_none());
    cast_v2.to_dtype(DType::F32).unwrap();
    assert!(cast_v2.int8().is_none());

    {
        use folo_nn::Module;
        let mut trait_v2 = FoloV2Model::open_int8(&path_q8).unwrap();
        Module::to_dtype(&mut trait_v2, DType::F16).unwrap();
        assert!(trait_v2.int8().is_none());
        Module::to_dtype(&mut trait_v2, DType::F32).unwrap();
        assert!(trait_v2.int8().is_none());
        let direct_v2 = FoloV2Model::open_int8(&path_q8).unwrap();
        other_file.load(&direct_v2, &strict_inf).unwrap();
        assert!(direct_v2.int8().is_none());
    }

    let mut v1 = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(53)).unwrap();
    v1.fuse().unwrap();
    v1.set_int8(Some(calibrate_v1(&v1, &x_cal, Method::MinMax))).unwrap();
    assert!(v1.to_dtype(DType::U8).is_err() && v1.int8().is_some());
    let v1_clone = v1.fused_eval_clone().unwrap();
    let mut v1_other = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(54)).unwrap();
    v1_other.fuse().unwrap();
    let (p_v1_other, p_v1_after) = (dir.join("folo-v1-other.folo"), dir.join("folo-v1-after.folo"));
    v1_other.save(&p_v1_other).unwrap();
    v1.load(&ModelFile::open(&p_v1_other).unwrap(), strict_inf).unwrap();
    assert!(v1.int8().is_none() && v1_clone.int8().is_some());
    v1.save(&p_v1_after).unwrap();
    assert!(Calibration::from_metadata(ModelFile::open(&p_v1_after).unwrap().metadata()).unwrap().is_none());

    let mut tampered = m.fused_eval_clone().unwrap();
    let shifted = tampered.backbone.stem.conv.conv.weight.add_scalar(0.5).unwrap();
    tampered.backbone.stem.conv.conv.weight.copy_from(&shifted).unwrap();
    assert!(tampered.set_int8(Some(loaded_cal.clone())).unwrap_err().to_string().contains("other weights"));
}

#[test]
fn folo2_candidate_first_matches_dense_bit_for_bit_o2m_and_o2o() {
    let (x_cal, x_test) = (rand_img_tensor(1, 64, 64, 61), rand_img_tensor(2, 64, 64, 62));
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let mut m = fused_v2(FoloV2Config::new("n", 4).unwrap().with_head(mode), 63, Some(&x_cal));
        m.set_int8(Some(calibrate_v2(&m, &x_cal, Method::MinMax))).unwrap();
        m.set_head_mode(mode).unwrap();
        for conf in [0.25f32, 0.001f32] {
            let nms = NmsConfig { conf, ..NmsConfig::default() };
            assert!(m.candidates_first_applies(Device::Cpu, &nms));
            assert_dense_eq_lazy_v2(&m, &x_test, &nms, &format!("mode={mode:?} conf={conf}"));
        }
    }
    let m_iou = fused_v2(FoloV2Config::new("n", 4).unwrap().with_iou_head(true), 64, Some(&x_cal));
    assert!(m_iou.candidates_first_applies(Device::Cpu, &NmsConfig::default()));
    assert_dense_eq_lazy_v2(&m_iou, &x_test, &NmsConfig { conf: 0.25, ..NmsConfig::default() }, "iou_head");
}

#[test]
fn folo2_int8_predictor_and_validator_end_to_end() {
    let x_cal = rand_img_tensor(1, 64, 64, 71);
    let imgs = [rand_image(96, 64, 72), rand_image(96, 64, 73), rand_image(64, 64, 74)];
    for cfg in [
        FoloV2Config::new("n", 3).unwrap(),
        FoloV2Config::new("n", 3).unwrap().with_head(HeadMode::O2o),
        FoloV2Config::new("n", 3).unwrap().with_iou_head(true),
    ] {
        let mut m = fused_v2(cfg, 75, Some(&x_cal));
        m.set_int8(Some(calibrate_v2(&m, &x_cal, Method::MinMax))).unwrap();
        let pcfg = PredictConfig { imgsz: 64, conf: 0.25, rect: true, ..Default::default() };
        let p = Predictor::new_v2(m.fused_eval_clone().unwrap(), pcfg).unwrap();
        let single = p.predict(&imgs[0]).unwrap();
        assert_eq!(
            (single.width, single.height, p.predict_batch(&imgs).unwrap().len()),
            (96, 64, imgs.len())
        );
    }

    let ds: Arc<dyn Dataset> = Arc::new(
        SyntheticDataset::new(shapes_cfg(3, 3, 64, 76, &["circle", "square", "triangle"]), Split::Val)
            .unwrap(),
    );
    let mut m_val = fused_v2(FoloV2Config::new("n", 3).unwrap(), 77, Some(&x_cal));
    m_val.set_int8(Some(calibrate_v2(&m_val, &x_cal, Method::MinMax))).unwrap();
    let mut vcfg = ValConfig::new(64, 2);
    vcfg.nms.conf = 0.25;
    let r1 = validate_v2(&m_val, Arc::clone(&ds), &vcfg).unwrap();
    let r2 = validate_detector(&Detector::V2(Box::new(m_val)), ds, &vcfg).unwrap();
    assert!(
        r1.report.per_class.len() == 3 && r1.report.map50.is_finite() && r1.report.map50 == r2.report.map50
    );
}

#[test]
fn folo2_candidate_first_f2x2_tile_patch_matches_dense_with_poison() {
    folo_core::cpu::poison_uninit(true);
    let m = fused_v2(FoloV2Config::new("l", 2).unwrap(), 81, None);
    {
        let _g = no_grad();
        for lv in &m.head.levels {
            lv.cls_branch.out.weight.copy_from(&Tensor::zeros(lv.cls_branch.out.weight.dims())).unwrap();
            if let Some(b) = &lv.cls_branch.out.bias {
                b.copy_from(&Tensor::full(b.dims(), -20.0)).unwrap();
            }
        }
        let p5 = &m.head.levels[2];
        let mut w_cls = vec![0.0f32; p5.cls_branch.out.weight.numel()];
        w_cls[0] = 10.0;
        p5.cls_branch
            .out
            .weight
            .copy_from(&Tensor::from_vec(w_cls, p5.cls_branch.out.weight.dims()).unwrap())
            .unwrap();
        p5.cls_branch
            .out
            .bias
            .as_ref()
            .unwrap()
            .copy_from(&Tensor::from_vec(vec![0.0, -20.0], [2]).unwrap())
            .unwrap();
    }

    let (mut img_buf, mut rng) = (vec![0.0f32; 3 * 640 * 640], Rng::seed(82));
    for c in 0..3 {
        for y in 272..368 {
            for x0 in 272..368 {
                img_buf[c * 640 * 640 + y * 640 + x0] = rng.uniform(0.5, 2.0);
            }
        }
    }
    let x = Tensor::from_vec(img_buf, [1, 3, 640, 640]).unwrap();
    let _g = no_grad();
    let dense_out = m.forward(&x).unwrap();
    let (_, scores) = dense_out.decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
    let p5_offset = 80 * 80 + 40 * 40;
    let mut p5_cls0: Vec<f32> = scores[p5_offset * 2..].as_chunks::<2>().0.iter().map(|c| c[0]).collect();
    p5_cls0.sort_by(|a, b| b.total_cmp(a));
    assert!(p5_cls0[0] > p5_cls0[1]);
    let nms = NmsConfig { conf: 0.5 * (p5_cls0[0] + p5_cls0[1]), ..NmsConfig::default() };
    let dense = dense_out.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let cands = m.predict_candidates(&x, &nms).unwrap();
    assert!(cands[0].cands.len() == 1 && cands[0].cands.iter().all(|c| (c.anchor as usize) >= p5_offset));
    assert_eq!(dense, lazy_dets_v2(&m, &x, &nms));
}

#[test]
fn hypercontext_ffn_residual_bias_cancellation_matches_reference() {
    use folo_vision::model::blocks::{Fuse, Init};
    use folo_vision::model::v2::HyperContext;
    let mut hc = HyperContext::new(4, 2, &mut Init::new(&mut Rng::seed(91)));
    hc.fuse_().unwrap();
    let (cg, m_edges, c_av) = (hc.ffn1.weight.dims()[0], hc.m_edges, hc.av_proj.conv.config().out_channels);
    assert_eq!(c_av, m_edges + cg);
    {
        let _g = no_grad();
        hc.av_proj.conv.weight.copy_from(&Tensor::zeros([c_av, 4, 1, 1])).unwrap();
        let mut av_b = vec![0.0f32; c_av];
        av_b[m_edges..].fill(1.0);
        hc.av_proj.conv.bias.as_ref().unwrap().copy_from(&Tensor::from_vec(av_b, [c_av]).unwrap()).unwrap();
        hc.ffn1.weight.copy_from(&Tensor::zeros([cg, cg])).unwrap();
        let s1 = folo_core::cpu::silu(1.0f32);
        let w_val = 16_777_216.0f32 / s1;
        hc.ffn1.bias.as_ref().unwrap().copy_from(&Tensor::full([cg], 1.0)).unwrap();
        let mut w2 = vec![0.0f32; cg * cg];
        for c in 0..cg {
            w2[c * cg] = w_val;
        }
        hc.ffn2.weight.copy_from(&Tensor::from_vec(w2, [cg, cg]).unwrap()).unwrap();
        hc.ffn2.bias.as_ref().unwrap().copy_from(&Tensor::full([cg], -(s1 * w_val))).unwrap();
    }
    let x = Tensor::zeros([1, 4, 2, 2]);
    let rv = f32s(&hc.forward_with_scene(&x).unwrap().1);
    let fv = {
        let _g = no_grad();
        f32s(&hc.forward_with_scene(&x).unwrap().1)
    };
    assert!(rv == fv && fv.iter().all(|&v| (v - 1.0).abs() < 1e-3), "{fv:?}");
}

#[test]
fn fullpad_gate_fused_dequant_and_hyper_c4_parity() {
    use folo_vision::model::blocks::Init;
    use folo_vision::model::v2::FullPadGate;
    use rayon::prelude::*;

    let (x_cal, x_test) = (rand_img_tensor(1, 64, 96, 93), rand_img_tensor(2, 64, 96, 94));
    let m = fused_v2(FoloV2Config::new("n", 4).unwrap().with_fullpad(true), 95, Some(&x_cal));
    {
        let (_g, mut wrng) = (no_grad(), Rng::seed(96));
        for gate in [m.neck.pad_p3.as_ref(), m.neck.pad_p4.as_ref()].into_iter().flatten() {
            gate.proj
                .weight
                .copy_from(&Tensor::rand_uniform(gate.proj.weight.dims(), -0.6, 0.6, &mut wrng))
                .unwrap();
            if let Some(b) = &gate.proj.bias {
                b.copy_from(&Tensor::rand_uniform(b.dims(), -0.4, 0.4, &mut wrng)).unwrap();
            }
        }
    }

    let check_gate = |g: &FullPadGate, f: &Tensor, s: &Tensor, tag: &str| {
        let r = f32s(&g.forward(f, s).unwrap());
        let fast = {
            let _ng = no_grad();
            f32s(&g.forward(f, s).unwrap())
        };
        assert_eq!(r.len(), fast.len(), "{tag}");
        assert!(r.iter().zip(&fast).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) < 1e-5, "{tag}");
    };
    let gate = m.neck.pad_p3.as_ref().unwrap();
    let f_g = Tensor::rand_uniform([2, gate.proj.weight.dims()[0], 8, 12], -2.0, 2.0, &mut Rng::seed(97));
    let s_g = Tensor::rand_uniform([2, gate.proj.weight.dims()[1]], -1.5, 1.5, &mut Rng::seed(98));
    check_gate(gate, &f_g, &s_g, "FullPadGate");
    let mut aliased = FullPadGate::new(4, 4, &mut Init::new(&mut Rng::seed(101))).unwrap();
    aliased.proj.bias = Some(aliased.proj.weight.reshape([16]).unwrap().narrow(0, 0, 4).unwrap());
    check_gate(
        &aliased,
        &Tensor::rand_uniform([1, 4, 2, 2], -1., 1., &mut Rng::seed(99)),
        &Tensor::rand_uniform([1, 4], -1., 1., &mut Rng::seed(100)),
        "aliased FullPadGate",
    );

    let cal_pure = calibrate_v2(&m, &x_cal, Method::MinMax);
    let mut cal_mixed = cal_pure.clone();
    cal_mixed.f32_convs.push("backbone.hyper.out_proj".into());
    let _g = no_grad();
    for (label, cal) in [("pure_int8", &cal_pure), ("hyper_out_proj_f32", &cal_mixed)] {
        let plan = Int8Plan::new(cal.clone());
        let fq_feats = FakeQuant::new(cal).features_v2(&m, &x_test).unwrap();
        let (q1, q4) = (
            run_cpu_pool(1, || quant::exec::features_v2(&m, &plan, &x_test).unwrap()),
            run_cpu_pool(4, || quant::exec::features_v2(&m, &plan, &x_test).unwrap()),
        );
        for l in 0..3 {
            let (v_fq, v1, v4) = (f32s(&fq_feats[l]), f32s(&q1[l]), f32s(&q4[l]));
            assert_slice_bits_eq(&v1, &v4, &format!("{label} l={l}"));
            assert_eq!(v_fq.len(), v4.len());
            let max_abs = v_fq.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
            let max_diff = v_fq.iter().zip(&v4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < max_abs * 0.08 + 1e-2, "{label} l={l}");
        }
    }

    let hc = &m.backbone.hyper;
    let x_hc = Tensor::rand_uniform(
        [1, hc.av_proj.conv.config().in_channels, 16, 16],
        -1.0,
        1.0,
        &mut Rng::seed(102),
    );
    let (want_y, want_g) = {
        let _g = no_grad();
        let (y, g) = hc.forward_with_scene(&x_hc).unwrap();
        (f32s(&y), f32s(&g))
    };
    let par_res: Vec<_> = pool(2).install(|| {
        (0..16)
            .into_par_iter()
            .map(|_| {
                let _g = no_grad();
                let (y, g) = hc.forward_with_scene(&x_hc).unwrap();
                (f32s(&y), f32s(&g))
            })
            .collect()
    });
    for (gy, gg) in &par_res {
        assert_slice_bits_eq(gy, &want_y, "concurrent HyperContext y");
        assert_slice_bits_eq(gg, &want_g, "concurrent HyperContext g_scene");
    }
}

#[test]
fn int8_v2_iou_head_predictor_honours_nondefault_iou_alpha() {
    use folo_data::Image;
    use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
    use folo_vision::predict::{PredictConfig, Predictor};

    let make = || {
        let mut cfg = FoloV2Config::new("n", 3).unwrap();
        cfg.iou_head = true;
        let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(202)).unwrap();
        m.fuse().unwrap();
        {
            let _g = no_grad();
            let p5 = &mut m.head.levels[2];
            p5.cls_branch
                .out
                .bias
                .as_ref()
                .unwrap()
                .copy_from(&Tensor::from_vec(vec![2.0, -4.0, -4.0], [3]).unwrap())
                .unwrap();
            p5.box_branch
                .iou_out
                .as_ref()
                .unwrap()
                .bias
                .as_ref()
                .unwrap()
                .copy_from(&Tensor::from_vec(vec![-3.0], [1]).unwrap())
                .unwrap();
        }
        m
    };
    let mut m_dense = make();
    let cal_img = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(203));
    let cal = calibrate_v2(&m_dense, &cal_img, Method::MinMax);
    m_dense.set_int8(Some(cal.clone())).unwrap();
    let mut m_pred = make();
    m_pred.set_int8(Some(cal)).unwrap();
    let img = Image { width: 64, height: 64, data: vec![128u8; 64 * 64 * 3] };

    let mut pred = Predictor::new_v2(
        m_pred,
        PredictConfig { imgsz: 64, conf: 0.01, rect: false, ..PredictConfig::default() },
    )
    .unwrap();
    let batch = pred.prepare(std::slice::from_ref(&img), false).unwrap();
    let dense_out = m_dense.forward(&batch.input).unwrap();
    let mut scores_by_alpha = Vec::new();
    for alpha in [0.0f32, 0.5, 1.0] {
        pred.set_config(PredictConfig {
            imgsz: 64,
            conf: 0.01,
            rect: false,
            iou_alpha: alpha,
            ..PredictConfig::default()
        })
        .unwrap();
        let got = pred.predict(&img).unwrap();
        let want = dense_out
            .detections(&NmsConfig { conf: 0.01, ..NmsConfig::default() }, alpha)
            .unwrap()
            .pop()
            .unwrap();
        assert!(!got.detections.is_empty(), "alpha={alpha} should yield detections");
        assert_eq!(got.detections.len(), want.len(), "int8 rgb0 iou_alpha={alpha} count");
        for (g, w) in got.detections.iter().zip(&want) {
            assert_eq!(g.class, w.class);
            assert!((g.score - w.score).abs() < 1e-3, "alpha={alpha}: {} vs {}", g.score, w.score);
        }
        scores_by_alpha.push(got.detections[0].score);
    }
    assert!(
        (scores_by_alpha[0] - scores_by_alpha[1]).abs() > 0.05
            && (scores_by_alpha[1] - scores_by_alpha[2]).abs() > 0.05,
        "alpha 0.0 / 0.5 / 1.0 must produce distinct fused scores, got {scores_by_alpha:?}"
    );
}
