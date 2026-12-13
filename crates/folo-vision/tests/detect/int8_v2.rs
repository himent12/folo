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
use folo_data::{Dataset, Image, Split};
use folo_nn::io::{LoadOptions, ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::model::quant::{
    self, Calibration, FakeQuant, Int8Plan, Method, SensitivityPolicy, VERSION_V2,
};
use folo_vision::model::v2::{
    DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model, FullPadGate, HyperContext,
};
use folo_vision::model::{Detector, FoloModel, HeadMode, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor};
use folo_vision::val::{ValConfig, validate_detector, validate_v2};

#[test]
fn folo2_int8_variants_rgb0_sensitivity_and_fp32_parity() {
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

    // rgb0 u8 matches f32 tensor bit-for-bit (both spd_stem true/false)
    let img = rand_image(64, 64, 21);
    let (mut rgb0, mut planar) = (vec![0u32; 64 * 64 + 64], vec![0.0f32; 3 * 64 * 64]);
    for p in 0..4096 {
        let [r, g, b] = [img.data[3 * p], img.data[3 * p + 1], img.data[3 * p + 2]];
        rgb0[p] = u32::from_le_bytes([r, g, b, 0]);
        (planar[p], planar[4096 + p], planar[8192 + p]) =
            (f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0);
    }
    let x_u8 = Tensor::from_vec(planar, [1, 3, 64, 64]).unwrap();
    for spd_stem in [true, false] {
        let m = fused_v2(FoloV2Config::new("n", 4).unwrap().with_spd_stem(spd_stem), 22, Some(&x_u8));
        let plan = Int8Plan::new(calibrate_v2(&m, &x_u8, Method::MinMax));
        let _g = no_grad();
        let (ft, fr) = (
            quant::exec::features_v2(&m, &plan, &x_u8).unwrap(),
            quant::exec::features_v2_rgb0_u8(&m, &plan, &rgb0, 1, 64, 64).unwrap(),
        );
        (0..3).for_each(|l| assert_eq!(f32s(&ft[l]), f32s(&fr[l]), "spd={spd_stem} l={l}"));
    }

    // Selective f32 sensitivity + Detector wrapper + FP32 cosine parity + thread determinism + scratch reuse
    let m = fused_v2(FoloV2Config::new("n", 4).unwrap(), 43, None);
    let cal = calibrate_v2(&m, &x_cal, Method::MinMax);
    assert!(
        quant::analyze_sensitivity_v2(&m, &cal).unwrap().iter().any(|s| s.name == "backbone.hyper.out_proj")
    );
    let policy = SensitivityPolicy {
        max_f32_mac_fraction: 0.15,
        sqnr_threshold_db: 40.0,
        include_p5_head_out: true,
        pair_residual_bottlenecks: true,
    };
    let picked = quant::select_f32_convs_v2(&m, &cal, policy).unwrap();
    let cal_sens = cal.clone().with_sensitivity_f32_v2(&m, policy).unwrap();
    let cal_p5 = cal.clone().with_p5_tail_f32_v2(&m);
    assert!(
        !picked.is_empty()
            && cal_sens.f32_convs == picked
            && cal_p5.f32_convs.contains(&"neck.out5.cv1".into())
    );
    check_v2_fq_exec(&m, &x_test, &cal_sens, 1e-2, "sensitivity");
    check_v2_fq_exec(&m, &x_test, &cal_p5, 1e-2, "p5_tail");
    let det = Detector::V2(Box::new(m.fused_eval_clone().unwrap()));
    assert_eq!(
        quant::calibrate_detector(&det, || std::iter::once(Ok(x_cal.clone())), Method::MinMax)
            .unwrap()
            .with_sensitivity_f32_detector(&det, policy)
            .unwrap()
            .f32_convs,
        picked
    );

    let mut m_q8 = m.fused_eval_clone().unwrap();
    m_q8.set_int8(Some(cal.clone())).unwrap();
    let _g = no_grad();
    let (f32_f, q8_f) = (m.forward_features(&x_test).unwrap(), m_q8.forward_features(&x_test).unwrap());
    for l in 0..3 {
        let (fv, qv) = (f32s(&f32_f[l]), f32s(&q8_f[l]));
        let dot: f64 = fv.iter().zip(&qv).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
        let norm = |v: &[f32]| v.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
        assert!(dot / (norm(&fv) * norm(&qv)).max(1e-12) > 0.98, "level {l}");
    }
    let (out_f32, out_q8) = (m.forward(&x_test).unwrap(), m_q8.forward(&x_test).unwrap());
    let (bf, sf) = out_f32.decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
    let (bq, sq) = out_q8.decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
    assert!(sf.iter().zip(&sq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 0.05);
    assert!(
        bf.iter()
            .zip(&bq)
            .flat_map(|(a, b)| a.to_array().into_iter().zip(b.to_array()))
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
            < 2.0
    );
    let plan = Int8Plan::new(cal);
    let run_t = |t| {
        run_cpu_pool(t, || {
            quant::exec::features_v2(&m, &plan, &x_test)
                .unwrap()
                .into_iter()
                .map(|t| f32s(&t))
                .collect::<Vec<_>>()
        })
    };
    assert_eq!(run_t(1), run_t(4));
    assert!(plan.scratch_stats().reuses > 0);
}

#[test]
fn folo2_int8_dot_folo_io_invalidation_predictor_and_validator() {
    let dir = TestDir::new("folo2-int8-io");
    let x_cal = rand_img_tensor(1, 64, 64, 51);
    let mut m = fused_v2(FoloV2Config::new("n", 4).unwrap(), 52, Some(&x_cal));
    let cal = calibrate_v2(&m, &x_cal, Method::MinMax).with_p5_tail_f32_v2(&m);
    let expected_f32 = cal.f32_convs.clone();
    m.set_int8(Some(cal)).unwrap();

    let (path_q8, path_f32, path_f16) = (dir.join("q8.folo"), dir.join("f32.folo"), dir.join("f16.folo"));
    m.save(&path_q8).unwrap();
    m.export(&path_f32, folo_nn::io::FloatDType::F32).unwrap();
    m.export(&path_f16, folo_nn::io::FloatDType::F16).unwrap();
    assert!(FoloV2Model::open(&path_q8).unwrap().int8().is_none());
    let loaded = FoloV2Model::open_int8(&path_q8).unwrap();
    assert_eq!(loaded.int8().unwrap().f32_convs, expected_f32);
    assert_eq!(FoloV2Model::open_int8(&path_f32).unwrap().int8().unwrap().f32_convs, expected_f32);
    assert!(
        Detector::open_int8(&path_q8).unwrap().is_v2()
            && Predictor::open_int8(&path_q8, PredictConfig::default()).unwrap().detector().int8().is_some()
    );
    assert!(
        Calibration::from_metadata(ModelFile::open(&path_f16).unwrap().metadata()).unwrap().is_none()
            && FoloV2Model::open_int8(&path_f16).is_err()
    );
    {
        let _g = no_grad();
        assert_eq!(f32s(&m.forward(&x_cal).unwrap().cls_raw), f32s(&loaded.forward(&x_cal).unwrap().cls_raw));
    }

    // Loading other weights or changing dtype clears int8 on both v2 and v1; tampered weights reject old calibration
    let path_other = dir.join("other.folo");
    fused_v2(FoloV2Config::new("n", 4).unwrap(), 59, Some(&x_cal)).save(&path_other).unwrap();
    let strict = LoadOptions::strict(Purpose::Inference);
    let reloaded = FoloV2Model::open_int8(&path_q8).unwrap();
    reloaded.load(&ModelFile::open(&path_other).unwrap(), strict.clone()).unwrap();
    assert!(reloaded.int8().is_none());
    let direct_v2 = FoloV2Model::open_int8(&path_q8).unwrap();
    ModelFile::open(&path_other).unwrap().load(&direct_v2, &strict).unwrap();
    assert!(direct_v2.int8().is_none());
    let mut cast = FoloV2Model::open_int8(&path_q8).unwrap();
    assert!(cast.to_dtype(DType::U8).is_err() && cast.int8().is_some());
    folo_nn::Module::to_dtype(&mut cast, DType::F16).unwrap();
    assert!(cast.int8().is_none());

    let mut v1 = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(53)).unwrap();
    v1.fuse().unwrap();
    v1.set_int8(Some(calibrate_v1(&v1, &x_cal, Method::MinMax))).unwrap();
    let v1_clone = v1.fused_eval_clone().unwrap();
    let p_v1 = dir.join("v1_other.folo");
    let mut v1_other = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(54)).unwrap();
    v1_other.fuse().unwrap();
    v1_other.save(&p_v1).unwrap();
    v1.load(&ModelFile::open(&p_v1).unwrap(), strict).unwrap();
    assert!(v1.int8().is_none() && v1_clone.int8().is_some());

    let mut tampered = m.fused_eval_clone().unwrap();
    let shifted = tampered.backbone.stem.conv.conv.weight.add_scalar(0.5).unwrap();
    tampered.backbone.stem.conv.conv.weight.copy_from(&shifted).unwrap();
    assert!(
        tampered
            .set_int8(Some(loaded.int8().unwrap().clone()))
            .unwrap_err()
            .to_string()
            .contains("other weights")
    );

    // Validator parity for int8 v2
    let ds: Arc<dyn Dataset> = Arc::new(
        SyntheticDataset::new(shapes_cfg(3, 3, 64, 76, &["circle", "square", "triangle"]), Split::Val)
            .unwrap(),
    );
    let mut mv = fused_v2(FoloV2Config::new("n", 3).unwrap(), 77, Some(&x_cal));
    mv.set_int8(Some(calibrate_v2(&mv, &x_cal, Method::MinMax))).unwrap();
    let mut vcfg = ValConfig::new(64, 2);
    vcfg.nms.conf = 0.25;
    let r1 = validate_v2(&mv, Arc::clone(&ds), &vcfg).unwrap();
    let r2 = validate_detector(&Detector::V2(Box::new(mv)), ds, &vcfg).unwrap();
    assert!(
        r1.report.per_class.len() == 3 && r1.report.map50.is_finite() && r1.report.map50 == r2.report.map50
    );
}

#[test]
fn folo2_candidate_first_tile_patch_and_int8_iou_alpha_parity() {
    let (x_cal, x_test) = (rand_img_tensor(1, 64, 64, 61), rand_img_tensor(2, 64, 64, 62));
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let mut m = fused_v2(FoloV2Config::new("n", 4).unwrap().with_head(mode), 63, Some(&x_cal));
        m.set_int8(Some(calibrate_v2(&m, &x_cal, Method::MinMax))).unwrap();
        for conf in [0.25f32, 0.001f32] {
            let nms = NmsConfig { conf, ..Default::default() };
            assert!(m.candidates_first_applies(Device::Cpu, &nms));
            assert_dense_eq_lazy_v2(&m, &x_test, &nms, &format!("{mode:?} conf={conf}"));
        }
    }

    // F(2x2) tile patch with uninit poison
    folo_core::cpu::poison_uninit(true);
    let ml = fused_v2(FoloV2Config::new("l", 2).unwrap(), 81, None);
    {
        let _g = no_grad();
        for lv in &ml.head.levels {
            lv.cls_branch.out.weight.copy_from(&Tensor::zeros(lv.cls_branch.out.weight.dims())).unwrap();
            if let Some(b) = &lv.cls_branch.out.bias {
                b.copy_from(&Tensor::full(b.dims(), -20.0)).unwrap();
            }
        }
        let p5 = &ml.head.levels[2];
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
    let (mut buf, mut rng) = (vec![0.0f32; 3 * 640 * 640], Rng::seed(82));
    for c in 0..3 {
        for y in 272..368 {
            for x0 in 272..368 {
                buf[c * 409600 + y * 640 + x0] = rng.uniform(0.5, 2.0);
            }
        }
    }
    let x640 = Tensor::from_vec(buf, [1, 3, 640, 640]).unwrap();
    let _g = no_grad();
    let dense_out = ml.forward(&x640).unwrap();
    let (_, scores) = dense_out.decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
    let p5_off = 80 * 80 + 40 * 40;
    let mut p5_s: Vec<f32> = scores[p5_off * 2..].as_chunks::<2>().0.iter().map(|c| c[0]).collect();
    p5_s.sort_by(|a, b| b.total_cmp(a));
    let nms_p5 = NmsConfig { conf: 0.5 * (p5_s[0] + p5_s[1]), ..Default::default() };
    let cands = ml.predict_candidates(&x640, &nms_p5).unwrap();
    assert!(cands[0].cands.len() == 1 && (cands[0].cands[0].anchor as usize) >= p5_off);
    assert_eq!(
        dense_out.detections(&nms_p5, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
        lazy_dets_v2(&ml, &x640, &nms_p5)
    );

    // int8 v2 iou_head honours non-default iou_alpha
    let make_iou = || {
        let mut m = FoloV2Model::with_rng(
            FoloV2Config::new("n", 3).unwrap().with_iou_head(true),
            &mut Rng::seed(202),
        )
        .unwrap();
        m.fuse().unwrap();
        let p5 = &m.head.levels[2];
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
        m
    };
    let mut m_dense = make_iou();
    let cal_iou = calibrate_v2(&m_dense, &rand_img_tensor(1, 64, 64, 203), Method::MinMax);
    m_dense.set_int8(Some(cal_iou.clone())).unwrap();
    let mut m_pred = make_iou();
    m_pred.set_int8(Some(cal_iou)).unwrap();
    let img = Image { width: 64, height: 64, data: vec![128u8; 64 * 64 * 3] };
    let mut pred =
        Predictor::new_v2(m_pred, PredictConfig { imgsz: 64, conf: 0.01, rect: false, ..Default::default() })
            .unwrap();
    let batch = pred.prepare(std::slice::from_ref(&img), false).unwrap();
    let d_out = m_dense.forward(&batch.input).unwrap();
    let mut s_alpha = Vec::new();
    for alpha in [0.0f32, 0.5, 0.9] {
        pred.set_config(PredictConfig {
            imgsz: 64,
            conf: 0.01,
            rect: false,
            iou_alpha: alpha,
            ..Default::default()
        })
        .unwrap();
        let got = pred.predict(&img).unwrap().detections;
        let want =
            d_out.detections(&NmsConfig { conf: 0.01, ..Default::default() }, alpha).unwrap().pop().unwrap();
        assert!(!got.is_empty() && got.len() == want.len());
        assert!(got.iter().zip(&want).all(|(g, w)| g.class == w.class && (g.score - w.score).abs() < 1e-3));
        s_alpha.push(got[0].score);
    }
    assert!((s_alpha[0] - s_alpha[1]).abs() > 0.05 && (s_alpha[1] - s_alpha[2]).abs() > 0.05);
}

#[test]
fn hypercontext_and_fullpad_gate_fused_cpu_parity_and_concurrency() {
    use folo_vision::model::blocks::{Fuse, Init};
    use rayon::prelude::*;

    // HyperContext FFN residual bias cancellation regression
    let mut hc = HyperContext::new(4, 2, &mut Init::new(&mut Rng::seed(91)));
    hc.fuse_().unwrap();
    let (cg, m_edges, c_av) = (hc.ffn1.weight.dims()[0], hc.m_edges, hc.av_proj.conv.config().out_channels);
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
        (0..cg).for_each(|c| w2[c * cg] = w_val);
        hc.ffn2.weight.copy_from(&Tensor::from_vec(w2, [cg, cg]).unwrap()).unwrap();
        hc.ffn2.bias.as_ref().unwrap().copy_from(&Tensor::full([cg], -(s1 * w_val))).unwrap();
    }
    let xz = Tensor::zeros([1, 4, 2, 2]);
    let (rv, fv) = (f32s(&hc.forward_with_scene(&xz).unwrap().1), {
        let _g = no_grad();
        f32s(&hc.forward_with_scene(&xz).unwrap().1)
    });
    assert!(rv == fv && fv.iter().all(|&v| (v - 1.0).abs() < 1e-3));

    // FullPadGate fused + aliased bias + HyperContext C4 int8/mixed parity & concurrency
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
    let check_gate = |g: &FullPadGate, f: &Tensor, s: &Tensor| {
        let r = f32s(&g.forward(f, s).unwrap());
        let fast = {
            let _ng = no_grad();
            f32s(&g.forward(f, s).unwrap())
        };
        assert!(r.iter().zip(&fast).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < 1e-5);
    };
    let gate = m.neck.pad_p3.as_ref().unwrap();
    check_gate(
        gate,
        &Tensor::rand_uniform([2, gate.proj.weight.dims()[0], 8, 12], -2., 2., &mut Rng::seed(97)),
        &Tensor::rand_uniform([2, gate.proj.weight.dims()[1]], -1.5, 1.5, &mut Rng::seed(98)),
    );
    let mut aliased = FullPadGate::new(4, 4, &mut Init::new(&mut Rng::seed(101))).unwrap();
    aliased.proj.bias = Some(aliased.proj.weight.reshape([16]).unwrap().narrow(0, 0, 4).unwrap());
    check_gate(
        &aliased,
        &Tensor::rand_uniform([1, 4, 2, 2], -1., 1., &mut Rng::seed(99)),
        &Tensor::rand_uniform([1, 4], -1., 1., &mut Rng::seed(100)),
    );

    let cal_pure = calibrate_v2(&m, &x_cal, Method::MinMax);
    let mut cal_mixed = cal_pure.clone();
    cal_mixed.f32_convs.push("backbone.hyper.out_proj".into());
    let _g = no_grad();
    for (label, cal) in [("pure", &cal_pure), ("hyper_f32", &cal_mixed)] {
        let plan = Int8Plan::new(cal.clone());
        let fq = FakeQuant::new(cal).features_v2(&m, &x_test).unwrap();
        let (q1, q4) = (
            run_cpu_pool(1, || quant::exec::features_v2(&m, &plan, &x_test).unwrap()),
            run_cpu_pool(4, || quant::exec::features_v2(&m, &plan, &x_test).unwrap()),
        );
        for l in 0..3 {
            let (vf, v1, v4) = (f32s(&fq[l]), f32s(&q1[l]), f32s(&q4[l]));
            assert_slice_bits_eq(&v1, &v4, label);
            let max_abs = vf.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
            assert!(
                vf.iter().zip(&v4).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) < max_abs * 0.08 + 1e-2
            );
        }
    }
    let mhc = &m.backbone.hyper;
    let x_hc = Tensor::rand_uniform(
        [1, mhc.av_proj.conv.config().in_channels, 16, 16],
        -1.,
        1.,
        &mut Rng::seed(102),
    );
    let (wy, wg) = {
        let (y, g) = mhc.forward_with_scene(&x_hc).unwrap();
        (f32s(&y), f32s(&g))
    };
    let par: Vec<_> = pool(2).install(|| {
        (0..8)
            .into_par_iter()
            .map(|_| {
                let _g = no_grad();
                let (y, g) = mhc.forward_with_scene(&x_hc).unwrap();
                (f32s(&y), f32s(&g))
            })
            .collect()
    });
    for (gy, gg) in &par {
        assert_slice_bits_eq(gy, &wy, "hc y");
        assert_slice_bits_eq(gg, &wg, "hc g");
    }
}
