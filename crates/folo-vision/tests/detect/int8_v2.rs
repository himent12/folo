//! End-to-end tests for FOLO v2 (`folo2-*`) int8 PTQ, selective-`f32` calibration, `.folo` IO,
//! CPU candidate-first parity, `Predictor`, `Validator`, HyperContext, and FullPadGate.

use std::sync::Arc;

use crate::common::{
    assert_dense_eq_lazy_v2, assert_slice_bits_eq, calibrate_v2, check_v2_fq_exec, f32s, fused_v2,
    lazy_dets_v2, pool, rand_image, rand_img_tensor, run_cpu_pool, shapes_cfg,
};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::synthetic::SyntheticDataset;
use folo_data::{Dataset, Image, Split};
use folo_nn::io::{LoadOptions, ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::model::quant::{self, FakeQuant, Int8Plan, Method, SensitivityPolicy, VERSION_V2};
use folo_vision::model::v2::{
    DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model, FullPadGate, HyperContext,
};
use folo_vision::model::{Detector, HeadMode};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor};
use folo_vision::val::{ValConfig, validate_detector, validate_v2};

fn v2_n(nc: usize) -> FoloV2Config {
    FoloV2Config::new("n", nc).unwrap()
}

fn set_bias(b: &Option<Tensor>, vals: &[f32]) {
    b.as_ref().unwrap().copy_from(&Tensor::from_slice(vals, [vals.len()]).unwrap()).unwrap();
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn folo2_int8_variants_rgb0_sensitivity_fp32_parity_and_io() {
    let (x_cal, x_test) = (rand_img_tensor(1, 64, 64, 11), rand_img_tensor(2, 64, 64, 12));
    for (label, cfg) in [
        ("iso-spd", v2_n(4)),
        ("conv-stem", v2_n(4).with_spd_stem(false)),
        ("plus", v2_n(4).with_plus(true)),
        ("no-fullpad", v2_n(4).with_fullpad(false)),
    ] {
        let m = fused_v2(cfg, 101, Some(&x_cal));
        let cal = calibrate_v2(&m, &x_cal, Method::MinMax);
        assert!(cal.version == VERSION_V2 && cal.u8_stem, "{label}");
        check_v2_fq_exec(&m, &x_test, &cal, 1e-2, label);
    }

    // rgb0 u8 matches f32 tensor bit-for-bit
    let img = rand_image(64, 64, 21);
    let (mut rgb0, mut planar) = (vec![0u32; 4096 + 64], vec![0.0f32; 3 * 4096]);
    for p in 0..4096 {
        let [r, g, b] = [img.data[3 * p], img.data[3 * p + 1], img.data[3 * p + 2]];
        rgb0[p] = u32::from_le_bytes([r, g, b, 0]);
        (planar[p], planar[4096 + p], planar[8192 + p]) =
            (f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0);
    }
    let x_u8 = Tensor::from_vec(planar, [1, 3, 64, 64]).unwrap();
    for spd_stem in [true, false] {
        let m = fused_v2(v2_n(4).with_spd_stem(spd_stem), 22, Some(&x_u8));
        let (plan, _g) = (Int8Plan::new(calibrate_v2(&m, &x_u8, Method::MinMax)), no_grad());
        let (ft, fr) = (
            quant::exec::features_v2(&m, &plan, &x_u8).unwrap(),
            quant::exec::features_v2_rgb0_u8(&m, &plan, &rgb0, 1, 64, 64).unwrap(),
        );
        (0..3).for_each(|l| assert_eq!(f32s(&ft[l]), f32s(&fr[l])));
    }

    // Selective f32 sensitivity + FP32 cosine/decode parity + thread determinism
    let m = fused_v2(v2_n(4), 43, None);
    let cal = calibrate_v2(&m, &x_cal, Method::MinMax);
    let policy = SensitivityPolicy {
        max_f32_mac_fraction: 0.15,
        sqnr_threshold_db: 40.0,
        include_p5_head_out: true,
        pair_residual_bottlenecks: true,
    };
    let cal_sens = cal.clone().with_sensitivity_f32_v2(&m, policy).unwrap();
    let cal_p5 = cal.clone().with_p5_tail_f32_v2(&m);
    assert!(!cal_sens.f32_convs.is_empty() && cal_p5.f32_convs.contains(&"neck.out5.cv1".into()));
    check_v2_fq_exec(&m, &x_test, &cal_sens, 1e-2, "sensitivity");
    check_v2_fq_exec(&m, &x_test, &cal_p5, 1e-2, "p5_tail");

    let mut m_q8 = m.fused_eval_clone().unwrap();
    m_q8.set_int8(Some(cal.clone())).unwrap();
    {
        let _g = no_grad();
        let (f32_f, q8_f) = (m.forward_features(&x_test).unwrap(), m_q8.forward_features(&x_test).unwrap());
        for l in 0..3 {
            let (fv, qv) = (f32s(&f32_f[l]), f32s(&q8_f[l]));
            let dot: f64 = fv.iter().zip(&qv).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            let norm = |v: &[f32]| v.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
            assert!(dot / (norm(&fv) * norm(&qv)).max(1e-12) > 0.98, "level {l}");
        }
        let (bf, sf) =
            m.forward(&x_test).unwrap().decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
        let (bq, sq) =
            m_q8.forward(&x_test).unwrap().decode_images(DEFAULT_IOU_FUSION_ALPHA).unwrap().pop().unwrap();
        assert!(
            max_diff(&sf, &sq) < 0.05
                && bf
                    .iter()
                    .zip(&bq)
                    .flat_map(|(a, b)| a.to_array().into_iter().zip(b.to_array()))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
                    < 2.0
        );
    }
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
    assert!(run_t(1) == run_t(4) && plan.scratch_stats().reuses > 0);

    // .folo IO, invalidation, tamper detection, and Validator parity
    let dir = TestDir::new("folo2-int8-io");
    let mut mio = fused_v2(v2_n(4), 52, Some(&x_cal));
    let cal_io = calibrate_v2(&mio, &x_cal, Method::MinMax).with_p5_tail_f32_v2(&mio);
    let expected_f32 = cal_io.f32_convs.clone();
    mio.set_int8(Some(cal_io)).unwrap();
    let (p_q8, p_f16) = (dir.join("q8.folo"), dir.join("f16.folo"));
    mio.save(&p_q8).unwrap();
    mio.export(&p_f16, folo_nn::io::FloatDType::F16).unwrap();
    assert!(FoloV2Model::open(&p_q8).unwrap().int8().is_none() && FoloV2Model::open_int8(&p_f16).is_err());
    let loaded = FoloV2Model::open_int8(&p_q8).unwrap();
    assert_eq!(loaded.int8().unwrap().f32_convs, expected_f32);
    assert!(
        Detector::open_int8(&p_q8).unwrap().is_v2()
            && Predictor::open_int8(&p_q8, Default::default()).unwrap().detector().int8().is_some()
    );
    {
        let _g = no_grad();
        assert_eq!(
            f32s(&mio.forward(&x_cal).unwrap().cls_raw),
            f32s(&loaded.forward(&x_cal).unwrap().cls_raw)
        );
    }

    let p_other = dir.join("other.folo");
    fused_v2(v2_n(4), 59, Some(&x_cal)).save(&p_other).unwrap();
    let cast = FoloV2Model::open_int8(&p_q8).unwrap();
    cast.load(&ModelFile::open(&p_other).unwrap(), LoadOptions::strict(Purpose::Inference)).unwrap();
    assert!(cast.int8().is_none());
    let mut cast2 = FoloV2Model::open_int8(&p_q8).unwrap();
    assert!(cast2.to_dtype(DType::U8).is_err() && cast2.int8().is_some());
    folo_nn::Module::to_dtype(&mut cast2, DType::F16).unwrap();
    assert!(cast2.int8().is_none());

    let mut tampered = mio.fused_eval_clone().unwrap();
    let shifted = tampered.backbone.first_weight().add_scalar(0.5).unwrap();
    tampered.backbone.first_weight().copy_from(&shifted).unwrap();
    assert!(
        tampered
            .set_int8(Some(loaded.int8().unwrap().clone()))
            .unwrap_err()
            .to_string()
            .contains("other weights")
    );

    let ds: Arc<dyn Dataset> = Arc::new(
        SyntheticDataset::new(shapes_cfg(3, 3, 64, 76, &["circle", "square", "triangle"]), Split::Val)
            .unwrap(),
    );
    let mut mv = fused_v2(v2_n(3), 77, Some(&x_cal));
    mv.set_int8(Some(calibrate_v2(&mv, &x_cal, Method::MinMax))).unwrap();
    let mut vcfg = ValConfig::new(64, 2);
    vcfg.nms.conf = 0.25;
    let r1 = validate_v2(&mv, Arc::clone(&ds), &vcfg).unwrap();
    assert_eq!(
        r1.report.map50,
        validate_detector(&Detector::V2(Box::new(mv)), ds, &vcfg).unwrap().report.map50
    );
}

#[test]
fn folo2_candidate_first_tile_patch_iou_alpha_and_hypercontext_fullpad() {
    use folo_vision::model::blocks::{Fuse, Init};
    use rayon::prelude::*;

    let (x_cal, x_test) = (rand_img_tensor(1, 64, 64, 61), rand_img_tensor(2, 64, 64, 62));
    for mode in [HeadMode::O2m, HeadMode::O2o] {
        let mut m = fused_v2(v2_n(4).with_head(mode), 63, Some(&x_cal));
        m.set_int8(Some(calibrate_v2(&m, &x_cal, Method::MinMax))).unwrap();
        let nms = NmsConfig { conf: 0.001, ..Default::default() };
        assert!(m.candidates_first_applies(Device::Cpu, &nms));
        assert_dense_eq_lazy_v2(&m, &x_test, &nms, &format!("{mode:?}"));
    }

    // F(2x2) tile patch with poison_uninit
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
        set_bias(&p5.cls_branch.out.bias, &[0.0, -20.0]);
    }
    let (mut buf, mut rng) = (vec![0.0f32; 3 * 640 * 640], Rng::seed(82));
    for c in 0..3 {
        for y in 272..368 {
            for x0 in 272..368 {
                buf[c * 409_600 + y * 640 + x0] = rng.uniform(0.5, 2.0);
            }
        }
    }
    let (x640, _g) = (Tensor::from_vec(buf, [1, 3, 640, 640]).unwrap(), no_grad());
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
        let mut m = FoloV2Model::with_rng(v2_n(3).with_iou_head(true), &mut Rng::seed(202)).unwrap();
        m.fuse().unwrap();
        set_bias(&m.head.levels[2].cls_branch.out.bias, &[2.0, -4.0, -4.0]);
        set_bias(&m.head.levels[2].box_branch.iou_out.as_ref().unwrap().bias, &[-3.0]);
        m
    };
    let (mut m_dense, mut m_pred) = (make_iou(), make_iou());
    let cal_iou = calibrate_v2(&m_dense, &rand_img_tensor(1, 64, 64, 203), Method::MinMax);
    m_dense.set_int8(Some(cal_iou.clone())).unwrap();
    m_pred.set_int8(Some(cal_iou)).unwrap();
    let img = Image { width: 64, height: 64, data: vec![128u8; 64 * 64 * 3] };
    let base_pcfg = PredictConfig { imgsz: 64, conf: 0.01, rect: false, ..Default::default() };
    let mut pred = Predictor::new_v2(m_pred, base_pcfg.clone()).unwrap();
    let d_out = m_dense.forward(&pred.prepare(std::slice::from_ref(&img), false).unwrap().input).unwrap();
    let s_alpha: Vec<f32> = [0.0f32, 0.5, 0.9]
        .into_iter()
        .map(|alpha| {
            pred.set_config(PredictConfig { iou_alpha: alpha, ..base_pcfg.clone() }).unwrap();
            let got = pred.predict(&img).unwrap().detections;
            let want = d_out
                .detections(&NmsConfig { conf: 0.01, ..Default::default() }, alpha)
                .unwrap()
                .pop()
                .unwrap();
            assert!(
                !got.is_empty()
                    && got.len() == want.len()
                    && got
                        .iter()
                        .zip(&want)
                        .all(|(g, w)| g.class == w.class && (g.score - w.score).abs() < 1e-3)
            );
            got[0].score
        })
        .collect();
    assert!((s_alpha[0] - s_alpha[1]).abs() > 0.05 && (s_alpha[1] - s_alpha[2]).abs() > 0.05);

    // HyperContext FFN cancellation, FullPadGate fused/aliased parity, and mixed hyper_f32 concurrency
    let mut hc = HyperContext::new(4, 2, &mut Init::new(&mut Rng::seed(91)));
    hc.fuse_().unwrap();
    let (cg, m_edges, c_av) = (hc.ffn1.weight.dims()[0], hc.m_edges, hc.av_proj.conv.config().out_channels);
    hc.av_proj.conv.weight.copy_from(&Tensor::zeros([c_av, 4, 1, 1])).unwrap();
    let mut av_b = vec![0.0f32; c_av];
    av_b[m_edges..].fill(1.0);
    set_bias(&hc.av_proj.conv.bias, &av_b);
    hc.ffn1.weight.copy_from(&Tensor::zeros([cg, cg])).unwrap();
    let (s1, w_val) = (folo_core::cpu::silu(1.0f32), 16_777_216.0f32 / folo_core::cpu::silu(1.0f32));
    set_bias(&hc.ffn1.bias, &vec![1.0; cg]);
    let mut w2 = vec![0.0f32; cg * cg];
    (0..cg).for_each(|c| w2[c * cg] = w_val);
    hc.ffn2.weight.copy_from(&Tensor::from_vec(w2, [cg, cg]).unwrap()).unwrap();
    set_bias(&hc.ffn2.bias, &vec![-(s1 * w_val); cg]);
    let xz = Tensor::zeros([1, 4, 2, 2]);
    let (rv, fv) = (
        folo_core::with_grad(|| f32s(&hc.forward_with_scene(&xz).unwrap().1)),
        f32s(&hc.forward_with_scene(&xz).unwrap().1),
    );
    assert!(rv == fv && fv.iter().all(|&v| (v - 1.0).abs() < 1e-3));

    let (x_c96, x_t96) = (rand_img_tensor(1, 64, 96, 93), rand_img_tensor(2, 64, 96, 94));
    let mf = fused_v2(v2_n(4).with_fullpad(true), 95, Some(&x_c96));
    let mut aliased = FullPadGate::new(4, 4, &mut Init::new(&mut Rng::seed(101))).unwrap();
    aliased.proj.bias = Some(aliased.proj.weight.reshape([16]).unwrap().narrow(0, 0, 4).unwrap());
    let (af, as_) = (
        Tensor::rand_uniform([1, 4, 2, 2], -1., 1., &mut Rng::seed(99)),
        Tensor::rand_uniform([1, 4], -1., 1., &mut Rng::seed(100)),
    );
    assert!(
        max_diff(
            &folo_core::with_grad(|| f32s(&aliased.forward(&af, &as_).unwrap())),
            &f32s(&aliased.forward(&af, &as_).unwrap())
        ) < 1e-5
    );

    let mut cal_mixed = calibrate_v2(&mf, &x_c96, Method::MinMax);
    cal_mixed.f32_convs.push("backbone.hyper.out_proj".into());
    let plan = Int8Plan::new(cal_mixed.clone());
    let fq = FakeQuant::new(&cal_mixed).features_v2(&mf, &x_t96).unwrap();
    let (q1, q4) = (
        run_cpu_pool(1, || quant::exec::features_v2(&mf, &plan, &x_t96).unwrap()),
        run_cpu_pool(4, || quant::exec::features_v2(&mf, &plan, &x_t96).unwrap()),
    );
    for l in 0..3 {
        let (vf, v1, v4) = (f32s(&fq[l]), f32s(&q1[l]), f32s(&q4[l]));
        assert_slice_bits_eq(&v1, &v4, "hyper_f32");
        assert!(max_diff(&vf, &v4) < vf.iter().map(|v| v.abs()).fold(1e-3f32, f32::max) * 0.08 + 1e-2);
    }
    let mhc = &mf.backbone.cnn().hyper;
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
    pool(2).install(|| {
        (0..6).into_par_iter().for_each(|_| {
            let _g = no_grad();
            let (y, g) = mhc.forward_with_scene(&x_hc).unwrap();
            assert_slice_bits_eq(&f32s(&y), &wy, "hc y");
            assert_slice_bits_eq(&f32s(&g), &wg, "hc g");
        })
    });
}
