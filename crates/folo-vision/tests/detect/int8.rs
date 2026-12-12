//! int8 inference of the v1 backbone and neck (docs/MODEL.md §9.6): int8 plan vs fake-quant reference,
//! thread determinism, selective f32 sensitivity, scratch pool reuse, and fused CPU attention.

use crate::common::{
    assert_bits_eq, assert_int8_steps_match, assert_slice_bits_eq, calibrate_v1, check_v1_fq_exec, f32s,
    max_abs_diff, pool, rand_img_tensor, run_cpu_pool,
};
use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad};
use folo_nn::{Forward, Module};
use folo_vision::model::quant::{self, Calibration, FakeQuant, Int8Plan, Method};
use folo_vision::model::{FoloModel, ModelConfig};

fn model(seed: u64) -> FoloModel {
    let mut c = ModelConfig::new("n", 4).unwrap();
    c.bn_momentum = 0.999;
    let mut m = FoloModel::with_rng(c, &mut Rng::seed(seed)).unwrap();
    {
        let _g = no_grad();
        m.forward(&rand_img_tensor(2, 64, 64, seed + 100)).unwrap();
    }
    m.fuse().unwrap();
    m
}

fn calibrated(m: &FoloModel, x: &Tensor) -> Calibration {
    calibrate_v1(m, x, Method::Percentile { p: 1e-4 })
}

fn fused_conv(c: usize, o: usize, k: usize, stride: usize, padding: usize, seed: u64) -> folo_nn::ConvBnAct {
    folo_nn::ConvBnAct {
        conv: folo_nn::Conv2d::new(
            folo_nn::Conv2dConfig::new(c, o, k).stride(stride).padding(padding),
            &mut Rng::seed(seed),
        ),
        bn: None,
        act: folo_nn::Activation::Identity,
    }
}

fn assert_thread_det(m: &FoloModel, x: &Tensor, threads: (usize, usize), tag: &str) {
    let (a, b) = (
        run_cpu_pool(threads.0, || m.forward(x).unwrap()),
        run_cpu_pool(threads.1, || m.forward(x).unwrap()),
    );
    assert_bits_eq(&a.box_raw, &b.box_raw, &format!("{tag} box_raw"));
    assert_bits_eq(&a.cls_raw, &b.cls_raw, &format!("{tag} cls_raw"));
}

#[test]
fn int8_fake_quant_parity_mixed_f32_subgraphs_v1_v2_and_thread_determinism() {
    let (m, x) = (model(1), rand_img_tensor(2, 64, 96, 2));
    let base = Calibration { weights: None, ..calibrated(&m, &x) };
    check_v1_fq_exec(&m, &x, &base, "pure_int8");

    // Thread determinism + distinct from f32
    let mut m_det = model(3);
    let x_det = rand_img_tensor(1, 96, 64, 4);
    m_det.set_int8(Some(calibrated(&m_det, &x_det))).unwrap();
    assert_thread_det(&m_det, &x_det, (1, 7), "int8 forward");
    {
        let _g = no_grad();
        let q = m_det.forward(&x_det).unwrap().box_raw;
        m_det.set_int8(None).unwrap();
        assert!(max_abs_diff(&m_det.forward(&x_det).unwrap().box_raw, &q) > 1e-2);
    }

    // Selective f32 subgraphs: PSA + P5 tail, shortcut/SPPF, paired residual bottleneck, and all-f32 bit-exactness
    for (tag, extra, p5) in [
        (
            "psa_p5",
            &[
                "backbone.psa.cv1",
                "backbone.psa.block0.attn.qkv",
                "backbone.psa.block0.attn.proj",
                "backbone.psa.block0.ffn1",
                "backbone.psa.block0.ffn2",
                "backbone.psa.cv2",
            ][..],
            true,
        ),
        (
            "shortcut",
            &["backbone.stage2.block0.cv2", "backbone.psa.cv2", "backbone.sppf.cv1", "backbone.stage3.cv1"],
            true,
        ),
        (
            "bottleneck",
            &[
                "backbone.stage2.block0.cv1",
                "backbone.stage2.block0.cv2",
                "neck.out4.block0.cv1",
                "neck.out4.block0.cv2",
                "neck.out5.cv2",
            ],
            false,
        ),
    ] {
        let mut cal = if p5 { base.clone().with_p5_tail_f32(&m) } else { base.clone() };
        cal.f32_convs.extend(extra.iter().map(|s| (*s).to_string()));
        check_v1_fq_exec(&m, &x, &cal, tag);
        let mut mc = model(1);
        mc.set_int8(Some(cal)).unwrap();
        assert_thread_det(&mc, &x, (1, 5), tag);
    }
    let mut all_f32 = Calibration { u8_stem: false, ..base.clone() };
    all_f32.f32_convs =
        all_f32.ranges.keys().cloned().chain(["backbone.psa.block0.attn.qkv".into()]).collect();
    let mut m_all = model(1);
    m_all.set_int8(Some(all_f32)).unwrap();
    let _g = no_grad();
    let (f32_o, all_o) = (m.forward(&x).unwrap(), m_all.forward(&x).unwrap());
    assert_bits_eq(&f32_o.box_raw, &all_o.box_raw, "all-f32 box_raw");
    assert_bits_eq(&f32_o.cls_raw, &all_o.cls_raw, "all-f32 cls_raw");

    // V1 vs V2 coupled concat calibration
    let mut cal_v2 = Calibration { u8_stem: false, channel_ranges: Default::default(), ..base };
    if let Some(r) = cal_v2.ranges.get_mut("backbone.stage4.cv2") {
        *r = [r[0] * 4.0, r[1] * 4.0];
    }
    let cal_v1 = Calibration { version: quant::VERSION_V1, ..cal_v2.clone() };
    assert_ne!(
        f32s(&FakeQuant::new(&cal_v1).features(&m, &x).unwrap()[0]),
        f32s(&FakeQuant::new(&cal_v2).features(&m, &x).unwrap()[0])
    );
    for (ver, cal) in [("v1", &cal_v1), ("v2", &cal_v2)] {
        check_v1_fq_exec(&m, &x, cal, ver);
    }
}

#[test]
fn int8_calibration_metadata_validation_and_cache_invalidation() {
    let (mut m, x) = (model(5), rand_img_tensor(1, 64, 64, 6));
    let cal = calibrated(&m, &x);
    assert_eq!(serde_json::from_str::<Calibration>(&serde_json::to_string(&cal).unwrap()).unwrap(), cal);
    assert_eq!(cal.weights.as_deref(), Some(quant::fingerprint(&m).unwrap().as_str()));

    for (key, range) in [("backbone.down2", [1.0, -1.0]), ("backbone.stage2.cv1", [-f32::MAX, f32::MAX])] {
        let mut bad = cal.clone();
        bad.ranges.insert(key.into(), range);
        assert!(m.set_int8(Some(bad)).unwrap_err().to_string().contains(key));
    }
    let mut flat = cal.clone();
    flat.ranges.insert("backbone.stage2.cv1".into(), [0.0, 0.0]);
    assert!(flat.param("backbone.stage2.cv1").unwrap().inv().is_finite());
    let mut missing = cal.clone();
    missing.ranges.remove("neck.out4.cv1");
    assert!(
        m.set_int8(Some(missing)).unwrap_err().to_string().contains("neck.out4.cv1") && m.int8().is_none()
    );
    assert!(
        FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(5))
            .unwrap()
            .set_int8(Some(cal.clone()))
            .is_err()
    );

    // Metadata round-trip + weight fingerprint check + two-pass calibrator errors
    let mut meta = folo_nn::io::Metadata::new(
        folo_nn::io::FileKind::Weights,
        ModelConfig::new("n", 4).unwrap(),
        (0..4).map(|c| c.to_string()).collect(),
        640,
    )
    .unwrap();
    assert_eq!(Calibration::from_metadata(&meta).unwrap(), None);
    cal.store(&mut meta).unwrap();
    assert_eq!(
        Calibration::from_metadata(&folo_nn::io::Metadata::from_map(&meta.to_map()).unwrap()).unwrap(),
        Some(cal.clone())
    );
    let mut other = model(9);
    assert!(other.set_int8(Some(cal.clone())).unwrap_err().to_string().contains("other weights"));
    other.set_int8(Some(Calibration { weights: None, ..cal.clone() })).unwrap();
    assert!(quant::calibrate(&m, std::iter::empty::<folo_nn::Result<Tensor>>, Method::MinMax).is_err());
    let mut c = quant::calib::Calibrator::new();
    c.observe(&m, &x).unwrap();
    assert!(c.finish(Method::MinMax).is_err());
    assert!(c.observe(&m, &rand_img_tensor(1, 40, 40, 13)).is_err());
    c.next_pass();
    c.observe(&m, &x).unwrap();
    assert!(c.finish(Method::MinMax).unwrap_err().to_string().contains("observation failed"));

    // Cache invalidation on activation change, bias mutation, weight reload, and Precision::F32
    let cal_nw = Calibration { weights: None, ..cal };
    m.set_int8(Some(cal_nw.clone())).unwrap();
    let _g = no_grad();
    m.forward(&x).unwrap();
    m.backbone.down2.act = folo_nn::Activation::Identity;
    let mut fresh = model(5);
    fresh.backbone.down2.act = folo_nn::Activation::Identity;
    fresh.set_int8(Some(cal_nw.clone())).unwrap();
    assert_bits_eq(&m.forward(&x).unwrap().box_raw, &fresh.forward(&x).unwrap().box_raw, "act repack");
    let bias = m.backbone.down2.conv.bias.as_ref().unwrap();
    let shifted_b =
        Tensor::from_vec(f32s(bias).into_iter().map(|v| v + 0.5).collect(), bias.dims().to_vec()).unwrap();
    bias.copy_from(&shifted_b).unwrap();
    fresh.backbone.down2.conv.bias.as_ref().unwrap().copy_from(&shifted_b).unwrap();
    fresh.set_int8(Some(cal_nw.clone())).unwrap();
    assert_bits_eq(&m.forward(&x).unwrap().box_raw, &fresh.forward(&x).unwrap().box_raw, "bias repack");

    let mut bytes = Vec::new();
    let tensors = other.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    folo_nn::io::write_export(&mut bytes, &other.metadata().unwrap(), tensors, folo_nn::io::FloatDType::F32)
        .unwrap();
    let mf = folo_nn::io::ModelFile::from_bytes(bytes).unwrap();
    let mut m_rel = model(5);
    m_rel.set_int8(Some(cal_nw)).unwrap();
    m_rel.forward(&x).unwrap();
    m_rel.load(&mf, folo_nn::io::LoadOptions::strict(folo_nn::io::Purpose::Inference)).unwrap();
    assert_bits_eq(&m_rel.forward(&x).unwrap().box_raw, &other.forward(&x).unwrap().box_raw, "reload repack");
    assert!(
        folo_vision::Predictor::with_precision(
            m_rel,
            folo_vision::PredictConfig::default(),
            folo_vision::Precision::F32
        )
        .unwrap()
        .model()
        .int8()
        .is_none()
    );
}

#[test]
fn unsupported_convs_run_in_f32_and_fused_cpu_attention_is_exact() {
    let x = rand_img_tensor(1, 64, 64, 21);
    let check_f32 = |mut m: FoloModel, name: &str| {
        let cal = Calibration { weights: None, ..calibrated(&m, &x) };
        let listed = Calibration { f32_convs: vec![name.to_string()], ..cal.clone() };
        let _g = no_grad();
        for (p, q) in FakeQuant::new(&cal)
            .features(&m, &x)
            .unwrap()
            .iter()
            .zip(FakeQuant::new(&listed).features(&m, &x).unwrap())
        {
            assert_bits_eq(p, &q, name);
        }
        m.set_int8(Some(listed)).unwrap();
        let want = m.forward(&x).unwrap().box_raw;
        m.set_int8(Some(cal)).unwrap();
        assert_bits_eq(&want, &m.forward(&x).unwrap().box_raw, name);
    };
    let mut m1 = model(19);
    let c = *m1.backbone.psa.blocks.items()[0].attn.qkv.conv.config();
    m1.backbone.psa.blocks.items_mut()[0].attn.qkv = fused_conv(c.in_channels, c.out_channels, 1, 65, 64, 20);
    check_f32(m1, "backbone.psa.block0.attn.qkv");
    let mut m2 = model(19);
    let cp = m2.backbone.psa.blocks.items()[0].attn.proj.conv.config().in_channels;
    m2.backbone.psa.blocks.items_mut()[0].attn.proj = fused_conv(cp, cp, 2, 1, 0, 22);
    check_f32(m2, "backbone.psa.block0.attn.proj");
    let mut m3 = model(19);
    let d = m3.backbone.down2.conv.weight.dims().to_vec();
    m3.backbone.down2.conv.weight = Tensor::rand_uniform([d[0], d[1], 4, 4], -0.05, 0.05, &mut Rng::seed(23));
    check_f32(m3, "backbone.down2");

    // Fused CPU attention parity, thread determinism, concurrency, and PE cancellation regression
    use folo_vision::model::blocks::{Attention, Fuse, Init};
    use rayon::prelude::*;
    let mut attn = Attention::new(128, 2, &mut Init::new(&mut Rng::seed(37))).unwrap();
    attn.fuse_().unwrap();
    for (b, h, w) in [(1, 20, 20), (2, 4, 6), (1, 1, 1), (1, 1, 3), (1, 3, 1)] {
        let xa = Tensor::rand_uniform([b, 128, h, w], -1.0, 1.0, &mut Rng::seed(100 + (h * 31 + w) as u64));
        let ref_y = f32s(&attn.forward(&xa).unwrap());
        let (t1, t7) = (
            run_cpu_pool(1, || f32s(&attn.forward(&xa).unwrap())),
            run_cpu_pool(7, || f32s(&attn.forward(&xa).unwrap())),
        );
        assert_slice_bits_eq(&t1, &t7, "fused attn");
        assert!(ref_y.iter().zip(&t1).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max) < 1e-4);
    }
    let xa = Tensor::rand_uniform([1, 128, 16, 16], -1.0, 1.0, &mut Rng::seed(73));
    let want_a = {
        let _g = no_grad();
        f32s(&attn.forward(&xa).unwrap())
    };
    let par_a: Vec<_> = pool(2).install(|| {
        (0..8)
            .into_par_iter()
            .map(|_| {
                let _g = no_grad();
                f32s(&attn.forward(&xa).unwrap())
            })
            .collect()
    });
    par_a.iter().for_each(|g| assert_slice_bits_eq(g, &want_a, "concurrent attn"));

    let mut ca = Attention::new(4, 1, &mut Init::new(&mut Rng::seed(41))).unwrap();
    ca.fuse_().unwrap();
    let mut pe_w = vec![0.0f32; 36];
    (0..4).for_each(|ch| (pe_w[ch * 9 + 3], pe_w[ch * 9 + 5]) = (16_777_216.0, -16_777_216.0));
    ca.pe.conv.weight = Tensor::from_vec(pe_w, [4, 1, 3, 3]).unwrap();
    ca.pe.conv.bias = Some(Tensor::full([4], 0.5));
    let c_qkv = ca.qkv.conv.config().out_channels;
    ca.qkv.conv.weight = Tensor::zeros([c_qkv, 4, 1, 1]);
    let mut qkv_b = vec![0.0f32; c_qkv];
    qkv_b[2 * ca.key_dim..].fill(1.0);
    ca.qkv.conv.bias = Some(Tensor::from_vec(qkv_b, [c_qkv]).unwrap());
    let mut eye = vec![0.0f32; 16];
    (0..4).for_each(|i| eye[i * 4 + i] = 1.0);
    ca.proj.conv.weight = Tensor::from_vec(eye, [4, 4, 1, 1]).unwrap();
    ca.proj.conv.bias = Some(Tensor::zeros([4]));
    let xc = Tensor::zeros([1, 4, 3, 3]);
    let (rc, fc) = (f32s(&ca.forward(&xc).unwrap()), {
        let _g = no_grad();
        f32s(&ca.forward(&xc).unwrap())
    });
    assert!(rc == fc && (0..4).all(|ch| fc[ch * 9 + 4] == 1.5));
}

#[test]
fn sensitivity_policy_and_scratch_pool_reuse_and_recovery() {
    use rayon::prelude::*;
    let (mut m, x) = (model(53), rand_img_tensor(2, 64, 64, 54));
    let cal = calibrated(&m, &x);
    let ranked = quant::analyze_sensitivity(&m, &cal).unwrap();
    assert!(ranked.len() >= 50 && (ranked.iter().map(|e| e.mac_fraction).sum::<f64>() - 1.0).abs() < 1e-6);
    assert!(ranked.windows(2).all(|p| p[0].score >= p[1].score));
    let find = |n: &str| ranked.iter().find(|e| e.name == n).unwrap();
    assert_eq!(
        find("backbone.stage2.block0.cv1").residual_partner.as_deref(),
        Some("backbone.stage2.block0.cv2")
    );
    assert!(
        quant::select_f32_convs(
            &m,
            &cal,
            quant::SensitivityPolicy { max_f32_mac_fraction: 0.0, ..Default::default() }
        )
        .unwrap()
        .is_empty()
    );

    let policy = quant::SensitivityPolicy {
        max_f32_mac_fraction: 0.05,
        sqnr_threshold_db: 45.0,
        include_p5_head_out: true,
        pair_residual_bottlenecks: true,
    };
    let picked = quant::select_f32_convs(&m, &cal, policy).unwrap();
    assert!(
        picked.contains(&"neck.out5.cv2".into())
            && picked.iter().map(|n| find(n).mac_fraction).sum::<f64>() <= policy.max_f32_mac_fraction + 1e-9
    );
    assert!(picked.iter().all(|n| find(n).residual_partner.as_ref().is_none_or(|p| picked.contains(p))));
    let sens_cal = cal.clone().with_sensitivity_f32(&m, policy).unwrap();
    m.set_int8(Some(sens_cal.clone())).unwrap();
    check_v1_fq_exec(&m, &x, &sens_cal, "sens");

    for bad in [
        quant::SensitivityPolicy { max_f32_mac_fraction: f64::NAN, ..Default::default() },
        quant::SensitivityPolicy { max_f32_mac_fraction: -0.05, ..Default::default() },
        quant::SensitivityPolicy { max_f32_mac_fraction: 1.5, ..Default::default() },
        quant::SensitivityPolicy { sqnr_threshold_db: f64::NAN, ..Default::default() },
    ] {
        assert!(quant::select_f32_convs(&m, &cal, bad).is_err());
    }
    let dir = folo_test_support::TestDir::new("folo-int8-sens");
    folo_data::synthetic::write_yolo(
        &folo_data::synthetic::SyntheticConfig { images: 3, imgsz: 64, seed: 55, ..Default::default() },
        dir.path(),
        folo_data::ImageFormat::Png,
    )
    .unwrap();
    let ds = folo_data::open(dir.path()).unwrap();
    let (sample_cal, n_imgs) = quant::calibrate_sample(
        &model(53),
        ds.split(folo_data::Split::Train),
        2,
        0,
        (64, 2, 1),
        Method::Percentile { p: 1e-4 },
    )
    .unwrap();
    assert!(
        n_imgs == 2
            && sample_cal.version == quant::VERSION_V2
            && sample_cal.f32_convs.contains(&"neck.out5.cv2".into())
    );

    // Unfused BN preservation + zero-weight SQNR + scratch pool reuse/concurrency/error recovery
    let unfused = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(61)).unwrap();
    let bn = unfused.backbone.psa.blocks.items()[0].attn.pe.bn.as_ref().unwrap();
    let before = (f32s(&bn.running_mean), f32s(&bn.running_var));
    let _ = quant::analyze_sensitivity(&unfused, &cal).unwrap();
    assert_eq!(before, (f32s(&bn.running_mean), f32s(&bn.running_var)));
    let mut zm = model(61);
    zm.backbone.stage2.cv1.conv.weight = Tensor::zeros(zm.backbone.stage2.cv1.conv.weight.dims().to_vec());
    let ze = quant::analyze_sensitivity(&zm, &cal)
        .unwrap()
        .into_iter()
        .find(|e| e.name == "backbone.stage2.cv1")
        .unwrap();
    assert_eq!((ze.folded_weight_sqnr_db, ze.score), (100.0, 0.0));

    let plan = Int8Plan::new(cal.clone());
    let _g = no_grad();
    let run = || folo_core::cpu::in_pool(|| quant::exec::features(&m, &plan, &x)).unwrap();
    let (y1, s1) = (run(), plan.scratch_stats());
    let (y2, s2) = (run(), plan.scratch_stats());
    let (y3, s3) = (run(), plan.scratch_stats());
    assert!(s1.allocs > 0 && s1.reuses > s1.allocs && s3.allocs == s2.allocs && s3.reuses > s2.reuses);
    assert_int8_steps_match(&y1, &y2, &cal, "pooled");
    for i in 0..3 {
        assert_bits_eq(&y1[i], &y3[i], "pooled fwd");
    }
    assert!(
        folo_core::cpu::in_pool(|| quant::exec::features(&m, &plan, &rand_img_tensor(1, 34, 34, 65)))
            .is_err()
    );
    let after_err = plan.scratch_stats();
    let _ = run();
    let after_rec = plan.scratch_stats();
    assert!(after_rec.allocs == after_err.allocs && after_rec.reuses > after_err.reuses);
    let par_outs: Vec<_> = pool(4).install(|| {
        (0..4)
            .into_par_iter()
            .map(|_| {
                let _g = no_grad();
                quant::exec::features(&m, &plan, &x).unwrap()
            })
            .collect()
    });
    for out in &par_outs {
        for i in 0..3 {
            assert_bits_eq(&y1[i], &out[i], "concurrent pooled");
        }
    }
}
