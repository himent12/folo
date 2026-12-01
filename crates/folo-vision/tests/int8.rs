//! int8 inference of the backbone and neck (docs/MODEL.md §9.6): int8 plan vs fake-quant reference,
//! thread determinism, selective f32 sensitivity, scratch pool reuse, and fused CPU attention.

mod common;

use common::{
    assert_bits_eq, assert_int8_steps_match, assert_slice_bits_eq, calibrate_v1, check_v1_fq_exec, f32s,
    max_abs_diff, pool, rand_img_tensor, run_cpu_pool, tensor_bits,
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

fn assert_thread_deterministic(m: &FoloModel, x: &Tensor, threads: (usize, usize), tag: &str) {
    let (a, b) = (
        run_cpu_pool(threads.0, || m.forward(x).unwrap()),
        run_cpu_pool(threads.1, || m.forward(x).unwrap()),
    );
    assert_bits_eq(&a.box_raw, &b.box_raw, &format!("{tag} box_raw"));
    assert_bits_eq(&a.cls_raw, &b.cls_raw, &format!("{tag} cls_raw"));
}

#[test]
fn int8_features_match_the_fake_quant_reference() {
    let (m, x) = (model(1), rand_img_tensor(2, 64, 96, 2));
    check_v1_fq_exec(&m, &x, &calibrated(&m, &x), "int8");
}

#[test]
fn int8_forward_is_the_same_at_every_thread_count() {
    let (mut m, x) = (model(3), rand_img_tensor(1, 96, 64, 4));
    m.set_int8(Some(calibrated(&m, &x))).unwrap();
    assert_thread_deterministic(&m, &x, (1, 7), "int8 forward");

    let _g = no_grad();
    let q = m.forward(&x).unwrap().box_raw;
    m.set_int8(None).unwrap();
    assert!(max_abs_diff(&m.forward(&x).unwrap().box_raw, &q) > 1e-2);
}

#[test]
fn calibration_round_trips_and_names_its_gaps() {
    let (mut m, x) = (model(5), rand_img_tensor(1, 64, 64, 6));
    let mut cal = calibrated(&m, &x);
    assert_eq!(serde_json::from_str::<Calibration>(&serde_json::to_string(&cal).unwrap()).unwrap(), cal);

    for (key, range) in [("backbone.down2", [1.0, -1.0]), ("backbone.stage2.cv1", [-f32::MAX, f32::MAX])] {
        let mut bad = cal.clone();
        bad.ranges.insert(key.into(), range);
        assert!(m.set_int8(Some(bad)).unwrap_err().to_string().contains(key));
    }
    let mut flat = cal.clone();
    flat.ranges.insert("backbone.stage2.cv1".into(), [0.0, 0.0]);
    assert!(flat.param("backbone.stage2.cv1").unwrap().inv().is_finite());

    cal.ranges.remove("neck.out4.cv1");
    assert!(m.set_int8(Some(cal)).unwrap_err().to_string().contains("neck.out4.cv1") && m.int8().is_none());

    let mut unfused = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(5)).unwrap();
    assert!(unfused.set_int8(Some(calibrated(&m, &x))).is_err());
}

#[test]
fn calibration_rides_in_the_metadata_and_only_fits_its_weights() {
    let (m, x) = (model(7), rand_img_tensor(1, 64, 64, 8));
    let cal = calibrated(&m, &x);
    assert_eq!(cal.weights.as_deref(), Some(quant::fingerprint(&m).unwrap().as_str()));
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
    other.set_int8(Some(Calibration { weights: None, ..cal })).unwrap();
}

#[test]
fn calibration_needs_two_passes_over_the_same_images() {
    let (m, x) = (model(11), rand_img_tensor(1, 64, 64, 12));
    assert!(
        quant::calibrate(&m, std::iter::empty::<folo_nn::Result<Tensor>>, Method::MinMax)
            .unwrap_err()
            .to_string()
            .contains("at least one")
    );
    assert!(quant::calib::Calibrator::new().finish(Method::MinMax).is_err());

    let mut c = quant::calib::Calibrator::new();
    c.observe(&m, &x).unwrap();
    assert!(c.finish(Method::MinMax).is_err());
    c.next_pass();
    c.observe(&m, &x).unwrap();
    c.observe(&m, &x).unwrap();
    assert!(c.finish(Method::MinMax).is_err());

    let mut c = quant::calib::Calibrator::new();
    c.observe(&m, &x).unwrap();
    assert!(c.observe(&m, &rand_img_tensor(1, 40, 40, 13)).is_err());
    c.next_pass();
    c.observe(&m, &x).unwrap();
    assert!(c.finish(Method::MinMax).unwrap_err().to_string().contains("observation failed"));
}

#[test]
fn a_changed_activation_repacks_its_conv() {
    let (mut m, x) = (model(17), rand_img_tensor(1, 64, 64, 18));
    let cal = Calibration { weights: None, ..calibrated(&m, &x) };
    m.set_int8(Some(cal.clone())).unwrap();
    let _g = no_grad();
    m.forward(&x).unwrap();
    m.backbone.down2.act = folo_nn::Activation::Identity;
    let a = m.forward(&x).unwrap().box_raw;

    let mut fresh = model(17);
    fresh.backbone.down2.act = folo_nn::Activation::Identity;
    fresh.set_int8(Some(cal)).unwrap();
    assert_bits_eq(&a, &fresh.forward(&x).unwrap().box_raw, "stale epilogue after activation change");
}

#[test]
fn reloading_weights_repacks_and_an_explicit_precision_turns_int8_off() {
    let (mut m, mut other, x) = (model(13), model(15), rand_img_tensor(1, 64, 64, 16));
    let cal = Calibration { weights: None, ..calibrated(&m, &x) };
    m.set_int8(Some(cal.clone())).unwrap();
    let _g = no_grad();
    m.forward(&x).unwrap();

    let mut bytes = Vec::new();
    let tensors = other.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    folo_nn::io::write_export(&mut bytes, &other.metadata().unwrap(), tensors, folo_nn::io::FloatDType::F32)
        .unwrap();
    m.load(
        &folo_nn::io::ModelFile::from_bytes(bytes).unwrap(),
        folo_nn::io::LoadOptions::strict(folo_nn::io::Purpose::Inference),
    )
    .unwrap();
    other.set_int8(Some(cal)).unwrap();
    assert_bits_eq(&m.forward(&x).unwrap().box_raw, &other.forward(&x).unwrap().box_raw, "stale int8 convs");

    let p = folo_vision::Predictor::with_precision(
        m,
        folo_vision::PredictConfig::default(),
        folo_vision::Precision::F32,
    )
    .unwrap();
    assert!(p.model().int8().is_none());
}

fn assert_runs_in_f32(mut m: FoloModel, name: &str, x: &Tensor) {
    let cal = Calibration { weights: None, ..calibrated(&m, x) };
    let listed = Calibration { f32_convs: vec![name.to_string()], ..cal.clone() };
    let _g = no_grad();
    for (p, q) in FakeQuant::new(&cal)
        .features(&m, x)
        .unwrap()
        .iter()
        .zip(FakeQuant::new(&listed).features(&m, x).unwrap())
    {
        assert_bits_eq(p, &q, name);
    }
    m.set_int8(Some(listed)).unwrap();
    let want = m.forward(x).unwrap().box_raw;
    m.set_int8(Some(cal)).unwrap();
    assert_bits_eq(&want, &m.forward(x).unwrap().box_raw, name);
}

#[test]
fn convs_the_kernel_does_not_take_run_in_f32() {
    let x = rand_img_tensor(1, 64, 64, 21);
    let mut m = model(19);
    let c = *m.backbone.psa.blocks.items()[0].attn.qkv.conv.config();
    m.backbone.psa.blocks.items_mut()[0].attn.qkv = fused_conv(c.in_channels, c.out_channels, 1, 65, 64, 20);
    let name = "backbone.psa.block0.attn.qkv";
    let cal = Calibration { weights: None, ..calibrated(&m, &x) };
    let listed = Calibration { f32_convs: vec![name.to_string()], ..cal.clone() };
    let q = cal.param("backbone.psa.cv1").unwrap();
    let fq = quant::fake::Fq {
        t: quant::fake::fake_quantize(
            &Tensor::rand_uniform([1, c.in_channels, 2, 2], -1.0, 3.0, &mut Rng::seed(24)),
            q,
        )
        .unwrap(),
        q,
    };
    let qkv = &m.backbone.psa.blocks.items()[0].attn.qkv;
    let run = |cal: &Calibration| {
        let _g = no_grad();
        tensor_bits(&quant::walk::Exec::conv_f32(&mut FakeQuant::new(cal), name, qkv, &fq).unwrap())
    };
    assert_eq!(run(&cal), run(&listed));
    assert_runs_in_f32(m, name, &x);

    let mut m = model(19);
    let c = m.backbone.psa.blocks.items()[0].attn.proj.conv.config().in_channels;
    m.backbone.psa.blocks.items_mut()[0].attn.proj = fused_conv(c, c, 2, 1, 0, 22);
    assert_runs_in_f32(m, "backbone.psa.block0.attn.proj", &x);

    let mut m = model(19);
    let d = m.backbone.down2.conv.weight.dims().to_vec();
    m.backbone.down2.conv.weight = Tensor::rand_uniform([d[0], d[1], 4, 4], -0.05, 0.05, &mut Rng::seed(23));
    assert_runs_in_f32(m, "backbone.down2", &x);
}

#[test]
fn v1_calibration_keeps_coupled_concat_weights() {
    let (x, m) = (rand_img_tensor(2, 64, 96, 2), model(1));
    let mut cal_v2 = Calibration {
        weights: None,
        u8_stem: false,
        channel_ranges: Default::default(),
        ..calibrated(&m, &x)
    };
    if let Some(r) = cal_v2.ranges.get_mut("backbone.stage4.cv2") {
        *r = [r[0] * 4.0, r[1] * 4.0];
    }
    let cal_v1 = Calibration { version: quant::VERSION_V1, ..cal_v2.clone() };
    let (fq_v1, fq_v2) = (
        FakeQuant::new(&cal_v1).features(&m, &x).unwrap(),
        FakeQuant::new(&cal_v2).features(&m, &x).unwrap(),
    );
    let (mut m1, mut m2) = (model(1), model(1));
    m1.set_int8(Some(cal_v1.clone())).unwrap();
    m2.set_int8(Some(cal_v2.clone())).unwrap();
    let _g = no_grad();
    assert_ne!(f32s(&fq_v1[0]), f32s(&fq_v2[0]));
    assert_ne!(tensor_bits(&m1.forward(&x).unwrap().box_raw), tensor_bits(&m2.forward(&x).unwrap().box_raw));
    for (ver, cal) in [("v1", &cal_v1), ("v2", &cal_v2)] {
        check_v1_fq_exec(&m, &x, cal, ver);
    }
}

#[test]
fn f32_convs_subgraphs_skip_redundant_quantization_and_match_fake_quant() {
    let (m, x) = (model(29), rand_img_tensor(2, 64, 96, 30));
    let base_cal = Calibration { weights: None, ..calibrated(&m, &x) };
    let mut mixed = base_cal.clone().with_p5_tail_f32(&m);
    mixed.f32_convs.extend(
        [
            "backbone.psa.cv1",
            "backbone.psa.block0.attn.qkv",
            "backbone.psa.block0.attn.proj",
            "backbone.psa.block0.ffn1",
            "backbone.psa.block0.ffn2",
            "backbone.psa.cv2",
        ]
        .map(String::from),
    );
    check_v1_fq_exec(&m, &x, &mixed, "mixed");

    let mut m_mixed = model(29);
    m_mixed.set_int8(Some(mixed)).unwrap();
    assert_thread_deterministic(&m_mixed, &x, (1, 7), "mixed int8");

    let mut all_f32 = Calibration { u8_stem: false, ..base_cal };
    all_f32.f32_convs = all_f32.ranges.keys().cloned().collect();
    all_f32.f32_convs.push("backbone.psa.block0.attn.qkv".into());
    let _g = no_grad();
    let f32_out = m.forward(&x).unwrap();
    let mut m_all = model(29);
    m_all.set_int8(Some(all_f32)).unwrap();
    let y_all = m_all.forward(&x).unwrap();
    assert_bits_eq(&f32_out.box_raw, &y_all.box_raw, "all-f32 box_raw");
    assert_bits_eq(&f32_out.cls_raw, &y_all.cls_raw, "all-f32 cls_raw");
}

#[test]
fn bias_in_place_mutation_repacks_int8_conv() {
    let (mut m, x) = (model(31), rand_img_tensor(1, 64, 64, 32));
    let cal = Calibration { weights: None, ..calibrated(&m, &x) };
    m.set_int8(Some(cal.clone())).unwrap();
    let _g = no_grad();
    m.forward(&x).unwrap();

    let bias = m.backbone.down2.conv.bias.as_ref().expect("bias");
    let shifted_t =
        Tensor::from_vec(f32s(bias).into_iter().map(|v| v + 0.5).collect(), bias.dims().to_vec()).unwrap();
    bias.copy_from(&shifted_t).unwrap();
    let got = m.forward(&x).unwrap().box_raw;

    let mut fresh = model(31);
    fresh.backbone.down2.conv.bias.as_ref().unwrap().copy_from(&shifted_t).unwrap();
    fresh.set_int8(Some(cal)).unwrap();
    assert_bits_eq(&got, &fresh.forward(&x).unwrap().box_raw, "stale BiasCache");
}

#[test]
fn fused_cpu_attention_matches_tensor_reference_and_is_thread_deterministic() {
    use folo_vision::model::blocks::{Attention, Fuse, Init};
    let mut attn = Attention::new(128, 2, &mut Init::new(&mut Rng::seed(37))).unwrap();
    attn.fuse_().unwrap();
    for (b, h, w) in [(1, 20, 20), (2, 4, 6), (1, 1, 1), (1, 1, 3), (1, 3, 1), (1, 2, 2)] {
        let x = Tensor::rand_uniform([b, 128, h, w], -1.0, 1.0, &mut Rng::seed(100 + (h * 31 + w) as u64));
        let ref_y = f32s(&attn.forward(&x).unwrap());
        let (fast_t1, fast_t7) = (
            run_cpu_pool(1, || f32s(&attn.forward(&x).unwrap())),
            run_cpu_pool(7, || f32s(&attn.forward(&x).unwrap())),
        );
        assert_slice_bits_eq(&fast_t1, &fast_t7, &format!("fused attn {b}x128x{h}x{w}"));
        assert!(ref_y.iter().zip(&fast_t1).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max) < 1e-4);
    }

    // Regression: cancelling large PE taps (+/- 2^24) must not swallow a small bias (0.5).
    let mut ca = Attention::new(4, 1, &mut Init::new(&mut Rng::seed(41))).unwrap();
    ca.fuse_().unwrap();
    let mut pe_w = vec![0.0f32; 36];
    for ch in 0..4 {
        (pe_w[ch * 9 + 3], pe_w[ch * 9 + 5]) = (16_777_216.0, -16_777_216.0);
    }
    ca.pe.conv.weight = Tensor::from_vec(pe_w, [4, 1, 3, 3]).unwrap();
    ca.pe.conv.bias = Some(Tensor::full([4], 0.5));
    let c_qkv = ca.qkv.conv.config().out_channels;
    ca.qkv.conv.weight = Tensor::zeros([c_qkv, 4, 1, 1]);
    let mut qkv_b = vec![0.0f32; c_qkv];
    qkv_b[2 * ca.key_dim..].fill(1.0);
    ca.qkv.conv.bias = Some(Tensor::from_vec(qkv_b, [c_qkv]).unwrap());
    let mut eye = vec![0.0f32; 16];
    for i in 0..4 {
        eye[i * 4 + i] = 1.0;
    }
    ca.proj.conv.weight = Tensor::from_vec(eye, [4, 4, 1, 1]).unwrap();
    ca.proj.conv.bias = Some(Tensor::zeros([4]));

    let x_c = Tensor::zeros([1, 4, 3, 3]);
    let ref_c = f32s(&ca.forward(&x_c).unwrap());
    let fast_c = {
        let _g = no_grad();
        f32s(&ca.forward(&x_c).unwrap())
    };
    assert!(ref_c == fast_c && (0..4).all(|ch| fast_c[ch * 9 + 4] == 1.5));
}

#[test]
fn scratch_pool_reuses_buffers_across_layers_and_calls() {
    use rayon::prelude::*;
    let (m, x) = (model(43), rand_img_tensor(1, 64, 96, 44));
    let plan = Int8Plan::new(calibrated(&m, &x));
    let _g = no_grad();
    let run = || folo_core::cpu::in_pool(|| quant::exec::features(&m, &plan, &x)).unwrap();
    let (y1, s1) = (run(), plan.scratch_stats());
    assert!(s1.allocs > 0 && s1.reuses > s1.allocs, "{s1:?}");
    let (y2, s2) = (run(), plan.scratch_stats());
    let (y3, s3) = (run(), plan.scratch_stats());
    assert!(s3.allocs == s2.allocs && s3.reuses > s2.reuses);
    for out in [&y2, &y3] {
        for i in 0..3 {
            assert_bits_eq(&y1[i], &out[i], "pooled fwd");
        }
    }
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
            assert_bits_eq(&y1[i], &out[i], "concurrent pooled fwd");
        }
    }
}

#[test]
fn consumer_aware_f32_out_upsample_sppf_and_narrow_shortcuts_match_fake_quant() {
    let (m, x) = (model(47), rand_img_tensor(2, 64, 96, 48));
    let mut mixed = Calibration { weights: None, ..calibrated(&m, &x) }.with_p5_tail_f32(&m);
    mixed.f32_convs.extend(
        ["backbone.stage2.block0.cv2", "backbone.psa.cv2", "backbone.sppf.cv1", "backbone.stage3.cv1"]
            .map(String::from),
    );
    check_v1_fq_exec(&m, &x, &mixed, "shortcut");

    let mut m_det = model(47);
    m_det.set_int8(Some(mixed)).unwrap();
    assert_thread_deterministic(&m_det, &x, (1, 5), "shortcut graph");
}

#[test]
fn sensitivity_analysis_and_selective_f32_policy_wire_end_to_end() {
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
    assert_eq!(
        find("backbone.stage2.block0.cv2").residual_partner.as_deref(),
        Some("backbone.stage2.block0.cv1")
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

    let sens_cal = cal.with_sensitivity_f32(&m, policy).unwrap();
    m.set_int8(Some(sens_cal.clone())).unwrap();
    check_v1_fq_exec(&m, &x, &sens_cal, "sens");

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
    model(53).set_int8(Some(sample_cal)).unwrap();
}

#[test]
fn sensitivity_edge_cases_and_scratch_pool_error_recovery() {
    let mut unfused = FoloModel::with_rng(ModelConfig::new("n", 4).unwrap(), &mut Rng::seed(61)).unwrap();
    {
        let bn = unfused.backbone.psa.blocks.items_mut()[0].attn.pe.bn.as_mut().unwrap();
        let n = bn.running_mean.dims()[0];
        bn.running_mean.copy_from(&Tensor::full([n], 1.25)).unwrap();
        bn.running_var.copy_from(&Tensor::full([n], 2.5)).unwrap();
    }
    let (fused_ref, x) = (model(61), rand_img_tensor(1, 64, 64, 62));
    let cal = calibrated(&fused_ref, &x);
    let pe_stats = |m: &FoloModel| {
        let bn = m.backbone.psa.blocks.items()[0].attn.pe.bn.as_ref().unwrap();
        (f32s(&bn.running_mean), f32s(&bn.running_var))
    };
    let before = pe_stats(&unfused);
    let _ = quant::analyze_sensitivity(&unfused, &cal).unwrap();
    assert_eq!(before, pe_stats(&unfused));

    for bad in [
        quant::SensitivityPolicy { max_f32_mac_fraction: f64::NAN, ..Default::default() },
        quant::SensitivityPolicy { max_f32_mac_fraction: -0.05, ..Default::default() },
        quant::SensitivityPolicy { max_f32_mac_fraction: 1.5, ..Default::default() },
        quant::SensitivityPolicy { max_f32_mac_fraction: f64::INFINITY, ..Default::default() },
        quant::SensitivityPolicy { sqnr_threshold_db: f64::NAN, ..Default::default() },
    ] {
        assert!(quant::select_f32_convs(&fused_ref, &cal, bad).is_err());
    }

    let p5_only = cal.clone().with_p5_tail_f32(&fused_ref);
    let chained = p5_only
        .clone()
        .with_sensitivity_f32(
            &fused_ref,
            quant::SensitivityPolicy {
                max_f32_mac_fraction: 0.05,
                sqnr_threshold_db: 100.0,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(chained.f32_convs, p5_only.f32_convs);

    let mut bcast_m = model(63);
    let c_attn = bcast_m.backbone.psa.blocks.items()[0].attn.proj.conv.config().in_channels;
    bcast_m.backbone.psa.blocks.items_mut()[0].attn.proj = fused_conv(c_attn, c_attn, 2, 1, 0, 64);
    let entries = quant::analyze_sensitivity_at(&bcast_m, &cal, (64, 64)).unwrap();
    for name in ["backbone.psa.block0.ffn1", "backbone.psa.block0.ffn2"] {
        assert_eq!(entries.iter().find(|e| e.name == name).unwrap().out_hw, (2, 2));
    }

    let mut zero_m = model(61);
    let z_dims = zero_m.backbone.stage2.cv1.conv.weight.dims().to_vec();
    zero_m.backbone.stage2.cv1.conv.weight = Tensor::zeros(z_dims);
    let ze = quant::analyze_sensitivity(&zero_m, &cal)
        .unwrap()
        .into_iter()
        .find(|e| e.name == "backbone.stage2.cv1")
        .unwrap();
    assert_eq!((ze.folded_weight_sqnr_db, ze.score), (100.0, 0.0));
    assert!(
        quant::analyze_sensitivity(
            &fused_ref,
            &Calibration { version: quant::VERSION_V1, channel_ranges: Default::default(), ..cal.clone() }
        )
        .unwrap()
        .len()
            >= 50
    );

    let plan = Int8Plan::new(cal);
    let _g = no_grad();
    let _ = folo_core::cpu::in_pool(|| quant::exec::features(&fused_ref, &plan, &x)).unwrap();
    assert!(
        folo_core::cpu::in_pool(|| quant::exec::features(&fused_ref, &plan, &rand_img_tensor(1, 34, 34, 65)))
            .is_err()
    );
    let after_err = plan.scratch_stats();
    let _ = folo_core::cpu::in_pool(|| quant::exec::features(&fused_ref, &plan, &x)).unwrap();
    let after_rec = plan.scratch_stats();
    assert!(after_rec.allocs == after_err.allocs && after_rec.reuses > after_err.reuses);
}

#[test]
fn fused_attention_c4_sppf_and_shared_f32_bottleneck_parity() {
    use rayon::prelude::*;
    let (m, x) = (model(71), rand_img_tensor(2, 96, 128, 72));
    let base_cal = Calibration { weights: None, ..calibrated(&m, &x) };
    let mut bottleneck_f32 = base_cal.clone();
    bottleneck_f32.f32_convs = [
        "backbone.stage2.block0.cv1",
        "backbone.stage2.block0.cv2",
        "neck.out4.block0.cv1",
        "neck.out4.block0.cv2",
        "neck.out5.cv2",
    ]
    .map(String::from)
    .to_vec();

    let _g = no_grad();
    for (label, cal) in [("pure_int8", &base_cal), ("paired_f32_bottleneck", &bottleneck_f32)] {
        let want = FakeQuant::new(cal).features(&m, &x).unwrap();
        let plan = Int8Plan::new(cal.clone());
        let (got_1, got_4) = (
            run_cpu_pool(1, || quant::exec::features(&m, &plan, &x).unwrap()),
            run_cpu_pool(4, || quant::exec::features(&m, &plan, &x).unwrap()),
        );
        for i in 0..3 {
            assert_bits_eq(&got_1[i], &got_4[i], label);
        }
        assert_int8_steps_match(&want, &got_4, cal, label);
    }

    let attn = &m.backbone.psa.blocks.items()[0].attn;
    let x_attn =
        Tensor::rand_uniform([1, attn.qkv.conv.config().in_channels, 16, 16], -1.0, 1.0, &mut Rng::seed(73));
    let want_attn = {
        let _g = no_grad();
        f32s(&attn.forward(&x_attn).unwrap())
    };
    let par_outs: Vec<_> = pool(2).install(|| {
        (0..16)
            .into_par_iter()
            .map(|_| {
                let _g = no_grad();
                f32s(&attn.forward(&x_attn).unwrap())
            })
            .collect()
    });
    for got in &par_outs {
        assert_slice_bits_eq(got, &want_attn, "concurrent Attention forward");
    }
}
