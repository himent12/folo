use std::collections::BTreeMap;
use std::path::Path;

use folo_core::{Tensor, f16, rng::Rng};
use folo_test_support::TestDir;

use super::*;
use crate::io::{
    BestState, CheckpointParts, FileKind, Metadata, ModelConfig, ModelFile, RngState, save_checkpoint,
    save_weights,
};
use crate::optim::{Sgd, StandardGroups};
use crate::{Activation, ConvBnAct, DecayKind, LrSchedule, ModelEma, Module, Sequential, TensorKind};

struct SimpleNet {
    w: Tensor,
    b: Tensor,
    steps: Tensor,
}

impl SimpleNet {
    fn new(w: Vec<f32>, b: Vec<f32>, steps: i64) -> Self {
        let w = Tensor::from_vec(w, [2, 2]).unwrap();
        let b = Tensor::from_vec(b, [2]).unwrap();
        w.set_requires_grad(true);
        b.set_requires_grad(true);
        Self { w, b, steps: Tensor::from_vec(vec![steps], folo_core::Shape::scalar()).unwrap() }
    }
}

impl Module for SimpleNet {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("layer.weight", &self.w, TensorKind::Parameter);
        f("layer.bias", &self.b, TensorKind::Parameter);
        f("layer.num_batches_tracked", &self.steps, TensorKind::Buffer);
    }
}

fn detect_meta(scale: &str, classes: &[&str]) -> Metadata {
    let classes: Vec<String> = classes.iter().map(|s| (*s).to_string()).collect();
    Metadata::new(FileKind::Weights, ModelConfig::new(scale, classes.len()).unwrap(), classes, 640).unwrap()
}

fn write_ckpt(path: &Path, meta: &Metadata, live: &SimpleNet, ema_net: Option<&SimpleNet>) {
    let opt = Sgd::new(StandardGroups::from_module(live).into_groups(0.01, 0.9, 0.0)).unwrap();
    let sched = LrSchedule::new(DecayKind::Linear, 2, 10, 0.01, 0.0, 0.0, 0.8).unwrap();
    let rng = RngState::default();
    let train = serde_json::json!({"epochs": 1});
    let ema = ema_net.map(|e| {
        let shadow = SimpleNet::new(
            e.w.to_vec::<f32>().unwrap(),
            e.b.to_vec::<f32>().unwrap(),
            e.steps.item::<i64>().unwrap(),
        );
        ModelEma::new(shadow, e).unwrap()
    });
    let parts = CheckpointParts {
        model: live,
        ema: ema.as_ref().map(|e| e as &dyn crate::EmaState),
        optimizer: &opt,
        schedule: &sched,
        rng: &rng,
        epoch: 1,
        best: BestState::default(),
        train_config: &train,
    };
    save_checkpoint(path, meta, &parts).unwrap();
}

fn write_raw_single_tensor(
    path: &Path,
    meta: &Metadata,
    name: &str,
    dtype: &str,
    shape: &[usize],
    bytes: &[u8],
) {
    let meta_json = serde_json::to_string(&meta.to_map()).unwrap();
    let shape_json = serde_json::to_string(shape).unwrap();
    let header = format!(
        "{{\"__metadata__\":{meta_json},\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape_json},\"data_offsets\":[0,{}]}}}}",
        bytes.len()
    );
    let mut raw = (header.len() as u64).to_le_bytes().to_vec();
    raw.extend_from_slice(header.as_bytes());
    raw.extend_from_slice(bytes);
    std::fs::write(path, raw).unwrap();
}

#[test]
fn uniform_two_way_and_weighted_three_way_math() {
    let dir = TestDir::new("soup-math");
    let meta = detect_meta("n", &["cat", "dog"]);
    let a_path = dir.join("a.folo");
    let b_path = dir.join("b.folo");
    let c_path = dir.join("c.folo");

    let a = SimpleNet::new(vec![1.0, 2.0, 3.0, 4.0], vec![10.0, -2.0], 10);
    let b = SimpleNet::new(vec![5.0, 6.0, 7.0, 8.0], vec![20.0, 6.0], 25);
    let c = SimpleNet::new(vec![9.0, 14.0, 19.0, 24.0], vec![40.0, 14.0], 15);
    save_weights(&a_path, &meta, &a).unwrap();
    save_weights(&b_path, &meta, &b).unwrap();
    save_weights(&c_path, &meta, &c).unwrap();

    // 2-way uniform soup.
    let out2 = dir.join("soup2.folo");
    let s2 =
        soup_files(&[(a_path.clone(), 1.0), (b_path.clone(), 1.0)], &out2, &SoupOptions::default()).unwrap();
    assert_eq!(s2.weights, vec![0.5, 0.5]);
    assert_eq!(s2.sources, vec![Source::Model, Source::Model]);
    assert_eq!((s2.float_tensors, s2.non_float_tensors, s2.tensors_written), (2, 1, 3));
    assert!(!s2.fused);
    assert!(s2.bytes > 0);

    let opened = ModelFile::open(&out2).unwrap();
    assert_eq!(opened.metadata().kind, FileKind::Weights);
    assert_eq!(opened.metadata().classes, vec!["cat", "dog"]);
    assert_eq!(opened.metadata().imgsz, 640);
    assert!(opened.metadata().extra.contains_key("folo.soup"));
    assert_eq!(opened.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [3.0, 4.0, 5.0, 6.0]);
    assert_eq!(opened.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [15.0, 2.0]);
    assert_eq!(opened.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 25);

    // 3-way weighted soup with unnormalized weights (1, 2, 1) -> (0.25, 0.5, 0.25).
    let out3 = dir.join("soup3.folo");
    let s3 =
        soup_files(&[(a_path, 1.0), (b_path, 2.0), (c_path, 1.0)], &out3, &SoupOptions::default()).unwrap();
    assert_eq!(s3.weights, vec![0.25, 0.5, 0.25]);
    let opened3 = ModelFile::open(&out3).unwrap();
    let w3 = opened3.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap();
    let b3 = opened3.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap();
    for (got, want) in w3.iter().zip(&[5.0f32, 7.0, 9.0, 11.0]) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    for (got, want) in b3.iter().zip(&[22.5f32, 6.0]) {
        assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
    }
    assert_eq!(opened3.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 25);
}

#[test]
fn ema_preference_mixed_ema_plain_and_bf16_f16_support() {
    let dir = TestDir::new("soup-ema-dtypes");
    let meta = detect_meta("n", &["obj"]);
    let c1 = dir.join("c1.folo");
    let c2 = dir.join("c2.folo");
    let plain = dir.join("plain.folo");

    let live1 = SimpleNet::new(vec![0.0; 4], vec![0.0; 2], 5);
    let ema1 = SimpleNet::new(vec![10.0; 4], vec![20.0; 2], 5);
    let live2 = SimpleNet::new(vec![2.0; 4], vec![4.0; 2], 8);
    let ema2 = SimpleNet::new(vec![30.0; 4], vec![40.0; 2], 8);
    let plain_net = SimpleNet::new(vec![50.0; 4], vec![60.0; 2], 12);
    write_ckpt(&c1, &meta, &live1, Some(&ema1));
    write_ckpt(&c2, &meta, &live2, Some(&ema2));
    save_weights(&plain, &meta, &plain_net).unwrap();

    // Default use_ema = true reads EMA tensors.
    let out_ema = dir.join("ema.folo");
    let s_ema =
        soup_files(&[(c1.clone(), 1.0), (c2.clone(), 1.0)], &out_ema, &SoupOptions::default()).unwrap();
    assert_eq!(s_ema.sources, vec![Source::Ema, Source::Ema]);
    let f_ema = ModelFile::open(&out_ema).unwrap();
    assert_eq!(f_ema.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [20.0; 4]);
    assert_eq!(f_ema.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [30.0; 2]);
    assert_eq!(f_ema.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 8);

    // Mixed EMA checkpoint + plain weights file: [Source::Ema, Source::Model].
    let out_mix = dir.join("mix_ema_plain.folo");
    let s_mix = soup_files(&[(c1.clone(), 1.0), (plain, 1.0)], &out_mix, &SoupOptions::default()).unwrap();
    assert_eq!(s_mix.sources, vec![Source::Ema, Source::Model]);
    let f_mix = ModelFile::open(&out_mix).unwrap();
    assert_eq!(f_mix.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [30.0; 4]);
    assert_eq!(f_mix.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [40.0; 2]);
    assert_eq!(f_mix.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 12);

    // use_ema = false reads live model tensors.
    let out_live = dir.join("live.folo");
    let s_live =
        soup_files(&[(c1, 1.0), (c2, 1.0)], &out_live, &SoupOptions { use_ema: false, fuse_bn: false })
            .unwrap();
    assert_eq!(s_live.sources, vec![Source::Model, Source::Model]);
    let f_live = ModelFile::open(&out_live).unwrap();
    assert_eq!(f_live.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [1.0; 4]);
    assert_eq!(f_live.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [2.0; 2]);

    // F16 + BF16 inputs decode to f64, average, and store as F32.
    let f16_path = dir.join("in_f16.folo");
    let bf16_path = dir.join("in_bf16.folo");
    let mut m_f16 = meta.clone();
    m_f16.dtype = FloatDType::F16;
    safetensors::write_file(
        &f16_path,
        Some(&m_f16.to_map()),
        &[("w".into(), Tensor::from_vec(vec![f16::from_f32(2.0), f16::from_f32(4.0)], [2]).unwrap())],
    )
    .unwrap();
    let bf16_bytes: Vec<u8> =
        [6.0f32, 8.0f32].into_iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    write_raw_single_tensor(&bf16_path, &meta, "w", "BF16", &[2], &bf16_bytes);

    let out_mixed = dir.join("mixed_float.folo");
    soup_files(&[(f16_path, 1.0), (bf16_path, 1.0)], &out_mixed, &SoupOptions::default()).unwrap();
    let f_mixed = ModelFile::open(&out_mixed).unwrap();
    assert_eq!(f_mixed.metadata().dtype, FloatDType::F32);
    assert_eq!(f_mixed.tensor("w").unwrap().to_vec::<f32>().unwrap(), [4.0, 6.0]);
}

#[test]
fn fuse_bn_already_fused_folo2_rejection_and_inplace_overwrite() {
    let dir = TestDir::new("soup-fuse-inplace");
    let meta = detect_meta("n", &["a"]);
    let build = |seed: u64| {
        let mut rng = Rng::seed(seed);
        Sequential::new().push_named("stem", ConvBnAct::new(3, 4, 3, 1, 1, Activation::Silu, &mut rng))
    };
    let p1 = dir.join("m1.folo");
    let p2 = dir.join("m2.folo");
    save_weights(&p1, &meta, &build(1)).unwrap();
    save_weights(&p2, &meta, &build(2)).unwrap();

    let out_unfused = dir.join("unfused.folo");
    let s_unfused =
        soup_files(&[(p1.clone(), 1.0), (p2.clone(), 1.0)], &out_unfused, &SoupOptions::default()).unwrap();
    assert!(!s_unfused.fused);
    let f_unfused = ModelFile::open(&out_unfused).unwrap();
    assert!(!f_unfused.metadata().fused);
    assert!(f_unfused.info("stem.bn.weight").is_some());

    let out_fused = dir.join("fused.folo");
    let s_fused = soup_files(
        &[(p1.clone(), 1.0), (p2.clone(), 1.0)],
        &out_fused,
        &SoupOptions { use_ema: true, fuse_bn: true },
    )
    .unwrap();
    assert!(s_fused.fused);
    assert!(s_fused.tensors_written < s_unfused.tensors_written);
    let f_fused = ModelFile::open(&out_fused).unwrap();
    assert!(f_fused.metadata().fused);
    assert!(f_fused.info("stem.conv.weight").is_some());
    assert!(f_fused.info("stem.conv.bias").is_some());
    assert!(f_fused.info("stem.bn.weight").is_none());
    drop(f_fused);

    // Already-fused inputs with fuse_bn = true succeed cleanly.
    let out_fused2 = dir.join("fused_again.folo");
    let s_fused2 = soup_files(
        &[(out_fused.clone(), 1.0), (out_fused.clone(), 1.0)],
        &out_fused2,
        &SoupOptions { use_ema: true, fuse_bn: true },
    )
    .unwrap();
    assert!(s_fused2.fused);
    assert_eq!(s_fused2.tensors_written, s_fused.tensors_written);
    assert!(ModelFile::open(&out_fused2).unwrap().metadata().fused);

    // Unfused folo2-* with fuse_bn = true is rejected cleanly before creating nested output dir.
    let v2_meta =
        Metadata::new(FileKind::Weights, ModelConfig::new_v2("n", 1).unwrap(), vec!["a".into()], 640)
            .unwrap();
    let v2_a = dir.join("v2_a.folo");
    let v2_b = dir.join("v2_b.folo");
    let net = SimpleNet::new(vec![1.0; 4], vec![0.0; 2], 1);
    save_weights(&v2_a, &v2_meta, &net).unwrap();
    save_weights(&v2_b, &v2_meta, &net).unwrap();
    let missing_dir = dir.join("never_created");
    let err = soup_files(
        &[(v2_a, 1.0), (v2_b, 1.0)],
        &missing_dir.join("v2_fused.folo"),
        &SoupOptions { use_ema: true, fuse_bn: true },
    )
    .unwrap_err();
    assert!(err.to_string().contains("folo2"), "{err}");
    assert!(!missing_dir.exists(), "failed soup must not create output parent directory");

    // In-place overwrite (`output == a_path`) drops mmaps cleanly (Windows safety).
    let a_inplace = dir.join("inplace_a.folo");
    let b_inplace = dir.join("inplace_b.folo");
    save_weights(&a_inplace, &meta, &SimpleNet::new(vec![2.0; 4], vec![4.0; 2], 3)).unwrap();
    save_weights(&b_inplace, &meta, &SimpleNet::new(vec![6.0; 4], vec![8.0; 2], 9)).unwrap();
    soup_files(&[(a_inplace.clone(), 1.0), (b_inplace, 1.0)], &a_inplace, &SoupOptions::default()).unwrap();
    let reopened = ModelFile::open(&a_inplace).unwrap();
    assert_eq!(reopened.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [4.0; 4]);
    assert_eq!(reopened.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(), [6.0; 2]);
    assert_eq!(reopened.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), 9);
}

#[test]
fn rejects_non_finite_inputs_f64_overflow_and_corrupt_bn_fusion() {
    let dir = TestDir::new("soup-nonfinite");
    let meta = detect_meta("n", &["a"]);
    let ok_path = dir.join("ok.folo");
    let nan_path = dir.join("nan.folo");
    let inf_path = dir.join("inf.folo");
    save_weights(&ok_path, &meta, &SimpleNet::new(vec![1.0; 4], vec![0.0; 2], 1)).unwrap();
    save_weights(&nan_path, &meta, &SimpleNet::new(vec![1.0, f32::NAN, 1.0, 1.0], vec![0.0; 2], 1)).unwrap();
    save_weights(&inf_path, &meta, &SimpleNet::new(vec![1.0, f32::INFINITY, 1.0, 1.0], vec![0.0; 2], 1))
        .unwrap();

    let out = dir.join("never").join("out.folo");
    for bad in [&nan_path, &inf_path] {
        let err = soup_files(&[(ok_path.clone(), 1.0), (bad.clone(), 1.0)], &out, &SoupOptions::default())
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("non-finite") && msg.contains("layer.weight"), "{msg}");
        assert!(!out.parent().unwrap().exists(), "must not create parent dir on non-finite input");
    }

    // F64 inputs finite in f64 (1e300) overflow f32 -> rejected.
    let f64_a = dir.join("f64_a.folo");
    let f64_b = dir.join("f64_b.folo");
    let big_bytes: Vec<u8> = [1e300f64, 1e300f64].into_iter().flat_map(f64::to_le_bytes).collect();
    write_raw_single_tensor(&f64_a, &meta, "w", "F64", &[2], &big_bytes);
    write_raw_single_tensor(&f64_b, &meta, "w", "F64", &[2], &big_bytes);
    let err = soup_files(&[(f64_a, 1.0), (f64_b, 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("overflowed F32"), "{err}");
    assert!(!out.exists());

    // Corrupted negative running_var produces NaN during BN fusion -> rejected before writing.
    let bn_a = dir.join("bn_a.folo");
    let bn_b = dir.join("bn_b.folo");
    let bn_tensors = |running_var: f32| {
        vec![
            ("stem.conv.weight".into(), Tensor::from_vec(vec![1.0f32; 9], [1, 1, 3, 3]).unwrap()),
            ("stem.bn.weight".into(), Tensor::from_vec(vec![1.0f32], [1]).unwrap()),
            ("stem.bn.bias".into(), Tensor::from_vec(vec![0.0f32], [1]).unwrap()),
            ("stem.bn.running_mean".into(), Tensor::from_vec(vec![0.0f32], [1]).unwrap()),
            ("stem.bn.running_var".into(), Tensor::from_vec(vec![running_var], [1]).unwrap()),
        ]
    };
    safetensors::write_file(&bn_a, Some(&meta.to_map()), &bn_tensors(-1.0)).unwrap();
    safetensors::write_file(&bn_b, Some(&meta.to_map()), &bn_tensors(-1.0)).unwrap();
    let err = soup_files(&[(bn_a, 1.0), (bn_b, 1.0)], &out, &SoupOptions { use_ema: true, fuse_bn: true })
        .unwrap_err();
    assert!(err.to_string().contains("non-finite"), "{err}");
    assert!(!out.exists());
}

#[test]
fn coco_fit_metadata_inheritance_is_order_independent() {
    let dir = TestDir::new("soup-coco-fit");
    let plain_meta = detect_meta("n", &["person"]);
    let mut fit_meta = plain_meta.clone();
    fit_meta.extra.insert("folo.coco_fit".into(), "true".into());

    let net = SimpleNet::new(vec![1.0; 4], vec![0.0; 2], 1);
    let fit_a = dir.join("fit_a.folo");
    let fit_b = dir.join("fit_b.folo");
    let plain = dir.join("plain.folo");
    save_weights(&fit_a, &fit_meta, &net).unwrap();
    save_weights(&fit_b, &fit_meta, &net).unwrap();
    save_weights(&plain, &plain_meta, &net).unwrap();

    // Mixed in either order must NOT inherit folo.coco_fit.
    let out_fp = dir.join("fit_then_plain.folo");
    let out_pf = dir.join("plain_then_fit.folo");
    soup_files(&[(fit_a.clone(), 1.0), (plain.clone(), 1.0)], &out_fp, &SoupOptions::default()).unwrap();
    soup_files(&[(plain, 1.0), (fit_a.clone(), 1.0)], &out_pf, &SoupOptions::default()).unwrap();
    assert!(!ModelFile::open(&out_fp).unwrap().metadata().extra.contains_key("folo.coco_fit"));
    assert!(!ModelFile::open(&out_pf).unwrap().metadata().extra.contains_key("folo.coco_fit"));

    // All inputs marked folo.coco_fit = "true" -> preserved.
    let out_both = dir.join("both_fit.folo");
    soup_files(&[(fit_a, 1.0), (fit_b, 1.0)], &out_both, &SoupOptions::default()).unwrap();
    assert_eq!(
        ModelFile::open(&out_both).unwrap().metadata().extra.get("folo.coco_fit").map(String::as_str),
        Some("true")
    );
}

#[test]
fn rejects_invalid_inputs_weights_metadata_shapes_quant_and_lut() {
    let dir = TestDir::new("soup-errors");
    let meta = detect_meta("n", &["cat", "dog"]);
    let a_path = dir.join("a.folo");
    let b_path = dir.join("b.folo");
    let net = SimpleNet::new(vec![1.0; 4], vec![0.0; 2], 1);
    save_weights(&a_path, &meta, &net).unwrap();
    save_weights(&b_path, &meta, &net).unwrap();
    let out = dir.join("out.folo");

    // < 2 inputs.
    let err = soup_files(&[(a_path.clone(), 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("at least 2"), "{err}");

    // Non-positive / NaN / Inf weights.
    for bad_w in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let err =
            soup_files(&[(a_path.clone(), 1.0), (b_path.clone(), bad_w)], &out, &SoupOptions::default())
                .unwrap_err();
        assert!(err.to_string().contains("finite and > 0"), "{bad_w}: {err}");
    }

    // Mismatched classes.
    let diff_cls = dir.join("diff_cls.folo");
    save_weights(&diff_cls, &detect_meta("n", &["cat", "bird"]), &net).unwrap();
    let err =
        soup_files(&[(a_path.clone(), 1.0), (diff_cls, 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("class"), "{err}");

    // Mismatched config / scale.
    let diff_cfg = dir.join("diff_cfg.folo");
    save_weights(&diff_cfg, &detect_meta("s", &["cat", "dog"]), &net).unwrap();
    let err =
        soup_files(&[(a_path.clone(), 1.0), (diff_cfg, 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("architectures") || err.to_string().contains("config"), "{err}");

    // Mismatched fused vs unfused.
    let fused_path = dir.join("fused.folo");
    let mut m_fused = meta.clone();
    m_fused.fused = true;
    save_weights(&fused_path, &m_fused, &net).unwrap();
    let err =
        soup_files(&[(a_path.clone(), 1.0), (fused_path, 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("fused"), "{err}");

    // Mismatched shapes.
    let diff_shape = dir.join("diff_shape.folo");
    let wide_tensors = vec![
        ("layer.weight".into(), Tensor::zeros([3, 2])),
        ("layer.bias".into(), Tensor::zeros([2])),
        (
            "layer.num_batches_tracked".into(),
            Tensor::from_vec(vec![1i64], folo_core::Shape::scalar()).unwrap(),
        ),
    ];
    safetensors::write_file(&diff_shape, Some(&meta.to_map()), &wide_tensors).unwrap();
    let err =
        soup_files(&[(a_path.clone(), 1.0), (diff_shape, 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("shape mismatch"), "{err}");

    // Quantized (folo.quant).
    let quant_path = dir.join("quant.folo");
    let mut m_quant = meta.clone();
    m_quant.extra.insert("folo.quant".into(), "{}".into());
    save_weights(&quant_path, &m_quant, &net).unwrap();
    let err =
        soup_files(&[(a_path.clone(), 1.0), (quant_path, 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("quantized"), "{err}");

    // LUT1-packed file.
    let lut_path = dir.join("lut.folo");
    let mut m_lut = meta.clone();
    m_lut.fused = true;
    m_lut.dtype = FloatDType::F16;
    let mut h: BTreeMap<String, String> = m_lut.to_map();
    h.insert("folo.packing".into(), "lut1".into());
    // Minimal valid 4-bit LUT1 block (2x3, group=3, no escape).
    let mut block = vec![4u8, 0, 3, 0];
    for d in [2u32, 3, 0, 0] {
        block.extend_from_slice(&d.to_le_bytes());
    }
    for i in 0..16 {
        block.extend_from_slice(&f16::from_f32(i as f32 * 0.1 - 0.5).to_le_bytes());
    }
    for s in [0.5f32, 1.0] {
        block.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    block.extend([0u8; 3]); // 6 * 4 bits = 24 bits = 3 bytes
    let n = block.len();
    safetensors::write_file(
        &lut_path,
        Some(&h),
        &[
            ("layer.bias".into(), Tensor::from_vec(vec![f16::ONE, f16::NEG_ONE], [2]).unwrap()),
            ("layer.weight".into(), Tensor::from_vec(block, [n]).unwrap()),
        ],
    )
    .unwrap();
    assert!(ModelFile::open(&lut_path).unwrap().is_packed());
    let err = soup_files(&[(lut_path, 1.0), (a_path, 1.0)], &out, &SoupOptions::default()).unwrap_err();
    assert!(err.to_string().contains("LUT-packed"), "{err}");
    assert!(!out.exists(), "failed soup must not write output");
}

#[test]
fn soup_to_bytes_matches_soup_files_byte_for_byte() {
    let dir = TestDir::new("soup-to-bytes");
    let meta = detect_meta("n", &["cat", "dog"]);
    let a_path = dir.join("a.folo");
    let b_path = dir.join("b.folo");
    save_weights(&a_path, &meta, &SimpleNet::new(vec![1.0, 2.0, 3.0, 4.0], vec![10.0, -2.0], 10)).unwrap();
    save_weights(&b_path, &meta, &SimpleNet::new(vec![5.0, 6.0, 7.0, 8.0], vec![20.0, 6.0], 25)).unwrap();

    let out = dir.join("disk.folo");
    let inputs = [(a_path, 3.0), (b_path, 1.0)];
    let opts = SoupOptions { use_ema: true, fuse_bn: false };
    let disk_summary = soup_files(&inputs, &out, &opts).unwrap();
    let (mem_bytes, mem_summary) = soup_to_bytes(&inputs, &opts).unwrap();

    assert_eq!(mem_bytes, std::fs::read(&out).unwrap());
    assert_eq!(mem_summary.bytes, disk_summary.bytes);
    assert_eq!(mem_summary.weights, disk_summary.weights);
    assert_eq!(mem_summary.sources, disk_summary.sources);
    assert_eq!(mem_summary.tensors_written, disk_summary.tensors_written);
    assert_eq!(mem_summary.arch, disk_summary.arch);
    assert_eq!(mem_summary.task, disk_summary.task);
    assert!(!mem_summary.fused);
    assert!(mem_summary.output.as_os_str().is_empty());
}

#[test]
fn soup_to_bytes_allow_single_and_validate_soup_inputs() {
    let dir = TestDir::new("soup-single-and-validate");
    let mut meta = detect_meta("n", &["cat", "dog"]);
    meta.extra.insert("folo.coco_fit".into(), "true".into());
    let ckpt = dir.join("ckpt.folo");
    let plain = dir.join("plain.folo");
    let diff_arch = dir.join("diff_arch.folo");

    let live = SimpleNet::new(vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0], 7);
    let ema = SimpleNet::new(vec![10.0, 20.0, 30.0, 40.0], vec![50.0, 60.0], 7);
    write_ckpt(&ckpt, &meta, &live, Some(&ema));
    save_weights(&plain, &meta, &live).unwrap();
    save_weights(&diff_arch, &detect_meta("s", &["cat", "dog"]), &live).unwrap();

    // `soup_to_bytes` still strictly requires >= 2 inputs.
    assert!(
        soup_to_bytes(&[(ckpt.clone(), 1.0)], &SoupOptions::default())
            .unwrap_err()
            .to_string()
            .contains("at least 2")
    );
    // `soup_to_bytes_allow_single` rejects empty input.
    assert!(
        soup_to_bytes_allow_single(&[], &SoupOptions::default())
            .unwrap_err()
            .to_string()
            .contains("at least 1")
    );

    // Single EMA checkpoint extracts `ema.*` into a clean weights container.
    let (ema_bytes, ema_sum) =
        soup_to_bytes_allow_single(&[(ckpt.clone(), 1.0)], &SoupOptions { use_ema: true, fuse_bn: false })
            .unwrap();
    assert_eq!(ema_sum.weights, vec![1.0]);
    assert_eq!(ema_sum.sources, vec![Source::Ema]);
    let ema_file = ModelFile::from_bytes(ema_bytes).unwrap();
    assert_eq!(ema_file.metadata().kind, FileKind::Weights);
    assert!(!ema_file.has_ema());
    assert_eq!(ema_file.metadata().extra.get("folo.coco_fit").map(String::as_str), Some("true"));
    assert_eq!(ema_file.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [10.0, 20.0, 30.0, 40.0]);
    let prov: serde_json::Value = serde_json::from_str(&ema_file.metadata().extra["folo.soup"]).unwrap();
    assert_eq!(prov["inputs"], serde_json::json!(["ckpt.folo"]));
    assert_eq!(prov["weights"], serde_json::json!([1.0]));
    assert_eq!(prov["sources"], serde_json::json!(["ema"]));

    // `use_ema: false` extracts live model tensors instead.
    let (live_bytes, live_sum) =
        soup_to_bytes_allow_single(&[(ckpt.clone(), 1.0)], &SoupOptions { use_ema: false, fuse_bn: false })
            .unwrap();
    assert_eq!(live_sum.sources, vec![Source::Model]);
    let live_file = ModelFile::from_bytes(live_bytes).unwrap();
    assert_eq!(live_file.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);

    // `validate_soup_inputs` accepts compatible pairs and rejects incompatible pairs / singletons.
    validate_soup_inputs(&[ckpt.clone(), plain.clone()], &SoupOptions::default()).unwrap();
    assert!(validate_soup_inputs(std::slice::from_ref(&ckpt), &SoupOptions::default()).is_err());
    assert!(
        validate_soup_inputs(&[ckpt, diff_arch], &SoupOptions::default())
            .unwrap_err()
            .to_string()
            .contains("architectures")
    );
}
