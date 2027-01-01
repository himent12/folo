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
        Self {
            w: Tensor::from_vec(w, [2, 2]).unwrap().requires_grad_(),
            b: Tensor::from_vec(b, [2]).unwrap().requires_grad_(),
            steps: Tensor::from_vec(vec![steps], folo_core::Shape::scalar()).unwrap(),
        }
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

fn write_net(dir: &TestDir, name: &str, meta: &Metadata, w: Vec<f32>, b: Vec<f32>, steps: i64) -> PathBuf {
    let path = dir.join(name);
    save_weights(&path, meta, &SimpleNet::new(w, b, steps)).unwrap();
    path
}

/// Flips a bit of the tensor `name`. The same call again makes the file whole.
fn flip(path: &Path, name: &str) {
    let at = FoloFile::open(path).unwrap().info(name).unwrap().offsets.0;
    let mut bytes = std::fs::read(path).unwrap();
    let data = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    bytes[data + at] ^= 1;
    std::fs::write(path, bytes).unwrap();
}

fn assert_net_vals(
    file: &ModelFile,
    want_w: &[f32],
    want_b: &[f32],
    want_steps: Option<i64>,
    tol: Option<f32>,
) {
    let (w, b) = (
        file.tensor("layer.weight").unwrap().to_vec::<f32>().unwrap(),
        file.tensor("layer.bias").unwrap().to_vec::<f32>().unwrap(),
    );
    assert_eq!((w.len(), b.len()), (want_w.len(), want_b.len()));
    match tol {
        Some(t) => assert!(w.iter().zip(want_w).chain(b.iter().zip(want_b)).all(|(g, w)| (g - w).abs() < t)),
        None => assert_eq!((w.as_slice(), b.as_slice()), (want_w, want_b)),
    }
    if let Some(s) = want_steps {
        assert_eq!(file.tensor("layer.num_batches_tracked").unwrap().item::<i64>().unwrap(), s);
    }
}

fn write_unit_net(dir: &TestDir, name: &str, meta: &Metadata) -> PathBuf {
    write_net(dir, name, meta, vec![1.0; 4], vec![0.0; 2], 1)
}

fn soup_pair(a: &Path, b: &Path, out: &Path, opts: &SoupOptions) -> Result<SoupSummary> {
    soup_files(&[(a.to_path_buf(), 1.0), (b.to_path_buf(), 1.0)], out, opts)
}

fn soup_pair_err(a: &Path, b: &Path, out: &Path, opts: &SoupOptions, needle: &str) {
    let err = soup_pair(a, b, out, opts).unwrap_err();
    assert!(err.to_string().contains(needle), "expected `{needle}` in `{err}`");
}

#[test]
fn uniform_two_way_and_weighted_three_way_math() {
    let dir = TestDir::new("soup-math");
    let mut meta = detect_meta("n", &["cat", "dog"]);
    meta.extra.insert(Metadata::START_RECORD.into(), "ab".repeat(32));
    let a = write_net(&dir, "a.folo", &meta, vec![1.0, 2.0, 3.0, 4.0], vec![10.0, -2.0], 10);
    let b = write_net(&dir, "b.folo", &meta, vec![5.0, 6.0, 7.0, 8.0], vec![20.0, 6.0], 25);
    let c = write_net(&dir, "c.folo", &meta, vec![9.0, 14.0, 19.0, 24.0], vec![40.0, 14.0], 15);

    let out2 = dir.join("soup2.folo");
    let s2 = soup_pair(&a, &b, &out2, &SoupOptions::default()).unwrap();
    assert_eq!(
        (&s2.weights, &s2.sources, s2.float_tensors, s2.non_float_tensors, s2.tensors_written, s2.fused),
        (&vec![0.5, 0.5], &vec![Source::Model, Source::Model], 2, 1, 3, false)
    );
    assert!(s2.bytes > 0);
    let opened = ModelFile::open(&out2).unwrap();
    assert_eq!(
        (opened.metadata().kind, opened.metadata().classes.as_slice(), opened.metadata().imgsz),
        (FileKind::Weights, &["cat".to_string(), "dog".to_string()][..], 640)
    );
    let extra = &opened.metadata().extra;
    assert!(extra.contains_key("folo.soup") && !extra.contains_key(Metadata::START_RECORD));
    assert_net_vals(&opened, &[3.0, 4.0, 5.0, 6.0], &[15.0, 2.0], Some(25), None);

    let out3 = dir.join("soup3.folo");
    let s3 = soup_files(&[(a, 1.0), (b, 2.0), (c, 1.0)], &out3, &SoupOptions::default()).unwrap();
    assert_eq!(s3.weights, vec![0.25, 0.5, 0.25]);
    assert_net_vals(
        &ModelFile::open(&out3).unwrap(),
        &[5.0, 7.0, 9.0, 11.0],
        &[22.5, 6.0],
        Some(25),
        Some(1e-6),
    );
}

#[test]
fn ema_preference_mixed_ema_plain_and_bf16_f16_support() {
    let dir = TestDir::new("soup-ema-dtypes");
    let meta = detect_meta("n", &["obj"]);
    let (c1, c2) = (dir.join("c1.folo"), dir.join("c2.folo"));
    write_ckpt(
        &c1,
        &meta,
        &SimpleNet::new(vec![0.0; 4], vec![0.0; 2], 5),
        Some(&SimpleNet::new(vec![10.0; 4], vec![20.0; 2], 5)),
    );
    write_ckpt(
        &c2,
        &meta,
        &SimpleNet::new(vec![2.0; 4], vec![4.0; 2], 8),
        Some(&SimpleNet::new(vec![30.0; 4], vec![40.0; 2], 8)),
    );
    let plain = write_net(&dir, "plain.folo", &meta, vec![50.0; 4], vec![60.0; 2], 12);

    for (name, inputs, opts, want_src, want_w, want_b, want_steps) in [
        ("ema.folo", [&c1, &c2], SoupOptions::default(), [Source::Ema, Source::Ema], 20.0, 30.0, Some(8)),
        (
            "mix_ema_plain.folo",
            [&c1, &plain],
            SoupOptions::default(),
            [Source::Ema, Source::Model],
            30.0,
            40.0,
            Some(12),
        ),
        (
            "live.folo",
            [&c1, &c2],
            SoupOptions { use_ema: false, fuse_bn: false },
            [Source::Model, Source::Model],
            1.0,
            2.0,
            None,
        ),
    ] {
        let out = dir.join(name);
        let s = soup_pair(inputs[0], inputs[1], &out, &opts).unwrap();
        assert_eq!(s.sources, want_src);
        assert_net_vals(&ModelFile::open(&out).unwrap(), &[want_w; 4], &[want_b; 2], want_steps, None);
    }

    let (f16_path, bf16_path, mut m_f16) = (dir.join("in_f16.folo"), dir.join("in_bf16.folo"), meta.clone());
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
    soup_pair(&f16_path, &bf16_path, &out_mixed, &SoupOptions::default()).unwrap();
    let f_mixed = ModelFile::open(&out_mixed).unwrap();
    assert_eq!(
        (f_mixed.metadata().dtype, f_mixed.tensor("w").unwrap().to_vec::<f32>().unwrap()),
        (FloatDType::F32, vec![4.0, 6.0])
    );
}

#[test]
fn fuse_bn_already_fused_folo2_rejection_and_inplace_overwrite() {
    let dir = TestDir::new("soup-fuse-inplace");
    let meta = detect_meta("n", &["a"]);
    let build = |seed: u64| {
        Sequential::new()
            .push_named("stem", ConvBnAct::new(3, 4, 3, 1, 1, Activation::Silu, &mut Rng::seed(seed)))
    };
    let (p1, p2) = (dir.join("m1.folo"), dir.join("m2.folo"));
    save_weights(&p1, &meta, &build(1)).unwrap();
    save_weights(&p2, &meta, &build(2)).unwrap();

    let (out_unfused, out_fused, out_fused2) =
        (dir.join("unfused.folo"), dir.join("fused.folo"), dir.join("fused_again.folo"));
    let s_unfused = soup_pair(&p1, &p2, &out_unfused, &SoupOptions::default()).unwrap();
    let f_unfused = ModelFile::open(&out_unfused).unwrap();
    assert!(!s_unfused.fused && !f_unfused.metadata().fused && f_unfused.info("stem.bn.weight").is_some());

    let fuse_opts = SoupOptions { use_ema: true, fuse_bn: true };
    let s_fused = soup_pair(&p1, &p2, &out_fused, &fuse_opts).unwrap();
    assert!(s_fused.fused && s_fused.tensors_written < s_unfused.tensors_written);
    let f_fused = ModelFile::open(&out_fused).unwrap();
    assert!(
        f_fused.metadata().fused
            && f_fused.info("stem.conv.weight").is_some()
            && f_fused.info("stem.conv.bias").is_some()
            && f_fused.info("stem.bn.weight").is_none()
    );
    drop(f_fused);

    let s_fused2 = soup_pair(&out_fused, &out_fused, &out_fused2, &fuse_opts).unwrap();
    assert!(s_fused2.fused && s_fused2.tensors_written == s_fused.tensors_written);
    assert!(ModelFile::open(&out_fused2).unwrap().metadata().fused);

    let v2_meta =
        Metadata::new(FileKind::Weights, ModelConfig::new_v2("n", 1).unwrap(), vec!["a".into()], 640)
            .unwrap();
    let (v2_a, v2_b) =
        (write_unit_net(&dir, "v2_a.folo", &v2_meta), write_unit_net(&dir, "v2_b.folo", &v2_meta));
    let missing_dir = dir.join("never_created");
    soup_pair_err(&v2_a, &v2_b, &missing_dir.join("v2_fused.folo"), &fuse_opts, "folo2");
    assert!(!missing_dir.exists(), "failed soup must not create output parent directory");

    let a_inplace = write_net(&dir, "inplace_a.folo", &meta, vec![2.0; 4], vec![4.0; 2], 3);
    let b_inplace = write_net(&dir, "inplace_b.folo", &meta, vec![6.0; 4], vec![8.0; 2], 9);
    soup_pair(&a_inplace, &b_inplace, &a_inplace, &SoupOptions::default()).unwrap();
    assert_net_vals(&ModelFile::open(&a_inplace).unwrap(), &[4.0; 4], &[6.0; 2], Some(9), None);
}

#[test]
fn rejects_non_finite_inputs_f64_overflow_and_corrupt_bn_fusion() {
    let dir = TestDir::new("soup-nonfinite");
    let meta = detect_meta("n", &["a"]);
    let ok_path = write_unit_net(&dir, "ok.folo", &meta);
    let nan_path = write_net(&dir, "nan.folo", &meta, vec![1.0, f32::NAN, 1.0, 1.0], vec![0.0; 2], 1);
    let inf_path = write_net(&dir, "inf.folo", &meta, vec![1.0, f32::INFINITY, 1.0, 1.0], vec![0.0; 2], 1);

    let out = dir.join("never").join("out.folo");
    for bad in [&nan_path, &inf_path] {
        let err = soup_pair(&ok_path, bad, &out, &SoupOptions::default()).unwrap_err().to_string();
        assert!(err.contains("non-finite") && err.contains("layer.weight"), "{err}");
        assert!(!out.parent().unwrap().exists(), "must not create parent dir on non-finite input");
    }

    let (f64_a, f64_b) = (dir.join("f64_a.folo"), dir.join("f64_b.folo"));
    let big_bytes: Vec<u8> = [1e300f64, 1e300f64].into_iter().flat_map(f64::to_le_bytes).collect();
    write_raw_single_tensor(&f64_a, &meta, "w", "F64", &[2], &big_bytes);
    write_raw_single_tensor(&f64_b, &meta, "w", "F64", &[2], &big_bytes);
    soup_pair_err(&f64_a, &f64_b, &out, &SoupOptions::default(), "overflowed F32");
    assert!(!out.exists());

    let (bn_a, bn_b) = (dir.join("bn_a.folo"), dir.join("bn_b.folo"));
    let bn_tensors = vec![
        ("stem.conv.weight".into(), Tensor::from_vec(vec![1.0f32; 9], [1, 1, 3, 3]).unwrap()),
        ("stem.bn.weight".into(), Tensor::from_vec(vec![1.0f32], [1]).unwrap()),
        ("stem.bn.bias".into(), Tensor::from_vec(vec![0.0f32], [1]).unwrap()),
        ("stem.bn.running_mean".into(), Tensor::from_vec(vec![0.0f32], [1]).unwrap()),
        ("stem.bn.running_var".into(), Tensor::from_vec(vec![-1.0f32], [1]).unwrap()),
    ];
    for p in [&bn_a, &bn_b] {
        safetensors::write_file(p, Some(&meta.to_map()), &bn_tensors).unwrap();
    }
    soup_pair_err(&bn_a, &bn_b, &out, &SoupOptions { use_ema: true, fuse_bn: true }, "non-finite");
    assert!(!out.exists());
}

#[test]
fn coco_fit_metadata_inheritance_is_order_independent() {
    let dir = TestDir::new("soup-coco-fit");
    let plain_meta = detect_meta("n", &["person"]);
    let mut fit_meta = plain_meta.clone();
    fit_meta.extra.insert("folo.coco_fit".into(), "true".into());

    let (fit_a, fit_b, plain) = (
        write_unit_net(&dir, "fit_a.folo", &fit_meta),
        write_unit_net(&dir, "fit_b.folo", &fit_meta),
        write_unit_net(&dir, "plain.folo", &plain_meta),
    );
    for (name, a, b, want) in [
        ("fit_then_plain.folo", &fit_a, &plain, None),
        ("plain_then_fit.folo", &plain, &fit_a, None),
        ("both_fit.folo", &fit_a, &fit_b, Some("true")),
    ] {
        let out = dir.join(name);
        soup_pair(a, b, &out, &SoupOptions::default()).unwrap();
        assert_eq!(
            ModelFile::open(&out).unwrap().metadata().extra.get("folo.coco_fit").map(String::as_str),
            want
        );
    }
}

#[test]
fn rejects_invalid_inputs_weights_metadata_shapes_quant_and_lut() {
    let dir = TestDir::new("soup-errors");
    let meta = detect_meta("n", &["cat", "dog"]);
    let (a_path, b_path, out, opts) = (
        write_unit_net(&dir, "a.folo", &meta),
        write_unit_net(&dir, "b.folo", &meta),
        dir.join("out.folo"),
        SoupOptions::default(),
    );
    assert!(
        soup_files(&[(a_path.clone(), 1.0)], &out, &opts).unwrap_err().to_string().contains("at least 2")
    );
    for bad_w in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let err = soup_files(&[(a_path.clone(), 1.0), (b_path.clone(), bad_w)], &out, &opts).unwrap_err();
        assert!(err.to_string().contains("finite and > 0"), "{bad_w}: {err}");
    }

    let diff_cls = write_unit_net(&dir, "diff_cls.folo", &detect_meta("n", &["cat", "bird"]));
    let diff_cfg = write_unit_net(&dir, "diff_cfg.folo", &detect_meta("s", &["cat", "dog"]));
    let mut m_fused = meta.clone();
    m_fused.fused = true;
    let fused_path = write_unit_net(&dir, "fused.folo", &m_fused);
    let diff_shape = dir.join("diff_shape.folo");
    safetensors::write_file(
        &diff_shape,
        Some(&meta.to_map()),
        &[
            ("layer.weight".into(), Tensor::zeros([3, 2])),
            ("layer.bias".into(), Tensor::zeros([2])),
            (
                "layer.num_batches_tracked".into(),
                Tensor::from_vec(vec![1i64], folo_core::Shape::scalar()).unwrap(),
            ),
        ],
    )
    .unwrap();
    let mut m_quant = meta.clone();
    m_quant.extra.insert("folo.quant".into(), "{}".into());
    let quant_path = write_unit_net(&dir, "quant.folo", &m_quant);

    let lut_path = dir.join("lut.folo");
    let mut m_lut = meta;
    (m_lut.fused, m_lut.dtype) = (true, FloatDType::F16);
    let mut h: BTreeMap<String, String> = m_lut.to_map();
    h.insert("folo.packing".into(), "lut1".into());
    let packed = crate::io::lut::pack_lut1_block(&[0.1f32; 6], &[2, 3], 4).unwrap();
    safetensors::write_file(
        &lut_path,
        Some(&h),
        &[
            ("layer.bias".into(), Tensor::from_vec(vec![f16::ONE, f16::NEG_ONE], [2]).unwrap()),
            ("layer.weight".into(), Tensor::from_vec(packed.clone(), [packed.len()]).unwrap()),
        ],
    )
    .unwrap();
    assert!(ModelFile::open(&lut_path).unwrap().is_packed());

    for (other, needle) in [
        (&diff_cls, "class"),
        (&diff_cfg, "architectures"),
        (&fused_path, "fused"),
        (&diff_shape, "shape mismatch"),
        (&quant_path, "quantized"),
        (&lut_path, "LUT-packed"),
    ] {
        soup_pair_err(&a_path, other, &out, &opts, needle);
    }
    assert!(!out.exists(), "failed soup must not write output");
}

#[test]
fn soup_to_bytes_matches_soup_files_byte_for_byte() {
    let dir = TestDir::new("soup-to-bytes");
    let meta = detect_meta("n", &["cat", "dog"]);
    let a = write_net(&dir, "a.folo", &meta, vec![1.0, 2.0, 3.0, 4.0], vec![10.0, -2.0], 10);
    let b = write_net(&dir, "b.folo", &meta, vec![5.0, 6.0, 7.0, 8.0], vec![20.0, 6.0], 25);

    let out = dir.join("disk.folo");
    let inputs = [(a, 3.0), (b, 1.0)];
    let opts = SoupOptions::default();
    let disk = soup_files(&inputs, &out, &opts).unwrap();
    let (mem_bytes, mem) = soup_to_bytes(&inputs, &opts).unwrap();

    assert_eq!(mem_bytes, std::fs::read(&out).unwrap());
    assert_eq!(
        (mem.bytes, &mem.weights, &mem.sources, mem.tensors_written, &mem.arch, &mem.task, mem.fused),
        (disk.bytes, &disk.weights, &disk.sources, disk.tensors_written, &disk.arch, &disk.task, false)
    );
    assert!(mem.output.as_os_str().is_empty());
}

#[test]
fn soup_to_bytes_allow_single_and_validate_soup_inputs() {
    let dir = TestDir::new("soup-single-and-validate");
    let (mut meta, ckpt) = (detect_meta("n", &["cat", "dog"]), dir.join("ckpt.folo"));
    meta.extra.insert("folo.coco_fit".into(), "true".into());
    let (w0, b0) = (vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0]);
    write_ckpt(
        &ckpt,
        &meta,
        &SimpleNet::new(w0.clone(), b0.clone(), 7),
        Some(&SimpleNet::new(vec![10.0, 20.0, 30.0, 40.0], vec![50.0, 60.0], 7)),
    );
    let plain = write_net(&dir, "plain.folo", &meta, w0.clone(), b0.clone(), 7);
    let diff_arch =
        write_net(&dir, "diff_arch.folo", &detect_meta("s", &["cat", "dog"]), w0.clone(), b0.clone(), 7);
    let def = SoupOptions::default();
    assert!(soup_to_bytes(&[(ckpt.clone(), 1.0)], &def).unwrap_err().to_string().contains("at least 2"));
    assert!(soup_to_bytes_allow_single(&[], &def).unwrap_err().to_string().contains("at least 1"));

    let (ema_bytes, ema_sum) = soup_to_bytes_allow_single(&[(ckpt.clone(), 1.0)], &def).unwrap();
    assert_eq!((ema_sum.weights, ema_sum.sources), (vec![1.0], vec![Source::Ema]));
    let ema_file = ModelFile::from_bytes(ema_bytes).unwrap();
    assert_eq!(
        (
            ema_file.metadata().kind,
            ema_file.has_ema(),
            ema_file.metadata().extra.get("folo.coco_fit").map(String::as_str)
        ),
        (FileKind::Weights, false, Some("true"))
    );
    assert_net_vals(&ema_file, &[10.0, 20.0, 30.0, 40.0], &[50.0, 60.0], None, None);
    let prov: serde_json::Value = serde_json::from_str(&ema_file.metadata().extra["folo.soup"]).unwrap();
    assert_eq!(
        (&prov["inputs"], &prov["weights"], &prov["sources"]),
        (&serde_json::json!(["ckpt.folo"]), &serde_json::json!([1.0]), &serde_json::json!(["ema"]))
    );

    let (live_bytes, live_sum) =
        soup_to_bytes_allow_single(&[(ckpt.clone(), 1.0)], &SoupOptions { use_ema: false, fuse_bn: false })
            .unwrap();
    assert_eq!(live_sum.sources, vec![Source::Model]);
    assert_net_vals(&ModelFile::from_bytes(live_bytes).unwrap(), &w0, &b0, None, None);

    validate_soup_inputs(&[ckpt.clone(), plain], &def).unwrap();
    assert!(validate_soup_inputs(std::slice::from_ref(&ckpt), &def).is_err());
    assert!(
        validate_soup_inputs(&[ckpt, diff_arch], &def).unwrap_err().to_string().contains("architectures")
    );
}

/// The blockwise average has the bits of one `f64` pass over whole tensors, for every float dtype and at block edges.
#[test]
fn blockwise_average_has_the_bits_of_one_pass() {
    let mut rng = Rng::seed(11);
    let path = Path::new("in.folo");
    for numel in [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 7] {
        let mut draw = || -> Vec<f32> {
            (0..numel).map(|i| if i % 97 == 0 { -0.0 } else { rng.uniform(-3.0, 3.0) }).collect()
        };
        let (a, b, c, d) = (draw(), draw(), draw(), draw());
        let half: Vec<f16> = b.iter().map(|&v| f16::from_f32(v)).collect();
        let brain: Vec<u16> = c.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let bytes: [Vec<u8>; 4] = [
            a.iter().flat_map(|v| v.to_le_bytes()).collect(),
            half.iter().flat_map(|v| v.to_le_bytes()).collect(),
            brain.iter().flat_map(|v| v.to_le_bytes()).collect(),
            d.iter().flat_map(|&v| (f64::from(v) / 3.0).to_le_bytes()).collect(),
        ];
        let weights = [0.4, 0.3, 0.2, 0.1];
        let dtypes = [FileDType::F32, FileDType::F16, FileDType::BF16, FileDType::F64];
        let inputs: Vec<_> = (0..4).map(|i| (path, dtypes[i], bytes[i].as_slice(), weights[i])).collect();
        let want: Vec<u32> = (0..numel)
            .map(|i| {
                let brain = f32::from_bits(u32::from(brain[i]) << 16);
                let values = [a[i].into(), half[i].to_f32().into(), brain.into(), f64::from(d[i]) / 3.0];
                let sum = values.iter().zip(weights).fold(0.0f64, |acc, (v, w)| acc + w * v);
                (sum as f32).to_bits()
            })
            .collect();
        let got = average_float("t", &[numel], numel, &inputs).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "{numel} elements");

        // A non-finite value in the last element of any input is found.
        for (i, special) in [f64::NAN, f64::INFINITY].into_iter().enumerate().filter(|_| numel > 0) {
            let mut bad = bytes[3 * i].clone();
            let end = bad.len();
            if i == 0 {
                bad[end - 4..].copy_from_slice(&(special as f32).to_le_bytes());
            } else {
                bad[end - 8..].copy_from_slice(&special.to_le_bytes());
            }
            let mut inputs = inputs.clone();
            inputs[3 * i].2 = &bad;
            let err = average_float("t", &[numel], numel, &inputs).unwrap_err().to_string();
            assert!(err.contains("non-finite value"), "{err}");
        }
    }
}

#[test]
fn every_opening_finds_a_damaged_checkpoint() {
    let dir = TestDir::new("soup-damaged");
    let (meta, net) = (detect_meta("n", &["cat"]), |x: f32| SimpleNet::new(vec![x; 4], vec![x; 2], 7));
    let inputs = ["a.folo", "b.folo"].map(|name| {
        let path = dir.join(name);
        write_ckpt(&path, &meta, &net(1.0), Some(&net(2.0)));
        (path, 1.0)
    });
    let paths = inputs.each_ref().map(|(path, _)| path.clone());
    for (use_ema, name) in [(true, "ema.layer.weight"), (false, "layer.weight")] {
        let opts = SoupOptions { use_ema, fuse_bn: false };
        validate_soup_inputs(&paths, &opts).unwrap();
        // The file changes after the first look at it.
        flip(&paths[1], name);
        let errors = [validate_soup_inputs(&paths, &opts).err(), soup_to_bytes(&inputs, &opts).err()];
        for error in errors {
            let message = error.expect("refused").to_string();
            assert!(message.contains("b.folo does not match its checksum"), "{message}");
        }
        flip(&paths[1], name);
        soup_to_bytes(&inputs, &opts).unwrap();
    }
}
