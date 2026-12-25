use std::collections::BTreeMap;

use folo_core::{DType, Tensor, f16};
use folo_test_support::TestDir;

use super::*;
use crate::io::{self, FileKind, FloatDType, FoloFile, Metadata, ModelConfig, ModelFile};

fn meta() -> Metadata {
    let mut m = Metadata::new(FileKind::Weights, ModelConfig::new("n", 1).unwrap(), vec!["ball".into()], 640)
        .unwrap();
    m.fused = true;
    m.dtype = FloatDType::F16;
    m
}

fn header() -> BTreeMap<String, String> {
    let mut h = meta().to_map();
    h.insert(MARKER.into(), "lut1".into());
    h
}

fn bytes(h: BTreeMap<String, String>, name: &str, data: Vec<u8>) -> Vec<u8> {
    let mut bytes = Vec::new();
    let n = data.len();
    io::safetensors::write(
        &mut bytes,
        Some(&h),
        &[
            ("layer.bias".to_owned(), Tensor::from_vec(vec![f16::ONE, f16::NEG_ONE], [2]).unwrap()),
            (name.to_owned(), Tensor::from_vec(data, [n]).unwrap()),
        ],
    )
    .unwrap();
    bytes
}

fn load(data: Vec<u8>) -> Result<ModelFile> {
    ModelFile::from_bytes(bytes(header(), "layer.weight", data))
}

// Separate bit-at-a-time writer, deliberately independent of the reservoir in decode.
fn block(bits: u8, escape: bool, conv: bool) -> (Vec<u8>, Vec<f16>) {
    let mut data = vec![bits, u8::from(escape), 3, 0];
    let dims = if conv { [2u32, 1, 1, 3] } else { [2, 3, 0, 0] };
    for d in dims {
        data.extend_from_slice(&d.to_le_bytes());
    }
    let levels = (1usize << bits) - usize::from(escape);
    let key = |i: usize| f16::from_f32(i as f32 * 0.125 - 1.0);
    for i in 0..levels {
        data.extend_from_slice(&key(i).to_le_bytes());
    }
    let scales = [0.25, 1.5];
    for s in scales {
        data.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    let start = data.len();
    data.resize(start + (6 * usize::from(bits)).div_ceil(8), 0);
    let mut values = Vec::new();
    let indices =
        [levels - 1, 3, if escape { levels } else { 2 }, 0, levels / 2, if escape { levels } else { 5 }];
    for (j, i) in indices.into_iter().enumerate() {
        for b in 0..usize::from(bits) {
            let pos = j * usize::from(bits) + b;
            data[start + pos / 8] |= (((i >> b) & 1) << (pos % 8)) as u8;
        }
        values.push(if i == levels {
            let v = if j == 2 { f16::from_bits(0x8001) } else { f16::MAX };
            data.extend_from_slice(&v.to_le_bytes());
            v
        } else {
            f16::from_f32(key(i).to_f32() * scales[j / 3])
        });
    }
    (data, values)
}

#[test]
fn header_and_lazy_decode_preserve_order_literals_and_offsets() {
    for bits in 3..=8 {
        for escape in [false, true] {
            let (d, expected) = block(bits, escape, escape);
            let shape: &[usize] = if escape { &[2, 1, 1, 3] } else { &[2, 3] };
            let file = load(d.clone()).unwrap();
            assert!(!file.metadata().to_map().contains_key(MARKER));
            let info = file.info("layer.weight").unwrap();
            assert_eq!(info.shape, shape);
            assert_eq!(info.dtype, FileDType::F16);
            assert_eq!(info.offsets, (4, 4 + d.len()));
            for _ in 0..2 {
                let t = file.tensor("layer.weight").unwrap();
                assert_eq!(t.dims(), shape);
                assert_eq!(t.to_vec::<f16>().unwrap(), expected);
            }
            assert_eq!(file.tensor("layer.bias").unwrap().to_vec::<f16>().unwrap(), [f16::ONE, f16::NEG_ONE]);
            assert!(file.tensor("missing").is_err());
        }
    }
}

#[test]
fn lut1_requires_native_fused_f16_detection_weights() {
    let d = block(5, true, true).0;
    let mut plain = header();
    plain.remove(MARKER);
    let original = bytes(plain, "layer.weight", d.clone());
    let unmarked = ModelFile::from_bytes(original).unwrap();
    assert_eq!(unmarked.tensor("layer.weight").unwrap().to_vec::<u8>().unwrap(), d);
    let packed = bytes(header(), "layer.weight", d.clone());
    assert!(ModelFile::import(packed, meta()).is_err());
    for (k, v) in [
        (MARKER, "other"),
        ("folo.task", "world"),
        ("folo.fused", "false"),
        ("folo.kind", "checkpoint"),
        ("folo.dtype", "F32"),
        ("folo.quant", "{}"),
    ] {
        let mut h = header();
        h.insert(k.into(), v.into());
        assert!(FoloFile::from_bytes(bytes(h, "layer.weight", d.clone())).is_err(), "{k}");
    }
    for k in ["layer.offset", "ema.layer.weight", "__reserved.weight"] {
        assert!(ModelFile::from_bytes(bytes(header(), k, d.clone())).is_err(), "{k}");
    }
}

fn init_header() -> BTreeMap<String, String> {
    let mut h = header();
    h.remove("folo.fused");
    h.insert(MARKER.into(), "lut1-init".into());
    h
}

#[test]
fn initializer_preserves_unfused_metadata_and_rebuilds_zero_strips_in_any_order() {
    let (mut data, _) = block(4, false, true);
    // Two 3x3 rows of repeated zero indices with three scales each.
    data[12] = 3;
    data.truncate(HEADER + 32);
    for _ in 0..6 {
        data.extend_from_slice(&f16::ONE.to_le_bytes());
    }
    data.extend([0; 9]);
    let n = data.len();
    assert!(ModelFile::from_bytes(bytes(header(), "a.w3x3", data.clone())).is_err());
    let strip = |s: &str| (s.to_owned(), Tensor::from_vec(Vec::<u8>::new(), [0]).unwrap());
    let entries = [
        strip("a.w3x1"),
        strip("a.w1x1"),
        ("a.w3x3".into(), Tensor::from_vec(data, [n]).unwrap()),
        strip("a.w1x3"),
    ];
    let mut buf = Vec::new();
    io::safetensors::write(&mut buf, Some(&init_header()), &entries).unwrap();
    let f = ModelFile::from_bytes(buf).unwrap();
    assert!(!f.metadata().fused);
    assert!(!f.metadata().to_map().contains_key(MARKER));
    assert_eq!(f.tensor("a.w3x3").unwrap().to_vec::<f16>().unwrap(), [f16::NEG_ONE; 18]);
    for (name, h, w) in [("a.w1x1", 1, 1), ("a.w3x1", 3, 1), ("a.w1x3", 1, 3)] {
        let t = f.tensor(name).unwrap();
        assert_eq!(t.dims(), [2, 1, h, w]);
        assert_eq!(t.to_vec::<f16>().unwrap(), vec![f16::ZERO; 2 * h * w]);
    }
}

#[test]
fn initializer_rejects_wrong_fusion_status_and_unbacked_zero_extents() {
    let mut h = init_header();
    let d = block(4, false, true).0;
    for meta in [header(), h.clone()] {
        assert!(ModelFile::from_bytes(bytes(meta, "a.w1x1", Vec::new())).is_err());
    }
    assert!(ModelFile::from_bytes(bytes(h.clone(), "layer.weight", d.clone())).is_ok());
    for conv in [false, true] {
        let wrong = block(4, false, conv).0;
        assert!(ModelFile::from_bytes(bytes(h.clone(), "a.w3x3", wrong)).is_err());
    }
    h.insert("folo.fused".into(), "true".into());
    assert!(ModelFile::from_bytes(bytes(h, "layer.weight", d.clone())).is_err());
    for (kernel, shape, name) in [
        ("a.w3x3", [2, 1, 1, 3], "a.w1x1"),
        ("b.w3x3", [2, 1, 3, 3], "a.w1x1"),
        ("a.w3x3", [2, 1, 3, 3], "a.gamma_id"),
        ("a.w3x3", [2, 1, 3, 3], "a.weight"),
    ] {
        let mut buf = Vec::new();
        let w = Tensor::from_vec(vec![f16::ONE; shape.iter().product()], shape).unwrap();
        io::safetensors::write(
            &mut buf,
            Some(&init_header()),
            &[
                (name.into(), Tensor::from_vec(Vec::<u8>::new(), [0]).unwrap()),
                (kernel.into(), w),
                ("b.weight".into(), Tensor::from_vec(d.clone(), [d.len()]).unwrap()),
            ],
        )
        .unwrap();
        assert!(ModelFile::from_bytes(buf).is_err(), "{name}");
    }
}

#[test]
fn reject_bad_headers_before_allocating_weight_storage() {
    let d = block(4, false, true).0;
    for n in 0..d.len() {
        assert!(load(d[..n].to_vec()).is_err(), "length {n}");
    }
    for (i, value) in [(0, 2), (0, 9), (1, 2), (2, 0), (2, 2), (4, 0), (8, 0), (12, 0), (16, 0)] {
        let mut bad = d.clone();
        bad[i] = value;
        assert!(load(bad).is_err(), "at {i}");
    }
    let mut bad = d.clone();
    bad[4..20].fill(255);
    assert!(load(bad).is_err());
    let mut bad = d;
    bad.extend([0, 0]);
    assert!(load(bad).is_err());
}

#[test]
fn invalid_late_block_leaves_earlier_targets_untouched() {
    use crate::io::{LoadOptions, Purpose};
    use crate::{Module, TensorKind};
    struct Target(Tensor, Tensor);
    impl Module for Target {
        fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
            f("layer.bias", &self.0, TensorKind::Parameter);
            f("layer.weight", &self.1, TensorKind::Parameter);
        }
    }
    let mut data = block(5, true, false).0;
    data.extend([0, 0]); // A well-sized header with one unused literal.
    let file = load(data).unwrap();
    for opts in [LoadOptions::strict(Purpose::Inference), LoadOptions::partial(Purpose::Inference)] {
        let target = Target(Tensor::zeros([2]), Tensor::zeros([2, 3]));
        assert!(file.load(&target, &opts).unwrap_err().to_string().contains("unused literals"));
        assert_eq!(target.0.to_vec::<f32>().unwrap(), [0.; 2]);
        assert_eq!(target.1.to_vec::<f32>().unwrap(), [0.; 6]);
    }
    // A transfer which skips the corrupt matrix can still load its selected bias.
    let smaller = Target(Tensor::zeros([2]), Tensor::zeros([1, 3]));
    file.load(&smaller, &LoadOptions::partial(Purpose::Inference)).unwrap();
    assert_eq!(smaller.0.to_vec::<f32>().unwrap(), [1., -1.]);
}

#[test]
fn reject_corrupt_payloads_on_demand() {
    let d = block(5, true, true).0;
    let check = |bad| assert!(load(bad).unwrap().tensor("layer.weight").is_err());
    let scales = HEADER + 62;
    for (at, v) in [
        (HEADER, f16::NAN),
        (scales, f16::ZERO),
        (scales, f16::NEG_ONE),
        (scales, f16::MAX),
        (d.len() - 2, f16::INFINITY),
    ] {
        let mut bad = d.clone();
        bad[at..at + 2].copy_from_slice(&v.to_le_bytes());
        check(bad);
    }
    let mut padding = d.clone();
    padding[d.len() - 5] |= 0x80;
    check(padding);
    check(d[..d.len() - 2].to_vec());
    let mut trailing = d;
    trailing.extend([0, 0]);
    check(trailing);
}

#[test]
fn lut1_bits_policy_and_pack_round_trip() {
    // Depthwise PE convs, 1-D LayerScale/LayerNorm, tiny tensors, and FDR head stay uncompressed F16.
    assert_eq!(lut1_bits("backbone.hyper.pe.conv.weight", &[256, 1, 5, 5], false), None);
    assert_eq!(lut1_bits("backbone.area_attn.pe.conv.weight", &[512, 1, 7, 7], false), None);
    assert_eq!(lut1_bits("backbone.area_attn.gamma1", &[256], false), None);
    assert_eq!(lut1_bits("backbone.aifi0.norm1.weight", &[512], false), None);
    assert_eq!(lut1_bits("backbone.aifi0.gamma2", &[512], false), None);
    assert_eq!(lut1_bits("head.fdr.cls_proj.weight", &[64, 128, 1, 1], false), None);
    assert_eq!(lut1_bits("head.fdr.in_proj.weight", &[64, 72, 1, 1], false), None);
    assert_eq!(lut1_bits("head.fdr.box_delta.weight", &[64, 64, 1, 1], false), None);
    assert_eq!(lut1_bits("head.fdr.cls_delta.weight", &[80, 64, 1, 1], false), None);
    assert_eq!(lut1_bits("backbone.stem.conv.weight", &[64, 12, 1, 1], false), None);

    // Dense 4-D AreaAttention and 2-D AIFI weights pack cleanly at expected bit depths.
    assert_eq!(lut1_bits("backbone.area_attn.qkv.conv.weight", &[384, 128, 1, 1], false), Some(6));
    assert_eq!(lut1_bits("backbone.area_attn.proj.conv.weight", &[128, 128, 1, 1], false), Some(8));
    assert_eq!(lut1_bits("backbone.area_attn.ffn1.conv.weight", &[512, 256, 1, 1], false), Some(4));
    assert_eq!(lut1_bits("backbone.aifi0.qkv.weight", &[768, 256], false), Some(4));
    assert_eq!(lut1_bits("backbone.aifi0.proj.weight", &[256, 256], false), Some(5));
    assert_eq!(lut1_bits("backbone.aifi0.ffn1.weight", &[1024, 512], false), Some(4));
    assert_eq!(lut1_bits("head.cls.p3.out.weight", &[80, 128, 1, 1], false), Some(8));
    assert_eq!(lut1_bits("head.box.p3.conv0.conv.weight", &[64, 256, 3, 3], false), Some(6));
    // v1 Nano allocation stays unchanged.
    assert_eq!(lut1_bits("backbone.down2.conv.weight", &[32, 16, 3, 3], true), Some(8));
    assert_eq!(lut1_bits("backbone.stage5.cv1.conv.weight", &[256, 256, 1, 1], true), Some(6));
    assert_eq!(lut1_bits("backbone.down5.conv.weight", &[256, 128, 3, 3], true), Some(5));

    // Pack and decode 2-D linear, 4-D conv, and all-zero matrices across bit widths.
    let mut rng = folo_core::rng::Rng::seed(101);
    for (shape, bits) in
        [(vec![64usize, 64], 4u8), (vec![64, 128], 5), (vec![64, 64, 1, 1], 6), (vec![32, 16, 3, 3], 8)]
    {
        let n: usize = shape.iter().product();
        let src: Vec<f32> = (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let packed = pack_lut1_block(&src, &shape, bits).unwrap();
        let file = load(packed).unwrap();
        assert!(file.is_packed());
        let decoded = file.tensor("layer.weight").unwrap();
        assert_eq!(decoded.dims(), shape.as_slice());
        let got: Vec<f32> = decoded.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        let rmse = (src.iter().zip(&got).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / n as f32).sqrt();
        assert!(rmse < 0.05, "bits={bits} shape={shape:?} rmse={rmse}");
    }
    // All-zero matrix (e.g. step-0 zero-init projection) round-trips to exact zeros.
    for bits in [4u8, 6, 8] {
        let zeros = vec![0.0f32; 64 * 64];
        let packed = pack_lut1_block(&zeros, &[64, 64], bits).unwrap();
        let got = load(packed).unwrap().tensor("layer.weight").unwrap().to_vec::<f16>().unwrap();
        assert!(got.iter().all(|&v| v == f16::ZERO), "bits={bits}");
    }
}

#[test]
fn pack_guards_repacking_uncompressed_validity_and_inplace_overwrite() {
    let dir = TestDir::new("lut1-pack-guards");
    let mut rng = folo_core::rng::Rng::seed(202);
    let w_data: Vec<f16> = (0..64 * 64).map(|_| f16::from_f32(rng.uniform(-0.5, 0.5))).collect();
    let w_f16 = Tensor::from_vec(w_data, [64, 64]).unwrap();
    let b_f16 = Tensor::from_vec(vec![f16::ONE; 64], [64]).unwrap();

    // Uncompressed non-finite, F16-overflowing, and non-float tensors are rejected.
    for (tag, bad) in [
        ("nan", Tensor::from_vec(vec![f32::NAN; 4], [4]).unwrap()),
        ("inf", Tensor::from_vec(vec![f32::INFINITY; 4], [4]).unwrap()),
        ("f16_overflow", Tensor::from_vec(vec![70_000.0f32; 4], [4]).unwrap()),
        ("u8", Tensor::from_vec(vec![1u8; 4], [4]).unwrap()),
    ] {
        let tensors = vec![("layer.weight".into(), w_f16.clone()), ("layer.bias".into(), bad)];
        assert!(pack_lut1_bytes(&meta(), &tensors).is_err(), "expected error for {tag}");
    }

    // Write an ordinary fused F16 file, pack it, and reject re-packing via both file & path APIs.
    let f16_path = dir.join("model-f16.folo");
    let packed_path = dir.join("model-lut1.folo");
    let repack_path = dir.join("model-repack.folo");
    io::safetensors::write_file(
        &f16_path,
        Some(&meta().to_map()),
        &[("layer.weight".into(), w_f16), ("layer.bias".into(), b_f16)],
    )
    .unwrap();

    let f16_file = ModelFile::open(&f16_path).unwrap();
    let summary = pack_lut1_file(&f16_file, &packed_path).unwrap();
    assert_eq!(summary.packed_tensors, 1);
    assert_eq!(summary.f16_tensors, 1);
    drop(f16_file);

    let packed_file = ModelFile::open(&packed_path).unwrap();
    assert!(packed_file.is_packed());
    let err = pack_lut1_file(&packed_file, &repack_path).unwrap_err();
    assert!(err.to_string().contains("already LUT1-packed"), "unexpected error: {err}");
    drop(packed_file);

    let err_path = pack_lut1_path(&packed_path, &repack_path).unwrap_err();
    assert!(err_path.to_string().contains("already LUT1-packed"), "unexpected error: {err_path}");

    // In-place overwrite (`src == dest`) works safely even with Windows memory mapping.
    let inplace = pack_lut1_path(&f16_path, &f16_path).unwrap();
    assert_eq!(inplace.packed_tensors, 1);
    assert!(ModelFile::open(&f16_path).unwrap().is_packed());
}
