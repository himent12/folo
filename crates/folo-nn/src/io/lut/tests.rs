use std::collections::BTreeMap;

use folo_core::{DType, Device, Tensor, f16};
use folo_test_support::TestDir;

use super::fast::Simd;
use super::*;
use crate::copy::nbytes;
use crate::io::file::PAR_VALIDATE_BYTES;
use crate::io::{
    self, FileKind, FloatDType, FoloFile, LoadOptions, Metadata, ModelConfig, ModelFile, Purpose,
};
use crate::test_device::{DEV, device, in_threads};
use crate::{Module, TensorKind};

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
    let mut buf = Vec::new();
    let n = data.len();
    io::safetensors::write(
        &mut buf,
        Some(&h),
        &[
            ("layer.bias".into(), Tensor::from_vec(vec![f16::ONE, f16::NEG_ONE], [2]).unwrap()),
            (name.into(), Tensor::from_vec(data, [n]).unwrap()),
        ],
    )
    .unwrap();
    buf
}

fn load(data: Vec<u8>) -> Result<ModelFile> {
    ModelFile::from_bytes(bytes(header(), "layer.weight", data))
}

#[allow(clippy::too_many_arguments)]
fn pack_lut_raw(
    bits: u8,
    escape: bool,
    group: u16,
    dims: [u32; 4],
    codebook: &[f16],
    scales: &[f32],
    codes: &[usize],
    mut literal_for: impl FnMut(usize) -> f16,
) -> Vec<u8> {
    let mut data = vec![bits, u8::from(escape)];
    data.extend(group.to_le_bytes());
    dims.into_iter().for_each(|d| data.extend(d.to_le_bytes()));
    codebook.iter().for_each(|v| data.extend(v.to_le_bytes()));
    scales.iter().for_each(|&s| data.extend(f16::from_f32(s).to_le_bytes()));
    let (start, bw, levels) = (data.len(), usize::from(bits), codebook.len());
    data.resize(start + (codes.len() * bw).div_ceil(8), 0);
    for (j, &c) in codes.iter().enumerate() {
        for b in 0..bw {
            let pos = j * bw + b;
            data[start + pos / 8] |= (((c >> b) & 1) << (pos % 8)) as u8;
        }
        if c == levels {
            data.extend(literal_for(j).to_le_bytes());
        }
    }
    data
}

// Separate bit-at-a-time writer, deliberately independent of the reservoir in decode.
fn block(bits: u8, escape: bool, conv: bool) -> (Vec<u8>, Vec<f16>) {
    let levels = (1usize << bits) - usize::from(escape);
    let codebook: Vec<f16> = (0..levels).map(|i| f16::from_f32(i as f32 * 0.125 - 1.0)).collect();
    let scales = [0.25, 1.5];
    let codes =
        [levels - 1, 3, if escape { levels } else { 2 }, 0, levels / 2, if escape { levels } else { 5 }];
    let lit = |j| if j == 2 { f16::from_bits(0x8001) } else { f16::MAX };
    let dims = if conv { [2u32, 1, 1, 3] } else { [2, 3, 0, 0] };
    let data = pack_lut_raw(bits, escape, 3, dims, &codebook, &scales, &codes, lit);
    let values = codes
        .iter()
        .enumerate()
        .map(|(j, &i)| if i == levels { lit(j) } else { f16::from_f32(codebook[i].to_f32() * scales[j / 3]) })
        .collect();
    (data, values)
}

#[test]
fn header_and_lazy_decode_preserve_order_literals_and_offsets() {
    for bits in 3..=8 {
        for escape in [false, true] {
            let (d, expected) = block(bits, escape, escape);
            let shape: &[usize] = if escape { &[2, 1, 1, 3] } else { &[2, 3] };
            let file = load(d.clone()).unwrap();
            let info = file.info("layer.weight").unwrap();
            assert!(!file.metadata().to_map().contains_key(MARKER));
            assert_eq!(
                (info.shape.as_slice(), info.dtype, info.offsets),
                (shape, FileDType::F16, (4, 4 + d.len()))
            );
            for _ in 0..2 {
                let t = file.tensor("layer.weight").unwrap();
                assert_eq!((t.dims(), t.to_vec::<f16>().unwrap()), (shape, expected.clone()));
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
    assert!(!f.metadata().fused && !f.metadata().to_map().contains_key(MARKER));
    assert_eq!(f.tensor("a.w3x3").unwrap().to_vec::<f16>().unwrap(), [f16::NEG_ONE; 18]);
    for (name, h, w) in [("a.w1x1", 1, 1), ("a.w3x1", 3, 1), ("a.w1x3", 1, 3)] {
        let t = f.tensor(name).unwrap();
        assert_eq!((t.dims(), t.to_vec::<f16>().unwrap()), (&[2, 1, h, w][..], vec![f16::ZERO; 2 * h * w]));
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

struct Target(Tensor, Tensor);
impl Module for Target {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("layer.bias", &self.0, TensorKind::Parameter);
        f("layer.weight", &self.1, TensorKind::Parameter);
    }
}

#[test]
fn invalid_late_block_leaves_earlier_targets_untouched() {
    for mut data in [block(5, true, false).0, matrix(4, true, 108), matrix(5, true, 128)] {
        data.extend([0, 0]); // A well-sized header with one unused literal.
        let file = load(data).unwrap();
        let shape = file.info("layer.weight").unwrap().shape.as_slice();
        for opts in [LoadOptions::strict(Purpose::Inference), LoadOptions::partial(Purpose::Inference)] {
            let target = Target(Tensor::zeros([2]), Tensor::zeros(shape));
            assert!(file.load(&target, &opts).unwrap_err().to_string().contains("unused literals"));
            assert_eq!((target.0.storage_version(), target.1.storage_version()), (0, 0));
        }
        // A transfer which skips the corrupt matrix can still load its selected bias.
        let smaller = Target(Tensor::zeros([2]), Tensor::zeros([1, 3]));
        file.load(&smaller, &LoadOptions::partial(Purpose::Inference)).unwrap();
        assert_eq!(smaller.0.to_vec::<f32>().unwrap(), [1., -1.]);
    }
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
    let cases: &[(&str, &[usize], bool, Option<u8>)] = &[
        // Depthwise PE convs, 1-D LayerScale/LayerNorm, tiny tensors, and FDR head stay uncompressed F16.
        ("backbone.hyper.pe.conv.weight", &[256, 1, 5, 5], false, None),
        ("backbone.area_attn.pe.conv.weight", &[512, 1, 7, 7], false, None),
        ("backbone.area_attn.gamma1", &[256], false, None),
        ("backbone.aifi0.norm1.weight", &[512], false, None),
        ("backbone.aifi0.gamma2", &[512], false, None),
        ("head.fdr.cls_proj.weight", &[64, 128, 1, 1], false, None),
        ("head.fdr.in_proj.weight", &[64, 72, 1, 1], false, None),
        ("head.fdr.box_delta.weight", &[64, 64, 1, 1], false, None),
        ("head.fdr.cls_delta.weight", &[80, 64, 1, 1], false, None),
        ("backbone.stem.conv.weight", &[64, 12, 1, 1], false, None),
        // Dense 4-D AreaAttention, 2-D AIFI, head, and v1 Nano weights pack at expected bit depths.
        ("backbone.area_attn.qkv.conv.weight", &[384, 128, 1, 1], false, Some(6)),
        ("backbone.area_attn.proj.conv.weight", &[128, 128, 1, 1], false, Some(8)),
        ("backbone.area_attn.ffn1.conv.weight", &[512, 256, 1, 1], false, Some(4)),
        ("backbone.aifi0.qkv.weight", &[768, 256], false, Some(4)),
        ("backbone.aifi0.proj.weight", &[256, 256], false, Some(5)),
        ("backbone.aifi0.ffn1.weight", &[1024, 512], false, Some(4)),
        ("head.cls.p3.out.weight", &[80, 128, 1, 1], false, Some(8)),
        ("head.box.p3.conv0.conv.weight", &[64, 256, 3, 3], false, Some(6)),
        ("backbone.down2.conv.weight", &[32, 16, 3, 3], true, Some(8)),
        ("backbone.stage5.cv1.conv.weight", &[256, 256, 1, 1], true, Some(6)),
        ("backbone.down5.conv.weight", &[256, 128, 3, 3], true, Some(5)),
    ];
    for &(name, shape, nano_v1, expected) in cases {
        assert_eq!(lut1_bits(name, shape, nano_v1), expected, "{name} {shape:?}");
    }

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

    let (f16_path, packed_path, repack_path) =
        (dir.join("model-f16.folo"), dir.join("model-lut1.folo"), dir.join("model-repack.folo"));
    io::safetensors::write_file(
        &f16_path,
        Some(&meta().to_map()),
        &[("layer.weight".into(), w_f16), ("layer.bias".into(), b_f16)],
    )
    .unwrap();
    let f16_file = ModelFile::open(&f16_path).unwrap();
    let summary = pack_lut1_file(&f16_file, &packed_path).unwrap();
    assert_eq!((summary.packed_tensors, summary.f16_tensors), (1, 1));
    drop(f16_file);

    let packed_file = ModelFile::open(&packed_path).unwrap();
    assert!(packed_file.is_packed());
    assert!(
        pack_lut1_file(&packed_file, &repack_path).unwrap_err().to_string().contains("already LUT1-packed")
    );
    drop(packed_file);
    assert!(
        pack_lut1_path(&packed_path, &repack_path).unwrap_err().to_string().contains("already LUT1-packed")
    );
    assert_eq!(pack_lut1_path(&f16_path, &f16_path).unwrap().packed_tensors, 1);
    assert!(ModelFile::open(&f16_path).unwrap().is_packed());
}

// Independent bit writer for multi-group matrices with subnormals, signed
// zeros, and runs of adjacent literals across code word and group boundaries.
fn matrix(bits: u8, escape: bool, group: usize) -> Vec<u8> {
    let (mask, levels) = ((1usize << bits) - 1, ((1usize << bits) - 1) + usize::from(!escape));
    let codebook: Vec<f16> = (0..levels)
        .map(|i| match i {
            0 => f16::from_bits(0x8000),
            1 => f16::from_bits(1),
            2 => f16::from_bits(0x8001),
            _ => f16::from_f32(i as f32 / 31.0 - 1.0),
        })
        .collect();
    let codes: Vec<usize> =
        (0..3 * group).map(|i| if (i + 1) % group < 2 { mask } else { (i * 17 + 3) & mask }).collect();
    pack_lut_raw(
        bits,
        escape,
        group as u16,
        [3, group as u32, 0, 0],
        &codebook,
        &[0.5, 1.5, 0.03125],
        &codes,
        |i| f16::from_bits(0x8000 | (i % 0x7c00) as u16), // finite for any size
    )
}

#[test]
fn strict_load_matches_scalar_bits_for_aligned_and_cross_byte_groups() {
    for bits in 3..=8 {
        for escape in [false, true] {
            for group in [1, 3, 64, 96, 108, 128] {
                let file = load(matrix(bits, escape, group)).unwrap();
                let data = matrix(bits, escape, group);
                let expected = scalar(Table::parse(&data).unwrap().0, &data).unwrap();
                let bits_of =
                    |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
                // A contiguous subview must update exactly its range and version.
                let storage = Tensor::ones([5, group]);
                let target = Target(Tensor::zeros([2]), storage.narrow(0, 1, 3).unwrap().requires_grad_());
                let version = storage.storage_version();
                file.load(&target, &LoadOptions::strict(Purpose::Inference)).unwrap();
                assert_eq!(storage.storage_version(), version + 1);
                assert_eq!(bits_of(&target.1), expected, "{bits} {escape} {group}");
                let half = file.tensor("layer.weight").unwrap();
                assert_eq!(bits_of(&half.to_dtype(DType::F32).unwrap()), expected, "{bits} {escape} {group}");
                for row in [0, 4] {
                    assert_eq!(storage.narrow(0, row, 1).unwrap().to_vec::<f32>().unwrap(), vec![1.; group]);
                }
            }
        }
    }
}

fn scalar(table: Table, data: &[u8]) -> Result<Vec<u32>> {
    let mut bits = Vec::new();
    table.visit(data, |v| bits.push(v.to_f32().to_bits()))?;
    Ok(bits)
}

/// The packed widths, each with the escape setting for which [`Packed::validate`] has a fast path.
const FAST: [(u8, bool); 6] = [(4, false), (4, true), (5, false), (5, true), (6, false), (8, false)];

/// Runs that end inside a vector, groups that start inside a byte, and groups larger than an unpacked run.
#[test]
fn every_group_size_expands_to_the_scalar_bits_with_and_without_simd() {
    for (bits, escape) in FAST {
        for group in (16..=70).chain([108, 127, 128, 1023, 1025, 2100]) {
            let data = matrix(bits, escape, group);
            let block = Packed::Lookup(Table::parse(&data).unwrap().0);
            let Packed::Lookup(table) = block else { unreachable!() };
            let expected = scalar(table, &data).unwrap();
            for simd in [None, Simd::detect()] {
                // The portable loop leaves small groups and those that start inside a byte to the scalar reader.
                let direct = simd.is_some() || (group >= 64 && group * usize::from(bits) % 8 == 0);
                let checked = block.validate_with(simd, &data).unwrap();
                assert_eq!(checked.is_some(), direct);
                let Some(checked) = checked else { continue };
                let (mut full, mut half) = (vec![f32::NAN; 3 * group], vec![f16::NAN; 3 * group]);
                checked.expand(&mut full);
                checked.expand(&mut half);
                for got in [full, half.into_iter().map(f16::to_f32).collect()] {
                    let got: Vec<u32> = got.into_iter().map(f32::to_bits).collect();
                    assert!(got == expected, "{bits} bits, escape {escape}, group {group}, {simd:?}");
                }
            }
        }
    }
}

#[test]
fn preflight_matches_scalar_for_each_payload_bit_flip() {
    // Groups of 17, 33 and 108 leave padding after the last code of some widths.
    let cases =
        FAST.into_iter().flat_map(|(bits, escape)| [17, 33, 96, 108].map(|group| (bits, escape, group)));
    for (bits, escape, group) in cases {
        let mut data = matrix(bits, escape, group);
        let (table, _) = Table::parse(&data).unwrap();
        let block = Packed::Lookup(table);
        let mut got = vec![0.; 3 * group];
        for bit in HEADER * 8..data.len() * 8 {
            data[bit / 8] ^= 1 << (bit % 8);
            let reference = scalar(table, &data).map_err(|e| e.to_string());
            for simd in [None, Simd::detect()] {
                let at = || format!("width {bits}, escape {escape}, group {group}, bit {bit}, {simd:?}");
                match (block.validate_with(simd, &data), &reference) {
                    (Ok(fast), Ok(expected)) => {
                        if let Some(fast) = fast {
                            fast.expand(&mut got);
                            assert!(got.iter().map(|v| v.to_bits()).eq(expected.iter().copied()), "{}", at());
                        }
                    }
                    (Err(got), Err(expected)) => assert_eq!(got.to_string(), *expected, "{}", at()),
                    (got, _) => panic!("{}: {:?}", at(), got.map(|fast| fast.is_some())),
                }
            }
            data[bit / 8] ^= 1 << (bit % 8);
        }
    }
}

#[test]
fn preflight_distinguishes_unused_and_selected_overflow_before_writes() {
    let mut data = matrix(4, false, 128);
    let (table, _) = Table::parse(&data).unwrap();
    // These multiply to exactly 65520, the tie which rounds to infinity.
    data[HEADER..HEADER + 2].copy_from_slice(&f16::from_f32(64512.).to_le_bytes());
    data[table.end_scales - 2..table.end_scales].copy_from_slice(&f16::from_f32(1.015625).to_le_bytes());
    data[table.end_scales..].fill(0x11);
    data[table.end_scales] = 0; // The coefficient is used, but with scale 0.5.
    let file = load(data.clone()).unwrap();
    let opts = LoadOptions::strict(Purpose::Inference);
    let target = Target(Tensor::zeros([2]), Tensor::zeros([3, 128]));
    file.load(&target, &opts).unwrap();
    assert_eq!(target.1.to_vec::<f32>().unwrap()[0], 32256.);
    *data.last_mut().unwrap() = 0x01;
    let file = load(data).unwrap();
    let untouched = Target(Tensor::zeros([2]), Tensor::zeros([3, 128]));
    assert!(file.load(&untouched, &opts).unwrap_err().to_string().contains("nonfinite LUT1 weight"));
    assert_eq!((untouched.0.storage_version(), untouched.1.storage_version()), (0, 0));
}

#[test]
fn direct_load_keeps_dtype_and_strided_copy_rules() {
    let file = load(matrix(5, true, 128)).unwrap();
    let expected = file.tensor("layer.weight").unwrap();
    let opts = LoadOptions::strict(Purpose::Inference);
    for weight in
        [Tensor::zeros([3, 128]).to_dtype(DType::F16).unwrap(), Tensor::zeros([128, 3]).t().unwrap()]
    {
        let target = Target(Tensor::zeros([2]), weight);
        file.load(&target, &opts).unwrap();
        assert_eq!(
            target.1.to_dtype(DType::F16).unwrap().to_vec::<f16>().unwrap(),
            expected.to_vec::<f16>().unwrap()
        );
    }
    let target = Target(Tensor::zeros([2]), Tensor::zeros([3, 128]).to_dtype(DType::U8).unwrap());
    assert!(matches!(file.load(&target, &opts), Err(Error::Load(_))));
    assert_eq!(target.0.storage_version(), 0);
    let report = file.load(&target, &LoadOptions::partial(Purpose::Inference)).unwrap();
    assert_eq!(
        (
            report.loaded.as_slice(),
            report.missing.as_slice(),
            &report.skipped[0].reason,
            target.1.storage_version()
        ),
        (
            &["layer.bias".into()][..],
            &["layer.weight".into()][..],
            &io::SkipReason::DTypeMismatch { file: "F16", model: DType::U8 },
            0
        )
    );
}

#[test]
fn preflight_reports_first_error_in_decode_order() {
    let mut data = matrix(5, true, 128);
    let (table, _) = Table::parse(&data).unwrap();
    let block = Packed::Lookup(table);
    let error = |data: &[u8]| block.validate(data).err().unwrap().to_string();
    // A bad literal in group one precedes a zero scale in group three.
    data[table.end_scales - 2..table.end_scales].fill(0);
    assert!(error(&data).contains("invalid LUT1 group scale"));
    data[table.end_codes..table.end_codes + 2].copy_from_slice(&f16::INFINITY.to_le_bytes());
    assert!(error(&data).contains("nonfinite LUT1 weight"));
    data[HEADER..HEADER + 2].copy_from_slice(&f16::NAN.to_le_bytes());
    assert!(error(&data).contains("nonfinite LUT1 coefficient"));
}

struct Net(Vec<(String, Tensor)>);
impl Module for Net {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        self.0.iter().for_each(|(n, t)| f(n, t, TensorKind::Parameter));
    }
}

/// Enough packed bytes that several threads validate them.
#[test]
fn parallel_validation_reports_the_first_bad_block_and_writes_nothing() {
    let group = 60_000;
    let good = matrix(8, false, group);
    let names: Vec<String> = (10..22).map(|i| format!("l{i}.weight")).collect();
    assert!(names.len() * good.len() >= PAR_VALIDATE_BYTES);
    let load = |threads, bad: &[(usize, usize)]| {
        let entry = |(i, name): (usize, &String)| {
            let mut data = good.clone();
            for &(_, at) in bad.iter().filter(|b| b.0 == i) {
                data[at..at + 2].copy_from_slice(&f16::NAN.to_le_bytes());
            }
            (name.clone(), Tensor::from_vec(data, [good.len()]).unwrap())
        };
        let mut buf = Vec::new();
        let entries: Vec<_> = names.iter().enumerate().map(entry).collect();
        io::safetensors::write(&mut buf, Some(&header()), &entries).unwrap();
        let file = ModelFile::from_bytes(buf).unwrap();
        let net = Net(names.iter().map(|n| (n.clone(), Tensor::zeros([3, group]))).collect());
        let done = in_threads(threads, || file.load(&net, &LoadOptions::strict(Purpose::Inference)));
        (done.map_err(|e| e.to_string()), net)
    };
    let (table, _) = Table::parse(&good).unwrap();
    let expected = scalar(table, &good).unwrap();
    for threads in [1, 4] {
        let (done, net) = load(threads, &[]);
        assert_eq!(done.unwrap().loaded, names);
        for (name, t) in &net.0 {
            assert!(
                t.to_vec::<f32>().unwrap().iter().map(|v| v.to_bits()).eq(expected.iter().copied()),
                "{name}"
            );
        }
        // The last scale of block 4 takes longer to find than the first coefficient of block 9.
        let (done, net) = load(threads, &[(9, HEADER), (4, table.end_scales - 2)]);
        assert!(done.unwrap_err().contains("invalid LUT1 group scale"));
        assert!(net.0.iter().all(|(_, t)| t.storage_version() == 0));
    }
}

/// More than 1 MiB of packed weights, so that they expand on several threads, and into device batches.
#[test]
fn packed_weights_load_the_same_in_parallel_and_on_a_device() {
    let _g = device(None);
    // 4 and 8 bits take the checked fast path, 3 bits the scalar decoder.
    let packed = [("a.weight", 4, true), ("b.weight", 8, false), ("c.weight", 3, true)];
    let mut entries: Vec<(String, Tensor)> = packed
        .iter()
        .map(|&(name, bits, escape)| {
            let data = matrix(bits, escape, 40_000);
            (name.to_string(), Tensor::from_slice(&data, [data.len()]).unwrap())
        })
        .collect();
    entries.push(("d.bias".into(), Tensor::from_vec(vec![f16::ONE, f16::NEG_ONE], [2]).unwrap()));
    let mut buf = Vec::new();
    io::safetensors::write(&mut buf, Some(&header()), &entries).unwrap();
    let file = ModelFile::from_bytes(buf).unwrap();
    assert!(file.is_packed());
    let names = ["a.weight", "b.weight", "c.weight", "d.bias"];
    let decoded = names.map(|n| file.tensor(n).unwrap().to_dtype(DType::F32).unwrap());
    let bits_of = |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert!(decoded.iter().map(nbytes).sum::<usize>() > 1 << 20);
    for (threads, to) in [(1, Device::Cpu), (4, Device::Cpu), (4, DEV)] {
        let zeros = |t: &Tensor| Tensor::zeros_with(t.shape(), DType::F32, to).unwrap();
        let net = Net(names.map(String::from).into_iter().zip(decoded.iter().map(zeros)).collect());
        in_threads(threads, || file.load(&net, &LoadOptions::strict(Purpose::Inference))).unwrap();
        for ((name, got), want) in net.0.iter().zip(&decoded) {
            assert!(bits_of(got) == bits_of(want), "{name}, {threads} threads, {to}");
        }
    }
}
