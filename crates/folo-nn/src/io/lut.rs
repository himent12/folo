//! Storage for fused detector weights. The on-disk tensor is a byte vector.
//! Model loading exposes its logical F16 shape and keeps the physical offsets.
use super::safetensors::{Container, FileDType, TensorInfo};
use super::{Namespace, ensure_err};
use crate::{Error, Result};
use folo_core::{Tensor, f16};

const MARKER: &str = "folo.packing";
const HEADER: usize = 20;

/// Maps tensor indices to their packed representation. Empty for ordinary files.
#[derive(Debug, Clone, Copy)]
pub(super) struct Packed {
    bits: u8,
    group: usize,
    levels: usize,
    end_scales: usize,
    end_codes: usize,
}

fn invalid() -> Error {
    Error::Load("invalid LUT1 weight block".to_owned())
}

/// Interpret only files explicitly advertising the codec. The metadata of the
/// decoded weights carries no packing marker, including on export.
pub(super) fn prepare(
    container: &mut Container,
    bytes: &[u8],
    imported: bool,
) -> Result<Vec<Option<Packed>>> {
    let Some(raw) = container.metadata.as_mut() else {
        return Ok(Vec::new());
    };
    let Some(tag) = raw.remove(MARKER) else {
        return Ok(Vec::new());
    };
    ensure_err!(tag == "lut1", Metadata, "unsupported {MARKER} value {tag:?}");
    let value = |k: &str| raw.get(k).map(String::as_str);
    ensure_err!(
        !imported
            && matches!(value("folo.task"), None | Some("detect"))
            && value("folo.kind") == Some("weights")
            && value("folo.fused") == Some("true")
            && value("folo.dtype") == Some("F16")
            && !raw.contains_key("folo.quant"),
        Metadata,
        "LUT1 requires native fused F16 detector weights"
    );
    let mut layouts = Vec::with_capacity(container.tensors.len());
    for i in 0..container.tensors.len() {
        let info = &container.tensors[i];
        ensure_err!(Namespace::of(&info.name) == Namespace::Model, Metadata, "LUT1 expects model tensors");
        if info.dtype == FileDType::F16 {
            layouts.push(None);
            continue;
        }
        ensure_err!(
            info.dtype == FileDType::U8 && info.shape.len() == 1 && info.name.ends_with(".weight"),
            Metadata,
            "LUT1 expects an F16 tensor or a packed weight vector for {}",
            info.name
        );
        let (desc, shape) = Packed::parse(container.data(bytes, info))?;
        let info = &mut container.tensors[i];
        info.dtype = FileDType::F16;
        info.shape = shape;
        layouts.push(Some(desc));
    }
    ensure_err!(layouts.iter().any(Option::is_some), Metadata, "no packed tensor in LUT1 file");
    Ok(layouts)
}

impl Packed {
    fn parse(data: &[u8]) -> Result<(Self, Vec<usize>)> {
        let header = data.get(..HEADER).ok_or_else(invalid)?;
        let (bits, escape, group) =
            (header[0], header[1], u16::from_le_bytes([header[2], header[3]]) as usize);
        let read = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap()) as usize;
        let (m, n, h, w) = (read(4), read(8), read(12), read(16));
        ensure_err!(
            (3..=8).contains(&bits) && escape <= 1 && group > 0 && m > 0 && n > 0 && (h == 0) == (w == 0),
            Load,
            "invalid LUT1 dimensions, group, bit depth or escape flag"
        );
        let shape = if h == 0 { vec![m, n] } else { vec![m, n, h, w] };
        let len = shape.iter().copied().try_fold(1usize, usize::checked_mul).ok_or_else(invalid)?;
        ensure_err!(
            (len / m).is_multiple_of(group) && len <= isize::MAX as usize / 2,
            Load,
            "invalid LUT1 group layout"
        );
        let levels = (1usize << bits) - usize::from(escape);
        let end_scales = HEADER + 2 * levels + 2 * (len / group);
        let end_codes = len
            .checked_mul(bits.into())
            .and_then(|v| end_scales.checked_add(v.div_ceil(8)))
            .ok_or_else(invalid)?;
        let tail = data.get(end_codes..).ok_or_else(invalid)?;
        ensure_err!(
            tail.len().is_multiple_of(2) && tail.len() / 2 <= len && (escape == 1 || tail.is_empty()),
            Load,
            "invalid LUT1 literal count"
        );
        Ok((Self { bits, group, levels, end_scales, end_codes }, shape))
    }
    pub(super) fn decode(self, info: &TensorInfo, data: &[u8]) -> Result<Tensor> {
        let mut values = Vec::new();
        values.try_reserve_exact(info.numel()).map_err(|_| invalid())?;
        self.visit(data, |v| values.push(v))?;
        Ok(Tensor::from_vec(values, info.shape.as_slice())?)
    }

    pub(super) fn validate(self, data: &[u8]) -> Result<()> {
        self.visit(data, |_| {})
    }

    fn visit(self, data: &[u8], mut visit: impl FnMut(f16)) -> Result<()> {
        let Self { bits, group, levels, end_scales, end_codes } = self;
        let mut table = [0f32; 256];
        let entries = data[HEADER..HEADER + 2 * levels].as_chunks::<2>().0;
        for (dst, &raw) in table.iter_mut().zip(entries) {
            *dst = f16::from_le_bytes(raw).to_f32();
            ensure_err!(dst.is_finite(), Load, "nonfinite LUT1 coefficient");
        }
        let mut codes = data[end_scales..end_codes].iter().copied();
        let mut literals = data[end_codes..].as_chunks::<2>().0.iter();
        let mut remaining = 0u8;
        let mut word = 0u16;
        let mask = (1u16 << bits) - 1;
        for &raw in data[HEADER + 2 * levels..end_scales].as_chunks::<2>().0 {
            let scale = f16::from_le_bytes(raw).to_f32();
            ensure_err!(scale.is_finite() && scale > 0., Load, "invalid LUT1 group scale");
            for _ in 0..group {
                if remaining < bits {
                    word |= u16::from(codes.next().ok_or_else(invalid)?) << remaining;
                    remaining += 8;
                }
                let idx = usize::from(word & mask);
                word >>= bits;
                remaining -= bits;
                let val = if idx == levels {
                    f16::from_le_bytes(*literals.next().ok_or_else(invalid)?)
                } else {
                    f16::from_f32(table[idx] * scale)
                };
                ensure_err!(val.is_finite(), Load, "nonfinite LUT1 weight");
                visit(val);
            }
        }
        ensure_err!(word == 0 && literals.next().is_none(), Load, "nonzero LUT1 padding or unused literals");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{self, FileKind, FloatDType, FoloFile, Metadata, ModelConfig, ModelFile};
    use std::collections::BTreeMap;

    fn meta() -> Metadata {
        let mut m =
            Metadata::new(FileKind::Weights, ModelConfig::new("n", 1).unwrap(), vec!["ball".into()], 640)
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
                assert_eq!(
                    file.tensor("layer.bias").unwrap().to_vec::<f16>().unwrap(),
                    [f16::ONE, f16::NEG_ONE]
                );
                assert!(file.tensor("missing").is_err());
            }
        }
    }

    #[test]
    fn only_native_fused_f16_detection_weights_opt_in() {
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
}
