//! Storage for detector weights. The on-disk tensor is a byte vector.
//! Model loading exposes its logical F16 shape and keeps the physical offsets.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod fast;
mod fit;
#[cfg(test)]
mod fit_tests;
mod pack;
#[cfg(test)]
mod tests;

pub use pack::{
    Lut1Summary, is_depthwise_weight, lut1_bits, pack_lut1_block, pack_lut1_bytes, pack_lut1_file,
    pack_lut1_path,
};

use super::safetensors::{Container, FileDType, TensorInfo};
use super::{Namespace, ensure_err};
use crate::{Error, Result};
use folo_core::{Tensor, f16};

pub(super) const MARKER: &str = "folo.packing";
const HEADER: usize = 20;

/// Maps tensor indices to their packed representation. Empty for ordinary files.
#[derive(Debug, Clone, Copy)]
pub(super) enum Packed {
    Lookup(Table),
    ZeroStrip,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Table {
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
    let init = tag == "lut1-init";
    ensure_err!(tag == "lut1" || init, Metadata, "unsupported {MARKER} value {tag:?}");
    let value = |k: &str| raw.get(k).map(String::as_str);
    let expected_fused = if init { "false" } else { "true" };
    ensure_err!(
        !imported
            && matches!(value("folo.task"), None | Some("detect"))
            && value("folo.kind") == Some("weights")
            && value("folo.fused").unwrap_or("false") == expected_fused
            && value("folo.dtype") == Some("F16")
            && !raw.contains_key("folo.quant"),
        Metadata,
        "expected native F16 detector weights with the fusion status required by {tag}"
    );
    let mut layouts = Vec::with_capacity(container.tensors.len());
    let mut strips = Vec::new();
    for i in 0..container.tensors.len() {
        let info = &container.tensors[i];
        ensure_err!(Namespace::of(&info.name) == Namespace::Model, Metadata, "LUT1 expects model tensors");
        if info.dtype == FileDType::F16 {
            layouts.push(None);
            continue;
        }
        if init && info.dtype == FileDType::U8 && info.shape == [0] {
            strips.push(i);
            layouts.push(Some(Packed::ZeroStrip));
            continue;
        }
        ensure_err!(
            info.dtype == FileDType::U8
                && info.shape.len() == 1
                && (info.name.ends_with(".weight") || (init && info.name.ends_with(".w3x3"))),
            Metadata,
            "LUT1 expects an F16 tensor or a packed weight vector for {}",
            info.name
        );
        let (desc, shape) = Table::parse(container.data(bytes, info))?;
        if info.name.ends_with(".w3x3") && !matches!(shape.as_slice(), [_, _, 3, 3]) {
            return Err(invalid());
        }
        let info = &mut container.tensors[i];
        info.dtype = FileDType::F16;
        info.shape = shape;
        layouts.push(Some(Packed::Lookup(desc)));
    }
    ensure_err!(
        layouts.iter().any(|d| matches!(d, Some(Packed::Lookup(_)))),
        Metadata,
        "no packed tensor in LUT1 file"
    );
    if !strips.is_empty() {
        expand_strips(&mut container.tensors, strips)?;
    }
    Ok(layouts)
}

// WS-QARep sums the branches in weight space. Keep the entire effective
// kernel on the 3x3 branch. Infer missing extents only from the matching,
// byte-validated kernel so a zero-length vector cannot request arbitrary RAM.
fn expand_strips(tensors: &mut [TensorInfo], strips: Vec<usize>) -> Result<()> {
    let kernels: std::collections::HashMap<_, _> = tensors
        .iter()
        .filter_map(|t| {
            let prefix = t.name.strip_suffix(".w3x3")?;
            let &[out, input, 3, 3] = t.shape.as_slice() else { return None };
            (out > 0 && input > 0).then(|| (prefix.to_owned(), (out, input)))
        })
        .collect();
    for i in strips {
        let info = &mut tensors[i];
        let (prefix, suffix) = info.name.rsplit_once('.').ok_or_else(invalid)?;
        let &(out, input) = kernels.get(prefix).ok_or_else(invalid)?;
        let (h, w) = match suffix {
            "w1x1" => (1, 1),
            "w1x3" => (1, 3),
            "w3x1" => (3, 1),
            _ => return Err(invalid()),
        };
        info.dtype = FileDType::F16;
        info.shape = vec![out, input, h, w];
    }
    Ok(())
}

impl Packed {
    pub(super) fn decode(self, info: &TensorInfo, data: &[u8]) -> Result<Tensor> {
        match (self.checked(fast::Simd::detect(), data), self) {
            (None, Self::Lookup(t)) => {
                let mut values = reserve(info)?;
                t.visit(data, |v| values.push(v))?;
                Ok(Tensor::from_vec(values, info.shape.as_slice())?)
            }
            (Some(checked), _) => checked.tensor(info),
            (None, Self::ZeroStrip) => unreachable!("zero strips need no check"),
        }
    }
}

/// An empty buffer for the values of `info`, or an error if they do not fit in memory.
fn reserve(info: &TensorInfo) -> Result<Vec<f16>> {
    let mut values = Vec::new();
    values.try_reserve_exact(info.numel()).map_err(|_| invalid())?;
    Ok(values)
}

impl Table {
    pub(super) fn parse(data: &[u8]) -> Result<(Self, Vec<usize>)> {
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

    pub(super) fn validate_bytes(self, data: &[u8]) -> Result<()> {
        self.visit(data, |_| {})
    }
}
