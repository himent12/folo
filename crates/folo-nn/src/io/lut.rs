//! Storage for detector weights. The on-disk tensor is a byte vector.
//! Model loading exposes its logical F16 shape and keeps the physical offsets.
use std::path::Path;

use rayon::prelude::*;

use super::file::ModelFile;
use super::meta::{FileKind, FloatDType, Metadata};
use super::safetensors::{self, Container, FileDType, TensorInfo};
use super::{Namespace, ensure_err};
use crate::{Error, Result};
use folo_core::{DType, Tensor, f16};

const MARKER: &str = "folo.packing";
const HEADER: usize = 20;
const MIN_PACK_ELEMENTS: usize = 4096;
const MAX_GROUP_SIZE: usize = 128;
const SPILL_FRAC: f64 = 0.008;
const INIT_ITERS: usize = 10;
const MIN_SCALE: f32 = 1e-7;

/// Summary returned by [`pack_lut1_bytes`] and [`pack_lut1_file`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lut1Summary {
    /// Total bytes of the written LUT1 `.folo` file.
    pub bytes: usize,
    /// Number of tensors packed as LUT1 `U8` blocks.
    pub packed_tensors: usize,
    /// Number of tensors kept uncompressed in `F16`.
    pub f16_tensors: usize,
    /// Total logical elements across all tensors in the file.
    pub total_params: usize,
    /// Total logical elements covered by packed LUT1 blocks.
    pub packed_params: usize,
}

/// True when `shape` represents a depthwise 2-D convolution (`[C, 1, kH, kW]`).
pub fn is_depthwise_weight(shape: &[usize]) -> bool {
    shape.len() == 4 && shape[1] == 1
}

/// Select the default LUT1 bit width (`3..=8`) for a fused detector tensor, or `None` to keep it
/// uncompressed in `F16`.
///
/// Keeps 1-D tensors (biases, norms, LayerScale `gamma1`/`gamma2`), depthwise convolutions
/// (`[C, 1, kH, kW]`, including `backbone.hyper.pe` and `backbone.area_attn.pe`), iterative FDR head
/// weights (`head.fdr.*`), and small matrices (`< 4096` elements) uncompressed in `F16`. Dense 2-D
/// linear weights (`backbone.aifi*.{qkv,proj,ffn1,ffn2}.weight`, `backbone.hyper.ffn*`, `neck.pad_*`,
/// `neck.mhc_mix.*`) and dense 4-D conv weights (`backbone.area_attn.{qkv,proj,ffn1,ffn2}.conv.weight`,
/// etc.) with `>= 4096` elements are packed.
pub fn lut1_bits(name: &str, shape: &[usize], nano_v1: bool) -> Option<u8> {
    if !matches!(shape.len(), 2 | 4)
        || !name.ends_with(".weight")
        || is_depthwise_weight(shape)
        || name.starts_with("head.fdr.")
    {
        return None;
    }
    let numel = shape.iter().copied().try_fold(1usize, usize::checked_mul)?;
    if numel < MIN_PACK_ELEMENTS {
        return None;
    }
    Some(if nano_v1 {
        if numel <= 8192 {
            8
        } else if numel < 120_000 {
            6
        } else {
            5
        }
    } else if numel < 32_768 {
        8
    } else if numel < 65_536 || name.starts_with("head.") {
        6
    } else if numel <= 128_000 {
        5
    } else {
        4
    })
}

/// Acklam rational approximation to the inverse standard normal CDF (`Φ⁻¹(p)`).
fn ndtri(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] =
        [7.784_695_709_041_462e-3, 3.224_671_290_700_398e-1, 2.445_134_137_142_996, 3.754_408_661_907_416];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

fn nearest_code(book: &[f32], z: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = book.len() - 1;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if 2.0 * z > book[mid] + book[mid + 1] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Encode a 2-D `[O, I]` or 4-D `[O, I, H, W]` weight tensor into a validated weight-only LUT1
/// byte vector (matching `docs/FORMAT.md#packed-detector-weights` and `bench/lut/fit.py`).
pub fn pack_lut1_block(weights: &[f32], shape: &[usize], bits: u8) -> Result<Vec<u8>> {
    ensure_err!(
        (3..=8).contains(&bits) && matches!(shape.len(), 2 | 4) && shape.iter().all(|&d| d > 0),
        Invalid,
        "pack_lut1_block: invalid bits ({bits}) or shape ({shape:?})"
    );
    let len = shape.iter().copied().try_fold(1usize, usize::checked_mul).ok_or_else(invalid)?;
    ensure_err!(
        weights.len() == len && weights.iter().all(|v| v.is_finite()),
        Invalid,
        "pack_lut1_block: expected {len} finite weights, got {}",
        weights.len()
    );
    let m = shape[0];
    let k = len / m;
    let group = (1..=k.min(MAX_GROUP_SIZE)).rev().find(|&g| k.is_multiple_of(g)).expect("1 divides k");
    let ngroups = len / group;
    let escape = bits <= 5;
    let levels = (1usize << bits) - usize::from(escape);

    // Initial RMS scale per group.
    let mut sig = vec![MIN_SCALE; ngroups];
    for (g, chunk) in weights.chunks_exact(group).enumerate() {
        let mean_sq = chunk.iter().map(|&v| v * v).sum::<f32>() / group as f32;
        sig[g] = mean_sq.sqrt().max(MIN_SCALE);
    }

    // Reserve exact F16 literals for the top SPILL_FRAC standardized magnitudes in low-bit layers.
    let mut rare = vec![false; len];
    if escape {
        let mut abs_z = Vec::with_capacity(len);
        for (g, chunk) in weights.chunks_exact(group).enumerate() {
            let inv = 1.0 / sig[g];
            abs_z.extend(chunk.iter().map(|&v| (v * inv).abs()));
        }
        let pos = ((len - 1) as f64 * (1.0 - SPILL_FRAC)).clamp(0.0, (len - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let (_, &mut lo_v, right) = abs_z.select_nth_unstable_by(lo, f32::total_cmp);
        let cut = if hi == lo {
            lo_v
        } else {
            let hi_v = right.iter().copied().fold(f32::INFINITY, f32::min);
            lo_v + (hi_v - lo_v) * (pos - lo as f64) as f32
        };
        for (g, chunk) in weights.chunks_exact(group).enumerate() {
            let s = sig[g];
            let mut sum_sq = 0.0f32;
            for (j, &v) in chunk.iter().enumerate() {
                if (v / s).abs() > cut {
                    rare[g * group + j] = true;
                } else {
                    sum_sq += v * v;
                }
            }
            sig[g] = (sum_sq / group as f32).sqrt().max(MIN_SCALE);
        }
    }

    // Alternating 1-D k-means codebook + per-group least-squares scale fit with F16 rounding.
    let spread = if levels <= 32 { 1.50 } else { 1.90 };
    let mut book: Vec<f32> =
        (0..levels).map(|i| (ndtri((i as f64 + 0.5) / levels as f64) * spread) as f32).collect();
    let mut counts = vec![0usize; levels];
    let mut sums = vec![0.0f64; levels];
    let mut idx = vec![0usize; len];

    for _ in 0..INIT_ITERS {
        counts.fill(0);
        sums.fill(0.0);
        for (g, chunk) in weights.chunks_exact(group).enumerate() {
            let inv = 1.0 / sig[g];
            let base = g * group;
            for (j, &v) in chunk.iter().enumerate() {
                if rare[base + j] {
                    idx[base + j] = levels;
                } else {
                    let z = v * inv;
                    let c = nearest_code(&book, z);
                    idx[base + j] = c;
                    counts[c] += 1;
                    sums[c] += f64::from(z);
                }
            }
        }
        for j in 0..levels {
            let b = if counts[j] > 0 { (sums[j] / counts[j] as f64) as f32 } else { book[j] };
            book[j] = f16::from_f32(b).to_f32();
        }
        if !book.windows(2).all(|w| w[0] <= w[1]) {
            book.sort_by(f32::total_cmp);
        }
        for (g, chunk) in weights.chunks_exact(group).enumerate() {
            let base = g * group;
            let (mut xy, mut yy) = (0.0f64, 0.0f64);
            for (j, &v) in chunk.iter().enumerate() {
                let c = idx[base + j];
                if c < levels {
                    let y = f64::from(book[c]);
                    xy += f64::from(v) * y;
                    yy += y * y;
                }
            }
            let s = (xy / yy.max(1e-12)) as f32;
            sig[g] = f16::from_f32(s.max(MIN_SCALE)).to_f32();
        }
    }

    // Final index assignment & literal capture.
    let mut literals = Vec::new();
    for (g, chunk) in weights.chunks_exact(group).enumerate() {
        let inv = 1.0 / sig[g];
        let base = g * group;
        for (j, &v) in chunk.iter().enumerate() {
            if rare[base + j] {
                idx[base + j] = levels;
                literals.push(f16::from_f32(v));
            } else {
                idx[base + j] = nearest_code(&book, v * inv);
            }
        }
    }

    // Serialize header, F16 codebook, F16 scales, LSB-first packed indices, and F16 literals.
    let code_bytes = (len * usize::from(bits)).div_ceil(8);
    let mut out = Vec::with_capacity(HEADER + 2 * levels + 2 * ngroups + code_bytes + 2 * literals.len());
    out.push(bits);
    out.push(u8::from(escape));
    out.extend_from_slice(&(group as u16).to_le_bytes());
    let dims =
        if shape.len() == 4 { [shape[0], shape[1], shape[2], shape[3]] } else { [shape[0], shape[1], 0, 0] };
    for d in dims {
        let d32 = u32::try_from(d).map_err(|_| invalid())?;
        out.extend_from_slice(&d32.to_le_bytes());
    }
    for &b in &book {
        out.extend_from_slice(&f16::from_f32(b).to_le_bytes());
    }
    for &s in &sig {
        out.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    let start_codes = out.len();
    out.resize(start_codes + code_bytes, 0);
    let mut bit_pos = 0usize;
    let b_usize = usize::from(bits);
    for &code in &idx {
        let byte_i = start_codes + (bit_pos >> 3);
        let shift = bit_pos & 7;
        let v = (code as u16) << shift;
        out[byte_i] |= (v & 0xff) as u8;
        if shift + b_usize > 8 {
            out[byte_i + 1] |= (v >> 8) as u8;
        }
        bit_pos += b_usize;
    }
    for lit in literals {
        out.extend_from_slice(&lit.to_le_bytes());
    }
    let (parsed, parsed_shape) = Table::parse(&out)?;
    ensure_err!(parsed_shape == shape, Load, "LUT1 encoded shape mismatch");
    parsed.validate_bytes(&out)?;
    Ok(out)
}

type PackedEntries = (std::collections::BTreeMap<String, String>, Vec<(String, Tensor)>, Lut1Summary);

fn pack_lut1_entries(meta: &Metadata, tensors: &[(String, Tensor)]) -> Result<PackedEntries> {
    meta.validate()?;
    ensure_err!(
        meta.kind == FileKind::Weights
            && meta.fused
            && meta.dtype == FloatDType::F16
            && !meta.extra.contains_key("folo.quant")
            && !meta.extra.contains_key(MARKER),
        Metadata,
        "pack_lut1 requires native fused F16 detection weights without folo.quant or folo.packing"
    );
    let nano_v1 = meta.arch == "folo-n";
    let built: Vec<(String, Tensor, bool, usize)> = tensors
        .par_iter()
        .map(|(name, tensor)| -> Result<(String, Tensor, bool, usize)> {
            ensure_err!(Namespace::of(name) == Namespace::Model, Metadata, "LUT1 expects model tensors");
            let numel = tensor.numel();
            if let Some(bits) = lut1_bits(name, tensor.dims(), nano_v1) {
                let cpu_f32 = tensor.to_device(folo_core::Device::Cpu)?.to_dtype(DType::F32)?;
                let data = cpu_f32.to_vec::<f32>()?;
                let block = pack_lut1_block(&data, tensor.dims(), bits)?;
                let n = block.len();
                Ok((name.clone(), Tensor::from_vec(block, [n])?, true, numel))
            } else {
                let f16_t = tensor.to_device(folo_core::Device::Cpu)?.to_dtype(DType::F16)?;
                Ok((name.clone(), f16_t, false, numel))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let mut entries = Vec::with_capacity(built.len());
    let (mut packed_tensors, mut f16_tensors, mut total_params, mut packed_params) = (0, 0, 0, 0);
    for (name, tensor, is_packed, numel) in built {
        total_params += numel;
        if is_packed {
            packed_tensors += 1;
            packed_params += numel;
        } else {
            f16_tensors += 1;
        }
        entries.push((name, tensor));
    }
    ensure_err!(packed_tensors > 0, Metadata, "no eligible tensors to pack into LUT1");
    let mut header = meta.to_map();
    for k in ["folo.metrics", "folo.created", "folo.nonfinite_streak"] {
        header.remove(k);
    }
    header.insert(MARKER.into(), "lut1".into());
    let summary = Lut1Summary { bytes: 0, packed_tensors, f16_tensors, total_params, packed_params };
    Ok((header, entries, summary))
}

/// Pack fused F16 detector weights into an in-memory LUT1 `.folo` container using weight-only
/// codebook/scale fitting (no activation calibration).
pub fn pack_lut1_bytes(meta: &Metadata, tensors: &[(String, Tensor)]) -> Result<(Vec<u8>, Lut1Summary)> {
    let (header, entries, mut summary) = pack_lut1_entries(meta, tensors)?;
    let mut buf = Vec::new();
    safetensors::write(&mut buf, Some(&header), &entries)?;
    summary.bytes = buf.len();
    Ok((buf, summary))
}

/// Pack a fused F16 [`ModelFile`] to `dest` using weight-only LUT1 encoding.
pub fn pack_lut1_file(file: &ModelFile, dest: impl AsRef<Path>) -> Result<Lut1Summary> {
    let tensors = file.inference_tensors()?;
    let (header, entries, mut summary) = pack_lut1_entries(file.metadata(), &tensors)?;
    let dest = dest.as_ref();
    safetensors::write_file(dest, Some(&header), &entries)?;
    summary.bytes = std::fs::metadata(dest).map_err(|e| Error::io(dest, e))?.len() as usize;
    Ok(summary)
}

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
        let mut values = Vec::new();
        values.try_reserve_exact(info.numel()).map_err(|_| invalid())?;
        match self {
            Self::Lookup(t) => t.visit(data, |v| values.push(v))?,
            Self::ZeroStrip => values.resize(info.numel(), f16::ZERO),
        }
        Ok(Tensor::from_vec(values, info.shape.as_slice())?)
    }

    pub(super) fn validate(self, data: &[u8]) -> Result<()> {
        match self {
            Self::Lookup(t) => t.visit(data, |_| {}),
            Self::ZeroStrip => Ok(()),
        }
    }
}

impl Table {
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

    fn validate_bytes(self, data: &[u8]) -> Result<()> {
        self.visit(data, |_| {})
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
}
