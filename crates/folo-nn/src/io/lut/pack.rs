//! Weight-only LUT1 encoder and tensor eligibility policy (matching `docs/FORMAT.md` and `bench/lut/`).

use std::collections::BTreeMap;
use std::path::Path;

use folo_core::{DType, Device, Tensor, f16};
use rayon::prelude::*;

use super::super::file::ModelFile;
use super::super::meta::{FileKind, FloatDType, Metadata};
use super::super::{Namespace, ensure_err, safetensors};
use super::fit::{Fit, fit};
use super::{HEADER, MARKER, Packed, Table, invalid};
use crate::optim::simd::check_finite_slice;
use crate::{Error, Result};

const MIN_PACK_ELEMENTS: usize = 4096;
const MAX_GROUP_SIZE: usize = 128;

/// Summary returned by [`pack_lut1_bytes`], [`pack_lut1_file`], and [`pack_lut1_path`].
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
    if (P_LOW..=P_HIGH).contains(&p) {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let (q, sign) =
            if p < P_LOW { ((-2.0 * p.ln()).sqrt(), 1.0) } else { ((-2.0 * (1.0 - p).ln()).sqrt(), -1.0) };
        sign * (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Append `codes` as `bits`-wide little-endian fields, the first one in the lowest bits.
pub(super) fn push_codes(out: &mut Vec<u8>, codes: &[u8], bits: u8) {
    if bits == 8 {
        return out.extend_from_slice(codes);
    }
    let bits = u32::from(bits);
    // Eight codes fill `bits` whole bytes.
    let (eights, rest) = codes.as_chunks::<8>();
    let word = |codes: &[u8]| codes.iter().rev().fold(0u64, |w, &c| w << bits | u64::from(c));
    for codes in eights {
        out.extend_from_slice(&word(codes).to_le_bytes()[..bits as usize]);
    }
    out.extend_from_slice(&word(rest).to_le_bytes()[..(rest.len() * bits as usize).div_ceil(8)]);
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
        weights.len() == len && check_finite_slice(weights),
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

    // The codebook starts from the quantiles of a widened normal distribution.
    let spread = if levels <= 32 { 1.50 } else { 1.90 };
    let start = (0..levels).map(|i| (ndtri((i as f64 + 0.5) / levels as f64) * spread) as f32).collect();
    let Fit { book, scales, codes } = fit(weights, group, start, escape);
    let mut literals = Vec::new();
    if escape {
        let marked = weights.iter().zip(&codes).filter(|&(_, &c)| usize::from(c) == levels);
        literals.extend(marked.map(|(&v, _)| f16::from_f32(v)));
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
    for &s in &scales {
        out.extend_from_slice(&f16::from_f32(s).to_le_bytes());
    }
    push_codes(&mut out, &codes, bits);
    for lit in literals {
        out.extend_from_slice(&lit.to_le_bytes());
    }
    let (parsed, parsed_shape) = Table::parse(&out)?;
    ensure_err!(parsed_shape == shape, Load, "LUT1 encoded shape mismatch");
    Packed::Lookup(parsed).validate(&out)?;
    Ok(out)
}

type PackedEntries = (BTreeMap<String, String>, Vec<(String, Tensor)>, Lut1Summary);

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
    let build = |(name, tensor): &(String, Tensor)| -> Result<(String, Tensor, bool, usize)> {
        ensure_err!(Namespace::of(name) == Namespace::Model, Metadata, "LUT1 expects model tensors");
        ensure_err!(
            tensor.dtype().is_float(),
            Metadata,
            "LUT1 expects floating-point tensors, got {} for `{name}`",
            tensor.dtype()
        );
        let numel = tensor.numel();
        let data = tensor.to_device(Device::Cpu)?.to_dtype(DType::F32)?.to_vec::<f32>()?;
        if let Some(bits) = lut1_bits(name, tensor.dims(), nano_v1) {
            let block = pack_lut1_block(&data, tensor.dims(), bits)?;
            let n = block.len();
            Ok((name.clone(), Tensor::from_vec(block, [n])?, true, numel))
        } else {
            let mut f16_vals = Vec::with_capacity(data.len());
            for &v in &data {
                ensure_err!(v.is_finite(), Invalid, "non-finite input tensor `{name}`");
                let h = f16::from_f32(v);
                ensure_err!(h.is_finite(), Invalid, "tensor `{name}` overflows F16 range (value {v})");
                f16_vals.push(h);
            }
            let f16_t = Tensor::from_vec(f16_vals, tensor.dims())?;
            Ok((name.clone(), f16_t, false, numel))
        }
    };
    // By size, so large tensors tend to start early and few threads wait for one at the end.
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(tensors[i].1.numel()));
    let mut built: Vec<_> = order.into_par_iter().with_max_len(1).map(|i| (i, build(&tensors[i]))).collect();
    built.sort_by_key(|&(i, _)| i);
    let mut entries = Vec::with_capacity(built.len());
    let (mut packed_tensors, mut f16_tensors, mut total_params, mut packed_params) = (0, 0, 0, 0);
    for (_, entry) in built {
        let (name, tensor, is_packed, numel) = entry?;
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
    safetensors::write_to(&mut buf, Some(&header), &entries, safetensors::Sink::Own)?;
    summary.bytes = buf.len();
    Ok((buf, summary))
}

fn pack_model_file(file: &ModelFile) -> Result<PackedEntries> {
    ensure_err!(!file.is_packed(), Metadata, "input file is already LUT1-packed");
    let tensors = file.inference_tensors()?;
    pack_lut1_entries(file.metadata(), &tensors)
}

fn write_packed_file(dest: &Path, (header, entries, mut summary): PackedEntries) -> Result<Lut1Summary> {
    safetensors::write_file(dest, Some(&header), &entries)?;
    summary.bytes = std::fs::metadata(dest).map_err(|e| Error::io(dest, e))?.len() as usize;
    Ok(summary)
}

/// Pack a fused F16 [`ModelFile`] to `dest` using weight-only LUT1 encoding.
///
/// Rejects files that are already LUT1-packed (`file.is_packed()`). On Windows, `dest` must not
/// refer to the same file as an open memory-mapped `file`; use [`pack_lut1_path`] to overwrite a
/// file in place.
pub fn pack_lut1_file(file: &ModelFile, dest: impl AsRef<Path>) -> Result<Lut1Summary> {
    write_packed_file(dest.as_ref(), pack_model_file(file)?)
}

/// Open a fused F16 `.folo` weights file at `src`, pack it to LUT1, and write atomically to `dest`.
///
/// Drops the opened [`ModelFile`] (and its memory mapping) before writing `dest`, so in-place
/// packing (`src == dest`) works safely on Windows.
pub fn pack_lut1_path(src: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<Lut1Summary> {
    let packed = pack_model_file(&ModelFile::open(src.as_ref())?)?;
    write_packed_file(dest.as_ref(), packed)
}
