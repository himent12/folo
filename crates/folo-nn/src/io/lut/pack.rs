//! Weight-only LUT1 encoder and tensor eligibility policy (matching `docs/FORMAT.md` and `bench/lut/`).

use std::collections::BTreeMap;
use std::path::Path;

use folo_core::{DType, Device, Tensor, f16};
use rayon::prelude::*;

use super::super::file::ModelFile;
use super::super::meta::{FileKind, FloatDType, Metadata};
use super::super::{Namespace, ensure_err, safetensors};
use super::{HEADER, MARKER, Table, invalid};
use crate::{Error, Result};

const MIN_PACK_ELEMENTS: usize = 4096;
const MAX_GROUP_SIZE: usize = 128;
const SPILL_FRAC: f64 = 0.008;
const INIT_ITERS: usize = 10;
const MIN_SCALE: f32 = 1e-7;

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
            let s = sig[g];
            abs_z.extend(chunk.iter().map(|&v| (v / s).abs()));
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
            let s = sig[g];
            let base = g * group;
            for (j, &v) in chunk.iter().enumerate() {
                if rare[base + j] {
                    idx[base + j] = levels;
                } else {
                    let z = v / s;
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
            for (g, chunk) in weights.chunks_exact(group).enumerate() {
                let s = sig[g];
                let base = g * group;
                for (j, &v) in chunk.iter().enumerate() {
                    if !rare[base + j] {
                        idx[base + j] = nearest_code(&book, v / s);
                    }
                }
            }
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
        let s = sig[g];
        let base = g * group;
        for (j, &v) in chunk.iter().enumerate() {
            if rare[base + j] {
                idx[base + j] = levels;
                literals.push(f16::from_f32(v));
            } else {
                idx[base + j] = nearest_code(&book, v / s);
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
    let built: Vec<(String, Tensor, bool, usize)> = tensors
        .par_iter()
        .map(|(name, tensor)| -> Result<(String, Tensor, bool, usize)> {
            ensure_err!(Namespace::of(name) == Namespace::Model, Metadata, "LUT1 expects model tensors");
            ensure_err!(
                tensor.dtype().is_float(),
                Metadata,
                "LUT1 expects floating-point tensors, got {} for `{name}`",
                tensor.dtype()
            );
            let numel = tensor.numel();
            let cpu_f32 = tensor.to_device(Device::Cpu)?.to_dtype(DType::F32)?;
            let data = cpu_f32.to_vec::<f32>()?;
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
///
/// Rejects files that are already LUT1-packed (`file.is_packed()`). On Windows, `dest` must not
/// refer to the same file as an open memory-mapped `file`; use [`pack_lut1_path`] to overwrite a
/// file in place.
pub fn pack_lut1_file(file: &ModelFile, dest: impl AsRef<Path>) -> Result<Lut1Summary> {
    ensure_err!(!file.is_packed(), Metadata, "input file is already LUT1-packed");
    let tensors = file.inference_tensors()?;
    let (header, entries, mut summary) = pack_lut1_entries(file.metadata(), &tensors)?;
    let dest = dest.as_ref();
    safetensors::write_file(dest, Some(&header), &entries)?;
    summary.bytes = std::fs::metadata(dest).map_err(|e| Error::io(dest, e))?.len() as usize;
    Ok(summary)
}

/// Open a fused F16 `.folo` weights file at `src`, pack it to LUT1, and write atomically to `dest`.
///
/// Drops the opened [`ModelFile`] (and its memory mapping) before writing `dest`, so in-place
/// packing (`src == dest`) works safely on Windows.
pub fn pack_lut1_path(src: impl AsRef<Path>, dest: impl AsRef<Path>) -> Result<Lut1Summary> {
    let file = ModelFile::open(src.as_ref())?;
    ensure_err!(!file.is_packed(), Metadata, "input file is already LUT1-packed");
    let tensors = file.inference_tensors()?;
    let (header, entries, mut summary) = pack_lut1_entries(file.metadata(), &tensors)?;
    drop(file);
    let dest = dest.as_ref();
    safetensors::write_file(dest, Some(&header), &entries)?;
    summary.bytes = std::fs::metadata(dest).map_err(|e| Error::io(dest, e))?.len() as usize;
    Ok(summary)
}
