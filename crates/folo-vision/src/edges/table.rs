//! Runtime JSON loading, validation, and borrowed parameter views for Box-Edges tables.
//!
//! Parses the exact JSON schema written by `bench/fusion/train_edges.py --json`.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::weights;
use crate::error::{Error, Result};

/// Feature count per box side (`16` summary/geometry stats + `20 × 6` RGB strip stats).
pub const EDGE_FEATURES: usize = 136;
/// Hidden width of the per-side SiLU encoder layer.
pub const EDGE_SIDE_HIDDEN: usize = 48;
/// Input width of the cross-side SiLU box layer (`3 × EDGE_SIDE_HIDDEN`).
pub const EDGE_BOX_INPUT: usize = 3 * EDGE_SIDE_HIDDEN;
/// Hidden width of the cross-side SiLU box layer and final readout.
pub const EDGE_BOX_HIDDEN: usize = 24;

/// A runtime-loaded RGB Box-Edges coefficient table matching the built-in `weights.rs` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedEdgeTable {
    /// Per-feature standardization centers (`136`).
    pub center: [f32; EDGE_FEATURES],
    /// Per-feature inverse standard deviations (`136`, all finite and non-zero).
    pub gain: [f32; EDGE_FEATURES],
    /// Symmetrically quantized `[-127, 127]` weights of the per-side layer (`136 × 48`).
    pub side: [[i8; EDGE_SIDE_HIDDEN]; EDGE_FEATURES],
    /// Strictly positive per-output dequantization scales for `side` (`48`).
    pub side_scale: [f32; EDGE_SIDE_HIDDEN],
    /// Biases of the per-side layer (`48`).
    pub side_bias: [f32; EDGE_SIDE_HIDDEN],
    /// Symmetrically quantized `[-127, 127]` weights of the cross-side box layer (`144 × 24`).
    pub box_w: [[i8; EDGE_BOX_HIDDEN]; EDGE_BOX_INPUT],
    /// Strictly positive per-output dequantization scales for `box_w` (`24`).
    pub box_scale: [f32; EDGE_BOX_HIDDEN],
    /// Biases of the cross-side box layer (`24`).
    pub box_bias: [f32; EDGE_BOX_HIDDEN],
    /// Linear readout weights (`24`).
    pub out: [f32; EDGE_BOX_HIDDEN],
    /// Scalar readout intercept.
    pub offset: f32,
}

/// Options controlling single-pass RGB Box-Edges refinement.
#[derive(Clone, Copy, Debug, Default)]
pub struct EdgeRefineOptions<'a> {
    /// Optional area-fraction gate (`(0.0, 1.0]`): boxes whose clamped area exceeds this
    /// fraction of the active image area are left untouched.
    pub max_area_frac: Option<f32>,
    /// Optional runtime Box-Edges coefficient table (`None` uses the built-in COCO table).
    pub table: Option<&'a LoadedEdgeTable>,
}

/// Zero-copy borrowed view over either the compiled-in `weights::*` tables or a [`LoadedEdgeTable`].
#[derive(Clone, Copy)]
pub(super) struct EdgeParams<'a> {
    pub(super) center: &'a [f32; EDGE_FEATURES],
    pub(super) gain: &'a [f32; EDGE_FEATURES],
    pub(super) side: &'a [[i8; EDGE_SIDE_HIDDEN]; EDGE_FEATURES],
    pub(super) side_scale: &'a [f32; EDGE_SIDE_HIDDEN],
    pub(super) side_bias: &'a [f32; EDGE_SIDE_HIDDEN],
    pub(super) box_w: &'a [[i8; EDGE_BOX_HIDDEN]; EDGE_BOX_INPUT],
    pub(super) box_scale: &'a [f32; EDGE_BOX_HIDDEN],
    pub(super) box_bias: &'a [f32; EDGE_BOX_HIDDEN],
    pub(super) out: &'a [f32; EDGE_BOX_HIDDEN],
    pub(super) offset: f32,
}

impl<'a> EdgeParams<'a> {
    #[inline]
    pub(super) fn from_option(table: Option<&'a LoadedEdgeTable>) -> Self {
        match table {
            Some(t) => Self {
                center: &t.center,
                gain: &t.gain,
                side: &t.side,
                side_scale: &t.side_scale,
                side_bias: &t.side_bias,
                box_w: &t.box_w,
                box_scale: &t.box_scale,
                box_bias: &t.box_bias,
                out: &t.out,
                offset: t.offset,
            },
            None => Self {
                center: &weights::CENTER,
                gain: &weights::GAIN,
                side: &weights::SIDE,
                side_scale: &weights::SIDE_SCALE,
                side_bias: &weights::SIDE_BIAS,
                box_w: &weights::BOX,
                box_scale: &weights::BOX_SCALE,
                box_bias: &weights::BOX_BIAS,
                out: &weights::OUT,
                offset: weights::OFFSET[0],
            },
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RawEdgeTable {
    version: u32,
    center: Vec<f64>,
    gain: Vec<f64>,
    side: Vec<Vec<i64>>,
    side_scale: Vec<f64>,
    side_bias: Vec<f64>,
    #[serde(rename = "box")]
    box_w: Vec<Vec<i64>>,
    box_scale: Vec<f64>,
    box_bias: Vec<f64>,
    out: Vec<f64>,
    offset: f64,
}

#[derive(Clone, Copy)]
enum FloatRule {
    Finite,
    NonZero,
    Positive,
}

fn check_f32_value(field: &str, idx: usize, f: f32, rule: FloatRule) -> Result<f32> {
    if !f.is_finite() {
        return Err(Error::Config(format!("edge table `{field}[{idx}]` must be finite, got {f}")));
    }
    match rule {
        FloatRule::Finite => Ok(f),
        FloatRule::NonZero if f == 0.0 => {
            Err(Error::Config(format!("edge table `{field}[{idx}]` must be non-zero, got {f}")))
        }
        FloatRule::Positive if f <= 0.0 => {
            Err(Error::Config(format!("edge table `{field}[{idx}]` must be > 0, got {f}")))
        }
        FloatRule::NonZero | FloatRule::Positive => Ok(f),
    }
}

fn check_f64_to_f32(field: &str, idx: usize, v: f64, rule: FloatRule) -> Result<f32> {
    if !v.is_finite() {
        return Err(Error::Config(format!("edge table `{field}[{idx}]` must be finite, got {v}")));
    }
    let f = v as f32;
    if !f.is_finite() {
        return Err(Error::Config(format!(
            "edge table `{field}[{idx}]` overflows f32 (must be finite), got {v}"
        )));
    }
    check_f32_value(field, idx, f, rule)
}

fn to_f32_array<const N: usize>(field: &str, values: &[f64], rule: FloatRule) -> Result<[f32; N]> {
    if values.len() != N {
        return Err(Error::Config(format!(
            "edge table `{field}` length mismatch: expected {N}, got {}",
            values.len()
        )));
    }
    let mut out = [0.0f32; N];
    for (i, &v) in values.iter().enumerate() {
        out[i] = check_f64_to_f32(field, i, v, rule)?;
    }
    Ok(out)
}

fn to_i8_matrix<const R: usize, const C: usize>(field: &str, rows: &[Vec<i64>]) -> Result<[[i8; C]; R]> {
    if rows.len() != R {
        return Err(Error::Config(format!(
            "edge table `{field}` row count mismatch: expected {R}, got {}",
            rows.len()
        )));
    }
    let mut out = [[0i8; C]; R];
    for (r, row) in rows.iter().enumerate() {
        if row.len() != C {
            return Err(Error::Config(format!(
                "edge table `{field}[{r}]` width mismatch: expected {C}, got {}",
                row.len()
            )));
        }
        for (c, &v) in row.iter().enumerate() {
            if !(-127..=127).contains(&v) {
                return Err(Error::Config(format!(
                    "edge table `{field}[{r}][{c}]` must be an integer in -127..=127, got {v}"
                )));
            }
            out[r][c] = v as i8;
        }
    }
    Ok(out)
}

impl LoadedEdgeTable {
    /// Supported JSON schema version.
    pub const VERSION: u32 = 1;

    /// Construct an owned copy of the compiled-in COCO Box-Edges table (`weights.rs`).
    pub fn builtin() -> Self {
        Self {
            center: weights::CENTER,
            gain: weights::GAIN,
            side: weights::SIDE,
            side_scale: weights::SIDE_SCALE,
            side_bias: weights::SIDE_BIAS,
            box_w: weights::BOX,
            box_scale: weights::BOX_SCALE,
            box_bias: weights::BOX_BIAS,
            out: weights::OUT,
            offset: weights::OFFSET[0],
        }
    }

    /// Validate all numerical invariants on this table (finite floats, non-zero `gain`,
    /// strictly positive `side_scale`/`box_scale`, and symmetric `[-127, 127]` quantized weights).
    pub fn validate(&self) -> Result<()> {
        for (i, &v) in self.center.iter().enumerate() {
            check_f32_value("center", i, v, FloatRule::Finite)?;
        }
        for (i, &v) in self.gain.iter().enumerate() {
            check_f32_value("gain", i, v, FloatRule::NonZero)?;
        }
        for (r, row) in self.side.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if !(-127..=127).contains(&v) {
                    return Err(Error::Config(format!(
                        "edge table `side[{r}][{c}]` must be in -127..=127, got {v}"
                    )));
                }
            }
        }
        for (i, &v) in self.side_scale.iter().enumerate() {
            check_f32_value("side_scale", i, v, FloatRule::Positive)?;
        }
        for (i, &v) in self.side_bias.iter().enumerate() {
            check_f32_value("side_bias", i, v, FloatRule::Finite)?;
        }
        for (r, row) in self.box_w.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                if !(-127..=127).contains(&v) {
                    return Err(Error::Config(format!(
                        "edge table `box[{r}][{c}]` must be in -127..=127, got {v}"
                    )));
                }
            }
        }
        for (i, &v) in self.box_scale.iter().enumerate() {
            check_f32_value("box_scale", i, v, FloatRule::Positive)?;
        }
        for (i, &v) in self.box_bias.iter().enumerate() {
            check_f32_value("box_bias", i, v, FloatRule::Finite)?;
        }
        for (i, &v) in self.out.iter().enumerate() {
            check_f32_value("out", i, v, FloatRule::Finite)?;
        }
        check_f32_value("offset", 0, self.offset, FloatRule::Finite)?;
        Ok(())
    }

    /// Parse and validate a Box-Edges v1 JSON table emitted by `bench/fusion/train_edges.py --json`.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawEdgeTable = serde_json::from_str(json)
            .map_err(|e| Error::Config(format!("invalid Box-Edges table JSON: {e}")))?;
        if raw.version != Self::VERSION {
            return Err(Error::Config(format!(
                "unsupported Box-Edges table `version`: expected {}, got {}",
                Self::VERSION,
                raw.version
            )));
        }
        let center = to_f32_array::<EDGE_FEATURES>("center", &raw.center, FloatRule::Finite)?;
        let gain = to_f32_array::<EDGE_FEATURES>("gain", &raw.gain, FloatRule::NonZero)?;
        let side = to_i8_matrix::<EDGE_FEATURES, EDGE_SIDE_HIDDEN>("side", &raw.side)?;
        let side_scale =
            to_f32_array::<EDGE_SIDE_HIDDEN>("side_scale", &raw.side_scale, FloatRule::Positive)?;
        let side_bias = to_f32_array::<EDGE_SIDE_HIDDEN>("side_bias", &raw.side_bias, FloatRule::Finite)?;
        let box_w = to_i8_matrix::<EDGE_BOX_INPUT, EDGE_BOX_HIDDEN>("box", &raw.box_w)?;
        let box_scale = to_f32_array::<EDGE_BOX_HIDDEN>("box_scale", &raw.box_scale, FloatRule::Positive)?;
        let box_bias = to_f32_array::<EDGE_BOX_HIDDEN>("box_bias", &raw.box_bias, FloatRule::Finite)?;
        let out = to_f32_array::<EDGE_BOX_HIDDEN>("out", &raw.out, FloatRule::Finite)?;
        let offset = check_f64_to_f32("offset", 0, raw.offset, FloatRule::Finite)?;
        Ok(Self { center, gain, side, side_scale, side_bias, box_w, box_scale, box_bias, out, offset })
    }

    /// Read, parse, and validate a Box-Edges v1 JSON table file from disk.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Self::from_json_str(&text)
    }

    /// Serialize this table to the canonical Box-Edges v1 JSON schema written by
    /// `bench/fusion/train_edges.py --json`.
    pub fn to_json_string(&self) -> Result<String> {
        self.validate()?;
        let raw = RawEdgeTable {
            version: Self::VERSION,
            center: self.center.iter().map(|&v| f64::from(v)).collect(),
            gain: self.gain.iter().map(|&v| f64::from(v)).collect(),
            side: self.side.iter().map(|r| r.iter().map(|&v| i64::from(v)).collect()).collect(),
            side_scale: self.side_scale.iter().map(|&v| f64::from(v)).collect(),
            side_bias: self.side_bias.iter().map(|&v| f64::from(v)).collect(),
            box_w: self.box_w.iter().map(|r| r.iter().map(|&v| i64::from(v)).collect()).collect(),
            box_scale: self.box_scale.iter().map(|&v| f64::from(v)).collect(),
            box_bias: self.box_bias.iter().map(|&v| f64::from(v)).collect(),
            out: self.out.iter().map(|&v| f64::from(v)).collect(),
            offset: f64::from(self.offset),
        };
        serde_json::to_string(&raw)
            .map_err(|e| Error::Config(format!("failed to serialize Box-Edges table: {e}")))
    }

    /// Deterministic content fingerprint (`"box-edges-v1:<32-hex>"`) over all canonical table
    /// weights (normalizing `-0.0` to `+0.0`), mirroring [`crate::LoadedRankTable::fingerprint`].
    pub fn fingerprint(&self) -> String {
        const FNV_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        const FNV_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
        #[inline]
        fn feed_bytes(h: &mut u128, bytes: &[u8]) {
            for &b in bytes {
                *h ^= u128::from(b);
                *h = h.wrapping_mul(FNV_PRIME);
            }
        }
        #[inline]
        fn feed_f32(h: &mut u128, v: f32) {
            let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
            feed_bytes(h, &bits.to_le_bytes());
        }
        let mut h = FNV_OFFSET;
        feed_bytes(&mut h, &Self::VERSION.to_le_bytes());
        for &v in &self.center {
            feed_f32(&mut h, v);
        }
        for &v in &self.gain {
            feed_f32(&mut h, v);
        }
        for row in &self.side {
            for &v in row {
                feed_bytes(&mut h, &[v as u8]);
            }
        }
        for &v in &self.side_scale {
            feed_f32(&mut h, v);
        }
        for &v in &self.side_bias {
            feed_f32(&mut h, v);
        }
        for row in &self.box_w {
            for &v in row {
                feed_bytes(&mut h, &[v as u8]);
            }
        }
        for &v in &self.box_scale {
            feed_f32(&mut h, v);
        }
        for &v in &self.box_bias {
            feed_f32(&mut h, v);
        }
        for &v in &self.out {
            feed_f32(&mut h, v);
        }
        feed_f32(&mut h, self.offset);
        format!("box-edges-v{}:{h:032x}", Self::VERSION)
    }
}
