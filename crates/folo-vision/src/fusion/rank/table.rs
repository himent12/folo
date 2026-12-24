//! Runtime JSON loading and validation for 25-feature and 27-feature IoU-aware DFL-Rank tables.
//!
//! Parses the exact JSON schema written by `bench/fusion/train_rank.py` (`.json` / `--json`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{FEATURES, HIDDEN, IOU_FEATURES, RankTable};
use crate::error::{Error, Result};

/// A runtime-loaded DFL-Rank readout table: either standard 25-feature (`Base`) or 27-feature
/// IoU-aware (`Iou`, appending `kept_iou_logit` and `cluster_mean_iou_logit`).
#[derive(Clone, Debug, PartialEq)]
pub enum LoadedRankTable {
    /// Standard 25-feature DFL-Rank readout table (same feature layout as the built-in COCO table).
    Base(Box<RankTable<FEATURES>>),
    /// 27-feature IoU-aware DFL-Rank readout table (requires a model with an `iou_head` and `iou_alpha == 0.0`).
    Iou(Box<RankTable<IOU_FEATURES>>),
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RawRankTable {
    num_features: usize,
    center: Vec<f64>,
    gain: Vec<f64>,
    bias: Vec<f64>,
    output: Vec<f64>,
    linear: Vec<f64>,
    shift: f64,
    input: Vec<Vec<f64>>,
}

fn check_f32(field: &str, idx: usize, v: f64, non_zero: bool) -> Result<f32> {
    if !v.is_finite() {
        return Err(Error::Config(format!("rank table `{field}[{idx}]` must be finite, got {v}")));
    }
    let f = v as f32;
    if !f.is_finite() {
        return Err(Error::Config(format!(
            "rank table `{field}[{idx}]` overflows f32 (must be finite), got {v}"
        )));
    }
    if non_zero && f == 0.0 {
        return Err(Error::Config(format!("rank table `{field}[{idx}]` must be non-zero, got {v}")));
    }
    Ok(f)
}

fn to_array<const N: usize>(field: &str, values: &[f64], non_zero: bool) -> Result<[f32; N]> {
    if values.len() != N {
        return Err(Error::Config(format!(
            "rank table `{field}` length mismatch: expected {N}, got {}",
            values.len()
        )));
    }
    let mut out = [0.0f32; N];
    for (i, &v) in values.iter().enumerate() {
        out[i] = check_f32(field, i, v, non_zero)?;
    }
    Ok(out)
}

fn build_table<const F: usize>(raw: RawRankTable) -> Result<Box<RankTable<F>>> {
    let center = to_array::<F>("center", &raw.center, false)?;
    let gain = to_array::<F>("gain", &raw.gain, true)?;
    let bias = to_array::<HIDDEN>("bias", &raw.bias, false)?;
    let output = to_array::<HIDDEN>("output", &raw.output, false)?;
    let linear = to_array::<F>("linear", &raw.linear, false)?;
    let shift = check_f32("shift", 0, raw.shift, false)?;
    if raw.input.len() != F {
        return Err(Error::Config(format!(
            "rank table `input` row count mismatch: expected {F}, got {}",
            raw.input.len()
        )));
    }
    let mut input = [[0.0f32; HIDDEN]; F];
    for (r, row) in raw.input.iter().enumerate() {
        if row.len() != HIDDEN {
            return Err(Error::Config(format!(
                "rank table `input[{r}]` width mismatch: expected {HIDDEN}, got {}",
                row.len()
            )));
        }
        for (c, &v) in row.iter().enumerate() {
            input[r][c] = check_f32(&format!("input[{r}]"), c, v, false)?;
        }
    }
    Ok(Box::new(RankTable { center, gain, bias, output, linear, shift, input }))
}

impl LoadedRankTable {
    /// Feature count expected by this table (`25` for [`Self::Base`], `27` for [`Self::Iou`]).
    #[inline]
    pub const fn num_features(&self) -> usize {
        match self {
            Self::Base(_) => FEATURES,
            Self::Iou(_) => IOU_FEATURES,
        }
    }

    /// True when this table expects the two appended IoU-head features (`27` features total).
    #[inline]
    pub const fn is_iou_aware(&self) -> bool {
        matches!(self, Self::Iou(_))
    }

    /// Deterministic content fingerprint (`"dfl-rank-25:<hex>"` or `"dfl-rank-27:<hex>"`) over
    /// all canonical table weights (normalizing `-0.0` to `+0.0`), suitable for recording which
    /// rank table produced calibrated thresholds.
    pub fn fingerprint(&self) -> String {
        fn hash_table<const F: usize>(t: &RankTable<F>) -> u128 {
            const FNV_OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
            const FNV_PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
            let mut h = FNV_OFFSET;
            let mut feed_bytes = |bytes: &[u8]| {
                for &b in bytes {
                    h ^= u128::from(b);
                    h = h.wrapping_mul(FNV_PRIME);
                }
            };
            feed_bytes(&(F as u32).to_le_bytes());
            let mut feed_f32 = |v: f32| {
                let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
                feed_bytes(&bits.to_le_bytes());
            };
            for &v in &t.center {
                feed_f32(v);
            }
            for &v in &t.gain {
                feed_f32(v);
            }
            for &v in &t.bias {
                feed_f32(v);
            }
            for &v in &t.output {
                feed_f32(v);
            }
            for &v in &t.linear {
                feed_f32(v);
            }
            feed_f32(t.shift);
            for row in &t.input {
                for &v in row {
                    feed_f32(v);
                }
            }
            h
        }
        match self {
            Self::Base(t) => format!("dfl-rank-{FEATURES}:{:032x}", hash_table(t)),
            Self::Iou(t) => format!("dfl-rank-{IOU_FEATURES}:{:032x}", hash_table(t)),
        }
    }

    /// Parse and validate a DFL-Rank JSON table emitted by `bench/fusion/train_rank.py`.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw: RawRankTable = serde_json::from_str(json)
            .map_err(|e| Error::Config(format!("invalid DFL-Rank table JSON: {e}")))?;
        match raw.num_features {
            FEATURES => Ok(Self::Base(build_table::<FEATURES>(raw)?)),
            IOU_FEATURES => Ok(Self::Iou(build_table::<IOU_FEATURES>(raw)?)),
            other => Err(Error::Config(format!(
                "unsupported DFL-Rank table `num_features`: expected {FEATURES} or {IOU_FEATURES}, got {other}"
            ))),
        }
    }

    /// Read, parse, and validate a DFL-Rank JSON table file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        Self::from_json_str(&text)
    }

    /// Serialize this table back to the canonical JSON schema written by `bench/fusion/train_rank.py`.
    pub fn to_json_string(&self) -> Result<String> {
        let raw = match self {
            Self::Base(t) => RawRankTable {
                num_features: FEATURES,
                center: t.center.iter().map(|&v| f64::from(v)).collect(),
                gain: t.gain.iter().map(|&v| f64::from(v)).collect(),
                bias: t.bias.iter().map(|&v| f64::from(v)).collect(),
                output: t.output.iter().map(|&v| f64::from(v)).collect(),
                linear: t.linear.iter().map(|&v| f64::from(v)).collect(),
                shift: f64::from(t.shift),
                input: t.input.iter().map(|r| r.iter().map(|&v| f64::from(v)).collect()).collect(),
            },
            Self::Iou(t) => RawRankTable {
                num_features: IOU_FEATURES,
                center: t.center.iter().map(|&v| f64::from(v)).collect(),
                gain: t.gain.iter().map(|&v| f64::from(v)).collect(),
                bias: t.bias.iter().map(|&v| f64::from(v)).collect(),
                output: t.output.iter().map(|&v| f64::from(v)).collect(),
                linear: t.linear.iter().map(|&v| f64::from(v)).collect(),
                shift: f64::from(t.shift),
                input: t.input.iter().map(|r| r.iter().map(|&v| f64::from(v)).collect()).collect(),
            },
        };
        serde_json::to_string_pretty(&raw)
            .map_err(|e| Error::Config(format!("failed to serialize DFL-Rank table: {e}")))
    }
}
