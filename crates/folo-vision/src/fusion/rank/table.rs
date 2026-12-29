//! Runtime JSON loading and validation for 25-feature and 27-feature IoU-aware DFL-Rank tables.
//!
//! Parses the exact JSON schema written by `bench/fusion/train_rank.py` (`.json` / `--json`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{FEATURES, HIDDEN, IOU_FEATURES, RankTable};
use crate::error::{Error, Result};
use crate::readout::{self, Fingerprint};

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

fn to_array<const N: usize>(field: &str, values: &[f64], non_zero: bool) -> Result<[f32; N]> {
    readout::vector("rank", field, values, |i, v| {
        let f = readout::finite("rank", field, i, v)?;
        config_error_if!(non_zero && f == 0.0, "rank table `{field}[{i}]` must be non-zero, got {v}");
        Ok(f)
    })
}

fn build_table<const F: usize>(raw: RawRankTable) -> Result<Box<RankTable<F>>> {
    let center = to_array::<F>("center", &raw.center, false)?;
    let gain = to_array::<F>("gain", &raw.gain, true)?;
    let bias = to_array::<HIDDEN>("bias", &raw.bias, false)?;
    let output = to_array::<HIDDEN>("output", &raw.output, false)?;
    let linear = to_array::<F>("linear", &raw.linear, false)?;
    let shift = readout::finite("rank", "shift", 0, raw.shift)?;
    let input = readout::matrix("rank", "input", &raw.input, |r, c, v| {
        readout::finite("rank", format_args!("input[{r}]"), c, v)
    })?;
    Ok(Box::new(RankTable { center, gain, bias, output, linear, shift, input }))
}

impl LoadedRankTable {
    /// Shared configuration error for front ends that supply their own IoU-alpha hint.
    pub const EMBEDDED_ALPHA_ERROR: &str =
        "embedded 27-feature IoU folo.rank_table requires iou_alpha == 0.0";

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
        fn hash_table<const F: usize>(t: &RankTable<F>) -> String {
            let mut h = Fingerprint::new(F as u32);
            h.floats(&t.center);
            h.floats(&t.gain);
            h.floats(&t.bias);
            h.floats(&t.output);
            h.floats(&t.linear);
            h.floats(&[t.shift]);
            h.floats(t.input.as_flattened());
            h.finish(format_args!("dfl-rank-{F}"))
        }
        match self {
            Self::Base(t) => hash_table(t),
            Self::Iou(t) => hash_table(t),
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
        self.serialize_json(true)
    }

    /// Compact JSON for embedding in a detector header.
    pub fn to_compact_json_string(&self) -> Result<String> {
        self.serialize_json(false)
    }

    fn serialize_json(&self, pretty: bool) -> Result<String> {
        fn encode<const F: usize>(t: &RankTable<F>) -> RawRankTable {
            RawRankTable {
                num_features: F,
                center: t.center.iter().map(|&v| f64::from(v)).collect(),
                gain: t.gain.iter().map(|&v| f64::from(v)).collect(),
                bias: t.bias.iter().map(|&v| f64::from(v)).collect(),
                output: t.output.iter().map(|&v| f64::from(v)).collect(),
                linear: t.linear.iter().map(|&v| f64::from(v)).collect(),
                shift: f64::from(t.shift),
                input: t.input.iter().map(|r| r.iter().map(|&v| f64::from(v)).collect()).collect(),
            }
        }
        let raw = match self {
            Self::Base(t) => encode(t),
            Self::Iou(t) => encode(t),
        };
        if pretty { serde_json::to_string_pretty(&raw) } else { serde_json::to_string(&raw) }
            .map_err(|e| Error::Config(format!("failed to serialize DFL-Rank table: {e}")))
    }
}
