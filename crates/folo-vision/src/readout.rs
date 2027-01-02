//! Shared fixed-shape JSON conversion and canonical fingerprints for inference readouts.

#[cfg(test)]
mod tests;

use std::fmt::Display;
use std::sync::{Arc, OnceLock};

use folo_nn::io::Metadata;

use crate::fusion::ScoreRule;
use crate::model::HeadMode;
use crate::{Error, LoadedEdgeTable, LoadedRankTable, Result};

// Keep JSON intact through inference loads, clones and export. A malformed unused table
// must never prevent loading the other table or running plain inference.
struct Embedded<T> {
    json: String,
    parsed: OnceLock<std::result::Result<Arc<T>, String>>,
}

impl<T> Embedded<T> {
    fn new(json: &str) -> Arc<Self> {
        Arc::new(Self { json: json.to_owned(), parsed: OnceLock::new() })
    }

    fn get(&self, key: &str, parse: fn(&str) -> Result<T>) -> Result<Arc<T>> {
        self.parsed
            .get_or_init(|| {
                parse(&self.json).map(Arc::new).map_err(|e| format!("invalid embedded {key}: {e}"))
            })
            .clone()
            .map_err(Error::Config)
    }
}

#[derive(Clone, Default)]
pub(crate) struct EmbeddedTables {
    rank: Option<Arc<Embedded<LoadedRankTable>>>,
    edge: Option<Arc<Embedded<LoadedEdgeTable>>>,
}

impl EmbeddedTables {
    short_fns! {
        pub(crate) fn from_metadata(meta: &Metadata) -> Self => Self { rank: meta.rank_table_json().map(Embedded::new), edge: meta.edge_table_json().map(Embedded::new) } => "Captures any embedded rank and edge tables from `meta`.";
        pub(crate) fn has_rank(&self) -> bool => self.rank.is_some() => "Whether an embedded rank table is present.";
        pub(crate) fn has_edge(&self) -> bool => self.edge.is_some() => "Whether an embedded edge table is present.";
        pub(crate) fn parse_rank(&self) -> Result<Option<Arc<LoadedRankTable>>> => self.rank.as_ref().map(|r| r.get(Metadata::RANK_TABLE, LoadedRankTable::from_json_str)).transpose() => "Parses and caches the embedded rank table, if present.";
        pub(crate) fn edge(&self) -> Result<Option<Arc<LoadedEdgeTable>>> => self.edge.as_ref().map(|e| e.get(Metadata::EDGE_TABLE, LoadedEdgeTable::from_json_str)).transpose() => "Parses and caches the embedded edge table, if present.";
    }

    pub(crate) fn store(&self, meta: &mut Metadata) {
        if let Some(rank) = &self.rank {
            meta.extra.insert(Metadata::RANK_TABLE.into(), rank.json.clone());
        }
        if let Some(edge) = &self.edge {
            meta.extra.insert(Metadata::EDGE_TABLE.into(), edge.json.clone());
        }
    }

    pub(crate) fn rank(
        &self,
        head: HeadMode,
        score: ScoreRule,
        alpha: f32,
        has_iou_head: bool,
    ) -> Result<Option<Arc<LoadedRankTable>>> {
        let (HeadMode::O2m, ScoreRule::DflRank) = (head, score) else {
            return Ok(None);
        };
        let Some(rank) = self.parse_rank()? else {
            return Ok(None);
        };
        config_checks!(
            rank.is_iou_aware() && !has_iou_head => "embedded 27-feature IoU folo.rank_table requires a FOLO v2 model with an iou_head";
            rank.is_iou_aware() && alpha > 0.0 => "{}", LoadedRankTable::EMBEDDED_ALPHA_ERROR;
        );
        Ok(Some(rank))
    }
}

/// Narrow a JSON number only after checking both its source and destination range.
pub(crate) fn finite(table: &str, field: impl Display, i: usize, v: f64) -> Result<f32> {
    let f = v as f32;
    config_checks!(
        !v.is_finite() => "{table} table `{field}[{i}]` must be finite, got {v}";
        !f.is_finite() => "{table} table `{field}[{i}]` overflows f32 (must be finite), got {v}";
    );
    Ok(f)
}

/// Decode a fixed-length coefficient vector with the schema's own gain or scale rules.
pub(crate) fn vector<const N: usize>(
    table: &str,
    field: &str,
    values: &[f64],
    convert: impl Fn(usize, f64) -> Result<f32>,
) -> Result<[f32; N]> {
    config_error_if!(
        values.len() != N,
        "{table} table `{field}` length mismatch: expected {N}, got {}",
        values.len()
    );
    let mut out = [0.; N];
    for (i, &v) in values.iter().enumerate() {
        out[i] = convert(i, v)?;
    }
    Ok(out)
}

/// Check each row immediately before converting it, preserving the first bad field and index.
pub(crate) fn matrix<const R: usize, const C: usize, T: Copy, U: Default + Copy>(
    table: &str,
    field: &str,
    rows: &[Vec<T>],
    convert: impl Fn(usize, usize, T) -> Result<U>,
) -> Result<[[U; C]; R]> {
    config_error_if!(
        rows.len() != R,
        "{table} table `{field}` row count mismatch: expected {R}, got {}",
        rows.len()
    );
    let mut out = [[U::default(); C]; R];
    for (r, row) in rows.iter().enumerate() {
        config_error_if!(
            row.len() != C,
            "{table} table `{field}[{r}]` width mismatch: expected {C}, got {}",
            row.len()
        );
        for (c, &v) in row.iter().enumerate() {
            out[r][c] = convert(r, c, v)?;
        }
    }
    Ok(out)
}

/// FNV-1a over a little-endian schema tag followed by coefficients in wire order.
pub(crate) struct Fingerprint(u128);

impl Fingerprint {
    pub(crate) fn new(tag: u32) -> Self {
        let mut h = Self(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d);
        h.bytes(tag.to_le_bytes());
        h
    }

    fn bytes(&mut self, bytes: impl IntoIterator<Item = u8>) {
        for b in bytes {
            self.0 ^= u128::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
    }

    pub(crate) fn floats(&mut self, values: &[f32]) {
        for &value in values {
            let bits = if value == 0.0 { 0 } else { value.to_bits() };
            self.bytes(bits.to_le_bytes());
        }
    }

    short_fns! {
        pub(crate) fn quantized(&mut self, values: &[i8]) => self.bytes(values.iter().map(|&v| v as u8)) => "Feeds quantized `i8` bytes into the fingerprint.";
        pub(crate) fn finish(self, prefix: impl Display) -> String => format!("{prefix}:{:032x}", self.0) => "Formats the final prefixed hex fingerprint.";
    }
}
