//! Shared fixed-shape JSON conversion and canonical fingerprints for inference readouts.

use std::fmt::Display;

use crate::{Error, Result};

/// Narrow a JSON number only after checking both its source and destination range.
pub(crate) fn finite(table: &str, field: impl Display, i: usize, v: f64) -> Result<f32> {
    if !v.is_finite() {
        return Err(Error::Config(format!("{table} table `{field}[{i}]` must be finite, got {v}")));
    }
    let f = v as f32;
    if !f.is_finite() {
        return Err(Error::Config(format!(
            "{table} table `{field}[{i}]` overflows f32 (must be finite), got {v}"
        )));
    }
    Ok(f)
}

/// Decode a fixed-length coefficient vector with the schema's own gain or scale rules.
pub(crate) fn vector<const N: usize>(
    table: &str,
    field: &str,
    values: &[f64],
    convert: impl Fn(usize, f64) -> Result<f32>,
) -> Result<[f32; N]> {
    if values.len() != N {
        return Err(Error::Config(format!(
            "{table} table `{field}` length mismatch: expected {N}, got {}",
            values.len()
        )));
    }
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
    if rows.len() != R {
        return Err(Error::Config(format!(
            "{table} table `{field}` row count mismatch: expected {R}, got {}",
            rows.len()
        )));
    }
    let mut out = [[U::default(); C]; R];
    for (r, row) in rows.iter().enumerate() {
        if row.len() != C {
            return Err(Error::Config(format!(
                "{table} table `{field}[{r}]` width mismatch: expected {C}, got {}",
                row.len()
            )));
        }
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

    pub(crate) fn quantized(&mut self, values: &[i8]) {
        self.bytes(values.iter().map(|&v| v as u8));
    }

    pub(crate) fn finish(self, prefix: impl Display) -> String {
        format!("{prefix}:{:032x}", self.0)
    }
}
