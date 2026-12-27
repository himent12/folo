//! Wire fields shared by the native and browser detector bindings.
//! The server accepts a narrower set of NMS names and reports its own errors.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::nms::{DEFAULT_SOFT_NMS_SIGMA, NmsKind};

/// Limit quadratic Matrix-NMS work in both bindings.
pub const MAX_MATRIX_NMS_CANDIDATES: usize = 1024;

/// Parse a named option through its strict wire parser, including aliases.
pub fn deserialize_name<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: std::str::FromStr,
    T::Err: fmt::Display,
{
    Option::<String>::deserialize(deserializer)?.map(|s| s.parse()).transpose().map_err(de::Error::custom)
}

/// Accept only canonical decimal class IDs that fit in a u32.
pub fn parse_class_id_key(key: &str) -> Option<u32> {
    match key.as_bytes() {
        b"0" => Some(0),
        [b'1'..=b'9', ..] => key.parse().ok(),
        _ => None,
    }
}

/// Serde field parsers that preserve the spelling of the caller's option names in errors.
pub struct Fields<const CAMEL_CASE: bool>;

/// Native JSON fields.
pub type SnakeCase = Fields<false>;
/// JavaScript fields.
pub type CamelCase = Fields<true>;

impl<const CAMEL_CASE: bool> Fields<CAMEL_CASE> {
    /// Accept null, a shorthand name or a tagged NMS object.
    pub fn nms_kind<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<NmsKind>, D::Error> {
        let field = if CAMEL_CASE { "nmsKind" } else { "nms_kind" };
        let sigma = DEFAULT_SOFT_NMS_SIGMA;
        let kind = match Option::<serde_json::Value>::deserialize(deserializer)? {
            None | Some(serde_json::Value::Null) => return Ok(None),
            Some(serde_json::Value::String(mut s)) => {
                s.make_ascii_lowercase();
                match s.trim() {
                    "standard" | "hard" | "nms" => NmsKind::Standard,
                    "diou" => NmsKind::Diou,
                    "soft_linear" | "soft-linear" | "softlinear" => NmsKind::SoftLinear,
                    "soft_gaussian" | "soft-gaussian" | "softgaussian" => NmsKind::SoftGaussian { sigma },
                    "matrix_linear" | "matrix-linear" | "matrixlinear" => NmsKind::MatrixLinear,
                    "matrix_gaussian" | "matrix-gaussian" | "matrixgaussian" => {
                        NmsKind::MatrixGaussian { sigma }
                    }
                    other => {
                        return Err(de::Error::custom(format!(
                            "unknown {field} `{other}` (expected standard, diou, soft_linear, soft_gaussian, matrix_linear, or matrix_gaussian)"
                        )));
                    }
                }
            }
            Some(value) => serde_json::from_value(value).map_err(de::Error::custom)?,
        };
        if let NmsKind::SoftGaussian { sigma } | NmsKind::MatrixGaussian { sigma } = kind
            && (!sigma.is_finite() || sigma <= 0.0)
        {
            return Err(de::Error::custom(format!("{field} sigma must be finite and > 0, got {sigma}")));
        }
        Ok(Some(kind))
    }

    /// Validate each threshold before narrowing or inserting, including repeated keys.
    pub fn per_class_conf<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<BTreeMap<u32, f32>>, D::Error> {
        Ok(Option::<Thresholds<CAMEL_CASE>>::deserialize(deserializer)?.map(|v| v.0))
    }
}

// Borrow unescaped keys from JSON text and accept owned keys from parsed objects.
#[derive(Deserialize)]
#[serde(transparent)]
struct ClassKey<'a>(#[serde(borrow)] std::borrow::Cow<'a, str>);

struct Thresholds<const CAMEL_CASE: bool>(BTreeMap<u32, f32>);

impl<'de, const CAMEL_CASE: bool> Deserialize<'de> for Thresholds<CAMEL_CASE> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Map(&'static str);
        impl<'de> Visitor<'de> for Map {
            type Value = BTreeMap<u32, f32>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object mapping non-negative integer class IDs to thresholds in [0, 1]")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let field = self.0;
                let mut map = BTreeMap::new();
                while let Some((ClassKey(k), v)) = access.next_entry::<ClassKey<'de>, f64>()? {
                    let id = parse_class_id_key(&k).ok_or_else(|| {
                        de::Error::custom(format!(
                            "{field} key `{k}` must be a non-negative integer class ID"
                        ))
                    })?;
                    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                        return Err(de::Error::custom(format!(
                            "{field}[{k}] must be finite and in [0, 1], got {v}"
                        )));
                    }
                    map.insert(id, v as f32);
                }
                Ok(map)
            }
        }

        deserializer
            .deserialize_map(Map(if CAMEL_CASE { "perClassConf" } else { "per_class_conf" }))
            .map(Self)
    }
}
