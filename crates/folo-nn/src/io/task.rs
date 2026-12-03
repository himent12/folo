//! Task-tagged `.folo` v1 metadata (`folo.task`, docs/FORMAT.md): [`TaskKind`], [`CustomMetadata`],
//! and [`FileMetadata`].

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::meta::{
    CHECKPOINT_KEYS, FORMAT_VERSION, FileKind, FloatDType, Metadata, parse_dtype, parse_format, parse_fused,
    parse_kind,
};
use super::{ensure_err, parse_json, to_json};
use crate::{Error, Result};

/// Task identifier carried by `folo.task` (docs/FORMAT.md).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TaskKind {
    /// Object detection (`folo`, `folo2`; omitted on write, absent or `"detect"` on read).
    Detect,
    /// World modeling (`folo.task = "world"`).
    World,
    /// Any other valid non-detection task name (`[a-z][a-z0-9_-]*`).
    Other(String),
}

impl TaskKind {
    /// Wire string for `folo.task`.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Detect => "detect",
            Self::World => "world",
            Self::Other(s) => s.as_str(),
        }
    }

    /// True if this task is object detection (`"detect"`).
    pub fn is_detect(&self) -> bool {
        self.as_str() == "detect"
    }

    /// Parse and validate a `folo.task` string (`[a-z][a-z0-9_-]*`).
    pub fn parse(s: &str) -> Result<Self> {
        ensure_err!(
            is_valid_task_name(s),
            Metadata,
            "invalid folo.task `{s}` (expected lowercase `[a-z][a-z0-9_-]*`)"
        );
        Ok(match s {
            "detect" => Self::Detect,
            "world" => Self::World,
            other => Self::Other(other.to_string()),
        })
    }
}

impl fmt::Display for TaskKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TaskKind {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

pub(crate) fn is_valid_task_name(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_lowercase()
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

fn extract_family_spec(config: &Value) -> Result<(String, u32)> {
    let obj =
        config.as_object().ok_or_else(|| Error::Metadata("folo.config must be a JSON object".into()))?;
    let family =
        obj.get("family").and_then(Value::as_str).filter(|s| !s.is_empty() && s.trim() == *s).ok_or_else(
            || {
                Error::Metadata(
                    "folo.config.family must be a non-empty string without surrounding whitespace".into(),
                )
            },
        )?;
    ensure_err!(
        !matches!(family, "folo" | "folo2"),
        Metadata,
        "folo.config.family `{family}` is reserved for detection models"
    );
    let spec = obj
        .get("spec")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v >= 1)
        .ok_or_else(|| Error::Metadata("folo.config.spec must be an integer >= 1".into()))?;
    Ok((family.to_string(), spec))
}

/// Typed metadata for a non-detection `.folo` v1 file (`folo.task != "detect"`, docs/FORMAT.md).
#[derive(Debug, Clone, PartialEq)]
pub struct CustomMetadata {
    /// `folo.task` (required, never `"detect"`).
    pub task: TaskKind,
    /// `folo.kind`.
    pub kind: FileKind,
    /// `folo.arch` (informational, e.g. `"folo-world-n"`).
    pub arch: String,
    /// `folo.config.family` (non-empty, never `"folo"` or `"folo2"`).
    pub family: String,
    /// `folo.config.spec` (`>= 1`).
    pub spec: u32,
    /// `folo.config` as a JSON object carrying `family` and `spec`.
    pub config: Value,
    /// `folo.fused`.
    pub fused: bool,
    /// `folo.dtype`.
    pub dtype: FloatDType,
    /// `folo.metrics` (optional JSON object).
    pub metrics: Option<Value>,
    /// `folo.created` (RFC 3339).
    pub created: Option<String>,
    /// `folo.version`.
    pub version: Option<String>,
    /// Every other key.
    pub extra: BTreeMap<String, String>,
}

impl CustomMetadata {
    /// Build validated metadata for a non-detection file (`F32`, unfused, current crate version).
    ///
    /// `config` must serialise to a JSON object with a non-empty `"family"` (other than `"folo"` /
    /// `"folo2"`) and an integer `"spec"` `>= 1`.
    pub fn new<C: Serialize>(
        task: TaskKind,
        kind: FileKind,
        arch: impl Into<String>,
        config: C,
    ) -> Result<Self> {
        let task = TaskKind::parse(task.as_str())?;
        ensure_err!(
            !task.is_detect(),
            Metadata,
            "CustomMetadata cannot use task `detect`; use Metadata for detection files"
        );
        let config =
            serde_json::to_value(&config).map_err(|e| Error::Metadata(format!("folo.config: {e}")))?;
        let (family, spec) = extract_family_spec(&config)?;
        let m = Self {
            task,
            kind,
            arch: arch.into(),
            family,
            spec,
            config,
            fused: false,
            dtype: FloatDType::F32,
            metrics: None,
            created: None,
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            extra: BTreeMap::new(),
        };
        m.validate()?;
        Ok(m)
    }

    /// Deserialise `folo.config` into a strongly typed config struct.
    pub fn parse_config<C: DeserializeOwned>(&self) -> Result<C> {
        serde_json::from_value(self.config.clone()).map_err(|e| Error::Metadata(format!("folo.config: {e}")))
    }

    /// Validate all non-detection metadata invariants (docs/FORMAT.md).
    pub fn validate(&self) -> Result<()> {
        let parsed = TaskKind::parse(self.task.as_str())?;
        ensure_err!(!parsed.is_detect(), Metadata, "non-detection metadata cannot use folo.task `detect`");
        ensure_err!(
            self.task == parsed,
            Metadata,
            "non-canonical TaskKind `{:?}` for `{}`; use `TaskKind::{parsed:?}`",
            self.task,
            parsed.as_str()
        );
        ensure_err!(!self.arch.trim().is_empty(), Metadata, "folo.arch must not be empty");
        let (cfg_family, cfg_spec) = extract_family_spec(&self.config)?;
        ensure_err!(
            self.family == cfg_family,
            Metadata,
            "folo.config.family `{cfg_family}` does not match metadata family `{}`",
            self.family
        );
        ensure_err!(
            self.spec == cfg_spec,
            Metadata,
            "folo.config.spec `{cfg_spec}` does not match metadata spec `{}`",
            self.spec
        );
        if let Some(metrics) = &self.metrics {
            ensure_err!(metrics.is_object(), Metadata, "folo.metrics must be a JSON object");
        }
        for forbidden in ["folo.classes", "folo.imgsz"] {
            ensure_err!(
                !self.extra.contains_key(forbidden),
                Metadata,
                "`{forbidden}` is not allowed on non-detection task `{}`",
                self.task
            );
        }
        Ok(())
    }

    /// Parse and validate a non-detection `__metadata__` map.
    pub fn from_map(map: &BTreeMap<String, String>) -> Result<Self> {
        let mut extra = map.clone();
        parse_format(&mut extra)?;
        let raw_task = extra
            .remove("folo.task")
            .ok_or_else(|| Error::Metadata("missing required key `folo.task`".into()))?;
        let task = TaskKind::parse(&raw_task)?;
        ensure_err!(!task.is_detect(), Metadata, "folo.task is `detect`; use Metadata for detection files");
        for forbidden in ["folo.classes", "folo.imgsz"] {
            ensure_err!(
                !extra.contains_key(forbidden),
                Metadata,
                "`{forbidden}` is not allowed on non-detection task `{task}`"
            );
        }
        let kind = parse_kind(&mut extra)?;
        let arch = extra
            .remove("folo.arch")
            .ok_or_else(|| Error::Metadata("missing required key `folo.arch`".into()))?;
        let raw_config = extra
            .remove("folo.config")
            .ok_or_else(|| Error::Metadata("missing required key `folo.config`".into()))?;
        let config: Value = parse_json("folo.config", &raw_config)?;
        let (family, spec) = extract_family_spec(&config)?;
        let fused = parse_fused(&mut extra)?;
        let dtype = parse_dtype(&mut extra)?;
        let metrics: Option<Value> =
            extra.remove("folo.metrics").map(|s| parse_json("folo.metrics", &s)).transpose()?;
        let (created, version) = (extra.remove("folo.created"), extra.remove("folo.version"));
        let m =
            Self { task, kind, arch, family, spec, config, fused, dtype, metrics, created, version, extra };
        m.validate()?;
        Ok(m)
    }

    /// The `__metadata__` map to write.
    pub fn to_map(&self) -> BTreeMap<String, String> {
        let mut m = self.extra.clone();
        for k in ["folo.fused", "folo.metrics", "folo.created", "folo.version", "folo.classes", "folo.imgsz"]
        {
            m.remove(k);
        }
        m.extend([
            ("folo.format".into(), FORMAT_VERSION.into()),
            ("folo.task".into(), self.task.as_str().into()),
            ("folo.kind".into(), self.kind.as_str().into()),
            ("folo.arch".into(), self.arch.clone()),
            ("folo.config".into(), to_json(&self.config)),
            ("folo.dtype".into(), self.dtype.as_str().into()),
        ]);
        for (k, v) in [
            ("folo.fused", self.fused.then(|| "true".into())),
            ("folo.metrics", self.metrics.as_ref().map(to_json)),
            ("folo.created", self.created.clone()),
            ("folo.version", self.version.clone()),
        ] {
            if let Some(v) = v {
                m.insert(k.into(), v);
            }
        }
        m
    }

    /// Copy as `weights` metadata: current crate version, checkpoint-only keys dropped.
    pub fn for_weights(&self) -> Self {
        let mut m = self.clone();
        m.kind = FileKind::Weights;
        m.version = Some(env!("CARGO_PKG_VERSION").to_string());
        m.extra.retain(|k, _| !CHECKPOINT_KEYS.contains(&k.as_str()));
        m
    }
}

/// Metadata of any `.folo` v1 file: either object detection or a task-tagged custom model.
#[derive(Debug, Clone, PartialEq)]
pub enum FileMetadata {
    /// Object detection (`folo`, `folo2`; `folo.task` omitted on write, absent or `"detect"` on read).
    Detect(Metadata),
    /// Non-detection task (`folo.task = "world"`, etc.).
    Custom(CustomMetadata),
}

impl FileMetadata {
    /// Parse and validate any `.folo` v1 `__metadata__` map, dispatching on `folo.task`.
    pub fn from_map(map: &BTreeMap<String, String>) -> Result<Self> {
        match map.get("folo.task").map(String::as_str) {
            None | Some("detect") => Metadata::from_map(map).map(Self::Detect),
            Some(_) => CustomMetadata::from_map(map).map(Self::Custom),
        }
    }

    /// The `__metadata__` map to write.
    pub fn to_map(&self) -> BTreeMap<String, String> {
        match self {
            Self::Detect(m) => m.to_map(),
            Self::Custom(m) => m.to_map(),
        }
    }

    /// Validate all invariants of the underlying metadata variant.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Detect(m) => m.validate(),
            Self::Custom(m) => m.validate(),
        }
    }

    /// Copy as `weights` metadata: current crate version, checkpoint-only keys dropped.
    pub fn for_weights(&self) -> Self {
        match self {
            Self::Detect(m) => Self::Detect(m.for_weights()),
            Self::Custom(m) => Self::Custom(m.for_weights()),
        }
    }

    /// The file's task (`TaskKind::Detect` for detection files).
    pub fn task(&self) -> TaskKind {
        match self {
            Self::Detect(_) => TaskKind::Detect,
            Self::Custom(m) => m.task.clone(),
        }
    }

    /// `folo.kind`.
    pub fn kind(&self) -> FileKind {
        match self {
            Self::Detect(m) => m.kind,
            Self::Custom(m) => m.kind,
        }
    }

    /// `folo.arch`.
    pub fn arch(&self) -> &str {
        match self {
            Self::Detect(m) => &m.arch,
            Self::Custom(m) => &m.arch,
        }
    }

    /// `folo.fused`.
    pub fn fused(&self) -> bool {
        match self {
            Self::Detect(m) => m.fused,
            Self::Custom(m) => m.fused,
        }
    }

    /// `folo.dtype`.
    pub fn dtype(&self) -> FloatDType {
        match self {
            Self::Detect(m) => m.dtype,
            Self::Custom(m) => m.dtype,
        }
    }

    /// Unmodelled metadata keys (including checkpoint contracts and unknown `folo.*` keys).
    pub fn extra(&self) -> &BTreeMap<String, String> {
        match self {
            Self::Detect(m) => &m.extra,
            Self::Custom(m) => &m.extra,
        }
    }

    /// Detection metadata, if this file is a detection model.
    pub fn as_detect(&self) -> Option<&Metadata> {
        match self {
            Self::Detect(m) => Some(m),
            Self::Custom(_) => None,
        }
    }

    /// Custom task metadata, if this file is a non-detection model.
    pub fn as_custom(&self) -> Option<&CustomMetadata> {
        match self {
            Self::Detect(_) => None,
            Self::Custom(m) => Some(m),
        }
    }

    pub(crate) fn set_kind(&mut self, kind: FileKind) {
        match self {
            Self::Detect(m) => m.kind = kind,
            Self::Custom(m) => m.kind = kind,
        }
    }

    pub(crate) fn set_fused(&mut self, fused: bool) {
        match self {
            Self::Detect(m) => m.fused = fused,
            Self::Custom(m) => m.fused = fused,
        }
    }

    pub(crate) fn set_dtype(&mut self, dtype: FloatDType) {
        match self {
            Self::Detect(m) => m.dtype = dtype,
            Self::Custom(m) => m.dtype = dtype,
        }
    }
}

impl From<Metadata> for FileMetadata {
    fn from(m: Metadata) -> Self {
        Self::Detect(m)
    }
}

impl From<CustomMetadata> for FileMetadata {
    fn from(m: CustomMetadata) -> Self {
        Self::Custom(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_kind_validation() {
        assert_eq!(TaskKind::parse("detect").unwrap(), TaskKind::Detect);
        assert_eq!(TaskKind::parse("world").unwrap(), TaskKind::World);
        assert_eq!(TaskKind::parse("video_gen-2").unwrap(), TaskKind::Other("video_gen-2".into()));
        assert_eq!(TaskKind::World.to_string(), "world");
        for bad in ["", "World", "1world", "-world", "_world", "world.v1", "world/1", "world 1"] {
            assert!(TaskKind::parse(bad).is_err(), "{bad}");
        }
    }
}
