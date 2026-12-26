//! `world.yaml` manifest schema, parsing, validation, and auto-detection.

use crate::dataset::Split;
use crate::error::{DataError, Result};
use crate::world::types::ActionSpace;
use crate::world::{bail_fmt, guard_io, strip_bom};
use serde::{Deserialize, Deserializer, Serialize};
use std::path::{Path, PathBuf};

/// Canonical manifest filename at the root of a world dataset directory.
pub const WORLD_MANIFEST_FILE: &str = "world.yaml";
/// Supported `world.yaml` format version.
pub const WORLD_FORMAT_VERSION: u32 = 1;

/// On-disk storage layout for a world episode dataset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorldStorage {
    /// Packed `.fep` binary episode shards (`shards/<split>-XXXX.fep`).
    Packed,
    /// Loose episode directories (`episodes/<split>/<ep>/frames/*.png|jpg` + `steps.jsonl`).
    Frames,
}

/// Frame encoding codec stored in `.fep` shards or loose frame folders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameCodec {
    /// Uncompressed contiguous RGB24 (`width * height * 3` bytes per frame).
    RawRgb24,
    /// Lossless PNG bytes.
    Png,
    /// Lossy JPEG bytes.
    Jpeg,
}

impl FrameCodec {
    /// Wire code stored in the `.fep` shard header.
    pub fn to_u32(self) -> u32 {
        self as u32
    }

    /// Parses a wire code from a `.fep` shard header.
    pub fn from_u32(v: u32) -> Option<Self> {
        [FrameCodec::RawRgb24, FrameCodec::Png, FrameCodec::Jpeg].get(v as usize).copied()
    }

    /// Typical file extension for loose frame storage.
    pub fn extension(self) -> &'static str {
        ["rgb", "png", "jpg"][self as usize]
    }
}

fn deserialize_string_or_vec<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    match Option::<OneOrMany>::deserialize(d)? {
        None => Ok(Vec::new()),
        Some(OneOrMany::One(s)) => Ok(vec![s]),
        Some(OneOrMany::Many(v)) => Ok(v),
    }
}

/// Relative shard paths (for [`WorldStorage::Packed`]) or episode directory paths (for [`WorldStorage::Frames`])
/// per split.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldSplits {
    /// Training split paths (relative to the dataset root).
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub train: Vec<String>,
    /// Validation split paths (relative to the dataset root).
    #[serde(deserialize_with = "deserialize_string_or_vec", alias = "valid")]
    pub val: Vec<String>,
    /// Optional test split paths (relative to the dataset root).
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub test: Vec<String>,
}

impl WorldSplits {
    /// Paths configured for `split`.
    pub fn paths(&self, split: Split) -> &[String] {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
            Split::Test => &self.test,
        }
    }

    /// Mutable paths configured for `split`.
    pub fn paths_mut(&mut self, split: Split) -> &mut Vec<String> {
        match split {
            Split::Train => &mut self.train,
            Split::Val => &mut self.val,
            Split::Test => &mut self.test,
        }
    }

    /// True if all splits are empty.
    pub fn is_empty(&self) -> bool {
        self.train.is_empty() && self.val.is_empty() && self.test.is_empty()
    }
}

/// Top-level `world.yaml` manifest describing an episode dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldManifest {
    /// Format version (must be `1`).
    pub format_version: u32,
    /// Storage layout (`packed` or `frames`).
    pub storage: WorldStorage,
    /// Frame codec (`raw_rgb24`, `png`, or `jpeg`).
    pub codec: FrameCodec,
    /// Nominal playback / simulation framerate in frames per second.
    pub fps: f32,
    /// Nominal `[width, height]` frame resolution in pixels.
    pub resolution: [u32; 2],
    /// Optional source environment name (e.g. `"arena"`, `"breakout"`, `"drive"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<String>,
    /// Optional generator seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Action space specification.
    pub action_space: ActionSpace,
    /// Whether per-step scalar rewards are stored.
    #[serde(default)]
    pub has_rewards: bool,
    /// Whether per-step [`crate::world::types::DoneFlag`] values are stored.
    #[serde(default)]
    pub has_dones: bool,
    /// Per-split shard or directory paths.
    #[serde(default)]
    pub splits: WorldSplits,
}

impl WorldManifest {
    /// Parses a `world.yaml` string and validates every field.
    pub fn from_yaml_str(text: &str) -> Result<Self> {
        let manifest: Self = serde_yaml::from_str(strip_bom(text))
            .map_err(|e| DataError::Format(format!("invalid world.yaml: {e}")))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Serialises this manifest to YAML.
    pub fn to_yaml_string(&self) -> Result<String> {
        self.validate()?;
        serde_yaml::to_string(self)
            .map_err(|e| DataError::Format(format!("failed to serialise world.yaml: {e}")))
    }

    /// Reads and validates a `world.yaml` file (honouring [`crate::guard::check`]).
    pub fn read_from(path: &Path) -> Result<Self> {
        guard_io(path)?;
        let text = std::fs::read_to_string(path).map_err(|e| DataError::io(path, e))?;
        Self::from_yaml_str(&text)
    }

    /// Writes this manifest to `path`.
    pub fn write_to(&self, path: &Path) -> Result<()> {
        let yaml = self.to_yaml_string()?;
        std::fs::write(path, yaml).map_err(|e| DataError::io(path, e))
    }

    /// Validates all manifest fields.
    pub fn validate(&self) -> Result<()> {
        if self.format_version != WORLD_FORMAT_VERSION {
            bail_fmt!(
                "unsupported world.yaml format_version {} (expected {WORLD_FORMAT_VERSION})",
                self.format_version
            );
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            bail_fmt!("world.yaml fps must be positive and finite, got {}", self.fps);
        }
        if self.resolution[0] == 0 || self.resolution[1] == 0 {
            bail_fmt!("world.yaml resolution must be non-zero, got {:?}", self.resolution);
        }
        if self.storage == WorldStorage::Frames && self.codec == FrameCodec::RawRgb24 {
            bail_fmt!("loose `frames` storage requires `png` or `jpeg` codec (use `packed` for `raw_rgb24`)");
        }
        self.action_space.validate()
    }
}

/// Result of locating a world dataset on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldLocation {
    /// Root directory of the world dataset.
    pub root: PathBuf,
    /// Path to `world.yaml` (or `world.yml`).
    pub manifest: PathBuf,
}

/// Locates a world dataset from a `world.yaml`/`world.yml` path or dataset directory.
pub fn locate_world(path: &Path) -> Result<WorldLocation> {
    guard_io(path)?;
    if path.is_file() {
        let root = path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        crate::unfinished::check(&root)?;
        return Ok(WorldLocation { root, manifest: path.to_path_buf() });
    }
    if path.is_dir() {
        crate::unfinished::check(path)?;
        for name in [WORLD_MANIFEST_FILE, "world.yml"] {
            let candidate = path.join(name);
            if candidate.is_file() {
                guard_io(&candidate)?;
                return Ok(WorldLocation { root: path.to_path_buf(), manifest: candidate });
            }
        }
        bail_fmt!("UNDETECTED: {} does not contain `{WORLD_MANIFEST_FILE}`", crate::paths::shown(path));
    }
    Err(DataError::io(
        path,
        std::io::Error::new(std::io::ErrorKind::NotFound, "world dataset path does not exist"),
    ))
}

/// Returns `true` if `path` looks like a world dataset (a `world.yaml`/`world.yml` file or a directory holding one).
pub fn is_world_dataset(path: &Path) -> bool {
    if path.is_file() {
        return path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("world.yaml") || n.eq_ignore_ascii_case("world.yml"));
    }
    path.is_dir() && (path.join(WORLD_MANIFEST_FILE).is_file() || path.join("world.yml").is_file())
}
