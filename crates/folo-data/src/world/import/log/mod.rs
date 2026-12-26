//! CSV and JSONL action-log parsing.

mod csv;
mod jsonl;
mod values;

use crate::error::{DataError, Result};
use crate::world::types::DoneFlag;
use crate::world::{guard_io, strip_bom};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub(crate) use jsonl::JsonlStepAccum;
pub(crate) use values::{
    parse_bool_json, parse_done_json, parse_done_str, parse_f32_json, parse_f64_json, parse_raw_action_json,
};

pub(crate) const DEFAULT_ACTION_COLS: &[&str] = &["action", "act", "actions", "cmd", "command", "label"];
pub(crate) const DEFAULT_REWARD_COLS: &[&str] = &["reward", "rew", "r"];
pub(crate) const DEFAULT_DONE_COLS: &[&str] = &["done", "is_done", "terminal"];
pub(crate) const DEFAULT_TS_COLS: &[&str] =
    &["timestamp", "time", "ts", "t", "timestamp_s", "time_s", "timestamp_ms", "time_ms", "timestamp_us"];
pub(crate) const DEFAULT_EP_COLS: &[&str] = &["episode_id", "episode", "episode_index", "ep_id", "ep"];
pub(crate) const DEFAULT_FRAME_COLS: &[&str] = &["frame", "frame_path", "image", "image_path", "frame_file"];

#[inline]
pub(crate) fn lbl_err(path: &Path, line: usize, message: impl Into<String>) -> DataError {
    DataError::Label { path: path.to_path_buf(), line, message: message.into() }
}

fn default_true() -> bool {
    true
}

/// Unit of numeric timestamps in an action log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimestampUnit {
    /// Infer from column/field name (`*_ms` -> milliseconds, `*_us` -> microseconds, otherwise seconds).
    #[default]
    Auto,
    /// Timestamps are in seconds.
    Seconds,
    /// Timestamps are in milliseconds (`1e-3` s).
    Milliseconds,
    /// Timestamps are in microseconds (`1e-6` s).
    Microseconds,
}

impl TimestampUnit {
    pub(crate) fn scale_for(self, col_name: Option<&str>) -> f64 {
        match self {
            TimestampUnit::Seconds => 1.0,
            TimestampUnit::Milliseconds => 1e-3,
            TimestampUnit::Microseconds => 1e-6,
            TimestampUnit::Auto => {
                let lower = col_name.map(|s| s.to_ascii_lowercase()).unwrap_or_default();
                if lower == "ms" || lower.ends_with("_ms") || lower.ends_with("-ms") {
                    1e-3
                } else if lower == "us" || lower.ends_with("_us") || lower.ends_with("-us") {
                    1e-6
                } else {
                    1.0
                }
            }
        }
    }
}

/// Strategy for aligning timestamped log records to frame timestamps `t0 + k / fps`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimestampAlignMode {
    /// Nearest log record in time (ties broken toward the earlier record).
    #[default]
    Nearest,
    /// Causal zero-order hold: latest record at or before the frame timestamp (clamped to first record).
    Previous,
}

/// Configurable column / JSON key mapping for CSV and JSONL action logs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionLogMapping {
    /// Action column name(s) or JSON key(s). Empty means auto-detect (`action`/`act` or remaining columns).
    pub action_columns: Vec<String>,
    /// Optional reward column name / JSON key (auto-detects `reward`/`rew`/`r` when `None`).
    pub reward_column: Option<String>,
    /// Optional done column name / JSON key (auto-detects `done`/`is_done`/`terminal` when `None`).
    pub done_column: Option<String>,
    /// Optional separate `terminated` column / JSON key.
    pub terminated_column: Option<String>,
    /// Optional separate `truncated` column / JSON key.
    pub truncated_column: Option<String>,
    /// Optional timestamp column name / JSON key (auto-detects `timestamp`/`time`/`ts`/`t` when `None`).
    pub timestamp_column: Option<String>,
    /// Optional episode ID column name / JSON key (auto-detects `episode_id`/`episode`/`episode_index` when `None`).
    pub episode_column: Option<String>,
    /// Optional frame file path column name / JSON key (auto-detects `frame`/`frame_path`/`image`/`image_path` when `None`).
    pub frame_column: Option<String>,
    /// Unit for numeric timestamps.
    pub timestamp_unit: TimestampUnit,
    /// Alignment strategy when timestamps are present.
    pub timestamp_align: TimestampAlignMode,
    /// Whether to align by timestamp when timestamps are present (`true` by default; `false` forces 1:1 index alignment).
    #[serde(default = "default_true")]
    pub align_timestamps: bool,
}

impl Default for ActionLogMapping {
    fn default() -> Self {
        ActionLogMapping {
            action_columns: Vec::new(),
            reward_column: None,
            done_column: None,
            terminated_column: None,
            truncated_column: None,
            timestamp_column: None,
            episode_column: None,
            frame_column: None,
            timestamp_unit: TimestampUnit::Auto,
            timestamp_align: TimestampAlignMode::Nearest,
            align_timestamps: true,
        }
    }
}

/// Untyped action parsed from a single CSV row or JSONL object before dataset-wide space resolution.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RawAction {
    /// Non-negative integer (discrete action index, or promotable to 1D continuous).
    Int(u32),
    /// String label (discrete action name).
    Name(String),
    /// Single scalar float (1D continuous action).
    Float(f32),
    /// Multi-dimensional continuous vector.
    Vec(Vec<f32>),
}

/// One parsed transition/step record from a CSV or JSONL action log.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LogRecord {
    pub(crate) action: RawAction,
    pub(crate) reward: Option<f32>,
    pub(crate) done: Option<DoneFlag>,
    pub(crate) timestamp_s: Option<f64>,
    pub(crate) episode_id: Option<String>,
    pub(crate) frame_path: Option<String>,
}

/// Complete parsed action log for one file.
#[derive(Clone, Debug)]
pub(crate) struct ParsedLog {
    pub(crate) records: Vec<LogRecord>,
    pub(crate) dim_names: Option<Vec<String>>,
    pub(crate) has_rewards: bool,
    pub(crate) has_dones: bool,
}

impl ParsedLog {
    pub(crate) fn with_records(&self, records: Vec<LogRecord>) -> Self {
        Self { records, dim_names: self.dim_names.clone(), ..*self }
    }
}

#[inline]
pub(crate) fn combine_done_flags(base: DoneFlag, terminated: bool, truncated: bool) -> DoneFlag {
    if terminated {
        DoneFlag::Terminated
    } else if truncated && base == DoneFlag::Running {
        DoneFlag::Truncated
    } else {
        base
    }
}

/// Parses an action log file (CSV or JSONL), honouring [`crate::guard::check`].
pub(crate) fn parse_action_log(path: &Path, mapping: &ActionLogMapping) -> Result<ParsedLog> {
    guard_io(path)?;
    let text = std::fs::read_to_string(path).map_err(|e| DataError::io(path, e))?;
    let text = strip_bom(&text);
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let first_non_ws = text.chars().find(|c| !c.is_whitespace());
    if ext == "jsonl" || ext == "ndjson" || first_non_ws == Some('{') {
        jsonl::parse_jsonl_log(path, text, mapping)
    } else {
        csv::parse_csv_log(path, text, mapping)
    }
}
