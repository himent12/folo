//! CSV and JSONL action-log parsing.

use crate::error::{DataError, Result};
use crate::world::import::align::{align_row_dim_names, compute_dim_permutation};
use crate::world::types::DoneFlag;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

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

/// Parses a `DoneFlag` from string tokens (`0/1/2`, booleans, or `"running"/"terminated"/"truncated"`).
pub(crate) fn parse_done_str(raw: &str) -> Option<DoneFlag> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "f" | "no" | "running" | "" => Some(DoneFlag::Running),
        "1" | "true" | "t" | "yes" | "terminated" | "done" => Some(DoneFlag::Terminated),
        "2" | "truncated" | "timeout" | "time_limit" => Some(DoneFlag::Truncated),
        _ => None,
    }
}

fn parse_bool_str(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "f" | "no" | "" => Some(false),
        "1" | "true" | "t" | "yes" => Some(true),
        _ => None,
    }
}

/// Parses a `DoneFlag` from a JSON value (`0/1/2`, boolean, or `"running"/"terminated"/"truncated"`).
pub(crate) fn parse_done_json(val: &Value) -> std::result::Result<DoneFlag, String> {
    match val {
        Value::Bool(b) => Ok(if *b { DoneFlag::Terminated } else { DoneFlag::Running }),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                u8::try_from(u)
                    .ok()
                    .and_then(DoneFlag::from_u8)
                    .ok_or_else(|| format!("invalid done flag {u} (expected 0, 1, or 2)"))
            } else if let Some(i) = n.as_i64() {
                u8::try_from(i)
                    .ok()
                    .and_then(DoneFlag::from_u8)
                    .ok_or_else(|| format!("invalid done flag {i} (expected 0, 1, or 2)"))
            } else {
                Err(format!("invalid numeric done flag {n}"))
            }
        }
        Value::String(s) => parse_done_str(s).ok_or_else(|| format!("unknown done flag {s:?}")),
        Value::Null => Ok(DoneFlag::Running),
        other => Err(format!("invalid done value {other}")),
    }
}

pub(crate) fn parse_bool_json(val: &Value) -> std::result::Result<bool, String> {
    match val {
        Value::Bool(b) => Ok(*b),
        Value::Number(n) => match n.as_i64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(format!("expected boolean or 0/1, got {n}")),
        },
        Value::String(s) => parse_bool_str(s).ok_or_else(|| format!("expected boolean string, got {s:?}")),
        Value::Null => Ok(false),
        other => Err(format!("expected boolean, got {other}")),
    }
}

pub(crate) fn parse_f32_json(val: &Value, field: &str) -> std::result::Result<f32, String> {
    let f = match val {
        Value::Number(n) => n.as_f64().ok_or_else(|| format!("{field} is not a finite number"))?,
        Value::String(s) => s.trim().parse::<f64>().map_err(|_| format!("invalid {field} {s:?}"))?,
        other => return Err(format!("expected number for {field}, got {other}")),
    };
    let v = f as f32;
    if !v.is_finite() {
        return Err(format!("{field} must be finite, got {v}"));
    }
    Ok(v)
}

pub(crate) fn parse_f64_json(val: &Value, field: &str) -> std::result::Result<f64, String> {
    let f = match val {
        Value::Number(n) => n.as_f64().ok_or_else(|| format!("{field} is not a finite number"))?,
        Value::String(s) => s.trim().parse::<f64>().map_err(|_| format!("invalid {field} {s:?}"))?,
        other => return Err(format!("expected number for {field}, got {other}")),
    };
    if !f.is_finite() {
        return Err(format!("{field} must be finite, got {f}"));
    }
    Ok(f)
}

pub(crate) fn parse_raw_action_json(
    val: &Value,
) -> std::result::Result<(RawAction, Option<Vec<String>>), String> {
    match val {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                let id = u32::try_from(u).map_err(|_| format!("discrete action {u} exceeds u32::MAX"))?;
                Ok((RawAction::Int(id), None))
            } else if let Some(f) = n.as_f64() {
                let v = f as f32;
                if !v.is_finite() {
                    return Err(format!("non-finite action value {v}"));
                }
                Ok((RawAction::Float(v), None))
            } else {
                Err(format!("unsupported numeric action {n}"))
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err("empty action string".into());
            }
            Ok((RawAction::Name(trimmed.to_string()), None))
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err("continuous action array cannot be empty".into());
            }
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                out.push(parse_f32_json(item, &format!("action[{i}]"))?);
            }
            Ok((RawAction::Vec(out), None))
        }
        Value::Object(map) => {
            if map.is_empty() {
                return Err("action object cannot be empty".into());
            }
            let mut sorted: BTreeMap<&str, &Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), v);
            }
            let mut names = Vec::with_capacity(sorted.len());
            let mut vals = Vec::with_capacity(sorted.len());
            for (k, v) in sorted {
                names.push(k.to_string());
                vals.push(parse_f32_json(v, k)?);
            }
            Ok((RawAction::Vec(vals), Some(names)))
        }
        other => Err(format!("unsupported action JSON value {other}")),
    }
}

/// Parses an action log file (CSV or JSONL), honouring [`crate::guard::check`].
pub(crate) fn parse_action_log(path: &Path, mapping: &ActionLogMapping) -> Result<ParsedLog> {
    crate::guard::check(path).map_err(|e| DataError::io(path, e))?;
    let text = std::fs::read_to_string(path).map_err(|e| DataError::io(path, e))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let first_non_ws = text.chars().find(|c| !c.is_whitespace());
    if ext == "jsonl" || ext == "ndjson" || first_non_ws == Some('{') {
        parse_jsonl_log(path, text, mapping)
    } else {
        parse_csv_log(path, text, mapping)
    }
}

pub(crate) fn find_key<'a>(
    obj: &'a serde_json::Map<String, Value>,
    explicit: Option<&str>,
    defaults: &[&str],
) -> Option<(&'a str, &'a Value)> {
    if let Some(k) = explicit {
        return obj.get_key_value(k).map(|(key, val)| (key.as_str(), val));
    }
    for &cand in defaults {
        if let Some((key, val)) = obj.get_key_value(cand) {
            return Some((key.as_str(), val));
        }
    }
    None
}

fn check_explicit_json_cols_seen(
    path: &Path,
    mapping: &ActionLogMapping,
    seen: [bool; 7],
    check_episode: bool,
) -> Result<()> {
    let cols = [
        ("reward", mapping.reward_column.as_deref(), seen[0]),
        ("done", mapping.done_column.as_deref(), seen[1]),
        ("terminated", mapping.terminated_column.as_deref(), seen[2]),
        ("truncated", mapping.truncated_column.as_deref(), seen[3]),
        ("timestamp", mapping.timestamp_column.as_deref(), seen[4]),
        ("episode", check_episode.then_some(mapping.episode_column.as_deref()).flatten(), seen[5]),
        ("frame", mapping.frame_column.as_deref(), seen[6]),
    ];
    for (kind, explicit, was_seen) in cols {
        if let Some(col) = explicit
            && !was_seen
        {
            return Err(DataError::Format(format!(
                "{}: configured {kind} field {col:?} was not found in any record",
                crate::paths::shown(path)
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_explicit_step_cols_seen(
    path: &Path,
    mapping: &ActionLogMapping,
    seen: [bool; 7],
) -> Result<()> {
    check_explicit_json_cols_seen(path, mapping, seen, false)
}

fn parse_jsonl_log(path: &Path, text: &str, mapping: &ActionLogMapping) -> Result<ParsedLog> {
    let mut records = Vec::new();
    let mut dim_names: Option<Vec<String>> = None;
    let mut has_rewards = false;
    let mut has_dones = false;
    let mut seen_explicit = [false; 7];

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let line_no = line_idx + 1;
        let val: Value = serde_json::from_str(line).map_err(|e| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: format!("invalid JSONL step: {e}"),
        })?;
        let obj = val.as_object().ok_or_else(|| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: "expected a JSON object per line".into(),
        })?;

        let (mut action, row_dim_names) = if mapping.action_columns.len() > 1 {
            let mut vals = Vec::with_capacity(mapping.action_columns.len());
            for key in &mapping.action_columns {
                let cell = obj.get(key).ok_or_else(|| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("missing action field {key:?}"),
                })?;
                let v = parse_f32_json(cell, key).map_err(|m| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: m,
                })?;
                vals.push(v);
            }
            (RawAction::Vec(vals), Some(mapping.action_columns.clone()))
        } else if mapping.action_columns.len() == 1 {
            let key = &mapping.action_columns[0];
            let cell = obj.get(key).ok_or_else(|| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: format!("missing action field {key:?}"),
            })?;
            let (act, inferred_names) = parse_raw_action_json(cell).map_err(|m| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: m,
            })?;
            let names =
                inferred_names.or_else(|| matches!(act, RawAction::Float(_)).then(|| vec![key.clone()]));
            (act, names)
        } else {
            let (key, cell) = find_key(obj, None, &["action", "act", "actions", "cmd", "command", "label"])
                .ok_or_else(|| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message:
                    "missing `action` field (configure ActionLogMapping::action_columns for custom keys)"
                        .into(),
            })?;
            let (act, inferred_names) = parse_raw_action_json(cell).map_err(|m| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: m,
            })?;
            let names =
                inferred_names.or_else(|| matches!(act, RawAction::Float(_)).then(|| vec![key.to_string()]));
            (act, names)
        };

        align_row_dim_names(&mut dim_names, &mut action, row_dim_names).map_err(|m| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: m,
        })?;

        if mapping.done_column.as_deref().is_some_and(|k| obj.contains_key(k)) {
            seen_explicit[1] = true;
        }
        if mapping.terminated_column.as_deref().is_some_and(|k| obj.contains_key(k)) {
            seen_explicit[2] = true;
        }
        if mapping.truncated_column.as_deref().is_some_and(|k| obj.contains_key(k)) {
            seen_explicit[3] = true;
        }

        let reward = if let Some((key, rval)) =
            find_key(obj, mapping.reward_column.as_deref(), &["reward", "rew", "r"])
        {
            seen_explicit[0] = true;
            if rval.is_null() {
                None
            } else {
                has_rewards = true;
                Some(parse_f32_json(rval, key).map_err(|m| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: m,
                })?)
            }
        } else {
            None
        };

        let done = parse_done_from_json_obj(obj, mapping).map_err(|m| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: m,
        })?;
        if done.is_some() {
            has_dones = true;
        }

        let timestamp_s = if let Some((key, tval)) = find_key(
            obj,
            mapping.timestamp_column.as_deref(),
            &[
                "timestamp",
                "time",
                "ts",
                "t",
                "timestamp_s",
                "time_s",
                "timestamp_ms",
                "time_ms",
                "timestamp_us",
            ],
        ) {
            seen_explicit[4] = true;
            if tval.is_null() {
                None
            } else {
                let raw_t = parse_f64_json(tval, key).map_err(|m| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: m,
                })?;
                Some(raw_t * mapping.timestamp_unit.scale_for(Some(key)))
            }
        } else {
            None
        };

        let ep_found = find_key(
            obj,
            mapping.episode_column.as_deref(),
            &["episode_id", "episode", "episode_index", "ep_id", "ep"],
        );
        if ep_found.is_some() {
            seen_explicit[5] = true;
        }
        let episode_id = ep_found.and_then(|(_, v)| json_id_to_string(v));

        let frame_found = find_key(
            obj,
            mapping.frame_column.as_deref(),
            &["frame", "frame_path", "image", "image_path", "frame_file"],
        );
        if frame_found.is_some() {
            seen_explicit[6] = true;
        }
        let frame_path = frame_found.and_then(|(_, v)| v.as_str().map(|s| s.to_string()));

        records.push(LogRecord { action, reward, done, timestamp_s, episode_id, frame_path });
    }

    if records.is_empty() {
        return Err(DataError::Format(format!(
            "action log {} contains no records",
            crate::paths::shown(path)
        )));
    }
    check_explicit_json_cols_seen(path, mapping, seen_explicit, true)?;
    Ok(ParsedLog { records, dim_names, has_rewards, has_dones })
}

pub(crate) fn parse_done_from_json_obj(
    obj: &serde_json::Map<String, Value>,
    mapping: &ActionLogMapping,
) -> std::result::Result<Option<DoneFlag>, String> {
    let direct = find_key(obj, mapping.done_column.as_deref(), &["done", "is_done", "terminal"]);
    let term = find_key(obj, mapping.terminated_column.as_deref(), &["terminated"]);
    let trunc = find_key(obj, mapping.truncated_column.as_deref(), &["truncated"]);
    if direct.is_none() && term.is_none() && trunc.is_none() {
        return Ok(None);
    }
    let mut flag = match direct {
        Some((_, v)) if !v.is_null() => parse_done_json(v)?,
        _ => DoneFlag::Running,
    };
    if let Some((_, v)) = term
        && parse_bool_json(v)?
    {
        flag = DoneFlag::Terminated;
    }
    if flag == DoneFlag::Running
        && let Some((_, v)) = trunc
        && parse_bool_json(v)?
    {
        flag = DoneFlag::Truncated;
    }
    Ok(Some(flag))
}

fn json_id_to_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Parses one RFC-4180 CSV/TSV line into unescaped cells.
fn parse_csv_line(line: &str, delim: char) -> std::result::Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    let mut field_start = true;
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if field_start && c == '"' {
            in_quotes = true;
            field_start = false;
        } else if c == delim {
            fields.push(std::mem::take(&mut cur));
            field_start = true;
        } else {
            cur.push(c);
            field_start = false;
        }
    }
    if in_quotes {
        return Err("unterminated quoted CSV field".into());
    }
    fields.push(cur);
    Ok(fields)
}

fn find_csv_col(headers: &[String], explicit: Option<&str>, defaults: &[&str]) -> Option<usize> {
    if let Some(target) = explicit {
        return headers
            .iter()
            .position(|h| h == target)
            .or_else(|| headers.iter().position(|h| h.eq_ignore_ascii_case(target)));
    }
    for &cand in defaults {
        if let Some(idx) = headers.iter().position(|h| h.eq_ignore_ascii_case(cand)) {
            return Some(idx);
        }
    }
    None
}

fn is_known_meta_column(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "step"
            | "step_idx"
            | "frame"
            | "frame_idx"
            | "frame_index"
            | "frame_path"
            | "frame_file"
            | "image"
            | "image_path"
            | "index"
            | "idx"
            | "t"
            | "time"
            | "time_s"
            | "time_ms"
            | "timestamp"
            | "timestamp_s"
            | "timestamp_ms"
            | "timestamp_us"
            | "ts"
            | "episode"
            | "episode_id"
            | "episode_index"
            | "ep"
            | "ep_id"
            | "reward"
            | "rew"
            | "r"
            | "done"
            | "is_done"
            | "terminal"
            | "terminated"
            | "truncated"
            | "meta"
            | "info"
            | "split"
    )
}

fn resolve_csv_col(
    path: &Path,
    headers: &[String],
    kind: &str,
    explicit: Option<&str>,
    defaults: &[&str],
) -> Result<Option<usize>> {
    if let Some(target) = explicit {
        return find_csv_col(headers, Some(target), &[]).map(Some).ok_or_else(|| {
            DataError::Format(format!(
                "{}: configured {kind} column {target:?} not found in CSV header {headers:?}",
                crate::paths::shown(path)
            ))
        });
    }
    Ok(find_csv_col(headers, None, defaults))
}

fn parse_single_csv_action(raw: &str) -> std::result::Result<RawAction, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty action cell".into());
    }
    if s.starts_with('[') && s.ends_with(']') {
        let vals: Vec<f32> =
            serde_json::from_str(s).map_err(|e| format!("invalid action array {s:?}: {e}"))?;
        if vals.is_empty() {
            return Err("continuous action array cannot be empty".into());
        }
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(format!("non-finite value in action array {s:?}"));
        }
        return Ok(RawAction::Vec(vals));
    }
    if s.chars().all(|c| c.is_ascii_digit())
        && let Ok(u) = s.parse::<u32>()
    {
        return Ok(RawAction::Int(u));
    }
    if let Ok(f) = s.parse::<f32>() {
        if !f.is_finite() {
            return Err(format!("non-finite action value {s:?}"));
        }
        if s.contains('.') || s.contains('e') || s.contains('E') || s.starts_with('-') || s.starts_with('+') {
            return Ok(RawAction::Float(f));
        }
    }
    Ok(RawAction::Name(s.to_string()))
}

fn parse_csv_log(path: &Path, text: &str, mapping: &ActionLogMapping) -> Result<ParsedLog> {
    let mut lines = text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty());
    let Some((hdr_idx, hdr_line)) = lines.next() else {
        return Err(DataError::Format(format!("CSV action log {} is empty", crate::paths::shown(path))));
    };
    let delim = if path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("tsv"))
        || (!hdr_line.contains(',') && hdr_line.contains('\t'))
    {
        '\t'
    } else {
        ','
    };
    let headers: Vec<String> = parse_csv_line(hdr_line, delim)
        .map_err(|m| DataError::Label { path: path.to_path_buf(), line: hdr_idx + 1, message: m })?
        .into_iter()
        .map(|h| h.trim().to_string())
        .collect();

    let reward_col =
        resolve_csv_col(path, &headers, "reward", mapping.reward_column.as_deref(), &["reward", "rew", "r"])?;
    let done_col = resolve_csv_col(
        path,
        &headers,
        "done",
        mapping.done_column.as_deref(),
        &["done", "is_done", "terminal"],
    )?;
    let term_col =
        resolve_csv_col(path, &headers, "terminated", mapping.terminated_column.as_deref(), &["terminated"])?;
    let trunc_col =
        resolve_csv_col(path, &headers, "truncated", mapping.truncated_column.as_deref(), &["truncated"])?;
    let ts_col = resolve_csv_col(
        path,
        &headers,
        "timestamp",
        mapping.timestamp_column.as_deref(),
        &["timestamp", "time", "ts", "t", "timestamp_s", "time_s", "timestamp_ms", "time_ms", "timestamp_us"],
    )?;
    let ep_col = resolve_csv_col(
        path,
        &headers,
        "episode",
        mapping.episode_column.as_deref(),
        &["episode_id", "episode", "episode_index", "ep_id", "ep"],
    )?;
    let frame_col = resolve_csv_col(
        path,
        &headers,
        "frame",
        mapping.frame_column.as_deref(),
        &["frame", "frame_path", "image", "image_path", "frame_file"],
    )?;

    let action_cols: Vec<usize> = if !mapping.action_columns.is_empty() {
        let mut idxs = Vec::with_capacity(mapping.action_columns.len());
        for col_name in &mapping.action_columns {
            let idx = find_csv_col(&headers, Some(col_name), &[]).ok_or_else(|| {
                DataError::Format(format!(
                    "{}: configured action column {col_name:?} not found in CSV header {headers:?}",
                    crate::paths::shown(path)
                ))
            })?;
            idxs.push(idx);
        }
        idxs
    } else if let Some(single) =
        find_csv_col(&headers, None, &["action", "act", "actions", "cmd", "command", "label"])
    {
        vec![single]
    } else {
        let prefixed: Vec<usize> = headers
            .iter()
            .enumerate()
            .filter(|(i, h)| {
                let lower = h.to_ascii_lowercase();
                (lower.starts_with("action_")
                    || lower.starts_with("action.")
                    || lower.starts_with("act_")
                    || lower.starts_with("a_"))
                    && Some(*i) != reward_col
                    && Some(*i) != done_col
                    && Some(*i) != ts_col
            })
            .map(|(i, _)| i)
            .collect();
        if !prefixed.is_empty() {
            prefixed
        } else {
            headers
                .iter()
                .enumerate()
                .filter(|(i, h)| {
                    Some(*i) != reward_col
                        && Some(*i) != done_col
                        && Some(*i) != term_col
                        && Some(*i) != trunc_col
                        && Some(*i) != ts_col
                        && Some(*i) != ep_col
                        && Some(*i) != frame_col
                        && !is_known_meta_column(h)
                })
                .map(|(i, _)| i)
                .collect()
        }
    };

    if action_cols.is_empty() {
        return Err(DataError::Format(format!(
            "{}: could not detect any action column in CSV header {headers:?}",
            crate::paths::shown(path)
        )));
    }

    let ts_scale = ts_col.map(|i| mapping.timestamp_unit.scale_for(Some(&headers[i]))).unwrap_or(1.0);
    let has_rewards = reward_col.is_some();
    let has_dones = done_col.is_some() || term_col.is_some() || trunc_col.is_some();

    let mut records = Vec::new();
    for (line_idx, raw_line) in lines {
        let line_no = line_idx + 1;
        let cells = parse_csv_line(raw_line, delim).map_err(|m| DataError::Label {
            path: path.to_path_buf(),
            line: line_no,
            message: m,
        })?;
        if cells.len() != headers.len() {
            return Err(DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: format!("expected {} CSV columns, got {}", headers.len(), cells.len()),
            });
        }

        let action = if action_cols.len() == 1 {
            parse_single_csv_action(&cells[action_cols[0]]).map_err(|m| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: m,
            })?
        } else {
            let mut vals = Vec::with_capacity(action_cols.len());
            for &ci in &action_cols {
                let s = cells[ci].trim();
                let v: f32 = s.parse().map_err(|_| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("invalid float {s:?} in action column {:?}", headers[ci]),
                })?;
                if !v.is_finite() {
                    return Err(DataError::Label {
                        path: path.to_path_buf(),
                        line: line_no,
                        message: format!("non-finite float {v} in action column {:?}", headers[ci]),
                    });
                }
                vals.push(v);
            }
            RawAction::Vec(vals)
        };

        let reward = if let Some(ri) = reward_col {
            let s = cells[ri].trim();
            if s.is_empty() {
                Some(0.0)
            } else {
                let v: f32 = s.parse().map_err(|_| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("invalid reward {s:?}"),
                })?;
                if !v.is_finite() {
                    return Err(DataError::Label {
                        path: path.to_path_buf(),
                        line: line_no,
                        message: format!("non-finite reward {v}"),
                    });
                }
                Some(v)
            }
        } else {
            None
        };

        let done = if has_dones {
            let mut flag = if let Some(di) = done_col {
                parse_done_str(&cells[di]).ok_or_else(|| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("invalid done value {:?}", cells[di].trim()),
                })?
            } else {
                DoneFlag::Running
            };
            if let Some(ti) = term_col {
                let b = parse_bool_str(&cells[ti]).ok_or_else(|| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("invalid terminated value {:?}", cells[ti].trim()),
                })?;
                if b {
                    flag = DoneFlag::Terminated;
                }
            }
            if flag == DoneFlag::Running
                && let Some(ti) = trunc_col
            {
                let b = parse_bool_str(&cells[ti]).ok_or_else(|| DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("invalid truncated value {:?}", cells[ti].trim()),
                })?;
                if b {
                    flag = DoneFlag::Truncated;
                }
            }
            Some(flag)
        } else {
            None
        };

        let timestamp_s = if let Some(ti) = ts_col {
            let s = cells[ti].trim();
            let raw_t: f64 = s.parse().map_err(|_| DataError::Label {
                path: path.to_path_buf(),
                line: line_no,
                message: format!("invalid timestamp {s:?}"),
            })?;
            if !raw_t.is_finite() {
                return Err(DataError::Label {
                    path: path.to_path_buf(),
                    line: line_no,
                    message: format!("non-finite timestamp {raw_t}"),
                });
            }
            Some(raw_t * ts_scale)
        } else {
            None
        };

        let episode_id = ep_col.and_then(|ei| {
            let s = cells[ei].trim();
            (!s.is_empty()).then(|| s.to_string())
        });
        let frame_path = frame_col.and_then(|fi| {
            let s = cells[fi].trim();
            (!s.is_empty()).then(|| s.to_string())
        });

        records.push(LogRecord { action, reward, done, timestamp_s, episode_id, frame_path });
    }

    if records.is_empty() {
        return Err(DataError::Format(format!(
            "CSV action log {} contains no data rows",
            crate::paths::shown(path)
        )));
    }
    let dim_names = if action_cols.len() > 1 {
        let names: Vec<String> = action_cols.iter().map(|&i| headers[i].clone()).collect();
        compute_dim_permutation(&names, &names)
            .map_err(|m| DataError::Format(format!("{}: {m}", crate::paths::shown(path))))?;
        Some(names)
    } else if records.iter().any(|r| matches!(r.action, RawAction::Vec(_))) {
        None
    } else {
        Some(vec![headers[action_cols[0]].clone()])
    };
    Ok(ParsedLog { records, dim_names, has_rewards, has_dones })
}
