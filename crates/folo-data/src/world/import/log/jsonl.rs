//! JSONL / NDJSON action-log parsing and JSON step-object field helpers.

use super::{
    ActionLogMapping, LogRecord, ParsedLog, RawAction, parse_bool_json, parse_done_json, parse_f32_json,
    parse_f64_json, parse_raw_action_json,
};
use crate::error::{DataError, Result};
use crate::world::import::align::align_row_dim_names;
use crate::world::types::DoneFlag;
use serde_json::Value;
use std::path::Path;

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

pub(super) fn parse_jsonl_log(path: &Path, text: &str, mapping: &ActionLogMapping) -> Result<ParsedLog> {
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
