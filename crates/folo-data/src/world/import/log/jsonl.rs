//! JSONL / NDJSON action-log parsing and JSON step-object field helpers.

use super::{
    ActionLogMapping, DEFAULT_ACTION_COLS, DEFAULT_DONE_COLS, DEFAULT_EP_COLS, DEFAULT_FRAME_COLS,
    DEFAULT_REWARD_COLS, DEFAULT_TS_COLS, LogRecord, ParsedLog, RawAction, lbl_err, parse_bool_json,
    parse_done_json, parse_f32_json, parse_f64_json, parse_raw_action_json,
};
use crate::error::{DataError, Result};
use crate::world::import::align::align_row_dim_names;
use crate::world::types::DoneFlag;
use serde_json::{Map, Value};
use std::path::Path;

pub(crate) fn find_key<'a>(
    obj: &'a Map<String, Value>,
    explicit: Option<&str>,
    defaults: &[&str],
) -> Option<(&'a str, &'a Value)> {
    if let Some(k) = explicit {
        return obj.get_key_value(k).map(|(key, val)| (key.as_str(), val));
    }
    defaults.iter().find_map(|&cand| obj.get_key_value(cand).map(|(k, v)| (k.as_str(), v)))
}

/// Accumulates parsed JSON step objects while tracking continuous dim names, rewards/dones presence,
/// and whether explicitly configured columns were seen.
pub(crate) struct JsonlStepAccum<'a> {
    mapping: &'a ActionLogMapping,
    parse_episode: bool,
    pub(crate) records: Vec<LogRecord>,
    pub(crate) dim_names: Option<Vec<String>>,
    pub(crate) has_rewards: bool,
    pub(crate) has_dones: bool,
    seen: [bool; 7],
}

impl<'a> JsonlStepAccum<'a> {
    pub(crate) fn new(mapping: &'a ActionLogMapping, parse_episode: bool, capacity: usize) -> Self {
        Self {
            mapping,
            parse_episode,
            records: Vec::with_capacity(capacity),
            dim_names: None,
            has_rewards: false,
            has_dones: false,
            seen: [false; 7],
        }
    }

    pub(crate) fn push_object(
        &mut self,
        obj: &Map<String, Value>,
    ) -> std::result::Result<&LogRecord, String> {
        let m = self.mapping;
        let (mut action, row_names) = if m.action_columns.len() > 1 {
            let mut vals = Vec::with_capacity(m.action_columns.len());
            for key in &m.action_columns {
                let cell = obj.get(key).ok_or_else(|| format!("missing action field {key:?}"))?;
                vals.push(parse_f32_json(cell, key)?);
            }
            (RawAction::Vec(vals), Some(m.action_columns.clone()))
        } else {
            let (key, cell) = find_key(
                obj,
                m.action_columns.first().map(String::as_str),
                DEFAULT_ACTION_COLS,
            )
            .ok_or_else(|| {
                if let Some(k) = m.action_columns.first() {
                    format!("missing action field {k:?}")
                } else {
                    "missing `action` field (configure ActionLogMapping::action_columns for custom keys)"
                        .into()
                }
            })?;
            let (act, inferred) = parse_raw_action_json(cell)?;
            let names =
                inferred.or_else(|| matches!(act, RawAction::Float(_)).then(|| vec![key.to_string()]));
            (act, names)
        };
        align_row_dim_names(&mut self.dim_names, &mut action, row_names)?;

        for (i, explicit) in [(1, &m.done_column), (2, &m.terminated_column), (3, &m.truncated_column)] {
            if explicit.as_deref().is_some_and(|k| obj.contains_key(k)) {
                self.seen[i] = true;
            }
        }

        let reward = match find_key(obj, m.reward_column.as_deref(), DEFAULT_REWARD_COLS) {
            Some((k, v)) => {
                self.seen[0] = true;
                if v.is_null() {
                    None
                } else {
                    self.has_rewards = true;
                    Some(parse_f32_json(v, k)?)
                }
            }
            None => None,
        };

        let done = parse_done_from_json_obj(obj, m)?;
        if done.is_some() {
            self.has_dones = true;
        }

        let timestamp_s = match find_key(obj, m.timestamp_column.as_deref(), DEFAULT_TS_COLS) {
            Some((k, v)) => {
                self.seen[4] = true;
                if v.is_null() {
                    None
                } else {
                    Some(parse_f64_json(v, k)? * m.timestamp_unit.scale_for(Some(k)))
                }
            }
            None => None,
        };

        let episode_id = if self.parse_episode {
            let ep_found = find_key(obj, m.episode_column.as_deref(), DEFAULT_EP_COLS);
            if ep_found.is_some() {
                self.seen[5] = true;
            }
            ep_found.and_then(|(_, v)| match v {
                Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
        } else {
            None
        };

        let frame_found = find_key(obj, m.frame_column.as_deref(), DEFAULT_FRAME_COLS);
        if frame_found.is_some() {
            self.seen[6] = true;
        }
        let frame_path = frame_found.and_then(|(_, v)| v.as_str().map(str::to_string));

        self.records.push(LogRecord { action, reward, done, timestamp_s, episode_id, frame_path });
        Ok(self.records.last().expect("just pushed"))
    }

    pub(crate) fn check_explicit_seen(&self, path: &Path) -> Result<()> {
        let m = self.mapping;
        let cols = [
            ("reward", m.reward_column.as_deref(), self.seen[0]),
            ("done", m.done_column.as_deref(), self.seen[1]),
            ("terminated", m.terminated_column.as_deref(), self.seen[2]),
            ("truncated", m.truncated_column.as_deref(), self.seen[3]),
            ("timestamp", m.timestamp_column.as_deref(), self.seen[4]),
            ("episode", self.parse_episode.then_some(m.episode_column.as_deref()).flatten(), self.seen[5]),
            ("frame", m.frame_column.as_deref(), self.seen[6]),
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

    pub(crate) fn into_parsed(self) -> ParsedLog {
        ParsedLog {
            records: self.records,
            dim_names: self.dim_names,
            has_rewards: self.has_rewards,
            has_dones: self.has_dones,
        }
    }
}

pub(super) fn parse_jsonl_log(path: &Path, text: &str, mapping: &ActionLogMapping) -> Result<ParsedLog> {
    let mut acc = JsonlStepAccum::new(mapping, true, 0);
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let val: Value = serde_json::from_str(line)
            .map_err(|e| lbl_err(path, line_no, format!("invalid JSONL step: {e}")))?;
        let obj = val.as_object().ok_or_else(|| lbl_err(path, line_no, "expected a JSON object per line"))?;
        acc.push_object(obj).map_err(|m| lbl_err(path, line_no, m))?;
    }
    if acc.records.is_empty() {
        return Err(DataError::Format(format!(
            "action log {} contains no records",
            crate::paths::shown(path)
        )));
    }
    acc.check_explicit_seen(path)?;
    Ok(acc.into_parsed())
}

pub(crate) fn parse_done_from_json_obj(
    obj: &Map<String, Value>,
    mapping: &ActionLogMapping,
) -> std::result::Result<Option<DoneFlag>, String> {
    let direct = find_key(obj, mapping.done_column.as_deref(), DEFAULT_DONE_COLS);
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
