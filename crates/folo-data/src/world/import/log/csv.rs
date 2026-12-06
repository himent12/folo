//! CSV and TSV action-log parsing, header resolution, and RFC-4180 cell decoding.

use super::values::parse_bool_str;
use super::{ActionLogMapping, LogRecord, ParsedLog, RawAction, parse_done_str};
use crate::error::{DataError, Result};
use crate::world::import::align::compute_dim_permutation;
use crate::world::types::DoneFlag;
use std::path::Path;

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

pub(super) fn parse_csv_log(path: &Path, text: &str, mapping: &ActionLogMapping) -> Result<ParsedLog> {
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
