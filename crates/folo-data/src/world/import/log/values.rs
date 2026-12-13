//! Primitive cell and JSON value parsers shared across CSV, JSONL, and episode logs.

use super::RawAction;
use crate::world::types::DoneFlag;
use serde_json::Value;
use std::collections::BTreeMap;

/// Parses a `DoneFlag` from string tokens (`0/1/2`, booleans, or `"running"/"terminated"/"truncated"`).
pub(crate) fn parse_done_str(raw: &str) -> Option<DoneFlag> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "f" | "no" | "running" | "" => Some(DoneFlag::Running),
        "1" | "true" | "t" | "yes" | "terminated" | "done" => Some(DoneFlag::Terminated),
        "2" | "truncated" | "timeout" | "time_limit" => Some(DoneFlag::Truncated),
        _ => None,
    }
}

pub(super) fn parse_bool_str(raw: &str) -> Option<bool> {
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
                Err(format!("invalid done flag {i} (expected 0, 1, or 2)"))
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
    let v = parse_f64_json(val, field)? as f32;
    if !v.is_finite() { Err(format!("{field} must be finite, got {v}")) } else { Ok(v) }
}

pub(crate) fn parse_f64_json(val: &Value, field: &str) -> std::result::Result<f64, String> {
    let f = match val {
        Value::Number(n) => n.as_f64().ok_or_else(|| format!("{field} is not a finite number"))?,
        Value::String(s) => s.trim().parse::<f64>().map_err(|_| format!("invalid {field} {s:?}"))?,
        other => return Err(format!("expected number for {field}, got {other}")),
    };
    if !f.is_finite() { Err(format!("{field} must be finite, got {f}")) } else { Ok(f) }
}

pub(crate) fn parse_raw_action_json(
    val: &Value,
) -> std::result::Result<(RawAction, Option<Vec<String>>), String> {
    match val {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Ok((
                    RawAction::Int(
                        u32::try_from(u).map_err(|_| format!("discrete action {u} exceeds u32::MAX"))?,
                    ),
                    None,
                ))
            } else if let Some(f) = n.as_f64() {
                let v = f as f32;
                if !v.is_finite() {
                    Err(format!("non-finite action value {v}"))
                } else {
                    Ok((RawAction::Float(v), None))
                }
            } else {
                Err(format!("unsupported numeric action {n}"))
            }
        }
        Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                Err("empty action string".into())
            } else {
                Ok((RawAction::Name(t.to_string()), None))
            }
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err("continuous action array cannot be empty".into());
            }
            let out = arr
                .iter()
                .enumerate()
                .map(|(i, x)| parse_f32_json(x, &format!("action[{i}]")))
                .collect::<std::result::Result<_, _>>()?;
            Ok((RawAction::Vec(out), None))
        }
        Value::Object(map) => {
            if map.is_empty() {
                return Err("action object cannot be empty".into());
            }
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let names: Vec<String> = sorted.keys().map(|k| (*k).to_string()).collect();
            let vals = sorted
                .into_iter()
                .map(|(k, v)| parse_f32_json(v, k))
                .collect::<std::result::Result<_, _>>()?;
            Ok((RawAction::Vec(vals), Some(names)))
        }
        other => Err(format!("unsupported action JSON value {other}")),
    }
}
