//! Checking a tool call's arguments: unknown names (with a suggestion), parsing, names and range checks.

use std::collections::HashMap;

use rmcp::model::JsonObject;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::results::{MAX_NAME_CHARS, short};
use crate::errors::{Error, invalid_arguments};

fn resolve_ref<'a>(s: &'a JsonObject, root: &'a JsonObject) -> Option<&'a JsonObject> {
    let name = s.get("$ref")?.as_str()?.rsplit('/').next()?;
    root.get("$defs").or_else(|| root.get("definitions"))?.as_object()?.get(name)?.as_object()
}

/// Resolves `s` to the object schema matching `v` (handling `$ref`, nullable `anyOf`, and tagged `oneOf` unions).
fn object_schema_for<'a>(s: &'a JsonObject, root: &'a JsonObject, v: &JsonObject) -> Option<&'a JsonObject> {
    if s.contains_key("properties") {
        return Some(s);
    }
    if let Some(target) = resolve_ref(s, root) {
        return object_schema_for(target, root, v);
    }
    for k in ["anyOf", "oneOf", "allOf"] {
        let Some(branches) = s.get(k).and_then(Value::as_array) else { continue };
        let objs: Vec<_> =
            branches.iter().filter_map(|b| object_schema_for(b.as_object()?, root, v)).collect();
        if objs.len() == 1 {
            return Some(objs[0]);
        }
        if objs.len() > 1 {
            return objs.into_iter().find(|o| {
                o.get("properties").and_then(Value::as_object).is_some_and(|props| {
                    props.iter().any(|(pk, pv)| pv.get("const").is_some_and(|c| v.get(pk) == Some(c)))
                })
            });
        }
    }
    None
}

/// The object schema for items of an array schema `s` matching `v`.
fn array_item_schema_for<'a>(
    s: &'a JsonObject,
    root: &'a JsonObject,
    v: &JsonObject,
) -> Option<&'a JsonObject> {
    if let Some(items) = s.get("items").and_then(Value::as_object) {
        return object_schema_for(items, root, v);
    }
    if let Some(target) = resolve_ref(s, root) {
        return array_item_schema_for(target, root, v);
    }
    ["anyOf", "oneOf", "allOf"]
        .iter()
        .filter_map(|k| s.get(*k)?.as_array())
        .flatten()
        .find_map(|b| array_item_schema_for(b.as_object()?, root, v))
}

/// Common wrong names for tool arguments, and what they are called here.
const ALIASES: &[(&str, &str)] = &[
    ("lr", "lr0"),
    ("learning_rate", "lr0"),
    ("model", "arch"),
    ("model_name", "arch"),
    ("dataset", "dataset_id"),
    ("data", "dataset_id"),
    ("batch_size", "batch"),
    ("img_size", "imgsz"),
    ("image_size", "imgsz"),
    ("imgsize", "imgsz"),
    ("run", "run_id"),
    ("resume", "resume_run_id"),
    ("model_path", "model_id"),
    ("path", "image_path"),
    ("image", "image_path"),
    ("max_detections", "max_det"),
    ("confidence", "conf"),
    ("page_size", "limit"),
];

/// Maximum input length for fuzzy suggestion matching so oversized inputs fail in O(1).
pub(crate) const MAX_SUGGEST_CHARS: usize = 128;

/// Returns `true` iff `s` is non-empty and has at most [`MAX_SUGGEST_CHARS`] Unicode scalars,
/// inspecting at most `MAX_SUGGEST_CHARS + 1` scalars with zero allocation.
pub(crate) fn within_suggest_limit(s: &str) -> bool {
    !s.is_empty() && s.chars().nth(MAX_SUGGEST_CHARS).is_none()
}

/// Optimal string alignment (Damerau-Levenshtein) distance: insertion, deletion, substitution, or
/// adjacent transposition each count as 1 edit.
fn edit_distance(a: &[char], b: &[char]) -> usize {
    let (m, n) = (a.len(), b.len());
    if m == 0 || n == 0 {
        return m | n;
    }
    let (mut prev2, mut prev, mut cur) = (vec![0; n + 1], (0..=n).collect::<Vec<_>>(), vec![0; n + 1]);
    for i in 1..=m {
        cur[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(prev2[j - 2] + 1);
            }
            cur[j] = best;
        }
        std::mem::swap(&mut prev2, &mut prev);
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[n]
}

/// The closest candidate to `needle` (excluding exact matches): a case-insensitive exact match,
/// an unambiguous prefix match (at least 2 chars), or the closest match within 1-2 edits.
pub(crate) fn closest_match<'a>(needle: &str, candidates: &[&'a str]) -> Option<&'a str> {
    if !within_suggest_limit(needle) || candidates.contains(&needle) {
        return None;
    }
    let needle_lc = needle.to_lowercase();
    let needle_chars: Vec<char> = needle_lc.chars().collect();
    if needle_chars.is_empty() || needle_chars.len() > MAX_SUGGEST_CHARS {
        return None;
    }

    // 1. Case-insensitive exact match (e.g. `api` -> `API`).
    if let Some(exact) = candidates.iter().copied().filter(|k| k.to_lowercase() == needle_lc).min() {
        return Some(exact);
    }

    // 2. Unambiguous case-insensitive prefix match (>= 2 chars; shortest prefixes every other match).
    if needle_chars.len() >= 2 {
        let mut prefixes: Vec<_> = candidates
            .iter()
            .copied()
            .filter_map(|k| {
                let lc = k.to_lowercase();
                lc.starts_with(&needle_lc).then(|| (lc.chars().count(), k, lc))
            })
            .collect();
        if !prefixes.is_empty() {
            prefixes.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
            if prefixes[1..].iter().all(|(_, _, lc)| lc.starts_with(prefixes[0].2.as_str())) {
                return Some(prefixes[0].1);
            }
        }
    }

    // 3. Edit distance <= 1 for short names (<= 3 chars), <= 2 for longer names (< shorter length).
    candidates
        .iter()
        .copied()
        .filter_map(|k| {
            let kc: Vec<char> = k.to_lowercase().chars().collect();
            let min_len = kc.len().min(needle_chars.len());
            let max_edits = if min_len <= 3 { 1 } else { 2 };
            if kc.len().abs_diff(needle_chars.len()) > max_edits {
                return None;
            }
            let d = edit_distance(&needle_chars, &kc);
            (d <= max_edits && d < min_len).then_some((d, kc.len(), k))
        })
        .min()
        .map(|(_, _, k)| k)
}

/// Finds the closest `(id, name)` entry for `needle`, matching IDs first and falling back to an
/// unambiguous display name (so passing a dataset/model/run name instead of its ID suggests the ID).
pub(crate) fn closest_named<'a>(needle: &str, items: &'a [(String, String)]) -> Option<(&'a str, &'a str)> {
    if !within_suggest_limit(needle) || items.is_empty() {
        return None;
    }
    let ids: Vec<&str> = items.iter().map(|(id, _)| id.as_str()).collect();
    if let Some(id) = closest_match(needle, &ids) {
        return items.iter().find(|(c, _)| c == id).map(|(i, n)| (i.as_str(), n.as_str()));
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut all_names = Vec::new();
    for (_, name) in items {
        if !name.is_empty() {
            *counts.entry(name.to_lowercase()).or_default() += 1;
            all_names.push(name.as_str());
        }
    }
    let needle_lc = needle.to_lowercase();
    if let Some(&n) = counts.get(&needle_lc) {
        return (n == 1)
            .then(|| items.iter().find(|(_, name)| name.to_lowercase() == needle_lc))
            .flatten()
            .map(|(i, n)| (i.as_str(), n.as_str()));
    }
    let matched = closest_match(needle, &all_names)?;
    (counts.get(&matched.to_lowercase()) == Some(&1))
        .then(|| items.iter().find(|(_, name)| name == matched))
        .flatten()
        .map(|(i, n)| (i.as_str(), n.as_str()))
}

/// The known argument name closest to `key`: an alias, a name `key` is a prefix of, or one within two edits.
fn did_you_mean<'a>(key: &str, known: &[&'a str]) -> Option<&'a str> {
    ALIASES
        .iter()
        .find(|(from, _)| from.eq_ignore_ascii_case(key))
        .and_then(|(_, to)| known.iter().copied().find(|k| k == to))
        .or_else(|| closest_match(key, known))
}

/// The first argument (dotted path for nested objects and arrays of objects) that `schema` does not declare, as
/// an `invalid_arguments` error naming the accepted ones.
pub(super) fn unknown_argument(tool: &str, schema: &JsonObject, args: &JsonObject) -> Option<Error> {
    fn walk(
        prefix: &str,
        s: &JsonObject,
        root: &JsonObject,
        v: &JsonObject,
    ) -> Option<(String, Vec<String>)> {
        let empty = JsonObject::new();
        let props = s.get("properties").and_then(Value::as_object).unwrap_or(&empty);
        for (k, val) in v {
            let path = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
            let Some(Value::Object(ps)) = props.get(k) else {
                if !props.contains_key(k) {
                    return Some((path, props.keys().cloned().collect()));
                }
                continue;
            };
            if let Value::Object(inner) = val
                && let Some(os) = object_schema_for(ps, root, inner)
                && let Some(found) = walk(&path, os, root, inner)
            {
                return Some(found);
            }
            if let Value::Array(items) = val {
                for (idx, item) in items.iter().enumerate() {
                    if let Value::Object(inner) = item
                        && let Some(item_os) = array_item_schema_for(ps, root, inner)
                        && let Some(found) = walk(&format!("{path}[{idx}]"), item_os, root, inner)
                    {
                        return Some(found);
                    }
                }
            }
        }
        None
    }
    let (path, known) = walk("", schema, schema, args)?;
    let names: Vec<&str> = known.iter().map(String::as_str).collect();
    let last = path.rsplit('.').next().unwrap_or(&path);
    let mut msg = format!("unknown argument `{}`", short(&path, 64));
    if let Some(s) = did_you_mean(last, &names) {
        msg.push_str(&format!("; did you mean `{s}`?"));
    }
    Some(
        invalid_arguments(msg)
            .hint(format!("{tool} takes {}; see its inputSchema (tools/list)", names.join(", "))),
    )
}

delegate_methods! {
    /// Reject invalid tool arguments with a static message.
    pub(crate) fn ensure(cond: bool, msg: &'static str) -> Result<(), Error> { cond.then_some(()).ok_or_else(|| invalid_arguments(msg)) }
    /// Format the validation error only if the argument check fails.
    pub(crate) fn ensure_with(cond: bool, msg: impl FnOnce() -> String) -> Result<(), Error> { cond.then_some(()).ok_or_else(|| invalid_arguments(msg())) }
    /// Checks `s` fits within [`MAX_NAME_CHARS`].
    pub(super) fn check_name(what: &str, s: &str) -> Result<(), Error> { check_name_at(what, s, MAX_NAME_CHARS) }
    /// [`check_name`] with the limit the server sets for this kind of name (a run's: `MAX_RUN_NAME_CHARS`).
    pub(super) fn check_name_at(what: &str, s: &str, max: usize) -> Result<(), Error> { ensure_with(s.chars().count() <= max, || format!("{what} must be at most {max} characters")) }
    /// Checks that `v` is in `0.0..=1.0`.
    pub(super) fn check_unit(name: &str, v: f32) -> Result<(), Error> { check_range(name, v, 0.0, 1.0) }
}

/// Deserializes tool arguments into `T`.
pub(super) fn parse_args<T: DeserializeOwned>(args: JsonObject) -> Result<T, Error> {
    serde_json::from_value(Value::Object(args))
        .map_err(|e| invalid_arguments(format!("invalid arguments: {e}")))
}

/// Checks that `v` lies in `min..=max`.
pub(super) fn check_range<T: PartialOrd + std::fmt::Display>(
    name: &str,
    v: T,
    min: T,
    max: T,
) -> Result<(), Error> {
    ensure_with(v >= min && v <= max, || format!("{name} must be in {min}..={max}, got {v}"))
}
