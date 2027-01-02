//! What a tool returns: the size limits of docs/MCP.md ("Paging and size limits"), one-line summaries and
//! pages.

use rmcp::model::ContentBlock;
use serde::Serialize;
use serde_json::Value;

use super::arguments::check_range;
use crate::errors::{Error, invalid_arguments};
use crate::types::*;

/// No tool result is larger than this many bytes of JSON (docs/MCP.md "Paging and size limits").
pub const MAX_RESULT_BYTES: usize = 32 * 1024;
/// List pages stop adding items once they reach this many bytes, leaving room for the envelope.
const PAGE_BUDGET: usize = 30 * 1024;
/// Longest one-line summary, in characters.
pub(super) const MAX_SUMMARY_CHARS: usize = 300;
/// Longest name (dataset, run) accepted from tool arguments, in characters.
pub(super) const MAX_NAME_CHARS: usize = 128;
/// List summaries carry at most this many class names (`num_classes` counts all).
const SUMMARY_CLASSES: usize = 100;

/// What a successful tool call returns.
pub struct Output {
    /// `structuredContent`.
    pub value: Value,
    /// The one-line text item.
    pub summary: String,
    /// Extra content (resource links).
    pub links: Vec<ContentBlock>,
}

delegate_methods! {
    /// `s` cut to at most `max` characters (with an ellipsis when cut).
    pub(crate) fn short(s: &str, max: usize) -> String { match s.char_indices().nth(max) { None => s.to_string(), Some((i, _)) => format!("{}…", &s[..i]) } }
    /// The first [`SUMMARY_CLASSES`] class names, each cut to 64 characters.
    pub(crate) fn summary_classes(classes: &[String]) -> Vec<String> { classes.iter().take(SUMMARY_CLASSES).map(|c| short(c, 64)).collect() }
    /// JSON byte length of `v` (or `usize::MAX` if serialization fails).
    pub(super) fn json_len<T: Serialize>(v: &T) -> usize { serde_json::to_vec(v).map_or(usize::MAX, |b| b.len()) }
    /// Serializes a string-represented enum variant to its wire name.
    pub(super) fn enum_word<T: Serialize>(v: T) -> String { serde_json::to_value(v).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default() }
    /// Repeatedly calls `shrink` until `value` fits within `budget` JSON bytes, returning how many times it shrunk.
    pub(super) fn trim_to_budget<T: Serialize>(value: &mut T, budget: usize, mut shrink: impl FnMut(&mut T) -> bool) -> usize {
        let mut steps = 0;
        while json_len(value) > budget && shrink(value) { steps += 1; }
        steps
    }
    /// Formats a pagination cursor for `offset`.
    pub(super) fn cursor_at(offset: u64) -> String { format!("o{offset}") }
    /// A page of an in-memory list for an already validated `(offset, limit)` window from [`page_window`].
    pub(super) fn page_of_window<T: Serialize>(all: Vec<T>, offset: u64, limit: u64) -> Page<T> {
        let total = all.len() as u64;
        fit_page(all.into_iter().skip(usize::try_from(offset).unwrap_or(usize::MAX)), offset, limit, total)
    }
    /// A page of an in-memory list.
    #[cfg(test)] pub(super) fn page_of<T: Serialize>(all: Vec<T>, cursor: Option<&str>, limit: Option<u32>) -> Result<Page<T>, Error> {
        let (offset, limit) = page_window(cursor, limit)?;
        Ok(page_of_window(all, offset, limit))
    }
}

/// A successful result. Every tool result goes through here, so none exceeds [`MAX_RESULT_BYTES`]: callers shrink
/// what has a bounded form, and anything still too large is the `result_too_large` tool error.
pub(super) fn out<T: Serialize>(value: &T, summary: impl Into<String>) -> Result<Output, Error> {
    let value =
        folo_api::json::to_value(value).map_err(|e| Error::internal(format!("serializing a result: {e}")))?;
    let n = json_len(&value);
    bail_if!(
        n > MAX_RESULT_BYTES,
        Error::new(
            http::StatusCode::PAYLOAD_TOO_LARGE,
            "result_too_large",
            format!("the result would be {n} bytes of JSON, over the {MAX_RESULT_BYTES}-byte limit"),
        )
        .hint(
            "read the matching folo:// resource instead (e.g. folo://datasets/{id}), or narrow the request"
        )
    );
    Ok(Output { value, summary: short(&summary.into(), MAX_SUMMARY_CHARS), links: Vec::new() })
}

/// `(offset, limit)` of a page request.
pub(super) fn page_window(cursor: Option<&str>, limit: Option<u32>) -> Result<(u64, u64), Error> {
    let offset = match cursor {
        None => 0,
        Some(c) => c.strip_prefix('o').and_then(|n| n.parse().ok()).ok_or_else(|| {
            invalid_arguments(format!(
                "invalid cursor `{}`; pass a next_cursor from a previous page",
                short(c, 40)
            ))
        })?,
    };
    let limit = limit.unwrap_or(DEFAULT_LIMIT);
    check_range("limit", limit, 1, MAX_LIMIT)?;
    Ok((offset, limit as u64))
}

/// A page of `items` (already starting at `offset`), shortened to fit [`PAGE_BUDGET`].
pub(super) fn fit_page<T: Serialize>(
    items: impl IntoIterator<Item = T>,
    offset: u64,
    limit: u64,
    total: u64,
) -> Page<T> {
    let (mut page, mut bytes) = (Vec::new(), 0);
    for item in items.into_iter().take(limit as usize) {
        let n = json_len(&item) + 1;
        if !page.is_empty() && bytes + n > PAGE_BUDGET {
            break;
        }
        bytes += n;
        page.push(item);
    }
    let end = offset.saturating_add(page.len() as u64);
    Page { next_cursor: (end < total).then(|| cursor_at(end)), total, items: page }
}
