//! Tool errors. They reuse the HTTP API's error type (status + `{ code, message, hint }`), so a store error and the
//! tool error an agent sees carry the same code. The status only matters in proxy mode, where errors come from HTTP.

use std::path::Path;

use http::StatusCode;

pub use folo_server::error::Error;

/// Tool arguments that do not match the tool's `inputSchema` (missing or wrongly typed fields, bad values).
pub fn invalid_arguments(message: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_arguments", message)
        .hint("check the tool's inputSchema (tools/list)")
}

/// A mutating tool called on a `--read-only` server.
pub fn read_only(tool: &str) -> Error {
    Error::new(
        StatusCode::FORBIDDEN,
        "read_only",
        format!("`{tool}` changes state and this server is read-only"),
    )
    .hint("restart `folo mcp` without --read-only to allow it")
}

/// A tool the current backend cannot serve yet.
pub fn not_implemented(what: &str, hint: impl Into<String>) -> Error {
    Error::new(StatusCode::NOT_IMPLEMENTED, "not_implemented", format!("{what} is not implemented yet"))
        .hint(hint)
}

/// An older `folo serve` missing a capability for `what`.
pub(crate) fn not_implemented_on(base: &str, what: &str, hint: impl Into<String>) -> Error {
    Error::new(
        StatusCode::NOT_IMPLEMENTED,
        "not_implemented",
        format!("the folo serve at {base} is too old for {what}"),
    )
    .hint(hint)
}

/// An operation not supported in the current server mode (`--mock`, `--confine`, remote proxy).
pub(crate) fn not_supported(msg: impl Into<String>, hint: impl Into<String>) -> Error {
    Error::new(StatusCode::NOT_IMPLEMENTED, "not_supported", msg).hint(hint)
}

/// A local path that does not exist (`404 path_not_found`).
pub(crate) fn path_not_found(path: &Path) -> Error {
    path_not_found_shown(&folo_api::json::path(path))
}

/// A formatted path string that does not exist (`404 path_not_found`).
pub(crate) fn path_not_found_shown(shown: &str) -> Error {
    Error::new(StatusCode::NOT_FOUND, "path_not_found", format!("{shown} does not exist"))
}

/// A local filesystem I/O failure (`500 io_error`).
pub(crate) fn io_error(message: impl Into<String>) -> Error {
    Error::new(StatusCode::INTERNAL_SERVER_ERROR, "io_error", message)
}

/// An input or output exceeding a byte limit (`413 payload_too_large`).
pub(crate) fn payload_too_large(message: impl Into<String>) -> Error {
    Error::new(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", message)
}

/// A malformed or incompatible dataset (`400 invalid_dataset`).
pub(crate) fn invalid_dataset(message: impl Into<String>) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", message)
}

/// A path escaping `--data-dir` under `--confine` (`403 path_outside_data_dir`).
pub(crate) fn forbidden_outside(message: impl Into<String>) -> Error {
    Error::new(StatusCode::FORBIDDEN, "path_outside_data_dir", message).hint(crate::paths::CONFINE_HINT)
}
