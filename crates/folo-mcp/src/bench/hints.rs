//! Front-end-specific hints for benchmark errors (MCP tools vs `folo bench` CLI).

use crate::errors::Error;
pub use crate::label::hints::Front;

/// Placeholder in upload hints replaced with front-end status/stop commands by [`decorate`].
pub(super) const ENTRY_COMMANDS: &str = "<entry commands>";

/// Sentinel hint on `bench_entry_not_done` for terminal (`failed`/`stopped`) entries.
pub(super) const COMPARE_TERMINAL_HINT: &str = "<compare terminal>";

fn is_upload_hint(hint: &str) -> bool {
    hint.starts_with("entry '") || hint.starts_with("the server may have opened an entry named '")
}

/// `e` with a hint in `front`'s words (errors whose code has nothing to add keep their hint).
pub fn decorate(mut e: Error, front: Front) -> Error {
    let mcp = front == Front::Mcp;
    let pick = |m: &'static str, c: &'static str| if mcp { m } else { c };
    let cur = e.body.hint.as_deref();
    let hint = if cur.is_some_and(is_upload_hint) {
        None
    } else if cur == Some(COMPARE_TERMINAL_HINT) {
        Some(pick(
            "inspect the entry with bench_entry, rerun it, or pick a `done` entry from get_benchmark",
            "inspect it with `folo bench status BENCH ENTRY`, rerun it, or pick a `done` entry from `folo bench show BENCH`",
        ))
    } else {
        match e.body.code.as_str() {
            "bench_not_found" => {
                Some(pick("list_benchmarks lists them", "`folo bench list` lists the benchmarks"))
            }
            "bench_entry_not_found" => {
                Some(pick("get_benchmark lists its entries", "`folo bench show BENCH` lists its entries"))
            }
            "bench_active" => Some(pick(
                "wait for its entries to end (bench_entry), or stop them (stop_bench_entry)",
                "wait for its entries to end (`folo bench status`), or stop them (`folo bench stop`)",
            )),
            "bench_entry_not_active" => Some(pick(
                "bench_entry says how it ended",
                "`folo bench status BENCH ENTRY` says how it ended",
            )),
            "bench_entry_not_done" => Some(pick(
                "wait for the entry to finish with bench_entry, or pick a `done` entry from get_benchmark",
                "wait for it with `folo bench status BENCH ENTRY --wait`, or pick a `done` entry from `folo bench show BENCH`",
            )),
            "model_not_found" => Some(pick(
                "list_models lists the models; published weights are models once pulled (`folo weights pull NAME`)",
                "`folo weights pull NAME` makes published weights a model; the models are those Studio lists",
            )),
            "invalid_arguments" if cur.is_none() => {
                Some(pick("check the tool's inputSchema (tools/list)", "see `folo bench <command> --help`"))
            }
            "invalid_body" if !mcp && cur.is_none() => Some("see `folo bench <command> --help`"),
            _ => None,
        }
    };
    if let Some(h) = hint {
        e.body.hint = Some(h.to_string());
    }
    if let Some(h) = &mut e.body.hint
        && let Some(prefix) = h.strip_suffix(ENTRY_COMMANDS)
    {
        let commands = pick(
            "bench_entry shows it and stop_bench_entry stops it",
            "`folo bench status BENCH ENTRY` shows it and `folo bench stop BENCH ENTRY` stops it",
        );
        *h = format!("{prefix}{commands}");
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::StatusCode;

    #[test]
    fn hints_and_upload_placeholders_follow_front_end() {
        let active =
            || Error::conflict("bench_active", "benchmark 'bn_1' has an active entry").hint("POST /api/…");
        let left = || Error::conflict("x", "y").hint(format!("entry left; {ENTRY_COMMANDS}"));
        let upload = || {
            Error::new(StatusCode::NOT_FOUND, "bench_entry_not_found", "benchmark 'bn_1' has no entry 'be_1'")
                .hint(format!("entry 'my {ENTRY_COMMANDS} run' (be_1) may be left on the server: its state could not be read; {ENTRY_COMMANDS}"))
        };
        let terminal = || Error::conflict("bench_entry_not_done", "entry failed").hint(COMPARE_TERMINAL_HINT);
        let pending = || Error::conflict("bench_entry_not_done", "entry running");
        let bad = || Error::new(StatusCode::BAD_REQUEST, "invalid_arguments", "bad line");

        for (err, front, want) in [
            (active(), Front::Mcp, "stop_bench_entry"),
            (active(), Front::Cli, "folo bench stop"),
            (Error::conflict("bench_frozen", "x").hint("kept"), Front::Cli, "kept"),
            (left(), Front::Mcp, "stop_bench_entry stops it"),
            (left(), Front::Cli, "`folo bench stop BENCH ENTRY`"),
            (upload(), Front::Mcp, "bench_entry shows it and stop_bench_entry stops it"),
            (upload(), Front::Cli, "`folo bench stop BENCH ENTRY` stops it"),
            (
                Error::new(StatusCode::NOT_FOUND, "bench_entry_not_found", "no").hint("GET /api/…"),
                Front::Mcp,
                "get_benchmark lists its entries",
            ),
            (bad(), Front::Cli, "see `folo bench <command> --help`"),
            (bad(), Front::Mcp, "check the tool's inputSchema (tools/list)"),
            (terminal(), Front::Cli, "folo bench status BENCH ENTRY"),
            (terminal(), Front::Mcp, "rerun"),
            (pending(), Front::Cli, "--wait"),
            (pending(), Front::Mcp, "wait for"),
        ] {
            let h = decorate(err, front).body.hint.unwrap();
            assert!(h.contains(want), "{want:?} not in {h:?}");
        }
        assert!(!decorate(terminal(), Front::Cli).body.hint.unwrap().contains("--wait"));
        assert!(!decorate(terminal(), Front::Mcp).body.hint.unwrap().contains("wait for"));
        assert!(
            decorate(upload(), Front::Mcp)
                .body
                .hint
                .unwrap()
                .starts_with(&format!("entry 'my {ENTRY_COMMANDS} run' (be_1) may be left"))
        );
        let removed = Error::new(StatusCode::BAD_REQUEST, "invalid_body", "bad")
            .hint(format!("entry '{ENTRY_COMMANDS}' (be_1) was removed"));
        assert_eq!(
            decorate(removed, Front::Mcp).body.hint.unwrap(),
            format!("entry '{ENTRY_COMMANDS}' (be_1) was removed")
        );
    }
}
