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
    fn hints_name_the_front_ends_own_commands() {
        let e =
            || Error::conflict("bench_active", "benchmark 'bn_1' has an active entry").hint("POST /api/…");
        assert!(decorate(e(), Front::Mcp).body.hint.unwrap().contains("stop_bench_entry"));
        assert!(decorate(e(), Front::Cli).body.hint.unwrap().contains("folo bench stop"));
        assert_eq!(
            decorate(Error::conflict("bench_frozen", "x").hint("kept"), Front::Cli).body.hint.unwrap(),
            "kept"
        );
        let left = || Error::conflict("x", "y").hint(format!("entry left; {ENTRY_COMMANDS}"));
        assert!(decorate(left(), Front::Mcp).body.hint.unwrap().ends_with("stop_bench_entry stops it"));
        assert!(decorate(left(), Front::Cli).body.hint.unwrap().contains("`folo bench stop BENCH ENTRY`"));
    }

    #[test]
    fn upload_hints_survive_code_decoration_and_preserve_entry_names() {
        let upload_err = || {
            Error::new(StatusCode::NOT_FOUND, "bench_entry_not_found", "benchmark 'bn_1' has no entry 'be_1'")
                .hint(format!(
                    "entry 'my {ENTRY_COMMANDS} run' (be_1) may be left on the server: its state could not be read; {ENTRY_COMMANDS}"
                ))
        };
        let prefix = format!("entry 'my {ENTRY_COMMANDS} run' (be_1) may be left");
        for (front, suffix) in [
            (Front::Mcp, "bench_entry shows it and stop_bench_entry stops it"),
            (Front::Cli, "`folo bench stop BENCH ENTRY` stops it"),
        ] {
            let h = decorate(upload_err(), front).body.hint.unwrap();
            assert!(h.starts_with(&prefix) && h.ends_with(suffix), "{h}");
        }
        let removed = Error::new(StatusCode::BAD_REQUEST, "invalid_body", "bad")
            .hint(format!("entry '{ENTRY_COMMANDS}' (be_1) was removed"));
        assert_eq!(
            decorate(removed, Front::Mcp).body.hint.unwrap(),
            format!("entry '{ENTRY_COMMANDS}' (be_1) was removed")
        );

        let plain = Error::new(StatusCode::NOT_FOUND, "bench_entry_not_found", "no entry")
            .hint("GET /api/bench/benchmarks/{id}/entries lists its entries");
        assert_eq!(decorate(plain, Front::Mcp).body.hint.unwrap(), "get_benchmark lists its entries");

        assert_eq!(
            decorate(Error::new(StatusCode::BAD_REQUEST, "invalid_arguments", "bad line"), Front::Cli)
                .body
                .hint
                .as_deref(),
            Some("see `folo bench <command> --help`")
        );
        assert_eq!(
            decorate(Error::new(StatusCode::BAD_REQUEST, "invalid_arguments", "bad line"), Front::Mcp)
                .body
                .hint
                .as_deref(),
            Some("check the tool's inputSchema (tools/list)")
        );

        let terminal = || {
            Error::conflict("bench_entry_not_done", "candidate entry 'be_2' is failed and cannot be compared")
                .hint(COMPARE_TERMINAL_HINT)
        };
        let cli_term = decorate(terminal(), Front::Cli).body.hint.unwrap();
        assert!(
            cli_term.contains("folo bench status BENCH ENTRY") && !cli_term.contains("--wait"),
            "{cli_term}"
        );
        let mcp_term = decorate(terminal(), Front::Mcp).body.hint.unwrap();
        assert!(mcp_term.contains("rerun") && !mcp_term.contains("wait for"), "{mcp_term}");

        let active = || Error::conflict("bench_entry_not_done", "candidate entry 'be_2' is running");
        assert!(decorate(active(), Front::Cli).body.hint.unwrap().contains("--wait"));
        assert!(decorate(active(), Front::Mcp).body.hint.unwrap().contains("wait for"));
    }
}
