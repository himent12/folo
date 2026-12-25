//! The one error-code vocabulary of FOLO's front ends: the HTTP API (`docs/API.md`), the CLI (`docs/CLI.md`) and
//! the MCP server (`docs/MCP.md`) report the same failure with the same `code`. Each code has the HTTP status
//! the server answers with and the exit code `folo` exits with; `crates/folo-cli/tests/codes.rs` checks that every
//! code the sources use is listed here, with the exit code the CLI uses for it.

/// One error code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Code {
    /// The stable snake_case code.
    pub code: &'static str,
    /// HTTP status (`folo serve`; also the status MCP tool errors carry internally).
    pub status: u16,
    /// `folo` exit code: 1 runtime error, 2 usage error, 3 not found, 4 not implemented.
    pub exit: u8,
    /// When it is used.
    pub meaning: &'static str,
}

impl Code {
    /// The entry for `code`, if it is part of the vocabulary.
    pub fn find(code: &str) -> Option<&'static Self> {
        find(code)
    }
}

macro_rules! codes {
    ($($code:literal $status:literal $exit:literal => $meaning:literal;)*) => {
        &[$(Code { code: $code, status: $status, exit: $exit, meaning: $meaning }),*]
    };
}

/// The codes an agent may see, grouped by kind.
pub const CODES: &[Code] = codes! {
    // Bad input.
    "usage" 400 2 => "invalid command-line arguments or flags (CLI)";
    "invalid_arguments" 400 2 => "tool arguments that fail the inputSchema or a documented range (MCP; `folo label` reports them as usage)";
    "bad_request" 400 2 => "a malformed request (HTTP)";
    "invalid_path" 400 2 => "a malformed path parameter (HTTP)";
    "invalid_query" 400 2 => "a malformed query parameter (HTTP)";
    "invalid_body" 400 2 => "a malformed or wrongly typed JSON body (HTTP; MCP reports it as invalid_arguments)";
    "invalid_config" 400 2 => "a TrainConfig, WorldTrainConfig or WorldRlConfig value out of range, or a resume that changes the run's settings";
    "unknown_format" 400 1 => "nothing at the path looks like a dataset";
    "invalid_dataset" 400 1 => "a dataset that cannot be used (malformed data.yaml, no images, an empty split)";
    "dataset_unfinished" 400 1 => "a dataset folder holding `.folo-unfinished`: `folo dataset synth` / `convert` is writing it or was stopped";
    "dataset_issues" 400 1 => "`folo dataset check` found errors or warnings (CLI)";
    "bench_class_mismatch" 400 1 => "a model entry of a vision benchmark whose model knows none of the benchmark's classes";
    "invalid_action" 400 2 => "a world action that does not match the model or environment's action space";
    "too_many_inputs" 400 2 => "more images than predict_batch takes (MCP)";
    "unauthorized" 401 1 => "a request without the server's token (`folo serve --token`)";
    "forbidden_origin" 403 1 => "a state-changing request from a disallowed browser origin (HTTP)";
    "forbidden_host" 403 1 => "a request to a server on loopback for a Host that is not loopback nor --allow-host (HTTP)";
    "read_only" 403 1 => "a mutating tool on a --read-only server (MCP)";
    "path_outside_data_dir" 403 1 => "a read outside --data-dir with --confine (MCP)";
    // Not found.
    "dataset_not_found" 404 3 => "no such dataset";
    "image_not_found" 404 3 => "no such image";
    "model_not_found" 404 3 => "no such model or weights file";
    "run_not_found" 404 3 => "no such run";
    "no_matching_dataset" 404 3 => "no registered dataset has a models-folder model's classes, so it cannot be evaluated";
    "label_job_not_found" 404 3 => "no such labeling job";
    "path_not_found" 404 3 => "no such file or folder";
    "device_not_found" 404 3 => "a device (gpu:<n>) this machine does not have; the hint lists the ones it has";
    "epoch_not_available" 404 3 => "an epoch that has not been validated yet";
    "weights_not_found" 404 3 => "published weights that are unknown or not downloaded; the hint says `folo weights pull <name>` (CLI)";
    "ffmpeg_not_found" 404 3 => "`folo predict`: `ffmpeg` binary was not found on PATH or at `--ffmpeg` / `FOLO_FFMPEG` (CLI)";
    "route_not_found" 404 3 => "no such HTTP route";
    "upload_not_found" 404 3 => "no such upload session (it may have expired)";
    "provider_not_found" 404 3 => "no such cloud provider";
    "connection_not_found" 404 3 => "no such cloud connection";
    "offer_not_found" 404 3 => "the connection has no such offer (any more)";
    "instance_not_found" 404 3 => "no such cloud instance";
    "bench_not_found" 404 3 => "no such vision benchmark";
    "bench_entry_not_found" 404 3 => "no such entry of the benchmark";
    "bench_loop_not_found" 404 3 => "no such self-improvement loop of the benchmark";
    "world_env_not_found" 404 3 => "no such built-in world environment";
    "world_dataset_not_found" 404 3 => "no such world dataset";
    "world_episode_not_found" 404 3 => "no such episode in the world dataset";
    "world_run_not_found" 404 3 => "no such world training run";
    "world_model_not_found" 404 3 => "no such world model";
    "world_session_not_found" 404 3 => "no such interactive world session";
    "world_rl_not_found" 404 3 => "no such RL experiment (it may have expired)";
    "method_not_allowed" 405 2 => "wrong HTTP method";
    "profile_timeout" 408 1 => "model preset profiling exceeded the server wall-clock time limit";
    // Conflicts.
    "run_active" 409 1 => "the run is still queued, running or stopping";
    "run_not_active" 409 1 => "stopping a run that already finished";
    "run_owned_by_server" 409 1 => "`folo stop` on a FOLO server's run folder: stop it in Studio or with POST /api/runs/{id}/stop (CLI)";
    "dataset_in_use" 409 1 => "deleting a dataset's files while another dataset, or runs of an unregistered one, read files there";
    "run_not_resumable" 409 1 => "resuming a run that completed; start a new run from its weights instead";
    "run_not_queued" 409 1 => "moving a run that is not waiting in the queue (it is starting, running or finished)";
    "label_job_active" 409 1 => "changing a labeling job, or an image an agent call holds, while its agent run is active";
    "label_job_not_active" 409 1 => "stopping a labeling job that has no agent run";
    "label_job_changed" 409 1 => "one of the expected labeling job fields changed before the edit was saved (refresh the job)";
    "label_boxes_changed" 409 1 => "an image's boxes changed since the revision a box edit or review was made on (view the image again)";
    "bench_frozen" 409 1 => "changing the plan of a vision benchmark that has entries";
    "bench_active" 409 1 => "deleting a vision benchmark while one of its entries or loops is active";
    "bench_entry_active" 409 1 => "deleting a benchmark entry that is still queued or running";
    "bench_entry_not_active" 409 1 => "stopping a benchmark entry that has ended";
    "bench_entry_not_done" 409 1 => "the result or images of a benchmark entry that has not finished";
    "bench_entry_not_open" 409 1 => "sending predictions to, or finishing, a benchmark entry that is not an open external entry";
    "bench_entry_in_loop" 409 1 => "deleting a benchmark entry that a running self-improvement loop uses";
    "bench_loop_active" 409 1 => "deleting a self-improvement loop that is still running";
    "bench_loop_not_active" 409 1 => "stopping a self-improvement loop that has ended";
    "world_run_active" 409 1 => "deleting a world training run that is still queued, running or stopping";
    "world_run_not_active" 409 1 => "stopping a world training run that already finished";
    "world_session_limit" 409 1 => "the server has reached its limit of concurrent interactive world sessions";
    "world_rl_busy" 409 1 => "another RL experiment is still active";
    "output_exists" 409 1 => "the output folder exists and is not empty (CLI, Generate synthetic)";
    "upload_conflict" 409 1 => "an upload part out of order, or completing an upload that is not whole";
    "connection_in_use" 409 1 => "removing a cloud connection that still has live instances or active runs";
    "cloud_refused" 409 1 => "the cloud provider refused the request (no capacity for the offer, no balance, a quota)";
    // Too large.
    "payload_too_large" 413 1 => "an upload or image over the limit";
    "result_too_large" 413 1 => "a tool result over 32 KB; the hint names the resource to read (MCP)";
    "unsupported_media_type" 415 2 => "a JSON endpoint called without Content-Type: application/json (HTTP)";
    "image_decode_failed" 422 1 => "an image that cannot be decoded";
    "invalid_weights" 422 1 => "a file that is not a readable .folo weights file or checkpoint";
    "invalid_upload" 422 1 => "an upload that is not a readable tar archive, or holds something unsafe";
    "cloud_auth_failed" 422 1 => "the cloud provider rejected the connection's credentials";
    // Runtime failures.
    "internal" 500 1 => "a bug or an unexpected failure";
    "io_error" 500 1 => "a file could not be read or written";
    "data_error" 500 1 => "reading the dataset failed while training or validating";
    "training_failed" 500 1 => "training diverged or produced no usable batch";
    "gpu_out_of_memory" 507 1 => "the GPU ran out of memory; lower batch or imgsz, or use a smaller arch";
    "not_implemented" 501 4 => "the feature exists in the interface but not yet in the engine";
    "not_supported" 501 4 => "valid, but this machine cannot run it (mixed-precision training without GPU tensor cores, a labeling agent whose CLI is not installed)";
    "server_unreachable" 502 1 => "another FOLO server (`folo mcp --server`, a cloud worker) does not answer";
    "bad_gateway" 502 1 => "another FOLO server answered with something that is not this API (a proxy's page, another version)";
    "cloud_unavailable" 502 1 => "the cloud provider's API does not answer, or answers with an error";
    "agent_failed" 502 1 => "a coding agent's call failed or its answer could not be used (designing a benchmark plan)";
    "cloud_boot_failed" 502 1 => "a cloud instance never served a usable worker (its setup failed or timed out, too old, no GPU adapter), or the worker cannot be downloaded (nothing is rented then); Run.error_code";
    "cloud_sync_failed" 502 1 => "copying data to or from a cloud worker failed; Run.error_code";
    "cloud_instance_lost" 502 1 => "a cloud run's instance is gone before the run ended; Run.error_code";
    "shutting_down" 503 1 => "the server is shutting down";
    "interrupted" 503 1 => "the server stopped (or restarted) while the run trained or waited; Run.error_code of a stopped run; also Ctrl+C while `folo bench run --predictions` sends a file (CLI)";
    "runtime" 500 1 => "the async runtime could not start (CLI)";
    "bind_failed" 500 1 => "`folo serve` could not bind its address (CLI)";
    "serve_failed" 500 1 => "`folo serve` stopped with an error (CLI)";
    "data_dir_in_use" 409 1 => "another `folo serve` or embedded `folo mcp` already uses this data dir (CLI)";
    "data_dir_lock_failed" 500 1 => "the data dir's `serve.lock` could not be locked (CLI)";
    "mcp_failed" 500 1 => "`folo mcp` stopped with an error (CLI)";
    "bench_entry_failed" 500 1 => "`folo bench run` or `folo bench status --wait` waited for a benchmark entry that ended failed (CLI)";
    "label_run_failed" 502 1 => "`folo label start` waited for an agent run that ended failed (the agent CLI's message; CLI)";
    "download_failed" 502 1 => "`folo weights pull`: the HTTPS download failed (no network, a timeout, a server error, a cut body); nothing was installed (CLI)";
    "stream_error" 502 1 => "`folo predict`: a video file, live HTTP/MJPEG or RTSP stream, or `--save-video` encoder failed to connect, decode, encode, or timed out (CLI)";
    "gh_failed" 502 1 => "`folo weights pull`: the release is not public, and the GitHub CLI fallback is missing or failed (CLI)";
    "checksum_missing" 502 1 => "`folo weights pull`: the release's SHA256SUMS does not list the file (CLI)";
    "checksum_mismatch" 502 1 => "`folo weights pull`: the download's SHA-256 differs from SHA256SUMS; nothing was installed (CLI)";
};

/// The entry for `code`, if it is part of the vocabulary.
pub fn find(code: &str) -> Option<&'static Code> {
    CODES.iter().find(|c| c.code == code)
}

/// The `folo` exit code for `code` (1, a runtime error, for codes outside the vocabulary).
pub fn exit_code(code: &str) -> u8 {
    find(code).map_or(1, |c| c.exit)
}

/// `message` cut to at most `max` characters, ending in `…` when cut. Error messages that wrap a driver's report
/// (a wgpu validation error can run to tens of kilobytes) go through this before an agent sees them.
pub fn cap(message: &str, max: usize) -> String {
    let message = message.trim_end();
    match message.char_indices().nth(max) {
        None => message.to_string(),
        Some((i, _)) => format!("{}…", &message[..i]),
    }
}

/// Longest error message the front ends report ([`cap`]).
pub const MAX_MESSAGE_CHARS: usize = 500;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_invariants_lookup_and_cap() {
        let mut seen = std::collections::HashSet::new();
        for c in CODES {
            assert!(!c.code.is_empty() && seen.insert(c.code), "{}", c.code);
            assert!(c.code.chars().all(|ch| ch.is_ascii_lowercase() || ch == '_'), "{}", c.code);
            assert!((1..=4).contains(&c.exit) && (400..600).contains(&c.status), "{}", c.code);
            assert_eq!(c.exit == 3, c.status == 404, "{}", c.code);
            assert!(
                !c.meaning.is_empty() && c.meaning.trim() == c.meaning && !c.meaning.contains("  "),
                "{}",
                c.code
            );
            assert!(
                !c.meaning.chars().any(|ch| ch.is_whitespace() && ch != ' '),
                "{}: {:?}",
                c.code,
                c.meaning
            );
            assert_eq!((Code::find(c.code), find(c.code)), (Some(c), Some(c)));
        }
        assert_eq!((Code::find(""), Code::find("not_a_real_code")), (None, None));
        assert_eq!(
            (exit_code("device_not_found"), exit_code("not_implemented"), exit_code("something_else")),
            (3, 4, 1)
        );
        assert_eq!((cap("héllo\n", 2), cap("hi\n", 5)), ("hé…".into(), "hi".into()));
    }
}
