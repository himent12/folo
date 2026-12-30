//! A long run's logs and metrics, and what its big answers do to everyone else's requests.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use folo_server::api::{Loss, RunEvent, RunStatus, Step};
use folo_server::{MockStore, RealStore, Store};
use folo_test_support::TestDir;

use super::{Live, row, timed};

const LINES: usize = 100_000;
const STEPS: u64 = 100_000;
const STEPS_PER_EPOCH: u64 = 1000;
const RUN: &str = "run_be9c";

fn append(path: &Path, text: &str) {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
    f.write_all(text.as_bytes()).unwrap();
}

/// A finished run's folder, with `run.json` only.
fn run_folder(home: &Path) -> PathBuf {
    let dir = home.join("runs").join(RUN);
    std::fs::create_dir_all(&dir).unwrap();
    let mock = MockStore::new();
    let mut run = mock.list_runs().unwrap().into_iter().find(|r| r.status == RunStatus::Completed).unwrap();
    (run.id, run.model_id, run.dataset) = (RUN.into(), None, None);
    let file = serde_json::json!({
        "run": run,
        "dataset": { "id": "ds_be9c", "name": "bench", "path": "nowhere", "format": "yolo" },
    });
    std::fs::write(dir.join("run.json"), file.to_string()).unwrap();
    dir
}

fn log_line(i: usize) -> String {
    format!(
        "{{\"t\":\"2026-01-01T00:00:00Z\",\"level\":\"info\",\"message\":\"step {i}: loss 3.214, box 1.102, cls 0.988, dfl 1.124, lr 0.0100\"}}\n"
    )
}

/// `GET /runs/{id}/logs` of a run with [`LINES`] lines.
pub fn logs() {
    println!("logs: a run with {LINES} log lines");
    let dir = TestDir::new("bench-serving-logs");
    let log = run_folder(&dir).join("log.jsonl");
    append(&log, &(0..LINES).map(log_line).collect::<String>());
    let live = Live::start(Arc::new(RealStore::open(dir.to_path_buf())));
    let mut c = live.connect();
    let base = format!("/api/runs/{RUN}/logs");
    let t = Instant::now();
    assert_eq!(c.call("GET", &format!("{base}?limit=500"), "", b"").status, 200);
    let first = t.elapsed().as_secs_f64() * 1e3;
    row("newest 500 lines, first request", [first; 3], "");
    let mut get = |path: &str, lines: usize| {
        let a = c.call("GET", path, "", b"");
        let v: serde_json::Value = serde_json::from_slice(&a.body).unwrap();
        assert_eq!((a.status, v["lines"].as_array().unwrap().len()), (200, lines), "{path}");
    };
    row("newest 500 lines", timed(20, || get(&format!("{base}?limit=500"), 500)), "");
    row("newest 5000 lines", timed(20, || get(&format!("{base}?limit=5000"), 5000)), "");
    row(
        "a page of 500 from the middle",
        timed(20, || get(&format!("{base}?after=50000&limit=500"), 500)),
        "",
    );
    row("poll, nothing new", timed(20, || get(&format!("{base}?after={LINES}"), 0)), "");
    let mut n = LINES;
    let poll = || {
        append(&log, &log_line(n));
        get(&format!("{base}?after={n}"), 1);
        n += 1;
    };
    row("poll, one new line", timed(20, poll), "append included");
}

fn step_line(step: u64) -> String {
    let l = 3.0 / (1.0 + step as f32 * 1e-4);
    let ev = RunEvent::Step(Step {
        step,
        epoch: (step.div_ceil(STEPS_PER_EPOCH)) as u32,
        epochs: (STEPS / STEPS_PER_EPOCH) as u32,
        steps_per_epoch: STEPS_PER_EPOCH,
        loss: Loss { box_: l * 0.31, cls: l * 0.27, dfl: l * 0.42, total: l },
        lr: 0.01 / (1.0 + step as f32 * 1e-5),
        imgs_per_s: 180.0 + (step % 97) as f32 * 0.37,
        eta_s: (STEPS - step) as f64 * 0.083,
    });
    format!("{}\n", folo_vision::train::event_record(&ev))
}

/// `GET /runs/{id}/metrics` of a run with [`STEPS`] steps.
pub fn metrics() {
    println!("metrics: a run with {STEPS} steps");
    let dir = TestDir::new("bench-serving-metrics");
    let path = run_folder(&dir).join("metrics.jsonl");
    append(&path, &(1..=STEPS).map(step_line).collect::<String>());
    let live = Live::start(Arc::new(RealStore::open(dir.to_path_buf())));
    let mut c = live.connect();
    let base = format!("/api/runs/{RUN}/metrics");
    let t = Instant::now();
    assert_eq!(c.call("GET", &format!("{base}?every=100"), "", b"").status, 200);
    row("every=100, first request", [t.elapsed().as_secs_f64() * 1e3; 3], "");
    for (name, query, headers) in [
        ("all steps", "", ""),
        ("all steps, gzip", "", "Accept-Encoding: gzip\r\n"),
        ("every=100", "?every=100", ""),
        ("poll, nothing new", "?after_step=100000&after_epoch=0", ""),
    ] {
        let mut size = 0;
        let t = timed(15, || {
            let a = c.call("GET", &format!("{base}{query}"), headers, b"");
            assert_eq!(a.status, 200);
            size = a.body.len();
        });
        row(name, t, &format!("{size} bytes"));
    }
    bystander(&live, &format!("{base}?every=1"));
    // The trainer writes in batches, so a poll can find the last line half written.
    let line = step_line(STEPS);
    append(&path, &line[..line.len() / 2]);
    let torn = || {
        let a = c.call("GET", &format!("{base}?after_step={STEPS}&after_epoch=0"), "", b"");
        assert_eq!(a.status, 200);
    };
    row("poll, last line half written", timed(40, torn), "");
}

/// `GET /api/health` while four clients keep asking for `path` with gzip (as many as the server has async workers).
fn bystander(live: &Live, path: &str) {
    super::bystander(live, "4 clients loading all steps", &|c| {
        assert_eq!(c.call("GET", path, "Accept-Encoding: gzip\r\n", b"").status, 200);
    });
}
