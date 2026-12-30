//! `run_status` and `compare_runs` through `--server`: what overlaps, in which order results and errors come back.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use folo_api::{LogLevel, LogLine};
use folo_server::store::{LogsQuery, MetricsQuery};
use folo_server::{MockStore, Store};
use folo_test_support::TestDir;
use serde::Serialize;
use serde_json::json;

use super::results::json_len;
use super::runs::drop_oldest;
use crate::test_support::{TestHttp, api_err, call_err, call_ok, proxy_mcp, send_json};

/// Opens for good once `need` callers wait at it.
struct Gate {
    need: usize,
    arrived: Mutex<usize>,
    open: Condvar,
}

impl Gate {
    fn pass(&self) -> bool {
        let mut arrived = self.arrived.lock().unwrap();
        *arrived += 1;
        self.open.notify_all();
        let limit = Duration::from_secs(10);
        !self.open.wait_timeout_while(arrived, limit, |n| *n < self.need).unwrap().1.timed_out()
    }
}

/// The run routes of a `folo serve` with mock data. A metrics or log answer comes only after `need` of them were asked
/// for at the same time, so a client that sends one request after another gets an error.
fn gated_server(need: usize) -> TestHttp {
    let gate = Arc::new(Gate { need, arrived: Mutex::new(0), open: Condvar::new() });
    TestHttp::serve(None, move |stream, request, _| {
        let (mut stream, gate) = (stream.try_clone().unwrap(), Arc::clone(&gate));
        std::thread::spawn(move || {
            fn answer<T: Serialize>(r: Result<T, crate::errors::Error>) -> (&'static str, String) {
                match r {
                    Ok(v) => ("200 OK", serde_json::to_string(&v).unwrap()),
                    Err(e) => api_err("404 Not Found", &e.body.code, &e.body.message),
                }
            }
            let store = MockStore::new();
            let path = request.line().split(' ').nth(1).unwrap().strip_prefix("/api/runs/").unwrap();
            let (id, part) = path.split_once('/').unwrap_or((path, ""));
            let (status, body) = if part.is_empty() {
                answer(store.get_run(id))
            } else if !gate.pass() {
                api_err("500 Internal Server Error", "internal", "the requests did not overlap")
            } else if part.starts_with("metrics") {
                answer(store.run_metrics(id, &MetricsQuery::every(u64::MAX)))
            } else {
                answer(store.run_logs(id, &LogsQuery::last(5000)))
            };
            send_json(&mut stream, status, &body);
        });
        true
    })
}

#[tokio::test]
async fn proxied_run_requests_overlap_and_keep_their_order() {
    let dir = TestDir::new("mcp-overlap");
    let mut ids: Vec<String> = MockStore::new().list_runs().unwrap().into_iter().map(|r| r.id).collect();
    ids.truncate(8);
    assert!(ids.len() > 2);

    let server = gated_server(ids.len());
    let got =
        call_ok(&proxy_mcp(&server.url, dir.path(), false), "compare_runs", json!({ "run_ids": ids })).await;
    let order: Vec<&str> =
        got["runs"].as_array().unwrap().iter().map(|r| r["run_id"].as_str().unwrap()).collect();
    assert_eq!(order, ids);

    let server = gated_server(2);
    let proxied = proxy_mcp(&server.url, dir.path(), false);
    let got = call_ok(&proxied, "run_status", json!({ "run_id": ids[0], "log_lines": 3 })).await;
    // The mock's times count back from now, so only the messages are the same in two of its stores.
    let log = MockStore::new().run_logs(&ids[0], &LogsQuery::last(3)).unwrap().lines;
    let messages: Vec<&str> =
        got["log"].as_array().unwrap().iter().map(|l| l["message"].as_str().unwrap()).collect();
    assert_eq!(messages, log.iter().map(|l| l.message.as_str()).collect::<Vec<_>>());
    assert_eq!(got["id"], json!(ids[0]));

    // Several runs are missing: the first one asked for is reported, as when they were read in turn.
    let server = gated_server(1);
    let proxied = proxy_mcp(&server.url, dir.path(), false);
    let missing = json!({ "run_ids": [ids[0], "missing_b", "missing_a"] });
    let e = call_err(&proxied, "compare_runs", missing).await;
    assert!(e.body.code == "run_not_found" && e.body.message.contains("missing_b"), "{}", e.body.message);
    assert_eq!(
        call_err(&proxied, "run_status", json!({ "run_id": "missing_a" })).await.body.code,
        "run_not_found"
    );
}

/// Dropping log lines in one step keeps exactly what dropping them one at a time and measuring after each keeps.
#[test]
fn log_lines_are_dropped_like_one_at_a_time() {
    let line = |i: usize| LogLine {
        t: "2026-01-01T00:00:00Z".into(),
        level: LogLevel::Info,
        message: "\"é\n".repeat(i * 7 % 23),
    };
    for count in [0, 1, 2, 40] {
        let all: Vec<LogLine> = (0..count).map(line).collect();
        let full = json_len(&all);
        for budget in (0..=full + 1).step_by(1 + full / 97) {
            let (mut want, mut got) = (all.clone(), all.clone());
            while json_len(&want) > budget && !want.is_empty() {
                want.remove(0);
            }
            drop_oldest(&mut got, full.saturating_sub(budget));
            assert_eq!(got.len(), want.len(), "{count} lines, {budget} bytes");
        }
    }
}
