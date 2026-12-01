//! End-to-end tests for MCP `compare_bench_entries`, `folo_info` CPU SIMD parity, and `train` spot-preemption
//! argument validation.

use std::sync::Arc;

use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::json;

use super::tests::harness::{
    LoopbackServer, call_code as code, call_err as err, call_ok as ok, proxy_mcp, real_mcp,
};

/// `compare_bench_entries` reports head-to-head score, axis, accuracy, and condition deltas in process and
/// through a loopback `folo serve`, flags unmatched conditions & identical entries, and refuses unfinished or
/// missing entries cleanly.
#[tokio::test]
async fn compare_bench_entries_reports_deltas_and_refuses_unfinished() {
    let home = TestDir::new("mcp-bench-compare");
    let store = Arc::new(RealStore::open(home.to_path_buf()).device("cpu"));
    let embedded = real_mcp(&store, home.path(), false);

    let plan = json!({ "conditions": [{ "condition": "haze", "severities": [2], "weight": 1.0 }] });
    let bench_req = json!({
        "name": "compare-smoke",
        "generated": { "images": 4, "classes": ["circle", "square"], "imgsz": 64 },
        "seed": 7, "plan": plan
    });
    let bench_id = ok(&embedded, "create_benchmark", bench_req).await["id"].as_str().unwrap().to_string();
    let imgs = store.benches().unwrap().images(&bench_id, 0, 10, None).unwrap().images;

    let box_list = |img: &folo_api::BenchImage, score: f64| -> Vec<_> {
        img.boxes
            .iter()
            .map(|b| json!({ "class": b.class, "score": score, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2 }))
            .collect()
    };
    let base_lines: Vec<String> =
        imgs.iter().map(|i| json!({ "image": i.id, "boxes": box_list(i, 0.9) }).to_string()).collect();
    std::fs::write(home.join("base.jsonl"), base_lines.join("\n") + "\n").unwrap();

    let mut cand_lines = base_lines;
    cand_lines.extend(imgs.iter().map(|i| {
        json!({ "image": i.id, "condition": "haze", "severity": 2, "boxes": box_list(i, 0.95) }).to_string()
    }));
    std::fs::write(home.join("cand.jsonl"), cand_lines.join("\n") + "\n").unwrap();

    let start_ext =
        |file: &str, name: &str| json!({ "benchmark_id": bench_id, "predictions_file": file, "name": name });
    let base_id = ok(&embedded, "start_bench_entry", start_ext("base.jsonl", "baseline")).await["entry_id"]
        .as_str()
        .unwrap()
        .to_string();
    let cand_id = ok(&embedded, "start_bench_entry", start_ext("cand.jsonl", "candidate")).await["entry_id"]
        .as_str()
        .unwrap()
        .to_string();

    let pair = |b: &str, c: &str| json!({ "benchmark_id": bench_id, "baseline_entry_id": b, "candidate_entry_id": c });
    let cmp_args = pair(&base_id, &cand_id);
    let cmp = ok(&embedded, "compare_bench_entries", cmp_args.clone()).await;
    assert_eq!(
        (
            cmp["benchmark_id"].as_str(),
            cmp["baseline"]["entry_id"].as_str(),
            cmp["candidate"]["entry_id"].as_str()
        ),
        (Some(bench_id.as_str()), Some(base_id.as_str()), Some(cand_id.as_str()))
    );
    assert_eq!(cmp["axes"].as_array().unwrap().len(), 5);
    assert_eq!(
        (cmp["conditions"][0]["condition"].as_str(), cmp["conditions"][0]["match_kind"].as_str()),
        (Some("haze"), Some("candidate_only"))
    );
    assert!(cmp["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("partial")));

    // Comparing an entry with itself emits a comparability warning and zero score delta.
    let self_cmp = ok(&embedded, "compare_bench_entries", pair(&cand_id, &cand_id)).await;
    assert_eq!(self_cmp["score_delta"].as_f64().unwrap(), 0.0);
    assert!(
        self_cmp["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("same entry"))
    );

    // Missing entry -> bench_entry_not_found.
    assert_eq!(
        code(&embedded, "compare_bench_entries", pair(&base_id, "be_missing")).await,
        "bench_entry_not_found"
    );

    // Unfinished (stopped) entry -> 409 bench_entry_not_done.
    let open = store
        .benches()
        .unwrap()
        .start_entry(
            &*store,
            &bench_id,
            folo_api::StartBenchEntry {
                contestant: folo_api::BenchContestantSpec::External {
                    scored: true,
                    open: true,
                    predictions: vec![],
                },
                name: Some("unfinished".into()),
                max_images: None,
                conditions: None,
            },
        )
        .unwrap();
    store.benches().unwrap().stop_entry(&bench_id, &open.id).unwrap();
    let not_done = err(&embedded, "compare_bench_entries", pair(&base_id, &open.id)).await;
    assert_eq!(not_done.body.code, "bench_entry_not_done");
    let hint = not_done.body.hint.as_deref().unwrap_or("");
    assert!(
        hint.contains("rerun") && !hint.contains("wait for") && !hint.contains("<compare terminal>"),
        "{hint}"
    );

    // Through a loopback `folo serve` matches embedded comparison.
    let srv = LoopbackServer::start(store.clone()).await;
    let proxied = proxy_mcp(&srv.url, home.path(), false);
    let cmp_http = ok(&proxied, "compare_bench_entries", cmp_args).await;
    assert_eq!(
        (&cmp_http["score_delta"], &cmp_http["conditions"]),
        (&cmp["score_delta"], &cmp["conditions"])
    );

    // `folo_info` exposes CPU SIMD capabilities including `avx512_vnni` and `int8_kernel` in both modes.
    for s in [&embedded, &proxied] {
        let simd = &ok(s, "folo_info", json!({})).await["devices"]["cpu"]["simd"];
        assert!(
            simd["avx512_vnni"].is_boolean() && !simd["int8_kernel"].as_str().unwrap().is_empty(),
            "{simd}"
        );
    }

    // `train` rejects `max_preempt_retries` on local runs with `invalid_config`.
    let bad_train = json!({ "dataset_id": "ds_missing", "max_preempt_retries": 2 });
    assert_eq!(code(&embedded, "train", bad_train).await, "invalid_config");

    srv.shutdown().await;
    store.shutdown();
}
