//! `folo bench` with `--json`: flags, JSON records, and exit codes in-process and through `folo serve`.

mod common;

use std::path::Path;
use std::time::Duration;

use common::{
    Cli, Served, assert_match, json_lines, s as ps, save_tiny_model, serve_and_warm, varr, vs as s, vstr,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

const DEADLINE: Duration = Duration::from_secs(120);
const PLAN: &str = r#"{"conditions":[{"condition":"haze","severities":[2]}]}"#;

fn base(dir: Option<&Path>) -> Cli {
    dir.map_or_else(Cli::bare, Cli::at)
        .clean()
        .env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter")
        .timeout(DEADLINE)
}

fn bench(dir: &Path, conn: &str) -> Cli {
    base(Some(dir)).prefix("bench").suffix(conn)
}

fn write_preds(dir: &Path, name: &str, records: &[Value]) {
    std::fs::write(dir.join(name), records.iter().map(Value::to_string).collect::<Vec<_>>().join("\n"))
        .unwrap();
}

fn serve(t: &Path, extra: &str) -> (Served, folo_client::Client) {
    let c = base(Some(t))
        .env("RUST_LOG", "warn")
        .cmd(&format!("serve --port 0 --device cpu --data-dir @home {extra}"), true);
    serve_and_warm(c, DEADLINE)
}

#[test]
fn bench_in_process_generated_compare_and_regression_gate() {
    let t = TestDir::new("cli-bench");
    base(Some(&t)).text("dataset synth @shapes --images 20 --imgsz 64 --classes circle,square");
    save_tiny_model(&t.join("home/models/shapes.folo"), &["circle", "square"], Some(64), 1);
    let d = bench(&t, "--data-dir @home");

    // 1. Catalog, create, model run, predictions validation, leaderboard, delete.
    let cat = d.one("catalog");
    assert!(
        varr(&cat["conditions"]).iter().any(|c| c["id"] == "haze")
            && varr(&cat["axes"]).len() == 5
            && d.one("list")["benchmarks"] == json!([])
    );
    d.err_msg(
        2,
        "usage",
        "glare",
        r#"create x --data @shapes --plan {"conditions":[{"condition":"glare","severities":[1]}]}"#,
    );
    let made = d.one(&format!("create shapes --data @shapes --plan {PLAN}"));
    let b = vstr(&made["id"]);
    assert!(made["images"] == 4 && made["plan"][0]["condition"] == "haze");

    let events = d.lines(&format!("run {b} --model shapes --device cpu"));
    assert_match(&events[0], json!({"event": "started", "total": 8}));
    let fin = events.last().unwrap();
    let res = &fin["result"];
    assert!(
        fin["status"] == "done"
            && varr(&res["axes"]).len() == 5
            && res["score"].as_f64().unwrap() >= 0.0
            && res["conditions"][0]["condition"] == "haze"
    );
    let e1 = vstr(&fin["entry_id"]);
    assert_eq!(d.one(&format!("status {b} {e1}"))["result"], *res);
    d.err(1, "bench_entry_not_active", &format!("stop {b} {e1}"));
    assert!(s(&d.err(3, "model_not_found", &format!("run {b} --model circles"))["hint"]).contains("shapes"));

    let empty: Vec<Value> = (1..=4).map(|i| json!({"image": i.to_string(), "boxes": []})).collect();
    write_preds(&t, "empty.jsonl", &empty);
    d.usage(&format!("run {b} --predictions @empty.jsonl"));
    assert_match(
        &d.one(&format!("run {b} --predictions @empty.jsonl --name nothing")),
        json!({"status": "done", "result": {"partial": true}}),
    );
    write_preds(&t, "unknown.jsonl", &[json!({"image": "99", "boxes": []})]);
    d.err_msg(2, "usage", "'99'", &format!("run {b} --predictions @unknown.jsonl --name bad"));
    write_preds(&t, "short.jsonl", &empty[..3]);
    let e = d.err_msg(2, "usage", "'4'", &format!("run {b} --predictions @short.jsonl --name short"));
    assert!(s(&e["hint"]).contains("'short'") && s(&e["hint"]).contains("was removed"));

    let shown = d.one(&format!("show {b}"));
    let board: Vec<&str> = varr(&shown["leaderboard"]).iter().map(|e| s(&e["name"])).collect();
    assert!(board.len() == 2 && board.contains(&"shapes") && board.contains(&"nothing"));
    assert_eq!(d.one(&format!("delete {b}"))["deleted"], true);
    d.err(3, "bench_not_found", &format!("show {b}"));

    // 2. Deterministic `--generated` / `--synthetic` benchmarks + compare (table, md, csv, regression gate).
    d.usages(&[
        "create bad-split --generated --split val",
        "create bad-count --generated --images 4 --max-images 6",
    ]);
    let common = "--images 4 --imgsz 64 --classes circle,square --seed 9";
    let b1 = d.one(&format!("create synth-a --generated --plan {PLAN} {common}"));
    let b2 = d.one(&format!("create synth-b --synthetic --plan {PLAN} {common}"));
    assert_match(
        &b1,
        json!({"images": 4, "classes": ["circle", "square"], "source": {"dataset_id": "generated"}, "fingerprint": b2["fingerprint"]}),
    );
    let bid = s(&b1["id"]);
    assert_match(
        d.lines(&format!("run {bid} --model shapes --device cpu")).last().unwrap(),
        json!({"event": "finished", "status": "done"}),
    );

    use folo_server::Store as _;
    let store = folo_server::RealStore::open(t.join("home"));
    let imgs = store.benches().unwrap().images(bid, 0, 10, None).unwrap().images;
    drop(store);
    let (mut base_recs, mut cand_recs) = (Vec::new(), Vec::new());
    for img in &imgs {
        base_recs.push(json!({"image": img.id, "boxes": []}));
        let boxes: Vec<_> = img.boxes.iter().map(|bx| json!({"class": bx.class, "score": 0.95, "x1": bx.x1, "y1": bx.y1, "x2": bx.x2, "y2": bx.y2})).collect();
        cand_recs.push(json!({"image": img.id, "boxes": boxes}));
        cand_recs.push(json!({"image": img.id, "condition": "haze", "severity": 2, "boxes": boxes}));
    }
    write_preds(&t, "base.jsonl", &base_recs);
    write_preds(&t, "cand.jsonl", &cand_recs);
    let base_id = vstr(&d.one(&format!("run {bid} --predictions @base.jsonl --name base-empty"))["entry_id"]);
    let cand_id =
        vstr(&d.one(&format!("run {bid} --predictions @cand.jsonl --name cand-perfect"))["entry_id"]);

    let cmp = d.one(&format!("compare {bid} {base_id} {cand_id}"));
    assert!(
        cmp["score_delta"].as_f64().unwrap() > 10.0 && cmp["conditions"][0]["match_kind"] == "candidate_only"
    );
    let md_spec = format!("compare {bid} {base_id} {cand_id} --format md --out @compare.md");
    assert_match(
        &d.one(&md_spec),
        json!({"format": "markdown", "output_path": folo_api::json::path(t.join("compare.md"))}),
    );
    assert!(std::fs::read_to_string(t.join("compare.md")).unwrap().contains("| Overall score |"));
    d.exists(&md_spec);
    let csv = d.text(&format!("compare {bid} {base_id} {cand_id} --format csv"));
    assert!(
        csv.starts_with("section,metric,status,baseline,candidate,delta,unit,notes\n")
            && csv.contains("condition,haze,candidate_only")
    );

    assert_eq!(
        d.one(&format!("compare {bid} {base_id} {cand_id} --fail-on-regression"))["regression"],
        false
    );
    let (fc, fr, _) =
        d.run(&format!("compare {bid} {cand_id} {base_id} --fail-on-regression --min-delta -1.0"));
    assert!(
        fc == 1 && fr[0]["regression"] == true && fr.last().unwrap()["error"]["code"] == "bench_entry_failed"
    );
    assert_eq!(
        d.one(&format!("compare {bid} {cand_id} {base_id} --fail-on-regression --min-delta -100.0"))["regression"],
        false
    );
    d.err(3, "bench_entry_not_found", &format!("compare {bid} {base_id} be_nope"));
}

#[test]
fn bench_through_serve_mock_and_invalid_urls() {
    // 1. Invalid `--server` URLs fail with usage error and redact secrets across `bench` and `mcp`.
    let c = base(None);
    for (bad, secret) in [
        ("http://", None),
        ("http://user:s3cretpass@127.0.0.1:7878", Some("s3cretpass")),
        ("http://127.0.0.1:7878?token=s3crettok", Some("s3crettok")),
    ] {
        let (code, stdout, err) = c.run_raw(&format!("bench list --server {bad} --json"));
        assert!(code == 2 && json_lines(&stdout).last().unwrap()["error"]["code"] == "usage");
        assert!(secret.is_none_or(|sec| !stdout.contains(sec) && !err.contains(sec)));
        let (mc, mout, merr) = c.run_raw(&format!("mcp --server {bad}"));
        assert!(
            mc == 2
                && mout.is_empty()
                && merr.contains("--server")
                && secret.is_none_or(|sec| !merr.contains(sec))
        );
    }

    // 2. Mock server rejects `bench create` without registering dataset.
    let t = TestDir::new("cli-bench-serve");
    base(Some(&t)).text("dataset synth @shapes --images 20 --imgsz 64 --classes circle,square");
    save_tiny_model(&t.join("home/models/shapes.folo"), &["circle", "square"], Some(64), 1);
    {
        let (mock_srv, mock_client) = serve(&t, "--mock");
        let before: Value = mock_client.get("/datasets").unwrap();
        bench(&t, &format!("--server {}", mock_srv.url)).err(4, "not_implemented", "create x --data @shapes");
        assert_eq!(mock_client.get::<Value>("/datasets").unwrap(), before);
    }

    // 3. Real server: validation cleanup, run `--wait`, truth predictions, compare via server.
    let (served, client) = serve(&t, "");
    let (d, srv) = (bench(&t, "--data-dir @home"), bench(&t, &format!("--server {}", served.url)));
    srv.err(1, "invalid_dataset", "create invalid --data @shapes --split test");
    assert!(varr(&client.get::<Value>("/datasets").unwrap()["datasets"]).is_empty());

    let b = vstr(&d.one(&format!("create shapes --data @shapes --plan {PLAN}"))["id"]);
    srv.err_msg(2, "usage", "--device", &format!("run {b} --model shapes --device cpu"));
    let entry = vstr(&srv.one(&format!("run {b} --model shapes --max-images 2"))["entry_id"]);
    assert_match(
        srv.lines(&format!("status {b} {entry} --wait")).last().unwrap(),
        json!({"event": "finished", "status": "done"}),
    );

    let page: Value = client.get(&format!("/bench/benchmarks/{b}/images?limit=100")).unwrap();
    let mut records = Vec::new();
    for variant in [None, Some(("haze", 2))] {
        let q = variant.map_or(String::new(), |(cond, v)| format!("&condition={cond}&severity={v}"));
        for im in varr(
            &client.get::<Value>(&format!("/bench/benchmarks/{b}/images?limit=100{q}")).unwrap()["images"],
        ) {
            let boxes: Vec<Value> = varr(&im["boxes"]).iter().map(|x| json!({"class": x["class"], "score": 0.9, "x1": x["x1"], "y1": x["y1"], "x2": x["x2"], "y2": x["y2"]})).collect();
            let mut r = json!({"image": im["id"], "boxes": boxes});
            if let Some((cond, v)) = variant {
                (r["condition"], r["severity"]) = (json!(cond), json!(v));
            }
            records.push(r);
        }
    }
    assert_eq!(records.len(), 2 * page["total"].as_u64().unwrap() as usize);
    write_preds(&t, "truth.jsonl", &records);
    let truth_res = srv.one(&format!("run {b} --predictions @truth.jsonl --name truth"));
    assert_eq!(truth_res["result"]["accuracy"]["map50_95"].as_f64(), Some(1.0));
    let truth_id = vstr(&truth_res["entry_id"]);
    let shown = srv.one(&format!("show {b}"));
    let rows = varr(&shown["leaderboard"]);
    assert_eq!((&rows[0]["name"], &rows[0]["images"]), (&json!("truth"), &shown["images"]));
    assert_match(rows.iter().find(|row| row["id"] == entry).unwrap(), json!({"images": 2, "partial": true}));
    assert_eq!(srv.one(&format!("compare {b} {entry} {truth_id}"))["benchmark_id"], b);

    // 4. Concurrent failed vs successful `bench create` keeps the registered dataset intact.
    let data = t.join("data_race");
    base(Some(&t)).text("dataset synth @data_race --images 8 --imgsz 64 --val-frac 0.5 --seed 13");
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let go = |name: &'static str, split: &'static str, bar: std::sync::Arc<std::sync::Barrier>| {
        let (data, url) = (data.clone(), served.url.clone());
        std::thread::spawn(move || {
            bar.wait();
            base(None).run_extra(
                "bench create",
                &[name, "--data", ps(&data), "--split", split, "--plan", PLAN, "--server", &url],
            )
        })
    };
    let (h1, h2) = (go("Race test", "test", barrier.clone()), go("Race val", "val", barrier));
    let ((tc, tr, _), (vc, vr, ve)) = (h1.join().unwrap(), h2.join().unwrap());
    assert!(tc == 1 && tr.last().unwrap()["error"]["code"] == "invalid_dataset" && vc == 0, "{ve}");
    let ds_id = s(&vr.last().unwrap()["source"]["dataset_id"]);
    assert_eq!(client.get::<Value>(&format!("/datasets/{ds_id}")).unwrap()["id"], ds_id);
}
