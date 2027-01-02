//! `folo bench` with `--json`: flags, JSON records, and exit codes in-process and through `folo serve`.

mod common;

use std::path::Path;
use std::time::Duration;

use common::{
    Cli, Served, assert_match, json_lines, run_cmd_timeout, s as ps, save_tiny_model, spawn_serve, varr,
    vs as s, vstr,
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

fn fixture(t: &Path) {
    base(Some(t)).text("dataset synth @shapes --images 20 --imgsz 64 --classes circle,square");
    save_tiny_model(&t.join("home/models/shapes.folo"), &["circle", "square"], Some(64), 1);
}

fn write_preds(dir: &Path, name: &str, records: &[Value]) {
    std::fs::write(dir.join(name), records.iter().map(Value::to_string).collect::<Vec<_>>().join("\n"))
        .unwrap();
}

fn serve(t: &Path, extra: &str) -> (Served, folo_client::Client) {
    let c = base(Some(t))
        .env("RUST_LOG", "warn")
        .cmd(&format!("serve --port 0 --device cpu --data-dir @home {extra}"), true);
    let served = spawn_serve(c, DEADLINE, false);
    let client = folo_client::Client::with_timeouts(&served.url, Duration::from_secs(5), DEADLINE);
    client.get::<Value>("/system").expect("folo serve answers /api/system");
    (served, client)
}

#[test]
fn bench_in_this_process() {
    let t = TestDir::new("cli-bench");
    fixture(&t);
    let d = bench(&t, "--data-dir @home");

    let cat = d.one("catalog");
    assert!(varr(&cat["conditions"]).iter().any(|c| c["id"] == "haze") && varr(&cat["axes"]).len() == 5);
    assert_eq!(d.one("list")["benchmarks"], json!([]));

    let bad = r#"{"conditions":[{"condition":"glare","severities":[1]}]}"#;
    d.err_msg(2, "usage", "glare", &format!("create x --data @shapes --plan {bad}"));
    let made = d.one(&format!("create shapes --data @shapes --plan {PLAN}"));
    let b = vstr(&made["id"]);
    assert!(made["images"] == 4 && made["plan"][0]["condition"] == "haze");

    let events = d.lines(&format!("run {b} --model shapes --device cpu"));
    assert_match(&events[0], json!({"event": "started", "total": 8}));
    let fin = events.last().unwrap();
    assert_match(fin, json!({"event": "finished", "status": "done"}));
    let res = &fin["result"];
    assert!(varr(&res["axes"]).len() == 5 && res["score"].as_f64().unwrap() >= 0.0);
    assert!(
        res["conditions"][0]["condition"] == "haze"
            && res["conditions"][0]["points"][0][0].as_f64() == Some(2.0)
    );
    let e1 = vstr(&fin["entry_id"]);
    assert_eq!(d.one(&format!("status {b} {e1}"))["result"], *res);
    d.err(1, "bench_entry_not_active", &format!("stop {b} {e1}"));
    let e = d.err(3, "model_not_found", &format!("run {b} --model circles"));
    assert!(s(&e["hint"]).contains("shapes"));

    let empty: Vec<Value> = (1..=4).map(|i| json!({"image": i.to_string(), "boxes": []})).collect();
    write_preds(&t, "empty.jsonl", &empty);
    d.usage(&format!("run {b} --predictions @empty.jsonl"));
    let r = d.one(&format!("run {b} --predictions @empty.jsonl --name nothing"));
    assert_match(&r, json!({"status": "done", "result": {"partial": true}}));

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
}

#[test]
fn bench_through_a_folo_serve() {
    let t = TestDir::new("cli-bench-serve");
    fixture(&t);
    let (served, client) = serve(&t, "");
    let (d, srv) = (bench(&t, "--data-dir @home"), bench(&t, &format!("--server {}", served.url)));

    for (extra, exit, code) in [
        ("--max-images 0", 2, "usage"),
        (r#"--plan {"conditions":[{"condition":"haze","severities":[0]}]}"#, 2, "usage"),
        ("--split test", 1, "invalid_dataset"),
    ] {
        srv.err(exit, code, &format!("create invalid --data @shapes {extra}"));
        assert!(varr(&client.get::<Value>("/datasets").unwrap()["datasets"]).is_empty());
    }

    let b = vstr(&d.one(&format!("create shapes --data @shapes --plan {PLAN}"))["id"]);
    srv.err_msg(2, "usage", "--device", &format!("run {b} --model shapes --device cpu"));
    let entry = vstr(&srv.one(&format!("run {b} --model shapes --max-images 2"))["entry_id"]);
    let events = srv.lines(&format!("status {b} {entry} --wait"));
    assert_match(events.last().unwrap(), json!({"event": "finished", "status": "done"}));

    let page: Value = client.get(&format!("/bench/benchmarks/{b}/images?limit=100")).unwrap();
    let mut records = Vec::new();
    for variant in [None, Some(("haze", 2))] {
        let q = variant.map_or(String::new(), |(c, v)| format!("&condition={c}&severity={v}"));
        let p: Value = client.get(&format!("/bench/benchmarks/{b}/images?limit=100{q}")).unwrap();
        for im in varr(&p["images"]) {
            let boxes: Vec<Value> = varr(&im["boxes"]).iter()
                .map(|x| json!({"class": x["class"], "score": 0.9, "x1": x["x1"], "y1": x["y1"], "x2": x["x2"], "y2": x["y2"]}))
                .collect();
            let mut r = json!({"image": im["id"], "boxes": boxes});
            if let Some((c, v)) = variant {
                r["condition"] = json!(c);
                r["severity"] = json!(v);
            }
            records.push(r);
        }
    }
    assert_eq!(records.len(), 2 * page["total"].as_u64().unwrap() as usize);
    write_preds(&t, "truth.jsonl", &records);
    let r = srv.one(&format!("run {b} --predictions @truth.jsonl --name truth"));
    assert_eq!(r["result"]["accuracy"]["map50_95"].as_f64(), Some(1.0));
    let shown = srv.one(&format!("show {b}"));
    let rows = varr(&shown["leaderboard"]);
    assert_eq!((&rows[0]["name"], &rows[0]["images"]), (&json!("truth"), &shown["images"]));
    let limited = rows.iter().find(|row| row["id"] == entry).unwrap();
    assert_match(limited, json!({"images": 2, "partial": true}));
}

#[test]
fn a_server_without_benchmarks_registers_nothing() {
    let t = TestDir::new("cli-bench-mock");
    base(Some(&t)).text("dataset synth @shapes --images 20 --imgsz 64 --classes circle,square");
    let (served, client) = serve(&t, "--mock");
    let before: Value = client.get("/datasets").unwrap();
    bench(&t, &format!("--server {}", served.url)).err(4, "not_implemented", "create x --data @shapes");
    assert_eq!(client.get::<Value>("/datasets").unwrap(), before);
}

#[test]
fn concurrent_bench_create_keeps_successful_source_registered() {
    let t = TestDir::new("cli-bench-concurrent");
    let (served, client) = serve(&t, "");
    for round in 0..4 {
        let data = t.join(format!("data_{round}"));
        base(Some(&t))
            .text(&format!("dataset synth @data_{round} --images 8 --imgsz 64 --val-frac 0.5 --seed 13"));
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let go = |name: String, split: &'static str, b: std::sync::Arc<std::sync::Barrier>| {
            let (data, url) = (data.clone(), served.url.clone());
            std::thread::spawn(move || {
                b.wait();
                let mut cmd = base(None).cmd("", false);
                cmd.args([
                    "bench",
                    "create",
                    &name,
                    "--data",
                    ps(&data),
                    "--split",
                    split,
                    "--plan",
                    PLAN,
                    "--server",
                    &url,
                    "--json",
                ]);
                let (c, o, e) = run_cmd_timeout(cmd, DEADLINE);
                (c, json_lines(&o), e)
            })
        };
        let (h_test, h_val) = (
            go(format!("Round{round} test"), "test", barrier.clone()),
            go(format!("Round{round} val"), "val", barrier),
        );
        let ((tc, tr, _), (vc, vr, ve)) = (h_test.join().unwrap(), h_val.join().unwrap());
        assert!(tc == 1 && tr.last().unwrap()["error"]["code"] == "invalid_dataset" && vc == 0, "{ve}");
        let ds_id = s(&vr.last().unwrap()["source"]["dataset_id"]);
        assert_eq!(client.get::<Value>(&format!("/datasets/{ds_id}")).unwrap()["id"], ds_id);
    }
}

#[test]
fn invalid_server_urls_fail_with_usage_error() {
    let c = base(None);
    for (bad, secret) in [
        ("http://", None),
        ("https://", None),
        ("http:///", None),
        ("http://:7878", None),
        ("http://127.0.0.1:0", None),
        ("http://127.0.0.1:99999", None),
        ("http://[::1", None),
        ("http://user:s3cretpass@127.0.0.1:7878", Some("s3cretpass")),
        ("http://127.0.0.1:7878?token=s3crettok", Some("s3crettok")),
    ] {
        for cmd in [format!("bench list --server {bad}"), format!("label jobs --server {bad}")] {
            let (code, stdout, err) = c.run_raw(&format!("{cmd} --json"));
            let recs = json_lines(&stdout);
            let e = &recs.last().unwrap()["error"];
            assert!(code == 2 && e["code"] == "usage", "{cmd}: {err}");
            assert!(secret.is_none_or(|sec| !stdout.contains(sec) && !err.contains(sec)));
        }
        let (mc, mout, merr) = c.run_raw(&format!("mcp --server {bad}"));
        assert!(mc == 2 && mout.is_empty() && merr.contains("--server"));
        assert!(secret.is_none_or(|sec| !merr.contains(sec)));
    }
}

#[test]
fn bench_create_generated_is_deterministic_and_runs_model() {
    let t = TestDir::new("cli-bench-generated");
    save_tiny_model(&t.join("home/models/shapes.folo"), &["circle", "square"], Some(64), 2);
    let d = bench(&t, "--data-dir @home");

    d.usages(&[
        "create bad-split --generated --split val",
        "create bad-count --generated --images 4 --max-images 6",
    ]);

    let common = "--images 4 --imgsz 64 --classes circle,square --seed 9";
    let b1 = d.one(&format!("create synth-a --generated --plan {PLAN} {common}"));
    let b2 = d.one(&format!("create synth-b --synthetic --plan {PLAN} {common}"));
    let exp = json!({"images": 4, "classes": ["circle", "square"], "source": {"dataset_id": "generated"}, "fingerprint": b2["fingerprint"]});
    assert_match(&b1, exp);

    let events = d.lines(&format!("run {} --model shapes --device cpu", s(&b1["id"])));
    assert_match(&events[0], json!({"event": "started", "total": 8}));
    let fin = events.last().unwrap();
    assert!(fin["event"] == "finished" && fin["status"] == "done" && fin["result"]["score"].is_number());
}

#[test]
fn bench_compare_formats_out_and_regression_gate() {
    let t = TestDir::new("cli-bench-compare");
    let d = bench(&t, "--data-dir @home");

    let fl = "--images 4 --imgsz 64 --classes circle,square --seed 5";
    let created = d.one(&format!("create cmp-smoke --generated --plan {PLAN} {fl}"));
    let bench_id = s(&created["id"]);

    use folo_server::Store as _;
    let store = folo_server::RealStore::open(t.join("home"));
    let imgs = store.benches().unwrap().images(bench_id, 0, 10, None).unwrap().images;
    drop(store);
    let (mut base_recs, mut cand_recs) = (Vec::new(), Vec::new());
    for img in &imgs {
        base_recs.push(json!({"image": img.id, "boxes": []}));
        let boxes: Vec<_> = img
            .boxes
            .iter()
            .map(|b| json!({"class": b.class, "score": 0.95, "x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2}))
            .collect();
        cand_recs.push(json!({"image": img.id, "boxes": boxes}));
        cand_recs.push(json!({"image": img.id, "condition": "haze", "severity": 2, "boxes": boxes}));
    }
    write_preds(&t, "base.jsonl", &base_recs);
    write_preds(&t, "cand.jsonl", &cand_recs);
    let base_id =
        vstr(&d.one(&format!("run {bench_id} --predictions @base.jsonl --name base-empty"))["entry_id"]);
    let cand_id =
        vstr(&d.one(&format!("run {bench_id} --predictions @cand.jsonl --name cand-perfect"))["entry_id"]);

    let cmp = d.one(&format!("compare {bench_id} {base_id} {cand_id}"));
    assert_match(&cmp, json!({"benchmark_id": bench_id, "format": "table"}));
    assert!(cmp["score_delta"].as_f64().unwrap() > 10.0 && cmp["conditions"][0]["condition"] == "haze");
    assert_eq!(cmp["conditions"][0]["match_kind"], "candidate_only");

    let md_path = t.join("compare.md");
    let md_spec = format!("compare {bench_id} {base_id} {cand_id} --format md --out @compare.md");
    assert_match(
        &d.one(&md_spec),
        json!({"format": "markdown", "output_path": folo_api::json::path(&md_path)}),
    );
    let md_text = std::fs::read_to_string(&md_path).unwrap();
    assert!(md_text.contains("# Benchmark Comparison:") && md_text.contains("| Overall score |"));
    d.exists(&md_spec);

    let csv = d.text(&format!("compare {bench_id} {base_id} {cand_id} --format csv"));
    assert!(csv.starts_with("section,metric,status,baseline,candidate,delta,unit,notes\n"));
    assert!(csv.contains("condition,haze,candidate_only"));

    assert_eq!(
        d.one(&format!("compare {bench_id} {base_id} {cand_id} --fail-on-regression"))["regression"],
        false
    );
    let (fc, fr, _) =
        d.run(&format!("compare {bench_id} {cand_id} {base_id} --fail-on-regression --min-delta -1.0"));
    assert!(
        fc == 1 && fr[0]["regression"] == true && fr.last().unwrap()["error"]["code"] == "bench_entry_failed"
    );
    let ok_reg =
        d.one(&format!("compare {bench_id} {cand_id} {base_id} --fail-on-regression --min-delta -100.0"));
    assert_eq!(ok_reg["regression"], false);
    d.err(3, "bench_entry_not_found", &format!("compare {bench_id} {base_id} be_nope"));

    let (served, _) = serve(&t, "");
    let srv_cmp = bench(&t, &format!("--server {}", served.url))
        .one(&format!("compare {bench_id} {base_id} {cand_id}"));
    assert_match(&srv_cmp, json!({"score_delta": cmp["score_delta"], "conditions": cmp["conditions"]}));
}
