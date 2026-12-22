//! `folo bench` with `--json`: flags, JSON records, and exit codes in-process and through `folo serve`.

mod common;

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use common::{
    Served, argv, assert_match, folo_cmd_clean, json_lines, run_cmd_timeout, s as ps, save_tiny_model,
    spawn_serve, varr, vs as s, vstr,
};
use folo_test_support::TestDir;
use serde_json::{Value, json};

const DEADLINE: Duration = Duration::from_secs(120);
const PLAN: &str = r#"{"conditions":[{"condition":"haze","severities":[2]}]}"#;

fn folo() -> Command {
    let mut c = folo_cmd_clean();
    c.env("FOLO_GPU_ADAPTER", "folo-cli-tests-no-such-adapter");
    c
}

fn bench(args: &[&str], conn: &[&str]) -> (i32, Vec<Value>, String) {
    let mut c = folo();
    c.arg("bench").args(args).args(conn).arg("--json");
    let (code, stdout, stderr) = run_cmd_timeout(c, DEADLINE);
    (code, json_lines(&stdout), stderr)
}

fn ok(args: &[&str], conn: &[&str]) -> Value {
    let (code, mut records, err) = bench(args, conn);
    assert_eq!((code, records.len()), (0, 1), "{args:?}: {err} {records:?}");
    records.remove(0)
}

fn error(args: &[&str], conn: &[&str], exit: i32) -> Value {
    let (code, records, err) = bench(args, conn);
    assert_eq!(code, exit, "{args:?}: {err}");
    records.last().unwrap()["error"].clone()
}

fn fixture(dir: &Path, home: &Path) {
    let mut c = folo();
    c.args(argv(&["dataset", "synth", ps(dir)], "--images 20 --imgsz 64 --classes circle,square"));
    assert_eq!(run_cmd_timeout(c, DEADLINE).0, 0);
    save_tiny_model(&home.join("models/shapes.folo"), &["circle", "square"], Some(64), 1);
}

fn predictions(dir: &Path, name: &str, records: &[Value]) -> String {
    let path = dir.join(name);
    std::fs::write(&path, records.iter().map(Value::to_string).collect::<Vec<_>>().join("\n")).unwrap();
    ps(&path).to_string()
}

fn serve(home: &Path, extra: &[&str]) -> (Served, folo_client::Client) {
    let mut c = folo();
    c.args(["serve", "--port", "0", "--json", "--device", "cpu", "--data-dir", ps(home)]);
    c.args(extra).env("RUST_LOG", "warn");
    let served = spawn_serve(c, DEADLINE, false);
    let client = folo_client::Client::with_timeouts(&served.url, Duration::from_secs(5), DEADLINE);
    client.get::<Value>("/system").expect("folo serve answers /api/system");
    (served, client)
}

#[test]
fn bench_in_this_process() {
    let t = TestDir::new("cli-bench");
    let (home, shapes) = (t.join("home"), t.join("shapes"));
    fixture(&shapes, &home);
    let d = ["--data-dir", ps(&home)];

    let cat = ok(&["catalog"], &d);
    assert!(varr(&cat["conditions"]).iter().any(|c| c["id"] == "haze") && varr(&cat["axes"]).len() == 5);
    assert_eq!(ok(&["list"], &d)["benchmarks"], json!([]));

    let bad = r#"{"conditions":[{"condition":"glare","severities":[1]}]}"#;
    let e = error(&["create", "x", "--data", ps(&shapes), "--plan", bad], &d, 2);
    assert!(s(&e["code"]) == "usage" && s(&e["message"]).contains("glare"));
    let made = ok(&["create", "shapes", "--data", ps(&shapes), "--plan", PLAN], &d);
    let b = vstr(&made["id"]);
    assert!(made["images"] == 4 && made["plan"][0]["condition"] == "haze");

    let (code, events, err) = bench(&["run", &b, "--model", "shapes", "--device", "cpu"], &d);
    assert_eq!(code, 0, "{err}");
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
    assert_eq!(ok(&["status", &b, &e1], &d)["result"], *res);
    assert_eq!(error(&["stop", &b, &e1], &d, 1)["code"], "bench_entry_not_active");
    let e = error(&["run", &b, "--model", "circles"], &d, 3);
    assert!(e["code"] == "model_not_found" && s(&e["hint"]).contains("shapes"));

    let empty: Vec<Value> = (1..=4).map(|i| json!({"image": i.to_string(), "boxes": []})).collect();
    let file = predictions(&t, "empty.jsonl", &empty);
    assert_eq!(error(&["run", &b, "--predictions", &file], &d, 2)["code"], "usage");
    let r = ok(&["run", &b, "--predictions", &file, "--name", "nothing"], &d);
    assert_match(&r, json!({"status": "done", "result": {"partial": true}}));

    let unknown = predictions(&t, "unknown.jsonl", &[json!({"image": "99", "boxes": []})]);
    let e = error(&["run", &b, "--predictions", &unknown, "--name", "bad"], &d, 2);
    assert!(s(&e["message"]).contains("'99'"));
    let short = predictions(&t, "short.jsonl", &empty[..3]);
    let e = error(&["run", &b, "--predictions", &short, "--name", "short"], &d, 2);
    assert!(
        s(&e["message"]).contains("'4'")
            && s(&e["hint"]).contains("'short'")
            && s(&e["hint"]).contains("was removed")
    );

    let shown = ok(&["show", &b], &d);
    let board: Vec<&str> = varr(&shown["leaderboard"]).iter().map(|e| s(&e["name"])).collect();
    assert!(board.len() == 2 && board.contains(&"shapes") && board.contains(&"nothing"));
    assert_eq!(ok(&["delete", &b], &d)["deleted"], true);
    assert_eq!(error(&["show", &b], &d, 3)["code"], "bench_not_found");
}

#[test]
fn bench_through_a_folo_serve() {
    let t = TestDir::new("cli-bench-serve");
    let (home, shapes) = (t.join("home"), t.join("shapes"));
    fixture(&shapes, &home);
    let (served, client) = serve(&home, &[]);
    let (srv, d) = (["--server", served.url.as_str()], ["--data-dir", ps(&home)]);

    for (extra, exit, code) in [
        (&["--max-images", "0"][..], 2, "usage"),
        (&["--plan", r#"{"conditions":[{"condition":"haze","severities":[0]}]}"#], 2, "usage"),
        (&["--split", "test"], 1, "invalid_dataset"),
    ] {
        let a = [&["create", "invalid", "--data", ps(&shapes)][..], extra].concat();
        assert_eq!(error(&a, &srv, exit)["code"], code);
        assert!(varr(&client.get::<Value>("/datasets").unwrap()["datasets"]).is_empty());
    }

    let b = vstr(&ok(&["create", "shapes", "--data", ps(&shapes), "--plan", PLAN], &d)["id"]);
    let e = error(&["run", &b, "--model", "shapes", "--device", "cpu"], &srv, 2);
    assert!(s(&e["message"]).contains("--device"));
    let entry = vstr(&ok(&["run", &b, "--model", "shapes", "--max-images", "2"], &srv)["entry_id"]);
    let (code, events, err) = bench(&["status", &b, &entry, "--wait"], &srv);
    assert_eq!(code, 0, "{err}");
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
    let file = predictions(&t, "truth.jsonl", &records);
    let r = ok(&["run", &b, "--predictions", &file, "--name", "truth"], &srv);
    assert_eq!(r["result"]["accuracy"]["map50_95"].as_f64(), Some(1.0));
    let shown = ok(&["show", &b], &srv);
    let rows = varr(&shown["leaderboard"]);
    assert_eq!(rows[0]["name"], "truth");
    assert_eq!(rows[0]["images"], shown["images"]);
    let limited = rows.iter().find(|row| row["id"] == entry).unwrap();
    assert_match(limited, json!({"images": 2, "partial": true}));
}

#[test]
fn a_server_without_benchmarks_registers_nothing() {
    let t = TestDir::new("cli-bench-mock");
    let shapes = t.join("shapes");
    fixture(&shapes, &t.join("unused"));
    let (served, client) = serve(&t.join("home"), &["--mock"]);
    let before: Value = client.get("/datasets").unwrap();
    let e = error(&["create", "x", "--data", ps(&shapes)], &["--server", &served.url], 4);
    assert_eq!(e["code"], "not_implemented");
    assert_eq!(client.get::<Value>("/datasets").unwrap(), before);
}

#[test]
fn concurrent_bench_create_keeps_successful_source_registered() {
    let t = TestDir::new("cli-bench-concurrent");
    let (served, client) = serve(&t.join("home"), &[]);
    for round in 0..4 {
        let data = t.join(format!("data_{round}"));
        let mut synth = folo();
        synth.args(argv(&["dataset", "synth", ps(&data)], "--images 8 --imgsz 64 --val-frac 0.5 --seed 13"));
        assert_eq!(run_cmd_timeout(synth, DEADLINE).0, 0);
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let go = |name: String, split: &'static str, b: std::sync::Arc<std::sync::Barrier>| {
            let (data, url) = (data.clone(), served.url.clone());
            std::thread::spawn(move || {
                b.wait();
                let a = ["create", &name, "--data", ps(&data), "--split", split, "--plan", PLAN];
                bench(&a, &["--server", &url])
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
        let (bc, br, be) = bench(&["list"], &["--server", bad]);
        let e = &br.last().unwrap()["error"];
        assert!(bc == 2 && e["code"] == "usage");
        assert!(secret.is_none_or(|sec| !e.to_string().contains(sec) && !be.contains(sec)));

        let mut lbl = folo();
        lbl.args(["label", "jobs", "--server", bad, "--json"]);
        let (lc, lout, lerr) = run_cmd_timeout(lbl, DEADLINE);
        let le: Value = serde_json::from_str(lout.lines().last().unwrap()).unwrap();
        assert!(lc == 2 && le["error"]["code"] == "usage");
        assert!(secret.is_none_or(|sec| !lout.contains(sec) && !lerr.contains(sec)));

        let mut mcp = folo();
        mcp.args(["mcp", "--server", bad]);
        let (mc, mout, merr) = run_cmd_timeout(mcp, DEADLINE);
        assert!(mc == 2 && mout.is_empty() && merr.contains("--server"));
        assert!(secret.is_none_or(|sec| !merr.contains(sec)));
    }
}

#[test]
fn bench_create_generated_is_deterministic_and_runs_model() {
    let t = TestDir::new("cli-bench-generated");
    let home = t.join("home");
    save_tiny_model(&home.join("models/shapes.folo"), &["circle", "square"], Some(64), 2);
    let d = ["--data-dir", ps(&home)];

    assert_eq!(error(&["create", "bad-split", "--generated", "--split", "val"], &d, 2)["code"], "usage");
    let a = ["create", "bad-count", "--generated", "--images", "4", "--max-images", "6"];
    assert_eq!(error(&a, &d, 2)["code"], "usage");

    let common = "--images 4 --imgsz 64 --classes circle,square --seed 9";
    let b1 = ok(&argv(&["create", "synth-a", "--generated", "--plan", PLAN], common), &d);
    let b2 = ok(&argv(&["create", "synth-b", "--synthetic", "--plan", PLAN], common), &d);
    let exp = json!({"images": 4, "classes": ["circle", "square"], "source": {"dataset_id": "generated"}, "fingerprint": b2["fingerprint"]});
    assert_match(&b1, exp);

    let (code, events, err) = bench(&["run", s(&b1["id"]), "--model", "shapes", "--device", "cpu"], &d);
    assert_eq!(code, 0, "{err}");
    assert_match(&events[0], json!({"event": "started", "total": 8}));
    let fin = events.last().unwrap();
    assert!(fin["event"] == "finished" && fin["status"] == "done" && fin["result"]["score"].is_number());
}

#[test]
fn bench_compare_formats_out_and_regression_gate() {
    let t = TestDir::new("cli-bench-compare");
    let home = t.join("home");
    let d = ["--data-dir", ps(&home)];

    let fl = "--images 4 --imgsz 64 --classes circle,square --seed 5";
    let created = ok(&argv(&["create", "cmp-smoke", "--generated", "--plan", PLAN], fl), &d);
    let bench_id = s(&created["id"]);

    use folo_server::Store as _;
    let store = folo_server::RealStore::open(home.clone());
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
    let (base_p, cand_p) =
        (predictions(&t, "base.jsonl", &base_recs), predictions(&t, "cand.jsonl", &cand_recs));
    let base_id =
        vstr(&ok(&["run", bench_id, "--predictions", &base_p, "--name", "base-empty"], &d)["entry_id"]);
    let cand_id =
        vstr(&ok(&["run", bench_id, "--predictions", &cand_p, "--name", "cand-perfect"], &d)["entry_id"]);

    let cmp = ok(&["compare", bench_id, &base_id, &cand_id], &d);
    assert_match(&cmp, json!({"benchmark_id": bench_id, "format": "table"}));
    assert!(cmp["score_delta"].as_f64().unwrap() > 10.0 && cmp["conditions"][0]["condition"] == "haze");
    assert_eq!(cmp["conditions"][0]["match_kind"], "candidate_only");

    let md_path = t.join("compare.md");
    let md_args = ["compare", bench_id, &base_id, &cand_id, "--format", "md", "--out", ps(&md_path)];
    assert_match(
        &ok(&md_args, &d),
        json!({"format": "markdown", "output_path": folo_api::json::path(&md_path)}),
    );
    let md_text = std::fs::read_to_string(&md_path).unwrap();
    assert!(md_text.contains("# Benchmark Comparison:") && md_text.contains("| Overall score |"));
    assert_eq!(error(&md_args, &d, 1)["code"], "output_exists");

    let mut csv_cmd = folo();
    csv_cmd.args(["bench", "compare", bench_id, &base_id, &cand_id, "--format", "csv"]).args(d);
    let (code, stdout, stderr) = run_cmd_timeout(csv_cmd, DEADLINE);
    assert!(
        code == 0 && stdout.starts_with("section,metric,status,baseline,candidate,delta,unit,notes\n"),
        "{stderr}"
    );
    assert!(stdout.contains("condition,haze,candidate_only"));

    assert_eq!(
        ok(&["compare", bench_id, &base_id, &cand_id, "--fail-on-regression"], &d)["regression"],
        false
    );
    let (fc, fr, _) =
        bench(&["compare", bench_id, &cand_id, &base_id, "--fail-on-regression", "--min-delta", "-1.0"], &d);
    assert!(
        fc == 1 && fr[0]["regression"] == true && fr.last().unwrap()["error"]["code"] == "bench_entry_failed"
    );
    let ok_reg =
        ok(&["compare", bench_id, &cand_id, &base_id, "--fail-on-regression", "--min-delta", "-100.0"], &d);
    assert_eq!(ok_reg["regression"], false);
    assert_eq!(error(&["compare", bench_id, &base_id, "be_nope"], &d, 3)["code"], "bench_entry_not_found");

    let (served, _) = serve(&home, &[]);
    let srv_cmp = ok(&["compare", bench_id, &base_id, &cand_id], &["--server", &served.url]);
    assert_match(&srv_cmp, json!({"score_delta": cmp["score_delta"], "conditions": cmp["conditions"]}));
}
