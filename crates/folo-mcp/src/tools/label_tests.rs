//! The labeling tools end to end with a scripted agent: in process on a real store, and through a `folo serve` on
//! loopback (proxy mode, and as an older server without the image filters and revisions), with the same calls;
//! plus revisions against a run, `--confine` and argument checks.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use folo_api::{LabelAgent, LabelAgentId, LabelEffort, LabelModel, LabelUsage};
use folo_server::label::{Agent, AgentError, AgentReply, AgentRequest};
use folo_server::{RealStore, Store};
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::tests::harness::{
    LoopbackServer, call_code as code, call_err as err, call_ok as ok, call_raw, json_merge,
    proxy_mcp_features, proxy_mcp_with, real_mcp, write_rgb,
};
use crate::errors::Error;
use crate::proxy::HttpStore;
use crate::server::FoloMcp;

fn box_reply(n: usize, box_json: Value, usage: LabelUsage) -> AgentReply {
    let images: Vec<Value> = (1..=n).map(|i| json!({ "image": i, "boxes": [box_json] })).collect();
    AgentReply { text: json!({ "images": images }).to_string(), usage }
}

/// Scripted agent for MCP labeling tests supporting both Claude (with optional gate) and Antigravity.
struct Scripted {
    kind: LabelAgentId,
    calls: AtomicUsize,
    gate: Option<Mutex<mpsc::Receiver<()>>>,
}

impl Agent for Scripted {
    fn id(&self) -> LabelAgentId {
        self.kind
    }

    fn info(&self) -> LabelAgent {
        let is_agy = self.kind == LabelAgentId::Antigravity;
        LabelAgent {
            id: self.kind,
            name: if is_agy { "Antigravity" } else { "Claude Code" }.into(),
            available: true,
            version: Some(if is_agy { "1.5.13" } else { "1.0.0" }.into()),
            models: vec![if is_agy {
                LabelModel { id: "gemini-4-neon".into(), label: "Gemini 4 Neon".into(), fast: false }
            } else {
                LabelModel { id: "small".into(), label: "Small".into(), fast: false }
            }],
            default_model: (!is_agy).then(|| "small".into()),
            default_effort: if is_agy { LabelEffort::Low } else { LabelEffort::Medium },
            fast: false,
            hint: None,
        }
    }

    fn default_batch(&self) -> usize {
        if self.kind == LabelAgentId::Antigravity { 8 } else { 2 }
    }

    fn label(&self, req: &AgentRequest<'_>) -> Result<AgentReply, AgentError> {
        if let Some(gate) = &self.gate {
            let _ = gate.lock().unwrap().recv_timeout(Duration::from_secs(20));
        }
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.kind == LabelAgentId::Antigravity {
            if req.prompt.contains("auth-fail") {
                return Err(AgentError::failed("Authentication required"));
            }
            let usage = LabelUsage {
                calls: 1,
                input_tokens: 600,
                cached_input_tokens: 120,
                output_tokens: 40,
                cost_usd: None,
            };
            return Ok(box_reply(req.images.len(), json!(["car", 16, 4.8, 48, 28.8]), usage));
        }
        let b = if req.prompt.contains("wide") {
            json!(["car", 0, 0, 64, 48])
        } else {
            json!(["car", 16, 4.8, 48, 28.8])
        };
        let usage = LabelUsage { calls: 1, input_tokens: 600, output_tokens: 20, ..LabelUsage::default() };
        Ok(box_reply(req.images.len(), b, usage))
    }

    fn hint(&self, message: &str) -> Option<String> {
        (self.kind == LabelAgentId::Antigravity && message.contains("Authentication required")).then(|| {
            "run `agy` (or `agy acp --login`) in a terminal on the server's machine to sign in, then start again"
                .into()
        })
    }
}

fn store_with(home: &Path, kind: LabelAgentId, gate: Option<mpsc::Receiver<()>>) -> Arc<RealStore> {
    let agent = Arc::new(Scripted { kind, calls: AtomicUsize::new(0), gate: gate.map(Mutex::new) });
    Arc::new(RealStore::open(home.to_path_buf()).label_agents(vec![agent]))
}

fn images(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    for n in 0..5u8 {
        write_rgb(&dir.join(format!("{n}.png")), 64, 48, [n * 40, 120, 200]);
    }
}

/// Sets up a `TestDir`, 5 test PNGs under `photos/`, a `RealStore` with `Scripted`, and an embedded `FoloMcp`.
fn setup_with(
    tag: &str,
    kind: LabelAgentId,
    gate: Option<mpsc::Receiver<()>>,
) -> (TestDir, Arc<RealStore>, FoloMcp, String) {
    let home = TestDir::new(tag);
    images(&home.join("photos"));
    let store = store_with(home.path(), kind, gate);
    let s = real_mcp(&store, home.path(), false);
    let photos = folo_api::json::path(home.join("photos"));
    (home, store, s, photos)
}

fn setup(tag: &str) -> (TestDir, Arc<RealStore>, FoloMcp, String) {
    setup_with(tag, LabelAgentId::Claude, None)
}

async fn call(s: &FoloMcp, tool: &str, args: Value) -> Result<(Value, String, Vec<Value>), Error> {
    let o = call_raw(s, tool, args).await?;
    let blocks = o.links.iter().map(|b| serde_json::to_value(b).unwrap()).collect();
    Ok((o.value, o.summary, blocks))
}

fn j(job: &str, extra: Value) -> Value {
    json_merge(json!({ "job_id": job }), extra)
}

async fn create_job(s: &FoloMcp, name: &str, classes: &[&str], paths: &[&str]) -> String {
    let r = ok(s, "create_label_job", json!({ "name": name, "classes": classes, "paths": paths })).await;
    r["job_id"].as_str().unwrap().to_string()
}

async fn revision(s: &FoloMcp, job: &str, image_id: &str) -> String {
    let v = ok(s, "view_label_image", j(job, json!({ "image_id": image_id }))).await;
    v["image"]["revision"].as_str().unwrap().to_string()
}

/// Polls `label_status` until the job is idle.
async fn wait_idle(s: &FoloMcp, job: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let st = ok(s, "label_status", json!({ "job_id": job })).await;
        if st["status"] == "idle" {
            return st;
        }
        assert!(Instant::now() < deadline, "the run never ended: {st}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The whole flow on `server`: a job from a folder, a run, review (view, edits, bulk review), and export.
async fn flow(s: &FoloMcp, folder: &Path) {
    let folder = folo_api::json::path(folder);
    let args = json!({ "name": "street", "classes": ["car", "person"], "paths": [folder] });
    let made = ok(s, "create_label_job", args).await;
    let job = made["job_id"].as_str().unwrap().to_string();
    assert_eq!((&made["images"], &made["added"], &made["skipped"]), (&json!(5), &json!(5), &json!(0)));
    let again = ok(s, "create_label_job", j(&job, json!({ "paths": [folder] }))).await;
    assert_eq!((&again["added"], &again["skipped"]), (&json!(0), &json!(5)));
    assert_eq!(again["skipped_first"].as_array().unwrap().len(), 5);
    let bad = j(&job, json!({ "name": "x", "paths": [folder] }));
    assert_eq!(code(s, "create_label_job", bad).await, "invalid_arguments");

    // Ask about two images first, then the rest.
    let a = j(&job, json!({ "agent": "claude", "image_ids": ["1", "2"] }));
    assert_eq!(ok(s, "start_labeling", a).await, json!({ "job_id": job, "total": 2, "model": "small" }));
    wait_idle(s, &job).await;
    ok(s, "start_labeling", j(&job, json!({ "agent": "claude", "note": "cars only" }))).await;
    let st = wait_idle(s, &job).await;
    assert_eq!(
        (&st["counts"]["labeled"], &st["reviewed"], &st["run"]["outcome"]),
        (&json!(5), &json!(0), &json!("completed"))
    );
    assert_eq!((&st["calls"], &st["input_tokens"]), (&json!(3), &json!(1800)));
    assert!(st["run"].get("error").is_none() && st["run"].get("started").is_none());
    assert!(st["log"].as_array().unwrap().len() <= 5);
    let e = err(s, "start_labeling", j(&job, json!({ "agent": "claude" }))).await;
    assert!(e.body.code == "invalid_arguments" && e.body.hint.as_deref().unwrap().contains("scope: \"all\""));

    let p = ok(s, "list_label_images", j(&job, json!({ "reviewed": false, "limit": 2 }))).await;
    assert_eq!(
        (&p["total"], p["items"].as_array().unwrap().len(), &p["next_cursor"]),
        (&json!(5), 2, &json!("o2"))
    );
    assert!(p["items"][0].get("boxes").is_none(), "boxes only when asked");
    let p = ok(s, "list_label_images", j(&job, json!({ "include_boxes": true, "cursor": "o4" }))).await;
    assert_eq!(
        (&p["items"][0]["size"], &p["items"][0]["boxes"]),
        (&json!([64, 48]), &json!([[0, 16, 5, 48, 29]]))
    );

    // The next image to review, as a JPEG with its boxes drawn, and the box list as text.
    let (v, text, blocks) = call(s, "view_label_image", json!({ "job_id": job })).await.unwrap();
    assert_eq!(
        (&v["image"]["id"], &v["to_review"], &v["classes"]),
        (&json!("1"), &json!(5), &json!(["car", "person"]))
    );
    assert_eq!((&v["image"]["size"], &v["image"]["num_boxes"]), (&json!([64, 48]), &json!(1)));
    let rev = v["image"]["revision"].as_str().unwrap().to_string();
    assert_eq!(p["items"][0]["revision"].as_str().unwrap().split('-').next(), Some("1"));
    for want in ["View 64x48 px", "1 car 16,5,48,29", "Classes: 0 car, 1 person", rev.as_str()] {
        assert!(text.contains(want), "{want}: {text}");
    }
    assert_eq!(
        (blocks.len(), &blocks[0]["type"], &blocks[0]["mimeType"]),
        (1, &json!("image"), &json!("image/jpeg"))
    );
    let b64 = blocks[0]["data"].as_str().unwrap();
    let jpeg = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64).unwrap();
    let img = image::load_from_memory(&jpeg).unwrap();
    assert_eq!((img.width(), img.height()), (64, 48));

    // Corrections by number, on the revision seen, keep the other boxes' pixels.
    let img1 = |extra: Value| j(&job, json_merge(json!({ "image_id": "1" }), extra));
    let edit =
        img1(json!({ "expect": rev, "size": [32, 24], "relabel": [[1, 1]], "add": [[0, 0, 0, 16, 12]] }));
    let fixed = ok(s, "set_label_boxes", edit.clone()).await;
    assert_eq!(fixed["boxes"], json!([[1, 8, 2, 24, 14], [0, 0, 0, 16, 12]]));
    assert_eq!((&fixed["source"], &fixed["reviewed"]), (&json!("manual"), &json!(true)));
    assert_eq!(code(s, "set_label_boxes", edit).await, "label_boxes_changed");
    let rev = fixed["revision"].as_str().unwrap().to_string();
    assert_ne!(rev, revision(s, &job, "2").await);

    let shown = ok(s, "view_label_image", img1(json!({}))).await;
    let same =
        img1(json!({ "expect": rev, "size": shown["image"]["size"], "boxes": shown["image"]["boxes"] }));
    assert_eq!(ok(s, "set_label_boxes", same).await["revision"], rev);
    let fixed = ok(s, "set_label_boxes", img1(json!({ "expect": rev, "remove": [2] }))).await;
    assert_eq!(fixed["boxes"], json!([[1, 16, 5, 48, 29]]));
    let rev = fixed["revision"].as_str().unwrap().to_string();
    for (args, want) in [
        (img1(json!({})), "invalid_arguments"),
        (img1(json!({ "boxes": [], "remove": [1], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "remove": [1] })), "invalid_arguments"),
        (img1(json!({ "remove": [9], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "relabel": [[1, 0]], "remove": [1], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "relabel": [[1, 0], [1, 1]], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "relabel": [[1, 5]], "expect": rev })), "invalid_arguments"),
        (
            img1(json!({ "boxes": [[0, 60, 0, 50, 10]], "size": [64, 48], "expect": rev })),
            "invalid_arguments",
        ),
        (img1(json!({ "boxes": [[0, 0, 0, 65, 10]], "size": [64, 48], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "boxes": [[7, 0, 0, 50, 10]], "size": [64, 48], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "boxes": [], "size": [32, 30], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "boxes": [] })), "invalid_arguments"),
        (img1(json!({ "boxes": [[0, 0, 0, 9, 9]], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "add": [[0, 0, 0, 9, 9]], "expect": rev })), "invalid_arguments"),
        (img1(json!({ "remove": [1], "expect": "1-00000000" })), "label_boxes_changed"),
        (j(&job, json!({ "image_id": "99", "boxes": [], "expect": rev })), "image_not_found"),
        (j(&job, json!({ "image_id": "1,2", "boxes": [], "expect": rev })), "invalid_arguments"),
    ] {
        assert_eq!(code(s, "set_label_boxes", args.clone()).await, want, "{args}");
    }
    let add1 = img1(json!({ "add": [[0, 0, 0, 9, 9]], "expect": rev, "size": [64, 48] }));
    let rev = ok(s, "set_label_boxes", add1).await["revision"].as_str().unwrap().to_string();

    // Two boxes that differ but look the same in a 32 x 24 view: ambiguous single copy refused, both kept.
    let add2 =
        img1(json!({ "expect": rev, "size": [64, 48], "add": [[0, 0, 0, 16, 12], [0, 0, 0, 15, 12]] }));
    let rev = ok(s, "set_label_boxes", add2).await["revision"].as_str().unwrap().to_string();
    let mut boxes = json!([[1, 8, 2, 24, 14], [0, 0, 0, 5, 5], [0, 0, 0, 8, 6]]);
    let e = err(s, "set_label_boxes", img1(json!({ "expect": rev, "size": [32, 24], "boxes": boxes }))).await;
    assert!(e.body.code == "invalid_arguments" && e.body.message.contains("`remove`"), "{e:?}");
    boxes.as_array_mut().unwrap().push(json!([0, 0, 0, 8, 6]));
    let kept =
        ok(s, "set_label_boxes", img1(json!({ "expect": rev, "size": [32, 24], "boxes": boxes }))).await;
    assert_eq!((kept["revision"].as_str(), kept["num_boxes"].as_u64()), (Some(rev.as_str()), Some(4)));

    // Review the rest; stale revision & missing image reported per-item, stray expect rejected upfront.
    let rev_req =
        j(&job, json!({ "image_ids": ["2", "3", "4", "5", "77"], "expect": { "2": "1-00000000" } }));
    let r = ok(s, "review_label_images", rev_req).await;
    assert_eq!((&r["updated"], &r["failed_total"], &r["to_review"]), (&json!(3), &json!(2), &json!(1)));
    assert_eq!(
        (&r["failed"][0]["id"], &r["failed"][0]["code"], &r["failed"][1]["code"]),
        (&json!("2"), &json!("label_boxes_changed"), &json!("image_not_found"))
    );
    let rev2 = revision(s, &job, "2").await;
    let stray = j(&job, json!({ "image_ids": ["2"], "expect": { "3": rev2 } }));
    assert_eq!(code(s, "review_label_images", stray).await, "invalid_arguments");
    let r =
        ok(s, "review_label_images", j(&job, json!({ "image_ids": ["2"], "expect": { "2": rev2 } }))).await;
    assert_eq!((&r["updated"], &r["to_review"]), (&json!(1), &json!(0)));
    assert!(r.get("failed").is_none() && r.get("failed_total").is_none(), "{r}");
    let (v, text, blocks) = call(s, "view_label_image", json!({ "job_id": job })).await.unwrap();
    assert!(v["image"].is_null() && blocks.is_empty() && text.contains("nothing left to review"), "{text}");
    let st = ok(s, "label_status", j(&job, json!({ "log_lines": 0 }))).await;
    assert_eq!((&st["reviewed"], st["log"].as_array().unwrap().len()), (&json!(5), 0));

    let ds = ok(s, "export_label_dataset", j(&job, json!({ "val_fraction": 0.2 }))).await;
    assert_eq!((&ds["train"], &ds["val"]), (&json!(4), &json!(1)));
    assert_eq!(ok(s, "list_label_jobs", json!({})).await["items"][0]["dataset_id"], ds["dataset_id"]);
    let stopped = err(s, "stop_labeling", json!({ "job_id": job })).await;
    assert!(
        stopped.body.code == "label_job_not_active" && stopped.body.hint.unwrap().contains("label_status")
    );

    let e = err(s, "label_status", json!({ "job_id": "lb_nope" })).await;
    assert!(e.body.code == "label_job_not_found" && e.body.hint.unwrap().contains("list_label_jobs"));
    assert_eq!(code(s, "view_label_image", j(&job, json!({ "size": 99 }))).await, "invalid_arguments");
    assert_eq!(code(s, "view_label_image", j(&job, json!({ "from": 0 }))).await, "invalid_arguments");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn labeling_in_process() {
    let (home, store, s, _) = setup("mcp-label");
    flow(&s, &home.join("photos")).await;
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn labeling_through_a_server() {
    let home = TestDir::new("mcp-label-proxy");
    images(&home.join("photos"));
    let store = store_with(&home.join("server"), LabelAgentId::Claude, None);
    let srv = LoopbackServer::start(store.clone()).await;
    let http = Arc::new(HttpStore::new(&srv.url, None));
    let warm = http.clone();
    assert!(
        tokio::task::spawn_blocking(move || warm.has_feature(folo_api::FEATURE_LABEL_REVISIONS))
            .await
            .unwrap()
            .unwrap()
    );
    let client = home.join("client");
    let s = proxy_mcp_with(http.clone(), &client, false);
    flow(&s, &home.join("photos")).await;
    let rel = json!({ "name": "x", "classes": ["car"], "paths": ["photos"] });
    assert_eq!(code(&s, "create_label_job", rel).await, "invalid_arguments");

    // Server without image filters and revisions: same answers via fallback.
    let o = proxy_mcp_features(&srv.url, &client, false, &[]);
    let job = ok(&s, "list_label_jobs", json!({})).await["items"][0]["id"].as_str().unwrap().to_string();
    for (tool, args) in [
        ("label_status", j(&job, json!({ "log_lines": 0 }))),
        ("list_label_images", j(&job, json!({ "status": "labeled", "reviewed": true, "limit": 2 }))),
        ("list_label_images", j(&job, json!({ "reviewed": true, "cursor": "o3" }))),
        ("view_label_image", j(&job, json!({ "image_id": "2" }))),
        ("view_label_image", j(&job, json!({ "image_id": "5" }))),
    ] {
        assert_eq!(ok(&o, tool, args.clone()).await, ok(&s, tool, args).await, "{tool}");
    }
    assert_eq!(code(&o, "view_label_image", j(&job, json!({ "image_id": "nope" }))).await, "image_not_found");
    let rev = revision(&o, &job, "3").await;
    let undo = j(&job, json!({ "image_ids": ["3", "4", "77"], "reviewed": false, "expect": { "4": "0-0" } }));
    let r = ok(&o, "review_label_images", undo).await;
    assert_eq!((&r["updated"], &r["failed_total"], &r["to_review"]), (&json!(1), &json!(2), &json!(1)));
    let redo = j(&job, json!({ "image_ids": ["3"], "expect": { "3": rev } }));
    assert_eq!(ok(&o, "review_label_images", redo).await["to_review"], 0);
    let bad_edit = j(&job, json!({ "image_id": "3", "expect": "0-0", "remove": [1] }));
    assert_eq!(code(&o, "set_label_boxes", bad_edit).await, "label_boxes_changed");

    // With --confine through a server, nothing that has the server read image files.
    let c = proxy_mcp_with(http, &client, true);
    let photos = folo_api::json::path(home.join("photos"));
    for (tool, args) in [
        ("create_label_job", json!({ "name": "x", "classes": ["car"], "paths": [photos] })),
        ("create_label_job", j(&job, json!({ "paths": [photos] }))),
        ("start_labeling", j(&job, json!({ "agent": "claude", "scope": "all" }))),
        ("view_label_image", json!({ "job_id": job })),
        ("export_label_dataset", json!({ "job_id": job })),
    ] {
        assert_eq!(code(&c, tool, args.clone()).await, "not_supported", "{tool} {args}");
    }
    assert_eq!(ok(&c, "create_label_job", json!({ "name": "later", "classes": ["car"] })).await["images"], 0);
    let e =
        err(&s, "create_label_job", json!({ "name": "x", "classes": ["car"], "paths": [r"\photos"] })).await;
    assert!(e.body.code == "invalid_arguments" && e.body.message.contains("drive"), "{e:?}");
    let e =
        err(&s, "start_labeling", j(&job, json!({ "agent": "claude", "scope": "all", "fast": true }))).await;
    assert!(e.body.code == "invalid_arguments" && e.body.message.contains("no Fast tier"), "{e:?}");
    assert_eq!(ok(&c, "label_status", json!({ "job_id": job })).await["reviewed"], 5);
    srv.shutdown().await;
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn edits_on_an_old_revision_are_refused() {
    let (go, gate) = mpsc::channel();
    let (_home, store, s, photos) = setup_with("mcp-label-race", LabelAgentId::Claude, Some(gate));
    let job = create_job(&s, "x", &["car"], &[&photos]).await;
    ok(&s, "start_labeling", j(&job, json!({ "agent": "claude", "image_ids": ["1"] }))).await;
    go.send(()).unwrap();
    wait_idle(&s, &job).await;
    let seen = revision(&s, &job, "1").await;

    let again = j(&job, json!({ "agent": "claude", "scope": "all", "image_ids": ["1"], "note": "wide" }));
    ok(&s, "start_labeling", again).await;
    let deadline = Instant::now() + Duration::from_secs(20);
    while ok(&s, "list_label_images", j(&job, json!({ "status": "labeling" }))).await["total"] != 1 {
        assert!(Instant::now() < deadline, "the image never reached the agent");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let edit = j(&job, json!({ "image_id": "1", "expect": seen, "remove": [1] }));
    let busy = err(&s, "set_label_boxes", edit.clone()).await;
    assert!(busy.body.code == "label_job_active" && busy.body.hint.unwrap().contains("stop_labeling"));
    go.send(()).unwrap();
    wait_idle(&s, &job).await;

    assert_eq!(code(&s, "set_label_boxes", edit).await, "label_boxes_changed");
    let r =
        ok(&s, "review_label_images", j(&job, json!({ "image_ids": ["1"], "expect": { "1": seen } }))).await;
    assert_eq!((&r["updated"], &r["failed"][0]["code"]), (&json!(0), &json!("label_boxes_changed")));
    let now = revision(&s, &job, "1").await;
    assert_ne!(now, seen);
    let view = ok(&s, "view_label_image", j(&job, json!({ "image_id": "1" }))).await;
    assert_eq!(view["image"]["boxes"], json!([[0, 0, 0, 64, 48]]));
    let clear = j(&job, json!({ "image_id": "1", "expect": now, "remove": [1] }));
    assert_eq!(ok(&s, "set_label_boxes", clear).await["num_boxes"], 0);
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn confine_keeps_labeling_inside_the_data_dir() {
    let home = TestDir::new("mcp-label-confine");
    let data = home.join("data");
    images(&data.join("photos"));
    images(&home.join("outside"));
    let store = store_with(&data, LabelAgentId::Claude, None);
    let open = real_mcp(&store, &data, false);
    let outside = folo_api::json::path(home.join("outside"));
    let old = create_job(&open, "old", &["car"], &[&outside]).await;

    let s = real_mcp(&store, &data, true);
    for p in [&outside, "../outside/0.png"] {
        let req = json!({ "name": "x", "classes": ["car"], "paths": [p] });
        assert_eq!(code(&s, "create_label_job", req).await, "path_outside_data_dir");
    }
    let made =
        ok(&s, "create_label_job", json!({ "name": "in", "classes": ["car"], "paths": ["photos"] })).await;
    assert_eq!(made["images"], 5);
    let jobs = ok(&s, "list_label_jobs", json!({})).await;
    assert_eq!((&jobs["total"], &jobs["items"][0]["id"]), (&json!(1), &made["job_id"]));
    for (tool, args) in [
        ("start_labeling", j(&old, json!({ "agent": "claude" }))),
        ("export_label_dataset", json!({ "job_id": old })),
        ("view_label_image", j(&old, json!({ "image_id": "1" }))),
        ("list_label_images", json!({ "job_id": old })),
        ("set_label_boxes", j(&old, json!({ "image_id": "1", "boxes": [], "expect": "0-811c9dc5" }))),
        ("review_label_images", j(&old, json!({ "image_ids": ["1"] }))),
    ] {
        assert_eq!(code(&s, tool, args).await, "path_outside_data_dir", "{tool}");
    }
    let inside = made["job_id"].as_str().unwrap().to_string();
    ok(&s, "list_label_images", json!({ "job_id": inside })).await;
    store.labeler().unwrap().delete_image(&inside, "1").unwrap();
    let swap = j(&inside, json!({ "paths": [format!("{outside}/0.png")] }));
    assert_eq!(ok(&open, "create_label_job", swap).await["images"], 5);
    assert_eq!(code(&s, "list_label_images", json!({ "job_id": inside })).await, "path_outside_data_dir");
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_finished_run_is_reported_as_seen() {
    let (_home, store, s, photos) = setup("mcp-label-seen");
    let job = create_job(&s, "x", &["car"], &[&photos]).await;
    ok(&s, "start_labeling", j(&job, json!({ "agent": "claude", "image_ids": ["1"] }))).await;
    wait_idle(&s, &job).await;
    let labels = crate::label::Labels::Store(store.clone());
    let seen = labels.job(&job).unwrap();
    let first = seen.run.clone().unwrap();
    let record = |st: crate::types::LabelStatusResult| serde_json::to_value(st).unwrap();
    let same = record(labels.status_of(seen.clone(), 5));
    assert!(same["reviewed"] == 0 && !same["log"].as_array().unwrap().is_empty(), "{same}");

    ok(&s, "start_labeling", j(&job, json!({ "agent": "claude", "image_ids": ["2"] }))).await;
    wait_idle(&s, &job).await;
    for lines in [5, 0] {
        let st = record(labels.status_of(seen.clone(), lines));
        assert!(st.get("log").is_none() && st.get("reviewed").is_none() && st["run"]["total"] == first.total);
    }
    labels.delete(&job).unwrap();
    let st = record(labels.status_of(seen, 5));
    assert!(st.get("log").is_none() && st.get("reviewed").is_none() && st["run"]["outcome"] == "completed");
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_views_size_is_taken_back() {
    let home = TestDir::new("mcp-label-portrait");
    let dir = home.join("tall");
    std::fs::create_dir_all(&dir).unwrap();
    write_rgb(&dir.join("tall.png"), 100, 4000, [90, 90, 90]);
    write_rgb(&dir.join("wide.png"), 5000, 3, [90, 90, 90]);
    let store = store_with(home.path(), LabelAgentId::Claude, None);
    let s = real_mcp(&store, home.path(), false);
    let job = create_job(&s, "x", &["car"], &[&folo_api::json::path(&dir)]).await;
    let mut tall = None;
    for image in ["1", "2"] {
        let v =
            &ok(&s, "view_label_image", j(&job, json!({ "image_id": image, "size": 256 }))).await["image"];
        let is_tall = v["file"].as_str().unwrap().contains("tall");
        let [w, h] = if is_tall { [6, 256] } else { [256, 1] };
        assert_eq!(v["size"], json!([w, h]));
        let edit = j(
            &job,
            json!({ "image_id": image, "expect": v["revision"], "size": v["size"], "add": [[0, 0, 0, w, h]] }),
        );
        let saved = ok(&s, "set_label_boxes", edit).await;
        assert_eq!(saved["boxes"], json!([[0, 0, 0, w, h]]));
        if is_tall {
            tall = Some((image, saved["revision"].clone()));
        }
    }
    let (image, rev) = tall.unwrap();
    let off = j(&job, json!({ "image_id": image, "expect": rev, "size": [7, 256], "remove": [1] }));
    assert_eq!(code(&s, "set_label_boxes", off).await, "invalid_arguments");
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_missing_path_leaves_no_empty_job() {
    let (home, store, s, photos) = setup("mcp-label-missing");
    let missing = folo_api::json::path(home.join("nope"));
    let req = json!({ "name": "x", "classes": ["car"], "paths": [missing] });
    assert_eq!(code(&s, "create_label_job", req).await, "path_not_found");
    assert_eq!(ok(&s, "list_label_jobs", json!({})).await["total"], 0);
    let e =
        err(&s, "create_label_job", json!({ "name": "x", "classes": ["car"], "paths": [photos, missing] }))
            .await;
    let hint = e.body.hint.unwrap();
    assert!(
        e.body.code == "path_not_found"
            && hint.contains("create_label_job with job_id")
            && !hint.contains("  ")
    );
    assert_eq!(ok(&s, "list_label_jobs", json!({})).await["items"][0]["counts"]["images"], 5);
    assert_eq!(
        code(&s, "create_label_job", json!({ "name": "x", "paths": [photos] })).await,
        "invalid_arguments"
    );
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_label_images_handles_max_cursor_without_overflow() {
    let (_home, store, s, photos) = setup("mcp-label-cursor");
    let job = create_job(&s, "x", &["car"], &[&photos]).await;

    let (mid, mid_summary, _) =
        call(&s, "list_label_images", j(&job, json!({ "cursor": "o2", "limit": 2 }))).await.unwrap();
    assert_eq!(
        (mid["items"].as_array().unwrap().len(), &mid["total"], &mid["next_cursor"]),
        (2, &json!(5), &json!("o4"))
    );
    assert_eq!(mid_summary, "2 of 5 images (from 3)");

    let (page, summary, _) =
        call(&s, "list_label_images", j(&job, json!({ "cursor": format!("o{}", u64::MAX) }))).await.unwrap();
    assert_eq!(
        (&page["items"], &page["total"], page["next_cursor"].is_null()),
        (&json!([]), &json!(5), true)
    );
    assert_eq!(summary, "0 of 5 images");
    store.shutdown();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn antigravity_agent_labels_and_rejects_fast() {
    let (_home, store, s, photos) = setup_with("mcp-label-agy", LabelAgentId::Antigravity, None);
    let job = create_job(&s, "street", &["car"], &[&photos]).await;

    let fast = j(&job, json!({ "agent": "antigravity", "fast": true }));
    assert_eq!(code(&s, "start_labeling", fast).await, "invalid_arguments");
    let a = j(&job, json!({ "agent": "antigravity", "model": "gemini-4-neon", "image_ids": ["1"] }));
    assert_eq!(
        ok(&s, "start_labeling", a).await,
        json!({ "job_id": job, "total": 1, "model": "gemini-4-neon" })
    );
    let st = wait_idle(&s, &job).await;
    assert_eq!(
        (
            &st["counts"]["labeled"],
            &st["run"]["agent"],
            &st["run"]["model"],
            &st["run"]["effort"],
            &st["run"]["outcome"]
        ),
        (&json!(1), &json!("antigravity"), &json!("gemini-4-neon"), &json!("low"), &json!("completed"))
    );
    assert!(st["run"].get("error").is_none() && st["run"].get("hint").is_none());
    assert_eq!(
        (&st["calls"], &st["input_tokens"], &st["output_tokens"]),
        (&json!(1), &json!(600), &json!(40))
    );

    let fail_req = j(&job, json!({ "agent": "antigravity", "image_ids": ["2"], "note": "auth-fail" }));
    ok(&s, "start_labeling", fail_req).await;
    let failed = wait_idle(&s, &job).await;
    assert_eq!(
        (&failed["run"]["outcome"], &failed["run"]["error"]),
        (&json!("failed"), &json!("Authentication required"))
    );
    assert!(failed["run"]["hint"].as_str().unwrap().contains("agy acp --login"));

    let params = rmcp::model::GetPromptRequestParams::new("label_folder")
        .with_arguments(json!({ "folder_path": photos, "classes": "car" }).as_object().unwrap().clone());
    let msg = serde_json::to_string(&crate::prompts::get(&s.inner, params).await.unwrap()).unwrap();
    assert!(msg.contains("`claude`") && msg.contains("`codex`") && msg.contains("`antigravity`"), "{msg}");
    store.shutdown();
}

#[tokio::test]
async fn create_label_job_enforces_100_path_limit() {
    let dir = TestDir::new("mcp-label-path-limit");
    let store = Arc::new(RealStore::open(dir.to_path_buf()));
    let s = real_mcp(&store, dir.path(), false);
    let too_many: Vec<String> = (0..101).map(|i| format!("img_{i}.png")).collect();
    let e =
        err(&s, "create_label_job", json!({ "name": "big", "classes": ["car"], "paths": too_many })).await;
    assert!(e.body.code == "invalid_arguments" && e.body.message.contains("100"), "{e:?}");

    let job = create_job(&s, "ok", &["car"], &[]).await;
    let e = err(&s, "create_label_job", j(&job, json!({ "paths": too_many }))).await;
    assert!(e.body.code == "invalid_arguments" && e.body.message.contains("100"), "{e:?}");
    store.shutdown();
}
