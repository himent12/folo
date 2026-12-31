//! `predict` and `predict_batch` with models of every vision task. A scripted server stands in for the models, so that
//! each request it gets and each answer it gives is known.

use std::sync::{Arc, Mutex};

use base64::Engine as _;
use folo_api::PredictResponse;
use folo_server::store::FEATURE_TASK_PREDICT;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::results::{MAX_RESULT_BYTES, Output, json_len};
use crate::batch_cache::BatchCache;
use crate::server::FoloMcp;
use crate::test_support::{
    MockApi, Reply, api_err, assert_fields, assert_hint, call_err, call_ok, call_raw, health_json,
    json_merge, model_json, png_bytes, proxy_mcp, system_json, validate_output_schema, write_file,
};

/// The models of the server: their ids are their tasks.
const TASKS: [&str; 5] = ["detect", "segment", "pose", "obb", "classify"];

/// What the server answers for the model of `task`: two objects, or two classes.
fn answer(task: &str) -> Value {
    let of_task = match task {
        "segment" => json!({ "masks": [
            { "area": 30.0, "polygons": [[1.0, 2.0, 9.0, 2.0, 9.0, 8.0]] },
            { "area": 0.0, "polygons": [] },
        ] }),
        "pose" => {
            json!({ "keypoints": [[[3.0, 4.0, 0.75], [5.0, 6.0, 0.25]], [[7.0, 8.0, 0.5], [9.0, 9.5, 0.125]]] })
        }
        "obb" => {
            let corners = [[7.0, 6.0], [7.0, 4.0], [3.0, 4.0], [3.0, 6.0]];
            let turned =
                json!({ "cx": 5.0, "cy": 5.0, "w": 4.0, "h": 2.0, "angle": 0.0, "corners": corners });
            json!({ "obb": [turned, turned] })
        }
        "classify" => json!({ "boxes": [], "probs": [
            { "class": 1, "name": "square", "score": 0.875 },
            { "class": 0, "name": "circle", "score": 0.125 },
        ] }),
        _ => json!({}),
    };
    let common = json!({
        "model_id": task, "image": { "width": 32, "height": 16 },
        "boxes": [
            { "class": 0, "name": "circle", "score": 0.75, "x1": 1.0, "y1": 2.0, "x2": 9.0, "y2": 8.0 },
            { "class": 0, "name": "circle", "score": 0.5, "x1": 3.0, "y1": 4.0, "x2": 7.0, "y2": 6.0 },
        ],
        "timing": { "preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 1.0, "total_ms": 4.0 },
        "device": "cpu", "cold": true,
    });
    let common = if task == "detect" { common } else { json_merge(common, json!({ "task": task })) };
    json_merge(common, of_task)
}

/// A server with a model of each task, and the bodies of the predictions it was asked for.
struct Server {
    api: MockApi,
    asked: Arc<Mutex<Vec<String>>>,
    home: TestDir,
    mcp: FoloMcp,
}

impl Server {
    fn start(name: &str, features: &'static [&str], answer: impl Fn(&str) -> Value + Send + 'static) -> Self {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        let api = MockApi::raw(move |route, body, _| match route {
            "GET /api/health" => Reply::ok(health_json(false, features)),
            // Asked when the health response names no features, as that of a very old server.
            "GET /api/system" => Reply::ok(system_json(features)),
            "POST /api/predict" => {
                log.lock().unwrap().push(body.to_string());
                Reply::ok(answer(&field(body, "model_id").unwrap()).to_string())
            }
            _ => match route.strip_prefix("GET /api/models/").filter(|id| TASKS.contains(id)) {
                Some(task) => {
                    let mut model = model_json(task, "folo-n", None, 1000);
                    model["classes"] = json!(["circle", "square"]);
                    if task != "detect" {
                        model["task"] = json!(task);
                    }
                    Reply::ok(model.to_string())
                }
                None => {
                    let (status, body) = api_err("404 Not Found", "model_not_found", route);
                    Reply::json(status, body)
                }
            },
        });
        let home = TestDir::new(name);
        let mcp = proxy_mcp(&api.server.url, home.path(), false);
        Self { api, asked, home, mcp }
    }

    async fn predict(&self, model: &str, extra: Value) -> Output {
        let args = image_args(model, extra);
        call_raw(&self.mcp, "predict", args).await.unwrap_or_else(|e| panic!("{model}: {}", e.body.message))
    }

    /// The options in the last request for a prediction, besides the model and the image.
    fn last_options(&self) -> Value {
        let body = self.asked.lock().unwrap().last().unwrap().clone();
        let names = [
            "conf",
            "iou",
            "max_det",
            "classes",
            "agnostic_nms",
            "top_k",
            "mask_format",
            "mask_size",
            "mask_threshold",
        ];
        let found = names.into_iter().filter_map(|n| Some((n.to_string(), json!(field(&body, n)?))));
        Value::Object(found.collect())
    }
}

/// A field of a form.
fn field(body: &str, name: &str) -> Option<String> {
    let (_, rest) = body.split_once(&format!("name=\"{name}\"\r\n\r\n"))?;
    Some(rest.split_once("\r\n")?.0.to_string())
}

fn image_args(model: &str, extra: Value) -> Value {
    let image = base64::engine::general_purpose::STANDARD.encode(png_bytes(32, 16, [90, 90, 90]));
    json_merge(json!({ "model_id": model, "image_base64": image }), extra)
}

#[tokio::test]
async fn predict_returns_what_each_task_finds() {
    let s = Server::start("mcp-tasks", &[FEATURE_TASK_PREDICT], answer);
    for (task, says) in [
        ("detect", "2 boxes"),
        ("segment", "2 objects and their masks"),
        ("pose", "2 objects and their keypoints"),
        ("obb", "2 oriented boxes"),
        ("classify", "square (87.5 %)"),
    ] {
        let r = s.predict(task, json!({})).await;
        assert_eq!(r.value, answer(task), "the server's answer, nothing added or lost");
        validate_output_schema("predict", &r.value);
        assert_eq!(r.summary, format!("{says} on a 32x16 image in 4.0 ms (cpu)"));
        // Masks default to a form that fits a tool result.
        let sent = if task == "segment" {
            json!({ "mask_format": "polygons", "mask_size": "160" })
        } else {
            json!({})
        };
        assert_eq!(s.last_options(), sent, "{task}");
    }
}

#[tokio::test]
async fn options_reach_the_server_or_are_refused() {
    let s = Server::start("mcp-task-options", &[FEATURE_TASK_PREDICT], answer);
    for (task, extra, sent) in [
        (
            "segment",
            json!({ "mask_format": "rle", "mask_size": 64, "mask_threshold": 0.25, "classes": ["circle", 1] }),
            json!({ "mask_format": "rle", "mask_size": "64", "mask_threshold": "0.25", "classes": r#"["circle",1]"# }),
        ),
        (
            "detect",
            json!({ "agnostic_nms": true, "classes": [0] }),
            json!({ "agnostic_nms": "true", "classes": "[0]" }),
        ),
        ("obb", json!({ "conf": 0.5, "max_det": 7 }), json!({ "conf": "0.5", "max_det": "7" })),
        ("classify", json!({ "top_k": 2 }), json!({ "top_k": "2" })),
    ] {
        s.predict(task, extra).await;
        assert_eq!(s.last_options(), sent, "{task}");
    }

    let asked = s.asked.lock().unwrap().len();
    for (task, extra, about) in [
        ("detect", json!({ "top_k": 3 }), "top_k"),
        ("pose", json!({ "mask_size": 64 }), "mask_size"),
        ("classify", json!({ "conf": 0.5 }), "conf"),
        ("classify", json!({ "max_det": 5 }), "max_det"),
        ("obb", json!({ "preset": "fast" }), "preset"),
        ("segment", json!({ "tile": 640 }), "tile"),
        ("segment", json!({ "classes": ["dog"] }), "classes"),
        ("segment", json!({ "classes": [] }), "classes"),
        ("segment", json!({ "mask_threshold": 1.5 }), "mask_threshold"),
    ] {
        let batch = json_merge(json!({ "model_id": task, "paths": ["a.png"] }), extra.clone());
        let mut calls = vec![("predict", image_args(task, extra))];
        if about != "max_det" {
            calls.push(("predict_batch", batch));
        }
        for (tool, args) in calls {
            let e = call_err(&s.mcp, tool, args).await;
            assert_eq!(e.body.code, "invalid_arguments", "{tool}: {}", e.body.message);
            assert!(e.body.message.contains(&format!("`{about}`")), "{tool}: {}", e.body.message);
        }
    }
    let e = call_err(&s.mcp, "predict", image_args("segment", json!({ "classes": ["dog"] }))).await;
    assert_hint(&e, &["0 circle, 1 square"]);
    assert_eq!(s.asked.lock().unwrap().len(), asked, "refused before an image is sent");
}

#[tokio::test]
async fn each_box_keeps_its_result_when_a_server_ignores_max_det() {
    let s = Server::start("mcp-task-max-det", &[FEATURE_TASK_PREDICT], answer);
    for (task, field) in [("segment", "masks"), ("pose", "keypoints"), ("obb", "obb")] {
        let r = s.predict(task, json!({ "max_det": 1 })).await.value;
        let all = answer(task);
        assert_eq!((&r["boxes"], &r[field]), (&json!([all["boxes"][0]]), &json!([all[field][0]])), "{task}");
    }
}

#[tokio::test]
async fn an_older_server_is_asked_only_for_what_it_knows() {
    let s = Server::start("mcp-tasks-old", &[], answer);
    assert_eq!(s.predict("detect", json!({})).await.value, answer("detect"));
    let asked = s.api.requests();
    assert!(!asked.contains(&"GET /api/health".into()), "a plain request needs no feature: {asked:?}");
    for (task, extra) in [("detect", json!({ "classes": [0] })), ("segment", json!({}))] {
        let e = call_err(&s.mcp, "predict", image_args(task, extra)).await;
        assert_eq!(e.body.code, "not_implemented", "{}", e.body.message);
        assert_hint(&e, &["update folo serve"]);
    }
    assert_eq!(s.asked.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_batch_keeps_what_each_task_finds() {
    let s = Server::start("mcp-task-batch", &[FEATURE_TASK_PREDICT], answer);
    let paths = ["a.png", "b.png"].map(|n| s.home.join(n));
    for p in &paths {
        write_file(p, &png_bytes(32, 16, [90, 90, 90]));
    }
    for (task, counts, says) in [
        ("detect", json!({ "circle": 4 }), "2 images, 4 boxes"),
        ("segment", json!({ "circle": 4 }), "2 images, 4 boxes"),
        ("pose", json!({ "circle": 4 }), "2 images, 4 boxes"),
        ("obb", json!({ "circle": 4 }), "2 images, 4 boxes"),
        ("classify", json!({ "square": 2 }), "2 images classified"),
    ] {
        let r = call_raw(&s.mcp, "predict_batch", json!({ "model_id": task, "paths": paths })).await.unwrap();
        validate_output_schema("predict_batch", &r.value);
        assert!(r.summary.starts_with(says), "{}", r.summary);
        let want_task = (task != "detect").then(|| json!(task));
        assert_eq!((r.value.get("task"), &r.value["per_class_counts"]), (want_task.as_ref(), &counts));

        let id = r.value["batch_id"].as_str().unwrap();
        let batch = s.mcp.inner.batches.lock().unwrap().get(id).unwrap();
        let images = batch["images"].as_array().unwrap();
        assert_eq!(images.len(), 2);
        let mut want = answer(task);
        let fields = want.as_object_mut().unwrap();
        fields.retain(|name, _| !["model_id", "task", "device", "cold"].contains(&name.as_str()));
        for image in images {
            assert_fields(image, want.clone());
            assert_eq!(
                image.as_object().unwrap().len(),
                want.as_object().unwrap().len() + 1,
                "only `path` more"
            );
        }
    }
}

#[tokio::test]
async fn a_batch_stops_at_the_first_image_that_does_not_fit() {
    let s = Server::start("mcp-task-batch-size", &[FEATURE_TASK_PREDICT], |task| long_answer(task, 20, 100));
    let paths = ["a.png", "b.png", "c.png", "d.png", "e.png"].map(|n| s.home.join(n));
    for p in &paths {
        write_file(p, &png_bytes(32, 16, [90, 90, 90]));
    }
    let batch = |n: usize| json!({ "model_id": "segment", "paths": &paths[..n], "mask_format": "polygons" });
    call_ok(&s.mcp, "predict_batch", batch(1)).await;
    let two = 2 * s.mcp.inner.batches.lock().unwrap().total_bytes();
    *s.mcp.inner.batches.lock().unwrap() = BatchCache::with_limits(8, two);

    let asked = || s.asked.lock().unwrap().len();
    let before = asked();
    let e = call_err(&s.mcp, "predict_batch", batch(5)).await;
    assert_eq!(e.body.code, "payload_too_large");
    assert!(e.body.message.contains("at image 3 of 5"), "{}", e.body.message);
    assert_hint(&e, &["fewer images", "mask_size"]);
    assert_eq!(asked() - before, 3, "no more images after the first that does not fit");
    assert_eq!(s.mcp.inner.batches.lock().unwrap().len(), 0);

    call_ok(&s.mcp, "predict_batch", batch(2)).await;
    assert_eq!(s.mcp.inner.batches.lock().unwrap().len(), 1, "two fit");
}

/// `n` objects or classes, and for each of the objects an outline of `points` numbers.
fn long_answer(task: &str, n: usize, points: usize) -> Value {
    let one = answer(task);
    let repeat = |name: &str| Value::Array(vec![one[name][0].clone(); n]);
    let mut r = one.clone();
    for name in ["boxes", "keypoints", "obb", "probs"] {
        if r[name].as_array().is_some_and(|v| !v.is_empty()) {
            r[name] = repeat(name);
        }
    }
    if task == "segment" {
        r["masks"] = json!(vec![json!({ "area": 1.0, "polygons": [vec![1.5; points]] }); n]);
    }
    r
}

#[tokio::test]
async fn long_answers_lose_masks_first_and_then_the_least_certain() {
    // 100 masks of about 2 KB, 300 boxes of which each has about 100 bytes and more by the task, 1000 classes.
    let s = Server::start("mcp-long", &[FEATURE_TASK_PREDICT], |task| match task {
        "segment" => long_answer(task, 100, 500),
        "classify" => long_answer(task, 1000, 0),
        _ => long_answer(task, 300, 0),
    });
    let r = s.predict("segment", json!({})).await;
    let v: PredictResponse = serde_json::from_value(r.value.clone()).unwrap();
    assert_eq!(v.boxes.len(), 100, "every object is still told");
    assert!((5..30).contains(&v.masks.len()), "{} masks", v.masks.len());
    let left = 100 - v.masks.len();
    assert!(
        r.summary.contains(&format!("masks of the {left} lowest-scoring objects left out")),
        "{}",
        r.summary
    );

    for task in ["pose", "obb", "classify"] {
        let r = s.predict(task, json!({})).await;
        validate_output_schema("predict", &r.value);
        let v: PredictResponse = serde_json::from_value(r.value.clone()).unwrap();
        let (found, kept) = if task == "classify" { (1000, v.probs.len()) } else { (300, v.boxes.len()) };
        assert!(kept > 50 && kept < found, "{task}: {kept}");
        let per_box = [("pose", v.keypoints.len()), ("obb", v.obb.len())];
        assert!(per_box.iter().all(|(t, n)| *n == if *t == task { kept } else { 0 }), "{task}: {per_box:?}");
        let size = json_len(&r.value);
        assert!(size <= MAX_RESULT_BYTES && size > MAX_RESULT_BYTES - 1000, "{task}: {size} bytes");
        assert!(r.summary.contains(&format!("{} of {found} left out", found - kept)), "{}", r.summary);
        assert!(r.summary.chars().count() <= 300);
    }
    // A detector's answer is as before.
    let boxes = call_ok(&s.mcp, "predict", image_args("detect", json!({}))).await;
    assert_eq!(boxes, long_answer("detect", 300, 0));
}
