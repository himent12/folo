//! Models of other vision tasks than detection: listed with what their files say, served as files, and refused by
//! everything that needs a detector.

use std::path::Path;

use axum::http::{StatusCode, header};
use folo_core::Tensor;
use folo_nn::io::{CustomMetadata, FileKind, ModelConfig, TaskKind, safetensors};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{Http, build_model, get_req, hdr, merge, post_req, save_model};

fn write_task(home: &Path, task: &str, arch: &str, keys: Value) {
    let config = merge(json!({ "family": format!("folo-{task}"), "spec": 1 }), keys);
    let meta = CustomMetadata::new(TaskKind::parse(task).unwrap(), FileKind::Weights, arch, config).unwrap();
    let tensors = [
        ("backbone.stem.conv.weight".into(), Tensor::zeros([2, 3])),
        ("ema.backbone.stem.conv.weight".into(), Tensor::zeros([2, 3])),
    ];
    let path = home.join("models").join(format!("{task}.folo"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    safetensors::write_file(&path, Some(&meta.to_map()), &tensors).unwrap();
}

async fn by_name(c: &Http, name: &str) -> Value {
    let list: Value = c.get("/api/models").await;
    list["models"].as_array().unwrap().iter().find(|m| m["name"] == name).unwrap().clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn vision_task_models_are_inspected_served_and_gated_from_detector_routes() {
    let t = TestDir::new("task-models");
    let names = |n: usize| (0..n).map(|i| format!("c{i}")).collect::<Vec<_>>();
    let det = |n: usize| serde_json::to_value(ModelConfig::new("s", n).unwrap()).unwrap();
    let nested = |n: usize| json!({ "arch": "folo-s", "classes": names(n), "imgsz": 320, "detector": det(n), "num_protos": 32 });
    for (task, arch, cfg) in [
        ("segment", "folo-s-segment", nested(3)),
        ("pose", "folo-s-pose", nested(1)),
        ("obb", "folo-s-obb", nested(2)),
        ("classify", "folo-s-classify", nested(5)),
        ("depth", "folo2-l-depth", json!({ "arch": "folo2-l", "imgsz": 518 })),
        ("semseg", "folo-s-semseg", json!({ "classes": names(4), "imgsz": 512 })),
        ("world", "folo-world-n", json!({ "imgsz": 64 })),
    ] {
        write_task(&t, task, arch, cfg);
    }
    write_task(&t.join("models/broken"), "segment", "folo-n-segment", json!({ "classes": names(1) }));
    save_model(&t, "detector", &["a", "b"], 64, 3, false);

    // Real FoloSegmentModel file to verify parameter count, raw weights download, and detector-route 501 gates.
    let seg_model = folo_vision::segment::FoloSegmentModel::from_detector(
        build_model("n", &["circle", "square"], 64, 11).into(),
        32,
        &mut folo_core::rng::Rng::seed(11),
    )
    .unwrap();
    let seg_file = t.join("models/real_seg.folo");
    seg_model.save(&seg_file).unwrap();

    let (c, _store) = Http::real_cpu(&t);
    assert_eq!(c.models_list().await.len(), 8);
    for (task, arch_name, arch, classes, imgsz, flops) in [
        ("segment", "folo-s-segment", Arch::S, 3, 320, 5.33),
        ("pose", "folo-s-pose", Arch::S, 1, 320, 5.33),
        ("obb", "folo-s-obb", Arch::S, 2, 320, 5.33),
        ("classify", "folo-s-classify", Arch::S, 5, 320, 0.0),
        ("depth", "folo2-l-depth", Arch::L, 0, 518, 0.0),
        ("semseg", "folo-s-semseg", Arch::S, 4, 512, 0.0),
    ] {
        let v = by_name(&c, task).await;
        let m: Model = serde_json::from_value(v.clone()).unwrap();
        assert_eq!(
            (&v["task"], &v["arch_name"], m.arch, m.classes.len(), m.imgsz, m.flops_g),
            (&json!(task), &json!(arch_name), arch, classes, imgsz, flops),
            "{task}"
        );
    }
    assert!(by_name(&c, "detector").await.get("task").is_none());

    let ds = c.synth_ds("shapes", 6).await.id;
    for task in ["depth", "semseg"] {
        let id = by_name(&c, task).await["id"].clone();
        c.err(
            post_req("/api/predict", json!({ "model_id": id, "dataset_id": ds, "image_id": "0" })),
            501,
            "not_implemented",
        )
        .await;
    }

    let id = by_name(&c, "real_seg").await["id"].as_str().unwrap().to_string();
    for req in [
        post_req("/api/val", json!({ "model_id": id, "dataset_id": ds })),
        post_req(&format!("/api/models/{id}/profile"), json!({})),
        post_req(&format!("/api/models/{id}/export"), json!({ "format": "onnx" })),
        get_req(&format!("/api/models/{id}/eval")),
        get_req(&format!("/api/models/{id}/weights?format=f16")),
        get_req(&format!("/api/models/{id}/weights?format=onnx")),
        post_req("/api/runs", json!({ "dataset_id": ds, "epochs": 1, "device": "cpu", "weights": id })),
        post_req("/api/runs", json!({ "dataset_id": ds, "epochs": 1, "device": "cpu", "checkpoint": id })),
    ] {
        let e = c.err(req, 501, "not_implemented").await;
        assert!(e.message.contains("is a segment model") && e.hint.unwrap().contains("/weights"));
    }
    assert!(
        c.runs_list().await.is_empty()
            && !c.get::<Value>("/api/rl/base-models").await.to_string().contains(&id)
    );
    let (s, h, bytes) = c.send(get_req(&format!("/api/models/{id}/weights"))).await;
    assert!(
        s == StatusCode::OK
            && hdr(&h, header::CONTENT_TYPE) == "application/octet-stream"
            && bytes == std::fs::read(&seg_file).unwrap()
    );
}
