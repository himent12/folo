//! Models of other vision tasks than detection: listed with what their files say, served as files, and refused by
//! everything that needs a detector.

use std::path::Path;

use axum::http::{StatusCode, header};
use folo_core::Tensor;
use folo_nn::io::{CustomMetadata, FileKind, ModelConfig, TaskKind, safetensors};
use folo_server::api::*;
use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{Http, build_model, get_req, hdr, post_req, save_model};

/// Writes a small file with the metadata of a `task` model whose `folo.config` has `keys` besides the family and spec.
fn write_task(home: &Path, task: &str, arch: &str, keys: Value) {
    let mut config = json!({ "family": format!("folo-{task}"), "spec": 1 });
    config.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
    let task_kind = TaskKind::parse(task).unwrap();
    let meta = CustomMetadata::new(task_kind, FileKind::Weights, arch, config).unwrap();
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
    let models = list["models"].as_array().unwrap();
    models.iter().find(|m| m["name"] == name).unwrap_or_else(|| panic!("no {name} in {list}")).clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn models_of_every_vision_task_are_inspected() {
    let t = TestDir::new("task-models");
    let names = |n: usize| (0..n).map(|i| format!("c{i}")).collect::<Vec<_>>();
    let detector = |n: usize| serde_json::to_value(ModelConfig::new("s", n).unwrap()).unwrap();
    // As the writers do (docs/FORMAT.md): the config of the detector is nested in the task's.
    let nested = |n: usize| json!({ "arch": "folo-s", "classes": names(n), "imgsz": 320, "detector": detector(n), "num_protos": 32 });
    write_task(&t, "segment", "folo-s-segment", nested(3));
    write_task(&t, "pose", "folo-s-pose", nested(1));
    write_task(&t, "obb", "folo-s-obb", nested(2));
    // Only the backbone of its detector is in the file.
    write_task(&t, "classify", "folo-s-classify", nested(5));
    // Tasks without a detector. One has no classes, and one says its size only in `folo.arch`.
    write_task(&t, "depth", "folo2-l-depth", json!({ "arch": "folo2-l", "imgsz": 518 }));
    write_task(&t, "semseg", "folo-s-semseg", json!({ "classes": names(4), "imgsz": 512 }));
    // Not models of this list: another service's file, and one without an image size.
    write_task(&t, "world", "folo-world-n", json!({ "imgsz": 64 }));
    let broken = t.join("models/broken");
    write_task(&broken, "segment", "folo-n-segment", json!({ "classes": names(1) }));
    save_model(&t, "detector", &["a", "b"], 64, 3, false);

    let (c, _store) = Http::real_cpu(&t);
    let listed = c.get::<ModelList>("/api/models").await.models;
    assert_eq!(listed.len(), 7, "{listed:#?}");
    for (task, arch_name, arch, classes, imgsz, flops) in [
        ("segment", "folo-s-segment", Arch::S, 3, 320, 5.33),
        ("pose", "folo-s-pose", Arch::S, 1, 320, 5.33),
        ("obb", "folo-s-obb", Arch::S, 2, 320, 5.33),
        ("classify", "folo-s-classify", Arch::S, 5, 320, 0.0),
        ("depth", "folo2-l-depth", Arch::L, 0, 518, 0.0),
        ("semseg", "folo-s-semseg", Arch::S, 4, 512, 0.0),
    ] {
        let v = by_name(&c, task).await;
        assert_eq!((&v["task"], &v["arch_name"]), (&json!(task), &json!(arch_name)));
        let m: Model = serde_json::from_value(v.clone()).unwrap();
        assert_eq!((m.arch, m.classes, m.imgsz, m.flops_g), (arch, names(classes), imgsz, flops), "{task}");
        assert_eq!((m.params, m.source, m.metrics), (6, Some(ModelSource::File), None), "{task}");
        assert_eq!(c.get::<Value>(&format!("/api/models/{}", m.id)).await, v, "{task}");
    }
    let v = by_name(&c, "detector").await;
    assert!(v.get("task").is_none() && v["arch_name"] == "folo-n", "{v}");

    // The server has no way to predict with the last two.
    let ds = c.synth_ds("shapes", 6).await.id;
    for task in ["depth", "semseg"] {
        let id = by_name(&c, task).await["id"].clone();
        let body = json!({ "model_id": id, "dataset_id": ds, "image_id": "0" });
        let e = c.err(post_req("/api/predict", body), 501, "not_implemented").await;
        assert!(
            e.message.contains(&format!("is a {task} model; the server can predict with")),
            "{}",
            e.message
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_segmentation_model_is_served_but_not_used_as_a_detector() {
    let t = TestDir::new("task-gates");
    let mut rng = folo_core::rng::Rng::seed(11);
    let detector = build_model("n", &["circle", "square"], 64, 11);
    let model = folo_vision::segment::FoloSegmentModel::from_detector(detector.into(), 32, &mut rng).unwrap();
    let file = t.join("models/seg.folo");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    model.save(&file).unwrap();
    let params: usize = folo_nn::Module::named_parameters(&model)
        .iter()
        .map(|(_, p)| p.dims().iter().product::<usize>())
        .sum();

    let (c, _store) = Http::real_cpu(&t);
    let v = by_name(&c, "seg").await;
    assert_eq!(
        (&v["task"], &v["arch_name"], &v["precision"]),
        (&json!("segment"), &json!("folo-n-segment"), &json!("f32"))
    );
    let m: Model = serde_json::from_value(v).unwrap();
    assert_eq!((m.arch, m.imgsz, m.params as usize), (Arch::N, 64, params));
    assert_eq!(m.classes, ["circle", "square"]);

    let ds = c.synth_ds("shapes", 6).await.id;
    let (c, id) = (&c, &m.id);
    let refused = |req| async move {
        let e = c.err(req, 501, "not_implemented").await;
        assert!(e.message.contains(&format!("'{id}' is a segment model")), "{}", e.message);
        assert!(e.hint.unwrap().contains("/weights"));
    };
    refused(post_req("/api/val", json!({ "model_id": id, "dataset_id": ds }))).await;
    refused(post_req(&format!("/api/models/{id}/profile"), json!({}))).await;
    refused(post_req(&format!("/api/models/{id}/export"), json!({ "format": "onnx" }))).await;
    refused(get_req(&format!("/api/models/{id}/eval"))).await;
    refused(get_req(&format!("/api/models/{id}/weights?format=f16"))).await;
    refused(get_req(&format!("/api/models/{id}/weights?format=onnx"))).await;
    for from in ["weights", "checkpoint"] {
        refused(post_req("/api/runs", json!({ "dataset_id": ds, "epochs": 1, "device": "cpu", from: id })))
            .await;
    }
    assert!(c.get::<RunList>("/api/runs").await.runs.is_empty(), "a refused run must not stay in the list");

    let bases: Value = c.get("/api/rl/base-models").await;
    assert!(!bases.to_string().contains(id.as_str()), "{bases}");

    let (s, h, bytes) = c.send(get_req(&format!("/api/models/{id}/weights"))).await;
    assert_eq!((s, hdr(&h, header::CONTENT_TYPE)), (StatusCode::OK, "application/octet-stream"));
    assert!(bytes == std::fs::read(&file).unwrap(), "the download is the file");
}
