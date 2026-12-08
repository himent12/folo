//! Pretrained-weights plumbing (`export --format weights`, `weights list`, name resolution in
//! `train --weights` / `val --model`) and `val --coco` / `--save-json` on a COCO dataset.

use std::path::Path;

use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{argv, assert_match, s, varr, vs};
use super::{folo_with, tiny_run};

fn tiny_train(
    cache: &Path,
    data: &Path,
    project: &Path,
    name: &str,
    flags: &str,
) -> (i32, Vec<Value>, String) {
    let f =
        format!("--json --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 0 --name {name} {flags}");
    folo_with(&argv(&["train", "--data", s(data), "--project", s(project)], &f), Some(cache))
}

#[test]
fn weights_names_export_and_coco_val() {
    let tiny = tiny_run();
    let (data, root) = (&tiny.data, TestDir::new("cli-pretrained"));
    let (cache, project) = (root.join("cache"), root.join("runs"));
    let ok = |prefix: &[&str], flags: &str| {
        let mut a = argv(prefix, flags);
        a.push("--json");
        let (code, lines, stderr) = folo_with(&a, Some(&cache));
        assert_eq!(code, 0, "{a:?}: {stderr}");
        lines
    };
    let err = |prefix: &[&str], flags: &str, exit: i32, want: &str| {
        let mut a = argv(prefix, flags);
        a.push("--json");
        let (code, lines, _) = folo_with(&a, Some(&cache));
        let e = lines.last().unwrap()["error"].clone();
        assert_eq!((code, e["code"].as_str()), (exit, Some(want)), "{a:?}: {e}");
        e
    };

    let lines = ok(&["weights", "list"], "");
    let names: Vec<&str> = lines.iter().map(|l| vs(&l["name"])).collect();
    for name in [
        "folo-n-coco",
        "folo-n-coco-f16",
        "folo-n-coco-v2",
        "folo-n-coco-v2-f16",
        "folo-s-coco",
        "folo-s-coco-f16",
        "folo-n-coco-v3",
        "folo-n-coco-v3-f16",
        "folo-n-coco-v4",
        "folo-n-coco-v4-f16",
        "folo-n-coco-v5",
        "folo-n-coco-v5-f16",
        "folo-n-coco-v6",
        "folo-n-coco-v6-f16",
        "folo2-s-plus-coco",
        "folo2-s-plus-coco-f16",
    ] {
        assert!(names.contains(&name), "{name} missing");
    }
    for l in &lines {
        let p = vs(&l["path"]);
        assert!(
            l["cached"] == false
                && p == folo_api::json::path(cache.join(vs(&l["asset"])))
                && !p.contains('\\')
        );
    }

    let (code, lines, _) = tiny_train(&cache, data, &project, "nope", "--weights folo-n-coco");
    let e = &lines.last().unwrap()["error"];
    assert!(
        code == 3
            && e["code"] == "weights_not_found"
            && vs(&e["hint"]).contains("folo weights pull folo-n-coco")
    );
    err(&["weights", "pull", "no-such-weights"], "", 3, "weights_not_found");
    assert_eq!(tiny_train(&cache, data, &project, "both", "--model folo-s --weights x.folo").0, 2);

    let (best, exported, fused) =
        (tiny.run.join("weights/best.folo"), root.join("base-weights.folo"), root.join("base-f16.folo"));
    let (bs, es, ds) = (s(&best), s(&exported), s(data));
    let w = ok(&["export", "--model", bs, "--output", es], "--format weights");
    assert_match(&w[0], json!({"format": "weights", "fused": false, "dtype": "f32"}));
    assert!(std::fs::metadata(&exported).unwrap().len() < std::fs::metadata(&best).unwrap().len());
    ok(&["export", "--model", bs, "--output", s(&fused)], "");
    err(
        &["export", "--model", s(&fused), "--output", s(&root.join("x.folo"))],
        "--format weights",
        2,
        "usage",
    );

    std::fs::create_dir_all(&cache).unwrap();
    std::fs::copy(&exported, cache.join("folo-n-coco.folo")).unwrap();
    assert!(ok(&["weights", "list"], "").iter().any(|l| l["name"] == "folo-n-coco" && l["cached"] == true));
    let done = ok(&["weights", "pull", "folo-n-coco"], "").pop().unwrap();
    let p = folo_api::json::path(cache.join("folo-n-coco.folo"));
    assert_match(
        &done,
        json!({"event": "done", "downloaded": false, "bytes": std::fs::metadata(&exported).unwrap().len(), "path": p}),
    );
    assert_eq!(done["sha256"].as_str().map(str::len), Some(64));

    let (code, lines, stderr) = tiny_train(&cache, data, &project, "tuned", "--weights folo-n-coco");
    assert_eq!(code, 0, "{stderr}");
    assert!(lines.iter().any(|l| l["event"] == "log"
        && l["message"].as_str().is_some_and(|m| m.starts_with("transferred 417 of 417 tensors"))));
    assert_eq!(ok(&["val", "--model", "folo-n-coco", "--data", ds], "--workers 1")[0]["coco"], Value::Null);

    err(&["val", "--model", es, "--data", ds], "--coco", 2, "usage");
    let coco = root.join("shapes-coco");
    ok(&["dataset", "convert", ds, s(&coco)], "--to coco");
    let refused = root.join("refused/dets.json");
    err(
        &["val", "--model", es, "--data", s(&coco), "--save-json", s(&refused)],
        "--workers 1 --imgsz 33",
        2,
        "invalid_config",
    );
    assert!(!refused.parent().unwrap().exists());

    let results = root.join("eval/dets.json");
    let lines =
        ok(&["val", "--model", es, "--data", s(&coco), "--save-json", s(&results)], "--workers 1 --coco");
    let c = &lines[0]["coco"];
    assert_match(c, json!({"images": 4, "missing_images": 0, "crowd": 0, "truths": lines[0]["boxes"]}));
    for k in ["ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large", "ar1", "ar10", "ar100"] {
        let v = c[k].as_f64().unwrap();
        assert!(v == -1.0 || (0.0..=1.0).contains(&v), "{k} = {v}");
    }
    let dets: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&results).unwrap()).unwrap();
    assert_eq!(dets.len() as u64, c["detections"].as_u64().unwrap().max(dets.len() as u64));
    for d in dets {
        let b = varr(&d["bbox"]);
        assert!(d["image_id"].is_u64() && d["category_id"].is_u64() && d["score"].is_f64());
        assert!(b.len() == 4 && b[2].as_f64().unwrap() >= 0.0 && b[3].as_f64().unwrap() >= 0.0);
    }
}
