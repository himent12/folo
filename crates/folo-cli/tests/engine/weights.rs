//! Pretrained-weights plumbing (`export --format weights`, `weights list`, name resolution in
//! `train --weights` / `val --model`) and `val --coco` / `--save-json` on a COCO dataset.

use serde_json::{Value, json};

use super::common::{assert_match, read_json, s, varr, vf, vs, vu};
use super::tiny_run;

#[test]
fn weights_names_export_and_coco_val() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-pretrained");
    let cache = t.join("cache");
    let t = t.env("FOLO_WEIGHTS_DIR", s(&cache));

    let lines = t.lines("weights list");
    assert_eq!(lines.iter().map(|l| vs(&l["name"])).collect::<Vec<_>>(), ["folo-n", "folo-s"]);
    for l in &lines {
        let p = vs(&l["path"]);
        assert!(
            l["cached"] == false
                && p == folo_api::json::path(cache.join(vs(&l["asset"])))
                && !p.contains('\\')
        );
    }

    let e = t.err(3, "weights_not_found", "train --data {1} --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 0 --name nope --weights folo-n");
    assert!(vs(&e["hint"]).contains("folo weights pull folo-n"));
    t.err(3, "weights_not_found", "weights pull no-such-weights");
    assert_eq!(t.run("train --data {1} --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 0 --name both --model folo-s --weights x.folo").0, 2);

    let w = t.ok("export --model {0} --output @base-weights.folo --format weights");
    assert_match(&w, json!({"format": "weights", "fused": false, "dtype": "f32"}));
    assert!(
        std::fs::metadata(t.join("base-weights.folo")).unwrap().len()
            < std::fs::metadata(&tiny.best).unwrap().len()
    );
    t.ok("export --model {0} --output @base-f16.folo");
    t.usage("export --model @base-f16.folo --output @x.folo --format weights");

    std::fs::create_dir_all(&cache).unwrap();
    std::fs::copy(t.join("base-weights.folo"), cache.join("folo-n.folo")).unwrap();
    assert!(t.lines("weights list").iter().any(|l| l["name"] == "folo-n" && l["cached"] == true));
    let done = t.ok("weights pull folo-n");
    let p = folo_api::json::path(cache.join("folo-n.folo"));
    assert_match(&done, json!({"event": "done", "downloaded": false, "path": p}));
    assert_eq!(vu(&done["bytes"]), std::fs::metadata(t.join("base-weights.folo")).unwrap().len());
    assert_eq!(done["sha256"].as_str().map(str::len), Some(64));

    // A same-named file in the shared cache must never turn a scratch run into transfer.
    let sc = t.lines("train --data {1} --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 0 --name scratch --model folo-n");
    assert!(!sc.iter().any(|l| l["message"].as_str().is_some_and(|m| m.starts_with("transferred "))));
    super::common::insert_meta_keys(
        &cache.join("folo-n.folo"),
        &[("folo.rank_table", "{}"), ("folo.edge_table", "{}")],
    );
    let tu = t.lines("train --data {1} --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 0 --name tuned --weights folo-n");
    assert!(tu.iter().any(|l| l["event"] == "log"
        && l["message"].as_str().is_some_and(|m| m.starts_with("transferred 417 of 417 tensors"))));
    assert_match(
        &t.ok("describe @runs/tuned/weights/last.folo"),
        json!({"rank_table":false, "edge_table":false}),
    );
    assert_eq!(t.ok("val --model folo-n --data {1} --workers 1 --no-embedded-tables")["coco"], Value::Null);
    std::fs::copy(t.join("base-weights.folo"), cache.join("folo-n.folo")).unwrap();
    assert_eq!(t.ok("val --model folo-n --data {1} --workers 1")["coco"], Value::Null);

    t.usage("val --model @base-weights.folo --data {1} --coco");
    t.ok("dataset convert {1} @shapes-coco --to coco");
    t.bad("val --model @base-weights.folo --data @shapes-coco --save-json @refused/dets.json --workers 1 --imgsz 33");
    assert!(!t.join("refused").exists());

    let v = t.ok(
        "val --model @base-weights.folo --data @shapes-coco --save-json @eval/dets.json --workers 1 --coco",
    );
    let c = &v["coco"];
    assert_match(c, json!({"images": 4, "missing_images": 0, "crowd": 0, "truths": v["boxes"]}));
    for k in ["ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large", "ar1", "ar10", "ar100"] {
        let val = vf(&c[k]);
        assert!(val == -1.0 || (0.0..=1.0).contains(&val), "{k} = {val}");
    }
    let dets: Vec<Value> = read_json(&t.join("eval/dets.json"));
    assert_eq!(dets.len() as u64, vu(&c["detections"]).max(dets.len() as u64));
    for d in dets {
        let b = varr(&d["bbox"]);
        assert!(d["image_id"].is_u64() && d["category_id"].is_u64() && d["score"].is_f64());
        assert!(b.len() == 4 && vf(&b[2]) >= 0.0 && vf(&b[3]) >= 0.0);
    }
}
