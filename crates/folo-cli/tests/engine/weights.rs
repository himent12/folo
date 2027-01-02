//! Pretrained-weights plumbing (`export --format weights`, `weights list`, name resolution in
//! `train --weights` / `val --model`) and `val --coco` / `--save-json` on a COCO dataset.

use serde_json::{Value, json};

use super::common::{Cli, assert_match, edit_folo_meta, read_folo_meta, read_json, s, varr, vf, vs};
use super::tiny_run;

#[test]
fn weights_names_export_epochs_and_coco_val() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-pretrained");
    let cache = t.join("cache");
    let t = t.env("FOLO_WEIGHTS_DIR", s(&cache));

    let lines = t.lines("weights list");
    assert_eq!(lines.iter().map(|l| vs(&l["name"])).collect::<Vec<_>>(), ["folo-n", "folo-s"]);
    assert!(lines.iter().all(|l| l["cached"] == false && !vs(&l["path"]).contains('\\')));
    assert!(
        vs(&t.err(
            3,
            "weights_not_found",
            "train --data {1} --project @runs --imgsz 64 --batch 4 --epochs 1 --name nope --weights folo-n"
        )["hint"])
        .contains("folo weights pull folo-n")
    );
    t.err(3, "weights_not_found", "weights pull no-such-weights");
    assert_eq!(t.run("train --data {1} --project @runs --name both --model folo-s --weights x.folo").0, 2);

    let w = t.ok("export --model {0} --output @base-weights.folo --format weights");
    assert_match(&w, json!({"format": "weights", "fused": false, "dtype": "f32"}));
    let whole = std::fs::read(t.join("base-weights.folo")).unwrap();
    std::fs::write(t.join("half.folo"), &whole[..whole.len() / 2]).unwrap();
    t.err_msg(
        1,
        "invalid_weights",
        "is not a .folo weights file",
        "train --data {1} --project @runs --name half --weights @half.folo",
    );
    t.ok("export --model {0} --output @base-f16.folo");
    t.usage("export --model @base-f16.folo --output @x.folo --format weights");

    std::fs::create_dir_all(&cache).unwrap();
    std::fs::copy(t.join("base-weights.folo"), cache.join("folo-n.folo")).unwrap();
    assert!(t.lines("weights list").iter().any(|l| l["name"] == "folo-n" && l["cached"] == true));
    let done = t.ok("weights pull folo-n");
    assert!(done["downloaded"] == false && done["sha256"].as_str().map(str::len) == Some(64));

    // Scratch run does not auto-transfer from cache; `--weights folo-n` transfers and strips stale tables.
    assert!(!t.lines("train --data {1} --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 0 --name scratch --model folo-n").iter().any(|l| l["message"].as_str().is_some_and(|m| m.starts_with("transferred "))));
    super::common::insert_meta_keys(
        &cache.join("folo-n.folo"),
        &[("folo.rank_table", "{}"), ("folo.edge_table", "{}")],
    );
    let tu = t.lines("train --data {1} --project @runs --imgsz 64 --batch 4 --epochs 1 --workers 2 --close-mosaic 0 --name tuned --weights folo-n");
    assert!(
        tu.iter()
            .any(|l| l["message"].as_str().is_some_and(|m| m.starts_with("transferred 417 of 417 tensors")))
    );
    assert_match(
        &t.ok("describe @runs/tuned/weights/last.folo"),
        json!({"rank_table":false, "edge_table":false}),
    );
    std::fs::copy(t.join("base-weights.folo"), cache.join("folo-n.folo")).unwrap();
    assert_eq!(t.ok("val --model folo-n --data {1} --workers 1")["coco"], Value::Null);

    // COCO val + `--save-json`.
    t.usage("val --model @base-weights.folo --data {1} --coco");
    t.ok("dataset convert {1} @shapes-coco --to coco");
    t.bad("val --model @base-weights.folo --data @shapes-coco --save-json @refused/dets.json --workers 1 --imgsz 33");
    assert!(!t.join("refused").exists());
    let v = t.ok(
        "val --model @base-weights.folo --data @shapes-coco --save-json @eval/dets.json --workers 1 --coco",
    );
    let c = &v["coco"];
    assert_match(c, json!({"images": 4, "missing_images": 0, "crowd": 0, "truths": v["boxes"]}));
    for k in ["ap", "ap50", "ap75", "ar100"] {
        let val = vf(&c[k]);
        assert!(val == -1.0 || (0.0..=1.0).contains(&val));
    }
    let dets: Vec<Value> = read_json(&t.join("eval/dets.json"));
    assert!(dets.iter().all(|d| d["image_id"].is_u64() && varr(&d["bbox"]).len() == 4));

    // Checkpoint progress reporting in `describe` and `val` (f32 + int8) vs weights snapshot.
    let wdir = tiny.run.join("weights");
    let tw = Cli::at(&*t).cpu().with(&[&wdir, &tiny.data]);
    assert_match(&tw.ok("describe {0}/last.folo"), json!({"epochs_completed": 1, "epochs": 1}));
    tw.ok("quantize --model {0}/last.folo --data {1} --output @int8.folo --images 2");
    let quant = read_folo_meta(&t.join("int8.folo")).remove("folo.quant").unwrap();
    std::fs::copy(wdir.join("last.folo"), t.join("cut.folo")).unwrap();
    edit_folo_meta(&t.join("cut.folo"), |meta| {
        let mut sched: Value = serde_json::from_str(vs(&meta["folo.sched"])).unwrap();
        sched["epochs"] = json!(30);
        for (k, v) in
            [("sched", sched.to_string()), ("epoch", "12".into()), ("train", "{}".into()), ("quant", quant)]
        {
            meta.insert(format!("folo.{k}"), json!(v));
        }
    });
    assert_match(&tw.ok("describe @cut.folo"), json!({"epochs_completed": 12, "epochs": 30}));
    for (args, dtype) in [("@cut.folo", "f32"), ("@cut.folo --precision int8", "int8")] {
        let (lines, text) = tw.both(&format!("val --data {{1}} --imgsz 64 --batch 4 --model {args}"));
        assert_match(lines.last().unwrap(), json!({"epochs_completed": 12, "epochs": 30, "dtype": dtype}));
        assert!(text.contains("cut.folo (12 of 30 epochs completed) on val ("));
    }
    let snap = tw.ok("describe {0}/epoch_001.folo");
    assert!(snap["kind"] == "weights" && snap.get("epochs_completed").is_none());
}
