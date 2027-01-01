//! Pretrained-weights plumbing (`export --format weights`, `weights list`, name resolution in
//! `train --weights` / `val --model`) and `val --coco` / `--save-json` on a COCO dataset.

use serde_json::{Value, json};

use super::common::{Cli, assert_match, edit_folo_meta, read_folo_meta, read_json, s, varr, vf, vs, vu};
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
    let whole = std::fs::read(t.join("base-weights.folo")).unwrap();
    std::fs::write(t.join("half.folo"), &whole[..whole.len() / 2]).unwrap();
    t.err_msg(
        1,
        "invalid_weights",
        "half.folo is not a .folo weights file",
        "train --data {1} --project @runs --name half --weights @half.folo",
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

#[test]
fn describe_and_val_say_how_far_the_run_of_a_checkpoint_got() {
    let tiny = tiny_run();
    let t = Cli::new("cli-epochs").cpu().with(&[&tiny.run.join("weights"), &tiny.data]);
    let val = |args: &str| {
        let (code, mut lines, stderr) =
            t.run(&format!("val --data {{1}} --imgsz 64 --batch 4 --model {args}"));
        assert_eq!(code, 0, "{args}: {stderr}");
        (lines.pop().unwrap(), stderr)
    };

    assert_match(&t.ok("describe {0}/last.folo"), json!({"epochs_completed": 1, "epochs": 1}));

    // The checkpoint of a run that ended after 12 of 30 epochs. Its informational `folo.train` is empty, and it
    // has an int8 calibration, which `folo quantize` only writes into weights files.
    t.ok("quantize --model {0}/last.folo --data {1} --output @int8.folo --images 2");
    let quant = read_folo_meta(&t.join("int8.folo")).remove("folo.quant").unwrap();
    std::fs::copy(tiny.run.join("weights/last.folo"), t.join("cut.folo")).unwrap();
    edit_folo_meta(&t.join("cut.folo"), |meta| {
        let mut sched: Value = serde_json::from_str(vs(&meta["folo.sched"])).unwrap();
        sched["epochs"] = json!(30);
        for (key, value) in
            [("sched", sched.to_string()), ("epoch", "12".into()), ("train", "{}".into()), ("quant", quant)]
        {
            meta.insert(format!("folo.{key}"), json!(value));
        }
    });
    let want = json!({"epochs_completed": 12, "epochs": 30});
    assert_match(&t.ok("describe @cut.folo"), want.clone());
    for (args, dtype) in [("@cut.folo", "f32"), ("@cut.folo --precision int8", "int8")] {
        let (record, text) = val(args);
        assert_match(&record, want.clone());
        assert_eq!(record["dtype"], dtype);
        assert!(text.contains("cut.folo (12 of 30 epochs completed) on val ("), "{text}");
    }

    // A weights file keeps quiet, although this one has `folo.epoch`.
    let snapshot = "{0}/epoch_001.folo";
    let about = t.ok(&format!("describe {snapshot}"));
    assert_eq!(about["kind"], "weights");
    let (record, text) = val(snapshot);
    for told in [about, record] {
        assert!(told.get("epochs_completed").is_none() && told.get("epochs").is_none(), "{told}");
    }
    assert!(!text.contains("epochs completed"), "{text}");
}
