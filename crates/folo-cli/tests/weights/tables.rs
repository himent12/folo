//! Header edits, inspection, atomic publication and preservation across exports.

use folo_nn::io::{Metadata, ModelFile};
use folo_vision::model::HeadMode;
use folo_vision::preset::COCO_FIT_META_KEY;
use folo_vision::{LoadedEdgeTable, LoadedRankTable, RankTable};
use serde_json::json;

use crate::common::{Cli, assert_match, edit_folo_meta, save_coco_model, save_tiny_model};

fn payload(file: &ModelFile) -> &[u8] {
    let bytes = file.raw_bytes();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    &bytes[8 + len..]
}

fn rank_table() -> LoadedRankTable {
    LoadedRankTable::Base(Box::new(RankTable {
        center: [0.; 25],
        gain: [1.; 25],
        bias: [0.; 12],
        output: [0.; 12],
        linear: [0.; 25],
        shift: 0.8,
        input: [[0.; 12]; 25],
    }))
}

#[test]
fn attach_inspect_export_soup_and_strip() {
    let t = Cli::new("cli-tables");
    save_tiny_model(&t.join("source.folo"), &["a", "b"], Some(64), 7);
    let rank = rank_table();
    let edge = LoadedEdgeTable::builtin();
    std::fs::write(t.join("rank.json"), rank.to_json_string().unwrap()).unwrap();
    std::fs::write(t.join("edge.json"), edge.to_json_string().unwrap()).unwrap();
    for (name, flag) in [
        ("source.folo", "--clear-rank-table"),
        ("rank.json", "--rank-table @rank.json"),
        ("edge.json", "--edge-table @edge.json"),
    ] {
        let original = std::fs::read(t.join(name)).unwrap();
        let missing = format!("missing-{name}");
        assert!(!t.join(&missing).exists());
        t.usage(&format!("weights tables @source.folo -o @{missing}/../{name} {flag} --overwrite"));
        assert_eq!(std::fs::read(t.join(name)).unwrap(), original);
    }
    assert!(
        std::fs::read_dir(&*t).unwrap().all(|f| !f.unwrap().file_name().to_string_lossy().ends_with(".tmp"))
    );
    let attach = "weights tables @source.folo -o @both.folo --rank-table @rank.json --edge-table @edge.json";
    let both = json!({"rank_table":true,"edge_table":true});
    assert_match(&t.ok(attach), both.clone());
    assert_match(&t.ok("describe @both.folo"), both);
    {
        let file = ModelFile::open(t.join("both.folo")).unwrap();
        let meta = file.metadata();
        let raw = meta.rank_table_json().unwrap();
        assert!(!raw.contains(char::is_whitespace));
        assert_eq!(LoadedRankTable::from_json_str(raw).unwrap(), rank);
        assert_eq!(LoadedEdgeTable::from_json_str(meta.edge_table_json().unwrap()).unwrap(), edge);
        assert_eq!(payload(&file), payload(&ModelFile::open(t.join("source.folo")).unwrap()));
        t.ok("export --model @both.folo --format folo --output @fused.folo");
        let fused = ModelFile::open(t.join("fused.folo")).unwrap();
        assert!(fused.metadata().fused);
        assert_eq!(fused.metadata().rank_table_json(), Some(raw));
        assert_eq!(fused.metadata().edge_table_json(), meta.edge_table_json());
    }
    let none = json!({"rank_table":false, "edge_table":false});
    t.ok("weights soup @both.folo @source.folo -o @soup.folo");
    assert_match(&t.ok("describe @soup.folo"), none.clone());
    let one = t.ok("weights tables @both.folo -o @one.folo --clear-rank-table");
    assert_match(&one, json!({"rank_table":false, "edge_table":true}));
    t.ok("weights tables @one.folo -o @both.folo --clear-edge-table --overwrite");
    assert_match(&t.ok("describe @both.folo"), none.clone());
    assert_match(&t.ok("describe @source.folo"), none);
}

#[test]
fn invalid_edits_are_atomic_and_packed_data_is_unchanged() {
    let t = Cli::new("cli-tables-atomic");
    crate::soup::save_tiny_lut1_init_model(&t.join("packed.folo"));
    std::fs::write(t.join("edge.json"), LoadedEdgeTable::builtin().to_json_string().unwrap()).unwrap();
    std::fs::write(t.join("bad.json"), "{}").unwrap();
    let cmd = "weights tables @packed.folo -o @out.folo --edge-table @edge.json";
    t.ok(cmd);
    t.exists(cmd);
    t.usages(&[
        "weights tables @packed.folo -o @out.folo",
        "weights tables @packed.folo -o @packed.folo --clear-edge-table --overwrite",
        "weights tables @packed.folo -o @out.folo --clear-edge-table --edge-table @edge.json",
    ]);
    t.bads(&[
        "weights tables @packed.folo -o @out.folo --overwrite --edge-table @bad.json",
        "weights tables @packed.folo -o @out.folo --overwrite --rank-table @bad.json",
    ]);
    let out = ModelFile::open(t.join("out.folo")).unwrap();
    let source = ModelFile::open(t.join("packed.folo")).unwrap();
    assert!(out.is_packed() && out.metadata().extra.contains_key(Metadata::EDGE_TABLE));
    assert_eq!(payload(&out), payload(&source));
    assert!(std::fs::read_dir(&*t).unwrap().all(|f| f.unwrap().path().extension().unwrap() != "tmp"));
}

#[test]
fn a_mark_is_written_shown_and_removed_without_touching_tensors_or_tables() {
    let t = Cli::new("cli-coco-mark");
    save_coco_model(&t.join("plain.folo"), HeadMode::O2m, 64, 7, false, false);
    std::fs::write(t.join("rank.json"), rank_table().to_json_string().unwrap()).unwrap();
    std::fs::write(t.join("edge.json"), LoadedEdgeTable::builtin().to_json_string().unwrap()).unwrap();
    let key = |name: &str| {
        let file = ModelFile::open(t.join(name)).unwrap();
        assert_eq!(payload(&file), payload(&ModelFile::open(t.join("plain.folo")).unwrap()), "{name}");
        file.metadata().extra.get(COCO_FIT_META_KEY).cloned()
    };
    assert_match(&t.ok("describe @plain.folo"), json!({"coco_fit": false}));

    let marked = t.ok("weights tables @plain.folo -o @marked.folo --coco-fit");
    assert_match(&marked, json!({"coco_fit": true, "rank_table": false, "edge_table": false, "notes": []}));
    assert_match(&t.ok("describe @marked.folo"), json!({"coco_fit": true}));
    assert_eq!(key("marked.folo").as_deref(), Some("true"));

    // Table edits keep the mark. Only a score table without an edge table has something to say.
    let rank = t.ok("weights tables @marked.folo -o @rank.folo --rank-table @rank.json");
    assert_match(&rank, json!({"coco_fit": true, "rank_table": true, "edge_table": false}));
    let notes = rank["notes"].as_array().unwrap();
    assert!(notes.len() == 1 && notes[0].as_str().unwrap().contains("built-in COCO edge table"), "{rank}");
    let both = t.ok("weights tables @rank.folo -o @both.folo --edge-table @edge.json");
    assert_match(&both, json!({"coco_fit": true, "rank_table": true, "edge_table": true, "notes": []}));

    // Clearing the mark keeps the tables.
    let cleared = t.ok("weights tables @both.folo -o @cleared.folo --clear-coco-fit");
    assert_match(&cleared, json!({"coco_fit": false, "rank_table": true, "edge_table": true, "notes": []}));
    assert_match(&t.ok("describe @cleared.folo"), json!({"coco_fit": false, "rank_table": true}));
    assert_eq!(key("cleared.folo"), None);

    t.usages(&["weights tables @plain.folo -o @x.folo --coco-fit --clear-coco-fit"]);
    assert!(!t.join("x.folo").exists());
}

#[test]
fn the_mark_is_refused_where_the_coco_rules_do_not_fit() {
    let t = Cli::new("cli-coco-mark-refused");
    save_tiny_model(&t.join("own.folo"), &["a", "b"], Some(64), 7);
    let mark = |name: &str| format!("weights tables @{name} -o @out.folo --coco-fit");
    let e = t.err_msg(2, "invalid_config", "its classes are not the 80 COCO classes", &mark("own.folo"));
    assert!(e["hint"].as_str().unwrap().contains("--rank-table"), "{e}");

    // The same names in another order are other classes.
    save_coco_model(&t.join("order.folo"), HeadMode::O2m, 64, 7, false, false);
    edit_folo_meta(&t.join("order.folo"), |meta| {
        let mut names: Vec<String> = serde_json::from_str(meta["folo.classes"].as_str().unwrap()).unwrap();
        names.swap(0, 1);
        meta["folo.classes"] = serde_json::to_string(&names).unwrap().into();
    });
    t.err_msg(2, "invalid_config", "in their order", &mark("order.folo"));
    assert!(!t.join("out.folo").exists());

    // An o2o model can carry the mark, which counts with its o2m head.
    save_coco_model(&t.join("o2o.folo"), HeadMode::O2o, 64, 7, false, false);
    let o2o = t.ok(&mark("o2o.folo"));
    assert!(o2o["notes"][0].as_str().unwrap().contains("--head o2m"), "{o2o}");
    // With a score table as well, the note about the edge rules says that they belong to the o2m head.
    std::fs::write(t.join("rank.json"), rank_table().to_json_string().unwrap()).unwrap();
    let both = t.ok("weights tables @out.folo -o @rank.folo --rank-table @rank.json");
    let notes = both["notes"].as_array().unwrap();
    assert!(notes.len() == 2 && notes[0].as_str().unwrap().starts_with("with the o2m head, "), "{both}");
}
