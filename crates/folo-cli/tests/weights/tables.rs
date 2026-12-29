//! Header edits, inspection, atomic publication and preservation across exports.

use folo_nn::io::{Metadata, ModelFile};
use folo_vision::{LoadedEdgeTable, LoadedRankTable, RankTable};
use serde_json::json;

use crate::common::{Cli, assert_match, save_tiny_model};

fn payload(file: &ModelFile) -> &[u8] {
    let bytes = file.raw_bytes();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    &bytes[8 + len..]
}

#[test]
fn attach_inspect_export_soup_and_strip() {
    let t = Cli::new("cli-tables");
    save_tiny_model(&t.join("source.folo"), &["a", "b"], Some(64), 7);
    let rank = LoadedRankTable::Base(Box::new(RankTable {
        center: [0.; 25],
        gain: [1.; 25],
        bias: [0.; 12],
        output: [0.; 12],
        linear: [0.; 25],
        shift: 0.8,
        input: [[0.; 12]; 25],
    }));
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
