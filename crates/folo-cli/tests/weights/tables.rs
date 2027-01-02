//! Header edits, inspection, atomic publication and preservation across exports.

use folo_nn::io::{Metadata, ModelFile};
use folo_vision::model::HeadMode;
use folo_vision::preset::COCO_FIT_META_KEY;
use folo_vision::{LoadedEdgeTable, LoadedRankTable};
use serde_json::json;

use crate::base_rank_table;
use crate::common::{
    Cli, assert_match, assert_no_temp_files, edit_folo_meta, save_coco_model, save_tiny_model,
};

fn payload(file: &ModelFile) -> &[u8] {
    let bytes = file.raw_bytes();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    &bytes[8 + len..]
}

#[test]
fn attach_inspect_export_soup_strip_and_atomic_packed() {
    let t = Cli::new("cli-tables");
    save_tiny_model(&t.join("source.folo"), &["a", "b"], Some(64), 7);
    let (rank, edge) = (base_rank_table(), LoadedEdgeTable::builtin());
    std::fs::write(t.join("rank.json"), rank.to_json_string().unwrap()).unwrap();
    std::fs::write(t.join("edge.json"), edge.to_json_string().unwrap()).unwrap();
    std::fs::write(t.join("bad.json"), "{}").unwrap();
    let wt = t.sub("weights tables");

    // Path traversal against input files is refused without modifying originals.
    for (name, flag) in [
        ("source.folo", "--clear-rank-table"),
        ("rank.json", "--rank-table @rank.json"),
        ("edge.json", "--edge-table @edge.json"),
    ] {
        let original = std::fs::read(t.join(name)).unwrap();
        wt.usage(&format!("@source.folo -o @missing-{name}/../{name} {flag} --overwrite"));
        assert_eq!(std::fs::read(t.join(name)).unwrap(), original);
    }

    let both = json!({"rank_table": true, "edge_table": true});
    assert_match(
        &wt.ok("@source.folo -o @both.folo --rank-table @rank.json --edge-table @edge.json"),
        both.clone(),
    );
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
        assert!(
            fused.metadata().fused
                && fused.metadata().rank_table_json() == Some(raw)
                && fused.metadata().edge_table_json() == meta.edge_table_json()
        );
    }
    let none = json!({"rank_table": false, "edge_table": false});
    t.ok("weights soup @both.folo @source.folo -o @soup.folo");
    assert_match(&t.ok("describe @soup.folo"), none.clone());
    assert_match(
        &wt.ok("@both.folo -o @one.folo --clear-rank-table"),
        json!({"rank_table": false, "edge_table": true}),
    );
    wt.ok("@one.folo -o @both.folo --clear-edge-table --overwrite");
    assert_match(&t.ok("describe @both.folo"), none);

    // Packed weights keep payload unchanged; invalid edits stay atomic.
    crate::soup::save_tiny_lut1_init_model(&t.join("packed.folo"));
    let wp = wt.sub("@packed.folo");
    wp.ok("-o @out.folo --edge-table @edge.json");
    wp.exists("-o @out.folo --edge-table @edge.json");
    wp.usages(&[
        "-o @out.folo",
        "-o @packed.folo --clear-edge-table --overwrite",
        "-o @out.folo --clear-edge-table --edge-table @edge.json",
    ]);
    wp.sub("-o @out.folo --overwrite").bads(&["--edge-table @bad.json", "--rank-table @bad.json"]);
    let (out, source) =
        (ModelFile::open(t.join("out.folo")).unwrap(), ModelFile::open(t.join("packed.folo")).unwrap());
    assert!(
        out.is_packed()
            && out.metadata().extra.contains_key(Metadata::EDGE_TABLE)
            && payload(&out) == payload(&source)
    );
    assert_no_temp_files(&t);
}

#[test]
fn coco_fit_mark_lifecycle_and_refusals() {
    let t = Cli::new("cli-coco-mark");
    save_coco_model(&t.join("plain.folo"), HeadMode::O2m, 64, 7, false, false);
    std::fs::write(t.join("rank.json"), base_rank_table().to_json_string().unwrap()).unwrap();
    std::fs::write(t.join("edge.json"), LoadedEdgeTable::builtin().to_json_string().unwrap()).unwrap();
    let key = |name: &str| {
        let file = ModelFile::open(t.join(name)).unwrap();
        assert_eq!(payload(&file), payload(&ModelFile::open(t.join("plain.folo")).unwrap()), "{name}");
        file.metadata().extra.get(COCO_FIT_META_KEY).cloned()
    };

    assert_match(&t.ok("describe @plain.folo"), json!({"coco_fit": false}));
    assert_match(
        &t.ok("weights tables @plain.folo -o @marked.folo --coco-fit"),
        json!({"coco_fit": true, "rank_table": false, "edge_table": false, "notes": []}),
    );
    assert_match(&t.ok("describe @marked.folo"), json!({"coco_fit": true}));
    assert_eq!(key("marked.folo").as_deref(), Some("true"));

    let rank = t.ok("weights tables @marked.folo -o @rank.folo --rank-table @rank.json");
    assert_match(&rank, json!({"coco_fit": true, "rank_table": true, "edge_table": false}));
    let notes = rank["notes"].as_array().unwrap();
    assert!(notes.len() == 1 && notes[0].as_str().unwrap().contains("built-in COCO edge table"), "{rank}");
    assert_match(
        &t.ok("weights tables @rank.folo -o @both.folo --edge-table @edge.json"),
        json!({"coco_fit": true, "rank_table": true, "edge_table": true, "notes": []}),
    );
    assert_match(
        &t.ok("weights tables @both.folo -o @cleared.folo --clear-coco-fit"),
        json!({"coco_fit": false, "rank_table": true, "edge_table": true, "notes": []}),
    );
    assert_eq!(key("cleared.folo"), None);
    t.usages(&["weights tables @plain.folo -o @x.folo --coco-fit --clear-coco-fit"]);
    assert!(!t.join("x.folo").exists());

    // Non-COCO classes and reordered COCO classes are refused; O2O carries an `--head o2m` note.
    save_tiny_model(&t.join("own.folo"), &["a", "b"], Some(64), 7);
    let mark = |name: &str| format!("weights tables @{name} -o @out.folo --coco-fit");
    let e = t.err_msg(2, "invalid_config", "its classes are not the 80 COCO classes", &mark("own.folo"));
    assert!(e["hint"].as_str().unwrap().contains("--rank-table"), "{e}");

    save_coco_model(&t.join("order.folo"), HeadMode::O2m, 64, 7, false, false);
    edit_folo_meta(&t.join("order.folo"), |meta| {
        let mut names: Vec<String> = serde_json::from_str(meta["folo.classes"].as_str().unwrap()).unwrap();
        names.swap(0, 1);
        meta["folo.classes"] = serde_json::to_string(&names).unwrap().into();
    });
    t.err_msg(2, "invalid_config", "in their order", &mark("order.folo"));
    assert!(!t.join("out.folo").exists());

    save_coco_model(&t.join("o2o.folo"), HeadMode::O2o, 64, 7, false, false);
    let o2o = t.ok(&mark("o2o.folo"));
    assert!(o2o["notes"][0].as_str().unwrap().contains("--head o2m"), "{o2o}");
    let both = t.ok("weights tables @out.folo -o @o2o-rank.folo --rank-table @rank.json");
    let notes = both["notes"].as_array().unwrap();
    assert!(notes.len() == 2 && notes[0].as_str().unwrap().starts_with("with the o2m head, "), "{both}");
}
